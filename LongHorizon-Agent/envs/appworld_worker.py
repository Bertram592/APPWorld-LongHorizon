"""Subprocess worker for APPWorld rollouts.

This module intentionally does not import veRL, torch, ray, or vllm. APPWorld
is not stable in the same Python process after the veRL/torch stack is loaded
in the current search environment, so AppWorldInteraction talks to this worker
over a small JSON-lines protocol.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any


FAILURE_RE = re.compile(
    r"Execution failed|Traceback|No API named|API not found|"
    r"Response status code (?:is )?[45]\d\d|Failed to retrieve|"
    r"\b(?:Exception|TypeError|ValueError|KeyError|AttributeError|"
    r"NameError|SyntaxError|PermissionError|AuthenticationError):",
    re.IGNORECASE,
)
INVALID_FORMAT_RE = re.compile(
    r"```|</?tool_(?:call|response)>|<\|im_(?:start|end)\|>", re.IGNORECASE
)
SUPPORTED_REWARD_MODES = {"binary", "process", "delta"}
API_DOC_ALLOWED_KWARGS = {
    "search_api_docs": {"query", "page_index", "page_limit"},
    "show_api_descriptions": {"app_name"},
    "show_api_doc": {"app_name", "api_name"},
}
IGNORED_DB_CHANGE_MODELS = {"supervisor.Task", "admin.PaymentCard"}


@dataclass
class RolloutState:
    world: Any
    task_id: str
    experiment_name: str
    started: float
    turns: int = 0
    code_actions: int = 0
    consecutive_failures: int = 0
    execution_errors: int = 0
    repeated_errors: int = 0
    previous_error: str | None = None
    claimed_complete: bool = False
    verifier_success: bool = False
    reward: float = 0.0
    api_doc_calls: int = 0
    api_doc_signatures: dict[str, int] = field(default_factory=dict)
    verifier_initialized: bool = False
    verifier_num_tests: int = 0
    verifier_passed: set[str] = field(default_factory=set)
    verifier_credited: set[str] = field(default_factory=set)
    verifier_phi: float = 0.0
    last_delta_phi: float = 0.0
    last_process_reward: float = 0.0
    last_delta_reward: float = 0.0
    last_behavior_reward: float = 0.0
    last_api_success_reward: float = 0.0
    last_db_change_reward: float = 0.0
    last_execution_error_penalty: float = 0.0
    last_repeated_error_penalty: float = 0.0
    last_no_progress_penalty: float = 0.0
    last_db_changed: bool = False
    last_api_call_success: bool = False
    no_progress_turns: int = 0
    cumulative_process_reward: float = 0.0
    behavior_reward_sum: float = 0.0
    positive_behavior_turns: int = 0
    nonzero_behavior_turns: int = 0


def shorten(text: str, max_chars: int) -> str:
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    return text[:head] + "\n[OBSERVATION_TRUNCATED]\n" + text[-(max_chars - head) :]


def error_signature(text: str) -> str:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return " | ".join(lines[-2:])[:500]


def parse_evaluation(evaluation: Any) -> tuple[bool, dict[str, Any]]:
    data = evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation)
    if "success" in data:
        return bool(data["success"]), data
    if "task_goal_completion" in data:
        return float(data["task_goal_completion"]) >= 1.0, data
    if "fails" in data:
        return not data["fails"], data
    raise RuntimeError(f"Unknown APPWorld evaluation format: {sorted(data)}")


def clamp01(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.0


def evaluation_progress(evaluation: dict[str, Any], success: bool) -> float:
    if success:
        return 1.0
    for key in ("progress", "task_goal_completion", "scenario_goal_completion"):
        if key in evaluation:
            return clamp01(evaluation[key])
    passes = evaluation.get("passes")
    fails = evaluation.get("fails", evaluation.get("failures"))
    if isinstance(passes, list) and isinstance(fails, list):
        total = len(passes) + len(fails)
        if total:
            return len(passes) / total
    return 0.0


def compute_process_reward(success: bool, progress: float, num_errors: int) -> float:
    if success:
        return 1.0
    progress_reward = 0.3 * clamp01(progress)
    error_penalty = 0.02 * min(max(int(num_errors), 0), 5)
    return progress_reward - error_penalty


def db_change_signature(world: Any) -> tuple[tuple[str, int | None], ...] | None:
    models = getattr(world, "models", None)
    if models is None:
        return None
    try:
        if hasattr(models, "clear_model_hashes"):
            models.clear_model_hashes()
        hashes = models.model_hashes()
    except Exception:
        return None
    return tuple(
        sorted(
            (str(name), value)
            for name, value in hashes.items()
            if str(name) not in IGNORED_DB_CHANGE_MODELS and not str(name).endswith("ModelHash")
        )
    )


def contains_app_api_call(action: str) -> bool:
    try:
        tree = ast.parse(action, filename="<appworld-action>", mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        value = func.value
        if not isinstance(value, ast.Attribute):
            continue
        root = value.value
        if isinstance(root, ast.Name) and root.id == "apis" and value.attr != "api_docs":
            return True
    return False


def requirement_key(item: dict[str, Any]) -> str:
    requirement = str(item.get("requirement") or "")
    label = str(item.get("label") or "")
    return f"{label}\n{requirement}" if label else requirement


def call_with_stdout_capture(func):
    """Run APPWorld code without letting incidental stdout corrupt JSONL IPC."""
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = func()
    captured = stdout.getvalue()
    if captured.strip():
        sys.stderr.write("[captured stdout]\n")
        sys.stderr.write(captured)
        if not captured.endswith("\n"):
            sys.stderr.write("\n")
        sys.stderr.flush()
    return result, captured


def verifier_state(world: Any) -> dict[str, Any]:
    raw_evaluation, _ = call_with_stdout_capture(
        lambda: world.evaluate(suppress_errors=True)
    )
    success, evaluation = parse_evaluation(raw_evaluation)
    passes = evaluation.get("passes") or []
    fails = evaluation.get("fails", evaluation.get("failures") or [])
    passed = {requirement_key(item) for item in passes if isinstance(item, dict)}
    failed = {requirement_key(item) for item in fails if isinstance(item, dict)}
    total = int(evaluation.get("num_tests") or (len(passed) + len(failed)) or 0)
    return {
        "success": success,
        "num_tests": total,
        "passed": passed,
        "failed": failed,
        "phi": (len(passed) / total) if total else (1.0 if success else 0.0),
    }


class AppWorldWorker:
    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.state: RolloutState | None = None
        self.terminal: dict[str, Any] | None = None

    def start(self, request: dict[str, Any]) -> dict[str, Any]:
        self.config = dict(request.get("config") or {})
        task_id = str(request["task_id"])
        instance_id = str(request["instance_id"])
        kwargs = dict(request.get("kwargs") or {})

        reward_mode = str(self.config.get("reward_mode", "binary"))
        if reward_mode not in SUPPORTED_REWARD_MODES:
            raise ValueError(f"Unknown APPWorld reward_mode: {reward_mode}")

        root = self.config.get("appworld_root")
        if root:
            os.environ["APPWORLD_ROOT"] = str(root)
            os.environ["APPWORLD_CACHE"] = os.path.join(str(root), ".cache")

        base = kwargs.get("experiment_name", self.config.get("experiment_name", "appworld_grpo"))
        experiment = f"{base}/{task_id}/{instance_id}"
        world, _ = call_with_stdout_capture(
            lambda: self._create_world(task_id, experiment, root)
        )
        self.state = RolloutState(
            world=world,
            task_id=task_id,
            experiment_name=experiment,
            started=time.monotonic(),
        )
        self.terminal = None
        return {"instance_id": instance_id}

    def _create_world(self, task_id: str, experiment: str, root: Any) -> Any:
        from appworld import AppWorld, update_root

        if root:
            update_root(str(root))
        return AppWorld(
            task_id=task_id,
            experiment_name=experiment,
            max_interactions=int(self.config.get("max_turns", 30)),
            max_api_calls_per_interaction=int(
                self.config.get("max_api_calls_per_interaction", 1000)
            ),
            load_ground_truth=bool(self.config.get("load_ground_truth", True)),
            ground_truth_mode=str(self.config.get("ground_truth_mode", "minimal")),
            timeout_seconds=int(self.config.get("timeout_seconds", 100)),
            raise_on_failure=False,
            raise_on_extra_parameters=bool(
                self.config.get("raise_on_extra_parameters", True)
            ),
            random_seed=int(self.config.get("random_seed", 100)),
        )

    def step(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.state is None:
            if self.terminal is not None:
                return {
                    "done": True,
                    "observation": "",
                    "reward": float(self.terminal["reward"]),
                    "metadata": self.terminal,
                }
            raise RuntimeError("APPWorld worker has no active state")

        action = str(request.get("action") or "").strip()
        state = self.state
        state.turns += 1
        if str(self.config.get("reward_mode", "binary")) == "delta" and not state.verifier_initialized:
            self._init_verifier_state(state)
        db_before = self._db_signature(state) if self._behavior_reward_enabled() else None
        try:
            observation, action_executed = self._execute(state, action)
        except Exception as error:
            observation = f"Execution failed: {type(error).__name__}: {error}"
            action_executed = False
        if action_executed:
            state.code_actions += 1
            state.claimed_complete = bool(state.world.task_completed())
        self._update_failures(state, observation)
        turn_process_reward = (
            self._compute_turn_process_reward(state, action, observation, action_executed, db_before)
            if action_executed
            else self._compute_invalid_action_reward(state, observation)
        )

        stop_reason = self._stop_reason(state)
        if stop_reason:
            result = self._finish(stop_reason, turn_process_reward)
            return {"done": True, "observation": "", "reward": float(result["reward"]), "metadata": result}

        metadata = self._metadata(state, "running")
        observation = shorten(
            observation, int(self.config.get("max_observation_chars", 8000))
        )
        return {
            "done": False,
            "observation": f"Execution output:\n{observation}",
            "reward": float(turn_process_reward),
            "metadata": metadata,
        }

    def score(self) -> dict[str, Any]:
        if self.terminal is not None:
            return {"reward": float(self.terminal["reward"]), "metadata": self.terminal}
        if self.state is not None:
            result = self._finish("external_termination")
            return {"reward": float(result["reward"]), "metadata": result}
        return {"reward": 0.0, "metadata": {"reward": 0.0}}

    def close(self) -> dict[str, Any]:
        self._close_active()
        return {"closed": True}

    def _execute(self, state: RolloutState, action: str) -> tuple[str, bool]:
        if not action:
            return "Execution failed: empty Python action.", False
        if INVALID_FORMAT_RE.search(action):
            return "Execution failed: return one raw Python action without markup.", False
        try:
            tree = ast.parse(action, filename="<appworld-action>", mode="exec")
        except SyntaxError as error:
            return f"Execution failed: SyntaxError: {error}", False
        api_doc_error = self._validate_api_doc_usage(state, tree)
        if api_doc_error:
            return api_doc_error, False
        result, captured = call_with_stdout_capture(lambda: state.world.execute(action))
        observation = str(result)
        captured = captured.strip()
        if captured:
            observation = f"{observation}\n[STDOUT]\n{captured}"
        return observation, True

    def _validate_api_doc_usage(self, state: RolloutState, tree: ast.AST) -> str | None:
        max_doc_calls = int(self.config.get("max_api_doc_search_calls", 8))
        max_repeats = int(self.config.get("max_repeated_api_doc_query", 2))

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            method = self._api_docs_method(node)
            if method is None:
                continue

            allowed = API_DOC_ALLOWED_KWARGS[method]
            supplied = {kw.arg for kw in node.keywords if kw.arg is not None}
            invalid = sorted(supplied - allowed)
            if invalid:
                return (
                    f"Execution failed: invalid apis.api_docs.{method} parameter(s) "
                    f"{invalid}. Allowed parameters are {sorted(allowed)}. "
                    "Use search_api_docs(query=..., page_index=0, page_limit=5), "
                    "show_api_descriptions(app_name=...), or "
                    "show_api_doc(app_name=..., api_name=...)."
                )

            if method != "search_api_docs":
                continue

            state.api_doc_calls += 1
            if state.api_doc_calls > max_doc_calls:
                return (
                    "Execution failed: API documentation search budget exceeded. "
                    "Stop searching docs and call the relevant app API with the "
                    "documentation already observed."
                )

            signature = self._api_doc_signature(method, node)
            count = state.api_doc_signatures.get(signature, 0) + 1
            state.api_doc_signatures[signature] = count
            if count > max_repeats:
                return (
                    "Execution failed: repeated API documentation search. "
                    "Use the prior search result or inspect a specific API with "
                    "apis.api_docs.show_api_doc(app_name=..., api_name=...)."
                )

        return None

    @staticmethod
    def _api_docs_method(node: ast.Call) -> str | None:
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in API_DOC_ALLOWED_KWARGS:
            return None
        value = func.value
        if not isinstance(value, ast.Attribute) or value.attr != "api_docs":
            return None
        root = value.value
        if isinstance(root, ast.Name) and root.id == "apis":
            return func.attr
        return None

    @staticmethod
    def _api_doc_signature(method: str, node: ast.Call) -> str:
        query = None
        for keyword in node.keywords:
            if keyword.arg == "query" and isinstance(keyword.value, ast.Constant):
                query = str(keyword.value.value).strip().lower()
        if query is None:
            try:
                query = ast.unparse(node)
            except Exception:
                query = method
        return f"{method}:{query}"

    def _update_failures(self, state: RolloutState, observation: str) -> None:
        if not FAILURE_RE.search(observation):
            state.consecutive_failures = 0
            state.repeated_errors = 0
            state.previous_error = None
            return
        state.consecutive_failures += 1
        state.execution_errors += 1
        signature = error_signature(observation)
        state.repeated_errors = (
            state.repeated_errors + 1 if signature == state.previous_error else 1
        )
        state.previous_error = signature

    def _stop_reason(self, state: RolloutState) -> str | None:
        if state.claimed_complete:
            return "claimed_complete"
        if state.turns >= int(self.config.get("max_turns", 30)):
            return "max_turns"
        if state.consecutive_failures >= int(self.config.get("max_consecutive_failures", 6)):
            return "consecutive_execution_failures"
        if state.repeated_errors >= int(self.config.get("max_repeated_error", 3)):
            return "repeated_execution_failure"
        return None

    def _init_verifier_state(self, state: RolloutState) -> None:
        current = verifier_state(state.world)
        state.verifier_initialized = True
        state.verifier_num_tests = int(current["num_tests"])
        state.verifier_passed = set(current["passed"])
        state.verifier_credited = set(current["passed"])
        state.verifier_phi = float(current["phi"])

    def _compute_delta_reward(self, state: RolloutState) -> float:
        if str(self.config.get("reward_mode", "binary")) != "delta":
            return 0.0
        if not state.verifier_initialized:
            self._init_verifier_state(state)

        current = verifier_state(state.world)
        passed = set(current["passed"])
        new_passes = passed - state.verifier_passed
        lost_passes = state.verifier_passed - passed
        new_credit_passes = new_passes - state.verifier_credited
        state.verifier_credited.update(new_credit_passes)

        total = max(int(current["num_tests"] or state.verifier_num_tests or 0), 1)
        delta_phi = (len(new_credit_passes) - len(lost_passes)) / total
        reward = float(self.config.get("delta_reward_coef", 0.3)) * delta_phi

        state.verifier_num_tests = total
        state.verifier_passed = passed
        state.verifier_phi = float(current["phi"])
        state.last_delta_phi = float(delta_phi)
        state.last_delta_reward = float(reward)
        return float(reward)

    def _compute_turn_process_reward(
        self,
        state: RolloutState,
        action: str,
        observation: str,
        action_executed: bool,
        db_before: tuple[tuple[str, int | None], ...] | None,
    ) -> float:
        delta_reward = self._compute_delta_reward(state) if action_executed else 0.0
        behavior_reward = self._compute_behavior_reward(
            state, action, observation, action_executed, db_before
        )
        reward = self._apply_process_reward_cap(state, delta_reward + behavior_reward)
        state.last_process_reward = float(reward)
        return float(reward)

    def _compute_invalid_action_reward(self, state: RolloutState, observation: str) -> float:
        if str(self.config.get("reward_mode", "binary")) != "delta" or not self._behavior_reward_enabled():
            state.last_delta_reward = 0.0
            state.last_process_reward = 0.0
            return 0.0
        self._reset_behavior_breakdown(state)
        penalty = -abs(float(self.config.get("behavior_execution_error_penalty", 0.03)))
        if state.repeated_errors > 1:
            repeated = -abs(float(self.config.get("behavior_repeated_error_penalty", 0.02)))
        else:
            repeated = 0.0
        state.last_execution_error_penalty = float(penalty)
        state.last_repeated_error_penalty = float(repeated)
        state.last_behavior_reward = float(penalty + repeated)
        self._update_behavior_stats(state)
        reward = self._apply_process_reward_cap(state, state.last_behavior_reward)
        state.last_process_reward = float(reward)
        return float(reward)

    def _compute_behavior_reward(
        self,
        state: RolloutState,
        action: str,
        observation: str,
        action_executed: bool,
        db_before: tuple[tuple[str, int | None], ...] | None,
    ) -> float:
        self._reset_behavior_breakdown(state)
        if str(self.config.get("reward_mode", "binary")) != "delta" or not self._behavior_reward_enabled():
            state.no_progress_turns = 0
            return 0.0

        has_error = bool(FAILURE_RE.search(observation))
        has_api_call = contains_app_api_call(action)
        db_after = self._db_signature(state) if action_executed else None
        db_changed = bool(db_before is not None and db_after is not None and db_before != db_after)
        api_call_success = bool(action_executed and has_api_call and not has_error)
        no_progress = bool(
            action_executed
            and not has_error
            and not db_changed
            and state.last_delta_phi <= 0
        )

        if no_progress:
            state.no_progress_turns += 1
        else:
            state.no_progress_turns = 0

        if api_call_success:
            state.last_api_success_reward = float(self.config.get("behavior_api_success_reward", 0.02))
        if db_changed:
            state.last_db_change_reward = float(self.config.get("behavior_db_change_reward", 0.03))
        if has_error:
            state.last_execution_error_penalty = -abs(
                float(self.config.get("behavior_execution_error_penalty", 0.03))
            )
        if has_error and state.repeated_errors > 1:
            state.last_repeated_error_penalty = -abs(
                float(self.config.get("behavior_repeated_error_penalty", 0.02))
            )
        if state.no_progress_turns >= int(self.config.get("behavior_no_progress_patience", 3)):
            state.last_no_progress_penalty = -abs(
                float(self.config.get("behavior_no_progress_penalty", 0.02))
            )

        state.last_db_changed = db_changed
        state.last_api_call_success = api_call_success
        behavior_reward = (
            state.last_api_success_reward
            + state.last_db_change_reward
            + state.last_execution_error_penalty
            + state.last_repeated_error_penalty
            + state.last_no_progress_penalty
        )
        state.last_behavior_reward = float(behavior_reward)
        self._update_behavior_stats(state)
        return float(behavior_reward)

    def _reset_behavior_breakdown(self, state: RolloutState) -> None:
        state.last_behavior_reward = 0.0
        state.last_api_success_reward = 0.0
        state.last_db_change_reward = 0.0
        state.last_execution_error_penalty = 0.0
        state.last_repeated_error_penalty = 0.0
        state.last_no_progress_penalty = 0.0
        state.last_db_changed = False
        state.last_api_call_success = False

    def _update_behavior_stats(self, state: RolloutState) -> None:
        value = float(state.last_behavior_reward)
        state.behavior_reward_sum += value
        if value > 0:
            state.positive_behavior_turns += 1
        if abs(value) > 1e-12:
            state.nonzero_behavior_turns += 1

    def _apply_process_reward_cap(self, state: RolloutState, reward: float) -> float:
        cap = float(self.config.get("process_reward_cap", 0.0))
        if cap <= 0:
            state.cumulative_process_reward += float(reward)
            return float(reward)
        lower = float(self.config.get("process_reward_min", -cap))
        upper = float(self.config.get("process_reward_max", cap))
        proposed = state.cumulative_process_reward + float(reward)
        clipped = max(lower, min(upper, proposed))
        adjusted = clipped - state.cumulative_process_reward
        state.cumulative_process_reward = clipped
        return float(adjusted)

    def _behavior_reward_enabled(self) -> bool:
        return bool(self.config.get("behavior_reward_enabled", False))

    @staticmethod
    def _db_signature(state: RolloutState) -> tuple[tuple[str, int | None], ...] | None:
        return db_change_signature(state.world)

    def _finish(self, stop_reason: str, terminal_process_reward: float = 0.0) -> dict[str, Any]:
        if self.state is None:
            raise RuntimeError("APPWorld worker has no active state to finish")
        state = self.state
        raw_evaluation, _ = call_with_stdout_capture(lambda: state.world.evaluate())
        success, evaluation = parse_evaluation(raw_evaluation)
        state.verifier_success = success
        reward_info = self._compute_reward(state, success, evaluation, terminal_process_reward)
        state.reward = float(reward_info["reward"])

        if success:
            reason = "verified_success"
        elif state.claimed_complete:
            reason = "false_completion"
        else:
            reason = stop_reason

        result = self._metadata(state, reason)
        result.update(reward_info)
        result["evaluation_summary"] = {
            "success": success,
            "num_passes": len(evaluation.get("passes", [])),
            "num_fails": len(evaluation.get("fails", evaluation.get("failures", []))),
        }
        self._close_active()
        self.terminal = result
        return result

    def _compute_reward(
        self,
        state: RolloutState,
        success: bool,
        evaluation: dict[str, Any],
        terminal_process_reward: float = 0.0,
    ) -> dict[str, Any]:
        outcome = (
            float(self.config.get("success_reward", 1.0))
            if success
            else float(self.config.get("failure_reward", 0.0))
        )
        progress = evaluation_progress(evaluation, success)
        error_penalty = 0.02 * min(max(int(state.execution_errors), 0), 5)
        reward_mode = str(self.config.get("reward_mode", "binary"))
        if reward_mode == "process":
            reward = compute_process_reward(success, progress, state.execution_errors)
            process_score = reward
        elif reward_mode == "delta":
            process_score = float(terminal_process_reward)
            reward = outcome + process_score
        else:
            reward = outcome
            process_score = 0.0
        return {
            "reward": float(reward),
            "outcome_score": float(outcome),
            "process_score": float(process_score),
            "progress": float(progress),
            "num_execution_errors": int(state.execution_errors),
            "error_penalty": float(error_penalty),
            "reward_mode": reward_mode,
            "delta_phi": float(state.last_delta_phi),
            "delta_process_reward": float(state.last_process_reward),
            "delta_reward": float(state.last_delta_reward),
            "behavior_reward": float(state.last_behavior_reward),
            "behavior_reward_sum": float(state.behavior_reward_sum),
            "positive_behavior_turns": int(state.positive_behavior_turns),
            "nonzero_behavior_turns": int(state.nonzero_behavior_turns),
            "api_success_reward": float(state.last_api_success_reward),
            "db_change_reward": float(state.last_db_change_reward),
            "execution_error_penalty": float(state.last_execution_error_penalty),
            "repeated_error_penalty": float(state.last_repeated_error_penalty),
            "no_progress_penalty": float(state.last_no_progress_penalty),
            "db_changed": bool(state.last_db_changed),
            "api_call_success": bool(state.last_api_call_success),
            "no_progress_turns": int(state.no_progress_turns),
            "cumulative_process_reward": float(state.cumulative_process_reward),
            "verifier_phi": float(state.verifier_phi),
            "verifier_num_tests": int(state.verifier_num_tests),
        }

    @staticmethod
    def _metadata(state: RolloutState, reason: str) -> dict[str, Any]:
        return {
            "task_id": state.task_id,
            "experiment_name": state.experiment_name,
            "turns": state.turns,
            "num_code_actions": state.code_actions,
            "num_execution_failures": state.execution_errors,
            "num_execution_errors": state.execution_errors,
            "claimed_complete": state.claimed_complete,
            "verifier_success": state.verifier_success,
            "reason": reason,
            "reward": float(state.reward),
            "api_doc_calls": state.api_doc_calls,
            "consecutive_failures": state.consecutive_failures,
            "repeated_errors": state.repeated_errors,
            "duration_seconds": round(time.monotonic() - state.started, 3),
            "delta_phi": float(state.last_delta_phi),
            "delta_process_reward": float(state.last_process_reward),
            "delta_reward": float(state.last_delta_reward),
            "behavior_reward": float(state.last_behavior_reward),
            "behavior_reward_sum": float(state.behavior_reward_sum),
            "positive_behavior_turns": int(state.positive_behavior_turns),
            "nonzero_behavior_turns": int(state.nonzero_behavior_turns),
            "api_success_reward": float(state.last_api_success_reward),
            "db_change_reward": float(state.last_db_change_reward),
            "execution_error_penalty": float(state.last_execution_error_penalty),
            "repeated_error_penalty": float(state.last_repeated_error_penalty),
            "no_progress_penalty": float(state.last_no_progress_penalty),
            "db_changed": bool(state.last_db_changed),
            "api_call_success": bool(state.last_api_call_success),
            "no_progress_turns": int(state.no_progress_turns),
            "cumulative_process_reward": float(state.cumulative_process_reward),
            "verifier_phi": float(state.verifier_phi),
            "verifier_num_tests": int(state.verifier_num_tests),
        }

    def _close_active(self) -> None:
        if self.state is None:
            return
        try:
            call_with_stdout_capture(lambda: self.state.world.close())
        finally:
            self.state = None


def send_response(response: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    worker = AppWorldWorker()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            op = request.get("op")
            if op == "start":
                payload = worker.start(request)
            elif op == "step":
                payload = worker.step(request)
            elif op == "score":
                payload = worker.score()
            elif op == "close":
                payload = worker.close()
                send_response({"ok": True, "payload": payload})
                break
            else:
                raise ValueError(f"Unknown worker op: {op}")
            send_response({"ok": True, "payload": payload})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            send_response(
                {
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )


if __name__ == "__main__":
    main()
