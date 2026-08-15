"""APPWorld 0.1.x 与 veRL 多轮 Vanilla GRPO 之间的环境适配器。

完整数据流：assistant 输出一段裸 Python -> APPWorld 在有状态 REPL 中执行
-> observation 作为下一条 user message 返回 -> 轨迹终止时运行 APPWorld
verifier -> verifier 成功得 1，否则得 0。

注意：world.task_completed() 只说明模型调用了 complete_task()，不代表任务
真的完成；最终成功必须由 world.evaluate() 检查数据库状态后确定。
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from verl.interactions.base import BaseInteraction


logger = logging.getLogger(__name__)

# 匹配模型 action 的典型执行错误，用于识别连续失败和重复错误空转。
FAILURE_RE = re.compile(
    r"Execution failed|Traceback|No API named|API not found|"
    r"Response status code (?:is )?[45]\d\d|Failed to retrieve|"
    r"\b(?:Exception|TypeError|ValueError|KeyError|AttributeError|"
    r"NameError|SyntaxError|PermissionError|AuthenticationError):",
    re.IGNORECASE,
)
# 当前 SFT/eval 协议要求每轮只输出裸 Python，不接受这些包装格式。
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
    """一条 rollout 的环境状态；不同 instance_id 之间相互隔离。"""

    # APPWorld 对象内部保存任务数据库和有状态 Python REPL。
    world: Any
    task_id: str
    experiment_name: str
    started: float

    # 轨迹长度与有效代码 action 数。
    turns: int = 0
    code_actions: int = 0

    # 用于提前终止错误空转。
    consecutive_failures: int = 0
    execution_errors: int = 0
    repeated_errors: int = 0
    previous_error: Optional[str] = None

    # claimed_complete 只是模型声称完成；verifier_success 才是真成功。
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
    """截断超长 observation，同时保留开头上下文和结尾错误信息。"""
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    return text[:head] + "\n[OBSERVATION_TRUNCATED]\n" + text[-(max_chars - head) :]


def error_signature(text: str) -> str:
    """取最后两行作为错误指纹，用于识别模型是否重复同一个错误。"""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return " | ".join(lines[-2:])[:500]


def parse_evaluation(evaluation: Any) -> tuple[bool, dict[str, Any]]:
    """兼容 APPWorld 0.1/0.2 的单任务 evaluator 返回格式。"""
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
    """Return a compact end-state DB signature for behavior reward shaping."""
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
    """Detect direct calls like apis.venmo.show_friends(...), excluding api_docs."""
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


def verifier_state(world: Any) -> dict[str, Any]:
    success, evaluation = parse_evaluation(world.evaluate(suppress_errors=True))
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


class AppWorldWorkerClient:
    """JSON-lines client for one APPWorld worker subprocess."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        worker_python: str,
        worker_script: str,
        worker_log_dir: str,
        instance_id: str,
        task_id: str,
        start_kwargs: dict[str, Any],
    ) -> None:
        self.config = dict(config)
        self.worker_python = worker_python
        self.worker_script = worker_script
        self.worker_log_dir = worker_log_dir
        self.instance_id = instance_id
        self.task_id = task_id
        self.start_kwargs = dict(start_kwargs)
        self.process: subprocess.Popen[str] | None = None
        self.stderr_file: Any = None

    def start(self) -> None:
        Path(self.worker_log_dir).mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{self.task_id}_{self.instance_id}")
        log_path = Path(self.worker_log_dir) / f"{safe_name}.stderr.log"
        self.stderr_file = open(log_path, "a", encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        env.setdefault("PYTHONWARNINGS", "ignore")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        root = self.config.get("appworld_root")
        if root:
            env["APPWORLD_ROOT"] = str(root)
            env["APPWORLD_CACHE"] = os.path.join(str(root), ".cache")

        self.process = subprocess.Popen(
            [self.worker_python, self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_file,
            text=True,
            bufsize=1,
            env=env,
        )
        self._request(
            {
                "op": "start",
                "config": self.config,
                "instance_id": self.instance_id,
                "task_id": self.task_id,
                "kwargs": self.start_kwargs,
            }
        )

    def step(self, action: str) -> dict[str, Any]:
        return self._request({"op": "step", "action": action})

    def score(self) -> dict[str, Any]:
        return self._request({"op": "score"})

    def close(self) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            try:
                self._request({"op": "close"})
            except Exception as error:
                logger.warning("Failed to close APPWorld worker cleanly: %s", error)
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        self.process = None
        if self.stderr_file is not None:
            self.stderr_file.close()
            self.stderr_file = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("APPWorld worker process is not started")
        if self.process.poll() is not None:
            raise RuntimeError(f"APPWorld worker exited with code {self.process.returncode}")

        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            code = self.process.poll()
            raise RuntimeError(f"APPWorld worker produced no response; exit code={code}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "APPWorld worker request failed"))
        return dict(response.get("payload") or {})


class AppWorldInteraction(BaseInteraction):
    """由 interaction_kwargs.name='appworld' 选中的有状态交互环境。"""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        get = config.get

        # ---------- 环境路径和终止规则 ----------
        self.root = get("appworld_root")
        self.experiment = get("experiment_name", "appworld_grpo")
        self.use_subprocess = bool(get("use_subprocess", True))
        self.worker_python = str(get("worker_python", sys.executable))
        self.worker_script = str(
            get("worker_script", Path(__file__).with_name("appworld_worker.py"))
        )
        default_log_dir = (
            os.path.join(str(self.root), "experiments", "outputs", "appworld_worker_logs")
            if self.root
            else "/tmp/appworld_worker_logs"
        )
        self.worker_log_dir = str(get("worker_log_dir", default_log_dir))

        # Adapter 最多接收并执行多少个 assistant action。
        self.max_turns = int(get("max_turns", 30))

        # 只裁剪返回给模型的 observation；APPWorld 原始日志保持完整。
        self.max_observation_chars = int(get("max_observation_chars", 8000))

        # 连续错误或相同错误达到阈值后终止，避免轨迹持续空转。
        self.max_consecutive_failures = int(get("max_consecutive_failures", 6))
        self.max_repeated_error = int(get("max_repeated_error", 3))
        self.max_api_doc_search_calls = int(get("max_api_doc_search_calls", 8))
        self.max_repeated_api_doc_query = int(get("max_repeated_api_doc_query", 2))

        # APPWorld 单次代码执行的超时和 API 调用保护上限。
        self.timeout_seconds = int(get("timeout_seconds", 100))
        self.max_api_calls = int(get("max_api_calls_per_interaction", 1000))

        # 参数名或类型不符合 API 文档时，让 APPWorld 明确返回错误。
        self.raise_on_extra_parameters = bool(get("raise_on_extra_parameters", True))
        self.random_seed = int(get("random_seed", 100))
        self.load_ground_truth = bool(get("load_ground_truth", True))
        self.ground_truth_mode = str(get("ground_truth_mode", "minimal"))

        # ---------- Vanilla GRPO outcome reward ----------
        # 所有中间轮固定为 0；终局只根据 verifier 返回 1 或 0。
        self.reward_mode = str(get("reward_mode", "binary"))
        if self.reward_mode not in SUPPORTED_REWARD_MODES:
            raise ValueError(
                f"Unknown APPWorld reward_mode '{self.reward_mode}'. "
                f"Valid: {sorted(SUPPORTED_REWARD_MODES)}"
            )
        self.success_reward = float(get("success_reward", 1.0))
        self.failure_reward = float(get("failure_reward", 0.0))

        # states 保存正在执行的环境。terminal 暂存已结束轨迹的 reward，
        # 兼容 generate_response 终止后再调用 calculate_score 的 veRL 版本。
        self.states: dict[str, RolloutState | AppWorldWorkerClient] = {}
        self.terminal: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.terminal_cache_size = int(get("terminal_cache_size", 10000))

        if self.root:
            os.environ["APPWORLD_ROOT"] = str(self.root)
            os.environ["APPWORLD_CACHE"] = os.path.join(str(self.root), ".cache")

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        task_id: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """为一条 rollout 创建独立且有状态的 APPWorld 环境。"""
        instance_id = instance_id or str(uuid4())
        if task_id is None:
            raise ValueError("interaction_kwargs.task_id is required")
        if instance_id in self.states or instance_id in self.terminal:
            raise ValueError(f"Duplicate APPWorld instance_id: {instance_id}")

        if self.use_subprocess:
            client = AppWorldWorkerClient(
                config=self.config,
                worker_python=self.worker_python,
                worker_script=self.worker_script,
                worker_log_dir=self.worker_log_dir,
                instance_id=instance_id,
                task_id=str(task_id),
                start_kwargs=kwargs,
            )
            await asyncio.to_thread(client.start)
            self.states[instance_id] = client
            return instance_id

        from appworld import AppWorld, update_root

        if self.root:
            update_root(str(self.root))
        # instance_id 必须进入保存路径，否则同一任务的多条并行 rollout
        # 会覆盖彼此的数据库快照和执行日志。
        base = kwargs.get("experiment_name", self.experiment)
        experiment = f"{base}/{task_id}/{instance_id}"
        world = AppWorld(
            task_id=str(task_id),
            experiment_name=experiment,
            max_interactions=self.max_turns,
            max_api_calls_per_interaction=self.max_api_calls,
            # verifier 可在环境内部使用 ground truth，但不能将其暴露给模型。
            load_ground_truth=self.load_ground_truth,
            ground_truth_mode=self.ground_truth_mode,
            timeout_seconds=self.timeout_seconds,
            raise_on_failure=False,
            raise_on_extra_parameters=self.raise_on_extra_parameters,
            random_seed=self.random_seed,
        )
        rollout_state = RolloutState(
            world=world,
            task_id=str(task_id),
            experiment_name=experiment,
            started=time.monotonic(),
        )
        self.states[instance_id] = rollout_state
        return instance_id

    async def generate_response(
        self,
        instance_id: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> tuple[bool, str, float, dict[str, Any]]:
        """执行最新 action，返回 (是否终止, observation, reward, metadata)。"""
        state = self.states.get(instance_id)
        if state is None:
            # 某些 veRL 调用链会重复读取一次终态，因此幂等返回缓存。
            if instance_id in self.terminal:
                result = dict(self.terminal[instance_id])
                return True, "", float(result["reward"]), result
            raise RuntimeError(f"Missing APPWorld instance: {instance_id}")

        # Interaction 收到完整历史，但环境只执行最后一条 assistant action。
        action = self._latest_assistant(messages).strip()
        if isinstance(state, AppWorldWorkerClient):
            payload = await asyncio.to_thread(state.step, action)
            metadata = dict(payload.get("metadata") or {})
            if payload.get("done"):
                self.states.pop(instance_id, None)
                await asyncio.to_thread(state.close)
                self.terminal[instance_id] = metadata
                while len(self.terminal) > self.terminal_cache_size:
                    self.terminal.popitem(last=False)
            return (
                bool(payload.get("done")),
                str(payload.get("observation") or ""),
                float(payload.get("reward", 0.0)),
                metadata,
            )

        assert isinstance(state, RolloutState)
        state.turns += 1
        if self.reward_mode == "delta" and not state.verifier_initialized:
            self._init_verifier_state(state)
        db_before = self._db_signature(state) if self._behavior_reward_enabled() else None
        try:
            observation, action_executed = self._execute(state, action)
        except Exception:
            # 非预期数据库/文件系统/AppWorld 异常属于基础设施故障：
            # 关闭环境并向上抛出，不能把它伪装成模型错误用于训练。
            self._discard(instance_id)
            raise

        if action_executed:
            state.code_actions += 1
            # 这里只记录模型是否调用 complete_task()，并不发成功奖励。
            state.claimed_complete = bool(state.world.task_completed())
        self._update_failures(state, observation)
        turn_process_reward = (
            self._compute_turn_process_reward(state, action, observation, action_executed, db_before)
            if action_executed
            else self._compute_invalid_action_reward(state, observation)
        )

        # 声称完成、达到轮数上限或错误空转都会触发终局 verifier。
        stop_reason = self._stop_reason(state)
        if stop_reason:
            result = self._finish(instance_id, stop_reason, turn_process_reward)
            return True, "", float(result["reward"]), result

        result = self._metadata(state, "running")
        observation = shorten(observation, self.max_observation_chars)
        return False, f"Execution output:\n{observation}", float(turn_process_reward), result

    def _execute(self, state: RolloutState, action: str) -> tuple[str, bool]:
        """先检查裸 Python 格式和语法，再执行恰好一个 code action。"""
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
        return str(state.world.execute(action)), True

    def _validate_api_doc_usage(self, state: RolloutState, tree: ast.AST) -> str | None:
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
            if state.api_doc_calls > self.max_api_doc_search_calls:
                return (
                    "Execution failed: API documentation search budget exceeded. "
                    "Stop searching docs and call the relevant app API with the "
                    "documentation already observed."
                )

            signature = self._api_doc_signature(method, node)
            count = state.api_doc_signatures.get(signature, 0) + 1
            state.api_doc_signatures[signature] = count
            if count > self.max_repeated_api_doc_query:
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
        """更新连续失败数和同错误重复数；成功执行一步后全部清零。"""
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

    def _stop_reason(self, state: RolloutState) -> Optional[str]:
        """返回终止原因；返回 None 表示继续与模型交互。"""
        if state.claimed_complete:
            return "claimed_complete"
        if state.turns >= self.max_turns:
            return "max_turns"
        if state.consecutive_failures >= self.max_consecutive_failures:
            return "consecutive_execution_failures"
        if state.repeated_errors >= self.max_repeated_error:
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
        if self.reward_mode != "delta":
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
        if self.reward_mode != "delta" or not self._behavior_reward_enabled():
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
        if self.reward_mode != "delta" or not self._behavior_reward_enabled():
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

    def _finish(
        self,
        instance_id: str,
        stop_reason: str,
        terminal_process_reward: float = 0.0,
    ) -> dict[str, Any]:
        """运行一次数据库状态 verifier，分配终局 1/0 reward，并关闭环境。"""
        state = self.states[instance_id]
        try:
            success, evaluation = parse_evaluation(state.world.evaluate())
        except Exception:
            self._discard(instance_id)
            raise
        state.verifier_success = success

        # Vanilla outcome reward：没有过程奖励、长度奖励或错误惩罚。
        reward_info = self._compute_reward(
            state, success, evaluation, stop_reason, terminal_process_reward
        )
        state.reward = float(reward_info["reward"])

        # reason 只进入日志用于错误分析，不参与 reward 计算。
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

        # verifier 完成后释放重型 world，但 reward 暂存在 terminal 中，
        # 以便 veRL 随后调用 calculate_score()。
        self._close(state)
        self.states.pop(instance_id)
        self.terminal[instance_id] = result
        while len(self.terminal) > self.terminal_cache_size:
            self.terminal.popitem(last=False)
        return result

    async def calculate_score(self, instance_id: str, **kwargs: Any) -> float:
        """返回终局 reward；外层提前截断时也会先运行一次 verifier。"""
        if instance_id in self.terminal:
            return float(self.terminal[instance_id]["reward"])
        state = self.states.get(instance_id)
        if isinstance(state, AppWorldWorkerClient):
            payload = await asyncio.to_thread(state.score)
            metadata = dict(payload.get("metadata") or {})
            self.states.pop(instance_id, None)
            await asyncio.to_thread(state.close)
            self.terminal[instance_id] = metadata
            while len(self.terminal) > self.terminal_cache_size:
                self.terminal.popitem(last=False)
            return float(payload.get("reward", 0.0))
        if isinstance(state, RolloutState):
            return float(self._finish(instance_id, "external_termination")["reward"])
        return 0.0

    def get_terminal_metadata(self, instance_id: str) -> dict[str, Any]:
        """Return cached terminal metadata before finalize_interaction removes it."""
        return dict(self.terminal.get(instance_id) or {})

    def _compute_reward(
        self,
        state: RolloutState,
        success: bool,
        evaluation: dict[str, Any],
        stop_reason: str,
        terminal_process_reward: float = 0.0,
    ) -> dict[str, Any]:
        """终局 reward 入口。"""
        outcome = self.success_reward if success else self.failure_reward
        progress = evaluation_progress(evaluation, success)
        error_penalty = 0.02 * min(max(int(state.execution_errors), 0), 5)
        if self.reward_mode == "process":
            reward = compute_process_reward(success, progress, state.execution_errors)
            process_score = reward
        elif self.reward_mode == "delta":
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
            "reward_mode": self.reward_mode,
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

    async def finalize_interaction(self, instance_id: str, **kwargs: Any) -> None:
        """释放未结束的 world，并删除该 rollout 的终态缓存。"""
        state = self.states.pop(instance_id, None)
        if isinstance(state, AppWorldWorkerClient):
            await asyncio.to_thread(state.close)
        elif state:
            self._close(state)
        self.terminal.pop(instance_id, None)

    @staticmethod
    def _latest_assistant(messages: list[dict[str, Any]]) -> str:
        """从完整对话历史中反向找到最新 assistant 输出。"""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "assistant":
                return str(message.get("content") or "")
        return ""

    @staticmethod
    def _metadata(state: RolloutState, reason: str) -> dict[str, Any]:
        """构造只用于日志诊断、不反馈给模型的轨迹统计。"""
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

    def _discard(self, instance_id: str) -> None:
        """基础设施异常时丢弃环境；该 rollout 应重试而不是用于训练。"""
        state = self.states.pop(instance_id, None)
        if isinstance(state, AppWorldWorkerClient):
            state.close()
        elif state:
            self._close(state)

    @staticmethod
    def _close(state: RolloutState) -> None:
        """集中关闭 APPWorld，避免异常路径泄漏环境资源。"""
        try:
            state.world.close()
        except Exception as error:
            logger.warning("Failed to close APPWorld instance: %s", error)
