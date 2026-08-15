#!/usr/bin/env python3
"""Compact APPWorld 0.1.x evaluator for a local vLLM code agent."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are an autonomous coding agent in APPWorld.

Solve the user's task by writing Python code that runs in a stateful REPL.
Available APIs use the form apis.<app_name>.<api_name>(...). Use
apis.api_docs to inspect app and API documentation, and use apis.supervisor to
obtain the supervisor's account information when needed. Log in before calling
authenticated APIs. The REPL already provides the `apis` variable; use it
directly and do not import `apis` or import it from `appworld`. Print values that
you need to observe. Variables persist between execution turns. When the task is
finished, call
apis.supervisor.complete_task(), passing answer=... for question tasks.

Return exactly one directly executable Python code action per turn. Output only
raw Python source code: do not include prose, analysis, or Markdown fences.
"""

FAILURE_RE = re.compile(
    r"Execution failed|Traceback|No API named|API not found|"
    r"Response status code (?:is )?[45]\d\d|Failed to retrieve|"
    r"\b(?:Exception|TypeError|ValueError|KeyError|AttributeError|"
    r"NameError|SyntaxError|PermissionError|AuthenticationError):",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="test_normal")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument(
        "--appworld-root",
        default="/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=(
            "/mnt/vast/workspaces/cot_pixel_prediction/skillf/"
            "models/Qwen3-4B-Instruct-2507"
        ),
    )
    parser.add_argument("--model-name", default="Qwen3-4B-Instruct-2507")
    parser.add_argument("--prompt-file")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--model-max-len", type=int, default=24576)
    parser.add_argument("--safety-tokens", type=int, default=1024)
    parser.add_argument("--max-prompt-tokens", type=int, default=22000)
    parser.add_argument("--max-observation-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-consecutive-failures", type=int, default=6)
    parser.add_argument("--max-repeated-error", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--task-id")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-evaluate", action="store_true")
    return parser.parse_args()


def clean_code(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:python|py)?\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s*```$", "", text).strip()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def load_latest_statuses(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    latest: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("task_id") and row.get("status"):
                latest[row["task_id"]] = row["status"]
    return latest


def trajectory_path(root: Path, experiment: str, task_id: str) -> Path:
    return (
        root
        / "experiments"
        / "outputs"
        / experiment
        / "agent_trajectories"
        / f"{task_id}.jsonl"
    )


def chat_token_count(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    text = render_chat_messages(messages)
    return len(encode_ids(tokenizer, text))


def render_chat_messages(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for message in messages:
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def encode_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text)
    return encoded.ids if hasattr(encoded, "ids") else encoded


def decode_ids(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)


def build_initial_messages(args: argparse.Namespace, world: Any) -> list[dict[str, str]]:
    if not args.prompt_file:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current datetime: {world.task.datetime}\n"
                    f"Task: {world.task.instruction}"
                ),
            },
        ]

    template = Path(args.prompt_file).read_text(encoding="utf-8")
    template = template.replace("{{ instruction }}", world.task.instruction)
    template = template.replace("{{instruction}}", world.task.instruction)
    template = re.sub(
        r"Current datetime:\s*[^\n]+",
        f"Current datetime: {world.task.datetime}",
        template,
        count=1,
    )

    if template.startswith("SYSTEM:\n") and "\nUSER:\n" in template:
        system_text, user_text = template[len("SYSTEM:\n") :].split("\nUSER:\n", 1)
        return [
            {"role": "system", "content": system_text.strip()},
            {"role": "user", "content": user_text.strip()},
        ]
    if template.startswith("USER:\n"):
        return [{"role": "user", "content": template[len("USER:\n") :].strip()}]
    return [{"role": "user", "content": template.strip()}]


def shorten_text(tokenizer: Any, text: str, limit: int) -> str:
    ids = encode_ids(tokenizer, text)
    if len(ids) <= limit:
        return text
    head = max(1, limit * 3 // 4)
    tail = max(1, limit - head)
    return (
        decode_ids(tokenizer, ids[:head])
        + "\n[TRIMMED]\n"
        + decode_ids(tokenizer, ids[-tail:])
    )


def compact_history(
    messages: list[dict[str, str]],
    fixed_count: int,
    tokenizer: Any,
    budget: int,
) -> list[dict[str, str]]:
    """Keep the prompt and recent complete action-observation pairs."""
    fixed = copy.deepcopy(messages[:fixed_count])
    history = copy.deepcopy(messages[fixed_count:])

    if chat_token_count(tokenizer, fixed) > budget:
        raise ValueError("The fixed system/task prompt alone exceeds the prompt budget")

    while chat_token_count(tokenizer, fixed + history) > budget and len(history) > 4:
        history = history[2:]

    for observation_limit in (1024, 512, 256):
        if chat_token_count(tokenizer, fixed + history) <= budget:
            break
        for message in history:
            if message["role"] == "user" and message["content"].startswith(
                "Execution output:"
            ):
                message["content"] = shorten_text(
                    tokenizer, message["content"], observation_limit
                )

    while chat_token_count(tokenizer, fixed + history) > budget and len(history) > 2:
        history = history[2:]

    compacted = fixed + history
    actual = chat_token_count(tokenizer, compacted)
    if actual > budget:
        raise ValueError(f"Unable to compact prompt to {budget} tokens; got {actual}")
    return compacted


def is_context_error(error: Exception) -> bool:
    text = str(error).lower()
    return "maximum context length" in text or "reduce the length" in text


def call_model(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    retries: int,
) -> tuple[str, str]:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = response.choices[0]
            return choice.message.content or "", choice.finish_reason or "unknown"
        except Exception as error:
            if is_context_error(error):
                raise
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(5 * (attempt + 1), 15))
    raise RuntimeError(f"Model request failed after {retries} attempts: {last_error}")


def error_signature(observation: str) -> str:
    lines = [line.strip() for line in observation.splitlines() if line.strip()]
    return " | ".join(lines[-2:])[:500]


def install_safe_evaluator_trace_patch() -> None:
    import appworld.evaluator as evaluator

    def safe_build_fail_trace(exception: Exception) -> str:
        if hasattr(exception, "exception"):
            exception = exception.exception
        return "".join(
            traceback.format_exception(
                type(exception),
                exception,
                exception.__traceback__,
            )
        ).strip()

    evaluator.build_fail_trace = safe_build_fail_trace


def solve_task(
    task_id: str,
    args: argparse.Namespace,
    root: Path,
    client: Any,
    tokenizer: Any,
    prompt_budget: int,
) -> dict[str, Any]:
    from appworld import AppWorld

    path = trajectory_path(root, args.experiment_name, task_id)
    path.unlink(missing_ok=True)
    started = time.monotonic()
    status, reason, completed = "agent_failure", "max_turns", False
    consecutive_failures = repeated_errors = 0
    previous_error: str | None = None

    with AppWorld(
        task_id=task_id,
        experiment_name=args.experiment_name,
        max_interactions=args.max_turns,
        max_api_calls_per_interaction=1000,
        load_ground_truth=False,
        timeout_seconds=100,
        raise_on_failure=False,
        raise_on_extra_parameters=True,
        random_seed=args.seed,
    ) as world:
        messages = build_initial_messages(args, world)
        fixed_count = len(messages)

        for turn in range(1, args.max_turns + 1):
            turn_started = time.monotonic()
            request_messages = compact_history(
                messages, fixed_count, tokenizer, prompt_budget
            )
            prompt_tokens = chat_token_count(tokenizer, request_messages)

            try:
                response, finish_reason = call_model(
                    client,
                    args.model_name,
                    request_messages,
                    args.temperature,
                    args.max_tokens,
                    args.retries,
                )
            except Exception as first_error:
                if not is_context_error(first_error):
                    raise
                retry_budget = max(4096, prompt_budget - 4096)
                request_messages = compact_history(
                    messages, fixed_count, tokenizer, retry_budget
                )
                prompt_tokens = chat_token_count(tokenizer, request_messages)
                response, finish_reason = call_model(
                    client,
                    args.model_name,
                    request_messages,
                    args.temperature,
                    args.max_tokens,
                    1,
                )

            code = clean_code(response)
            executed_code = ""
            stop = False

            if finish_reason != "stop":
                observation = f"Generation stopped with finish_reason={finish_reason}."
                reason = f"finish_reason_{finish_reason}"
                stop = True
            elif not code:
                observation = "Execution failed: empty Python action."
            else:
                try:
                    compile(code, "<agent-action>", "exec")
                    executed_code = code
                    observation = str(world.execute(code))
                    completed = world.task_completed()
                except SyntaxError as error:
                    observation = f"Execution failed: {error.__class__.__name__}: {error}"

            failed = bool(FAILURE_RE.search(observation))
            if failed:
                consecutive_failures += 1
                signature = error_signature(observation)
                repeated_errors = repeated_errors + 1 if signature == previous_error else 1
                previous_error = signature
                if (
                    consecutive_failures >= args.max_consecutive_failures
                    or repeated_errors >= args.max_repeated_error
                ):
                    reason = "repeated_execution_failure"
                    stop = True
            else:
                consecutive_failures = repeated_errors = 0
                previous_error = None

            if completed:
                status, reason, stop = "success", "task_completed", True

            append_jsonl(
                path,
                {
                    "task_id": task_id,
                    "turn": turn,
                    "model_response": response,
                    "executed_code": executed_code,
                    "environment_output": observation,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "history_trimmed": request_messages != messages,
                    "execution_failure": failed,
                    "completed": completed,
                    "turn_seconds": round(time.monotonic() - turn_started, 3),
                },
            )
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "turn": turn,
                        "completed": completed,
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "output": observation[:300],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

            # Never put a truncated generation into the next prompt.
            if stop:
                break
            messages.append({"role": "assistant", "content": code})
            observation = shorten_text(
                tokenizer, observation, args.max_observation_tokens
            )
            messages.append(
                {"role": "user", "content": f"Execution output:\n{observation}"}
            )

    return {
        "task_id": task_id,
        "status": status,
        "reason": reason,
        "turns": turn,
        "completed": completed,
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def main() -> None:
    args = parse_args()
    if args.max_turns < 1 or args.retries < 1:
        raise ValueError("max_turns and retries must be positive")

    prompt_budget = min(
        args.max_prompt_tokens,
        args.model_max_len - args.max_tokens - args.safety_tokens,
    )
    if prompt_budget <= 0:
        raise ValueError("No prompt budget remains after completion and safety tokens")

    root = Path(args.appworld_root).resolve()
    os.environ["APPWORLD_ROOT"] = str(root)
    os.environ["APPWORLD_CACHE"] = str(root / ".cache")

    from appworld import AppWorld, evaluate_dataset, evaluate_tasks, load_task_ids, update_root
    from openai import OpenAI
    from tokenizers import Tokenizer

    update_root(str(root))
    tokenizer_file = Path(args.tokenizer_path)
    if tokenizer_file.is_dir():
        tokenizer_file = tokenizer_file / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.request_timeout,
    )

    all_task_ids = list(load_task_ids(args.dataset))
    if args.task_id:
        task_ids = [args.task_id]
    else:
        task_ids = all_task_ids[: args.max_tasks] if args.max_tasks else all_task_ids

    output_dir = root / "experiments" / "outputs" / args.experiment_name
    summary_path = output_dir / "run_summary.jsonl"
    latest = load_latest_statuses(summary_path)

    for index, task_id in enumerate(task_ids, 1):
        task_path = trajectory_path(root, args.experiment_name, task_id)
        if (
            args.resume
            and latest.get(task_id) in {"success", "agent_failure"}
            and task_path.exists()
        ):
            print(f"[{index}/{len(task_ids)}] resume skip {task_id}", flush=True)
            continue
        print(f"[{index}/{len(task_ids)}] {task_id}", flush=True)
        try:
            result = solve_task(
                task_id, args, root, client, tokenizer, prompt_budget
            )
        except Exception as error:
            result = {
                "task_id": task_id,
                "status": "infra_error",
                "reason": f"{error.__class__.__name__}: {error}",
            }
            print(json.dumps(result, ensure_ascii=False), flush=True)
        finally:
            AppWorld.close_all()
        append_jsonl(summary_path, result)

    if args.no_evaluate:
        return

    latest = load_latest_statuses(summary_path)
    unfinished = [
        task_id
        for task_id in task_ids
        if latest.get(task_id) not in {"success", "agent_failure"}
    ]
    if unfinished:
        raise RuntimeError(
            f"{len(unfinished)} infrastructure-failed tasks must be rerun with --resume"
        )

    if task_ids == all_task_ids:
        install_safe_evaluator_trace_patch()
        evaluate_dataset(
            experiment_name=args.experiment_name,
            dataset_name=args.dataset,
            suppress_errors=True,
            include_details=True,
            aggregate_only=False,
            save_reports=True,
            print_report=True,
        )
    else:
        install_safe_evaluator_trace_patch()
        metrics = evaluate_tasks(
            task_ids=task_ids,
            experiment_name=args.experiment_name,
            suppress_errors=True,
            include_details=True,
            save_reports=True,
        )
        print(json.dumps(metrics, ensure_ascii=False, default=str, indent=2))


if __name__ == "__main__":
    main()
