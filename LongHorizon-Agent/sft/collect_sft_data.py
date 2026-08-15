"""Collect verifier-filtered APPWorld code-agent trajectories.

For every rollout, a teacher model repeatedly generates one Python code action,
AppWorld executes it in its stateful REPL, and the execution output is returned
to the teacher.  Only complete trajectories accepted by the AppWorld verifier
are converted to turn-level SFT examples.

Outputs:
  rollouts/<task_id>/rollout_XX.json  raw record used by --resume
  successful_trajectories.jsonl      full verifier-passed trajectories
  sft_turns.jsonl                    one current-code target per row
  summary.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from urllib3.exceptions import SystemTimeWarning


SYSTEM_PROMPT = """You are an autonomous coding agent in APPWorld.

You are NOT in function-calling mode. There are no external chat tools
available to you. The only valid action is to write Python source code that
will be executed in a stateful APPWorld Python REPL.

Output contract:
- Return only raw Python source code.
- Do not wrap the code in Markdown fences.
- Do not output JSON, XML, prose, reasoning, comments about your plan, or any
  native tool-call markup.
- Never output chat tool-call tags, XML-like tags, angle-bracket markup, or
  execute(...). The first non-space character of your response must be a valid
  Python token such as a letter, underscore, quote, digit, parenthesis, or #.
- Do not import apis. The variable apis already exists in the REPL.
- Variables persist across turns, so reuse values from previous executions.
- Print any intermediate values that you need to inspect.

APPWorld API usage:
- Call APIs as Python functions: apis.<app_name>.<api_name>(...).
- Inspect documentation with apis.api_docs.search_api_docs(...),
  apis.api_docs.show_api_descriptions(...), or
  apis.api_docs.show_api_doc(...).
- Use apis.supervisor.show_profile() and
  apis.supervisor.show_account_passwords() to get account information.
- Log in before calling authenticated APIs.
- Finish with apis.supervisor.complete_task(status="success", answer=...) for
  question tasks, or apis.supervisor.complete_task(status="success") for action
  tasks.

Correct response example:
profile = apis.supervisor.show_profile()
passwords = apis.supervisor.show_account_passwords()
print(profile)
print(passwords)
"""


@dataclass(frozen=True)
class WorkerConfig:
    appworld_root: str
    base_url: str
    api_key: str
    model: str
    output_prefix: str
    max_turns: int
    max_tokens: int
    top_p: float
    request_timeout: float


@dataclass(frozen=True)
class RolloutJob:
    task_id: str
    rollout_id: int
    temperature: float
    seed: int


_CONFIG: WorkerConfig | None = None
BAD_ACTION_MARKERS = (
    "<|tool_call",
    "<tool_call",
    "</tool_call",
    "<|function_calls",
    "</|function_calls",
    "<|invoke",
    "</invoke",
    "<parameter",
    "</parameter",
    "<function",
    "</function>",
    "execute(",
)
FORMAT_RETRY_PREFIX = "Your previous response was rejected before execution because "
INVALID_ACTION_OBSERVATION_PREFIX = "Execution output:\nInvalid action format:"


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def chat_completions_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return urljoin(base_url + "/", "chat/completions")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_code(text: str) -> str:
    """Accept the occasional fenced answer while storing only executed code."""
    text = text.strip()
    match = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def invalid_code_reason(code: str) -> str | None:
    if not code.strip():
        return "The response was empty."
    lowered = code.lower()
    if any(marker in lowered for marker in BAD_ACTION_MARKERS) or code.lstrip().startswith("<"):
        return (
            "The response used native tool-calling markup. APPWorld requires "
            "plain executable Python code using apis.<app>.<api>(...)."
        )
    try:
        compile(code, "<teacher-action>", "exec")
    except SyntaxError as exc:
        return f"The response was not valid Python: {exc.msg}."
    return None


def is_bad_assistant_action(message: dict[str, Any]) -> bool:
    if message.get("role") != "assistant":
        return False
    content = message.get("content") or ""
    if invalid_code_reason(content):
        return True
    return False


def is_format_retry_message(message: dict[str, Any]) -> bool:
    if message.get("role") != "user":
        return False
    return (message.get("content") or "").startswith(FORMAT_RETRY_PREFIX)


def is_invalid_action_observation(message: dict[str, Any]) -> bool:
    if message.get("role") != "user":
        return False
    return (message.get("content") or "").startswith(INVALID_ACTION_OBSERVATION_PREFIX)


def clean_messages_for_sft(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cleaned: list[dict[str, Any]] = []
    stats = {
        "removed_bad_assistant_actions": 0,
        "removed_format_retry_messages": 0,
        "removed_invalid_action_observations": 0,
        "removed_empty_messages": 0,
    }
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            stats["removed_empty_messages"] += 1
            continue
        if not content.strip():
            stats["removed_empty_messages"] += 1
            continue
        if is_bad_assistant_action(message):
            stats["removed_bad_assistant_actions"] += 1
            continue
        if is_format_retry_message(message):
            stats["removed_format_retry_messages"] += 1
            continue
        if is_invalid_action_observation(message):
            stats["removed_invalid_action_observations"] += 1
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned, stats


def clean_record_for_sft(record: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, int]]:
    messages, stats = clean_messages_for_sft(record.get("messages", []))
    num_actions = sum(message["role"] == "assistant" for message in messages)
    if num_actions == 0:
        stats["dropped_empty_trajectories"] = 1
        return None, stats
    stats["dropped_empty_trajectories"] = 0
    cleaned = dict(record)
    cleaned["messages"] = messages
    cleaned["num_code_actions"] = num_actions
    cleaned["raw_num_code_actions"] = record.get("num_code_actions", 0)
    cleaned["quality_filter"] = stats
    return cleaned, stats


def make_user_message(task: Any) -> str:
    return f"Current datetime: {task.datetime}\nTask: {task.instruction}"


def _worker_init(config: dict[str, Any]) -> None:
    global _CONFIG
    _CONFIG = WorkerConfig(**config)
    os.environ["APPWORLD_ROOT"] = _CONFIG.appworld_root


def request_chat_completion(
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
) -> str:
    assert _CONFIG is not None
    headers = {"Content-Type": "application/json"}
    if _CONFIG.api_key:
        headers["Authorization"] = f"Bearer {_CONFIG.api_key}"
    payload: dict[str, Any] = {
        "model": _CONFIG.model,
        "messages": messages,
        "temperature": temperature,
        "top_p": _CONFIG.top_p,
        "max_tokens": _CONFIG.max_tokens,
        "seed": seed,
        "tools": [],
        "tool_choice": "none",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SystemTimeWarning)
        response = requests.post(
            chat_completions_url(_CONFIG.base_url),
            headers=headers,
            json=payload,
            timeout=_CONFIG.request_timeout,
        )
    if response.status_code >= 400:
        raise RuntimeError(
            f"chat completion failed: status={response.status_code}, body={response.text[:2000]}"
        )
    body = response.json()
    try:
        return body["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected chat completion response: {body}") from exc


def collect_rollout(job_dict: dict[str, Any]) -> dict[str, Any]:
    from appworld import AppWorld

    assert _CONFIG is not None
    job = RolloutJob(**job_dict)
    experiment_name = (
        f"{_CONFIG.output_prefix}/{job.task_id}/rollout_{job.rollout_id:02d}"
    )

    messages: list[dict[str, str]] = []
    evaluation: dict[str, Any] | None = None
    success = False
    error: str | None = None
    try:
        with AppWorld(task_id=job.task_id, experiment_name=experiment_name) as world:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_message(world.task)},
            ]

            for turn_id in range(_CONFIG.max_turns):
                code = clean_code(
                    request_chat_completion(
                        messages=messages,
                        temperature=job.temperature,
                        seed=job.seed + turn_id,
                    )
                )

                reason = invalid_code_reason(code)
                if reason:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response was rejected before execution because "
                                f"{reason} Do not repeat it. Reply again with raw Python only, "
                                "for example:\n"
                                "docs = apis.api_docs.search_api_docs(query=\"spotify\", page_limit=5)\n"
                                "print(docs)"
                            ),
                        }
                    )
                    continue

                messages.append({"role": "assistant", "content": code})
                observation = world.execute(code)
                messages.append(
                    {"role": "user", "content": f"Execution output:\n{observation}"}
                )
                if world.task_completed():
                    break

            evaluation = world.evaluate().to_dict()
            success = bool(evaluation["success"]) and world.task_completed()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return {
        "source": "online_teacher_appworld_code_action",
        "task_id": job.task_id,
        "rollout_id": job.rollout_id,
        "temperature": job.temperature,
        "seed": job.seed,
        "model": _CONFIG.model,
        "success": success,
        "num_code_actions": sum(m["role"] == "assistant" for m in messages),
        "evaluation": evaluation,
        "error": error,
        "messages": messages,
    }


def rollout_path(output_dir: Path, task_id: str, rollout_id: int) -> Path:
    safe_task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)
    return output_dir / "rollouts" / safe_task_id / f"rollout_{rollout_id:02d}.json"


def make_sft_turns(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Use the full prior interaction to supervise each current code action."""
    rows = []
    for message_index, message in enumerate(record["messages"]):
        if message["role"] != "assistant":
            continue
        if is_bad_assistant_action(message):
            continue
        rows.append(
            {
                "messages": record["messages"][: message_index + 1],
                "loss_policy": "last_assistant_action_only",
                "metadata": {
                    "task_id": record["task_id"],
                    "rollout_id": record["rollout_id"],
                    "turn_id": len(rows),
                    "temperature": record["temperature"],
                    "source": record["source"],
                },
            }
        )
    return rows


def parse_temperatures(text: str) -> list[float]:
    return [float(value.strip()) for value in text.split(",")]


def select_tasks(task_ids: list[str], selection: str | None) -> list[str]:
    if not selection:
        return task_ids
    if re.fullmatch(r"\d+:\d+", selection):
        start, end = map(int, selection.split(":"))
        return task_ids[start:end]
    selected = {item.strip() for item in selection.split(",")}
    return [task_id for task_id in task_ids if task_id in selected]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--appworld-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument(
        "--base-url",
        default=env_first(
            "OPENAI_BASE_URL",
            default="https://api.openai-proxy.org/v1",
        ),
        help="OpenAI-compatible base URL. Can also use QWEN_BASE_URL/DASHSCOPE_BASE_URL/OPENAI_BASE_URL.",
    )
    parser.add_argument(
        "--api-key",
        default="sk-heAY9kxiEQ3kxsp6GSAYz20q73nG39O4PNPakdreyRbcqVXu",
        # help="API key. Can also use QWEN_API_KEY/DASHSCOPE_API_KEY/OPENAI_API_KEY.",
    )
    parser.add_argument("--rollouts-per-task", type=int, default=16)
    parser.add_argument("--target-successful", type=int, default=600)
    parser.add_argument("--temperatures", default="0.2,0.6,0.9,1.0")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--tasks", default=None, help="Task IDs or an index slice, e.g. 0:2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError(
            "Missing API key. Pass --api-key or set QWEN_API_KEY, DASHSCOPE_API_KEY, or OPENAI_API_KEY."
        )

    appworld_root = Path(args.appworld_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["APPWORLD_ROOT"] = str(appworld_root)

    from appworld import load_task_ids

    task_ids = select_tasks(list(load_task_ids("train")), args.tasks)
    temperatures = parse_temperatures(args.temperatures)
    config = WorkerConfig(
        appworld_root=str(appworld_root),
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        output_prefix="awt_code_teacher",
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        request_timeout=args.request_timeout,
    )

    jobs: list[RolloutJob] = []
    records: list[dict[str, Any]] = []
    for task_index, task_id in enumerate(task_ids):
        for rollout_id in range(args.rollouts_per_task):
            path = rollout_path(output_dir, task_id, rollout_id)
            if args.resume and path.exists():
                records.append(read_json(path))
            else:
                jobs.append(
                    RolloutJob(
                        task_id=task_id,
                        rollout_id=rollout_id,
                        temperature=temperatures[rollout_id % len(temperatures)],
                        seed=args.seed + task_index * 1000 + rollout_id,
                    )
                )

    collected_clean_successes = sum(
        1
        for record in records
        if record["success"] and clean_record_for_sft(record)[0] is not None
    )
    if jobs and collected_clean_successes < args.target_successful:
        with ProcessPoolExecutor(
            max_workers=args.num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(asdict(config),),
        ) as executor:
            pending = {}
            job_iter = iter(jobs)

            def submit_next() -> bool:
                try:
                    next_job = next(job_iter)
                except StopIteration:
                    return False
                future = executor.submit(collect_rollout, asdict(next_job))
                pending[future] = next_job
                return True

            for _ in range(min(args.num_workers, len(jobs))):
                submit_next()

            completed = 0
            while pending and collected_clean_successes < args.target_successful:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    job = pending.pop(future)
                    try:
                        record = future.result()
                    except Exception as exc:
                        record = {
                            "source": "online_teacher_appworld_code_action",
                            "task_id": job.task_id,
                            "rollout_id": job.rollout_id,
                            "temperature": job.temperature,
                            "seed": job.seed,
                            "model": args.model,
                            "success": False,
                            "num_code_actions": 0,
                            "evaluation": None,
                            "error": f"WORKER_EXCEPTION: {type(exc).__name__}: {exc}",
                            "messages": [],
                        }
                    write_json(rollout_path(output_dir, job.task_id, job.rollout_id), record)
                    records.append(record)
                    if record["success"] and clean_record_for_sft(record)[0] is not None:
                        collected_clean_successes += 1
                    completed += 1
                    print(
                        f"[{completed}/{len(jobs)}] {job.task_id} r{job.rollout_id}: "
                        f"success={record['success']} actions={record['num_code_actions']} "
                        f"clean_successful={collected_clean_successes}/{args.target_successful}"
                    )
                while len(pending) < args.num_workers and collected_clean_successes < args.target_successful:
                    if not submit_next():
                        break

            for future in pending:
                future.cancel()

    records.sort(key=lambda row: (row["task_id"], row["rollout_id"]))
    successful = [record for record in records if record["success"]]
    num_successful_assistant_actions_before_filter = sum(
        sum(message.get("role") == "assistant" for message in record.get("messages", []))
        for record in successful
    )
    quality_stats = {
        "removed_bad_assistant_actions": 0,
        "removed_format_retry_messages": 0,
        "removed_invalid_action_observations": 0,
        "removed_empty_messages": 0,
        "dropped_empty_trajectories": 0,
    }
    cleaned_successful = []
    for record in successful:
        cleaned_record, record_stats = clean_record_for_sft(record)
        for key in quality_stats:
            quality_stats[key] += record_stats.get(key, 0)
        if cleaned_record is not None:
            cleaned_successful.append(cleaned_record)

    kept_successful = cleaned_successful[: args.target_successful]
    sft_turns = [row for record in kept_successful for row in make_sft_turns(record)]
    num_clean_assistant_actions = sum(
        sum(message.get("role") == "assistant" for message in record.get("messages", []))
        for record in cleaned_successful
    )

    write_jsonl(output_dir / "successful_trajectories.jsonl", kept_successful)
    write_jsonl(output_dir / "sft_turns.jsonl", sft_turns)
    write_json(
        output_dir / "summary.json",
        {
            "model": args.model,
            "base_url": args.base_url,
            "num_tasks": len(task_ids),
            "rollouts_per_task": args.rollouts_per_task,
            "num_rollouts": len(records),
            "target_successful_trajectories": args.target_successful,
            "num_successful_trajectories_collected": len(successful),
            "num_clean_successful_trajectories": len(cleaned_successful),
            "num_successful_trajectories_kept": len(kept_successful),
            "success_rate": len(successful) / len(records) if records else 0.0,
            "num_successful_assistant_actions_before_filter": num_successful_assistant_actions_before_filter,
            "num_clean_successful_assistant_actions": num_clean_assistant_actions,
            "num_sft_turns_dropped_by_filter": (
                num_successful_assistant_actions_before_filter - num_clean_assistant_actions
            ),
            "num_sft_turns": len(sft_turns),
            "quality_filter": quality_stats,
            "max_turns": args.max_turns,
            "temperatures": temperatures,
            "action_protocol": "one_python_code_action_per_turn",
            "api_protocol": "openai_compatible_chat_completions",
        },
    )

    print(f"successful trajectories: {len(kept_successful)}/{len(records)} kept")
    print(f"collected successes:     {len(successful)}")
    print(f"clean successes:         {len(cleaned_successful)}")
    print(f"SFT turn samples:        {len(sft_turns)}")
    print(
        "dropped SFT turns:       "
        f"{num_successful_assistant_actions_before_filter - num_clean_assistant_actions}"
    )
    print(f"quality filter:          {quality_stats}")
    print(f"output:                  {output_dir}")


if __name__ == "__main__":
    main()
