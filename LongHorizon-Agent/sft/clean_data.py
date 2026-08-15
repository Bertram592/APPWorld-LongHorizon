#!/usr/bin/env python3
"""Clean APPWorld successful trajectories into turn-level SFT samples."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


FAILURE_PATTERNS = {
    "execution_failed": r"Execution failed|Traceback",
    "missing_api": r"No API named|API not found",
    "python_error": (
        r"\b(?:KeyError|SyntaxError|NameError|TypeError|ValueError|"
        r"AttributeError):"
    ),
    "auth_error": r"Unauthorized|Invalid credentials|authentication failed",
    "validation_error": r"Validation error|field required|invalid parameter",
    "http_error": r"Response status code is\s*[45]\d\d",
}

BAD_FORMAT_MARKERS = ("```", "<tool_call", "</tool_call", "<code>", "</code>")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def percentile(values: list[int], ratio: float) -> int:
    values = sorted(values)
    return values[round((len(values) - 1) * ratio)] if values else 0


def get_drop_reasons(
    code: str,
    observation: str,
    finish_reason: str | None,
    token_count: int,
    max_tokens: int,
    max_chars: int,
) -> list[str]:
    reasons = []

    # API documentation may quote possible HTTP/validation errors.  Only apply
    # those broad patterns to normal tool actions.
    for name, pattern in FAILURE_PATTERNS.items():
        if "apis.api_docs." in code and name in {
            "auth_error",
            "validation_error",
            "http_error",
        }:
            continue
        if re.search(pattern, observation, flags=re.IGNORECASE):
            reasons.append(name)

    if not code:
        reasons.append("empty_action")
    elif any(marker in code for marker in BAD_FORMAT_MARKERS):
        reasons.append("invalid_format")
    elif re.match(r"^\s*execute\s*\(", code):
        reasons.append("execute_wrapper")
    else:
        try:
            compile(code, "<appworld-action>", "exec")
        except SyntaxError:
            reasons.append("compile_error")

    if token_count > max_tokens:
        reasons.append("too_many_tokens")
    if len(code) > max_chars:
        reasons.append("too_many_chars")
    if finish_reason is not None and finish_reason != "stop":
        reasons.append(f"finish_reason_{finish_reason}")

    return sorted(set(reasons))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-action-tokens", type=int, default=2048)
    parser.add_argument("--max-action-chars", type=int, default=6000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    trajectories = read_jsonl(Path(args.input))

    clean_rows = []
    dropped_rows = []
    reason_counts: Counter[str] = Counter()
    token_lengths = []
    all_tasks = set()
    kept_tasks = set()
    total_actions = 0

    for trajectory in trajectories:
        if not trajectory.get("success"):
            continue

        task_id = trajectory["task_id"]
        messages = trajectory["messages"]
        finish_reasons = trajectory.get("finish_reasons", [])
        all_tasks.add(task_id)
        turn_id = 0

        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue

            code = message.get("content", "").strip()
            observation = ""
            if index + 1 < len(messages) and messages[index + 1]["role"] == "user":
                observation = messages[index + 1].get("content", "")

            finish_reason = (
                finish_reasons[turn_id] if turn_id < len(finish_reasons) else None
            )
            token_count = len(tokenizer(code, add_special_tokens=False).input_ids)
            reasons = get_drop_reasons(
                code,
                observation,
                finish_reason,
                token_count,
                args.max_action_tokens,
                args.max_action_chars,
            )

            metadata = {
                "task_id": task_id,
                "rollout_id": trajectory.get("rollout_id"),
                "turn_id": turn_id,
                "temperature": trajectory.get("temperature"),
                "source": trajectory.get("source"),
                "action_tokens": token_count,
            }
            total_actions += 1
            token_lengths.append(token_count)

            if reasons:
                reason_counts.update(reasons)
                dropped_rows.append(
                    {
                        "metadata": metadata,
                        "drop_reasons": reasons,
                        "assistant_action": code,
                        "following_observation": observation,
                    }
                )
            else:
                # Keep the original prefix.  A correction target still sees
                # the failed action and its observation in its history.
                clean_rows.append(
                    {
                        "messages": messages[: index + 1],
                        "loss_policy": "last_assistant_action_only",
                        "metadata": metadata,
                    }
                )
                kept_tasks.add(task_id)

            turn_id += 1

    report = {
        "trajectories": len(trajectories),
        "total_actions": total_actions,
        "kept_actions": len(clean_rows),
        "dropped_actions": len(dropped_rows),
        "dropped_fraction": len(dropped_rows) / total_actions,
        "drop_reason_counts": dict(reason_counts),
        "token_length": {
            "p50": percentile(token_lengths, 0.50),
            "p95": percentile(token_lengths, 0.95),
            "p99": percentile(token_lengths, 0.99),
            "max": max(token_lengths),
        },
        "task_coverage": {
            "input_tasks": len(all_tasks),
            "kept_tasks": len(kept_tasks),
            "tasks_without_targets": sorted(all_tasks - kept_tasks),
        },
    }

    write_jsonl(output_dir / "sft_turns_clean.jsonl", clean_rows)
    write_jsonl(output_dir / "dropped_sft_turns.jsonl", dropped_rows)
    (output_dir / "clean_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
