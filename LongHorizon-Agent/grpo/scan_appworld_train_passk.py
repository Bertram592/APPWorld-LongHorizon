#!/usr/bin/env python3
"""Scan APPWorld train tasks with SFT policy and build covered-task parquet."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "LongHorizon-Agent" / "eval"
sys.path.insert(0, str(EVAL_DIR))

from code_agent_few_shot import (  # noqa: E402
    install_safe_evaluator_trace_patch,
    load_latest_statuses,
    solve_task,
    trajectory_path,
)

from build_appworld_parquet import (  # noqa: E402
    DEFAULT_PROMPT_FILE,
    build_rows,
    read_specs,
    read_task_ids,
    write_parquet,
)


DEFAULT_APPWORLD_ROOT = Path("/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "LongHorizon-Agent" / "grpo" / "data" / "covered_scan"
DEFAULT_MODEL_PATH = (
    Path("/mnt/vast/workspaces/cot_pixel_prediction/skillf")
    / "models"
    / "Qwen3-4B-Instruct-2507"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="train")
    parser.add_argument("--pass-k", type=int, default=8)
    parser.add_argument("--pass-prefix", default="appworld_train_sft640_pass8")
    parser.add_argument("--appworld-root", type=Path, default=DEFAULT_APPWORLD_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model-name", default="appworld_qwen3_4b_lora_sft_clean_step640_passk")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--model-max-len", type=int, default=24576)
    parser.add_argument("--safety-tokens", type=int, default=1024)
    parser.add_argument("--max-prompt-tokens", type=int, default=22000)
    parser.add_argument("--max-observation-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-consecutive-failures", type=int, default=4)
    parser.add_argument("--max-repeated-error", type=int, default=2)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def scan_attempt(
    task_id: str,
    attempt: int,
    args_dict: dict[str, Any],
    prompt_budget: int,
) -> dict[str, Any]:
    from appworld import AppWorld, update_root
    from openai import OpenAI
    from tokenizers import Tokenizer

    args = argparse.Namespace(**copy.deepcopy(args_dict))
    args.experiment_name = f"{args.pass_prefix}_sample{attempt:02d}"
    args.seed = args.seed + attempt
    root = Path(args.appworld_root).resolve()
    update_root(str(root))

    tokenizer_file = Path(args.tokenizer_path)
    if tokenizer_file.is_dir():
        tokenizer_file = tokenizer_file / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.request_timeout)

    summary_path = root / "experiments" / "outputs" / args.experiment_name / "run_summary.jsonl"
    if args.resume:
        latest = load_latest_statuses(summary_path)
        task_path = trajectory_path(root, args.experiment_name, task_id)
        if latest.get(task_id) in {"success", "agent_failure"} and task_path.exists():
            return {
                "task_id": task_id,
                "attempt": attempt,
                "experiment_name": args.experiment_name,
                "status": latest[task_id],
                "reason": "resume_skip",
            }

    try:
        result = solve_task(task_id, args, root, client, tokenizer, prompt_budget)
    except Exception as error:
        result = {
            "task_id": task_id,
            "status": "infra_error",
            "reason": f"{error.__class__.__name__}: {error}",
        }
    finally:
        AppWorld.close_all()

    result["attempt"] = attempt
    result["experiment_name"] = args.experiment_name
    append_jsonl(summary_path, result)
    return result


def evaluate_attempts(
    task_ids: list[str],
    pass_prefix: str,
    pass_k: int,
    appworld_root: Path,
    output_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    from appworld import AppWorld, evaluate_tasks, update_root

    install_safe_evaluator_trace_patch()
    update_root(str(appworld_root))
    per_task: dict[str, list[dict[str, Any]]] = {task_id: [] for task_id in task_ids}
    for attempt in range(pass_k):
        experiment_name = f"{pass_prefix}_sample{attempt:02d}"
        AppWorld.close_all()
        metrics = evaluate_tasks(
            task_ids=task_ids,
            experiment_name=experiment_name,
            suppress_errors=True,
            include_details=True,
            save_reports=True,
        )
        report_path = output_dir / f"{experiment_name}_evaluation.json"
        report_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        for task_id, details in metrics.get("individual", {}).items():
            passes = details.get("passes") or []
            num_tests = int(details.get("num_tests") or 0)
            per_task[task_id].append(
                {
                    "attempt": attempt,
                    "experiment_name": experiment_name,
                    "success": bool(details.get("success")),
                    "num_tests": num_tests,
                    "num_passes": len(passes),
                    "progress": (len(passes) / num_tests) if num_tests else 0.0,
                    "difficulty": details.get("difficulty"),
                }
            )
    return per_task


def write_outputs(
    args: argparse.Namespace,
    task_ids: list[str],
    per_task: dict[str, list[dict[str, Any]]],
) -> None:
    output_dir = args.output_dir.expanduser().resolve()
    appworld_root = args.appworld_root.expanduser().resolve()
    prompt_template = args.prompt_file.expanduser().read_text(encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        attempts = per_task.get(task_id, [])
        successes = sum(1 for item in attempts if item["success"])
        pass4_successes = sum(1 for item in attempts[:4] if item["success"])
        best_progress = max((item["progress"] for item in attempts), default=0.0)
        specs = read_specs(appworld_root, task_id)
        rows.append(
            {
                "task_id": task_id,
                "difficulty": specs.get("difficulty"),
                "pass_at_4_successes": pass4_successes,
                "pass_at_8_successes": successes,
                "covered_pass4": pass4_successes > 0,
                "covered_pass8": successes > 0,
                "best_progress": best_progress,
                "attempts": attempts,
            }
        )

    covered_pass4 = [row["task_id"] for row in rows if row["covered_pass4"]]
    covered_pass8 = [row["task_id"] for row in rows if row["covered_pass8"]]
    positive_progress = [row["task_id"] for row in rows if row["best_progress"] > 0]

    summary = {
        "dataset": args.dataset,
        "pass_k": args.pass_k,
        "num_tasks": len(task_ids),
        "num_rollouts": len(task_ids) * args.pass_k,
        "covered_pass4_count": len(covered_pass4),
        "covered_pass8_count": len(covered_pass8),
        "positive_progress_count": len(positive_progress),
        "covered_pass4_task_ids": covered_pass4,
        "covered_pass8_task_ids": covered_pass8,
        "positive_progress_task_ids": positive_progress,
        "run_results_path": str(output_dir / "attempt_run_results.jsonl"),
        "details_path": str(output_dir / "task_passk_details.json"),
    }

    (output_dir / "task_passk_details.json").write_text(
        json.dumps({"summary": summary, "tasks": rows}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (output_dir / "covered_pass4_task_ids.txt").write_text(
        "\n".join(covered_pass4) + ("\n" if covered_pass4 else ""),
        encoding="utf-8",
    )
    (output_dir / "covered_pass8_task_ids.txt").write_text(
        "\n".join(covered_pass8) + ("\n" if covered_pass8 else ""),
        encoding="utf-8",
    )
    (output_dir / "positive_progress_task_ids.txt").write_text(
        "\n".join(positive_progress) + ("\n" if positive_progress else ""),
        encoding="utf-8",
    )

    pd.DataFrame(rows).to_csv(output_dir / "task_passk_details.csv", index=False)

    parquet_dir = REPO_ROOT / "LongHorizon-Agent" / "grpo" / "data"
    pass4_rows = build_rows(appworld_root, covered_pass4, args.dataset, prompt_template)
    pass8_rows = build_rows(appworld_root, covered_pass8, args.dataset, prompt_template)
    write_parquet(pass4_rows, parquet_dir / "appworld_train_covered_pass4.parquet")
    write_parquet(pass8_rows, parquet_dir / "appworld_train_covered_pass8.parquet")

    parquet_meta = {
        "source_summary": str(output_dir / "summary.json"),
        "prompt_file": str(args.prompt_file.expanduser().resolve()),
        "appworld_root": str(appworld_root),
        "pass4_rows": len(pass4_rows),
        "pass8_rows": len(pass8_rows),
        "pass4_path": str(parquet_dir / "appworld_train_covered_pass4.parquet"),
        "pass8_path": str(parquet_dir / "appworld_train_covered_pass8.parquet"),
    }
    (parquet_dir / "appworld_train_covered_passk_metadata.json").write_text(
        json.dumps(parquet_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Covered pass@4 parquet: {parquet_dir / 'appworld_train_covered_pass4.parquet'}", flush=True)
    print(f"Covered pass@8 parquet: {parquet_dir / 'appworld_train_covered_pass8.parquet'}", flush=True)


def main() -> None:
    args = parse_args()
    if args.pass_k < 1:
        raise ValueError("--pass-k must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    appworld_root = args.appworld_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["APPWORLD_ROOT"] = str(appworld_root)
    os.environ["APPWORLD_CACHE"] = str(appworld_root / ".cache")

    from appworld import load_task_ids, update_root

    update_root(str(appworld_root))
    if args.task_id:
        task_ids = [args.task_id]
    else:
        task_ids = read_task_ids(appworld_root, args.dataset)
        if not task_ids:
            task_ids = list(load_task_ids(args.dataset))
        if args.max_tasks:
            task_ids = task_ids[: args.max_tasks]

    prompt_budget = min(
        args.max_prompt_tokens,
        args.model_max_len - args.max_tokens - args.safety_tokens,
    )
    if prompt_budget <= 0:
        raise ValueError("No prompt budget remains after completion and safety tokens")

    args_dict = vars(args)
    run_results_path = output_dir / "attempt_run_results.jsonl"
    futures: list[concurrent.futures.Future[dict[str, Any]]] = []
    started = time.monotonic()

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for attempt in range(args.pass_k):
            for task_id in task_ids:
                futures.append(executor.submit(scan_attempt, task_id, attempt, args_dict, prompt_budget))

        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            append_jsonl(run_results_path, result)
            print(
                json.dumps(
                    {
                        "finished": index,
                        "total": len(futures),
                        "task_id": result.get("task_id"),
                        "attempt": result.get("attempt"),
                        "status": result.get("status"),
                        "reason": result.get("reason"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    print(f"Rollout scan finished in {time.monotonic() - started:.1f}s", flush=True)
    per_task = evaluate_attempts(task_ids, args.pass_prefix, args.pass_k, appworld_root, output_dir)
    write_outputs(args, task_ids, per_task)


if __name__ == "__main__":
    main()
