#!/usr/bin/env python3
"""Replay fixed APPWorld trajectories and measure per-turn verifier signal.

This probe is intentionally read-only with respect to the source rollout:
it replays ``executed_code`` into a fresh APPWorld experiment and records
Phi(s_t), DeltaPhi, new/lost verifier requirements, and verifier latency.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any


DEFAULT_APPWORLD_ROOT = Path("/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld")
DEFAULT_SOURCE_EXPERIMENT = "appworld_train_sft640_pass8_worker_20260812_193046_sample00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="train")
    parser.add_argument("--appworld-root", type=Path, default=DEFAULT_APPWORLD_ROOT)
    parser.add_argument("--source-experiment", default=DEFAULT_SOURCE_EXPERIMENT)
    parser.add_argument(
        "--probe-experiment",
        default=f"{DEFAULT_SOURCE_EXPERIMENT}_turn_verifier_probe",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--task-ids-file", type=Path)
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def source_trajectory_path(root: Path, experiment: str, task_id: str) -> Path:
    return root / "experiments" / "outputs" / experiment / "agent_trajectories" / f"{task_id}.jsonl"


def requirement_key(item: dict[str, Any]) -> str:
    requirement = str(item.get("requirement") or "")
    label = str(item.get("label") or "")
    return f"{label}\n{requirement}" if label else requirement


def tracker_state(world: Any) -> tuple[dict[str, Any], float]:
    started = time.monotonic()
    tracker = world.evaluate(suppress_errors=True)
    elapsed = time.monotonic() - started
    data = tracker.to_dict() if hasattr(tracker, "to_dict") else dict(tracker)
    passes = data.get("passes") or []
    failures = data.get("failures", data.get("fails") or [])
    total = int(data.get("num_tests") or (len(passes) + len(failures)) or 0)
    passed = {requirement_key(item) for item in passes}
    failed = {requirement_key(item) for item in failures}
    state = {
        "success": bool(data.get("success", False)),
        "num_tests": total,
        "num_passes": len(passed),
        "num_failures": len(failed),
        "phi": (len(passed) / total) if total else 0.0,
        "passed": passed,
        "failed": failed,
        "passes": passes,
        "failures": failures,
    }
    return state, elapsed


def compact_requirements(keys: set[str], limit: int = 8) -> list[str]:
    values = sorted(keys)
    return values[:limit]


def task_ids_from_args(args: argparse.Namespace) -> list[str]:
    if args.task_id:
        return [args.task_id]
    if args.task_ids_file:
        return [
            line.strip()
            for line in args.task_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][: args.max_tasks if args.max_tasks else None]

    source_dir = (
        args.appworld_root
        / "experiments"
        / "outputs"
        / args.source_experiment
        / "agent_trajectories"
    )
    task_ids = sorted(path.stem for path in source_dir.glob("*.jsonl"))
    return task_ids[: args.max_tasks if args.max_tasks else None]


def replay_task(task_id: str, args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    from appworld import AppWorld

    source_path = source_trajectory_path(args.appworld_root, args.source_experiment, task_id)
    rows = read_jsonl(source_path)
    actions = [str(row.get("executed_code") or "").strip() for row in rows]
    actions = [action for action in actions if action]
    actions = actions[: args.max_turns]

    turn_path = output_dir / "turn_probe.jsonl"
    task_started = time.monotonic()
    verifier_seconds: list[float] = []
    raw_deltas: list[float] = []
    credit_deltas: list[float] = []
    positive_turns = negative_turns = nonzero_turns = 0

    with AppWorld(
        task_id=task_id,
        experiment_name=args.probe_experiment,
        max_interactions=max(args.max_turns, len(actions), 1),
        max_api_calls_per_interaction=1000,
        load_ground_truth=True,
        ground_truth_mode="minimal",
        timeout_seconds=100,
        raise_on_failure=False,
        raise_on_extra_parameters=True,
        random_seed=args.seed,
    ) as world:
        before, sec = tracker_state(world)
        verifier_seconds.append(sec)
        credited_passes = set(before["passed"])
        initial_phi = before["phi"]
        final_state = before

        for turn, action in enumerate(actions, 1):
            execute_started = time.monotonic()
            try:
                observation = str(world.execute(action))
                execution_error = False
            except Exception as error:
                observation = f"Execution failed: {type(error).__name__}: {error}"
                execution_error = True
            execute_seconds = time.monotonic() - execute_started

            after, sec = tracker_state(world)
            verifier_seconds.append(sec)
            final_state = after

            new_passes_raw = after["passed"] - before["passed"]
            lost_passes = before["passed"] - after["passed"]
            new_credit_passes = new_passes_raw - credited_passes
            credited_passes.update(new_credit_passes)

            total = max(int(after["num_tests"] or before["num_tests"] or 0), 1)
            raw_delta = float(after["phi"] - before["phi"])
            credit_delta = (len(new_credit_passes) - len(lost_passes)) / total
            raw_deltas.append(raw_delta)
            credit_deltas.append(credit_delta)

            if credit_delta > 0:
                positive_turns += 1
            if credit_delta < 0:
                negative_turns += 1
            if abs(credit_delta) > 1e-12:
                nonzero_turns += 1

            append_jsonl(
                turn_path,
                {
                    "task_id": task_id,
                    "turn": turn,
                    "source_experiment": args.source_experiment,
                    "probe_experiment": args.probe_experiment,
                    "phi_before": before["phi"],
                    "phi_after": after["phi"],
                    "delta_phi_raw": raw_delta,
                    "delta_phi_credit": credit_delta,
                    "num_tests": after["num_tests"],
                    "num_passes_before": before["num_passes"],
                    "num_passes_after": after["num_passes"],
                    "new_passes_raw_count": len(new_passes_raw),
                    "new_credit_passes_count": len(new_credit_passes),
                    "lost_passes_count": len(lost_passes),
                    "new_credit_passes": compact_requirements(new_credit_passes),
                    "lost_passes": compact_requirements(lost_passes),
                    "execution_error": execution_error,
                    "execute_seconds": round(execute_seconds, 4),
                    "verifier_seconds": round(sec, 4),
                    "action_chars": len(action),
                    "observation_chars": len(observation),
                    "completed": bool(world.task_completed()),
                    "verifier_success": after["success"],
                },
            )
            before = after

    turns = len(actions)
    summary = {
        "task_id": task_id,
        "source_experiment": args.source_experiment,
        "probe_experiment": args.probe_experiment,
        "turns": turns,
        "initial_phi": initial_phi,
        "final_phi": final_state["phi"],
        "verifier_success": final_state["success"],
        "positive_turns": positive_turns,
        "negative_turns": negative_turns,
        "nonzero_turns": nonzero_turns,
        "positive_turn_ratio": (positive_turns / turns) if turns else 0.0,
        "nonzero_turn_ratio": (nonzero_turns / turns) if turns else 0.0,
        "sum_delta_phi_raw": sum(raw_deltas),
        "sum_delta_phi_credit": sum(credit_deltas),
        "mean_verifier_seconds": statistics.fmean(verifier_seconds) if verifier_seconds else 0.0,
        "max_verifier_seconds": max(verifier_seconds) if verifier_seconds else 0.0,
        "duration_seconds": round(time.monotonic() - task_started, 3),
        "source_path": str(source_path),
    }
    append_jsonl(output_dir / "task_probe_summary.jsonl", summary)
    return summary


def aggregate(output_dir: Path, task_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    all_turns = sum(int(row["turns"]) for row in task_summaries)
    positive_turns = sum(int(row["positive_turns"]) for row in task_summaries)
    nonzero_turns = sum(int(row["nonzero_turns"]) for row in task_summaries)
    verifier_means = [float(row["mean_verifier_seconds"]) for row in task_summaries if row["turns"]]
    durations = [float(row["duration_seconds"]) for row in task_summaries]
    successes = sum(1 for row in task_summaries if row["verifier_success"])
    aggregate_row = {
        "num_tasks": len(task_summaries),
        "num_turns": all_turns,
        "successes": successes,
        "positive_turns": positive_turns,
        "nonzero_turns": nonzero_turns,
        "positive_turn_ratio": (positive_turns / all_turns) if all_turns else 0.0,
        "nonzero_turn_ratio": (nonzero_turns / all_turns) if all_turns else 0.0,
        "mean_task_seconds": statistics.fmean(durations) if durations else 0.0,
        "mean_verifier_seconds": statistics.fmean(verifier_means) if verifier_means else 0.0,
        "p50_verifier_seconds": statistics.median(verifier_means) if verifier_means else 0.0,
        "summary_path": str(output_dir / "task_probe_summary.jsonl"),
        "turn_path": str(output_dir / "turn_probe.jsonl"),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(aggregate_row, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return aggregate_row


def main() -> None:
    args = parse_args()
    args.appworld_root = args.appworld_root.expanduser().resolve()
    output_dir = args.output_dir or (
        args.appworld_root
        / "experiments"
        / "outputs"
        / args.probe_experiment
        / "probe"
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["APPWORLD_ROOT"] = str(args.appworld_root)
    os.environ["APPWORLD_CACHE"] = str(args.appworld_root / ".cache")

    from appworld import AppWorld, update_root

    update_root(str(args.appworld_root))
    task_ids = task_ids_from_args(args)
    if not task_ids:
        raise RuntimeError(
            f"No source trajectories found for experiment {args.source_experiment!r}"
        )

    summaries: list[dict[str, Any]] = []
    for index, task_id in enumerate(task_ids, 1):
        source_path = source_trajectory_path(args.appworld_root, args.source_experiment, task_id)
        if not source_path.exists():
            print(f"[{index}/{len(task_ids)}] skip missing {task_id}", flush=True)
            continue
        print(f"[{index}/{len(task_ids)}] probe {task_id}", flush=True)
        try:
            summary = replay_task(task_id, args, output_dir)
            summaries.append(summary)
            if args.print_every and index % args.print_every == 0:
                print(json.dumps(summary, ensure_ascii=False, default=str), flush=True)
        finally:
            AppWorld.close_all()

    aggregate_row = aggregate(output_dir, summaries)
    print(json.dumps(aggregate_row, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
