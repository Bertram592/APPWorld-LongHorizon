"""Build APPWorld train/dev parquet files for veRL multi-turn GRPO.

Each row is one APPWorld task. veRL expands it at rollout time with
actor_rollout_ref.rollout.n. The prompt uses the same raw Python code-agent
contract as SFT/eval, and extra_info.interaction_kwargs routes each sample to
AppWorldInteraction.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_APPWORLD_ROOT = Path("/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld")
DEFAULT_PROMPT_FILE = (
    Path(__file__).resolve().parents[1] / "eval" / "appworld_raw_code_agent_prompt.txt"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data"
INTERACTION_NAME = "appworld"


def read_task_ids(appworld_root: Path, split: str) -> list[str]:
    path = appworld_root / "data" / "datasets" / f"{split}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_specs(appworld_root: Path, task_id: str) -> dict[str, Any]:
    path = appworld_root / "data" / "tasks" / task_id / "specs.json"
    return json.loads(path.read_text(encoding="utf-8"))


def display_datetime(value: str) -> str:
    return value.replace("T", " ")


def render_prompt(template: str, specs: dict[str, Any]) -> list[dict[str, str]]:
    instruction = specs["instruction"]
    text = template.replace("{{ instruction }}", instruction)
    text = text.replace("{{instruction}}", instruction)
    text = re.sub(
        r"Current datetime:\s*[^\n]+",
        f"Current datetime: {display_datetime(specs['datetime'])}",
        text,
        count=1,
    )

    if text.startswith("SYSTEM:\n") and "\nUSER:\n" in text:
        system_text, user_text = text[len("SYSTEM:\n") :].split("\nUSER:\n", 1)
        return [
            {"role": "system", "content": system_text.strip()},
            {"role": "user", "content": user_text.strip()},
        ]
    if text.startswith("USER:\n"):
        return [{"role": "user", "content": text[len("USER:\n") :].strip()}]
    return [{"role": "user", "content": text.strip()}]


def build_rows(
    appworld_root: Path,
    task_ids: list[str],
    split: str,
    prompt_template: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, task_id in enumerate(task_ids):
        specs = read_specs(appworld_root, task_id)
        prompt = render_prompt(prompt_template, specs)
        rows.append(
            {
                "prompt": prompt,
                "data_source": INTERACTION_NAME,
                "ability": INTERACTION_NAME,
                "reward_model": {"ground_truth": ""},
                "extra_info": {
                    "index": index,
                    "task_id": task_id,
                    "split": split,
                    "datetime": specs["datetime"],
                    "instruction": specs["instruction"],
                    "interaction_kwargs": {
                        "name": INTERACTION_NAME,
                        "task_id": task_id,
                    },
                },
            }
        )
    return rows


def write_parquet(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build APPWorld GRPO parquet files")
    parser.add_argument("--appworld-root", type=Path, default=DEFAULT_APPWORLD_ROOT)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="dev")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-train", type=Path)
    parser.add_argument("--output-val", type=Path)
    parser.add_argument("--train-max-samples", type=int, default=-1)
    parser.add_argument("--val-max-samples", type=int, default=-1)
    args = parser.parse_args()

    appworld_root = args.appworld_root.expanduser().resolve()
    prompt_template = args.prompt_file.expanduser().read_text(encoding="utf-8")

    train_task_ids = read_task_ids(appworld_root, args.train_split)
    val_task_ids = read_task_ids(appworld_root, args.val_split)
    if args.train_max_samples > 0:
        train_task_ids = train_task_ids[: args.train_max_samples]
    if args.val_max_samples > 0:
        val_task_ids = val_task_ids[: args.val_max_samples]

    train_rows = build_rows(appworld_root, train_task_ids, args.train_split, prompt_template)
    val_rows = build_rows(appworld_root, val_task_ids, args.val_split, prompt_template)

    output_dir = args.output_dir.expanduser().resolve()
    train_path = args.output_train or output_dir / f"appworld_{args.train_split}.parquet"
    val_path = args.output_val or output_dir / f"appworld_{args.val_split}.parquet"
    write_parquet(train_rows, train_path)
    write_parquet(val_rows, val_path)

    metadata = {
        "appworld_root": str(appworld_root),
        "prompt_file": str(args.prompt_file.expanduser().resolve()),
        "interaction_name": INTERACTION_NAME,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_task_ids": train_task_ids,
        "val_task_ids": val_task_ids,
    }
    metadata_path = output_dir / "appworld_grpo_parquet_metadata.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Train: {len(train_rows)} rows -> {train_path}")
    print(f"Val:   {len(val_rows)} rows -> {val_path}")
    print(f"Meta:  {metadata_path}")


if __name__ == "__main__":
    main()
