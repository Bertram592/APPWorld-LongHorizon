#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/vast/home/ym56kacy/skill/verl-search-src
APPWORLD_ROOT="$ROOT/appworld"
PYTHON=/mnt/vast/home/ym56kacy/miniconda3/envs/appworld/bin/python
SCRIPT="$ROOT/LongHorizon-Agent/sft/collect_sft_data.py"
OUTPUT_DIR="$ROOT/LongHorizon-Agent/sft/sft_data"

TARGET_SUCCESSFUL="${TARGET_SUCCESSFUL:-600}"
ROLLOUTS_PER_TASK="${ROLLOUTS_PER_TASK:-16}"
MAX_TURNS="${MAX_TURNS:-50}"
NUM_WORKERS="${NUM_WORKERS:-8}"

if [[ -d "$OUTPUT_DIR" ]]; then
  backup_dir="${OUTPUT_DIR}_backup_$(date +%Y%m%d_%H%M%S)"
  mv "$OUTPUT_DIR" "$backup_dir"
  echo "Backed up existing output dir to: $backup_dir"
fi

mkdir -p "$OUTPUT_DIR"

export PYTHONNOUSERSITE=1
export APPWORLD_ROOT

"$PYTHON" "$SCRIPT" \
  --appworld-root "$APPWORLD_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --target-successful "$TARGET_SUCCESSFUL" \
  --rollouts-per-task "$ROLLOUTS_PER_TASK" \
  --max-turns "$MAX_TURNS" \
  --num-workers "$NUM_WORKERS"
