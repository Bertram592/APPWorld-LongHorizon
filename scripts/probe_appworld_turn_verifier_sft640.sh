#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/mnt/vast/home/ym56kacy/skill/verl-search-src}
PYTHON=${PYTHON:-/mnt/vast/home/ym56kacy/miniconda3/envs/appworld-worker/bin/python}
APPWORLD_ROOT=${APPWORLD_ROOT:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld}

SOURCE_EXPERIMENT=${SOURCE_EXPERIMENT:-appworld_train_sft640_pass8_worker_20260812_193046_sample00}
PROBE_EXPERIMENT=${PROBE_EXPERIMENT:-${SOURCE_EXPERIMENT}_turn_verifier_probe}
MAX_TASKS=${MAX_TASKS:-30}
MAX_TURNS=${MAX_TURNS:-20}
TASK_ID=${TASK_ID:-}
TASK_IDS_FILE=${TASK_IDS_FILE:-}

export PYTHONPATH="$ROOT:$ROOT/LongHorizon-Agent:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export APPWORLD_ROOT
export APPWORLD_CACHE=${APPWORLD_CACHE:-$APPWORLD_ROOT/.cache}

cd "$ROOT"

ARGS=(
  --appworld-root "$APPWORLD_ROOT"
  --source-experiment "$SOURCE_EXPERIMENT"
  --probe-experiment "$PROBE_EXPERIMENT"
  --max-tasks "$MAX_TASKS"
  --max-turns "$MAX_TURNS"
)

if [[ -n "$TASK_ID" ]]; then
  ARGS+=(--task-id "$TASK_ID")
fi
if [[ -n "$TASK_IDS_FILE" ]]; then
  ARGS+=(--task-ids-file "$TASK_IDS_FILE")
fi

"$PYTHON" "$ROOT/LongHorizon-Agent/grpo/probe_appworld_turn_verifier.py" "${ARGS[@]}"
