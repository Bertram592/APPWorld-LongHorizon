#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/vast/home/ym56kacy/skill/verl-search-src
SFT_DIR="$ROOT/LongHorizon-Agent/sft"
PYTHON=/mnt/vast/home/ym56kacy/miniconda3/envs/search/bin/python
MODEL_PATH=/mnt/vast/workspaces/cot_pixel_prediction/skillf/models/Qwen3-4B-Instruct-2507
TRAIN_JSONL="${TRAIN_JSONL:-$SFT_DIR/sft_data/sft_turns_clean.jsonl}"

RUN_NAME="${RUN_NAME:-appworld_qwen3_4b_lora_sft_clean_24k_2epoch_save80}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/$RUN_NAME}"
CONFIG_PATH="${CONFIG_PATH:-$OUTPUT_DIR/train_config.yaml}"
LOG_DIR="$SFT_DIR/logs"

MAX_LENGTH="${MAX_LENGTH:-24576}"
MAX_STEPS="${MAX_STEPS:--1}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
LR="${LR:-2.0e-5}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

SLURM_TIME="${SLURM_TIME:-06:00:00}"
SLURM_GPUS="${SLURM_GPUS:-2}"
SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-32}"
SLURM_MEM="${SLURM_MEM:-240G}"
SLURM_JOB_NAME="${SLURM_JOB_NAME:-appworld-sft-clean-2epoch}"
SLURM_PARTITION="${SLURM_PARTITION:-short}"
APPWORLD_SWANLAB_PROJECT="${APPWORLD_SWANLAB_PROJECT:-appworld-sft}"
SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/swanlog}"
SAVE_STEPS="${SAVE_STEPS:-80}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-20}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  salloc_args=(
    --job-name="$SLURM_JOB_NAME"
    --time="$SLURM_TIME"
    --nodes=1
    --ntasks=1
    --cpus-per-task="$SLURM_CPUS_PER_TASK"
    --mem="$SLURM_MEM"
    --gres="gpu:h100:$SLURM_GPUS"
    --partition="$SLURM_PARTITION"
  )
  echo "Requesting interactive Slurm allocation: ${salloc_args[*]}"
  exec salloc "${salloc_args[@]}" bash "$0"
fi

if [[ -n "${SLURM_JOB_ID:-}" && "${SFT_INSIDE_SRUN:-0}" != "1" ]]; then
  echo "Launching training on allocated compute node with srun, job_id=$SLURM_JOB_ID"
  exec srun \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --gres="gpu:h100:$SLURM_GPUS" \
    env SFT_INSIDE_SRUN=1 bash "$0"
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

cat > "$CONFIG_PATH" <<YAML
model:
  name_or_path: $MODEL_PATH
  torch_dtype: bfloat16
  attn_impl: flash_attention_2

data:
  train_jsonl: $TRAIN_JSONL
  max_length: $MAX_LENGTH
  enable_thinking: false
  skip_overlength: true
  pad_to_multiple_of: 8

lora:
  enabled: true
  r: $LORA_R
  alpha: $LORA_ALPHA
  dropout: $LORA_DROPOUT
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

train:
  num_epochs: $NUM_EPOCHS
  max_steps: $MAX_STEPS
  per_device_batch_size: $PER_DEVICE_BATCH_SIZE
  grad_accum_steps: $GRAD_ACCUM_STEPS
  lr: $LR
  lr_scheduler: cosine
  warmup_ratio: 0.03
  weight_decay: 0.0
  max_grad_norm: 1.0
  bf16: true
  fp16: false
  gradient_checkpointing: true
  logging_steps: 1
  save_strategy: steps
  save_steps: $SAVE_STEPS
  save_total_limit: $SAVE_TOTAL_LIMIT
  eval_strategy: "no"
  report_to: swanlab
  run_name: $RUN_NAME
  swanlab_project: $APPWORLD_SWANLAB_PROJECT
  seed: 42
  dataloader_num_workers: 0
  optim: adamw_torch
  ddp_find_unused_parameters: false
  resume_from_checkpoint: ${RESUME_FROM_CHECKPOINT:-null}

output:
  dir: $OUTPUT_DIR
YAML

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SWANLAB_LOG_DIR

log_file="$LOG_DIR/${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "CONFIG=$CONFIG_PATH"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "CHECKPOINTS=$OUTPUT_DIR/checkpoint-*"
echo "LOG=$log_file"
echo "MAX_LENGTH=$MAX_LENGTH MAX_STEPS=$MAX_STEPS NUM_EPOCHS=$NUM_EPOCHS NPROC_PER_NODE=$NPROC_PER_NODE"
echo "RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-none}"
echo "SAVE_STEPS=$SAVE_STEPS SAVE_TOTAL_LIMIT=$SAVE_TOTAL_LIMIT"
echo "SWANLAB_PROJECT=$APPWORLD_SWANLAB_PROJECT"

cd "$ROOT"
"$PYTHON" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC_PER_NODE" \
  "$SFT_DIR/sft_train.py" \
  --config "$CONFIG_PATH" 2>&1 | tee "$log_file"
