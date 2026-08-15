#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/mnt/vast/home/ym56kacy/skill/verl-search-src}
SCRIPT_DIR=${SCRIPT_DIR:-$ROOT/scripts}

export TRAIN_FILE=${TRAIN_FILE:-$ROOT/LongHorizon-Agent/grpo/data/appworld_smoke5.parquet}
export VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
export INTERACTION_CONFIG=${INTERACTION_CONFIG:-$ROOT/LongHorizon-Agent/envs/appworld_interaction_delta.yaml}
export ADV_ESTIMATOR=${ADV_ESTIMATOR:-appworld_turn_grpo}

export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}

export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-2}
export VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-2}
export VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-2}
export ROLLOUT_N=${ROLLOUT_N:-2}
export ROLLOUT_AGENT_WORKERS=${ROLLOUT_AGENT_WORKERS:-2}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-4}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.20}

export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
export SAVE_FREQ=${SAVE_FREQ:--1}
export TEST_FREQ=${TEST_FREQ:--1}
export SAVE_STEPS=${SAVE_STEPS:-[]}
export TEST_STEPS=${TEST_STEPS:-[]}

export ENABLE_ROLLOUT_DUMP=${ENABLE_ROLLOUT_DUMP:-1}
export TRACE_MAX_SAMPLES=${TRACE_MAX_SAMPLES:-2}

export SLURM_PARTITION=${SLURM_PARTITION:-all}
export SLURM_TIME=${SLURM_TIME:-02:00:00}
export SLURM_GPUS=${SLURM_GPUS:-2}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-32}
export SLURM_MEM=${SLURM_MEM:-256G}
export SLURM_JOB_NAME=${SLURM_JOB_NAME:-appworld-grpo-delta-smoke}
export SRUN_GRES_SPEC=${SRUN_GRES_SPEC-gpu:h100:$SLURM_GPUS}
export RUN_NAME=${RUN_NAME:-appworld_grpo_delta_lora640_2gpu_20turn_g${ROLLOUT_N}_smoke_$(date +%Y%m%d_%H%M%S)}

exec bash "$SCRIPT_DIR/grpo_appworld_full_vanilla.sh"
