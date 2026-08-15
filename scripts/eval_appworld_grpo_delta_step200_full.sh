#!/usr/bin/env bash
#SBATCH --job-name=appworld-grpo-delta-step200-all
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --output=/mnt/vast/home/ym56kacy/skill/verl-search-src/logs/%x_%j.out
#SBATCH --error=/mnt/vast/home/ym56kacy/skill/verl-search-src/logs/%x_%j.err

set -euo pipefail

export DATASET=test_normal
export EXPERIMENT_NAME=appworld_grpo_delta_resp8192_step200_test_normal_rawobs_tok1024
export RUN_NAME="${EXPERIMENT_NAME}"

export CODE_AGENT_SCRIPT=/mnt/vast/home/ym56kacy/skill/verl-search-src/LongHorizon-Agent/eval/code_agent_few_shot.py
export LORA_ADAPTER_PATH=/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/appworld_grpo_delta_lora640_4gpu_20turn_g4_resp8192_200step_ckpt150_200_20260814_100908/global_step_200/actor/lora_adapter
export LORA_SERVED_MODEL_NAME=appworld_grpo_delta_resp8192_step200

export ACTION_FORMAT=raw
export PROMPT_FILE=/mnt/vast/home/ym56kacy/skill/verl-search-src/LongHorizon-Agent/eval/appworld_raw_code_agent_prompt.txt
export NUM_FEW_SHOT_EXAMPLES=0

export MAX_MODEL_LEN=24576
export MAX_TOKENS=1024
export MAX_PROMPT_TOKENS=22000
export MAX_OBSERVATION_CHARS=12000
export MAX_CONSECUTIVE_LENGTH=1
export MAX_CONSECUTIVE_EXECUTION_FAILURES=4
export MAX_REPEATED_ERROR=2
export TEMPERATURE=0.0
export EVALUATE=true
export RESUME=false

exec /mnt/vast/home/ym56kacy/skill/verl-search-src/scripts/few_shot.sh
