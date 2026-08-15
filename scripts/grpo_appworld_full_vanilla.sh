#!/usr/bin/env bash
set -euo pipefail

# ---------- Project paths ----------
ROOT=${ROOT:-/mnt/vast/home/ym56kacy/skill/verl-search-src}
PYTHON=${PYTHON:-/mnt/vast/home/ym56kacy/miniconda3/envs/search/bin/python}

MODEL_PATH=${MODEL_PATH:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/models/Qwen3-4B-Instruct-2507}
LORA_ADAPTER_PATH=${LORA_ADAPTER_PATH:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/appworld_qwen3_4b_lora_sft_clean_24k_2epoch_save80/checkpoint-640}
TRAIN_FILE=${TRAIN_FILE:-$ROOT/LongHorizon-Agent/grpo/data/appworld_train.parquet}
VAL_FILE=${VAL_FILE:-$ROOT/LongHorizon-Agent/grpo/data/appworld_dev.parquet}
INTERACTION_CONFIG=${INTERACTION_CONFIG:-$ROOT/LongHorizon-Agent/envs/appworld_interaction.yaml}
REWARD_MANAGER_PATH=${REWARD_MANAGER_PATH:-$ROOT/LongHorizon-Agent/envs/appworld_reward.py}

# ---------- Experiment outputs ----------
ROLLOUT_N=${ROLLOUT_N:-4}
RUN_NAME=${RUN_NAME:-appworld_grpo_qwen3_4b_lora640_8gpu_20turn_g${ROLLOUT_N}_$(date +%Y%m%d_%H%M%S)}
LOG_DIR=${LOG_DIR:-$ROOT/logs}
OUTPUT_DIR=${OUTPUT_DIR:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/$RUN_NAME}
ROLLOUT_DUMP_DIR=${ROLLOUT_DUMP_DIR:-$LOG_DIR/$RUN_NAME/rollouts}
VALIDATION_DUMP_DIR=${VALIDATION_DUMP_DIR:-$LOG_DIR/$RUN_NAME/validation}
LOG_FILE=${LOG_FILE:-$LOG_DIR/${RUN_NAME}.log}
ENABLE_ROLLOUT_DUMP=${ENABLE_ROLLOUT_DUMP:-1}
TRACE_MAX_SAMPLES=${TRACE_MAX_SAMPLES:-1}

# ---------- Slurm: 8xH100, hard limit 10 hours ----------
SLURM_PARTITION=${SLURM_PARTITION:-all}
SLURM_TIME=${SLURM_TIME:-08:00:00}
SLURM_GPUS=${SLURM_GPUS:-8}
SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-64}
SLURM_MEM=${SLURM_MEM:-640G}

SLURM_NODELIST=${SLURM_NODELIST:-}
SLURM_JOB_NAME=${SLURM_JOB_NAME:-appworld-grpo-8gpu-20turn}
SRUN_GRES_SPEC=${SRUN_GRES_SPEC-gpu:h100:$SLURM_GPUS}

# ---------- GRPO workload ----------
# 2 prompts/step x 4 rollouts/prompt = 8 trajectories/step.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-2}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-30}
VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-30}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}
ROLLOUT_AGENT_WORKERS=${ROLLOUT_AGENT_WORKERS:-4}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-2}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.15}
ACTOR_LR=${ACTOR_LR:-1e-6}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-200}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-6}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:--1}
SAVE_STEPS=${SAVE_STEPS:-[100,150,200]}
TEST_STEPS=${TEST_STEPS:-[100,150,200]}
RAY_NUM_CPUS=${RAY_NUM_CPUS:-$SLURM_CPUS_PER_TASK}

PROJECT_NAME=${PROJECT_NAME:-appworld_grpo}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/swanlog}
SWANLAB_MODE=${SWANLAB_MODE:-cloud}

# ---------- Submit exactly once ----------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "$LOG_DIR"
  SUBMIT_LOG="$LOG_DIR/${RUN_NAME}_submit.log"

  echo "Submitting Slurm job: $RUN_NAME"
  echo "Submit log: $SUBMIT_LOG"

  NODELIST_ARGS=()
  if [[ -n "$SLURM_NODELIST" ]]; then
    NODELIST_ARGS=(--nodelist="$SLURM_NODELIST")
  fi

  sbatch \
    --job-name="$SLURM_JOB_NAME" \
    --partition="$SLURM_PARTITION" \
    "${NODELIST_ARGS[@]}" \
    --time="$SLURM_TIME" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --mem="$SLURM_MEM" \
    --gres="gpu:h100:$SLURM_GPUS" \
    --output="$LOG_DIR/%x_%j.out" \
    --export=ALL,RUN_NAME="$RUN_NAME" \
    "$0" 2>&1 | tee "$SUBMIT_LOG"

  exit 0
fi

count_allowed_cpus() {
  local cpu_list
  cpu_list=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
  awk -v list="$cpu_list" 'BEGIN {
    n = 0
    split(list, parts, ",")
    for (i in parts) {
      split(parts[i], bounds, "-")
      if (bounds[2] == "") {
        n += 1
      } else {
        n += bounds[2] - bounds[1] + 1
      }
    }
    print n
  }'
}

AVAILABLE_CPUS=$(count_allowed_cpus)
if (( AVAILABLE_CPUS < SLURM_CPUS_PER_TASK )); then
  echo "ERROR: current Slurm allocation exposes only $AVAILABLE_CPUS CPU(s), but this job needs $SLURM_CPUS_PER_TASK."
  echo "Submit this script from the login node, or request an allocation with --cpus-per-task=$SLURM_CPUS_PER_TASK."
  echo "Current job_id=${SLURM_JOB_ID:-none}; refusing to start 8-GPU APPWorld GRPO with too few CPUs."
  exit 1
fi

# Launch the training process inside the Slurm allocation exactly once.
if [[ "${APPWORLD_GRPO_INSIDE_SRUN:-0}" != "1" ]]; then
  echo "Launching training on job_id=$SLURM_JOB_ID"
  SRUN_GRES_ARGS=()
  if [[ -n "$SRUN_GRES_SPEC" ]]; then
    SRUN_GRES_ARGS=(--gres="$SRUN_GRES_SPEC")
  fi
  exec srun \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    "${SRUN_GRES_ARGS[@]}" \
    --cpu-bind=none \
    env APPWORLD_GRPO_INSIDE_SRUN=1 bash "$0"
fi

mkdir -p "$LOG_DIR" "$OUTPUT_DIR" "$VALIDATION_DUMP_DIR"

ROLLOUT_DATA_ARGS=()
if [[ "$ENABLE_ROLLOUT_DUMP" == "1" ]]; then
  mkdir -p "$ROLLOUT_DUMP_DIR"
  ROLLOUT_DATA_ARGS=(trainer.rollout_data_dir="$ROLLOUT_DUMP_DIR")
else
  ROLLOUT_DATA_ARGS=(trainer.rollout_data_dir=null)
fi

# ---------- Runtime environment ----------
export PYTHONPATH="$ROOT:$ROOT/LongHorizon-Agent:${PYTHONPATH:-}"
export PYTHONPATH="/mnt/vast/workspaces/cot_pixel_prediction/skillf/python_patches:$PYTHONPATH"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export APPWORLD_GRPO_HIDE_TORCHAO=1
export APPWORLD_GRPO_HIDE_DEEP_GEMM=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export VLLM_USE_DEEP_GEMM=0
export VLLM_SKIP_DEEP_GEMM_WARMUP=1
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export HYDRA_FULL_ERROR=1
export APPWORLD_ROOT=${APPWORLD_ROOT:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld}
export APPWORLD_CACHE=${APPWORLD_CACHE:-$APPWORLD_ROOT/.cache}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
export SWANLAB_LOG_DIR
export SWANLAB_MODE

cd "$ROOT"

echo "RUN_NAME=$RUN_NAME"
echo "LOG_FILE=$LOG_FILE"
echo "MODEL_PATH=$MODEL_PATH"
echo "LORA_ADAPTER_PATH=$LORA_ADAPTER_PATH"
echo "TRAIN_FILE=$TRAIN_FILE"
echo "VAL_FILE=$VAL_FILE"
echo "INTERACTION_CONFIG=$INTERACTION_CONFIG"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "ENABLE_ROLLOUT_DUMP=$ENABLE_ROLLOUT_DUMP ROLLOUT_DUMP_DIR=$ROLLOUT_DUMP_DIR TRACE_MAX_SAMPLES=$TRACE_MAX_SAMPLES"
echo "TOTAL_TRAINING_STEPS=$TOTAL_TRAINING_STEPS TOTAL_EPOCHS=$TOTAL_EPOCHS"
echo "SAVE_FREQ=$SAVE_FREQ SAVE_STEPS=$SAVE_STEPS TEST_FREQ=$TEST_FREQ TEST_STEPS=$TEST_STEPS"
echo "TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE ROLLOUT_N=$ROLLOUT_N TRAJECTORIES_PER_STEP=$((TRAIN_BATCH_SIZE * ROLLOUT_N))"
echo "ROLLOUT_AGENT_WORKERS=$ROLLOUT_AGENT_WORKERS ROLLOUT_MAX_NUM_SEQS=$ROLLOUT_MAX_NUM_SEQS ROLLOUT_GPU_MEMORY_UTILIZATION=$ROLLOUT_GPU_MEMORY_UTILIZATION"
echo "ACTOR_LR=$ACTOR_LR"
echo "ADV_ESTIMATOR=$ADV_ESTIMATOR"
echo "MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH MAX_MODEL_LEN=$MAX_MODEL_LEN"
echo "SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK AVAILABLE_CPUS=$AVAILABLE_CPUS RAY_NUM_CPUS=$RAY_NUM_CPUS SLURM_MEM=$SLURM_MEM"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

# The interaction YAML and rollout turn limits are both set to 20 turns.
"$PYTHON" -m verl.trainer.main_ppo \
  ray_kwargs.ray_init.num_cpus="$RAY_NUM_CPUS" \
  algorithm.adv_estimator="$ADV_ESTIMATOR" \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  algorithm.kl_ctrl.kl_coef=0 \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.val_batch_size="$VAL_BATCH_SIZE" \
  data.val_max_samples="$VAL_MAX_SAMPLES" \
  data.max_prompt_length="$MAX_PROMPT_LENGTH" \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  data.shuffle=True \
  data.seed=42 \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.tokenizer_path="$MODEL_PATH" \
  actor_rollout_ref.model.hf_config_path="$MODEL_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_shm=False \
  actor_rollout_ref.model.lora_rank=16 \
  actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.model.target_modules='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]' \
  actor_rollout_ref.model.lora_adapter_path="$LORA_ADAPTER_PATH" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$TRAIN_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.shuffle=False \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.actor.fsdp_config.dtype=bf16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.max_num_seqs="$ROLLOUT_MAX_NUM_SEQS" \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_user_turns=20 \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=20 \
  actor_rollout_ref.rollout.multi_turn.interaction_config_path="$INTERACTION_CONFIG" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path=null \
  actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=ignore_strippable \
  actor_rollout_ref.rollout.agent.num_workers="$ROLLOUT_AGENT_WORKERS" \
  actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
  actor_rollout_ref.rollout.trace.token2text=False \
  actor_rollout_ref.rollout.trace.max_samples_per_step_per_worker="$TRACE_MAX_SAMPLES" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=False \
  reward.reward_manager.source=importlib \
  reward.reward_manager.module.path="$REWARD_MANAGER_PATH" \
  reward.reward_manager.name=AppWorldTurnRewardManager \
  trainer.critic_warmup=0 \
  trainer.logger='["console","swanlab"]' \
  trainer.project_name="$PROJECT_NAME" \
  trainer.experiment_name="$RUN_NAME" \
  trainer.n_gpus_per_node="$SLURM_GPUS" \
  trainer.nnodes=1 \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.total_epochs="$TOTAL_EPOCHS" \
  trainer.val_before_train=False \
  trainer.test_freq="$TEST_FREQ" \
  trainer.save_freq="$SAVE_FREQ" \
  +trainer.test_steps="$TEST_STEPS" \
  +trainer.save_steps="$SAVE_STEPS" \
  trainer.max_actor_ckpt_to_keep=null \
  trainer.max_critic_ckpt_to_keep=null \
  trainer.default_local_dir="$OUTPUT_DIR" \
  "${ROLLOUT_DATA_ARGS[@]}" \
  trainer.validation_data_dir="$VALIDATION_DUMP_DIR" \
  2>&1 | tee "$LOG_FILE"
