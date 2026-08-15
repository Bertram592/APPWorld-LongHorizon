#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/mnt/vast/home/ym56kacy/skill/verl-search-src}"
APPWORLD_ROOT="${APPWORLD_ROOT:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld}"
MODEL_PATH="${MODEL_PATH:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/models/Qwen3-4B-Instruct-2507}"
LORA_ADAPTER_PATH="${LORA_ADAPTER_PATH:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/checkpoint/appworld_qwen3_4b_lora_sft_clean_24k_2epoch_save80/checkpoint-640}"
SCAN_SCRIPT="${SCAN_SCRIPT:-${REPO_ROOT}/LongHorizon-Agent/grpo/scan_appworld_train_passk.py}"
PROMPT_FILE="${PROMPT_FILE:-${REPO_ROOT}/LongHorizon-Agent/eval/appworld_raw_code_agent_prompt.txt}"

APPWORLD_PY="${APPWORLD_PY:-/mnt/vast/home/ym56kacy/miniconda3/envs/appworld-worker/bin/python}"
VLLM_PY="${VLLM_PY:-/mnt/vast/home/ym56kacy/miniconda3/envs/search/bin/python}"

DATASET="${DATASET:-train}"
PASS_K="${PASS_K:-8}"
PASS_PREFIX="${PASS_PREFIX:-appworld_train_sft640_pass8_$(date +%Y%m%d_%H%M%S)}"
MAX_TASKS="${MAX_TASKS:-}"
TASK_ID="${TASK_ID:-}"
WORKERS="${WORKERS:-4}"
RESUME="${RESUME:-false}"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Instruct-2507}"
LORA_SERVED_MODEL_NAME="${LORA_SERVED_MODEL_NAME:-appworld_qwen3_4b_lora_sft_clean_step640_passk}"
ACTIVE_MODEL_NAME="${LORA_SERVED_MODEL_NAME}"

MAX_TURNS="${MAX_TURNS:-20}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-22000}"
MAX_OBSERVATION_TOKENS="${MAX_OBSERVATION_TOKENS:-2048}"
TEMPERATURE="${TEMPERATURE:-0.7}"
SEED="${SEED:-100}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
MAX_CONSECUTIVE_EXECUTION_FAILURES="${MAX_CONSECUTIVE_EXECUTION_FAILURES:-4}"
MAX_REPEATED_ERROR="${MAX_REPEATED_ERROR:-2}"

SLURM_PARTITION="${SLURM_PARTITION:-all}"
SLURM_TIME="${SLURM_TIME:-12:00:00}"
SLURM_GPUS="${SLURM_GPUS:-1}"
SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-16}"
SLURM_MEM="${SLURM_MEM:-128G}"
SLURM_NODELIST="${SLURM_NODELIST:-}"
SLURM_JOB_NAME="${SLURM_JOB_NAME:-appworld-train-pass8-sft640}"

LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/logs/appworld_passk}"
RUN_NAME="${RUN_NAME:-${PASS_PREFIX}}"
RUN_DIR="${RUN_DIR:-${LOG_ROOT}/${RUN_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/LongHorizon-Agent/grpo/data/covered_scan/${RUN_NAME}}"
API_KEY="${API_KEY:-EMPTY}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "${LOG_ROOT}"
  SUBMIT_LOG="${LOG_ROOT}/${RUN_NAME}_submit.log"
  NODELIST_ARGS=()
  if [[ -n "${SLURM_NODELIST}" ]]; then
    NODELIST_ARGS=(--nodelist="${SLURM_NODELIST}")
  fi
  sbatch \
    --job-name="${SLURM_JOB_NAME}" \
    --partition="${SLURM_PARTITION}" \
    "${NODELIST_ARGS[@]}" \
    --time="${SLURM_TIME}" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --mem="${SLURM_MEM}" \
    --gres="gpu:h100:${SLURM_GPUS}" \
    --output="${LOG_ROOT}/%x_%j.out" \
    --error="${LOG_ROOT}/%x_%j.err" \
    --export=ALL,RUN_NAME="${RUN_NAME}",PASS_PREFIX="${PASS_PREFIX}",OUTPUT_DIR="${OUTPUT_DIR}" \
    "$0" 2>&1 | tee "${SUBMIT_LOG}"
  exit 0
fi

export APPWORLD_ROOT
export APPWORLD_CACHE="${APPWORLD_CACHE:-${APPWORLD_ROOT}/.cache}"
export OPENAI_API_KEY="${API_KEY}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/LongHorizon-Agent:${PYTHONPATH:-}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/appworld_passk_pycache_${USER:-user}_${SLURM_JOB_ID}}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

VLLM_ENV_ROOT="$(dirname "$(dirname "${VLLM_PY}")")"
export CUDA_HOME="${CUDA_HOME:-${VLLM_ENV_ROOT}}"
export CUDA_PATH="${CUDA_PATH:-${CUDA_HOME}}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export CPATH="${CUDA_HOME}/include:${CUDA_HOME}/targets/x86_64-linux/include:${CPATH:-}"
export LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/targets/x86_64-linux/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"

JOB_ID="${SLURM_JOB_ID}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-$((18000 + JOB_ID % 10000))}"
BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}/v1"
GPU_CSV="${RUN_DIR}/gpu_memory.csv"

mkdir -p "${RUN_DIR}" "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

VLLM_PID=""
GPU_MONITOR_PID=""

cleanup() {
  set +e
  if [[ -n "${GPU_MONITOR_PID}" ]] && kill -0 "${GPU_MONITOR_PID}" 2>/dev/null; then
    kill "${GPU_MONITOR_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

start_gpu_monitor() {
  echo "timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw" > "${GPU_CSV}"
  (
    while true; do
      nvidia-smi \
        --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw \
        --format=csv,noheader,nounits >> "${GPU_CSV}" 2>/dev/null || true
      sleep 10
    done
  ) &
  GPU_MONITOR_PID="$!"
}

wait_for_http() {
  local url="$1"
  local timeout_seconds="$2"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if "${APPWORLD_PY}" - "${url}" <<'PY'
import sys
import urllib.error
import urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as response:
        raise SystemExit(0 if response.status < 500 else 1)
except urllib.error.HTTPError as exc:
    raise SystemExit(0 if exc.code < 500 else 1)
except Exception:
    raise SystemExit(1)
PY
    then
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      tail -100 "${RUN_DIR}/vllm_server.log" || true
      return 1
    fi
    if (( $(date +%s) - start_ts > timeout_seconds )); then
      tail -100 "${RUN_DIR}/vllm_server.log" || true
      return 1
    fi
    sleep 5
  done
}

echo "===== APPWorld train pass@${PASS_K} scan with SFT-640 ====="
echo "Job id: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Run dir: ${RUN_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Dataset: ${DATASET}"
echo "Pass prefix: ${PASS_PREFIX}"
echo "Max tasks: ${MAX_TASKS:-all}"
echo "Workers: ${WORKERS}"
echo "Model path: ${MODEL_PATH}"
echo "LoRA adapter: ${LORA_ADAPTER_PATH}"
echo "Base URL: ${BASE_URL}"
echo "Max turns: ${MAX_TURNS}"
echo "Max tokens: ${MAX_TOKENS}"
echo "Temperature: ${TEMPERATURE}"
nvidia-smi || true
start_gpu_monitor

"${APPWORLD_PY}" -m py_compile "${SCAN_SCRIPT}"

VLLM_ARGS=(
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --trust-remote-code
  --dtype auto
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.80}"
  --max-num-seqs "${WORKERS}"
  --enable-prefix-caching
  --enable-lora
  --lora-modules "${LORA_SERVED_MODEL_NAME}=${LORA_ADAPTER_PATH}"
)

echo "Starting vLLM server"
"${VLLM_PY}" -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}" > "${RUN_DIR}/vllm_server.log" 2>&1 &
VLLM_PID="$!"
wait_for_http "${BASE_URL}/models" "${VLLM_START_TIMEOUT:-900}"

RUN_ARGS=(
  --dataset "${DATASET}"
  --pass-k "${PASS_K}"
  --pass-prefix "${PASS_PREFIX}"
  --appworld-root "${APPWORLD_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --prompt-file "${PROMPT_FILE}"
  --tokenizer-path "${MODEL_PATH}"
  --model-name "${ACTIVE_MODEL_NAME}"
  --base-url "${BASE_URL}"
  --api-key "${API_KEY}"
  --max-turns "${MAX_TURNS}"
  --max-tokens "${MAX_TOKENS}"
  --model-max-len "${MAX_MODEL_LEN}"
  --max-prompt-tokens "${MAX_PROMPT_TOKENS}"
  --max-observation-tokens "${MAX_OBSERVATION_TOKENS}"
  --temperature "${TEMPERATURE}"
  --request-timeout "${REQUEST_TIMEOUT}"
  --max-consecutive-failures "${MAX_CONSECUTIVE_EXECUTION_FAILURES}"
  --max-repeated-error "${MAX_REPEATED_ERROR}"
  --seed "${SEED}"
  --workers "${WORKERS}"
)

if [[ -n "${MAX_TASKS}" ]]; then
  RUN_ARGS+=(--max-tasks "${MAX_TASKS}")
fi
if [[ -n "${TASK_ID}" ]]; then
  RUN_ARGS+=(--task-id "${TASK_ID}")
fi
if [[ "${RESUME}" == "true" ]]; then
  RUN_ARGS+=(--resume)
fi

echo "Running pass@${PASS_K} scan"
printf 'Command: %q ' "${APPWORLD_PY}" "${SCAN_SCRIPT}" "${RUN_ARGS[@]}"
printf '\n'
"${APPWORLD_PY}" "${SCAN_SCRIPT}" "${RUN_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/scanner.log"

echo "Scan finished"
echo "Scanner log: ${RUN_DIR}/scanner.log"
echo "vLLM log: ${RUN_DIR}/vllm_server.log"
echo "Summary: ${OUTPUT_DIR}/summary.json"
echo "Covered pass@4 parquet: ${REPO_ROOT}/LongHorizon-Agent/grpo/data/appworld_train_covered_pass4.parquet"
echo "Covered pass@8 parquet: ${REPO_ROOT}/LongHorizon-Agent/grpo/data/appworld_train_covered_pass8.parquet"
