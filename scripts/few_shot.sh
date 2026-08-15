#!/usr/bin/env bash
#SBATCH --job-name=appworld-fewshot
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --output=/mnt/vast/home/ym56kacy/skill/verl-search-src/logs/%x_%j.out
#SBATCH --error=/mnt/vast/home/ym56kacy/skill/verl-search-src/logs/%x_%j.err

set -euo pipefail

# APPWorld Test-N verified few-shot experiment.
#
# This script matches:
#   LongHorizon-Agent/eval/code_agent_few_shot.py
#
# Useful submit examples:
#   sbatch /mnt/vast/home/ym56kacy/skill/verl-search-src/scripts/few_shot.sh
#   sbatch --export=ALL,MAX_TASKS=10,EVALUATE=false,RUN_NAME=appworld_h200_10sample /mnt/vast/home/ym56kacy/skill/verl-search-src/scripts/few_shot.sh
#   sbatch --export=ALL,MAX_TASKS=10,EVALUATE=false,NUM_FEW_SHOT_EXAMPLES=3 /mnt/vast/home/ym56kacy/skill/verl-search-src/scripts/few_shot.sh
#   sbatch --export=ALL,RESUME=true /mnt/vast/home/ym56kacy/skill/verl-search-src/scripts/few_shot.sh

REPO_ROOT="${REPO_ROOT:-/mnt/vast/home/ym56kacy/skill/verl-search-src}"
APPWORLD_ROOT="${APPWORLD_ROOT:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/appworld}"
MODEL_PATH="${MODEL_PATH:-/mnt/vast/workspaces/cot_pixel_prediction/skillf/models/Qwen3-4B-Instruct-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Instruct-2507}"
LORA_ADAPTER_PATH="${LORA_ADAPTER_PATH:-}"
LORA_SERVED_MODEL_NAME="${LORA_SERVED_MODEL_NAME:-checkpoint-360}"

APPWORLD_PY="${APPWORLD_PY:-/mnt/vast/home/ym56kacy/miniconda3/envs/appworld/bin/python}"
VLLM_PY="${VLLM_PY:-/mnt/vast/home/ym56kacy/miniconda3/envs/search/bin/python}"
CODE_AGENT_SCRIPT="${CODE_AGENT_SCRIPT:-${REPO_ROOT}/LongHorizon-Agent/eval/code_agent_few_shot.py}"
FEW_SHOT_JSONL="${FEW_SHOT_JSONL:-${REPO_ROOT}/LongHorizon-Agent/sft/sft_data/successful_trajectories.jsonl}"
PROMPT_FILE="${PROMPT_FILE:-${REPO_ROOT}/LongHorizon-Agent/eval/appworld_react_code_agent_prompt.txt}"
ACTION_FORMAT="${ACTION_FORMAT:-markdown}"

JOB_ID="${SLURM_JOB_ID:-0}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-$((18000 + JOB_ID % 10000))}"
BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}/v1"

DATASET="${DATASET:-test_normal}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-base}"
MAX_TURNS="${MAX_TURNS:-50}"
MAX_TASKS="${MAX_TASKS:-}"
EVALUATE="${EVALUATE:-true}"
RESUME="${RESUME:-false}"
SEED="${SEED:-100}"

NUM_FEW_SHOT_EXAMPLES="${NUM_FEW_SHOT_EXAMPLES:-2}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
MAX_CONSECUTIVE_LENGTH="${MAX_CONSECUTIVE_LENGTH:-2}"
MAX_CONSECUTIVE_EXECUTION_FAILURES="${MAX_CONSECUTIVE_EXECUTION_FAILURES:-4}"
MAX_REPEATED_ERROR="${MAX_REPEATED_ERROR:-2}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-22000}"
MAX_OBSERVATION_TOKENS="${MAX_OBSERVATION_TOKENS:-2048}"
MAX_OBSERVATION_CHARS="${MAX_OBSERVATION_CHARS:-12000}"
MIN_RECENT_MESSAGES="${MIN_RECENT_MESSAGES:-8}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
API_KEY="${API_KEY:-EMPTY}"

DTYPE="${DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-900}"
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-10}"

LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/logs/appworld_fewshot}"
RUN_NAME="${RUN_NAME:-${EXPERIMENT_NAME}_${JOB_ID}_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${LOG_ROOT}/${RUN_NAME}}"
GPU_CSV="${RUN_DIR}/gpu_memory.csv"
GPU_SUMMARY="${RUN_DIR}/gpu_summary.txt"
ACTIVE_MODEL_NAME="${SERVED_MODEL_NAME}"
if [[ -n "${LORA_ADAPTER_PATH}" ]]; then
  ACTIVE_MODEL_NAME="${LORA_SERVED_MODEL_NAME}"
fi

export APPWORLD_ROOT
export APPWORLD_CACHE="${APPWORLD_CACHE:-${APPWORLD_ROOT}/.cache}"
export OPENAI_API_KEY="${API_KEY}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/appworld_pycache_${USER:-user}_${JOB_ID}}"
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

mkdir -p "${RUN_DIR}"
cd "${REPO_ROOT}"

VLLM_PID=""
GPU_MONITOR_PID=""
JOB_START_TS="$(date +%s)"
GPU_SUMMARY_WRITTEN=0

summarize_gpu_usage() {
  if [[ "${GPU_SUMMARY_WRITTEN}" == "1" ]]; then
    return 0
  fi
  if [[ ! -s "${GPU_CSV}" ]]; then
    return 0
  fi
  GPU_SUMMARY_WRITTEN=1
  awk -F',' '
  NR == 1 { next }
  {
    gsub(/^ +| +$/, "", $4);
    gsub(/^ +| +$/, "", $5);
    gsub(/^ +| +$/, "", $6);
    if ($5 + 0 > max_mem) max_mem = $5 + 0;
    if ($6 + 0 > total_mem) total_mem = $6 + 0;
    if ($4 + 0 > max_util) max_util = $4 + 0;
  }
  END {
    printf("peak_memory_mb=%d total_memory_mb=%d peak_utilization_pct=%d\n", max_mem, total_mem, max_util);
  }' "${GPU_CSV}" | tee "${GPU_SUMMARY}"
}

cleanup() {
  set +e
  if [[ -n "${GPU_MONITOR_PID}" ]] && kill -0 "${GPU_MONITOR_PID}" 2>/dev/null; then
    echo "Stopping GPU monitor pid=${GPU_MONITOR_PID}"
    kill "${GPU_MONITOR_PID}" 2>/dev/null || true
  fi
  summarize_gpu_usage
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server pid=${VLLM_PID}"
    kill "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

start_gpu_monitor() {
  local output_file="$1"
  echo "timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw" > "${output_file}"
  (
    while true; do
      if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi \
          --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw \
          --format=csv,noheader,nounits >> "${output_file}" 2>/dev/null || true
      fi
      sleep "${GPU_MONITOR_INTERVAL}"
    done
  ) &
  GPU_MONITOR_PID="$!"
  echo "Started GPU monitor pid=${GPU_MONITOR_PID}; file=${output_file}; interval=${GPU_MONITOR_INTERVAL}s"
}

wait_for_http() {
  local url="$1"
  local name="$2"
  local timeout_seconds="$3"
  local pid_to_check="$4"
  local log_file="$5"
  local start_ts
  start_ts="$(date +%s)"

  echo "Waiting for ${name}: ${url}"
  while true; do
    if "${APPWORLD_PY}" - "${url}" <<'PY'
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=2) as response:
        raise SystemExit(0 if response.status < 500 else 1)
except urllib.error.HTTPError as exc:
    raise SystemExit(0 if exc.code < 500 else 1)
except Exception:
    raise SystemExit(1)
PY
    then
      echo "${name} is ready"
      return 0
    fi

    if ! kill -0 "${pid_to_check}" 2>/dev/null; then
      echo "${name} exited before becoming ready. Last log lines:"
      tail -100 "${log_file}" || true
      return 1
    fi

    if (( $(date +%s) - start_ts > timeout_seconds )); then
      echo "Timed out waiting for ${name}. Last log lines:"
      tail -100 "${log_file}" || true
      return 1
    fi

    sleep 5
  done
}

echo "===== APPWorld verified few-shot job ====="
echo "Job id: ${JOB_ID}"
echo "Node: $(hostname)"
echo "Run dir: ${RUN_DIR}"
echo "Dataset: ${DATASET}"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Model path: ${MODEL_PATH}"
echo "Served model name: ${SERVED_MODEL_NAME}"
echo "LoRA adapter path: ${LORA_ADAPTER_PATH:-none}"
echo "Active model name: ${ACTIVE_MODEL_NAME}"
echo "Few-shot jsonl: ${FEW_SHOT_JSONL}"
echo "Prompt file: ${PROMPT_FILE}"
echo "Action format: ${ACTION_FORMAT}"
echo "Few-shot examples: ${NUM_FEW_SHOT_EXAMPLES}"
echo "Max turns: ${MAX_TURNS}"
echo "Max consecutive length finishes: ${MAX_CONSECUTIVE_LENGTH}"
echo "Max consecutive execution failures: ${MAX_CONSECUTIVE_EXECUTION_FAILURES}"
echo "Max repeated error: ${MAX_REPEATED_ERROR}"
echo "Max prompt tokens: ${MAX_PROMPT_TOKENS}"
echo "Max observation tokens: ${MAX_OBSERVATION_TOKENS}"
echo "Max tasks: ${MAX_TASKS:-all}"
echo "Evaluate: ${EVALUATE}"
echo "Resume: ${RESUME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "VLLM_USE_V1=${VLLM_USE_V1}"
echo "CUDA_HOME=${CUDA_HOME}"
echo "nvcc: $(command -v nvcc || true)"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | head -4
fi
nvidia-smi || true
start_gpu_monitor "${GPU_CSV}"

if [[ ! -f "${CODE_AGENT_SCRIPT}" ]]; then
  echo "Missing code agent script: ${CODE_AGENT_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${FEW_SHOT_JSONL}" ]]; then
  echo "Missing few-shot jsonl: ${FEW_SHOT_JSONL}" >&2
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Missing model directory: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ -n "${LORA_ADAPTER_PATH}" ]]; then
  if [[ ! -d "${LORA_ADAPTER_PATH}" ]]; then
    echo "Missing LoRA adapter directory: ${LORA_ADAPTER_PATH}" >&2
    exit 1
  fi
  if [[ ! -f "${LORA_ADAPTER_PATH}/adapter_config.json" ]]; then
    echo "Missing LoRA adapter config: ${LORA_ADAPTER_PATH}/adapter_config.json" >&2
    exit 1
  fi
  if [[ ! -f "${LORA_ADAPTER_PATH}/adapter_model.safetensors" ]]; then
    echo "Missing LoRA adapter weights: ${LORA_ADAPTER_PATH}/adapter_model.safetensors" >&2
    exit 1
  fi
fi

"${APPWORLD_PY}" -m py_compile "${CODE_AGENT_SCRIPT}"
"${APPWORLD_PY}" - <<'PY'
from openai import OpenAI
from appworld import AppWorld, load_task_ids

print("Runner Python dependencies are available.")
PY

VLLM_ARGS=(
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --trust-remote-code
  --dtype "${DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-num-seqs 1
  --enable-prefix-caching
)
if [[ -n "${LORA_ADAPTER_PATH}" ]]; then
  VLLM_ARGS+=(
    --enable-lora
    --lora-modules "${LORA_SERVED_MODEL_NAME}=${LORA_ADAPTER_PATH}"
  )
fi

echo "Starting vLLM OpenAI-compatible server on ${BASE_URL}"
printf 'vLLM command: %q ' "${VLLM_PY}" -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}"
printf '\n'
"${VLLM_PY}" -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}" > "${RUN_DIR}/vllm_server.log" 2>&1 &
VLLM_PID="$!"
wait_for_http "${BASE_URL}/models" "vLLM server" "${VLLM_START_TIMEOUT}" "${VLLM_PID}" "${RUN_DIR}/vllm_server.log"

RUN_ARGS=(
  --dataset "${DATASET}"
  --experiment-name "${EXPERIMENT_NAME}"
  --appworld-root "${APPWORLD_ROOT}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --prompt-file "${PROMPT_FILE}"
  --model-name "${ACTIVE_MODEL_NAME}"
  --base-url "${BASE_URL}"
  --api-key "${API_KEY}"
  --max-turns "${MAX_TURNS}"
  --max-tokens "${MAX_TOKENS}"
  --model-max-len "${MAX_MODEL_LEN}"
  --max-consecutive-failures "${MAX_CONSECUTIVE_EXECUTION_FAILURES}"
  --max-repeated-error "${MAX_REPEATED_ERROR}"
  --max-prompt-tokens "${MAX_PROMPT_TOKENS}"
  --max-observation-tokens "${MAX_OBSERVATION_TOKENS}"
  --temperature "${TEMPERATURE}"
  --seed "${SEED}"
)

if [[ -n "${MAX_TASKS}" ]]; then
  RUN_ARGS+=(--max-tasks "${MAX_TASKS}")
fi
if [[ "${RESUME}" == "true" ]]; then
  RUN_ARGS+=(--resume)
fi
if [[ "${EVALUATE}" != "true" ]]; then
  RUN_ARGS+=(--no-evaluate)
fi

echo "Running APPWorld verified few-shot baseline"
printf 'Command: %q ' "${APPWORLD_PY}" "${CODE_AGENT_SCRIPT}" "${RUN_ARGS[@]}"
printf '\n'

"${APPWORLD_PY}" "${CODE_AGENT_SCRIPT}" "${RUN_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/runner.log"

JOB_END_TS="$(date +%s)"
JOB_SECONDS=$((JOB_END_TS - JOB_START_TS))

echo "===== GPU memory samples ====="
tail -20 "${GPU_CSV}" || true
echo "===== GPU memory peak summary ====="
summarize_gpu_usage

echo "Few-shot run finished"
echo "Total wall time seconds: ${JOB_SECONDS}"
echo "Runner log: ${RUN_DIR}/runner.log"
echo "vLLM log: ${RUN_DIR}/vllm_server.log"
echo "GPU memory samples: ${GPU_CSV}"
echo "GPU summary: ${GPU_SUMMARY}"
echo "APPWorld outputs: ${APPWORLD_ROOT}/experiments/outputs/${EXPERIMENT_NAME}"
