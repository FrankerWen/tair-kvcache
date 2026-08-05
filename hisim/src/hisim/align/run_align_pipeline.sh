#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ALIGN_RUNTIME_ROOT="${ALIGN_RUNTIME_ROOT:-/workspace/hisim_align/hisim_sglang_align}"
PYTHON="${PYTHON:-${ALIGN_RUNTIME_ROOT}/.venv-hisim/bin/python}"
HISIM_ROOT="${HISIM_ROOT:-/workspace/hisim_align/tair-kvcache/hisim}"
SGLANG_ROOT="${SGLANG_ROOT:-/workspace/hisim_align/sglang}"
COMPARE_ROOT="${COMPARE_ROOT:-/workspace/hisim_align/hisim_sglang_compare}"
COMPARE_PACKAGE_ROOT="${COMPARE_PACKAGE_ROOT:-${SCRIPT_DIR}}"

USER_SET_RUN_ROOT=0
USER_SET_ACTUAL_DIR=0
USER_SET_HISIM_DIR=0
USER_SET_COMPARE_DIR=0
USER_SET_RAW_DIR=0
USER_SET_AIC_HISIM_DIR=0
USER_SET_AIC_COMPARE_DIR=0
if [[ -n "${RUN_ROOT:-}" ]]; then
  USER_SET_RUN_ROOT=1
fi
if [[ -n "${ACTUAL_DIR:-}" ]]; then
  USER_SET_ACTUAL_DIR=1
fi
if [[ -n "${HISIM_DIR:-}" ]]; then
  USER_SET_HISIM_DIR=1
fi
if [[ -n "${COMPARE_DIR:-}" ]]; then
  USER_SET_COMPARE_DIR=1
fi
if [[ -n "${RAW_DIR:-}" ]]; then
  USER_SET_RAW_DIR=1
fi
if [[ -n "${AIC_HISIM_DIR:-}" ]]; then
  USER_SET_AIC_HISIM_DIR=1
fi
if [[ -n "${AIC_COMPARE_DIR:-}" ]]; then
  USER_SET_AIC_COMPARE_DIR=1
fi

MODEL_SRC="${MODEL_SRC:-/workspace/models/DeepSeek-V4-Flash-FP8}"
NUM_LAYERS="${NUM_LAYERS:-1}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-2048}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${ALIGN_RUNTIME_ROOT}/model_cache}"
MODEL_SRC_NAME="$(basename "${MODEL_SRC}")"
MODEL_DIR="${MODEL_DIR:-${MODEL_CACHE_ROOT}/${MODEL_SRC_NAME}_layers${NUM_LAYERS}_maxpos${MAX_POSITION_EMBEDDINGS}}"

TP_SIZE="${TP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
LOAD_FORMAT="${LOAD_FORMAT:-dummy}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1024}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-128}"
REPLAY_OUTPUT_LENGTH_SOURCE="${REPLAY_OUTPUT_LENGTH_SOURCE:-requested}"

WORKLOAD_MODE="${WORKLOAD_MODE:-direct}"
DIRECT_PROMPT="${DIRECT_PROMPT:-The capital of France is}"
NUM_PROMPTS="${NUM_PROMPTS:-1}"
REQUEST_RATE="${REQUEST_RATE:-1}"
RANDOM_INPUT_LEN="${RANDOM_INPUT_LEN:-16}"
RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-2}"
RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-1.0}"
BENCH_WARMUP_REQUESTS="${BENCH_WARMUP_REQUESTS:-0}"
BATCH_SIZE="${BATCH_SIZE:-}"
GENERATE_BATCH_SIZE="${GENERATE_BATCH_SIZE:-${BATCH_SIZE:-${NUM_PROMPTS}}}"
GENERATE_INPUT_LEN="${GENERATE_INPUT_LEN:-${RANDOM_INPUT_LEN}}"
GENERATE_OUTPUT_LEN="${GENERATE_OUTPUT_LEN:-${RANDOM_OUTPUT_LEN}}"
GENERATE_SHARED_PREFIX_LEN="${GENERATE_SHARED_PREFIX_LEN:-${PREFIX_LEN:-0}}"
GENERATE_TOKEN_BASE="${GENERATE_TOKEN_BASE:-1000}"
GENERATE_REQUEST_ID_PREFIX="${GENERATE_REQUEST_ID_PREFIX:-generate_batch}"
CANONICAL_WORKLOAD_PATH="${CANONICAL_WORKLOAD_PATH:-}"
GSP_ORDER_POLICY="${GSP_ORDER_POLICY:-legacy}"
GSP_NUM_GROUPS="${GSP_NUM_GROUPS:-1}"
GSP_PROMPTS_PER_GROUP="${GSP_PROMPTS_PER_GROUP:-${GENERATE_BATCH_SIZE}}"
GSP_CONTENT_SEED="${GSP_CONTENT_SEED:-11}"
GSP_ORDER_SEED="${GSP_ORDER_SEED:-11}"
GSP_ARRIVAL_SEED="${GSP_ARRIVAL_SEED:-11}"
GSP_SESSION_PREFIX_PREWARM="${GSP_SESSION_PREFIX_PREWARM:-0}"
GSP_SESSION_PREFIX_WARMUP_RID_PREFIX="${GSP_SESSION_PREFIX_WARMUP_RID_PREFIX:-session_prefix_warmup}"
GSP_RPS_ACTIVE_REQUESTS="${GSP_RPS_ACTIVE_REQUESTS:-}"
SGLANG_RANDOM_SEED="${SGLANG_RANDOM_SEED:-1}"
WORKLOAD_TEXT_VALIDATION="${WORKLOAD_TEXT_VALIDATION:-1}"
WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS="${WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS:-8}"
WORKLOAD_TOKEN_BASE_STEP="${WORKLOAD_TOKEN_BASE_STEP:-1000}"
WORKLOAD_CONTENT_SEED_STEP="${WORKLOAD_CONTENT_SEED_STEP:-1}"
WORKLOAD_EXPECTED_SHAPE_SHA256="${WORKLOAD_EXPECTED_SHAPE_SHA256:-}"
ACTUAL_SGLANG_WARMUP_REQUESTS="${ACTUAL_SGLANG_WARMUP_REQUESTS:-2}"
ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
ACTUAL_SGLANG_WARMUP_RID_PREFIX="${ACTUAL_SGLANG_WARMUP_RID_PREFIX:-actual_warmup}"
ACTUAL_SGLANG_CUDA_TIMING_MODE="${ACTUAL_SGLANG_CUDA_TIMING_MODE:-off}"
ACTUAL_SGLANG_STREAM="${ACTUAL_SGLANG_STREAM:-1}"
HISIM_REPLAY_DURATION_SOURCE="${HISIM_REPLAY_DURATION_SOURCE:-torch_profile_gpu_busy_span}"
AIC_HISIM_REPLAY="${AIC_HISIM_REPLAY:-1}"
AIC_REPLAY_DURATION_SOURCE="${AIC_REPLAY_DURATION_SOURCE:-actual}"
AIC_SIM_ACCELERATOR_NAME="${AIC_SIM_ACCELERATOR_NAME:-NVIDIA H100 PCIe}"
AIC_DEVICE_NAME="${AIC_DEVICE_NAME:-h100_pcie}"
AIC_DATABASE_MODE="${AIC_DATABASE_MODE:-HYBRID}"
AIC_DATABASE_PATH="${AIC_DATABASE_PATH:-}"
AIC_WORKLOAD_DISTRIBUTION="${AIC_WORKLOAD_DISTRIBUTION:-balanced}"
AIC_STRICT_WORKLOAD_DISTRIBUTION="${AIC_STRICT_WORKLOAD_DISTRIBUTION:-0}"
AIC_MOE_BACKEND="${AIC_MOE_BACKEND:-}"
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-}"
SGLANG_KV_CACHE_DTYPE="${SGLANG_KV_CACHE_DTYPE:-}"
AIC_MODULE_KV_CACHE_DTYPE="${AIC_MODULE_KV_CACHE_DTYPE:-FP8}"
AIC_PREFILL_SCALE_FACTOR="${AIC_PREFILL_SCALE_FACTOR:-1.0}"
AIC_DECODE_SCALE_FACTOR="${AIC_DECODE_SCALE_FACTOR:-1.0}"

# Full one-shot mode by default. Set SKIP_COLLECT=1 to reuse ACTUAL_DIR.
HISIM_SWEEP_EXECUTION_PHASE="${HISIM_SWEEP_EXECUTION_PHASE:-all}"
SKIP_COLLECT="${SKIP_COLLECT:-0}"
SKIP_REPLAY="${SKIP_REPLAY:-0}"
SKIP_COMPARE="${SKIP_COMPARE:-0}"
ALIGN_EXECUTION_PHASE="${ALIGN_EXECUTION_PHASE:-all}"
SKIP_AIC_REPLAY_USER_SET=0
SKIP_AIC_COMPARE_USER_SET=0
if [[ -n "${SKIP_AIC_REPLAY:-}" ]]; then
  SKIP_AIC_REPLAY_USER_SET=1
fi
if [[ -n "${SKIP_AIC_COMPARE:-}" ]]; then
  SKIP_AIC_COMPARE_USER_SET=1
fi
SKIP_AIC_REPLAY="${SKIP_AIC_REPLAY:-0}"
SKIP_AIC_COMPARE="${SKIP_AIC_COMPARE:-${SKIP_COMPARE}}"
MAPE_USE_RAW="${MAPE_USE_RAW:-1}"
RAW_SGLANG_COLLECT="${RAW_SGLANG_COLLECT:-${MAPE_USE_RAW}}"
SKIP_RAW_SGLANG_COLLECT="${SKIP_RAW_SGLANG_COLLECT:-0}"
RAW_SGLANG_WARMUP_REQUESTS="${RAW_SGLANG_WARMUP_REQUESTS:-2}"
RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
RAW_SGLANG_STREAM="${RAW_SGLANG_STREAM:-1}"
HISIM_OFFLINE_EVENT_REPLAY="${HISIM_OFFLINE_EVENT_REPLAY:-0}"
HISIM_REPLAY_DEVICE="${HISIM_REPLAY_DEVICE:-cpu}"
HISIM_TRACE_MICRO_EVENTS="${HISIM_TRACE_MICRO_EVENTS:-1}"
DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-1}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
REAL_CUDA_VISIBLE_DEVICES="${REAL_CUDA_VISIBLE_DEVICES:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${REAL_CUDA_VISIBLE_DEVICES}}"
SGLANG_NUMA_NODES="${SGLANG_NUMA_NODES:-}"
SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM:-0}"
# Keep the historical default, but allow callers to explicitly pass an empty
# value so SGLang uses its normal router without --ep-dispatch-algorithm.
SGLANG_EP_DISPATCH_ALGORITHM="${SGLANG_EP_DISPATCH_ALGORITHM-fake}"
SGLANG_DISABLE_SHARED_EXPERTS_FUSION="${SGLANG_DISABLE_SHARED_EXPERTS_FUSION:-1}"
SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION="${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION:-0}"
SGLANG_MOE_A2A_BACKEND="${SGLANG_MOE_A2A_BACKEND:-none}"
SGLANG_MOE_RUNNER_BACKEND="${SGLANG_MOE_RUNNER_BACKEND:-auto}"
FORCE_PREPARE_MODEL="${FORCE_PREPARE_MODEL:-0}"
export CUDA_GRAPH_MAX_BS
export CUDA_VISIBLE_DEVICES
export SGLANG_NUMA_NODES
export SGLANG_ENABLE_JIT_DEEPGEMM
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM
export SGLANG_EP_DISPATCH_ALGORITHM
export SGLANG_DISABLE_SHARED_EXPERTS_FUSION
export SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"


die() {
  echo "[pipeline] error: $*" >&2
  exit 1
}

case "${HISIM_SWEEP_EXECUTION_PHASE}" in
  all|gpu|cpu) ;;
  *) die "invalid HISIM_SWEEP_EXECUTION_PHASE=${HISIM_SWEEP_EXECUTION_PHASE}" ;;
esac

require_file() {
  local path="$1"
  [[ -f "${path}" ]] || die "missing required file: ${path}"
}

require_dir() {
  local path="$1"
  [[ -d "${path}" ]] || die "missing required directory: ${path}"
}

model_ready() {
  [[ -f "${MODEL_DIR}/config.json" ]] \
    && [[ -f "${MODEL_DIR}/tokenizer.json" ]] \
    && [[ -f "${MODEL_DIR}/tokenizer_config.json" ]] \
    && [[ -f "${MODEL_DIR}/modeling_deepseek.py" ]]
}

ensure_model_ready() {
  if [[ "${FORCE_PREPARE_MODEL}" == "1" || ! model_ready ]]; then
    if [[ ! -d "${MODEL_SRC}" ]]; then
      die "model cache is missing/incomplete: MODEL_DIR=${MODEL_DIR} lacks required files and MODEL_SRC does not exist: ${MODEL_SRC}"
    fi
    echo "[pipeline] Preparing shallow model config at ${MODEL_DIR}"
    "${PYTHON}" "${SCRIPT_DIR}/prepare_deepseek_min_config.py" \
      --source "${MODEL_SRC}" \
      --dest "${MODEL_DIR}" \
      --num-hidden-layers "${NUM_LAYERS}" \
      --max-position-embeddings "${MAX_POSITION_EMBEDDINGS}"
  else
    echo "[pipeline] Reusing shallow model config at ${MODEL_DIR}"
  fi
}

latest_actual_dir() {
  find "${COMPARE_ROOT}" -maxdepth 3 -type f -path '*/actual/events.jsonl' -printf '%T@ %h\n' 2>/dev/null \
    | sort -nr \
    | awk 'NR == 1 {print $2}'
}

write_run_command() {
  local path="${RUN_ROOT}/run_command.sh"
  local temporary_path="${path}.tmp.$$"
  local generated_at
  generated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  local env_vars=(
    PYTHON
    PYTHONDONTWRITEBYTECODE
    ALIGN_RUNTIME_ROOT
    HISIM_ROOT
    AIC_ROOT
    SGLANG_ROOT
    PYTHONPATH
    COMPARE_ROOT
    COMPARE_PACKAGE_ROOT
    RUN_ROOT
    ACTUAL_DIR
    HISIM_DIR
    COMPARE_DIR
    RAW_DIR
    MODEL_SRC
    NUM_LAYERS
    MAX_POSITION_EMBEDDINGS
    MODEL_CACHE_ROOT
    MODEL_DIR
    TP_SIZE
    EP_SIZE
    DP_SIZE
    LOAD_FORMAT
    MAX_TOTAL_TOKENS
    MEM_FRACTION_STATIC
    PYTORCH_CUDA_ALLOC_CONF
    CHUNKED_PREFILL_SIZE
    REPLAY_OUTPUT_LENGTH_SOURCE
    WORKLOAD_MODE
    DIRECT_PROMPT
    NUM_PROMPTS
    REQUEST_RATE
    RANDOM_INPUT_LEN
    RANDOM_OUTPUT_LEN
    RANDOM_RANGE_RATIO
    BENCH_WARMUP_REQUESTS
    BATCH_SIZE
    GENERATE_BATCH_SIZE
    GENERATE_INPUT_LEN
    GENERATE_OUTPUT_LEN
    GENERATE_SHARED_PREFIX_LEN
    GENERATE_TOKEN_BASE
    GENERATE_REQUEST_ID_PREFIX
    CANONICAL_WORKLOAD_PATH
    GSP_ORDER_POLICY
    GSP_NUM_GROUPS
    GSP_PROMPTS_PER_GROUP
    GSP_CONTENT_SEED
    GSP_ORDER_SEED
    GSP_ARRIVAL_SEED
    GSP_SESSION_PREFIX_PREWARM
    GSP_SESSION_PREFIX_WARMUP_RID_PREFIX
    GSP_RPS_ACTIVE_REQUESTS
    SGLANG_RANDOM_SEED
    WORKLOAD_TEXT_VALIDATION
    WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS
    WORKLOAD_TOKEN_BASE_STEP
    WORKLOAD_CONTENT_SEED_STEP
    WORKLOAD_EXPECTED_SHAPE_SHA256
    ACTUAL_SGLANG_WARMUP_REQUESTS
    ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP
    ACTUAL_SGLANG_WARMUP_RID_PREFIX
    ACTUAL_SGLANG_TORCH_PROFILE
    ACTUAL_SGLANG_TORCH_PROFILE_DIR
    ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES
    ACTUAL_SGLANG_TORCH_PROFILE_PREFIX
    ACTUAL_SGLANG_PROFILE_RID_PREFIX
    ACTUAL_SGLANG_CUDA_TIMING_MODE
    ACTUAL_SGLANG_STREAM
    HISIM_REPLAY_DURATION_SOURCE
    AIC_HISIM_REPLAY
    AIC_HISIM_DIR
    AIC_COMPARE_DIR
    AIC_REPLAY_DURATION_SOURCE
    AIC_SIM_ACCELERATOR_NAME
    AIC_DEVICE_NAME
    AIC_DATABASE_MODE
    AIC_DATABASE_PATH
    AIC_WORKLOAD_DISTRIBUTION
    AIC_STRICT_WORKLOAD_DISTRIBUTION
    AIC_MOE_BACKEND
    AIC_PREFILL_SCALE_FACTOR
    AIC_DECODE_SCALE_FACTOR
    HISIM_SWEEP_EXECUTION_PHASE
    SKIP_COLLECT
    SKIP_REPLAY
    SKIP_COMPARE
    SKIP_AIC_REPLAY
    SKIP_AIC_COMPARE
    RAW_SGLANG_COLLECT
    SKIP_RAW_SGLANG_COLLECT
    RAW_SGLANG_WARMUP_REQUESTS
    RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP
    RAW_SGLANG_STREAM
    MAPE_USE_RAW
    HISIM_OFFLINE_EVENT_REPLAY
    HISIM_TRACE_MICRO_EVENTS
    DISABLE_OVERLAP_SCHEDULE
    DISABLE_CUDA_GRAPH
    SGLANG_DISABLE_SHARED_EXPERTS_FUSION
    SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION
    SGLANG_MOE_A2A_BACKEND
    SGLANG_MOE_RUNNER_BACKEND
    SGLANG_EP_DISPATCH_ALGORITHM
    INIT_EXPERT_LOCATION
    EXPERT_DISTRIBUTION_RECORDER_MODE
    EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE
    ENABLE_EXPERT_DISTRIBUTION_METRICS
    CUDA_VISIBLE_DEVICES
    REAL_CUDA_VISIBLE_DEVICES
    SGLANG_NUMA_NODES
    SGLANG_ENABLE_JIT_DEEPGEMM
    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM
    HISIM_SGLANG_CMP_SYNC_CUDA
    HISIM_SGLANG_CACHE_ROOT
    HOST
    PORT
    RAW_PORT
    HISIM_STDOUT
    HISIM_STDERR
    COMPARE_STDOUT
    COMPARE_STDERR
    SERVER_READY_TIMEOUT
    CLIENT_TIMEOUT
    FORCE_PREPARE_MODEL
  )

  {
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n\n'
    printf '# Generated by run_align_pipeline.sh at %s.\n' "${generated_at}"
    printf '# This command reuses the original RUN_ROOT; edit RUN_ROOT for a fresh output directory.\n\n'
    printf 'cd %q\n\n' "${SCRIPT_DIR}"
    printf 'env \\\n'
    local var
    for var in "${env_vars[@]}"; do
      if [[ -v "${var}" ]]; then
        printf '  %s=%q \\\n' "${var}" "${!var}"
      fi
    done
    printf '  bash ./run_align_pipeline.sh\n'
  } >"${temporary_path}"
  chmod +x "${temporary_path}"
  mv -f "${temporary_path}" "${path}"
}

if [[ "${SKIP_COLLECT}" == "1" && "${USER_SET_ACTUAL_DIR}" == "0" ]]; then
  LATEST_ACTUAL_DIR="$(latest_actual_dir)"
  if [[ -n "${LATEST_ACTUAL_DIR}" ]]; then
    ACTUAL_DIR="${LATEST_ACTUAL_DIR}"
    echo "[pipeline] Auto-selected latest ACTUAL_DIR=${ACTUAL_DIR}"
    if [[ "${USER_SET_RUN_ROOT}" == "0" ]]; then
      RUN_ROOT="$(dirname "${ACTUAL_DIR}")"
    fi
  fi
fi

RUN_ROOT="${RUN_ROOT:-${COMPARE_ROOT}/pipeline_$(date +%Y%m%d_%H%M%S)}"
ACTUAL_DIR="${ACTUAL_DIR:-${RUN_ROOT}/actual}"
if [[ "${USER_SET_HISIM_DIR}" == "0" ]]; then
  HISIM_DIR="${RUN_ROOT}/hisim_real"
fi
if [[ "${USER_SET_COMPARE_DIR}" == "0" ]]; then
  COMPARE_DIR="${RUN_ROOT}/compare_semantic_two_axis"
fi
if [[ "${USER_SET_RAW_DIR}" == "0" ]]; then
  RAW_DIR="${RUN_ROOT}/raw_sglang"
fi
if [[ "${USER_SET_AIC_HISIM_DIR}" == "0" ]]; then
  AIC_HISIM_DIR="${RUN_ROOT}/hisim_aic"
fi
if [[ "${USER_SET_AIC_COMPARE_DIR}" == "0" ]]; then
  AIC_COMPARE_DIR="${RUN_ROOT}/compare_aic"
fi
if [[ "${AIC_HISIM_REPLAY}" == "1" && "${SKIP_AIC_REPLAY_USER_SET}" == "0" && "${SKIP_REPLAY}" == "1" ]]; then
  if [[ -f "${AIC_HISIM_DIR}/iteration.jsonl" && -f "${AIC_HISIM_DIR}/request.jsonl" ]]; then
    SKIP_AIC_REPLAY=1
  fi
fi
if [[ "${AIC_HISIM_REPLAY}" == "1" && "${SKIP_AIC_COMPARE_USER_SET}" == "0" && "${SKIP_COMPARE}" == "1" ]]; then
  if [[ -f "${AIC_COMPARE_DIR}/stdout_trace_summary_compare.json" ]]; then
    SKIP_AIC_COMPARE=1
  fi
fi
HISIM_STDOUT="${HISIM_STDOUT:-${HISIM_DIR}/replay.stdout.log}"
HISIM_STDERR="${HISIM_STDERR:-${HISIM_DIR}/replay.stderr.log}"
COMPARE_STDOUT="${COMPARE_STDOUT:-${COMPARE_DIR}/compare.stdout.log}"
COMPARE_STDERR="${COMPARE_STDERR:-${COMPARE_DIR}/compare.stderr.log}"
AIC_HISIM_STDOUT="${AIC_HISIM_STDOUT:-${AIC_HISIM_DIR}/replay.stdout.log}"
AIC_HISIM_STDERR="${AIC_HISIM_STDERR:-${AIC_HISIM_DIR}/replay.stderr.log}"
AIC_COMPARE_STDOUT="${AIC_COMPARE_STDOUT:-${AIC_COMPARE_DIR}/compare.stdout.log}"
AIC_COMPARE_STDERR="${AIC_COMPARE_STDERR:-${AIC_COMPARE_DIR}/compare.stderr.log}"

export PYTHONPATH="${SCRIPT_DIR}:${COMPARE_PACKAGE_ROOT}:${HISIM_ROOT}/src:${SGLANG_ROOT}/python:${PYTHONPATH:-}"
export PYTHON
export ALIGN_RUNTIME_ROOT
export HISIM_ROOT
export SGLANG_ROOT
export COMPARE_PACKAGE_ROOT
export RUN_ROOT
export ACTUAL_DIR
export HISIM_DIR
export COMPARE_DIR
export RAW_DIR
export AIC_HISIM_DIR
export AIC_COMPARE_DIR
export MODEL_DIR
export MODEL_SRC
export NUM_LAYERS
export MAX_POSITION_EMBEDDINGS
export MODEL_CACHE_ROOT
export TP_SIZE
export EP_SIZE
export DP_SIZE
export LOAD_FORMAT
export MAX_TOTAL_TOKENS
export MEM_FRACTION_STATIC
export PYTORCH_CUDA_ALLOC_CONF
export CHUNKED_PREFILL_SIZE
export REPLAY_OUTPUT_LENGTH_SOURCE
export WORKLOAD_MODE
export DIRECT_PROMPT
export NUM_PROMPTS
export REQUEST_RATE
export RANDOM_INPUT_LEN
export RANDOM_OUTPUT_LEN
export RANDOM_RANGE_RATIO
export BENCH_WARMUP_REQUESTS
export BATCH_SIZE
export GENERATE_BATCH_SIZE
export GENERATE_INPUT_LEN
export GENERATE_OUTPUT_LEN
export GENERATE_SHARED_PREFIX_LEN
export GENERATE_TOKEN_BASE
export GENERATE_REQUEST_ID_PREFIX
export CANONICAL_WORKLOAD_PATH
export GSP_ORDER_POLICY
export GSP_NUM_GROUPS
export GSP_PROMPTS_PER_GROUP
export GSP_CONTENT_SEED
export GSP_ORDER_SEED
export GSP_ARRIVAL_SEED
export GSP_SESSION_PREFIX_PREWARM
export GSP_SESSION_PREFIX_WARMUP_RID_PREFIX
export GSP_RPS_ACTIVE_REQUESTS
export SGLANG_RANDOM_SEED
export WORKLOAD_TEXT_VALIDATION
export WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS
export WORKLOAD_TOKEN_BASE_STEP
export WORKLOAD_CONTENT_SEED_STEP
export WORKLOAD_EXPECTED_SHAPE_SHA256
export ACTUAL_SGLANG_WARMUP_REQUESTS
export ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export ACTUAL_SGLANG_WARMUP_RID_PREFIX
export ACTUAL_SGLANG_CUDA_TIMING_MODE
export ACTUAL_SGLANG_STREAM
export HISIM_REPLAY_DURATION_SOURCE
export AIC_HISIM_REPLAY
export AIC_REPLAY_DURATION_SOURCE
export AIC_SIM_ACCELERATOR_NAME
export AIC_DEVICE_NAME
export AIC_DATABASE_MODE
export AIC_DATABASE_PATH
export AIC_WORKLOAD_DISTRIBUTION
export AIC_STRICT_WORKLOAD_DISTRIBUTION
export AIC_MOE_BACKEND
export SGLANG_ATTENTION_BACKEND
export SGLANG_KV_CACHE_DTYPE
export AIC_MODULE_KV_CACHE_DTYPE
export AIC_PREFILL_SCALE_FACTOR
export AIC_DECODE_SCALE_FACTOR
export RAW_SGLANG_WARMUP_REQUESTS
export RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export RAW_SGLANG_STREAM
export MAPE_USE_RAW
export HISIM_TRACE_MICRO_EVENTS
export DISABLE_OVERLAP_SCHEDULE
export DISABLE_CUDA_GRAPH
if [[ -n "${DISABLE_SHARED_EXPERTS_FUSION:-}" ]]; then
  export DISABLE_SHARED_EXPERTS_FUSION
fi
if [[ -n "${EP_DISPATCH_ALGORITHM:-}" ]]; then
  export EP_DISPATCH_ALGORITHM
fi
if [[ -n "${INIT_EXPERT_LOCATION:-}" ]]; then
  export INIT_EXPERT_LOCATION
fi
if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_MODE:-}" ]]; then
  export EXPERT_DISTRIBUTION_RECORDER_MODE
fi
if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE:-}" ]]; then
  export EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE
fi
if [[ -n "${ENABLE_EXPERT_DISTRIBUTION_METRICS:-}" ]]; then
  export ENABLE_EXPERT_DISTRIBUTION_METRICS
fi
export REAL_CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES
export SGLANG_ENABLE_JIT_DEEPGEMM
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM
export SGLANG_MOE_A2A_BACKEND
export SGLANG_MOE_RUNNER_BACKEND
export FORCE_PREPARE_MODEL
export HISIM_STDOUT
export HISIM_STDERR
export COMPARE_STDOUT
export COMPARE_STDERR
if [[ -n "${HISIM_SGLANG_CMP_SYNC_CUDA:-}" ]]; then
  export HISIM_SGLANG_CMP_SYNC_CUDA
fi

if [[ ! -x "${PYTHON}" ]]; then
  die "Python not found or not executable: ${PYTHON}"
fi

mkdir -p "${RUN_ROOT}"
write_run_command

echo "[pipeline] RUN_ROOT=${RUN_ROOT}"
echo "[pipeline] RUN_COMMAND=${RUN_ROOT}/run_command.sh"
echo "[pipeline] ACTUAL_DIR=${ACTUAL_DIR}"
echo "[pipeline] MODEL_DIR=${MODEL_DIR}"
echo "[pipeline] HISIM_DIR=${HISIM_DIR}"
echo "[pipeline] COMPARE_DIR=${COMPARE_DIR}"
echo "[pipeline] RAW_DIR=${RAW_DIR}"
echo "[pipeline] AIC_HISIM_REPLAY=${AIC_HISIM_REPLAY}"
echo "[pipeline] AIC_HISIM_DIR=${AIC_HISIM_DIR}"
echo "[pipeline] AIC_COMPARE_DIR=${AIC_COMPARE_DIR}"
echo "[pipeline] ACTUAL_SGLANG_WARMUP_REQUESTS=${ACTUAL_SGLANG_WARMUP_REQUESTS}"
echo "[pipeline] ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "[pipeline] ACTUAL_SGLANG_CUDA_TIMING_MODE=${ACTUAL_SGLANG_CUDA_TIMING_MODE}"
echo "[pipeline] ACTUAL_SGLANG_STREAM=${ACTUAL_SGLANG_STREAM}"
echo "[pipeline] canonical workload: path=${CANONICAL_WORKLOAD_PATH:-legacy}, order=${GSP_ORDER_POLICY}, groups=${GSP_NUM_GROUPS}, prompts_per_group=${GSP_PROMPTS_PER_GROUP}"
echo "[pipeline] HISIM_REPLAY_DURATION_SOURCE=${HISIM_REPLAY_DURATION_SOURCE}"
echo "[pipeline] AIC_REPLAY_DURATION_SOURCE=${AIC_REPLAY_DURATION_SOURCE}"
echo "[pipeline] AIC_SIM_ACCELERATOR_NAME=${AIC_SIM_ACCELERATOR_NAME}"
echo "[pipeline] AIC_DEVICE_NAME=${AIC_DEVICE_NAME}"
echo "[pipeline] AIC_WORKLOAD_DISTRIBUTION=${AIC_WORKLOAD_DISTRIBUTION}"
echo "[pipeline] AIC_STRICT_WORKLOAD_DISTRIBUTION=${AIC_STRICT_WORKLOAD_DISTRIBUTION}"
echo "[pipeline] AIC_MOE_BACKEND=${AIC_MOE_BACKEND}"
echo "[pipeline] RAW_SGLANG_COLLECT=${RAW_SGLANG_COLLECT}"
echo "[pipeline] RAW_SGLANG_WARMUP_REQUESTS=${RAW_SGLANG_WARMUP_REQUESTS}"
echo "[pipeline] RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "[pipeline] RAW_SGLANG_STREAM=${RAW_SGLANG_STREAM}"
echo "[pipeline] MAPE_USE_RAW=${MAPE_USE_RAW}"
echo "[pipeline] DISABLE_OVERLAP_SCHEDULE=${DISABLE_OVERLAP_SCHEDULE}"
echo "[pipeline] DISABLE_CUDA_GRAPH=${DISABLE_CUDA_GRAPH}"
echo "[pipeline] DISABLE_SHARED_EXPERTS_FUSION=${DISABLE_SHARED_EXPERTS_FUSION:-0}"
echo "[pipeline] SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION=${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION}"
echo "[pipeline] parallel topology: TP_SIZE=${TP_SIZE}, EP_SIZE=${EP_SIZE}, DP_SIZE=${DP_SIZE}"
echo "[pipeline] SGLANG_MOE_A2A_BACKEND=${SGLANG_MOE_A2A_BACKEND}"
echo "[pipeline] SGLANG_MOE_RUNNER_BACKEND=${SGLANG_MOE_RUNNER_BACKEND}"
echo "[pipeline] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[pipeline] SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM}"

NEED_MODEL=0
if [[ "${SKIP_COLLECT}" != "1" ]]; then
  NEED_MODEL=1
fi
if [[ "${RAW_SGLANG_COLLECT}" == "1" && "${SKIP_RAW_SGLANG_COLLECT}" != "1" ]]; then
  NEED_MODEL=1
fi
if [[ "${SKIP_REPLAY}" != "1" ]]; then
  NEED_MODEL=1
fi
if [[ "${AIC_HISIM_REPLAY}" == "1" && "${SKIP_AIC_REPLAY}" != "1" ]]; then
  NEED_MODEL=1
fi
if [[ "${NEED_MODEL}" == "1" ]]; then
  ensure_model_ready
fi

if [[ "${SKIP_COLLECT}" != "1" ]]; then
  echo "[pipeline] Step 1/3: collect actual SGLang trace"
  bash "${SCRIPT_DIR}/run_sglang_collect.sh"
else
  echo "[pipeline] Step 1/3: reuse existing actual trace"
  require_file "${ACTUAL_DIR}/events.jsonl"
  require_file "${ACTUAL_DIR}/requests.jsonl"
fi

if [[ "${RAW_SGLANG_COLLECT}" == "1" ]]; then
  if [[ "${SKIP_RAW_SGLANG_COLLECT}" != "1" ]]; then
    echo "[pipeline] Optional: collect raw SGLang calibration baseline"
    bash "${SCRIPT_DIR}/run_raw_sglang_collect.sh"
  else
    echo "[pipeline] Optional: reuse existing raw SGLang calibration baseline"
    require_file "${RAW_DIR}/raw_events.jsonl"
  fi
fi

if [[ "${HISIM_SWEEP_EXECUTION_PHASE}" == "gpu" ]]; then
  echo "[pipeline] GPU collection phase complete; HiSim/AIC replay, compare, " \
    "and reporting are deferred to the CPU phase"
  exit 0
fi

if [[ "${SKIP_REPLAY}" != "1" ]]; then
  echo "[pipeline] Step 2/3: run HiSim replay"
  mkdir -p "${HISIM_DIR}"
  HISIM_REPLAY_ARGS=(
    --actual-dir "${ACTUAL_DIR}"
    --out-dir "${HISIM_DIR}"
    --model-path "${MODEL_DIR}"
    --hisim-root "${HISIM_ROOT}"
    --sglang-root "${SGLANG_ROOT}"
    --tp-size "${TP_SIZE}"
    --ep-size "${EP_SIZE}"
    --dp-size "${DP_SIZE}"
    --moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND}"
    --moe-runner-backend "${SGLANG_MOE_RUNNER_BACKEND}"
    --device "${HISIM_REPLAY_DEVICE}"
    --load-format "${LOAD_FORMAT}"
    --max-total-tokens "${MAX_TOTAL_TOKENS}"
    --mem-fraction-static "${MEM_FRACTION_STATIC}"
    --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
    --replay-output-length-source "${REPLAY_OUTPUT_LENGTH_SOURCE}"
    --replay-duration-source "${HISIM_REPLAY_DURATION_SOURCE}"
    --sim-accelerator-name "${AIC_SIM_ACCELERATOR_NAME}"
  )
  if [[ -n "${SGLANG_ATTENTION_BACKEND}" ]]; then
    HISIM_REPLAY_ARGS+=(--attention-backend "${SGLANG_ATTENTION_BACKEND}")
  fi
  if [[ -n "${SGLANG_KV_CACHE_DTYPE}" ]]; then
    HISIM_REPLAY_ARGS+=(--kv-cache-dtype "${SGLANG_KV_CACHE_DTYPE}")
  fi
  if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
    HISIM_REPLAY_ARGS+=(--workload-path "${CANONICAL_WORKLOAD_PATH}")
  fi
  if [[ "${WORKLOAD_MODE}" == "bench" || "${WORKLOAD_MODE}" == "bench_serving" ]]; then
    HISIM_REPLAY_ARGS+=(--no-clock-project-arrival --no-with-queue-start)
  fi
  if [[ "${HISIM_OFFLINE_EVENT_REPLAY}" == "1" ]]; then
    HISIM_REPLAY_ARGS+=(--offline-event-replay)
  fi
  "${PYTHON}" "${SCRIPT_DIR}/run_hisim_replay.py" "${HISIM_REPLAY_ARGS[@]}" \
    >"${HISIM_STDOUT}" 2>"${HISIM_STDERR}"
elif [[ "${ALIGN_EXECUTION_PHASE}" == "gpu" ]]; then
  echo "[pipeline] Step 2/3: HiSim replay deferred to CPU phase"
else
  echo "[pipeline] Step 2/3: reuse existing HiSim replay"
  require_file "${HISIM_DIR}/iteration.jsonl"
fi

if [[ "${SKIP_COMPARE}" != "1" ]]; then
  echo "[pipeline] Step 3/3: compare traces with latest semantic/two-axis view"
  mkdir -p "${COMPARE_DIR}"
  COMPARE_ARGS=(
    --actual-dir "${ACTUAL_DIR}" \
    --hisim-dir "${HISIM_DIR}" \
    --out-dir "${COMPARE_DIR}"
  )
  if [[ -f "${RAW_DIR}/raw_events.jsonl" ]]; then
    COMPARE_ARGS+=(--raw-dir "${RAW_DIR}")
  fi
  "${PYTHON}" "${SCRIPT_DIR}/compare_traces.py" "${COMPARE_ARGS[@]}" \
    >"${COMPARE_STDOUT}" 2>"${COMPARE_STDERR}"
else
  echo "[pipeline] Step 3/3: compare skipped"
fi

if [[ "${AIC_HISIM_REPLAY}" == "1" ]]; then
  if [[ "${SKIP_AIC_REPLAY}" != "1" ]]; then
    echo "[pipeline] AIC: run HiSim replay with aiconfigurator timing prediction"
    mkdir -p "${AIC_HISIM_DIR}"
    AIC_REPLAY_ARGS=(
      --actual-dir "${ACTUAL_DIR}"
      --out-dir "${AIC_HISIM_DIR}"
      --model-path "${MODEL_DIR}"
      --hisim-root "${HISIM_ROOT}"
      --sglang-root "${SGLANG_ROOT}"
      --tp-size "${TP_SIZE}"
      --ep-size "${EP_SIZE}"
      --dp-size "${DP_SIZE}"
      --moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND}"
      --moe-runner-backend "${SGLANG_MOE_RUNNER_BACKEND}"
      --device "${HISIM_REPLAY_DEVICE}"
      --load-format "${LOAD_FORMAT}"
      --backend-version "0.5.9"
      --sim-accelerator-name "${AIC_SIM_ACCELERATOR_NAME}"
      --max-total-tokens "${MAX_TOTAL_TOKENS}"
      --mem-fraction-static "${MEM_FRACTION_STATIC}"
      --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
      --replay-output-length-source "${REPLAY_OUTPUT_LENGTH_SOURCE}"
      --replay-duration-source "${AIC_REPLAY_DURATION_SOURCE}"
      --predictor-source aiconfigurator
      --aic-device-name "${AIC_DEVICE_NAME}"
      --aic-database-mode "${AIC_DATABASE_MODE}"
      --aic-workload-distribution "${AIC_WORKLOAD_DISTRIBUTION}"
      --aic-module-kv-cache-dtype "${AIC_MODULE_KV_CACHE_DTYPE}"
      --aic-prefill-scale-factor "${AIC_PREFILL_SCALE_FACTOR}"
      --aic-decode-scale-factor "${AIC_DECODE_SCALE_FACTOR}"
    )
    if [[ "${AIC_STRICT_WORKLOAD_DISTRIBUTION}" == "1" || "${AIC_STRICT_WORKLOAD_DISTRIBUTION}" == "true" ]]; then
      AIC_REPLAY_ARGS+=(--aic-strict-workload-distribution)
    fi
    if [[ -n "${AIC_DATABASE_PATH}" ]]; then
      AIC_REPLAY_ARGS+=(--aic-database-path "${AIC_DATABASE_PATH}")
    fi
    if [[ "${AIC_STRICT_WORKLOAD_DISTRIBUTION}" == "1" ]]; then
      AIC_REPLAY_ARGS+=(--aic-strict-workload-distribution)
    fi
    if [[ -n "${AIC_MOE_BACKEND}" ]]; then
      AIC_REPLAY_ARGS+=(--aic-moe-backend "${AIC_MOE_BACKEND}")
    fi
    if [[ -n "${SGLANG_ATTENTION_BACKEND}" ]]; then
      AIC_REPLAY_ARGS+=(--attention-backend "${SGLANG_ATTENTION_BACKEND}")
    fi
    if [[ -n "${SGLANG_KV_CACHE_DTYPE}" ]]; then
      AIC_REPLAY_ARGS+=(--kv-cache-dtype "${SGLANG_KV_CACHE_DTYPE}")
    fi
    if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
      AIC_REPLAY_ARGS+=(--workload-path "${CANONICAL_WORKLOAD_PATH}")
    fi
    if [[ "${WORKLOAD_MODE}" == "bench" || "${WORKLOAD_MODE}" == "bench_serving" ]]; then
      AIC_REPLAY_ARGS+=(--no-clock-project-arrival --no-with-queue-start)
    fi
    if [[ "${HISIM_OFFLINE_EVENT_REPLAY}" == "1" ]]; then
      AIC_REPLAY_ARGS+=(--offline-event-replay)
    fi
    "${PYTHON}" "${SCRIPT_DIR}/run_hisim_replay.py" "${AIC_REPLAY_ARGS[@]}" \
      >"${AIC_HISIM_STDOUT}" 2>"${AIC_HISIM_STDERR}"
  elif [[ "${ALIGN_EXECUTION_PHASE}" == "gpu" ]]; then
    echo "[pipeline] AIC: HiSim replay deferred to CPU phase"
  else
    echo "[pipeline] AIC: reuse existing HiSim AIC replay"
    require_file "${AIC_HISIM_DIR}/iteration.jsonl"
  fi

  if [[ "${SKIP_AIC_COMPARE}" != "1" ]]; then
    echo "[pipeline] AIC: compare traces"
    mkdir -p "${AIC_COMPARE_DIR}"
    AIC_COMPARE_ARGS=(
      --actual-dir "${ACTUAL_DIR}" \
      --hisim-dir "${AIC_HISIM_DIR}" \
      --out-dir "${AIC_COMPARE_DIR}"
    )
    if [[ -f "${RAW_DIR}/raw_events.jsonl" ]]; then
      AIC_COMPARE_ARGS+=(--raw-dir "${RAW_DIR}")
    fi
    if [[ "${SKIP_COMPARE}" != "1" && -f "${COMPARE_DIR}/torch_profile_batch_summary.json" ]]; then
      AIC_COMPARE_ARGS+=(
        --torch-profile-summary-json
        "${COMPARE_DIR}/torch_profile_batch_summary.json"
      )
    fi
    "${PYTHON}" "${SCRIPT_DIR}/compare_traces.py" "${AIC_COMPARE_ARGS[@]}" \
      >"${AIC_COMPARE_STDOUT}" 2>"${AIC_COMPARE_STDERR}"
  else
    echo "[pipeline] AIC: compare skipped"
  fi
  if [[ -f "${AIC_COMPARE_DIR}/raw_hisim_stdout_mape.json" || -f "${AIC_COMPARE_DIR}/actual_hisim_stdout_mape.json" ]]; then
    "${PYTHON}" - "${AIC_COMPARE_DIR}" <<'PY'
import json
import sys
from pathlib import Path

compare_dir = Path(sys.argv[1])
for src_name, dst_name in (
    ("raw_hisim_stdout_mape.json", "raw_hisim_aic_stdout_mape.json"),
    ("actual_hisim_stdout_mape.json", "actual_hisim_aic_stdout_mape.json"),
    ("raw_hisim_client_mape.json", "raw_hisim_aic_client_mape.json"),
    ("actual_hisim_client_mape.json", "actual_hisim_aic_client_mape.json"),
):
    src = compare_dir / src_name
    if not src.exists():
        continue
    data = json.loads(src.read_text(encoding="utf-8"))
    old_prediction = data.get("prediction", "hisim")
    data["prediction"] = "hisim_aic"
    data["prediction_source"] = "hisim_aic"
    for row in (data.get("metrics") or {}).values():
        if old_prediction in row and "hisim_aic" not in row:
            row["hisim_aic"] = row.pop(old_prediction)
    (compare_dir / dst_name).write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
PY
  fi
  if [[ -f "${AIC_HISIM_DIR}/aic_op_breakdown.jsonl" ]]; then
    echo "[pipeline] AIC: build op breakdown visualization"
    mkdir -p "${AIC_COMPARE_DIR}"
    "${PYTHON}" "${SCRIPT_DIR}/visualize_aic_op_breakdown.py" \
      --actual-dir "${ACTUAL_DIR}" \
      --hisim-dir "${AIC_HISIM_DIR}" \
      --compare-dir "${AIC_COMPARE_DIR}" \
      --out-dir "${AIC_COMPARE_DIR}/op_breakdown_visual" \
      >"${AIC_COMPARE_DIR}/op_breakdown_visual.stdout.log" \
      2>"${AIC_COMPARE_DIR}/op_breakdown_visual.stderr.log" || \
      echo "[pipeline] AIC op breakdown visualization failed; see ${AIC_COMPARE_DIR}/op_breakdown_visual.stderr.log"
  fi
  "${PYTHON}" - "${AIC_COMPARE_DIR}" <<'PY'
import json
import sys
from pathlib import Path

compare_dir = Path(sys.argv[1])
for name in (
    "raw_hisim_aic_stdout_mape.json",
    "actual_hisim_aic_stdout_mape.json",
    "raw_hisim_aic_client_mape.json",
    "actual_hisim_aic_client_mape.json",
):
    path = compare_dir / name
    if not path.exists():
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    old_prediction = data.get("prediction", "hisim")
    data["prediction"] = "hisim_aic"
    data["prediction_source"] = "hisim_aic"
    for row in (data.get("metrics") or {}).values():
        if old_prediction in row and "hisim_aic" not in row:
            row["hisim_aic"] = row.pop(old_prediction)
        elif "hisim" in row and "hisim_aic" not in row:
            row["hisim_aic"] = row.pop("hisim")
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
fi

for SUMMARY_COMPARE_DIR in "${COMPARE_DIR}" "${AIC_COMPARE_DIR}"; do
if [[ -f "${SUMMARY_COMPARE_DIR}/stdout_trace_summary_compare.json" ]]; then
  "${PYTHON}" - "${SUMMARY_COMPARE_DIR}" <<'PY'
import json
import os
import sys
from pathlib import Path

compare_dir = Path(sys.argv[1])
summary_path = compare_dir / "stdout_trace_summary_compare.json"
mape_name = "raw_hisim_stdout_mape" if os.environ.get("MAPE_USE_RAW") == "1" else "actual_hisim_stdout_mape"
mape_path = compare_dir / f"{mape_name}.json"

summary = json.loads(summary_path.read_text(encoding="utf-8"))
mape = json.loads(mape_path.read_text(encoding="utf-8")) if mape_path.exists() else {}

metric_keys = (
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_e2e_latency_ms",
    "mean_itl_ms",
    "input_throughput",
)

print(f"[pipeline] stdout summary ({compare_dir.name})")
for name in ("actual", "raw", "hisim"):
    section = summary.get(name) or {}
    if not section:
        continue
    metrics = section.get("stdout_metrics") or {}
    selected = {key: metrics.get(key) for key in metric_keys}
    selected.update(
        {
            "completed": metrics.get("completed"),
            "num_requests": metrics.get("num_requests"),
            "total_input": metrics.get("total_input"),
            "total_output": metrics.get("total_output"),
            "stdout_source": section.get("stdout_source"),
        }
    )
    print(f"[pipeline] {name}_stdout_summary=" + json.dumps(selected, sort_keys=True))

print(f"[pipeline] {mape_name}_percent")
baseline = mape.get("baseline")
prediction = mape.get("prediction")
for key in metric_keys:
    row = ((mape.get("metrics") or {}).get(key)) or {}
    print(
        f"[pipeline] {key}: {baseline}={row.get(baseline)} "
        f"{prediction}={row.get(prediction)} "
        f"mape_percent={row.get('mape_percent')}"
    )
print(f"[pipeline] mean_mape_percent={mape.get('mean_mape_percent')}")
PY
fi
done

cat <<EOF
[pipeline] done
RUN_ROOT=${RUN_ROOT}
actual=${ACTUAL_DIR}
raw=${RAW_DIR}
hisim=${HISIM_DIR}
compare=${COMPARE_DIR}
aic_hisim=${AIC_HISIM_DIR}
aic_compare=${AIC_COMPARE_DIR}
trace=${COMPARE_DIR}/combined_trace.json
aic_trace=${AIC_COMPARE_DIR}/combined_trace.json
timeline=${COMPARE_DIR}/resource_timeline.jsonl
summary=${COMPARE_DIR}/summary.md
EOF
