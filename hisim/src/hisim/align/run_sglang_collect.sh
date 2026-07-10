#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ALIGN_RUNTIME_ROOT="${ALIGN_RUNTIME_ROOT:-/workspace/hisim_align/hisim_sglang_align}"
PYTHON="${PYTHON:-${ALIGN_RUNTIME_ROOT}/.venv-hisim/bin/python}"
HISIM_ROOT="${HISIM_ROOT:-/workspace/hisim_align/tair-kvcache/hisim}"
SGLANG_ROOT="${SGLANG_ROOT:-/workspace/hisim_align/sglang}"
COMPARE_PACKAGE_ROOT="${COMPARE_PACKAGE_ROOT:-${SCRIPT_DIR}}"
MODEL_SRC="${MODEL_SRC:-/workspace/models/DeepSeek-V4-Flash-FP8}"
COMPARE_ROOT="${COMPARE_ROOT:-/workspace/hisim_align/hisim_sglang_compare}"
RUN_ROOT="${RUN_ROOT:-${COMPARE_ROOT}/$(date +%Y%m%d_%H%M%S)}"
ACTUAL_DIR="${ACTUAL_DIR:-${RUN_ROOT}/actual}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
TP_SIZE="${TP_SIZE:-1}"
NUM_LAYERS="${NUM_LAYERS:-1}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-2048}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${ALIGN_RUNTIME_ROOT}/model_cache}"
MODEL_SRC_NAME="$(basename "${MODEL_SRC}")"
MODEL_DIR="${MODEL_DIR:-${MODEL_CACHE_ROOT}/${MODEL_SRC_NAME}_layers${NUM_LAYERS}_maxpos${MAX_POSITION_EMBEDDINGS}}"
NUM_PROMPTS="${NUM_PROMPTS:-1}"
REQUEST_RATE="${REQUEST_RATE:-1}"
RANDOM_INPUT_LEN="${RANDOM_INPUT_LEN:-16}"
RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-2}"
RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-1.0}"
BENCH_WARMUP_REQUESTS="${BENCH_WARMUP_REQUESTS:-0}"
BENCH_DATASET_PATH="${BENCH_DATASET_PATH:-${RUN_ROOT}/bench_serving_dataset.jsonl}"
BENCH_REQUEST_ID_PREFIX="${BENCH_REQUEST_ID_PREFIX:-bench_serving}"
BENCH_SEED="${BENCH_SEED:-1}"
BATCH_SIZE="${BATCH_SIZE:-}"
GENERATE_BATCH_SIZE="${GENERATE_BATCH_SIZE:-${BATCH_SIZE:-${NUM_PROMPTS}}}"
GENERATE_INPUT_LEN="${GENERATE_INPUT_LEN:-${RANDOM_INPUT_LEN}}"
GENERATE_OUTPUT_LEN="${GENERATE_OUTPUT_LEN:-${RANDOM_OUTPUT_LEN}}"
GENERATE_SHARED_PREFIX_LEN="${GENERATE_SHARED_PREFIX_LEN:-${PREFIX_LEN:-0}}"
GENERATE_TOKEN_BASE="${GENERATE_TOKEN_BASE:-1000}"
GENERATE_REQUEST_ID_PREFIX="${GENERATE_REQUEST_ID_PREFIX:-generate_batch}"
LOAD_FORMAT="${LOAD_FORMAT:-dummy}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1024}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-128}"
CACHE_ROOT="${HISIM_SGLANG_CACHE_ROOT:-/tmp/hisim_sglang_cache}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-120}"
WORKLOAD_MODE="${WORKLOAD_MODE:-direct}"
DIRECT_PROMPT="${DIRECT_PROMPT:-The capital of France is}"
ACTUAL_SGLANG_WARMUP_REQUESTS="${ACTUAL_SGLANG_WARMUP_REQUESTS:-3}"
ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
ACTUAL_SGLANG_WARMUP_RID_PREFIX="${ACTUAL_SGLANG_WARMUP_RID_PREFIX:-actual_warmup}"
ACTUAL_SGLANG_TORCH_PROFILE="${ACTUAL_SGLANG_TORCH_PROFILE:-1}"
ACTUAL_SGLANG_TORCH_PROFILE_DIR="${ACTUAL_SGLANG_TORCH_PROFILE_DIR:-${ACTUAL_DIR}/torch_profile}"
ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES="${ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES:-CPU,GPU}"
ACTUAL_SGLANG_TORCH_PROFILE_PREFIX="${ACTUAL_SGLANG_TORCH_PROFILE_PREFIX:-actual_profile}"
ACTUAL_SGLANG_PROFILE_RID_PREFIX="${ACTUAL_SGLANG_PROFILE_RID_PREFIX:-actual_profile_probe}"
ACTUAL_SGLANG_CUDA_TIMING_MODE="${ACTUAL_SGLANG_CUDA_TIMING_MODE:-off}"
ACTUAL_SGLANG_STREAM="${ACTUAL_SGLANG_STREAM:-1}"
EP_DISPATCH_ALGORITHM="${EP_DISPATCH_ALGORITHM:-}"
INIT_EXPERT_LOCATION="${INIT_EXPERT_LOCATION:-}"
EXPERT_DISTRIBUTION_RECORDER_MODE="${EXPERT_DISTRIBUTION_RECORDER_MODE:-}"
EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE="${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE:-}"
ENABLE_EXPERT_DISTRIBUTION_METRICS="${ENABLE_EXPERT_DISTRIBUTION_METRICS:-0}"
DISABLE_SHARED_EXPERTS_FUSION="${DISABLE_SHARED_EXPERTS_FUSION:-0}"
HISIM_TRACE_BUFFER_SIZE="${HISIM_TRACE_BUFFER_SIZE:-64}"
HISIM_TRACE_WARMUP_INDEX_PUT="${HISIM_TRACE_WARMUP_INDEX_PUT:-1}"
HISIM_TRACE_WARMUP_PREFILL_WRITE="${HISIM_TRACE_WARMUP_PREFILL_WRITE:-1}"
HISIM_TRACE_MICRO_EVENTS="${HISIM_TRACE_MICRO_EVENTS:-1}"
DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-1}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
REAL_CUDA_VISIBLE_DEVICES="${REAL_CUDA_VISIBLE_DEVICES:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${REAL_CUDA_VISIBLE_DEVICES}}"
SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM:-0}"
FORCE_PREPARE_MODEL="${FORCE_PREPARE_MODEL:-0}"


case "${ACTUAL_SGLANG_CUDA_TIMING_MODE}" in
  off)
    ACTUAL_SGLANG_CUDA_TIMING=0
    DEFAULT_HISIM_SGLANG_CMP_SYNC_CUDA=0
    ;;
  async)
    ACTUAL_SGLANG_CUDA_TIMING=1
    DEFAULT_HISIM_SGLANG_CMP_SYNC_CUDA=0
    ;;
  sync)
    ACTUAL_SGLANG_CUDA_TIMING=1
    DEFAULT_HISIM_SGLANG_CMP_SYNC_CUDA=1
    ;;
  *)
    echo "Unknown ACTUAL_SGLANG_CUDA_TIMING_MODE=${ACTUAL_SGLANG_CUDA_TIMING_MODE}. Expected off, async, or sync." >&2
    exit 1
    ;;
esac

if [[ -z "${HISIM_SGLANG_CMP_SYNC_CUDA:-}" ]]; then
  HISIM_SGLANG_CMP_SYNC_CUDA="${DEFAULT_HISIM_SGLANG_CMP_SYNC_CUDA}"
fi

model_ready() {
  [[ -f "${MODEL_DIR}/config.json" ]] \
    && [[ -f "${MODEL_DIR}/tokenizer.json" ]] \
    && [[ -f "${MODEL_DIR}/tokenizer_config.json" ]] \
    && [[ -f "${MODEL_DIR}/modeling_deepseek.py" ]]
}

write_bench_serving_dataset() {
  "${PYTHON}" - "${BENCH_DATASET_PATH}" "${MODEL_DIR}" "${NUM_PROMPTS}" "${GENERATE_INPUT_LEN}" "${GENERATE_OUTPUT_LEN}" "${GENERATE_SHARED_PREFIX_LEN}" "${REQUEST_RATE}" "${GENERATE_TOKEN_BASE}" "${BENCH_REQUEST_ID_PREFIX}" "${BENCH_SEED}" "${RANDOM_RANGE_RATIO}" <<'PY'
import json
import math
import random
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
num_prompts = int(sys.argv[3])
input_len = int(sys.argv[4])
output_len = int(sys.argv[5])
prefix_len = int(sys.argv[6])
request_rate_raw = sys.argv[7]
token_base = int(sys.argv[8])
rid_prefix = sys.argv[9]
seed = int(sys.argv[10])
range_ratio = float(sys.argv[11])

if num_prompts <= 0:
    raise SystemExit("NUM_PROMPTS must be > 0")
if input_len <= 0:
    raise SystemExit("GENERATE_INPUT_LEN must be > 0")
if output_len < 0:
    raise SystemExit("GENERATE_OUTPUT_LEN must be >= 0")
if prefix_len < 0 or prefix_len > input_len:
    raise SystemExit("GENERATE_SHARED_PREFIX_LEN must be in [0, GENERATE_INPUT_LEN]")

config_path = model_dir / "config.json"
if config_path.exists():
    with config_path.open("r", encoding="utf-8") as f:
        vocab_size = int(json.load(f).get("vocab_size", 32000))
else:
    vocab_size = 32000
max_token_id = max(vocab_size - 1, 1)

def token(seed_value: int) -> int:
    return 1 + (seed_value % max_token_id)

def varied_length(target: int, rng: random.Random) -> int:
    if range_ratio >= 1.0:
        return target
    low = max(1, int(target * max(0.0, range_ratio)))
    return rng.randint(low, max(low, target))

if request_rate_raw.lower() == "inf":
    request_rate = math.inf
else:
    request_rate = float(request_rate_raw)

arrival_rng = random.Random(seed)
timestamps = []
current_s = 0.0
for idx in range(num_prompts):
    timestamps.append(current_s)
    if idx != num_prompts - 1 and not math.isinf(request_rate):
        if request_rate <= 0:
            raise SystemExit("REQUEST_RATE must be > 0 or inf")
        current_s += arrival_rng.expovariate(request_rate)

length_rng = random.Random(seed + 1)
shared_prefix = [token(token_base + idx) for idx in range(prefix_len)]
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    for req_idx in range(num_prompts):
        row_input_len = varied_length(input_len, length_rng)
        row_output_len = varied_length(output_len, length_rng)
        row_prefix_len = min(prefix_len, row_input_len)
        row_shared_prefix = shared_prefix[:row_prefix_len]
        suffix_len = row_input_len - row_prefix_len
        suffix_base = token_base + 100_000 + req_idx * max(suffix_len, 1)
        suffix = [token(suffix_base + offset) for offset in range(suffix_len)]
        row = {
            "rid": f"{rid_prefix}_{req_idx:06d}",
            "timestamp": timestamps[req_idx],
            "input_length": row_input_len,
            "output_length": row_output_len,
            "input_ids": row_shared_prefix + suffix,
            "output_ids": [],
            "final_prefix_cache_len": row_prefix_len,
        }
        f.write(json.dumps(row, sort_keys=True) + "\n")
PY
}

mkdir -p "${ACTUAL_DIR}"
mkdir -p "${CACHE_ROOT}"
rm -f \
  "${ACTUAL_DIR}/client_metrics.jsonl" \
  "${ACTUAL_DIR}/client_events.jsonl" \
  "${ACTUAL_DIR}/events.jsonl" \
  "${ACTUAL_DIR}/raw_events.jsonl" \
  "${ACTUAL_DIR}/requests.jsonl" \
  "${ACTUAL_DIR}/summary.json"

export PYTHONPATH="${SCRIPT_DIR}:${COMPARE_PACKAGE_ROOT}:${HISIM_ROOT}/src:${SGLANG_ROOT}/python:${PYTHONPATH:-}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}/xdg}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${CACHE_ROOT}/flashinfer}"
export FLASHINFER_CUBIN_DIR="${FLASHINFER_CUBIN_DIR:-${FLASHINFER_WORKSPACE_BASE}/.cache/flashinfer/cubins}"
export HISIM_SGLANG_CMP_SYNC_CUDA
export SGLANG_HISIM_TRACE_DIR="${ACTUAL_DIR}"
export SGLANG_HISIM_TRACE_SOURCE="sglang_actual"
export SGLANG_HISIM_TRACE_BUFFER_SIZE="${HISIM_TRACE_BUFFER_SIZE}"
export SGLANG_HISIM_TRACE_SYNC_CUDA="${HISIM_SGLANG_CMP_SYNC_CUDA}"
export SGLANG_HISIM_TRACE_CUDA_TIMING="${ACTUAL_SGLANG_CUDA_TIMING}"
export SGLANG_HISIM_TRACE_WARMUP_INDEX_PUT="${HISIM_TRACE_WARMUP_INDEX_PUT}"
export SGLANG_HISIM_TRACE_WARMUP_PREFILL_WRITE="${HISIM_TRACE_WARMUP_PREFILL_WRITE}"
export SGLANG_HISIM_TRACE_MICRO="${SGLANG_HISIM_TRACE_MICRO:-${HISIM_TRACE_MICRO_EVENTS}}"

IGNORE_RID_PREFIXES="${SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES:-}"
append_ignore_rid_prefix() {
  local prefix="$1"
  if [[ -z "${prefix}" ]]; then
    return
  fi
  case ",${IGNORE_RID_PREFIXES}," in
    *,"${prefix}",*) ;;
    *)
      if [[ -z "${IGNORE_RID_PREFIXES}" ]]; then
        IGNORE_RID_PREFIXES="${prefix}"
      else
        IGNORE_RID_PREFIXES="${IGNORE_RID_PREFIXES},${prefix}"
      fi
      ;;
  esac
}
append_ignore_rid_prefix "${ACTUAL_SGLANG_WARMUP_RID_PREFIX}"
append_ignore_rid_prefix "HEALTH_CHECK"
if [[ "${ACTUAL_SGLANG_TORCH_PROFILE}" == "1" ]]; then
  append_ignore_rid_prefix "${ACTUAL_SGLANG_PROFILE_RID_PREFIX}"
fi
export SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES="${IGNORE_RID_PREFIXES}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
export ACTUAL_SGLANG_WARMUP_REQUESTS
export ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export ACTUAL_SGLANG_WARMUP_RID_PREFIX
export ACTUAL_SGLANG_TORCH_PROFILE
export ACTUAL_SGLANG_TORCH_PROFILE_DIR
export ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES
export ACTUAL_SGLANG_TORCH_PROFILE_PREFIX
export ACTUAL_SGLANG_PROFILE_RID_PREFIX
export ACTUAL_SGLANG_CUDA_TIMING_MODE
export ACTUAL_SGLANG_CUDA_TIMING
export ACTUAL_SGLANG_STREAM
export DISABLE_OVERLAP_SCHEDULE
export DISABLE_CUDA_GRAPH
export CUDA_GRAPH_MAX_BS
export REAL_CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES
export SGLANG_ENABLE_JIT_DEEPGEMM
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM
export TP_SIZE
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

"${PYTHON}" - "${ACTUAL_DIR}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
row = {
    "schema_version": "hisim_sglang_compare.v1",
    "source": "sglang_actual",
    "event": "collect_config",
    "phase": "instant",
    "ts": time.time(),
    "disable_overlap_schedule": os.environ.get("DISABLE_OVERLAP_SCHEDULE", "0") == "1",
    "disable_cuda_graph": os.environ.get("DISABLE_CUDA_GRAPH", "1") == "1",
    "cuda_graph_max_bs": int(os.environ.get("CUDA_GRAPH_MAX_BS", "64")),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "real_cuda_visible_devices_default": os.environ.get("REAL_CUDA_VISIBLE_DEVICES", ""),
    "sglang_enable_jit_deepgemm": os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", ""),
    "sglang_batch_invariant_ops_enable_mm_deepgemm": os.environ.get("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", ""),
    "sglang_ep_dispatch_algorithm": os.environ.get("SGLANG_EP_DISPATCH_ALGORITHM", "fake"),
    "sglang_disable_shared_experts_fusion": os.environ.get("SGLANG_DISABLE_SHARED_EXPERTS_FUSION", "1"),
    "hisim_sglang_cmp_sync_cuda": os.environ.get("HISIM_SGLANG_CMP_SYNC_CUDA", ""),
    "actual_sglang_cuda_timing_mode": os.environ.get("ACTUAL_SGLANG_CUDA_TIMING_MODE", ""),
    "actual_sglang_cuda_timing_enabled": os.environ.get("ACTUAL_SGLANG_CUDA_TIMING", "0") == "1",
    "actual_sglang_stream": os.environ.get("ACTUAL_SGLANG_STREAM", "1") == "1",
    "sglang_hisim_trace_cuda_timing": os.environ.get("SGLANG_HISIM_TRACE_CUDA_TIMING", ""),
    "trace_mode": "internal",
    "trace_backend": "sglang_hisim_trace_sink",
    "actual_warmup_request_count": int(os.environ.get("ACTUAL_SGLANG_WARMUP_REQUESTS", "0") or 0),
    "actual_flush_cache_after_warmup": os.environ.get("ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP", "1") == "1",
    "actual_warmup_rid_prefix": os.environ.get("ACTUAL_SGLANG_WARMUP_RID_PREFIX", "actual_warmup"),
    "actual_torch_profile_enabled": os.environ.get("ACTUAL_SGLANG_TORCH_PROFILE", "0") == "1",
    "actual_torch_profile_dir": os.environ.get("ACTUAL_SGLANG_TORCH_PROFILE_DIR", ""),
    "actual_torch_profile_activities": os.environ.get("ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES", ""),
    "actual_torch_profile_prefix": os.environ.get("ACTUAL_SGLANG_TORCH_PROFILE_PREFIX", ""),
    "actual_profile_rid_prefix": os.environ.get("ACTUAL_SGLANG_PROFILE_RID_PREFIX", ""),
    "trace_ignore_rid_prefixes": os.environ.get("SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES", ""),
}
with (out_dir / "events.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
PY

if [[ "${FORCE_PREPARE_MODEL}" == "1" || ! model_ready ]]; then
  if [[ ! -d "${MODEL_SRC}" ]]; then
    echo "Model cache is missing/incomplete and MODEL_SRC does not exist: ${MODEL_SRC}" >&2
    echo "Either restore ${MODEL_DIR}, set MODEL_SRC to a valid model, or set MODEL_DIR to an existing cache." >&2
    exit 1
  fi
  echo "Preparing shallow DeepSeek model config at ${MODEL_DIR}"
  "${PYTHON}" "${SCRIPT_DIR}/prepare_deepseek_min_config.py" \
    --source "${MODEL_SRC}" \
    --dest "${MODEL_DIR}" \
    --num-hidden-layers "${NUM_LAYERS}" \
    --max-position-embeddings "${MAX_POSITION_EMBEDDINGS}"
else
  echo "Reusing shallow DeepSeek model config at ${MODEL_DIR}"
fi

SERVER_LOG="${ACTUAL_DIR}/server.log"
CLIENT_OUT="${ACTUAL_DIR}/client_metrics.jsonl"
CLIENT_STDOUT="${ACTUAL_DIR}/client.stdout.log"
CLIENT_STDERR="${ACTUAL_DIR}/client.stderr.log"

echo "Launching SGLang server with internal HiSim trace sink"
echo "Actual collect overlap: DISABLE_OVERLAP_SCHEDULE=${DISABLE_OVERLAP_SCHEDULE}, HISIM_SGLANG_CMP_SYNC_CUDA=${HISIM_SGLANG_CMP_SYNC_CUDA}, DISABLE_CUDA_GRAPH=${DISABLE_CUDA_GRAPH}, CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS}"
echo "Actual collect device: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Actual collect DeepGEMM: SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM}, SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM}"
echo "Actual CUDA timing mode: ACTUAL_SGLANG_CUDA_TIMING_MODE=${ACTUAL_SGLANG_CUDA_TIMING_MODE}, SGLANG_HISIM_TRACE_CUDA_TIMING=${SGLANG_HISIM_TRACE_CUDA_TIMING}"
echo "Actual collect warmup requests: ACTUAL_SGLANG_WARMUP_REQUESTS=${ACTUAL_SGLANG_WARMUP_REQUESTS}"
echo "Actual collect flush after warmup: ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "Actual collect stream: ACTUAL_SGLANG_STREAM=${ACTUAL_SGLANG_STREAM}"
echo "Actual collect EP dispatch: EP_DISPATCH_ALGORITHM=${EP_DISPATCH_ALGORITHM}, INIT_EXPERT_LOCATION=${INIT_EXPERT_LOCATION}"
echo "Actual collect expert recorder: EXPERT_DISTRIBUTION_RECORDER_MODE=${EXPERT_DISTRIBUTION_RECORDER_MODE}, ENABLE_EXPERT_DISTRIBUTION_METRICS=${ENABLE_EXPERT_DISTRIBUTION_METRICS}"
echo "Actual collect shared experts fusion: DISABLE_SHARED_EXPERTS_FUSION=${DISABLE_SHARED_EXPERTS_FUSION}"
echo "Actual torch profiler probe: ACTUAL_SGLANG_TORCH_PROFILE=${ACTUAL_SGLANG_TORCH_PROFILE}, dir=${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
echo "Actual trace ignored rid prefixes: SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES=${SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES}"
SERVER_ARGS=(
  --model-path "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --load-format "${LOAD_FORMAT}"
  --trust-remote-code
  --skip-server-warmup
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-total-tokens "${MAX_TOTAL_TOKENS}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
)

if [[ "${DISABLE_OVERLAP_SCHEDULE}" == "1" ]]; then
  SERVER_ARGS+=(--disable-overlap-schedule)
fi

if [[ "${DISABLE_CUDA_GRAPH}" == "1" ]]; then
  SERVER_ARGS+=(--disable-cuda-graph)
else
  SERVER_ARGS+=(--cuda-graph-max-bs "${CUDA_GRAPH_MAX_BS}")
fi

if [[ -n "${SGLANG_EP_DISPATCH_ALGORITHM:-}" ]]; then
  SERVER_ARGS+=(--ep-dispatch-algorithm "${SGLANG_EP_DISPATCH_ALGORITHM}")
fi

if [[ -n "${INIT_EXPERT_LOCATION}" ]]; then
  SERVER_ARGS+=(--init-expert-location "${INIT_EXPERT_LOCATION}")
fi

if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_MODE}" ]]; then
  SERVER_ARGS+=(--expert-distribution-recorder-mode "${EXPERT_DISTRIBUTION_RECORDER_MODE}")
fi

if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE}" ]]; then
  SERVER_ARGS+=(--expert-distribution-recorder-buffer-size "${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE}")
fi

if [[ "${ENABLE_EXPERT_DISTRIBUTION_METRICS}" == "1" ]]; then
  SERVER_ARGS+=(--enable-expert-distribution-metrics)
fi

if [[ "${SGLANG_DISABLE_SHARED_EXPERTS_FUSION:-0}" == "1" ]]; then
  SERVER_ARGS+=(--disable-shared-experts-fusion)
fi


SERVER_ARGS+=(
  --hisim-trace-dir "${ACTUAL_DIR}"
  --hisim-trace-source "sglang_actual"
  --hisim-trace-buffer-size "${HISIM_TRACE_BUFFER_SIZE}"
)
if [[ "${HISIM_SGLANG_CMP_SYNC_CUDA}" == "0" ]]; then
  SERVER_ARGS+=(--no-hisim-trace-sync-cuda)
else
  SERVER_ARGS+=(--hisim-trace-sync-cuda)
fi

"${PYTHON}" "${SCRIPT_DIR}/sglang_launch_collect.py" \
  "${SERVER_ARGS[@]}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

server_ready_from_log() {
  [[ -f "${SERVER_LOG}" ]] \
    && grep -Eq "The server is fired up and ready|Application startup complete|Uvicorn running" "${SERVER_LOG}"
}

echo "Waiting for server at http://${HOST}:${PORT}"
SERVER_READY=0
for _ in $(seq 1 "${SERVER_READY_TIMEOUT}"); do
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "SGLang server exited before becoming ready. Tail of ${SERVER_LOG}:" >&2
    tail -n 120 "${SERVER_LOG}" >&2 || true
    wait "${SERVER_PID}" || true
    exit 1
  fi
  if server_ready_from_log; then
    SERVER_READY=1
    break
  fi
  if curl -fsS --connect-timeout 1 --max-time 2 "http://${HOST}:${PORT}/server_info" -o /dev/null >/dev/null 2>&1; then
    SERVER_READY=1
    break
  fi
  sleep 1
done

if [[ "${SERVER_READY}" != "1" ]]; then
  echo "Timed out waiting for SGLang server. Tail of ${SERVER_LOG}:" >&2
  tail -n 120 "${SERVER_LOG}" >&2 || true
  exit 1
fi

case "${WORKLOAD_MODE}" in
  bench|bench_serving)
    echo "Running bench_serving normal workload"
    write_bench_serving_dataset
    ACTUAL_BENCH_ARGS=(
      -m hisim.simulation.bench_serving
      --bench-mode normal
      --backend sglang
      --host "${HOST}"
      --port "${PORT}"
      --model "${MODEL_DIR}"
      --tokenizer "${MODEL_DIR}"
      --dataset-name hisim-collection
      --dataset-path "${BENCH_DATASET_PATH}"
      --num-prompts "${NUM_PROMPTS}"
      --request-rate "${REQUEST_RATE}"
      --warmup-requests "${ACTUAL_SGLANG_WARMUP_REQUESTS}"
      --warmup-rid-prefix "${ACTUAL_SGLANG_WARMUP_RID_PREFIX}"
      --request-id-prefix "${BENCH_REQUEST_ID_PREFIX}"
      --use-trace-timestamps
      --disable-tqdm
      --output-details
      --output-file "${CLIENT_OUT}"
    )
    if [[ "${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}" == "1" ]]; then
      ACTUAL_BENCH_ARGS+=(--flush-cache)
    fi
    if [[ "${ACTUAL_SGLANG_STREAM}" != "1" ]]; then
      ACTUAL_BENCH_ARGS+=(--disable-stream)
    fi
    "${PYTHON}" "${ACTUAL_BENCH_ARGS[@]}" \
      >"${CLIENT_STDOUT}" 2>"${CLIENT_STDERR}"
    ;;

  generate_batch|direct_batch)
    echo "Running batched /generate workload"
    echo "Batched /generate payload: batch_size=${GENERATE_BATCH_SIZE}, input_len=${GENERATE_INPUT_LEN}, output_len=${GENERATE_OUTPUT_LEN}, shared_prefix_len=${GENERATE_SHARED_PREFIX_LEN}"
    ACTUAL_CLIENT_ARGS=(
      --host "${HOST}"
      --port "${PORT}"
      --out-dir "${ACTUAL_DIR}"
      --mode "${WORKLOAD_MODE}"
      --model-dir "${MODEL_DIR}"
      --direct-prompt "${DIRECT_PROMPT}"
      --random-output-len "${RANDOM_OUTPUT_LEN}"
      --generate-batch-size "${GENERATE_BATCH_SIZE}"
      --generate-input-len "${GENERATE_INPUT_LEN}"
      --generate-output-len "${GENERATE_OUTPUT_LEN}"
      --generate-shared-prefix-len "${GENERATE_SHARED_PREFIX_LEN}"
      --generate-token-base "${GENERATE_TOKEN_BASE}"
      --generate-request-id-prefix "${GENERATE_REQUEST_ID_PREFIX}"
      --warmup-requests "${ACTUAL_SGLANG_WARMUP_REQUESTS}"
      --warmup-rid-prefix "${ACTUAL_SGLANG_WARMUP_RID_PREFIX}"
      --timeout "${CLIENT_TIMEOUT}"
    )
    if [[ "${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(--flush-cache-after-warmup)
    else
      ACTUAL_CLIENT_ARGS+=(--no-flush-cache-after-warmup)
    fi
    if [[ "${ACTUAL_SGLANG_STREAM}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(--stream)
    else
      ACTUAL_CLIENT_ARGS+=(--no-stream)
    fi
    if [[ "${ACTUAL_SGLANG_TORCH_PROFILE}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(
        --torch-profile-dir "${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
        --torch-profile-activities "${ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES}"
        --torch-profile-prefix "${ACTUAL_SGLANG_TORCH_PROFILE_PREFIX}"
        --profile-probe-rid-prefix "${ACTUAL_SGLANG_PROFILE_RID_PREFIX}"
      )
    fi
    "${PYTHON}" "${SCRIPT_DIR}/actual_sglang_client.py" \
      "${ACTUAL_CLIENT_ARGS[@]}" \
      >"${CLIENT_STDOUT}" 2>"${CLIENT_STDERR}"
    ;;

  direct|generate)
    echo "Running direct /generate workload"
    ACTUAL_CLIENT_ARGS=(
      --host "${HOST}"
      --port "${PORT}"
      --out-dir "${ACTUAL_DIR}"
      --mode "${WORKLOAD_MODE}"
      --model-dir "${MODEL_DIR}"
      --direct-prompt "${DIRECT_PROMPT}"
      --random-output-len "${RANDOM_OUTPUT_LEN}"
      --generate-batch-size "${GENERATE_BATCH_SIZE}"
      --generate-input-len "${GENERATE_INPUT_LEN}"
      --generate-output-len "${GENERATE_OUTPUT_LEN}"
      --generate-shared-prefix-len "${GENERATE_SHARED_PREFIX_LEN}"
      --generate-token-base "${GENERATE_TOKEN_BASE}"
      --generate-request-id-prefix "${GENERATE_REQUEST_ID_PREFIX}"
      --warmup-requests "${ACTUAL_SGLANG_WARMUP_REQUESTS}"
      --warmup-rid-prefix "${ACTUAL_SGLANG_WARMUP_RID_PREFIX}"
      --timeout "${CLIENT_TIMEOUT}"
    )
    if [[ "${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(--flush-cache-after-warmup)
    else
      ACTUAL_CLIENT_ARGS+=(--no-flush-cache-after-warmup)
    fi
    if [[ "${ACTUAL_SGLANG_STREAM}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(--stream)
    else
      ACTUAL_CLIENT_ARGS+=(--no-stream)
    fi
    if [[ "${ACTUAL_SGLANG_TORCH_PROFILE}" == "1" ]]; then
      ACTUAL_CLIENT_ARGS+=(
        --torch-profile-dir "${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
        --torch-profile-activities "${ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES}"
        --torch-profile-prefix "${ACTUAL_SGLANG_TORCH_PROFILE_PREFIX}"
        --profile-probe-rid-prefix "${ACTUAL_SGLANG_PROFILE_RID_PREFIX}"
      )
    fi
    "${PYTHON}" "${SCRIPT_DIR}/actual_sglang_client.py" \
      "${ACTUAL_CLIENT_ARGS[@]}" \
      >"${CLIENT_STDOUT}" 2>"${CLIENT_STDERR}"
    ;;

  *)
    echo "Unknown WORKLOAD_MODE=${WORKLOAD_MODE}. Expected direct, generate_batch, or bench_serving." >&2
    exit 1
    ;;
esac

echo "Flushing HiSim trace collector"
curl -fsS "http://${HOST}:${PORT}/flush_hisim_trace" >/dev/null || true
sleep 2

echo "RUN_ROOT=${RUN_ROOT}"
echo "Actual trace directory: ${ACTUAL_DIR}"
echo "Next: run_hisim_replay.py --actual-dir ${ACTUAL_DIR} --out-dir ${RUN_ROOT}/hisim --model-path ${MODEL_DIR}"
