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
EP_SIZE="${EP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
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
CANONICAL_WORKLOAD_PATH="${CANONICAL_WORKLOAD_PATH:-}"
GSP_ORDER_POLICY="${GSP_ORDER_POLICY:-legacy}"
GSP_NUM_GROUPS="${GSP_NUM_GROUPS:-1}"
GSP_PROMPTS_PER_GROUP="${GSP_PROMPTS_PER_GROUP:-${GENERATE_BATCH_SIZE}}"
GSP_CONTENT_SEED="${GSP_CONTENT_SEED:-11}"
GSP_ORDER_SEED="${GSP_ORDER_SEED:-11}"
GSP_ARRIVAL_SEED="${GSP_ARRIVAL_SEED:-11}"
GSP_VOCAB_SIZE="${GSP_VOCAB_SIZE:-32000}"
GSP_SESSION_PREFIX_PREWARM="${GSP_SESSION_PREFIX_PREWARM:-0}"
GSP_SESSION_PREFIX_WARMUP_RID_PREFIX="${GSP_SESSION_PREFIX_WARMUP_RID_PREFIX:-session_prefix_warmup}"
SGLANG_RANDOM_SEED="${SGLANG_RANDOM_SEED:-1}"
WORKLOAD_TEXT_VALIDATION="${WORKLOAD_TEXT_VALIDATION:-1}"
WORKLOAD_EXPECTED_SHAPE_SHA256="${WORKLOAD_EXPECTED_SHAPE_SHA256:-}"
LOAD_FORMAT="${LOAD_FORMAT:-dummy}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1024}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-128}"
CACHE_ROOT="${HISIM_SGLANG_CACHE_ROOT:-/tmp/hisim_sglang_cache}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-120}"
WORKLOAD_MODE="${WORKLOAD_MODE:-direct}"
DIRECT_PROMPT="${DIRECT_PROMPT:-The capital of France is}"
ACTUAL_SGLANG_WARMUP_REQUESTS="${ACTUAL_SGLANG_WARMUP_REQUESTS:-2}"
ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
ACTUAL_SGLANG_WARMUP_RID_PREFIX="${ACTUAL_SGLANG_WARMUP_RID_PREFIX:-actual_warmup}"
ACTUAL_SGLANG_TORCH_PROFILE="${ACTUAL_SGLANG_TORCH_PROFILE:-1}"
ACTUAL_SGLANG_TORCH_PROFILE_DIR="${ACTUAL_SGLANG_TORCH_PROFILE_DIR:-${ACTUAL_DIR}/torch_profile}"
ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES="${ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES:-CPU,GPU}"
ACTUAL_SGLANG_TORCH_PROFILE_PREFIX="${ACTUAL_SGLANG_TORCH_PROFILE_PREFIX:-actual_profile}"
ACTUAL_SGLANG_PROFILE_RID_PREFIX="${ACTUAL_SGLANG_PROFILE_RID_PREFIX:-actual_profile_probe}"
ACTUAL_SGLANG_CUDA_TIMING_MODE="${ACTUAL_SGLANG_CUDA_TIMING_MODE:-off}"
ACTUAL_SGLANG_STREAM="${ACTUAL_SGLANG_STREAM:-1}"
EP_DISPATCH_ALGORITHM="${EP_DISPATCH_ALGORITHM-${SGLANG_EP_DISPATCH_ALGORITHM-}}"
INIT_EXPERT_LOCATION="${INIT_EXPERT_LOCATION:-}"
EXPERT_DISTRIBUTION_RECORDER_MODE="${EXPERT_DISTRIBUTION_RECORDER_MODE:-}"
EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE="${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE:-}"
ENABLE_EXPERT_DISTRIBUTION_METRICS="${ENABLE_EXPERT_DISTRIBUTION_METRICS:-0}"
DISABLE_SHARED_EXPERTS_FUSION="${DISABLE_SHARED_EXPERTS_FUSION:-${SGLANG_DISABLE_SHARED_EXPERTS_FUSION:-0}}"
SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION="${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION:-0}"
HISIM_TRACE_BUFFER_SIZE="${HISIM_TRACE_BUFFER_SIZE:-64}"
HISIM_TRACE_WARMUP_INDEX_PUT="${HISIM_TRACE_WARMUP_INDEX_PUT:-1}"
HISIM_TRACE_WARMUP_PREFILL_WRITE="${HISIM_TRACE_WARMUP_PREFILL_WRITE:-1}"
HISIM_TRACE_MICRO_EVENTS="${HISIM_TRACE_MICRO_EVENTS:-1}"
DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-1}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
REAL_CUDA_VISIBLE_DEVICES="${REAL_CUDA_VISIBLE_DEVICES:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${REAL_CUDA_VISIBLE_DEVICES}}"
SGLANG_NUMA_NODES="${SGLANG_NUMA_NODES:-}"
SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM:-0}"
SGLANG_MOE_A2A_BACKEND="${SGLANG_MOE_A2A_BACKEND:-none}"
SGLANG_MOE_RUNNER_BACKEND="${SGLANG_MOE_RUNNER_BACKEND:-auto}"
FORCE_PREPARE_MODEL="${FORCE_PREPARE_MODEL:-0}"

if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" && -z "${CANONICAL_WORKLOAD_PATH}" ]]; then
  echo "GSP_SESSION_PREFIX_PREWARM=1 requires CANONICAL_WORKLOAD_PATH" >&2
  exit 1
fi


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

validate_stream_text_output() {
  if [[ "${WORKLOAD_TEXT_VALIDATION}" != "1" \
        || ( "${WORKLOAD_MODE}" != "bench" && "${WORKLOAD_MODE}" != "bench_serving" ) \
        || "${ACTUAL_SGLANG_STREAM}" != "1" ]]; then
    return 0
  fi
  local content_parameter="GENERATE_TOKEN_BASE"
  local content_value="${GENERATE_TOKEN_BASE}"
  if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
    content_parameter="GSP_CONTENT_SEED"
    content_value="${GSP_CONTENT_SEED}"
  fi
  "${PYTHON}" "${SCRIPT_DIR}/validate_stream_text_output.py" \
    --metrics-path "${ACTUAL_DIR}/client_metrics.jsonl" \
    --dataset-path "${BENCH_DATASET_PATH}" \
    --output-path "${ACTUAL_DIR}/workload_text_guard.json" \
    --expected-request-count "${NUM_PROMPTS}" \
    --expected-shape-sha256 "${WORKLOAD_EXPECTED_SHAPE_SHA256}" \
    --phase actual \
    --content-parameter "${content_parameter}" \
    --content-value "${content_value}"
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

reuse_raw_guarded_bench_dataset() {
  local raw_guard_path="${RUN_ROOT}/raw_sglang/workload_text_guard.json"
  [[ -s "${BENCH_DATASET_PATH}" && -s "${raw_guard_path}" ]] || return 1
  "${PYTHON}" - "${BENCH_DATASET_PATH}" "${raw_guard_path}" "${GENERATE_TOKEN_BASE}" "${NUM_PROMPTS}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

dataset_path = Path(sys.argv[1])
guard_path = Path(sys.argv[2])
content_value = str(sys.argv[3])
expected_request_count = int(sys.argv[4])
try:
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
except (OSError, ValueError, json.JSONDecodeError):
    raise SystemExit(1)
valid = (
    guard.get("phase") == "raw"
    and guard.get("passed") is True
    and guard.get("content_parameter") == "GENERATE_TOKEN_BASE"
    and str(guard.get("content_value")) == content_value
    and int(guard.get("expected_request_count") or -1) == expected_request_count
    and guard.get("dataset_sha256") == dataset_sha256
)
raise SystemExit(0 if valid else 1)
PY
}

materialize_canonical_workload() {
  if [[ -z "${CANONICAL_WORKLOAD_PATH}" ]]; then
    return
  fi
  local rid_prefix="${GENERATE_REQUEST_ID_PREFIX}"
  if [[ "${WORKLOAD_MODE}" == "bench" || "${WORKLOAD_MODE}" == "bench_serving" ]]; then
    rid_prefix="${BENCH_REQUEST_ID_PREFIX}"
  fi
  local gsp_args=(
    --workload-path "${CANONICAL_WORKLOAD_PATH}" \
    --order-policy "${GSP_ORDER_POLICY}" \
    --num-groups "${GSP_NUM_GROUPS}" \
    --prompts-per-group "${GSP_PROMPTS_PER_GROUP}" \
    --num-prompts "${NUM_PROMPTS}" \
    --content-seed "${GSP_CONTENT_SEED}" \
    --order-seed "${GSP_ORDER_SEED}" \
    --arrival-seed "${GSP_ARRIVAL_SEED}" \
    --request-rate "${REQUEST_RATE}" \
    --input-length "${GENERATE_INPUT_LEN}" \
    --output-length "${GENERATE_OUTPUT_LEN}" \
    --shared-prefix-length "${GENERATE_SHARED_PREFIX_LEN}" \
    --vocab-size "${GSP_VOCAB_SIZE}" \
    --rid-prefix "${rid_prefix}"
  )
  if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" ]]; then
    gsp_args+=(--session-prefix-prewarm)
  fi
  "${PYTHON}" "${SCRIPT_DIR}/gsp_workload.py" "${gsp_args[@]}"
}

mkdir -p "${ACTUAL_DIR}"
mkdir -p "${CACHE_ROOT}"
rm -f \
  "${ACTUAL_DIR}/client_metrics.jsonl" \
  "${ACTUAL_DIR}/client_events.jsonl" \
  "${ACTUAL_DIR}/events.jsonl" \
  "${ACTUAL_DIR}/raw_events.jsonl" \
  "${ACTUAL_DIR}/requests.jsonl" \
  "${ACTUAL_DIR}/summary.json" \
  "${ACTUAL_DIR}/workload_text_guard.json" \
  "${ACTUAL_DIR}/torch_profile_manifest.json"

if [[ "${ACTUAL_SGLANG_TORCH_PROFILE}" == "1" ]]; then
  mkdir -p "${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
  find "${ACTUAL_SGLANG_TORCH_PROFILE_DIR}" \
    -type f -name '*.trace.json*' -delete
fi

materialize_canonical_workload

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
export SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY="${SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY:-1}"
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
if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" ]]; then
  append_ignore_rid_prefix "${GSP_SESSION_PREFIX_WARMUP_RID_PREFIX}"
fi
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
if [[ "${ACTUAL_SGLANG_TORCH_PROFILE}" == "1" ]]; then
  export SGLANG_TORCH_PROFILER_DIR="${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
fi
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
export SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION
export TP_SIZE
export EP_SIZE
export DP_SIZE
export CANONICAL_WORKLOAD_PATH
export GSP_ORDER_POLICY
export GSP_NUM_GROUPS
export GSP_PROMPTS_PER_GROUP
export GSP_CONTENT_SEED
export GSP_ORDER_SEED
export GSP_ARRIVAL_SEED
export GSP_SESSION_PREFIX_PREWARM
export GSP_SESSION_PREFIX_WARMUP_RID_PREFIX
export SGLANG_MOE_A2A_BACKEND
export SGLANG_MOE_RUNNER_BACKEND
export SGLANG_ATTENTION_BACKEND
export SGLANG_KV_CACHE_DTYPE
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

"${PYTHON}" - "${ACTUAL_DIR}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
workload_path = os.environ.get("CANONICAL_WORKLOAD_PATH", "").strip()
workload_manifest = {}
if workload_path:
    manifest_path = Path(workload_path).with_suffix(".manifest.json")
    with manifest_path.open("r", encoding="utf-8") as stream:
        workload_manifest = json.load(stream)
row = {
    "schema_version": "hisim_sglang_compare.v1",
    "source": "sglang_actual",
    "event": "collect_config",
    "phase": "instant",
    "ts": time.time(),
    "disable_overlap_schedule": os.environ.get("DISABLE_OVERLAP_SCHEDULE", "0") == "1",
    "disable_cuda_graph": os.environ.get("DISABLE_CUDA_GRAPH", "1") == "1",
    "cuda_graph_max_bs": int(os.environ.get("CUDA_GRAPH_MAX_BS", "64")),
    "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "real_cuda_visible_devices_default": os.environ.get("REAL_CUDA_VISIBLE_DEVICES", ""),
    "tp_size": int(os.environ.get("TP_SIZE", "1")),
    "ep_size": int(os.environ.get("EP_SIZE", "1")),
    "dp_size": int(os.environ.get("DP_SIZE", "1")),
    "sglang_moe_a2a_backend": os.environ.get("SGLANG_MOE_A2A_BACKEND", "none"),
    "sglang_moe_runner_backend": os.environ.get("SGLANG_MOE_RUNNER_BACKEND", "auto"),
    "sglang_enable_jit_deepgemm": os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", ""),
    "sglang_batch_invariant_ops_enable_mm_deepgemm": os.environ.get("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", ""),
    "sglang_ep_dispatch_algorithm": os.environ.get("SGLANG_EP_DISPATCH_ALGORITHM", "fake"),
    "sglang_disable_shared_experts_fusion": os.environ.get("SGLANG_DISABLE_SHARED_EXPERTS_FUSION", "1"),
    "sglang_enable_flashinfer_allreduce_fusion": os.environ.get(
        "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION", "0"
    ) == "1",
    "hisim_sglang_cmp_sync_cuda": os.environ.get("HISIM_SGLANG_CMP_SYNC_CUDA", ""),
    "actual_sglang_cuda_timing_mode": os.environ.get("ACTUAL_SGLANG_CUDA_TIMING_MODE", ""),
    "actual_sglang_cuda_timing_enabled": os.environ.get("ACTUAL_SGLANG_CUDA_TIMING", "0") == "1",
    "actual_sglang_stream": os.environ.get("ACTUAL_SGLANG_STREAM", "1") == "1",
    "sglang_hisim_trace_cuda_timing": os.environ.get("SGLANG_HISIM_TRACE_CUDA_TIMING", ""),
    "sglang_hisim_trace_primary_rank_only": os.environ.get("SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY", "1") == "1",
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
    "attention_backend": os.environ.get("SGLANG_ATTENTION_BACKEND", ""),
    "kv_cache_dtype": os.environ.get("SGLANG_KV_CACHE_DTYPE", ""),
    "sglang_random_seed": int(os.environ.get("SGLANG_RANDOM_SEED", "1")),
    "canonical_workload_path": workload_path or None,
    "workload_sha256": workload_manifest.get("workload_sha256"),
    "workload_content_sha256": workload_manifest.get("content_sha256"),
    "workload_arrival_base_sha256": workload_manifest.get("arrival_base_sha256"),
    "gsp_order_policy": workload_manifest.get("order_policy"),
    "gsp_num_groups": workload_manifest.get("num_groups"),
    "gsp_prompts_per_group": workload_manifest.get("prompts_per_group"),
    "gsp_content_seed": workload_manifest.get("content_seed"),
    "gsp_order_seed": workload_manifest.get("order_seed"),
    "gsp_arrival_seed": workload_manifest.get("arrival_seed"),
    "gsp_session_prefix_prewarm": bool(
        workload_manifest.get("session_prefix_prewarm", False)
    ),
    "gsp_session_prefix_warmup_request_count": int(
        workload_manifest.get("session_prefix_warmup_request_count", 0) or 0
    ),
    "generate_token_base": int(os.environ.get("GENERATE_TOKEN_BASE", "1000")),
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
echo "Actual collect NUMA nodes: SGLANG_NUMA_NODES=${SGLANG_NUMA_NODES:-disabled}"
echo "Actual collect topology: TP_SIZE=${TP_SIZE}, EP_SIZE=${EP_SIZE}, DP_SIZE=${DP_SIZE}, MOE_A2A=${SGLANG_MOE_A2A_BACKEND}, MOE_RUNNER=${SGLANG_MOE_RUNNER_BACKEND}"
echo "Actual collect DeepGEMM: SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM}, SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM}"
echo "Actual collect deterministic seed: SGLANG_RANDOM_SEED=${SGLANG_RANDOM_SEED}"
echo "Actual CUDA timing mode: ACTUAL_SGLANG_CUDA_TIMING_MODE=${ACTUAL_SGLANG_CUDA_TIMING_MODE}, SGLANG_HISIM_TRACE_CUDA_TIMING=${SGLANG_HISIM_TRACE_CUDA_TIMING}"
echo "Actual collect warmup requests: ACTUAL_SGLANG_WARMUP_REQUESTS=${ACTUAL_SGLANG_WARMUP_REQUESTS}"
echo "Actual collect flush after warmup: ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "Actual collect stream: ACTUAL_SGLANG_STREAM=${ACTUAL_SGLANG_STREAM}"
echo "Actual collect EP dispatch: EP_DISPATCH_ALGORITHM=${EP_DISPATCH_ALGORITHM}, INIT_EXPERT_LOCATION=${INIT_EXPERT_LOCATION}"
echo "Actual collect expert recorder: EXPERT_DISTRIBUTION_RECORDER_MODE=${EXPERT_DISTRIBUTION_RECORDER_MODE}, ENABLE_EXPERT_DISTRIBUTION_METRICS=${ENABLE_EXPERT_DISTRIBUTION_METRICS}"
echo "Actual collect shared experts fusion: DISABLE_SHARED_EXPERTS_FUSION=${DISABLE_SHARED_EXPERTS_FUSION}"
echo "Actual collect FlashInfer allreduce fusion: SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION=${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION}"
echo "Actual torch profiler probe: ACTUAL_SGLANG_TORCH_PROFILE=${ACTUAL_SGLANG_TORCH_PROFILE}, dir=${ACTUAL_SGLANG_TORCH_PROFILE_DIR}"
echo "Actual trace ignored rid prefixes: SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES=${SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES}"
echo "Actual trace writer policy: SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY=${SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY}"
SERVER_ARGS=(
  --model-path "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --ep-size "${EP_SIZE}"
  --dp-size "${DP_SIZE}"
  --moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND}"
  --moe-runner-backend "${SGLANG_MOE_RUNNER_BACKEND}"
  --load-format "${LOAD_FORMAT}"
  --trust-remote-code
  --skip-server-warmup
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-total-tokens "${MAX_TOTAL_TOKENS}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --random-seed "${SGLANG_RANDOM_SEED}"
)

if [[ -n "${SGLANG_NUMA_NODES}" ]]; then
  read -r -a sglang_numa_node_args <<<"${SGLANG_NUMA_NODES}"
  expected_numa_node_count=$((TP_SIZE * DP_SIZE))
  if (( ${#sglang_numa_node_args[@]} != expected_numa_node_count )); then
    echo "SGLANG_NUMA_NODES must contain ${expected_numa_node_count} entries for TP_SIZE=${TP_SIZE}, DP_SIZE=${DP_SIZE}; got ${#sglang_numa_node_args[@]}" >&2
    exit 1
  fi
  SERVER_ARGS+=(--numa-node "${sglang_numa_node_args[@]}")
fi

if [[ -n "${SGLANG_ATTENTION_BACKEND:-}" ]]; then
  SERVER_ARGS+=(--attention-backend "${SGLANG_ATTENTION_BACKEND}")
fi

if [[ -n "${SGLANG_KV_CACHE_DTYPE:-}" ]]; then
  SERVER_ARGS+=(--kv-cache-dtype "${SGLANG_KV_CACHE_DTYPE}")
fi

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

if [[ "${DISABLE_SHARED_EXPERTS_FUSION}" == "1" ]]; then
  SERVER_ARGS+=(--disable-shared-experts-fusion)
fi

if [[ "${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION}" == "1" ]]; then
  SERVER_ARGS+=(--enable-flashinfer-allreduce-fusion)
fi


SERVER_ARGS+=(
  --hisim-trace-dir "${ACTUAL_DIR}"
  --hisim-trace-source "sglang_actual"
  --hisim-trace-buffer-size "${HISIM_TRACE_BUFFER_SIZE}"
)
if [[ "${SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY}" == "0" ]]; then
  SERVER_ARGS+=(--no-hisim-trace-primary-rank-only)
else
  SERVER_ARGS+=(--hisim-trace-primary-rank-only)
fi
if [[ "${HISIM_SGLANG_CMP_SYNC_CUDA}" == "0" ]]; then
  SERVER_ARGS+=(--no-hisim-trace-sync-cuda)
else
  SERVER_ARGS+=(--hisim-trace-sync-cuda)
fi

if ! command -v setsid >/dev/null 2>&1; then
  echo "setsid is required to isolate and clean up the SGLang server process group." >&2
  exit 1
fi

setsid "${PYTHON}" "${SCRIPT_DIR}/sglang_launch_collect.py" \
  "${SERVER_ARGS[@]}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
SERVER_PGID="${SERVER_PID}"

server_group_has_live_processes() {
  ps -eo pgid=,stat= | awk -v pgid="${SERVER_PGID}" \
    '$1 == pgid && $2 !~ /^Z/ { found = 1 } END { exit(found ? 0 : 1) }'
}

cleanup() {
  local cleanup_status=0
  local _
  trap - EXIT
  if server_group_has_live_processes; then
    kill -TERM -- "-${SERVER_PGID}" >/dev/null 2>&1 || true
    for _ in $(seq 1 30); do
      if ! server_group_has_live_processes; then
        break
      fi
      sleep 0.5
    done
  fi
  if server_group_has_live_processes; then
    kill -KILL -- "-${SERVER_PGID}" >/dev/null 2>&1 || true
    for _ in $(seq 1 20); do
      if ! server_group_has_live_processes; then
        break
      fi
      sleep 0.25
    done
  fi
  wait "${SERVER_PID}" >/dev/null 2>&1 || true
  if server_group_has_live_processes; then
    echo "SGLang server process group ${SERVER_PGID} did not exit cleanly." >&2
    cleanup_status=1
  fi
  return "${cleanup_status}"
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

# Persist the resolved SGLang server arguments for later HiSim+AIC replay.
# Manual replay options may override these values, but keeping the actual
# record lets standalone replay reproduce the measured backend by default.
curl -fsS --connect-timeout 2 --max-time 10 \
  "http://${HOST}:${PORT}/server_info" \
  -o "${ACTUAL_DIR}/server_info.json" || true

case "${WORKLOAD_MODE}" in
  bench|bench_serving)
    echo "Running bench_serving normal workload"
    if [[ -z "${CANONICAL_WORKLOAD_PATH}" ]]; then
      if reuse_raw_guarded_bench_dataset; then
        echo "Reusing byte-identical raw-guarded bench dataset for actual collection"
      else
        write_bench_serving_dataset
      fi
    fi
    ACTUAL_BENCH_ARGS=(
      -m hisim.simulation.bench_serving
      --bench-mode normal
      --simulation-ingress-envelope-mode off
      --simulation-ingress-envelope-ms 0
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
    if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" ]]; then
      ACTUAL_BENCH_ARGS+=(
        --session-prefix-prewarm
        --session-prefix-prewarm-workload-path "${CANONICAL_WORKLOAD_PATH}"
        --session-prefix-warmup-rid-prefix "${GSP_SESSION_PREFIX_WARMUP_RID_PREFIX}"
      )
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
    if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
      ACTUAL_CLIENT_ARGS+=(--workload-path "${CANONICAL_WORKLOAD_PATH}")
    fi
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

# Wait for every TP/EP worker rank to leave before replay or the next point.
cleanup

validate_stream_text_output

echo "RUN_ROOT=${RUN_ROOT}"
echo "Actual trace directory: ${ACTUAL_DIR}"
echo "Next: run_hisim_replay.py --actual-dir ${ACTUAL_DIR} --out-dir ${RUN_ROOT}/hisim --model-path ${MODEL_DIR}"
