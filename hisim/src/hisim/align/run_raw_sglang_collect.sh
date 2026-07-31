#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ALIGN_RUNTIME_ROOT="${ALIGN_RUNTIME_ROOT:-/workspace/hisim_align/hisim_sglang_align}"
PYTHON="${PYTHON:-${ALIGN_RUNTIME_ROOT}/.venv-hisim/bin/python}"
HISIM_ROOT="${HISIM_ROOT:-/workspace/hisim_align/tair-kvcache/hisim}"
SGLANG_ROOT="${SGLANG_ROOT:-/workspace/hisim_align/sglang}"
COMPARE_PACKAGE_ROOT="${COMPARE_PACKAGE_ROOT:-${SCRIPT_DIR}}"
MODEL_SRC="${MODEL_SRC:-/workspace/models/DeepSeek-V4-Flash-FP8}"
COMPARE_ROOT="${COMPARE_ROOT:-/workspace/hisim_align/hisim_sglang_compare}"
RUN_ROOT="${RUN_ROOT:-${COMPARE_ROOT}/$(date +%Y%m%d_%H%M%S)}"
RAW_DIR="${RAW_DIR:-${RUN_ROOT}/raw_sglang}"

HOST="${HOST:-127.0.0.1}"
RAW_PORT="${RAW_PORT:-${PORT:-30000}}"
TP_SIZE="${TP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
NUM_LAYERS="${NUM_LAYERS:-1}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-2048}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${ALIGN_RUNTIME_ROOT}/model_cache}"
MODEL_SRC_NAME="$(basename "${MODEL_SRC}")"
MODEL_DIR="${MODEL_DIR:-${MODEL_CACHE_ROOT}/${MODEL_SRC_NAME}_layers${NUM_LAYERS}_maxpos${MAX_POSITION_EMBEDDINGS}}"

WORKLOAD_MODE="${WORKLOAD_MODE:-direct}"
DIRECT_PROMPT="${DIRECT_PROMPT:-The capital of France is}"
RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-2}"
RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_PROMPTS="${NUM_PROMPTS:-1}"
REQUEST_RATE="${REQUEST_RATE:-1}"
BENCH_DATASET_PATH="${BENCH_DATASET_PATH:-${RUN_ROOT}/bench_serving_dataset.jsonl}"
BENCH_REQUEST_ID_PREFIX="${BENCH_REQUEST_ID_PREFIX:-bench_serving}"
BENCH_SEED="${BENCH_SEED:-1}"
GENERATE_BATCH_SIZE="${GENERATE_BATCH_SIZE:-${BATCH_SIZE:-${NUM_PROMPTS}}}"
GENERATE_INPUT_LEN="${GENERATE_INPUT_LEN:-${RANDOM_INPUT_LEN:-16}}"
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
WORKLOAD_CPU_TOKEN_PREFLIGHT="${WORKLOAD_CPU_TOKEN_PREFLIGHT:-1}"
WORKLOAD_TEXT_REQUEST_CACHE_PATH="${WORKLOAD_TEXT_REQUEST_CACHE_PATH:-${RUN_ROOT}/workload_text_request_cache.json}"

LOAD_FORMAT="${LOAD_FORMAT:-dummy}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1024}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-128}"
CACHE_ROOT="${HISIM_SGLANG_CACHE_ROOT:-/tmp/hisim_sglang_cache}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-180}"
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-120}"
RAW_SGLANG_WARMUP_REQUESTS="${RAW_SGLANG_WARMUP_REQUESTS:-2}"
RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
RAW_SGLANG_STREAM="${RAW_SGLANG_STREAM:-1}"
EP_DISPATCH_ALGORITHM="${EP_DISPATCH_ALGORITHM:-}"
INIT_EXPERT_LOCATION="${INIT_EXPERT_LOCATION:-}"
EXPERT_DISTRIBUTION_RECORDER_MODE="${EXPERT_DISTRIBUTION_RECORDER_MODE:-}"
EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE="${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE:-}"
EXPERT_DISTRIBUTION_RECORDER_DIR="${EXPERT_DISTRIBUTION_RECORDER_DIR:-${RAW_DIR}/expert_distribution_recorder}"
ENABLE_EXPERT_DISTRIBUTION_METRICS="${ENABLE_EXPERT_DISTRIBUTION_METRICS:-0}"
DISABLE_SHARED_EXPERTS_FUSION="${DISABLE_SHARED_EXPERTS_FUSION:-0}"
DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-1}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
REAL_CUDA_VISIBLE_DEVICES="${REAL_CUDA_VISIBLE_DEVICES:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${REAL_CUDA_VISIBLE_DEVICES}}"
SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM:-0}"
SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION="${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION:-0}"
SGLANG_MOE_A2A_BACKEND="${SGLANG_MOE_A2A_BACKEND:-none}"
SGLANG_MOE_RUNNER_BACKEND="${SGLANG_MOE_RUNNER_BACKEND:-auto}"
FORCE_PREPARE_MODEL="${FORCE_PREPARE_MODEL:-0}"

if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" && -z "${CANONICAL_WORKLOAD_PATH}" ]]; then
  echo "GSP_SESSION_PREFIX_PREWARM=1 requires CANONICAL_WORKLOAD_PATH" >&2
  exit 1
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
        || "${RAW_SGLANG_STREAM}" != "1" ]]; then
    return 0
  fi
  local content_parameter="GENERATE_TOKEN_BASE"
  local content_value="${GENERATE_TOKEN_BASE}"
  if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
    content_parameter="GSP_CONTENT_SEED"
    content_value="${GSP_CONTENT_SEED}"
  fi
  "${PYTHON}" "${SCRIPT_DIR}/validate_stream_text_output.py" \
    --metrics-path "${RAW_DIR}/client_metrics.jsonl" \
    --dataset-path "${BENCH_DATASET_PATH}" \
    --output-path "${RAW_DIR}/workload_text_guard.json" \
    --expected-request-count "${NUM_PROMPTS}" \
    --expected-shape-sha256 "${WORKLOAD_EXPECTED_SHAPE_SHA256}" \
    --phase raw \
    --content-parameter "${content_parameter}" \
    --content-value "${content_value}"
}

write_bench_serving_dataset() {
  "${PYTHON}" - "${BENCH_DATASET_PATH}" "${MODEL_DIR}" "${NUM_PROMPTS}" "${GENERATE_INPUT_LEN}" "${GENERATE_OUTPUT_LEN}" "${GENERATE_SHARED_PREFIX_LEN}" "${REQUEST_RATE}" "${GENERATE_TOKEN_BASE}" "${BENCH_REQUEST_ID_PREFIX}" "${BENCH_SEED}" "${RANDOM_RANGE_RATIO}" "${WORKLOAD_TEXT_REQUEST_CACHE_PATH}" <<'PY'
import json
import math
import os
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
request_cache_path = Path(sys.argv[12])
cpu_token_preflight = str(os.environ.get("WORKLOAD_CPU_TOKEN_PREFLIGHT", "1")).lower() in {"1", "true", "yes", "on"}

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
special_ids = set()
if config_path.exists():
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = config.get(key)
            if isinstance(value, list):
                special_ids.update(int(item) for item in value if item is not None)
            elif value is not None:
                special_ids.add(int(value))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        special_ids = set()

def token(seed_value: int) -> int:
    return 1 + (seed_value % max_token_id)

def varied_length(target: int, rng: random.Random) -> int:
    if range_ratio >= 1.0:
        return target
    low = max(1, int(target * max(0.0, range_ratio)))
    return rng.randint(low, max(low, target))

def cpu_sanitize_input_ids(input_ids: list[int]) -> tuple[list[int], int]:
    if not cpu_token_preflight:
        return input_ids, 0
    replacements = 0
    out = []
    for token_id in input_ids:
        value = int(token_id)
        if value <= 0 or value > max_token_id or value in special_ids:
            value = 1 + (value % max_token_id)
            while value in special_ids:
                value = 1 + (value % max_token_id)
            replacements += 1
        out.append(value)
    return out, replacements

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
request_cache = {}
if prefix_len == 0 and request_cache_path.is_file():
    try:
        payload = json.loads(request_cache_path.read_text(encoding="utf-8"))
        if (
            payload.get("schema") == "hisim_workload_text_request_cache.v1"
            and int(payload.get("input_length", -1)) == input_len
            and int(payload.get("output_length", -1)) == output_len
            and int(payload.get("shared_prefix_length", -1)) == prefix_len
        ):
            request_cache = payload.get("rows") or {}
    except (OSError, ValueError, json.JSONDecodeError):
        request_cache = {}
cache_hits = []
cpu_prefilter_replacements = 0
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    for req_idx in range(num_prompts):
        row_input_len = varied_length(input_len, length_rng)
        row_output_len = varied_length(output_len, length_rng)
        row_prefix_len = min(prefix_len, row_input_len)
        row_shared_prefix = shared_prefix[:row_prefix_len]
        suffix_len = row_input_len - row_prefix_len
        rid = f"{rid_prefix}_{req_idx:06d}"
        cached = request_cache.get(rid) if isinstance(request_cache, dict) else None
        cached_ids = cached.get("input_ids") if isinstance(cached, dict) else None
        if (
            isinstance(cached_ids, list)
            and len(cached_ids) == row_input_len
            and all(isinstance(token_id, int) for token_id in cached_ids)
            and all(0 < int(token_id) <= max_token_id for token_id in cached_ids)
            and not any(int(token_id) in special_ids for token_id in cached_ids)
        ):
            input_ids = [int(token_id) for token_id in cached_ids]
            cache_hits.append(rid)
        else:
            suffix_base = token_base + 100_000 + req_idx * max(suffix_len, 1)
            suffix = [token(suffix_base + offset) for offset in range(suffix_len)]
            input_ids = row_shared_prefix + suffix
            input_ids, replacements = cpu_sanitize_input_ids(input_ids)
            cpu_prefilter_replacements += replacements
        row = {
            "rid": rid,
            "timestamp": timestamps[req_idx],
            "input_length": row_input_len,
            "output_length": row_output_len,
            "input_ids": input_ids,
            "output_ids": [],
            "final_prefix_cache_len": row_prefix_len,
        }
        f.write(json.dumps(row, sort_keys=True) + "\n")
usage_path = out_path.parent / "workload_text_request_cache_usage.json"
usage_path.write_text(
    json.dumps(
        {
            "schema": "hisim_workload_text_request_cache_usage.v1",
            "cache_path": str(request_cache_path),
            "cache_hits": cache_hits,
            "cache_hit_count": len(cache_hits),
            "cpu_token_preflight": cpu_token_preflight,
            "cpu_prefilter_replacements": cpu_prefilter_replacements,
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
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

mkdir -p "${RAW_DIR}"
mkdir -p "${CACHE_ROOT}"
rm -f \
  "${RAW_DIR}/client_metrics.jsonl" \
  "${RAW_DIR}/raw_events.jsonl" \
  "${RAW_DIR}/summary.json" \
  "${RAW_DIR}/workload_text_guard.json" \
  "${RUN_ROOT}/workload_text_request_cache_usage.json"

materialize_canonical_workload

export PYTHONPATH="${SCRIPT_DIR}:${COMPARE_PACKAGE_ROOT}:${HISIM_ROOT}/src:${SGLANG_ROOT}/python:${PYTHONPATH:-}"
export WORKLOAD_CPU_TOKEN_PREFLIGHT
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}/xdg}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${CACHE_ROOT}/flashinfer}"
export FLASHINFER_CUBIN_DIR="${FLASHINFER_CUBIN_DIR:-${FLASHINFER_WORKSPACE_BASE}/.cache/flashinfer/cubins}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
export RAW_SGLANG_WARMUP_REQUESTS
export RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export RAW_SGLANG_STREAM
export EP_DISPATCH_ALGORITHM
export INIT_EXPERT_LOCATION
export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR="${EXPERT_DISTRIBUTION_RECORDER_DIR}"
export EXPERT_DISTRIBUTION_RECORDER_MODE
export EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE
export ENABLE_EXPERT_DISTRIBUTION_METRICS
export DISABLE_SHARED_EXPERTS_FUSION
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
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

# Hard-disable HiSim/SGLang trace sink env for this raw baseline.
unset SGLANG_HISIM_TRACE_DIR
unset SGLANG_HISIM_TRACE_SOURCE
unset SGLANG_HISIM_TRACE_BUFFER_SIZE
unset SGLANG_HISIM_TRACE_SYNC_CUDA
unset SGLANG_HISIM_TRACE_WARMUP_INDEX_PUT
unset SGLANG_HISIM_TRACE_WARMUP_PREFILL_WRITE
unset SGLANG_HISIM_TRACE_MICRO

"${PYTHON}" - "${RAW_DIR}" <<'PY'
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
    "schema": "hisim_sglang_raw.v1",
    "source": "raw_sglang",
    "event": "raw_collect_config",
    "phase": "instant",
    "ts": time.time(),
    "collector": "client_only",
    "server_entrypoint": "python -m sglang.launch_server",
    "warmup_request_count": int(os.environ.get("RAW_SGLANG_WARMUP_REQUESTS", "0") or 0),
    "flush_cache_after_warmup": os.environ.get("RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP", "1") == "1",
    "stream": os.environ.get("RAW_SGLANG_STREAM", "1") == "1",
    "ep_dispatch_algorithm": os.environ.get("EP_DISPATCH_ALGORITHM", ""),
    "init_expert_location": os.environ.get("INIT_EXPERT_LOCATION", ""),
    "expert_distribution_recorder_mode": os.environ.get("EXPERT_DISTRIBUTION_RECORDER_MODE", ""),
    "enable_expert_distribution_metrics": os.environ.get("ENABLE_EXPERT_DISTRIBUTION_METRICS", "0") == "1",
    "disable_shared_experts_fusion": os.environ.get("DISABLE_SHARED_EXPERTS_FUSION", "0") == "1",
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
    "sglang_random_seed": int(os.environ.get("SGLANG_RANDOM_SEED", "1")),
    "sglang_ep_dispatch_algorithm": os.environ.get("SGLANG_EP_DISPATCH_ALGORITHM", "fake"),
    "sglang_disable_shared_experts_fusion": os.environ.get("SGLANG_DISABLE_SHARED_EXPERTS_FUSION", "1"),
    "sglang_enable_flashinfer_allreduce_fusion": os.environ.get(
        "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION", "0"
    ) == "1",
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
with (out_dir / "raw_events.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
PY

if [[ "${FORCE_PREPARE_MODEL}" == "1" || ! model_ready ]]; then
  if [[ ! -d "${MODEL_SRC}" ]]; then
    echo "Model cache is missing/incomplete and MODEL_SRC does not exist: ${MODEL_SRC}" >&2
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

SERVER_LOG="${RAW_DIR}/server.log"
CLIENT_STDOUT="${RAW_DIR}/client.stdout.log"
CLIENT_STDERR="${RAW_DIR}/client.stderr.log"

echo "Launching raw SGLang server without HiSim trace"
echo "Raw collect overlap: DISABLE_OVERLAP_SCHEDULE=${DISABLE_OVERLAP_SCHEDULE}, DISABLE_CUDA_GRAPH=${DISABLE_CUDA_GRAPH}, CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS}"
echo "Raw collect device: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Raw collect topology: TP_SIZE=${TP_SIZE}, EP_SIZE=${EP_SIZE}, DP_SIZE=${DP_SIZE}, MOE_A2A=${SGLANG_MOE_A2A_BACKEND}, MOE_RUNNER=${SGLANG_MOE_RUNNER_BACKEND}"
echo "Raw collect DeepGEMM: SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM}, SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM}"
echo "Raw collect deterministic seed: SGLANG_RANDOM_SEED=${SGLANG_RANDOM_SEED}"
echo "Raw collect warmup requests: RAW_SGLANG_WARMUP_REQUESTS=${RAW_SGLANG_WARMUP_REQUESTS}"
echo "Raw collect flush after warmup: RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "Raw collect streaming: RAW_SGLANG_STREAM=${RAW_SGLANG_STREAM}"
echo "Raw collect EP dispatch: SGLANG_EP_DISPATCH_ALGORITHM=${SGLANG_EP_DISPATCH_ALGORITHM:-}, INIT_EXPERT_LOCATION=${INIT_EXPERT_LOCATION:-}"
echo "Raw collect expert recorder: EXPERT_DISTRIBUTION_RECORDER_MODE=${EXPERT_DISTRIBUTION_RECORDER_MODE:-}, ENABLE_EXPERT_DISTRIBUTION_METRICS=${ENABLE_EXPERT_DISTRIBUTION_METRICS:-}"
echo "Raw collect shared experts fusion: SGLANG_DISABLE_SHARED_EXPERTS_FUSION=${SGLANG_DISABLE_SHARED_EXPERTS_FUSION:-}"
SERVER_ARGS=(
  --model-path "${MODEL_DIR}"
  --host "${HOST}"
  --port "${RAW_PORT}"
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

if [[ "${SGLANG_DISABLE_SHARED_EXPERTS_FUSION:-0}" == "1" ]]; then
  SERVER_ARGS+=(--disable-shared-experts-fusion)
fi

if [[ "${SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION}" == "1" ]]; then
  SERVER_ARGS+=(--enable-flashinfer-allreduce-fusion)
fi


if ! command -v setsid >/dev/null 2>&1; then
  echo "setsid is required to isolate and clean up the SGLang server process group." >&2
  exit 1
fi

setsid "${PYTHON}" -m sglang.launch_server \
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

echo "Waiting for raw server at http://${HOST}:${RAW_PORT}"
SERVER_READY=0
for _ in $(seq 1 "${SERVER_READY_TIMEOUT}"); do
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "Raw SGLang server exited before becoming ready. Tail of ${SERVER_LOG}:" >&2
    tail -n 120 "${SERVER_LOG}" >&2 || true
    wait "${SERVER_PID}" || true
    exit 1
  fi
  if server_ready_from_log; then
    SERVER_READY=1
    break
  fi
  if curl -fsS --connect-timeout 1 --max-time 2 "http://${HOST}:${RAW_PORT}/server_info" -o /dev/null >/dev/null 2>&1; then
    SERVER_READY=1
    break
  fi
  sleep 1
done

if [[ "${SERVER_READY}" != "1" ]]; then
  echo "Timed out waiting for raw SGLang server. Tail of ${SERVER_LOG}:" >&2
  tail -n 120 "${SERVER_LOG}" >&2 || true
  exit 1
fi

if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_MODE}" ]]; then
  if [[ -d "${EXPERT_DISTRIBUTION_RECORDER_DIR}" ]] \
      && find "${EXPERT_DISTRIBUTION_RECORDER_DIR}" -mindepth 1 -print -quit | grep -q .; then
    echo "Expert recorder directory must be empty: ${EXPERT_DISTRIBUTION_RECORDER_DIR}" >&2
    exit 1
  fi
  mkdir -p "${EXPERT_DISTRIBUTION_RECORDER_DIR}"
  curl -fsS --max-time 30 -X POST \
    "http://${HOST}:${RAW_PORT}/start_expert_distribution_record" \
    >"${RAW_DIR}/expert_distribution_recorder.start.log"
fi

case "${WORKLOAD_MODE}" in
  generate_batch|direct_batch|direct|generate)
    RAW_CLIENT_ARGS=(
      --host "${HOST}"
      --port "${RAW_PORT}"
      --out-dir "${RAW_DIR}"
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
      --warmup-requests "${RAW_SGLANG_WARMUP_REQUESTS}"
      --timeout "${CLIENT_TIMEOUT}"
    )
    if [[ -n "${CANONICAL_WORKLOAD_PATH}" ]]; then
      RAW_CLIENT_ARGS+=(--workload-path "${CANONICAL_WORKLOAD_PATH}")
    fi
    if [[ "${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP}" == "1" ]]; then
      RAW_CLIENT_ARGS+=(--flush-cache-after-warmup)
    else
      RAW_CLIENT_ARGS+=(--no-flush-cache-after-warmup)
    fi
    if [[ "${RAW_SGLANG_STREAM}" == "1" ]]; then
      RAW_CLIENT_ARGS+=(--stream)
    else
      RAW_CLIENT_ARGS+=(--no-stream)
    fi
    "${PYTHON}" "${SCRIPT_DIR}/raw_sglang_client.py" \
      "${RAW_CLIENT_ARGS[@]}" \
      >"${CLIENT_STDOUT}" 2>"${CLIENT_STDERR}"
    ;;

  bench|bench_serving)
    echo "Raw calibration for bench_serving uses bench_serving normal client."
    if [[ -z "${CANONICAL_WORKLOAD_PATH}" ]]; then
      write_bench_serving_dataset
    fi
    rm -f "${RAW_DIR}/client_metrics.jsonl"
    RAW_BENCH_ARGS=(
      -m hisim.simulation.bench_serving
      --bench-mode normal
      --simulation-ingress-envelope-mode off
      --simulation-ingress-envelope-ms 0
      --backend sglang
      --host "${HOST}"
      --port "${RAW_PORT}"
      --model "${MODEL_DIR}"
      --tokenizer "${MODEL_DIR}"
      --dataset-name hisim-collection
      --dataset-path "${BENCH_DATASET_PATH}"
      --num-prompts "${NUM_PROMPTS}"
      --request-rate "${REQUEST_RATE}"
      --warmup-requests "${RAW_SGLANG_WARMUP_REQUESTS}"
      --warmup-rid-prefix "raw_warmup"
      --request-id-prefix "${BENCH_REQUEST_ID_PREFIX}"
      --use-trace-timestamps
      --disable-tqdm
      --output-details
      --output-file "${RAW_DIR}/client_metrics.jsonl"
    )
    if [[ "${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP}" == "1" ]]; then
      RAW_BENCH_ARGS+=(--flush-cache)
    fi
    if [[ "${GSP_SESSION_PREFIX_PREWARM}" == "1" ]]; then
      RAW_BENCH_ARGS+=(
        --session-prefix-prewarm
        --session-prefix-prewarm-workload-path "${CANONICAL_WORKLOAD_PATH}"
        --session-prefix-warmup-rid-prefix "${GSP_SESSION_PREFIX_WARMUP_RID_PREFIX}"
      )
    fi
    if [[ "${RAW_SGLANG_STREAM}" != "1" ]]; then
      RAW_BENCH_ARGS+=(--disable-stream)
    fi
    "${PYTHON}" "${RAW_BENCH_ARGS[@]}" \
      >"${CLIENT_STDOUT}" 2>"${CLIENT_STDERR}"
    ;;

  *)
    echo "Unknown WORKLOAD_MODE=${WORKLOAD_MODE}. Expected direct, generate_batch, or bench_serving." >&2
    exit 1
    ;;
esac

if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_MODE}" ]]; then
  curl -fsS --max-time 30 -X POST \
    "http://${HOST}:${RAW_PORT}/stop_expert_distribution_record" \
    >"${RAW_DIR}/expert_distribution_recorder.stop.log"
  curl -fsS --max-time 120 -X POST \
    "http://${HOST}:${RAW_PORT}/dump_expert_distribution_record" \
    >"${RAW_DIR}/expert_distribution_recorder.dump.log"
  recorder_file_count="$(
    find "${EXPERT_DISTRIBUTION_RECORDER_DIR}" -maxdepth 1 -type f \
      -name 'expert_distribution_recorder_*.pt' -printf '.' | wc -c
  )"
  if [[ "${recorder_file_count}" -ne "${EP_SIZE}" ]]; then
    echo "Expected ${EP_SIZE} expert recorder files, found ${recorder_file_count} under ${EXPERT_DISTRIBUTION_RECORDER_DIR}" >&2
    exit 1
  fi
fi

# Do not let a completed raw server leave TP/EP worker ranks on the GPUs used by
# the next sweep phase or point.
cleanup

"${PYTHON}" - "${RAW_DIR}/client_metrics.jsonl" "${RAW_DIR}/summary.json" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
if src.exists():
    latest = None
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            latest = row
        elif isinstance(row, list):
            latest = {"schema": "hisim_sglang_raw_summary.v1", "per_request_count": len(row)}
    if latest is not None:
        dst.write_text(json.dumps(latest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

validate_stream_text_output

echo "RUN_ROOT=${RUN_ROOT}"
echo "Raw SGLang trace directory: ${RAW_DIR}"
