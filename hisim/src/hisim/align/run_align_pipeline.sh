#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON="${PYTHON:-${SCRIPT_DIR}/.venv-hisim/bin/python}"
HISIM_ROOT="${HISIM_ROOT:-/workspace/hisim_align/tair-kvcache/hisim}"
SGLANG_ROOT="${SGLANG_ROOT:-/workspace/hisim_align/sglang}"
COMPARE_ROOT="${COMPARE_ROOT:-/workspace/hisim_align/hisim_sglang_compare}"

USER_SET_RUN_ROOT=0
USER_SET_ACTUAL_DIR=0
USER_SET_HISIM_DIR=0
USER_SET_COMPARE_DIR=0
USER_SET_RAW_DIR=0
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

MODEL_SRC="${MODEL_SRC:-/workspace/models/DeepSeek-V4-Flash-FP8}"
NUM_LAYERS="${NUM_LAYERS:-1}"
MAX_POSITION_EMBEDDINGS="${MAX_POSITION_EMBEDDINGS:-2048}"
MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${SCRIPT_DIR}/model_cache}"
MODEL_SRC_NAME="$(basename "${MODEL_SRC}")"
MODEL_DIR="${MODEL_DIR:-${MODEL_CACHE_ROOT}/${MODEL_SRC_NAME}_layers${NUM_LAYERS}_maxpos${MAX_POSITION_EMBEDDINGS}}"

TP_SIZE="${TP_SIZE:-1}"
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
ACTUAL_SGLANG_WARMUP_REQUESTS="${ACTUAL_SGLANG_WARMUP_REQUESTS:-1}"
ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
ACTUAL_SGLANG_WARMUP_RID_PREFIX="${ACTUAL_SGLANG_WARMUP_RID_PREFIX:-actual_warmup}"
ACTUAL_SGLANG_CUDA_TIMING_MODE="${ACTUAL_SGLANG_CUDA_TIMING_MODE:-off}"
ACTUAL_SGLANG_STREAM="${ACTUAL_SGLANG_STREAM:-1}"
HISIM_REPLAY_DURATION_SOURCE="${HISIM_REPLAY_DURATION_SOURCE:-torch_profile_gpu_busy_span}"

# Full one-shot mode by default. Set SKIP_COLLECT=1 to reuse ACTUAL_DIR.
SKIP_COLLECT="${SKIP_COLLECT:-0}"
SKIP_REPLAY="${SKIP_REPLAY:-0}"
SKIP_COMPARE="${SKIP_COMPARE:-0}"
MAPE_USE_RAW="${MAPE_USE_RAW:-1}"
RAW_SGLANG_COLLECT="${RAW_SGLANG_COLLECT:-${MAPE_USE_RAW}}"
SKIP_RAW_SGLANG_COLLECT="${SKIP_RAW_SGLANG_COLLECT:-0}"
RAW_SGLANG_WARMUP_REQUESTS="${RAW_SGLANG_WARMUP_REQUESTS:-1}"
RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP="${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP:-1}"
RAW_SGLANG_STREAM="${RAW_SGLANG_STREAM:-1}"
HISIM_OFFLINE_EVENT_REPLAY="${HISIM_OFFLINE_EVENT_REPLAY:-0}"
HISIM_TRACE_MICRO_EVENTS="${HISIM_TRACE_MICRO_EVENTS:-1}"
DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-1}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
FORCE_PREPARE_MODEL="${FORCE_PREPARE_MODEL:-0}"
export CUDA_GRAPH_MAX_BS


die() {
  echo "[pipeline] error: $*" >&2
  exit 1
}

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
  local generated_at
  generated_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  local env_vars=(
    PYTHON
    HISIM_ROOT
    SGLANG_ROOT
    COMPARE_ROOT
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
    LOAD_FORMAT
    MAX_TOTAL_TOKENS
    MEM_FRACTION_STATIC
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
    SKIP_COLLECT
    SKIP_REPLAY
    SKIP_COMPARE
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
  } >"${path}"
  chmod +x "${path}"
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
HISIM_STDOUT="${HISIM_STDOUT:-${HISIM_DIR}/replay.stdout.log}"
HISIM_STDERR="${HISIM_STDERR:-${HISIM_DIR}/replay.stderr.log}"
COMPARE_STDOUT="${COMPARE_STDOUT:-${COMPARE_DIR}/compare.stdout.log}"
COMPARE_STDERR="${COMPARE_STDERR:-${COMPARE_DIR}/compare.stderr.log}"

export PYTHONPATH="${SCRIPT_DIR}:${HISIM_ROOT}/src:${SGLANG_ROOT}/python:${PYTHONPATH:-}"
export PYTHON
export HISIM_ROOT
export SGLANG_ROOT
export RUN_ROOT
export ACTUAL_DIR
export HISIM_DIR
export COMPARE_DIR
export RAW_DIR
export MODEL_DIR
export MODEL_SRC
export NUM_LAYERS
export MAX_POSITION_EMBEDDINGS
export MODEL_CACHE_ROOT
export TP_SIZE
export LOAD_FORMAT
export MAX_TOTAL_TOKENS
export MEM_FRACTION_STATIC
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
export ACTUAL_SGLANG_WARMUP_REQUESTS
export ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export ACTUAL_SGLANG_WARMUP_RID_PREFIX
export ACTUAL_SGLANG_CUDA_TIMING_MODE
export ACTUAL_SGLANG_STREAM
export HISIM_REPLAY_DURATION_SOURCE
export RAW_SGLANG_WARMUP_REQUESTS
export RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP
export RAW_SGLANG_STREAM
export MAPE_USE_RAW
export HISIM_TRACE_MICRO_EVENTS
export DISABLE_OVERLAP_SCHEDULE
export DISABLE_CUDA_GRAPH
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
echo "[pipeline] ACTUAL_SGLANG_WARMUP_REQUESTS=${ACTUAL_SGLANG_WARMUP_REQUESTS}"
echo "[pipeline] ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "[pipeline] ACTUAL_SGLANG_CUDA_TIMING_MODE=${ACTUAL_SGLANG_CUDA_TIMING_MODE}"
echo "[pipeline] ACTUAL_SGLANG_STREAM=${ACTUAL_SGLANG_STREAM}"
echo "[pipeline] HISIM_REPLAY_DURATION_SOURCE=${HISIM_REPLAY_DURATION_SOURCE}"
echo "[pipeline] RAW_SGLANG_COLLECT=${RAW_SGLANG_COLLECT}"
echo "[pipeline] RAW_SGLANG_WARMUP_REQUESTS=${RAW_SGLANG_WARMUP_REQUESTS}"
echo "[pipeline] RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP=${RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP}"
echo "[pipeline] RAW_SGLANG_STREAM=${RAW_SGLANG_STREAM}"
echo "[pipeline] MAPE_USE_RAW=${MAPE_USE_RAW}"
echo "[pipeline] DISABLE_OVERLAP_SCHEDULE=${DISABLE_OVERLAP_SCHEDULE}"
echo "[pipeline] DISABLE_CUDA_GRAPH=${DISABLE_CUDA_GRAPH}"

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
    --load-format "${LOAD_FORMAT}"
    --max-total-tokens "${MAX_TOTAL_TOKENS}"
    --mem-fraction-static "${MEM_FRACTION_STATIC}"
    --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
    --replay-output-length-source "${REPLAY_OUTPUT_LENGTH_SOURCE}"
    --replay-duration-source "${HISIM_REPLAY_DURATION_SOURCE}"
  )
  if [[ "${WORKLOAD_MODE}" == "bench" || "${WORKLOAD_MODE}" == "bench_serving" ]]; then
    HISIM_REPLAY_ARGS+=(--no-clock-project-arrival --no-with-queue-start)
  fi
  if [[ "${HISIM_OFFLINE_EVENT_REPLAY}" == "1" ]]; then
    HISIM_REPLAY_ARGS+=(--offline-event-replay)
  fi
  "${PYTHON}" "${SCRIPT_DIR}/run_hisim_replay.py" "${HISIM_REPLAY_ARGS[@]}" \
    >"${HISIM_STDOUT}" 2>"${HISIM_STDERR}"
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

if [[ -f "${COMPARE_DIR}/stdout_trace_summary_compare.json" ]]; then
  "${PYTHON}" - "${COMPARE_DIR}" <<'PY'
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

print("[pipeline] stdout summary")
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

cat <<EOF
[pipeline] done
RUN_ROOT=${RUN_ROOT}
actual=${ACTUAL_DIR}
raw=${RAW_DIR}
hisim=${HISIM_DIR}
compare=${COMPARE_DIR}
trace=${COMPARE_DIR}/combined_trace.json
timeline=${COMPARE_DIR}/resource_timeline.jsonl
summary=${COMPARE_DIR}/summary.md
EOF
