#!/usr/bin/env bash
set -euo pipefail

# Runnable stdout-alignment command for the current workspace.
# It uses the existing shallow model cache because /workspace/models/DeepSeek-V4-Flash-FP8
# is not present in this container.

cd /workspace/hisim_align/hisim_sglang_align

env \
  PYTHON=/workspace/hisim_align/hisim_sglang_align/.venv-hisim/bin/python \
  HISIM_ROOT=/workspace/hisim_align/tair-kvcache/hisim \
  SGLANG_ROOT=/workspace/hisim_align/sglang \
  COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare \
  MODEL_SRC=/workspace/models/DeepSeek-V3 \
  MODEL_DIR=/workspace/hisim_align/hisim_sglang_align/model_cache/DeepSeek-V3_layers4_maxpos163840 \
  NUM_LAYERS=4 \
  MAX_POSITION_EMBEDDINGS=163840 \
  TP_SIZE=1 \
  LOAD_FORMAT=dummy \
  MAX_TOTAL_TOKENS=16384 \
  MEM_FRACTION_STATIC=0.70 \
  CHUNKED_PREFILL_SIZE=8192 \
  REPLAY_OUTPUT_LENGTH_SOURCE=requested \
  WORKLOAD_MODE=generate_batch \
  DIRECT_PROMPT=The\ capital\ of\ France\ is \
  NUM_PROMPTS=1 \
  REQUEST_RATE=1 \
  RANDOM_INPUT_LEN=16 \
  RANDOM_OUTPUT_LEN=2 \
  RANDOM_RANGE_RATIO=1.0 \
  BENCH_WARMUP_REQUESTS=0 \
  BATCH_SIZE=8 \
  GENERATE_BATCH_SIZE=8 \
  GENERATE_INPUT_LEN=2048 \
  GENERATE_OUTPUT_LEN=32 \
  GENERATE_SHARED_PREFIX_LEN=0 \
  GENERATE_TOKEN_BASE=1000 \
  GENERATE_REQUEST_ID_PREFIX=generate_batch \
  ACTUAL_SGLANG_WARMUP_REQUESTS=3 \
  ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP=1 \
  ACTUAL_SGLANG_WARMUP_RID_PREFIX=actual_warmup \
  ACTUAL_SGLANG_CUDA_TIMING_MODE=off \
  ACTUAL_SGLANG_STREAM=1 \
  HISIM_REPLAY_DURATION_SOURCE=torch_profile_gpu_kernel_total \
  SKIP_COLLECT=0 \
  SKIP_REPLAY=0 \
  SKIP_COMPARE=0 \
  RAW_SGLANG_COLLECT=1 \
  SKIP_RAW_SGLANG_COLLECT=0 \
  RAW_SGLANG_WARMUP_REQUESTS=3 \
  RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP=1 \
  RAW_SGLANG_STREAM=1 \
  HISIM_OFFLINE_EVENT_REPLAY=0 \
  HISIM_TRACE_MICRO_EVENTS=1 \
  DISABLE_OVERLAP_SCHEDULE=0 \
  DISABLE_CUDA_GRAPH=0 \
  PORT=31020 \
  RAW_PORT=31021 \
  bash ./run_align_pipeline.sh
