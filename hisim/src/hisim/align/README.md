# HiSim/SGLang Sweep Usage

This directory contains the HiSim/SGLang alignment sweep entrypoint:

- `run_sweeps.py`: runs ACC accuracy points, acc-debug diagnostics, and regenerates sweep reports.
- `run_align_pipeline.sh`: lower-level single-point trace/replay/compare pipeline used by the debug chain.
- `alignment_pipeline_details.md`: background, pipeline internals, workload modes, and semantic trace details.
- `aic_tp_moe_modeling.md`: ordinary DeepSeek TP+EP 的通信、Prefill MLA 建模动机、旧行为差异和验证结果。

## Output Root

Always set `COMPARE_ROOT` to a run-specific directory. Point artifacts, aggregate DB files, plots, and final reports are written under this root.

```bash
export ALIGN_DIR=/workspace/hisim_align/tair-kvcache/hisim/src/hisim/align
export PY=/workspace/hisim_align/hisim_sglang_align/.venv-hisim/bin/python
export COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_my_run

cd "$ALIGN_DIR"
```

The final report index is:

```text
$COMPARE_ROOT/sweep_report.md
```

It links to:

```text
$COMPARE_ROOT/sweep_acc_report.md
$COMPARE_ROOT/sweep_diagnostic_report.md
```

Related aggregate files are also kept in `COMPARE_ROOT`, including `sweep_results.json`, `sweep_results_aic.json`, `sweep_results_acc_bench.json`, report PNGs, `sweep_error_attribution_summary.json`, and `sweep_checks/`.

## Sweep Scope

Default full sweep scope:

- scenarios: `a`, `b`, `c`, `d`
- methods: `single_batch`, `rps`
- points: `1 2 4 8 16 24 32`

Use selectors to narrow the run:

```bash
$PY run_sweeps.py --scenario c --method rps --point 16 --chain acc-debug
```

If `--point` is omitted while a scenario or method is selected, the default point list is used.

## New Runs

Run a quick pilot:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py --pilot --chain acc-debug
```

Run ACC accuracy only:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py --full --chain acc
```

Equivalent compatibility alias:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py --full --acc-bench-only
```

Run ACC plus debug diagnostics:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py --full --chain acc-debug
```

`acc-debug` is the default chain. It runs the ACC bench path and the trace/replay/AIC diagnostic path when those stages are not skipped by environment variables.

The diagnostic report is anchored to the same top-level MAPE as the ACC report.
Trace replay and operator breakdown are used only to explain that ACC result;
fixed-schedule request-level MAPE is not reported as accuracy.

For RPS, the auxiliary fixed-schedule batch view requires an exact semantic
match for batch count, mode, rid list, shape, and order. It is retained to
compare real and AIC batch timing, but reports only batch total, EXTEND, and
DECODE timing error; request-level TTFT/TPOT/ITL/E2E/throughput MAPE is
intentionally excluded. The generated machine-readable summary is:

```text
$COMPARE_ROOT/sweep_fixed_schedule_batch_diagnostics.json
```

If semantic mismatches are nonzero, fixed-schedule batch timing is reported as
`N/A`.

Run one point:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py \
  --scenario c --method rps --point 32 --chain acc-debug
```

To run independent TP=1 points concurrently, assign each process exactly one
different GPU and a unique port set, and enable port-scoped cleanup.
`PARALLEL_SWEEP=1` prevents one sweep from globally killing another sweep's
SGLang processes. It deliberately rejects `TP_SIZE>1` or more than one visible
GPU per process:

```bash
PARALLEL_SWEEP=1 \
CUDA_VISIBLE_DEVICES=4 REAL_CUDA_VISIBLE_DEVICES=4 \
PORT=32120 RAW_PORT=32121 \
ACC_BENCH_REAL_PORT=32120 ACC_BENCH_SIM_PORT=32122 \
$PY run_sweeps.py --scenario a --method rps --point 1 --chain acc
```

Every concurrent TP=1 process must use a unique GPU and unique ports.
Regenerate the full report after all point runs complete because per-point
processes may write the aggregate report at nearly the same time.

For TP>1, do not set `PARALLEL_SWEEP`. Launch one process with the complete GPU
group so SGLang can form one tensor-parallel instance:

```bash
TP_SIZE=4 \
CUDA_VISIBLE_DEVICES=4,5,6,7 REAL_CUDA_VISIBLE_DEVICES=4,5,6,7 \
$PY run_sweeps.py --scenario a --method rps --point 8 --chain acc-debug
```

Ordinary MoE TP+EP alignment is supported as one model-parallel process. For
example, the following uses GPUs 4 and 5 as TP2+EP2 without DeepEP, keeps fake
dispatch enabled, and asks AIC to model balanced expert load:

```bash
TP_SIZE=2 EP_SIZE=2 DP_SIZE=1 \
CUDA_VISIBLE_DEVICES=4,5 REAL_CUDA_VISIBLE_DEVICES=4,5 \
SGLANG_MOE_A2A_BACKEND=none SGLANG_MOE_RUNNER_BACKEND=auto \
SGLANG_EP_DISPATCH_ALGORITHM=fake \
AIC_WORKLOAD_DISTRIBUTION=balanced \
$PY run_sweeps.py --scenario c --method rps --point 1 --chain acc-debug
```

The shared alignment JSONL is written only by TP0/DP0/PP0 by default. This is
the logical scheduler trace consumed by replay and prevents cross-process
append corruption. Torch profiler traces remain per rank and comparison picks
the critical-path rank for each logical batch. If supplemental non-primary
HiSim traces are explicitly enabled with
`SGLANG_HISIM_TRACE_PRIMARY_RANK_ONLY=0`, they are written to rank-suffixed
files and are not folded into logical batch latency.

For length ablations, override one scenario without editing the built-in sweep
matrix. Prefix scenarios must override the prefix length as well:

```bash
SCENARIO_B_INPUT_LEN=16384 SCENARIO_B_PREFIX_LEN=14745 \
$PY run_sweeps.py --scenario b --method single_batch --point 1 --chain acc
```

When `NUM_LAYERS` or `MAX_POSITION_EMBEDDINGS` is overridden without an
explicit `MODEL_DIR`, `run_sweeps.py` derives the matching model-cache path.
Set `MODEL_DIR` explicitly only when using a nonstandard cache directory.

Force recollection of a point when existing artifacts are polluted or stale:

```bash
FORCE_RECOLLECT=1 SKIP_RAW_SGLANG_COLLECT=0 \
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py \
  --scenario c --method rps --point 32 --chain acc-debug
```

## Regenerate Reports From Existing Artifacts

Use `--report-only` to rebuild reports without collecting traces, replaying HiSim, or recomputing compares.

Full report from an existing `COMPARE_ROOT`:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
$PY run_sweeps.py --report-only
```

ACC-only artifact directory:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_acc_only \
$PY run_sweeps.py --report-only --chain acc
```

In report-only mode, `--chain` is only documentary; no execution chain is run. If only ACC artifacts exist, the ACC report is populated and missing diagnostic sections are marked `N/A`.

acc-debug artifact directory:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_acc_debug \
$PY run_sweeps.py --report-only --chain acc-debug
```

Regenerate a report for only one point or subset:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
$PY run_sweeps.py --report-only --scenario c --method single_batch --point 32
```

## Expected Artifact Layout

Each point lives under:

```text
$COMPARE_ROOT/sweep_<scenario>_<method>_point_<point>/
```

ACC accuracy artifacts:

```text
acc_bench/compare/acc_bench_mape.json
acc_bench/compare/acc_bench_hisim_mape.json
acc_bench/raw/bench_metrics.jsonl
acc_bench/hisim/bench_metrics.jsonl
acc_bench/hisim_aic/bench_metrics.jsonl
```

### Optional ingress envelope diagnostic

RPS ACC can add an independently measured client-to-server ingress delay after
simulation without changing request arrivals, batching, or scheduler behavior:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
HISIM_SIMULATION_INGRESS_ENVELOPE_MS=28.35 \
HISIM_SIMULATION_INGRESS_ENVELOPE_SOURCE=independent_b_rps8_probe_20260714 \
FORCE_ACC_BENCH=1 \
ACC_BENCH_REUSE_RAW=1 \
$PY run_sweeps.py --scenario b --method rps --point 8 --chain acc
```

The option is implemented by `hisim.simulation.bench_serving`, not by the align
reporter. It adds the fixed delay only to simulation TTFT and E2E aggregate
statistics. TPOT, ITL, throughput, simulation arrival timestamps, and scheduler
decisions remain unchanged. The output JSONL records the envelope, its source,
and the original server-origin values. Use a value from an independent probe,
not a residual fitted from the same ACC result. Align intentionally rejects
this diagnostic for single-batch runs.

The same feature is available outside align when running simulation directly:

```bash
python -m hisim.simulation.bench_serving \
  --bench-mode simulation \
  --simulation-ingress-envelope-ms 28.35 \
  --simulation-ingress-envelope-source independent_probe \
  <other bench_serving arguments>
```

The equivalent environment variables are
`HISIM_SIMULATION_INGRESS_ENVELOPE_MS` and
`HISIM_SIMULATION_INGRESS_ENVELOPE_SOURCE`. A nonzero envelope is rejected for
`--bench-mode normal`.

Automatic machine-local calibration is opt-in and keeps the default at
`off/0`:

```bash
python -m hisim.simulation.bench_serving \
  --bench-mode simulation \
  --simulation-ingress-envelope-mode auto \
  <other bench_serving arguments>
```

On cache miss, bench_serving samples up to three representative input lengths
with three one-token probe requests per length before the simulation trigger, reads native
`request_received_ts`, saves the profile under
`~/.cache/hisim/ingress_profiles/v1/`, and flushes the server cache before the
real workload. Later matching runs reuse the profile without sending probe
requests. The simulation server must expose `request_received_ts` (launch it
with SGLang `--enable-metrics`). Explicit
`--simulation-ingress-envelope-ms` overrides auto mode.

Align and direct bench_serving share the same canonical
`HISIM_SIMULATION_*` environment variables. For example, use
`HISIM_SIMULATION_INGRESS_ENVELOPE_MODE=auto`. The old `ACC_INGRESS_*` names
remain accepted as compatibility aliases.

For RPS points, `acc_bench/compare/acc_bench_hisim_mape.json` is the
non-AIC HiSim line used in ACC plots. It is generated with
`bench_mode=simulation` and uses actual batch durations from
`hisim_real/trace_replay_batches.json`. The old
`compare_semantic_two_axis/raw_hisim_stdout_mape.json` server-replay result is
kept as a debug artifact and is not used as the RPS ACC blue line.

For single-batch points, the ACC view intentionally stays on `/generate`
raw/replay metrics and does not use the RPS `bench_mode=simulation` blue-line
artifact.

Debug diagnostic artifacts:

```text
actual/
raw_sglang/
hisim_real/
hisim_aic/
compare_semantic_two_axis/
compare_aic/
```

ACC-only report regeneration needs the ACC files. acc-debug report regeneration uses both ACC files and debug diagnostic directories when present.

## RPS HiSim Blue Line Backfill

If an existing RPS run has `acc_bench/compare/acc_bench_mape.json` and debug
artifacts but the ACC plot is missing the non-AIC HiSim line, check for:

```text
acc_bench/compare/acc_bench_hisim_mape.json
acc_bench/hisim/bench_metrics.jsonl
```

When those files are missing but `raw_sglang/client_metrics.jsonl`,
`bench_serving_dataset.jsonl`, and `hisim_real/trace_replay_batches.json` are
already present, backfill the RPS blue line without recollecting actual traces:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
ACC_BENCH_REUSE_RAW=1 \
SKIP_COLLECT=1 \
SKIP_REPLAY=1 \
SKIP_AIC_REPLAY=1 \
$PY run_sweeps.py --method rps --chain acc
```

This reuses the raw lead baseline when it is valid. If the log says
`RUNNING raw lead baseline`, it is running a real SGLang raw bench_serving
baseline for that point; it is not running the debug `actual/` trace collector,
but it is still a real serving run.

If the existing AIC ACC results are already good and only the non-AIC HiSim
blue line needs to be refreshed, add `ACC_BENCH_HISIM_ONLY=1`:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
ACC_BENCH_REUSE_RAW=1 \
ACC_BENCH_HISIM_ONLY=1 \
SKIP_COLLECT=1 \
SKIP_REPLAY=1 \
SKIP_AIC_REPLAY=1 \
$PY run_sweeps.py --method rps --chain acc
```

`ACC_BENCH_HISIM_ONLY=1` only refreshes:

```text
acc_bench/hisim/bench_metrics.jsonl
acc_bench/compare/acc_bench_hisim_mape.json
```

It does not rerun the raw baseline or `hisim+aic` simulation when reusable raw
inputs and existing AIC ACC artifacts are present.

After any subset backfill, regenerate the full report index and plots:

```bash
COMPARE_ROOT=/workspace/hisim_align/hisim_sglang_compare_existing \
$PY run_sweeps.py --full --report-only
```

For fresh `--chain acc-debug` runs, RPS ACC is deferred until after the debug
replay step so that `hisim_real/trace_replay_batches.json` exists before the
non-AIC HiSim ACC line is generated.

## Raw Client Meta-Info Metrics From Existing RPS Runs

RPS raw bench results are client-observed. The existing raw RPS artifacts are
collected with a `client_only` raw collector, so they do not contain an
independent raw server-side request trace. For diagnostics, you can re-aggregate
the per-request client streaming `meta_info` already stored in:

```text
raw_sglang/client_metrics.jsonl
```

Run:

```bash
$PY build_raw_server_metrics.py \
  --compare-root /workspace/hisim_align/hisim_sglang_compare_existing
```

This writes, for each RPS point:

```text
raw_sglang/server_metrics.json
raw_sglang/server_metrics.jsonl
acc_bench/compare/raw_server_hisim_aic_mape.json
```

The filenames are kept for compatibility with existing reports, but these are
not true server-side metrics. The re-aggregated raw metrics use client-side
`request_start_ts`, `first_token_ts`, `response_sent_to_client_ts`, and
per-request `tpot_s` from `raw_sglang_client.py`. Since this metadata does not
contain every token timestamp, `mean_itl_ms` is derived from per-request TPOT
and is marked with `itl_source=tpot_s_per_request_fallback`. To diagnose the
true raw server-side boundary, recollect raw RPS with server trace
instrumentation enabled.

## Useful Maintenance Commands

Rebuild only AIC/SGLang operator breakdown visuals from existing point artifacts:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py \
  --scenario a --method single_batch --point 32 --op-breakdown-only
```

Run syntax check after editing:

```bash
python -m py_compile run_sweeps.py
```

For lower-level pipeline details, workload-mode examples, and semantic compare interpretation, see `alignment_pipeline_details.md`.
