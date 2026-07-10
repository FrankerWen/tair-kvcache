# HiSim/SGLang Sweep Usage

This directory contains the HiSim/SGLang alignment sweep entrypoint:

- `run_sweeps.py`: runs ACC accuracy points, acc-debug diagnostics, and regenerates sweep reports.
- `run_align_pipeline.sh`: lower-level single-point trace/replay/compare pipeline used by the debug chain.
- `alignment_pipeline_details.md`: background, pipeline internals, workload modes, and semantic trace details.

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

Run one point:

```bash
COMPARE_ROOT=$COMPARE_ROOT $PY run_sweeps.py \
  --scenario c --method rps --point 32 --chain acc-debug
```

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
