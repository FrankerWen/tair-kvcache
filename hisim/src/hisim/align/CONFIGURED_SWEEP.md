# Configured alignment sweeps

Use one reusable runner and keep test conditions in the compare root:

```bash
ALIGN_DIR=/workspace/hisim_align/tair-kvcache_recorded_integration/hisim/src/hisim/align
COMPARE_ROOT=/path/to/compare_root

"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" full
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" resume
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" report-only
```

The runner discovers `alignment_test.toml`. If that exact file is absent, one
other `*.toml` file is accepted. Multiple nonstandard TOML files fail closed.

For a new compare root with no TOML, every runner command first creates:

- `alignment_test.toml` from supported environment variables and defaults;
- `resolved_run_contract.json`, including the normalized config hash;
- a shell-compatible `run_contract.env`;
- `RUN_CONTRACT.md` and `logs/`.

Run `init` to generate and inspect these files without starting a test:

```bash
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" init
```

The complete editable example is
`src/hisim/align/alignment_test.example.toml`.

The full/resume order is always:

1. collect every configured raw/actual GPU artifact;
2. release the GPUs;
3. run replay, simulation, comparison, and reports on CPU.

Resume first validates the whole result, then the GPU phase. If the full GPU
artifact set is incomplete, it scans points in the configured order and applies
the existing per-point raw, actual, profiler, workload, and configuration
checks. Valid physical artifacts are reused; only missing or stale physical
stages are collected again. A config hash change with existing point artifacts
fails closed. `--allow-contract-change` exists for an explicitly audited
adoption and should not be used to bypass stale artifact checks.

Other entry points:

```bash
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" single-batch
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" single-batch a 1
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" rps
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" rps a 1
"$ALIGN_DIR/run_configured_sweep.sh" --compare-root "$COMPARE_ROOT" \
  incremental-op-breakdown --all-completed-single-batch
"$ALIGN_DIR/monitor_configured_sweep.sh" --compare-root "$COMPARE_ROOT" \
  --target resume
```

Single-batch collection honors `ACTUAL_SGLANG_TORCH_PROFILE`. RPS collection
always disables that profiler because those traces are too large and do not
have the same comparable operator-breakdown contract.
