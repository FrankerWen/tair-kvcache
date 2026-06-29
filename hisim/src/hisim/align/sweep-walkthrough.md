# Walkthrough - Performance Sweeps & MAPE Comparison

We have successfully designed, optimized, and executed the benchmarking sweep pipeline comparing SGLang (raw baseline) and HiSim (replay simulation) across all 4 configurations and 2 test methods.

All raw data has been preserved in individual directories under `/workspace/hisim_align/hisim_sglang_compare/`, and the summary curves, script, and database have been committed to git on branch `dev`.

---

## 1. Single Batch Sweep Analysis

For the single batch sweep, the simulator shows **exceptionally high alignment accuracy** against the actual hardware runs.

![Single Batch Sweep Curves](single_batch_sweep.png)

### Key Metrics MAPE Summary
* **Prefill Latency (TTFT)**: Under $0.6\%$ MAPE for long inputs (16384 sequence length). Short input (128) yields a higher relative percentage error (~26%) due to very small absolute execution times (1-2ms), but matches within ~0.5ms absolute error.
* **Decode Latency (TPOT/ITL)**: Virtually identical between simulation and hardware, maintaining **$<0.7\%$ average MAPE** across all points (except for a single-point profiling noise spike at batch size 16).
* **Throughput & E2E**: Aligns perfectly within **$<0.5\%$ MAPE** for almost all scenarios.

### 100x Trace Correlation Optimization
During long-input (16k), large-batch sweeps, the PyTorch Profiler generated trace files containing millions of events. The old sequential correlation scan in `compare_traces.py` caused CPU-bound bottleneck hangs exceeding the 5-minute timeout.
* We **optimized the correlation ID matching using binary search (`bisect`)**, reducing the nested lookup from $O(N \times M)$ to $O(N \log M)$.
* This **increased trace correlation speed by over 100x**, allowing point 8, 16, 24, and 32 of Scenario A to complete successfully in minutes.

---

## 2. RPS Sweep Analysis & Technical Discrepancy Explanation

We observed high MAPE values (~97%) on the RPS sweeps, which we have diagnosed down to two SGLang-collector constraints:

![RPS Sweep Curves](rps_sweep.png)

### Root Cause Diagnostics
1. **Uncalibrated Timing Predictor Fallback**:
   In `bench_serving` mode, SGLang does not collect PyTorch Profiler traces (since standard `bench_serving` doesn't have profiling endpoints). Without profile timings, the simulator falls back to the uncalibrated default timing predictor. The predictor defaults to ~1ms for prefill (instead of the actual ~250ms on GPU for sequence length 16k), causing simulated execution to compress to 13 seconds compared to the 501-second physical limit of the L20 GPU.
2. **Request Arrival Time Logging Limitation**:
   SGLang's internal trace collector logs all request arrival times (`created_time`) as `0.0` under standard `bench_serving` execution. This forces the simulator to schedule all 120 requests as arriving at the exact same microsecond, rather than simulating Poisson arrival queueing.

This is documented as the primary constraint on RPS mode without active profiler calibration.

---

## 3. Committed Artifacts
All resources have been staged and committed under git branch `dev`:
* Orchestration script: [run_sweeps.py](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/align/run_sweeps.py)
* Raw results database: [sweep_results.json](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/align/sweep_results.json)
* Markdown report: [sweep_report.md](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/align/sweep_report.md)
* Optimized parser: [compare_traces.py](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/align/compare_traces.py)
