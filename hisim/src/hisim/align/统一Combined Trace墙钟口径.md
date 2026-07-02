# 统一 Combined Trace 墙钟口径

## Summary
修 `compare_traces.py` 的可视化投影，不改采集和 replay。目标是：同一 process 内所有 thread 使用同一个 wall-clock 轴；HiSim/Raw/Actual 的 request lifecycle、batch_forward、token markers 与 TTFT/TPOT/E2E/throughput 的统计起点一致。`summary.json` 的 batch service-time 求和保持不变。

## Key Changes
- HiSim process 使用 request-relative wall clock：
  - `normalize_hisim_batches()` 优先用 `iteration.jsonl` 的 `gpu_clock_after_batch - duration` 作为 batch start，`gpu_clock_after_batch` 作为 end。
  - 有 gap/arrival clamp 时保留 gap，不再把 batch_forward 压缩成纯 busy-time cursor。
  - 无 `gpu_clock_*` 的旧数据回退到 `start_time/end_time`，再回退到现有 cursor 逻辑。
- Request/metric 口径对齐：
  - HiSim request trace 继续用 `created_time -> last_event_time`，并让 batch_forward 的最后 end 与最大 request finish 对齐。
  - Actual 的主 `actual_request_e2e` 改用 `requests.jsonl.timestamp -> finish_time`；queue/scheduler 等待继续作为 debug 子区间保留。
  - Actual token marker 的主 `ttft_s` 使用 metric 起点；scheduler/internal TTFT 另存为 `scheduler_ttft_s`。
  - Raw 保持 client/request start 口径。
- 统计摘要修正：
  - `trace_summary_from_hisim()` 的 `duration/input_throughput` 改为 workload wall span：`max(last_event_time) - min(created_time)`，不再用 `max(e2e)`。
  - `trace_summary_from_raw()` 的 `duration/input_throughput` 改为所有 raw request 的 `max(end_ts) - min(start_ts)`，不再取单个 request duration。
  - Actual trace summary 在有 per-request events 时沿用 client-visible口径；缺 per-token events 的 bench 数据只补充可可靠推导的 request span/e2e，不伪造 TTFT/TPOT。
- Trace 输出接口变化：
  - 不新增 CLI 参数。
  - `combined_trace.json` 中 HiSim batch event 的 `ts/dur` 会落到真实 replay wall clock。
  - event args 增加 `time_domain`、`wall_clock_source`、`idle_gap_before_s` 等诊断字段。
  - `stdout_trace_summary_compare.json` 的 raw/hisim `trace.duration` 与 throughput 会更接近 stdout 口径。

## Test Plan
- 新增 focused pytest，构造小型 `iteration.jsonl/request.jsonl/raw_events.jsonl`：
  - HiSim clamped batch：断言 `start = gpu_clock_after_batch - duration`，gap 被保留，total service time 不变。
  - 旧格式无 `gpu_clock_*`：断言仍回退到 cursor，不破坏兼容。
  - Raw/HiSim trace summary：断言 duration 使用 workload wall span，mean TTFT/TPOT/E2E 不变。
- 用现有点回归：
  - 对 `/workspace/hisim_align/hisim_sglang_compare/sweep_c_rps_point_32/` 只重跑 compare。
  - 断言 `semantic_mismatch_count == 0`，batch counts 仍为 486。
  - 断言 HiSim batch_forward 最大 end 等于 `request.jsonl` 最大 `last_event_time`，误差小于 1us。
  - 断言不再有 `hisim_request_e2e` 结束晚于最后一个 HiSim batch_forward。
  - 断言 `summary.json` 的 `hisim_total_batch_time_s` 仍为 service-time 求和，不包含 idle gap。

## Assumptions
- 这次只修 compare/visualization 与 trace summary，不重采 actual/raw，不重跑 HiSim replay。
- 每个 process 使用自己的 metric-aligned wall-clock 起点，不强行跨 raw/actual/hisim 对齐绝对时间。
- 对缺少 per-request client timing 的历史 Actual bench 数据，不伪造逐请求 TTFT/TPOT，只标注可观测的 scheduler/internal 信息。
