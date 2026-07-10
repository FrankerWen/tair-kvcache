# HiSim/SGLang Alignment Pipeline Details

## 对齐背景与评估意义

HiSim 是针对 SGLang (SRT) 引擎的性能仿真器。它通过 **“混合劫持（Hybrid Hijacking）”** 方式接入真实 SGLang 框架（运行 SGLang 的服务入口和 Scheduler 控制流，但将底层的模型推理、采样、KV Allocator、HiCache IO 并发线程替换为 Python Mock 实现）。

虽然劫持了真实框架，但由于底层核心组件被完全 Mock 仿真，在实际运行和仿真之间仍会产生多维度的逻辑不一致。本对齐对比工作正是为了定位这些不一致性，在性能预测（AIConfigurator 仿真）和调度/水位算法对齐上建立可信度。

### 核心不一致性根源分析

1. **资源分配器 Mock 替换误差**：
   HiSim 的 [MockPagedTokenToKVPoolAllocator](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/simulation/sglang/sglang_mock_class.py#L631) 和 [MockReqToTokenPool](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/simulation/sglang/sglang_mock_class.py#L195) 使用 Python 重写了物理页块管理。若其页数计算、边界对齐等条件与 SGLang C++ 底层实现存在细微偏差，会导致可用 Block 水位产生偏差，直接影响 SGLang 调度器的打包判断。
2. **生成采样输出的静态 Mock**：
   HiSim 将采样过程 `wrapped_sample` 劫持为固定返回 Token ID `1`。由于无法根据真实模型输出触发 `EOS` 等停止条件，如果不强制对齐输出长度（例如通过 `replay-output-length-source` 设为 `actual`），仿真侧的请求生命周期将与实际运行发生分歧。
3. **虚拟全局时钟与真实异步并发的缝隙**：
   在 `OFFLINE` 模式下，并发线程和网络 HTTP 延迟被仿真器的虚拟时针推进代替。请求到达的微观时序差异在仿真中被抹平后，会导致 SGLang Scheduler 的批处理打包顺序和组成发生微调。
4. **快速演进的版本不一致**：
   SGLang 迭代迅速，RadixCache 的缓存分配、逐出（Eviction）算法以及 Chunked Prefill 机制经常微调。尽管 HiSim 使用 [VersionDispatcher](file:///workspace/hisim_align/tair-kvcache/hisim/src/hisim/simulation/sglang/version.py) 对不同版本进行了逻辑适配，但若未能完全对齐相应版本的机制，会导致 KVCache 命中率和逐出时机漂移。
5. **存储 IO 模拟的简化**：
   真实 SGLang 中的 HiCache 备份和预取由真实的异步后台线程和实际磁盘 IO 吞吐决定。HiSim 中将其置空，并代之以基于静态吞吐带宽公式的预估，这与物理并发环境下的 IO 重叠时间存在偏差。

### 自动化对齐评估入口与调用链

为了系统评估不同 Batch Size 或 RPS 条件下的对齐表现，我们提供了多层级的测试工具，其调用链如下：

```mermaid
graph TD
    A[run_sweeps.py] -->|指定场景与测试点| B[run_align_pipeline.sh]
    B -->|1. 收集 Actual Trace| C[run_sglang_collect.sh]
    B -->|2. 可选: 收集 Raw 基线| D[run_raw_sglang_collect.sh]
    B -->|3. HiSim 回放模拟| E[run_hisim_replay.py]
    B -->|4. 数据比对与 Trace 合并| F[compare_traces.py]
```

#### 脚本职责与调用链详情：

1. **`run_sweeps.py` (最高层级 Sweep 运行器)**：
   * **职责**：自动运行多维度、多测试点的对齐扫描，并最终生成对齐曲线图（如 `single_batch_sweep.png`、`rps_sweep.png`）和 Markdown 评估报告。
   * **使用方法**：
     * 运行极简 pilot 扫描：`python run_sweeps.py --pilot`
     * 运行完整 sweeps 扫描：`python run_sweeps.py --full`
     * 运行特定点（例如跑 RPS 模式下的场景 a，请求速率为 1）：`python run_sweeps.py --method rps --scenario a --point 1`
   * **下级调用**：对每一个扫描点，该脚本都会拼装对应的环境变量（如 `WORKLOAD_MODE`、`REQUEST_RATE` 等）并调用底层的 `run_align_pipeline.sh`。

2. **`run_align_pipeline.sh` (核心工作流编排器)**：
   * **职责**：一键串起实际数据收集、模拟回放以及数据对比的完整单点流程。
   * **下级调用**：
     * **`run_sglang_collect.sh`**：启动启用内部 HiSim TraceSink 的真实 SGLang 服务，调用客户端发送测试请求，并采集 `actual` trace (`events.jsonl` 和 `requests.jsonl`)。
     * **`run_raw_sglang_collect.sh`** (可选)：在 `RAW_SGLANG_COLLECT=1` 且 `SKIP_RAW_SGLANG_COLLECT=0` 时执行，启动无 TraceSink 的原版 SGLang，并运行 `sglang.bench_serving` 进行基准测试。其客户端最终会自动重构并输出包含 token 级时间戳的 `raw_events.jsonl` 文件。
     * **`run_hisim_replay.py`**：读取 `actual` 侧采集的请求与 Batch Latency，在 HiSim 模拟器上进行回放，并将模拟事件记录在 `hisim_real/` 目录。
     * **`compare_traces.py`**：执行 actual、hisim 以及 raw（若有）的语义对比（`semantic_compare`）、可用 KVCache 水位线对齐（`resource_timeline`）、计算各项指标的 MAPE 误差，并合并输出可视化 Trace 文件 `combined_trace.json`（可用 Perfetto/Chrome tracing 载入）。

详细计划和实验记录见本目录 `PLAN.md`。

默认路径：

- hisim: `/workspace/hisim_align/tair-kvcache/hisim`
- SGLang: `/workspace/hisim_align/sglang`
- 模型源: `/workspace/models/DeepSeek-V4-Flash-FP8`
- align 源码: `/workspace/hisim_align/tair-kvcache/hisim/src/hisim/align`
- 运行资产: `${ALIGN_RUNTIME_ROOT:-/workspace/hisim_align/hisim_sglang_align}`，只放 `.venv-hisim/` 和 `model_cache/` 等外部缓存
- 输出: `/workspace/hisim_align/hisim_sglang_compare/<timestamp>`

一键跑当前最小原型：

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align
bash run_align_pipeline.sh
```

## 负载配置

当前 pipeline 支持三类 actual workload：

- `WORKLOAD_MODE=direct`：单个 `/generate` 请求，适合最小 smoke test。
- `WORKLOAD_MODE=generate_batch`：一个 native `/generate` 请求内携带多个 `input_ids`，适合固定 batch size、固定输入/输出长度和 shared prefix 的调度对齐。
- `WORKLOAD_MODE=bench` 或 `WORKLOAD_MODE=bench_serving`：调用 `python -m sglang.bench_serving`，适合在线 serving 到达过程压测。

固定 batch 的 `/generate` 批量请求示例：

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align

WORKLOAD_MODE=generate_batch \
BATCH_SIZE=8 \
GENERATE_INPUT_LEN=128 \
GENERATE_OUTPUT_LEN=32 \
GENERATE_SHARED_PREFIX_LEN=64 \
MAX_TOTAL_TOKENS=4096 \
CHUNKED_PREFILL_SIZE=512 \
bash run_align_pipeline.sh
```

其中 `BATCH_SIZE` 是 `GENERATE_BATCH_SIZE` 的短别名；`GENERATE_SHARED_PREFIX_LEN`
表示每个 request 的前多少个 token 完全相同，后缀 token 会按 request 生成不同值。
该模式直接发送 `input_ids: [[...], [...]]`，因此可以精确控制 token 长度并触发
SGLang 的 batch request 拆分、prefix cache 和 scheduler 路径。

`bench_serving` 示例：

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align

WORKLOAD_MODE=bench_serving \
NUM_PROMPTS=16 \
REQUEST_RATE=1000000 \
RANDOM_INPUT_LEN=128 \
RANDOM_OUTPUT_LEN=32 \
RANDOM_RANGE_RATIO=1.0 \
MAX_TOTAL_TOKENS=4096 \
CHUNKED_PREFILL_SIZE=512 \
bash run_align_pipeline.sh
```

`bench_serving` 没有固定静态 `batch_size`，实际 batch 由请求到达时间、
scheduler 和 token budget 决定；如果要固定 batch conformance workload，优先使用
`WORKLOAD_MODE=generate_batch`。

脚本默认使用 `${ALIGN_RUNTIME_ROOT}/.venv-hisim/bin/python`、`--load-format dummy`、1 层浅层 config、internal trace warmup。
actual `batch_forward` 会同时记录 host wall-clock 和 CUDA event forward timing。HiSim
predictor/主 batch 时间轴优先使用 CUDA event duration；host wall-clock 保留为
SGLang runtime/launch/调度开销诊断字段。`DISABLE_OVERLAP_SCHEDULE=1` 适合先做串行
debug，`DISABLE_OVERLAP_SCHEDULE=0` 用于贴近真实 serving overlap 口径。

默认 actual 采集开关：

- `DISABLE_OVERLAP_SCHEDULE=1`：传 `--disable-overlap-schedule`，先使用串行 scheduler debug 口径。
- `HISIM_SGLANG_CMP_SYNC_CUDA=1`：非 overlap collect 下同步 CUDA，并记录 CUDA event forward duration。
- `DISABLE_CUDA_GRAPH=1`：仍默认关闭 CUDA graph，减少最小原型启动和 warmup 变量；需要更接近线上性能时可设为 `0`。

HiSim replay 会读取 actual `events.jsonl` 里的 `collect_config`，自动设置
`HISIM_SGLANG_REPLAY_ENABLE_OVERLAP`，让 replay 的
`disable_overlap_schedule` 与 actual 采集口径一致。predictor 回灌优先级为
`duration_cuda_s`/`duration_cuda_ms`，缺失时才退回 `duration_s` host wall-clock。
`trace_replay_predictor` 事件会写出 `duration_source`，用于确认本轮是否真的使用
`cuda_event`。

需要对比真实 serving 默认 overlap 口径时：

```bash
DISABLE_OVERLAP_SCHEDULE=0 \
HISIM_SGLANG_CMP_SYNC_CUDA=0 \
bash run_align_pipeline.sh
```

脚本默认输出：

- `actual/`：真实 SGLang trace
- `hisim_real/`：真实 HiSim replay
- `raw_sglang/`：可选低侵入 raw SGLang 基准，设置 `RAW_SGLANG_COLLECT=1` 时生成
- `compare_semantic_two_axis/combined_trace.json`：最新两轴可视化 trace
- `compare_semantic_two_axis/resource_timeline.jsonl`：actual/HiSim allocator 水位 timeline

raw SGLang 基准默认先发送 `RAW_SGLANG_WARMUP_REQUESTS=1` 个不参与 compare 的 warmup
请求，然后在正式采集前调用 `/flush_cache` 清理 radix/prefix cache；可用
`RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP=0` 关闭 flush。

actual SGLang trace 默认同样先发送 `ACTUAL_SGLANG_WARMUP_REQUESTS=1` 个 warmup
请求并在正式采集前 `/flush_cache`。warmup rid 默认以 `actual_warmup` 开头，trace
sink 会通过 `SGLANG_HISIM_TRACE_IGNORE_RID_PREFIXES` 将这些 request/batch 事件排除出
actual 对齐 trace。

internal trace warmup 默认覆盖 decode `req_to_token_pool.index_put` 和 prefill
`req_to_token_pool` Triton write 两条冷启动路径。warmup 事件只记录在
`actual/events.jsonl`，不画进 `combined_trace.json`，也不参与 compare 时间轴。

浅层模型配置默认写到稳定缓存目录
`${ALIGN_RUNTIME_ROOT}/model_cache/<model>_layers<num>_maxpos<maxpos>`，
不会随 `RUN_ROOT` 变化。需要强制使用其他模型目录时再显式设置 `MODEL_DIR=...`。

复用已有 actual trace，只重跑 HiSim replay 和 compare：

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align
RUN_ROOT=/workspace/hisim_align/hisim_sglang_compare/your_run \
ACTUAL_DIR=/workspace/hisim_align/hisim_sglang_compare/your_run/actual \
SKIP_COLLECT=1 \
bash run_align_pipeline.sh
```

只重新生成 compare，不重跑 SGLang collect，也不重跑 HiSim replay：

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align
RUN_ROOT=/workspace/hisim_align/hisim_sglang_compare/your_run \
ACTUAL_DIR=/workspace/hisim_align/hisim_sglang_compare/your_run/actual \
HISIM_DIR=/workspace/hisim_align/hisim_sglang_compare/your_run/hisim_real \
SKIP_COLLECT=1 SKIP_REPLAY=1 \
bash run_align_pipeline.sh
```

脚本默认适合先验证 trace 链路。真实权重实验需要 DeepSeek shard 文件存在，并按显存调整层数、TP、max total tokens、chunked prefill。


## MoE 负载不均衡仿真与对齐方案

在大模型如 DeepSeek-V3/R1 的 MoE 架构中，负载不均衡对性能（通信与专家计算）起决定性作用。为了在联合仿真中对其进行高精度、低开销的对齐，我们规划并落地以下方案：

### 1. 实机 SGLang 端：确定性 Mock Router
在实机压测中，如果直接记录真实 Prompt 的 Token 路由 ID（`topk_ids`），会因为 Host-Device 拷贝（DtoH）引发严重的 CUDA 同步，且海量 I/O 写盘会严重拖慢调度器。
* **解决方案**：在 SGLang 侧劫持 Router 层的 logits 计算。根据确定的随机种子（基于 Seq ID 或 Token Index）直接在 GPU 上生成符合特定偏斜度（如 `power_law_1.01`）的静态确定性 Mock 路由，不产生任何 I/O 和 CUDA 强同步开销。
* **HiSim 同步模拟**：HiSim 采用相同的算法和种子在 CPU 上同步计算专家负载，保证真实与模拟的路由分布绝对一致。

### 2. 仿真预测端：Worst-Rank 等效查表法
* HiSim 获得 Batch 路由分配后，通过放置算法（EP 或 EPLB 模拟）直接计算出各卡分到的 Token 数量。
* 找出最慢/负载最重的卡上的实际 Token 数 $T_{local\_worst}$，换算成等效的全局 Token 数 $T_{equiv} = T_{local\_worst} \times \text{moe\_ep\_size} / \text{topk}$。
* 用 $T_{equiv}$ 直接去查询 AIC 数据库中的 **`uniform` 均匀分布表**。这样能够避开经验性的修正常数，在物理逻辑上最精确地映射单卡底层 Kernel 的计算瓶颈。

## dummy/浅层模型的输出长度

`dummy` 加载或只保留浅层真实权重时，token 质量不可信，可能出现重复 token、乱码、过早 EOS。为了避免这类生成质量问题污染调度对齐：

- 采集脚本显式给 bench request 加 `ignore_eos=true`。
- `requests.jsonl` 同时记录 `requested_output_length` 和 `actual_output_length`。
- hisim replay 默认使用 requested max_new_tokens，这是调度输入语义，最适合比较调度/KV 逻辑。
- 若需要诊断早停造成的分歧，可在 replay 时加 `--replay-output-length-source actual`。
- `compare_traces.py` 会在 summary 中报告 output length mismatch 数量。

## 语义对齐报告

`compare_traces.py` 现在额外输出：

- `semantic_compare.jsonl`：按 scheduler decision、batch forward、request lifecycle、predictor replay、trace coverage 分组的 fail-fast 语义对齐行。
- `semantic_summary.json`：语义 mismatch/warning 汇总。
- `summary.md/json`：合并 batch 级和 semantic 级结果。
- `resource_timeline.jsonl`：actual KV/req-pool micro-events、actual CUDA memory snapshot、actual batch 语义投影、HiSim KV/req-pool allocator 水位变化的结构化时间线。

其中 `semantic_mismatch_count` 只统计真正的对齐错误；`semantic_warning_count`
用于提示观测覆盖不足。当前 HiSim replay 会在 scheduler 子进程内重新安装 allocator
trace wrapper，输出 `hisim_kv_*` 和 `hisim_req_pool_*` 事件，用于确认 KV/req pool
观测已经覆盖。

`actual_*_scheduler_projection` 是把 actual batch 的 `request_info`/`rid_list`
投影到 SGLang scheduler-visible decision state 的对照线，用来和
`hisim_kv_*` / `hisim_req_pool_*` 比较。统一对齐口径按“实际参与
SGLang 调度决策的有效可用量”确定，也就是决策点上所有 scheduler-visible
约束里的最紧约束，而不是按物理 allocator dump 或后处理曲线本身确定。
对 req pool 来说，这个有效值可以理解为
`min(max_running_requests - active_requests, physical_req_pool_available)`。
特别是本 run 中 `actual_req_pool_scheduler_projection` 的容量来自
`server.log` 中的 `max_running_requests`，它比真实
`ReqToTokenPool.size` 更紧，因此可以和 HiSim `req_pool_available_size`
对齐。

对 KV/token budget 来说，有效可用量不只是物理 free slots；SGLang prefill
调度还会考虑 prefix cache 可驱逐量、running batch 预留、新 token ratio、
chunked prefill 等约束。当前 `actual_kv_scheduler_projection` 仍是由
batch `request_info` 推导出的 proxy，后续应补直接的 scheduler decision-state
trace 来记录决策点的 effective token budget。

真实 SGLang allocator 状态应看 `resource=actual_kv` 和
`resource=actual_req_pool` micro-events。它们用于诊断内部 allocator 行为；
只有当这些真实 allocator 状态在某个调度决策点被 scheduler 读取并影响
batch 选择时，才应作为主对齐口径。

`combined_trace.json` 可用 Chrome tracing 或 Perfetto 打开。默认包含三个 process；
若 compare 时传入 `--raw-dir`，会额外包含 raw SGLang 基准 process：

- `actual_sglang_wall`：真实 SGLang wall-clock 时间轴，从请求 `timestamp` 归零。`01_cuda_forward_wall` 把 CUDA event elapsed time 放回真实 wall-clock 位置；`08_batch_forward_host_wall_debug` 画 host `Scheduler.run_batch` 包络。CPU scheduler/control、KV/req-pool micro-events、request e2e、first token、token output 和 TPOT window 都在同一真实时间轴上，用于对照实机 TTFT/TPOT/e2e。
- `hisim_simulation`：HiSim 仿真时间轴，包含 batch forward、scheduler decision、predictor replay、request e2e/first token/TPOT window，以及投影到对应 batch 上的 KV/req-pool allocator 操作和 available size counter。
- `actual_cuda_forward`：actual CUDA event forward duration 的 compacted 时间轴，按 batch 顺序连续排布，和 `hisim_simulation` 的 `01_batch_forward` 是同一 forward 对齐口径。
- `raw_sglang`：可选低侵入基准，只使用官方 SGLang server 入口和 client 侧 timing 文件；用于校准 trace instrumentation 对 serving 行为的扰动。

`hisim_simulation` 与 `actual_cuda_forward` 的主视图 lane 使用相同编号和名称：

- `01_batch_forward`
- `02_scheduler_decision`
- `03_scheduler_control`
- `04_kv_cache_ops`
- `05_req_pool_ops`
- `06_kv_effective_available`
- `07_req_pool_effective_available`

actual wall 侧使用 `01_cuda_forward_wall` 替代 `01_batch_forward`，并额外保留
`08_batch_forward_host_wall_debug`、`20_request_lifecycle_debug`、`21_cuda_memory_debug`、
`24_actual_physical_kv_available_debug`、
`25_actual_physical_req_pool_available_debug`。这些是实机内部调试线，不作为
HiSim 主对齐 head。

actual 时间轴现在按第一个 request `timestamp` 归零，因此会显示
client/API ingress -> scheduler receive、`actual_EXTEND_0` 前的 `recv_requests`、
`get_new_batch_prefill`、`alloc_for_extend` 等 first prefill 准备段。旧版按 first
`batch_forward.start` 裁剪时看不到这段。详细解释见
`/workspace/hisim_align/doc/sglang_prefill_decode_gap_analysis.md` 的
“可视化时间轴口径与 First Prefill 前置段”。

actual request e2e span 优先使用 `actual/client_metrics.jsonl` 的
`meta_info.e2e_latency`，因此它对应客户端看到的端到端耗时；没有 client metrics
时才退回 `requests.jsonl` 里的内部 `finish_time`。

HiSim allocator 事件采集自 replay 进程，但主 trace 会把它们按事件顺序归属到对应
simulated batch 上，只保留真实和仿真两条可对比时间轴。原始采集时的 wall-clock
duration 仅保存在事件 args 的 `wall_duration_ms` 中，用于调试开销，不参与横向时间轴对比。

overlap schedule 打开时，`actual_sglang_wall` 只回答“实机时间都花在哪”；forward
对齐应看 `actual_cuda_forward` 与 `hisim_simulation` 的 `01_batch_forward`。CUDA
event 直接提供 elapsed time，不提供绝对 GPU wall-clock；`01_cuda_forward_wall`
使用 CUDA start event 的 host enqueue timestamp 做位置锚点，精确 GPU 全局时间需要
CUPTI/Nsight。
