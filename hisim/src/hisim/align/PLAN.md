# hisim 与 SGLang 运行准确性对比计划

本文档用于沉淀 hisim 仿真过程与 SGLang 实际运行过程的对比方案、执行步骤和后续实验记录。当前配套脚本和运行时源码统一在 `/workspace/hisim_align/tair-kvcache/hisim/src/hisim/align/`；`.venv-hisim/`、`model_cache/` 和输出结果保留在外部目录。

## 目标

验证 hisim 在不依赖 AIC 时间预测的情况下，是否能准确复现 SGLang 的调度行为。第一阶段先把每个实际 forward batch 的耗时回灌给 hisim，让两边时间轴尽量对齐，再重点比较：

- 调度 trace：请求入队、prefill/decode batch 形成、batch 顺序、batch 形状。
- KV cache：request pool/token-to-kv pool 分配释放、可用 token/page 水位、prefix cache 命中长度。
- 显存/内存：SGLang 实际 CUDA memory 水位、hisim KV pool 容量估计和调度阈值。
- batch 生成：每个 batch 的 `[(input_len, past_kv_len)]`、batch size、prefill/decode 划分、chunked prefill 行为。
- 请求级结果：queue start/end、TTFT 相关字段、output length、完成顺序。
- 时间线视图：输出 Chrome trace/Perfetto 可打开的 JSON，把 actual 与 hisim replay 放在同一张时序图里。

## 已确认的本地事实

- hisim 当前 SGLang 兼容列表最高到 `0.5.9`，见 `/workspace/hisim_align/tair-kvcache/hisim/src/hisim/simulation/sglang/version.py`。
- 当前 `/workspace/hisim_align/sglang` 使用 SGLang `0.5.9` + HiSim TraceSink 实验改动。
- hisim 原生回放会输出 `iteration.jsonl`、`request.jsonl`、`metrics.json`。
- 本地默认模型源是 `/workspace/models/DeepSeek-V4-Flash-FP8`；最小原型默认使用浅层 config + `--load-format dummy` 验证调度/KV/trace 链路。

## 执行计划

1. 准备模型目录
   - 用 `prepare_deepseek_min_config.py` 复制 tokenizer/custom code/config。
   - 默认把 `num_hidden_layers` 降到 4，后续可按 2 卡 H100 余量调大。
   - 原型用 `--load-format dummy`；真实权重实验需要模型 shard 到位。

2. SGLang 实测采集
   - 用 `sglang_launch_collect.py` 启动真实 SGLang，并通过 internal HiSim TraceSink 采集。
   - 采集 `events.jsonl`、`requests.jsonl`、`summary.json`、client benchmark 输出。
   - 每个 forward batch 记录实际 wall/cuda 同步耗时，作为 replay predictor 输入。

3. hisim 回放
   - 用 `run_hisim_replay.py` 读取 actual `requests.jsonl`。
   - monkey patch `ConfigManager.get_inference_time_predictor`，返回 `TraceReplayTimePredictor`。
   - predictor 按 actual batch 顺序返回实测 forward latency，使 hisim 时间轴不再依赖 AIC。

4. 对比与可视化
   - 用 `compare_traces.py` 对比 actual `events.jsonl` 与 hisim `iteration.jsonl/request.jsonl`。
   - 生成 `summary.md`、`summary.json`、`batch_compare.jsonl`、`combined_trace.json`。
   - `combined_trace.json` 可用 Perfetto 或 Chrome trace 查看。

## 最小原型命令

```bash
cd /workspace/hisim_align/tair-kvcache/hisim/src/hisim/align

# 1. 实测采集，默认输出到 /workspace/hisim_align/hisim_sglang_compare/<timestamp>/actual
bash run_sglang_collect.sh

# 2. 假设 run_sglang_collect.sh 打印的 RUN_ROOT 为 /workspace/hisim_align/hisim_sglang_compare/20260604_120000
RUN_ROOT=/workspace/hisim_align/hisim_sglang_compare/20260604_120000

# 3. hisim replay，使用 actual forward latency 代替 AIC predictor
PYTHONPATH=/workspace/hisim_align/tair-kvcache/hisim/src/hisim/align:/workspace/hisim_align/tair-kvcache/hisim/src:/workspace/hisim_align/sglang/python:$PYTHONPATH \
python run_hisim_replay.py \
  --actual-dir "$RUN_ROOT/actual" \
  --out-dir "$RUN_ROOT/hisim" \
  --model-path "$RUN_ROOT/model_deepseek_min" \
  --tp-size 2

# 4. 生成对比报告和时序图
python scripts/hisim_sglang_compare/compare_traces.py \
  --actual-dir "$RUN_ROOT/actual" \
  --hisim-dir "$RUN_ROOT/hisim" \
  --out-dir "$RUN_ROOT/compare"
```

预期结果：

- actual: `events.jsonl` 至少包含 `batch_forward`、`kv_alloc/kv_free`、`memory_snapshot`。
- actual: `requests.jsonl` 可直接作为 hisim `hisim_collection` 数据集。
- hisim: `iteration.jsonl` 的 batch 数量应接近 actual；若不同，`batch_compare.jsonl` 会标出第一个 batch shape 分歧。
- compare: `combined_trace.json` 中 actual 与 hisim replay 的 batch 时间轴应基本对齐，差异主要体现在 batch 选择/KV 水位。



## dummy/浅层模型输出长度风险

当 SGLang 使用 `--load-format dummy`，或真实权重只保留浅层时，模型输出 token 的语义质量不可靠，可能重复、乱码、过早 EOS，甚至因为 stop/eos 导致实际输出长度短于 `max_new_tokens`。这会影响请求完成时间和 decode batch 数量，从而影响 actual 与 hisim 的对齐。

当前处理策略：

- 实测 workload 显式设置 `ignore_eos=true`，尽量让所有请求跑满 `random-output-len`。
- collector 在 `requests.jsonl` 中保留 `output_length`/`requested_output_length` 作为请求的目标输出长度，同时记录 `actual_output_length`。
- hisim replay 默认使用 requested length，因为这是调度输入，能隔离“模型输出质量”对调度逻辑验证的干扰。
- 如果发现 actual 确实早停，可用 `run_hisim_replay.py --replay-output-length-source actual` 做诊断型回放，但这不再是纯调度输入对齐。
- compare 报告会输出 `output_length_mismatch_count`，用于判断本轮是否被 dummy/浅层输出污染。

## 2026-06-10 当前阶段记录

当前实现只算最小原型，不能当作完整的 hisim/SGLang 准确性验证结论。

已跑通的能力：

- 浅层 DeepSeek-R1 + `--load-format dummy` 的真实 SGLang actual trace 采集。
- SGLang internal HiSim TraceSink 覆盖 tokenizer/scheduler/allocator 关键事件。
- `events.jsonl`、`requests.jsonl`、`summary.json` 落盘。
- direct `/generate` workload、禁用 SGLang server warmup、server fail-fast 启动等待。
- primary rank 过滤和基础 compare。

当前 sanity check 结果：

- actual clean trace: `/tmp/hisim_sglang_compare/min_proto_gpu_20260609_5/actual`
- actual `request_count=1`、`output_length_mismatch_count=0`。
- actual forward batch 为 prefill + decode 两个 batch。
- `offline_event_replay` 可把 actual batch 改写为 hisim-shaped `iteration.jsonl`，并让 compare 跑通。

重要限制：

- `offline_event_replay` 只是临时控制组和格式 smoke test；它没有运行 hisim scheduler、allocator、predictor 或 SGLang `Engine`。
- 真实 hisim replay 已在最小原型配置下跑通：`/tmp/hisim_sglang_compare/verify_patch_hisim_final` 产出 `iteration.jsonl`、`request.jsonl`、`metrics.json`，并进入 `hisim_replay_benchmark_begin/end`。
- 严格 compare 已跑通：`/tmp/hisim_sglang_compare/verify_patch_compare_final/summary.json` 中 `strict_mismatch_count=0`、`shape_mismatch_count=0`、`rid_list_mismatch_count=0`、`output_length_mismatch_count=0`。
- 当前这台机器的可见加速器注册名是 `NVIDIA H20`；如果 replay config 写成临时注册的 `H100`，子进程里会重新加载不到该别名，随后在 `ConfigManager.get_accelerator_info()` 处失败并触发父进程 SIGQUIT/SIGKILL。
- 父进程里的 predictor monkey patch 不会自动进入 `spawn` 出来的 scheduler 子进程；当前通过 `trace_replay_batches.json` + `HISIM_TRACE_REPLAY_BATCHES_PATH` 在子进程入口重新安装 replay predictor。
- 因此，当前结果只证明最小原型下真实 Engine replay、trace schema 和严格 compare 链路可用；还不能说明多请求、多 rank、KV/prefix/HiCache 语义已经完整对齐。

下一步优先修复项：

1. 扩大真实 replay workload：从 1 request 扩到多请求、多 batch，并继续保持严格 fail-fast 对齐。
2. 对齐稳定后再扩 KV pool、prefix cache、HiCache、`instance_id` 隔离和 Perfetto 视图。
3. 继续扩展 SGLang 内部 TraceSink/observer，覆盖更多 prefix cache、HiCache 与多 rank 语义。

## 完整形态规划

当前路线是在 SGLang 内部引入正式 TraceSink / observer，避免 runtime patch 私有方法。SGLang 已有 trace 和 KV event 框架，可基于 scheduler、server args、KV events 相关代码扩展结构化输出。

完整形态应支持：

- 正式 TraceSink / observer：
  - 在 SGLang 内部提供稳定 observer 接口，替代 runtime 私有方法 patch。
  - actual SGLang 和 hisim replay 共用同一 schema。
  - 支持 batch selected、forward begin/end、request lifecycle、allocator、prefix cache、KV/HiCache events。
- 统一结构化 schema：
  - 必含 `schema_version`、`source`、`rank(tp/dp/pp/ep)`、`batch_index`、`mode`、`rid_list`、`request_info`。
  - 请求级字段包含 created/queued/finished、input/output length、cached/prefix tokens。
  - KV 事件包含 pool 类型、alloc/free、容量水位、page/token index 摘要。
  - HiCache/L3 事件必须带 `instance_id`，确保 KVCache 只在同一个 `instance_id` 内复用，跨 instance 不匹配。
- 真实 replay：
  - hisim Engine replay 必须真实跑完并产出 `iteration.jsonl`、`request.jsonl`、`metrics.json`。
  - actual forward latency 只能作为 predictor 输入，不能直接 echo 成 replay 结果。
  - `offline_event_replay` 只能作为控制组和格式 smoke test。
- 严格 compare：
  - 按 `batch_index + rank + mode + rid_list + request_info` fail-fast。
  - 分离 shape mismatch、order mismatch、duration drift、output length drift。
  - 输出 JSONL diff、summary、Perfetto/Chrome trace。
- 可扩展观测：
  - 支持 KV pool、prefix cache、HiCache storage、`instance_id`、多 rank、多请求并发。
  - 支持最小原型、压力测试、真实权重测试三档运行配置。

## 后续记录

### 2026-06-22 SGLang 内置 TraceSink 第一阶段

- 确认正式 TraceSink / observer 需要修改 SGLang 源码；旧 runtime patch fallback 已移除。
- 已在 `/workspace/hisim_align/sglang` 克隆 `FrankerWen/sglang.git`，并从官方 `sgl-project/sglang` 的 `v0.5.9` tag 对应 commit 创建 `feature/hisim-trace-sink` 分支。
- `.venv-hisim` 的 editable SGLang 安装已切到 `/workspace/hisim_align/sglang/python`；当前运行环境默认通过 `ALIGN_RUNTIME_ROOT=/workspace/hisim_align/hisim_sglang_align` 使用外部 `.venv-hisim/bin/python`。
- 第一阶段新增 `sglang.srt.tracing.hisim_trace.HiSimTraceSink`，默认关闭，通过 `--hisim-trace-dir` 或 `SGLANG_HISIM_TRACE_DIR` 显式开启。
- 已接入 scheduler 侧 `request_recv`、`batch_selected`、`batch_forward begin/end`、`batch_process_result`，并在 tokenizer dispatch 时传播 `created_time`。
- sink 使用内存 buffer 批量 flush，默认不采集 CUDA memory snapshot，以降低 Python 调用和 JSONL 写入开销。
- 第一阶段原先使用 `Scheduler.run_batch` 外层 wall-clock 回灌；这只能做最小原型 sanity check，不能干净地区分 GPU forward、SGLang runtime/launch 和 scheduler 控制开销。
- 已推进到更清晰的第一阶段口径：actual TraceSink 同时记录 host wall-clock 与 CUDA event forward duration，非 overlap 和 overlap 模式都支持。HiSim predictor 和主 batch 时间轴优先使用 `duration_cuda_s`/`duration_cuda_ms`，缺失时才退回 host `duration_s`。
- 目标拆解保持为三层：hisim 调度误差、AIC 预测误差、SGLang scheduler / operator launch / Python overhead 等无法模拟开销。当前阶段先用 actual CUDA event forward timing 回灌稳定 batch shape、replay 链路和调度/KV 语义。
- `run_sglang_collect.sh` 固定使用 internal trace；旧 runtime patch fallback 已移除。
- 为避免 PyTorch CUDA advanced-indexing 首次 `index_put` 冷启动污染 steady-state 对齐，internal trace 默认在 scheduler 进程内执行一次 decode `req_to_token_pool.write` 同形态 warmup；可用 `HISIM_TRACE_WARMUP_INDEX_PUT=0` 关闭。验证 run `/tmp/hisim_sglang_compare/micro_gap_warmup_one_batch_20260623_060734` 中 first decode `req_to_token_pool.index_put` 从未 warmup 的约 `9.8 ms` 降到 `0.058 ms`，first prefill -> decode gap 从约 `12.9 ms` 降到 `2.9 ms`。

### 2026-06-23 语义对齐第一版

最小原型 batch 级链路稳定后，已把下一步推进到“调度语义 + KV 观测覆盖”的第一版，而不是直接上 AIC 或大压测。

新增能力：

- `compare_traces.py` 新增 `semantic_compare.jsonl` 和 `semantic_summary.json`。
- semantic compare 按以下类型输出结构化行：
  - `scheduler_decision`：actual `batch_selected` 对齐 HiSim `iteration.jsonl`，检查 `batch_index + rank + mode + rid_list + request_info`。
  - `batch_forward`：保留原有 batch forward 对齐。
  - `request_lifecycle`：检查 request 存在性、input length、requested output length、prefix reuse/final reused tokens。
  - `predictor_replay`：检查 HiSim 子进程 predictor 每个 batch 的 `request_info` 是否匹配 actual 回灌批次。
  - `trace_coverage`：检查 actual scheduler micro-events、actual KV micro-events、HiSim KV/req-pool events 是否有覆盖。
- `semantic_mismatch_count` 只统计真实对齐错误；`semantic_warning_count` 用于提示观测覆盖不足。
- HiSim replay 子进程现在会重新安装 allocator trace wrapper，输出：
  - `hisim_kv_alloc/free`
  - `hisim_req_pool_alloc/write/free`
  - 每个事件带 allocator snapshot、begin/end、duration 和 available_size 水位。

验证结果：

- 旧 replay compare：`/tmp/hisim_sglang_compare/micro_gap_warmup_one_batch_20260623_060734/compare_semantic_existing`
  - `semantic_mismatch_count = 0`
  - `semantic_warning_count = 1`
  - warning 为旧 replay 缺少 HiSim KV trace。
- 重新跑真实 HiSim replay：`/tmp/hisim_sglang_compare/micro_gap_warmup_one_batch_20260623_060734/hisim_real_semantic`
  - `events.jsonl` 已包含 `hisim_kv_*` 和 `hisim_req_pool_*`。
- 新 replay compare：`/tmp/hisim_sglang_compare/micro_gap_warmup_one_batch_20260623_060734/compare_semantic_real`
  - `strict_mismatch_count = 0`
  - `semantic_mismatch_count = 0`
  - `semantic_warning_count = 0`
  - `semantic_counts_by_type = {'scheduler_decision': 4, 'batch_forward': 4, 'request_lifecycle': 4, 'predictor_replay': 4, 'trace_coverage': 3}`

当前边界：

- KV 现在做到“HiSim allocator 事件和水位可观测 + coverage 检查”，还没有和 actual allocator 操作序列逐 batch 严格对齐。
- actual 侧 KV 目前主要来自 SGLang TraceSink micro-events；后续应把 allocator alloc/free 的结构化 snapshot 提升为正式 TraceSink 事件。
- 下一步应该用固定多请求 conformance workload 扩大调度语义对齐，再把 KV/prefix cache 从 coverage 推进到逐 batch 操作序列和水位 fail-fast 对齐。

### 2026-06-24 CUDA event forward timing 口径

- SGLang internal TraceSink 的 `batch_forward` end 事件新增：
  - `host_duration_s` / `host_duration_ms`：Python 调用 `run_batch` 的 wall-clock 耗时。
  - `duration_cuda_s` / `duration_cuda_ms`：用 CUDA event 包住本 batch forward launch 后的 GPU elapsed time。
  - `cuda_timing_enabled` / `cuda_timing_reason`：说明本轮是否真的拿到 CUDA event timing。
  - `cuda_wall_start_ts` / `cuda_wall_end_ts`：把 CUDA elapsed time 放回 actual wall-clock 图上的估计位置；锚点是 CUDA start event 的 host enqueue timestamp。
- overlap schedule 下，host `Scheduler.run_batch` 可能先返回，CUDA event duration 会以 `batch_forward_cuda_duration` 后补事件写出；compare 会按 `batch_id` 合并回对应 `batch_forward`。
- HiSim replay predictor 写入 `trace_replay_batches.json` 前会把回灌时间规范化为 `replay_duration_s`，优先级为 `duration_cuda_s`、`duration_cuda_ms`、host `duration_s`、fallback。
- `compare_traces.py` 的 batch diff、`actual_cuda_forward` 和 `hisim_simulation` forward lane 使用同一个 CUDA-first `duration_s`，同时在 args/summary 中保留 host duration，用于观察 SGLang runtime/launch 开销。
- 后续接 AIC 时，用 AIC 预测值替换 `replay_duration_s`，actual CUDA event timing 作为 forward 预测误差的对照目标；scheduler/cache micro-events 继续用于区分 HiSim 调度误差和 SGLang runtime overhead。
- Chrome trace 区分 wall-clock 和 compacted CUDA-forward 两个 actual 视图：`actual_sglang_wall` 从 request `timestamp` 归零，分开画 `01_cuda_forward_wall`、`08_batch_forward_host_wall_debug`、request e2e/first token/token output/TPOT window 和 scheduler/cache micro-events，用来对照实机 TTFT/TPOT/e2e；`hisim_simulation` 额外画 request e2e/first token/TPOT window，用来对照 HiSim 自己的 metrics；`actual_cuda_forward` 按 CUDA event duration 连续排布，用于和 `hisim_simulation` 的 forward lane 直接对齐。
- actual request e2e 优先使用 `actual/client_metrics.jsonl` 的 client 侧 `e2e_latency`，避免 scheduler 内部 `finish_time` 早于最后 trace event 时造成视觉上 e2e span 截短。
- CUDA event 只能提供 elapsed time，不能提供绝对 GPU 全局 wall-clock；当前 `01_cuda_forward_wall` 的位置是 host enqueue timestamp 锚定的估计值。需要精确 GPU 时间时应接 CUPTI/Nsight 或 SGLang 更正式的低开销 TraceSink。

### 2026-06-24 MoE 负载不均衡仿真与对齐方案设计（仅在hisim+AIC联合仿真时考虑，在hisim与sglang对齐阶段不考虑）

在 MoE 模型的联合仿真中，负载不均衡（Load Imbalance）会对多卡性能（如 EP 间 All-to-All 通信和专家计算）产生显著影响。为了高保真地仿真和对齐该场景，设计了如下联合仿真与对齐方案：

1. **真实 SGLang 实测采集的开销与限制**：
   - 极其不建议在实机 SGLang 运行中，将每个 Token 真实的路由专家 ID（`topk_ids`）通过 Host-to-Device 拷贝回 CPU 并写盘记录。SGLang 服务引擎追求微秒级调度，这种数据采集会产生巨大的 CUDA 同步开销和磁盘 I/O 负担，导致物理延迟严重失真。

2. **最优对齐解：SGLang 侧 Mock Router 为确定性静态分布**：
   - **SGLang 端 Mock**：在推理时，劫持 SGLang 的 MoE 门控层（Router Layer），避开受 prompt 语义随机影响的真实 $X \times W_{gate}$ 计算。改由确定性随机种子（如基于 Sequence ID 或 Token 偏移）在 GPU 上原地生成符合特定幂律指数 $\alpha$（如 `1.01` 或 `0.6`）的确定性 Mock 路由结果。
   - **HiSim 侧同步模拟**：HiSim 使用完全一致的生成算法和种子，在 CPU 侧瞬间计算出每张卡分到的 Token 负载，实现完全一致的“最卡 Rank (Worst Rank)”专家负载对齐。
   - **优势**：消除了运行时由于随机文本带来的路由抖动，且无任何数据同步和落盘开销。

3. **仿真时 AIC 的等效 Worst-Rank 查表法**：
   - 避开经验公式（如 `* 0.8`）带来的误差。HiSim 获得各 GPU 的实际 Token 负载后，找出负载最大的卡上的实际 Token 数量 $T_{local\_worst}$。
   - 换算成等效的全局 Token 数量：$T_{equiv} = T_{local\_worst} \times \text{moe\_ep\_size} / \text{topk}$。
   - 直接去 AIC 的 `uniform`（均匀分布）物理评测库中查表插值。因为底层计算算子的速度完全取决于该卡实际要计算的 Token 数量，这能实现物理意义上最精确的时延预测。

### 2026-06-04 初版

- 新增非侵入式采集、回放、对比脚本。
- 默认以 `0.5.9` 作为 hisim 支持上限检查，但当前本地 SGLang checkout 是 `0.5.6.post2`，脚本会报警不阻塞。
- 最小原型先使用 shallow DeepSeek config + dummy load，重点验证链路和调度/KV trace。
