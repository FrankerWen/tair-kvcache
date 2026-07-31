# SGLang 真实运行配置影响项

本文档记录当前 align sweep 中哪些配置会进入真实 SGLang actual/raw server，并与 SGLang 默认行为不同；同时区分客户端负载、采集策略和 HiSim/AIC-only 配置。

## 真实 SGLang Server 行为

这些配置会传给 `sglang.launch_server` 或通过环境变量影响 SGLang 内部实现。

| 配置 | 当前 sweep 默认 | SGLang 默认 | 影响 |
| --- | --- | --- | --- |
| `MODEL_DIR` / `--model-path` | `${ALIGN_RUNTIME_ROOT}/model_cache/DeepSeek-V3_layers6_maxpos163840` | 用户提供的原始模型目录 | 使用裁剪后的浅层 config，改变层数、max position、模型形态。 |
| `LOAD_FORMAT` / `--load-format` | `dummy` | `auto` | 使用 dummy weights，适合调度/shape 对齐，不等价于真实权重。 |
| `MAX_TOTAL_TOKENS` / `--max-total-tokens` | `655360` | 自动推导 | 直接影响 KV pool/token budget 和调度水位。 |
| `MEM_FRACTION_STATIC` / `--mem-fraction-static` | `0.70` | 自动推导 | 影响可用于 KV cache 的显存比例。 |
| `CHUNKED_PREFILL_SIZE` / `--chunked-prefill-size` | `8192` | 自动推导 | 影响 prefill chunking、batch shape 和调度节奏。 |
| `CUDA_GRAPH_MAX_BS` / `--cuda-graph-max-bs` | `64` | 自动推导 | 覆盖 CUDA graph capture 的 batch-size 上限；RPS sweep 对 `d` 全部点以及 `c` 的 RPS>=16 点逐点提升到至少 `128`，single-batch 和其它场景保持默认值。 |
| `SGLANG_EP_DISPATCH_ALGORITHM` / `--ep-dispatch-algorithm` | `fake` | `None`，部分条件下转 `static` | 影响 MoE expert dispatch/routing 相关路径；只有当前模型 TopK 路径实际消费 `ExpertLocationDispatchInfo` 时才会真正改变 routing。 |
| `SGLANG_DISABLE_SHARED_EXPERTS_FUSION` / `--disable-shared-experts-fusion` | `1` | `False` | 禁用 DeepSeek shared experts fusion，让 shared experts 走单独路径而不是 fused MoE 路径。 |
| `SGLANG_ENABLE_JIT_DEEPGEMM` | `0` | `1` | 禁用 JIT DeepGEMM。 |
| `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM` | `0` | `1` | 禁用 batch-invariant ops 的 MM DeepGEMM 路径。 |
| `--skip-server-warmup` | 固定传入 | `False` | 跳过 SGLang server 自身 warmup，减少启动阶段污染，但改变冷启动/预热状态。 |
| `--trust-remote-code` | 固定传入 | `False` | 允许加载模型仓库中的自定义代码。 |

## 当前保持默认或接近默认的 Server 配置

| 配置 | 当前 sweep 默认 | 说明 |
| --- | --- | --- |
| `TP_SIZE` / `--tp-size` | `1` | SGLang 默认通常也是 1。 |
| `DISABLE_OVERLAP_SCHEDULE` | `0` | sweep 不传 `--disable-overlap-schedule`，保持 overlap scheduler 默认启用。直接跑 `run_align_pipeline.sh` 时脚本默认是 `1`，会偏离 SGLang 默认。 |
| `DISABLE_CUDA_GRAPH` | `0` | sweep 不传 `--disable-cuda-graph`，保持 CUDA graph 启用；但 `CUDA_GRAPH_MAX_BS=64` 仍会改变 capture 范围。 |

## 客户端负载与采集策略

这些配置不改变 SGLang server 默认算法，但会改变实际请求形态、cache 状态或采集观测方式。

| 配置 | 当前作用 |
| --- | --- |
| `WORKLOAD_MODE` | 选择 `generate_batch` / `bench_serving` 等 workload。 |
| `BATCH_SIZE` / `GENERATE_BATCH_SIZE` | single-batch sweep 的批大小。 |
| `REQUEST_RATE` / `NUM_PROMPTS` | RPS sweep 的到达率和请求数。 |
| `GENERATE_INPUT_LEN` / `GENERATE_OUTPUT_LEN` | 直接控制 generate batch 的输入/输出 token 长度。 |
| `RANDOM_INPUT_LEN` / `RANDOM_OUTPUT_LEN` | RPS workload 的输入/输出 token 长度。 |
| `GENERATE_SHARED_PREFIX_LEN` | 控制共享前缀长度，影响 prefix cache 行为。 |
| `ACTUAL_SGLANG_WARMUP_REQUESTS` | 正式采集前发 warmup 请求。 |
| `ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP` | warmup 后 flush cache，使正式采集从可控 cache 状态开始。 |
| `ACTUAL_SGLANG_STREAM` / `RAW_SGLANG_STREAM` | 控制客户端是否用 streaming 请求。 |
| `ACTUAL_SGLANG_CUDA_TIMING_MODE` | 控制 HiSim trace sink 是否记录 CUDA event timing；影响观测数据，不是 SGLang server 调度默认。 |
| `ACTUAL_SGLANG_TORCH_PROFILE` | 控制是否额外发 profiler probe；profile probe 会被 ignored rid 过滤掉。 |

## HiSim/AIC Only 配置

这些配置不会改变真实 SGLang actual/raw server。

| 配置 | 作用 |
| --- | --- |
| `AIC_WORKLOAD_DISTRIBUTION` | 只影响 HiSim+AIC replay 的 MoE workload model；不会自动设置 SGLang `EP_DISPATCH_ALGORITHM=fake`。 |
| `AIC_REPLAY_DURATION_SOURCE` | 只影响 AIC replay 使用的时间源。 |
| `AIC_SIM_ACCELERATOR_NAME` / `AIC_DEVICE_NAME` | 只影响 AIC predictor 的设备建模。 |
| `AIC_DATABASE_MODE` / `AIC_DATABASE_PATH` | 只影响 AIC database 查询。 |
| `AIC_MOE_BACKEND` | 只影响 AIC/HiSim predictor 配置。 |
| `AIC_PREFILL_SCALE_FACTOR` / `AIC_DECODE_SCALE_FACTOR` | 只影响 AIC replay 后处理缩放。 |
| `HISIM_REPLAY_DURATION_SOURCE` | 只影响非 AIC HiSim replay 使用 actual/profile 哪种 batch duration。 |
| `REPLAY_OUTPUT_LENGTH_SOURCE` | 只影响 HiSim replay 的 output length 选择。 |

## Fake 与 Balanced 的关系

`EP_DISPATCH_ALGORITHM=fake` 是 SGLang server 侧配置，会传成：

```bash
--ep-dispatch-algorithm fake
```

`AIC_WORKLOAD_DISTRIBUTION=balanced` 是 AIC predictor 侧配置，只影响 HiSim+AIC replay。

两者不会自动联动。即使 SGLang server args 中有 `fake`，也要确认当前模型代码路径是否把 `ExpertLocationDispatchInfo` 传进 TopK；否则 server args 里出现 `fake` 不代表实际 MoE routing 一定被 fake-balanced 改写。

## Shared Experts Fusion

`DISABLE_SHARED_EXPERTS_FUSION=1` 是 SGLang server 侧配置，会传成：

```bash
--disable-shared-experts-fusion
```

对 DeepSeek V3/R1 类模型，它会使 `num_fused_shared_experts=0`，shared experts 不再融合进 MoE fused path。该开关是诊断隔离 knob；生产式对齐时应明确说明为什么要关闭它。
