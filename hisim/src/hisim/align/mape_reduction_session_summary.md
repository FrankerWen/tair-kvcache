# HiSim + AIC MAPE 降低改动总结

本文记录本次对齐会话中已经验证有效的改动，主要针对
`DeepSeek-V3_layers7_maxpos163840`、H100、SGLang FA3、single-batch
`input_len=32768/output_len=128`，并补充这些改动对独立仿真和 RPS 诊断的影响。

记录日期：2026-07-14；全量刷新复核：2026-07-15。

## 结论摘要

| 改动 | 作用类型 | 已验证结果 |
|---|---|---|
| 传递真实 `attention_backend`、运行时 KV dtype，并分离 MLA module 兼容查询 dtype | 直接改善 AIC 算子预测 | 旧分母口径下 A-1 TPOT MAPE 从约 `11.73%` 降到 `1.14%`、B-1 从约 `12.38%` 降到 `1.12%`；叠加官方 TPOT 分母后分别为 `0.36%`、`0.34%` |
| decode CUDA Graph batch padding shape 传给 AIC | 直接改善非 capture-size batch 的 shape 预测 | A-24 按官方 TPOT 分母复算为 `1.10%`；breakdown 可见 logical batch 到 effective capture batch 的映射 |
| TPOT 分母统一为 `output_tokens - 1` | 修复指标口径，不改变仿真时间线 | B-24 AIC TPOT 从 `26.766 ms` 修正为 `26.977 ms`，MAPE 从 `6.37%` 降到 `5.63%` |
| 补采 B-24、长 KV 的 FA3 MLA silicon 数据 | 直接修复数据库 coverage 缺口 | B-24 TPOT 从 `26.977 ms` 提升到 `28.563 ms`；对 actual MAPE 从 `5.63%` 降到 `0.081%`，对 raw MAPE 为 `0.106%` |
| 修复 torch profile collector boundary 和算子分类 | 诊断有效，本身不修改仿真耗时 | 准确定位 B-24 剩余误差来自 MLA，而不是 MoE、实测抖动或 collector 漏算 |

## 2026-07-15 全量产物刷新

按上述最终口径，对 `hisim_sglang_compare_deep_gemm_acc_layer7_32768` 的
56 个 sweep point 做了完整 freshness 刷新：

- 复用已有 actual/raw，不进行计划内物理重采；
- 重跑 56 点 HiSim replay、AIC replay 和 compare；
- RPS 28 点仅重跑 ACC simulation，并强制复用 canonical raw baseline；
- 重建 56 点 operator breakdown，schema 全部为
  `hisim_aic_sglang_op_breakdown.v7`；
- 重新生成 `sweep_acc_report.md`、`sweep_diagnostic_report.md`、
  `sweep_report.md` 和聚合 JSON/PNG。

刷新过程中，旧的 stale 判定曾把新增 topology 元数据缺失误当成必须重采，导致
以下 6 点的部分 actual JSONL 被 collection 启动流程清空：B-24、B-32、C-1、
C-2、C-4、C-8。它们已从各自同一点保留的 semantic compare、batch compare、
精确 stdout summary、client-envelope trace 和 torch-profile manifest 中恢复；没有
借用其他 workload 或其他实测轮次。B-24 恢复并刷新后仍为：

- Actual TPOT：`28.586303 ms`；
- AIC TPOT：`28.563205 ms`；
- TPOT MAPE：`0.080802%`。

最终完整性检查：56 点必需产物齐全，actual request 数和 workload shape 全部匹配，
`HEALTH_CHECK` 污染为 0，MAPE 非有限/负值为 0，RPS ACC 产物缺失为 0。
此外，112 组 HiSim/HiSim+AIC TPOT 均按
`sum(gen_token_latencies[1:]) / (output_length - 1)` 与聚合指标精确一致，最大
绝对误差为 `2.84e-14 ms`；28 个 RPS ACC 点的运行记录均显示 raw server/client
未启动、canonical raw 已复用、HiSim 与 HiSim+AIC simulation 均实际执行。

## 1. AIC 运行时配置传递和 MLA module 查询修复

### 问题

实机 SGLang 使用 FA3 和 BF16 KV cache，但旧的独立 HiSim+AIC 运行没有稳定地把
这些 server arguments 传到 predictor。另一方面，历史
`wideep_*_mla_perf.txt` module 表使用兼容性的 FP8 key。直接让整个运行时 KV
配置变成 FP8 会污染 granular attention 和 KV 容量语义；继续用 BF16 key 查询
module 表又会落到 empirical。

### 改动

- AIC runtime 配置采用以下优先级：
  - 手动配置；
  - 实机 `server_info.json`/`server.log` 记录；
  - 默认 `FA3 + BF16 KV`。
- `attention_backend`、实际 KV dtype、CUDA Graph 开关和 capture batch sizes 被写入
  HiSim scheduler/predictor 配置。
- 新增独立的 `module_kv_cache_data_type`：
  - runtime/granular 路径仍按真实 BF16 KV；
  - DeepSeek WideEP MLA module 可以使用历史表的 FP8 兼容 key。
- 配置同时支持有实机记录的对齐运行和没有实机目录的独立 simulation。

主要实现：

- `tair-kvcache/hisim/src/hisim/align/run_hisim_replay.py`
- `tair-kvcache/hisim/src/hisim/simulation/manager/config.py`
- `tair-kvcache/hisim/src/hisim/simulation/sim_args.py`
- `tair-kvcache/hisim/src/hisim/time_predictor/aiconfigurator.py`
- `aiconfigurator/src/aiconfigurator/sdk/config.py`
- `aiconfigurator/src/aiconfigurator/sdk/models/deepseek.py`

### 效果

旧的 32768 single-batch 复测中，A-1/B-1 的
`generation_mla_module` 走 empirical，TPOT MAPE 分别约为 `11.73%` 和
`12.38%`。当前配置下 module 查询命中 silicon 路径：

| Point | Raw TPOT | AIC TPOT | 当前 TPOT MAPE |
|---|---:|---:|---:|
| A-1 | 3.0550 ms | 3.0203 ms | 1.14% |
| B-1 | 3.0545 ms | 3.0203 ms | 1.12% |

这说明将真实 backend/运行时 dtype 与 module 数据库兼容 key 分离是有效的，且
不需要把整个模拟错误地改成 FP8 KV。表中是该改动落地时缓存的旧分母结果；按
后续统一的 `output_tokens - 1` 口径复算，A-1/B-1 AIC TPOT 均为
`3.0441 ms`，MAPE 分别为 `0.36%` 和 `0.34%`。

## 2. Decode CUDA Graph padding shape

### 问题

SGLang decode 会把 logical batch padding 到最近的 CUDA Graph capture size。旧的
AIC 查询使用 logical batch，导致 A-24 等点实际执行 shape 和查询 shape 不一致。

### 改动

- 从手动配置或实机记录读取：
  - `cuda_graph_enabled`；
  - `cuda_graph_padding_enabled`；
  - `cuda_graph_batch_sizes`。
- decode 查询取不小于 logical batch 的最近 capture size。
- breakdown 记录：
  - `logical_batch_size`；
  - `effective_batch_size`；
  - `cuda_graph_padding_applied`。
- 仅 decode 应用 padding；prefill 保持真实 token/sequence shape。

A-24 的现有 replay 中可以观察到例如 logical batch `19` 映射到 effective batch
`24`。缓存报告中的 AIC TPOT 为 `58.8794 ms`、MAPE 为 `1.87%`；按后续统一的
官方 TPOT 分母复算，AIC TPOT 为 `59.3430 ms`，相对 raw `60.0007 ms` 的 MAPE
为 `1.10%`。

该实现不依赖实机 trace：独立 simulation 可以手动传 capture size 列表，或使用
配置文件中的 scheduler 字段完成相同 padding。

## 3. 修复算子 breakdown 的 collector boundary

### 问题

旧 breakdown 主要依赖单一 GPU stream/window，可能漏掉 CUDA Graph 中位于其他
stream 的 logits、sampling、共享专家和输出 tail。漏算后，SGLang 与 AIC 的
collector 边界不一致，容易把误差错误归因到 MLA 或 MoE。

### 改动

- 优先根据 CUDA runtime launch correlation，把 kernel 分配到对应 CPU batch。
- 旧 trace fallback 使用多条有效 compute stream 的时间 envelope。
- decode 使用 stage-aware 分类：
  - `generation_downscale_gemm` 保留在 `GEMM/linear`；
  - q_b、attention 前后 BMM、FA3 kernel 和 output projection 归入 MLA module；
  - routed MoE、TopK、映射/排序、combine 与共享专家 overlap 按 AIC
    `generation_moe_overlap` 边界比较。
- 保留 raw FP8 quant view，同时提供仅折叠已确认属于 AIC collector 边界的
  AIC-aligned view。

主要实现：

- `tair-kvcache/hisim/src/hisim/align/visualize_aic_op_breakdown.py`

该改动不直接改变 AIC latency，因此不应被计为数值调参；它的有效性在于将 B-24
decode 定位为：

| Family | SGLang | AIC（补采前） | 差异 |
|---|---:|---:|---:|
| MLA/attention | 4.820 ms | 3.318 ms | AIC 低估 31.2% |
| MoE | 11.012 ms | 11.498 ms | AIC 高估 4.4% |
| Decode total | 17.307 ms | 16.099 ms | AIC 低估 7.0% |

这个证据排除了“主要是 MoE”或“collector 漏掉一段 tail”的错误方向，并直接促成
后续 B-24 MLA silicon 补采。

## 4. TPOT 官方/社区口径统一

### 问题

HiSim 的 `gen_token_latencies` 可能包含一个额外的 scheduler/response completion
interval。旧代码直接对 `gen_token_latencies[1:]` 求均值，相当于使用列表长度作为
分母。SGLang/社区口径是：

```text
TPOT = (last_token_ts - first_token_ts) / (output_tokens - 1)
```

128 个 output tokens 应使用 127 个 inter-token intervals。

### 改动

- runtime metrics 和 trace summary 都使用 `output_length - 1`。
- `mean_itl_ms` 在 HiSim 聚合中与 actual/RPS 客户端的按请求 TPOT 口径保持一致。
- 不删除额外内部事件，不修改请求 E2E 时间线。

主要实现：

- `tair-kvcache/hisim/src/hisim/simulation/utils.py`
- `tair-kvcache/hisim/src/hisim/align/compare_traces.py`

B-24 的独立影响：

| 口径 | AIC TPOT | Actual TPOT | MAPE |
|---|---:|---:|---:|
| 旧列表长度分母 | 26.766 ms | 28.586 ms | 6.37% |
| `output_tokens - 1` | 26.977 ms | 28.586 ms | 5.63% |

这是指标口径修复，而不是算子模型加速或 scale factor 调整。

## 5. B-24 FA3 MLA silicon coverage 补采

### 验证实测不是抖动

B-24 的两组 actual/raw 独立运行 TPOT 为：

```text
28.5863, 28.5935, 28.7941, 28.6913 ms
```

四次均值 `28.6663 ms`，CV 约 `0.30%`。FA3 核心 kernel 在两次 profile 中分别约
`4.106 ms` 和 `4.094 ms`。因此 batch=24 长 KV 性能低谷是稳定现象，不是一次
实测抖动。

### 数据库缺口

旧 `wideep_generation_mla_perf.txt` 只包含 batch
`1,2,4,8,16,32,...`。B-24 显示为 `source=silicon`，但其 `3.3184 ms` 恰好等于
B16/B32 MLA 预测的中点，实际是 silicon 表上的插值，并非 batch=24 实测点。

只添加一个 `s=32768` 点时，数据库提示同一 `(heads=128,batch=24)` 只有一个
sequence 点，无法形成 sequence 插值面，因此最小有效采集覆盖实际 trace 的首、
中、尾三个 KV length：

| Batch | KV length | Collector latency/layer |
|---:|---:|---:|
| 24 | 32495 | 0.6896 ms |
| 24 | 32768 | 0.6990 ms |
| 24 | 32895 | 0.6958 ms |

数据已写入当前 replay 使用的：

```text
aiconfigurator/src/aiconfigurator/systems/data/h100_sxm/sglang/0.5.9/
wideep_generation_mla_perf.txt
```

### 效果

复用已有实机 trace 进行 AIC replay，没有重新采集实机：

| 指标 | 补采前 | 补采后 | 实机 | 补采后误差 |
|---|---:|---:|---:|---:|
| MLA/attention | 3.318 ms | 4.892 ms | 4.820 ms | +1.50% |
| Decode total | 16.099 ms | 17.673 ms | 17.307 ms | +2.11% |
| TPOT | 26.977 ms | 28.563 ms | 28.586 ms | 0.081% MAPE |

若使用 raw baseline `28.5935 ms`，补采后的 TPOT MAPE 为 `0.106%`。

E2E MAPE 同时从 `8.19%` 降到 `5.11%`；TTFT MAPE 保持 `11.39%`，符合本次只
修复 decode MLA、未修改 prefill 的预期。

## 6. 验证与回归保护

本次增加或更新了以下测试覆盖：

- AIC runtime 配置优先级和独立运行默认值；
- module KV compatibility dtype；
- CUDA Graph padding 的 capture-size 解析与最近 shape；
- simulation 参数传递；
- op breakdown CUDA launch correlation 和多 stream boundary；
- TPOT `output_tokens - 1` 分母。

对齐测试结果：

```text
46 passed
py_compile passed
git diff --check passed
```

B-24 silicon 补采另外执行了真实 collector module benchmark 和现有 trace AIC
replay，不依赖手工 scale factor。

## 7. 无效或不应作为正式修复的方向

- **将 B-24 归因于实测抖动**：多次 actual/raw 和 kernel profile 均稳定，已排除。
- **降低模型层数**：对部分点有改善，但 B-24 可能变差，不能替代生产层数下的
  operator/database 修复。
- **缩短 KV length**：可能偶然降低 empirical 误差，但没有解决 module 表缺失，
  不能证明 silicon coverage 已修复。
- **直接使用全局 decode scale factor**：会掩盖 B-24 的局部 shape 低谷，并破坏
  B16/B32 等已较准点；本次没有采用。
- **调小 `MAX_TOTAL_TOKENS`**：没有证据表明它是 B-24 decode MLA 低谷的根因。
- **只改 collector taxonomy**：能修正归因，但不会直接降低预测 MAPE，必须配合
  正确的算子模型或 silicon 数据。

## 8. 后续可改进事项

当前正式 point、compare 和最终报告均已刷新，`sweep_acc_report.md` 中 B-24
single-batch TPOT 对 raw MAPE 为 `0.11%`（未四舍五入值约 `0.106%`）；对 actual
诊断 MAPE 为 `0.080802%`。剩余事项均不阻塞本轮交付：

1. collector 默认 batch grid 仍不包含 24，长 KV 过滤规则也会跳过该 shape。
   当前 perf 行已经生效，但若要让未来数据库全量重采自动覆盖，应给 collector
   增加 targeted/adaptive batch=24、KV≈32K 用例。
2. B-24 TTFT 和部分 short-input TTFT MAPE 未由 decode MLA 修复；这些问题应继续
   按 prefill、客户端入口边界和小分母放大分别诊断。
3. primary ACC 与 trace/replay diagnostic 必须继续分开：single-batch 当前使用
   `/generate` raw/server replay 口径，RPS primary accuracy 使用 bench_serving-compatible
   ACC 口径，actual-envelope projection 只用于诊断。
