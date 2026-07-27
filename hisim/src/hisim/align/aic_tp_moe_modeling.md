# 普通 DeepSeek TP+EP 对齐建模说明

本文记录普通 SGLang DeepSeek 在多卡 TP+EP 配置下的 AIC 对齐修改。目标配置是
`backend=sglang`、`moe_backend=null`（不使用 DeepEP）、普通 MoE、fake dispatch，
并可配合 AIC 的 `workload_distribution=balanced` 使用。本文中的验证以
H100 PCIe、20 层 DeepSeek、TP4+EP4 为主，TP2+EP2 使用相同的建模规则。

## 1. 为什么需要修改

此前的差异不是单一的比例误差，而是三个边界问题叠加：

1. 实机的 `allreduce_fusion_kernel_oneshot_lamport` 和
   `cross_device_reduce_2stage` 被 breakdown 分类器按名字中的 `reduce` 归入
   `Sampling/reduce`。这会把 TP 通信误解成 token sampling，导致错误的根因判断。
2. 普通 TP SGLang 的每层 Attention/MoE 输出都需要 TP reduce，并在下一步 residual
   RMSNorm 路径中由 FlashInfer 融合执行。原 DeepSeek 普通模型只保留了普通
   `ElementWise(add_norm)`，没有这部分 TP collective。
3. 普通 TP 的 Prefill MLA 使用 granular kernel 边界；原 no-prefix 分支却查询了
   `wideep_context_mla_perf.txt` 的 `WideEPContextMLA` 单模块表。WideEP 表包含的
   collector/module 边界与普通 TP 不一致，尤其在 batch=1、短输入时会严重高估。

因此，不能用一个全局 scale factor 同时修复三类问题：分类器只影响解释，MLA
需要切换查询路径，TP collective 则需要补齐算子图。

### 为什么原来的 AIC 普通 TP 没有 reduce

这不是 SGLang 的 TP 语义不需要 reduce，而是 AIC 模型图的历史建模范围和实现方式
造成的遗漏：

- AIC 的 operation graph 是显式声明式图；`tp_size` 只会改变 GEMM/MLA 的分片
  shape，不会自动推导并插入 all-reduce。一个模型如果不显式添加 `CustomAllReduce`
  或 `NCCL`，TP 通信就不会出现在预测中。
- DeepSeek 普通类最初主要按计算图移植，保留了 `context_p2p`/`generation_p2p`
  这样的 PP 通信和 MoE dispatch 通信，但没有像 Llama、Nemotron 那样补齐每个
  RowParallel 输出后的 TP reduce。
- DeepSeek 文件中的 WideEP 分支已经显式使用了 NCCL all-gather/reduce-scatter，
  容易让人误以为普通分支也有通信覆盖；实际上 `moe_backend=null` 返回的是普通
  `DeepSeekModel`，不会经过 WideEP 分支。
- 早期 TP=1 或单卡验证无法暴露这个问题；而且通信没有独立的 breakdown family，
  以前也很难从总 MAPE 中确认是漏算通信还是算子数据库偏差。

因此，原行为应被理解为“普通 DeepSeek TP collective 未建模的实现缺口”，而不是
一种有意的性能假设。其直接后果是每层两个 TP reduce 在 Prefill/Decode 中都缺失，
误差随层数和 token 数累积；短 Prefill 又会把首 token 延迟误差进一步放大。

## 2. 修改一：把通信和 sampling 分开

### 原有行为

`visualize_aic_op_breakdown.py` 只要看到 kernel 名包含 `reduce` 就归入
`Sampling/reduce`。因此下面这些真正的 TP 通信会被错误归类：

- `allreduce` / `all_reduce`
- `cross_device_reduce`
- `reduce_scatter`
- `all_gather`
- `NCCL`

### 新行为

通信模式优先匹配，新增 `Communication/reduce` family；只有 `topk`、`sampling`、
`argmax` 等 token 选择逻辑仍进入 `Sampling/reduce`。同样的规则应用在 AIC op 名称
聚合上，避免 replay 文件中旧的 `family_latency_ms` 标签覆盖当前分类规则。

### 影响

- 只改变 breakdown、markdown 和图表的归因，不改变任何实测时间或 AIC 预测值。
- 可以直接区分“通信漏建模”和“采样尾部漏建模”。
- 老的已生成 JSONL 不会被原地重写；需要重新运行 breakdown visualizer 才能看到新
  family。模型代码和分类器更新后，新生成的 breakdown 自动使用新名称。

## 3. 修改二：普通 TP 的 fused all-reduce + residual RMSNorm

### 实际执行语义

普通 SGLang DeepSeek 的 RowParallel 输出需要 TP reduce。LayerNorm 路径在 TP>1
且存在 residual 时调用 `flashinfer_allreduce_residual_rmsnorm`，因此它不是两个
完全独立、可简单相加的 kernel，而是一个融合算子。模型图现在使用
`FusedAllReduceResidualRMSNorm`，分别建模：

- `context_allreduce_residual_rmsnorm_1`
- `context_allreduce_residual_rmsnorm_2`
- `generation_allreduce_residual_rmsnorm_1`
- `generation_allreduce_residual_rmsnorm_2`

每个逻辑层的通信消息量为 `tokens × hidden_size`，通信延迟查询现有
`custom_allreduce_perf.txt`；residual/RMSNorm 的内存工作查询 `mem_op`。融合算子的
关键路径取两者最大值，能量保留两者之和。这比“先加一个 allreduce，再保留一个
完整 norm”更符合融合 kernel 的时间语义，也避免重复计入 norm。

### 为什么不是直接加固定的 69 ms

D-1 一次采样中 Prefill 通信为 69.397 ms，但同 shape 的 C-1 是 23.983 ms；两者
的 allreduce kernel 总时间分别为 65.517 ms 和 22.960 ms。这个差异说明 69 ms
包含 rank 同步、启动/capture 状态或 PCIe 运行时方差，不能作为每个 batch 的固定常数。
当前实现先补齐正确的 collective 语义，使用数据库作为可迁移的基线；数据库与
FlashInfer fused kernel 的系统性偏差应通过重复 matched-shape profile 和独立的
fused-collective 性能表解决，而不是把某一次运行结果硬编码进模型。

### 实机验证：表项低估的是纯算子，还是等待慢 rank

在 4、5、6、7 号卡上使用仓库自带的 FlashInfer benchmark，配置
`TP4 / hidden=7168 / BF16 / tokens=512`，得到：

| 测试路径 | 延迟 |
|---|---:|
| AIC `custom_allreduce_perf` 查询（3670016 elements） | 0.0478 ms |
| 标准 all-reduce + RMSNorm | 0.055 ms |
| FlashInfer fused oneshot | 0.086 ms |
| FlashInfer fused twoshot | 0.058 ms |

这说明性能表对“rank 已经同时到达、只测通信/融合算子本身”的情况并没有低估
12–36 倍，纯算子误差大约是 1.2–1.8 倍。

随后在相同配置下人为让 rank 3 延迟到达 collective，结果如下：

| rank 3 人为延迟 | 早到 rank 看到的 fused kernel | 晚到 rank 自身看到的 fused kernel |
|---:|---:|---:|
| 0 ms | 约 0.12 ms | 约 0.12 ms |
| 0.5 ms | 约 0.70 ms | 约 0.12 ms |
| 1.0 ms | 约 1.15 ms | 约 0.11 ms |
| 2.0 ms | 约 2.17 ms | 约 0.12 ms |

这个结果直接证明 `allreduce_fusion_kernel_oneshot_lamport` 的 CUDA event/kernel
duration 会把早到 rank 等待慢 rank 的时间算进来；它不是单纯的链路传输时间。

这里的“等待慢 rank”主要发生在融合算子的 **all-reduce readiness 阶段**，不是等待
其他 rank 执行完 RMSNorm。其逻辑顺序可以简化为：

```text
各 rank 完成本地前置计算
        ↓
启动 fused all-reduce kernel
        ↓
Lamport/IPC flag 等待其他 rank 的输入和 collective readiness
        ↓
执行 all-reduce
        ↓
本 rank 本地执行 residual add + RMSNorm
        ↓
发送 completion signal
```

RMSNorm 的输入是本 rank 已经完成的 reduced result，属于每个 rank 的本地后处理，
不需要等待其他 rank 的 RMSNorm 完成。`cross_device_reduce_2stage` 可以参与内部
的 reduce/flag 协调，但它仍属于 collective readiness/完成协议的一部分。

rank skew 实验是在 rank 3 **调用 fused op 之前**做 host delay；结果是其他早到 rank
的 kernel 时间随 delay 近似线性增加，而 rank 3 自身的 kernel 时间保持约 `0.11 ms`。
这排除了“等待其他 rank 的 norm”作为主因，证明主要等待发生在 peer 输入尚未就绪或
collective 内部同步阶段。

实际 C/D-1 profile 也符合这一模式：

- C-1 Prefill：39 个 FlashInfer fused kernel + 2 个 cross-device reduce，通信归因
  `22.960 ms`；
- D-1 Prefill：相同的 39+2 个 kernel，通信归因 `65.517+3.870 ms`；
- C-1 各 rank 的 GPU kernel total 约 `26.5–80.9 ms`，但 GPU busy span 都约
  `91.5–92.6 ms`；
- D-1 各 rank 的 GPU kernel total 约 `25.6–91.6 ms`，但 GPU busy span 都约
  `95.1–95.9 ms`。

也就是说，不同 rank 的本地 MoE/其他计算完成时间明显不同，Lamport fused
collective 在快 rank 上承担了同步等待。C/D 同 shape 仍出现 `23.0 ms` 与
`69.4 ms` 的差异，主要是 rank 到达偏斜和运行时状态差异，而不是 payload 从
7 MB 变成了更大的通信量。

### 当前 per-rank profile 能否定位不均衡前置算子

对齐采集会保存每个 TP/EP rank 的独立 torch profiler trace，例如 TP4+EP4 会有
`TP-0-EP-0` 到 `TP-3-EP-3` 四份 trace。主 breakdown 默认选择 GPU busy span
最大的 critical-path rank，但其他 rank 的原始 kernel/CPU launch 数据仍保留。

对 C/D-1 Prefill 窗口按 rank 重新聚合后，计算 family 本身非常接近：

| 场景 | rank | MoE | GEMM/linear | MLA/attention | Communication |
|---|---:|---:|---:|---:|---:|
| C-1 | 0 | 17.534 ms | 2.413 ms | 0.516 ms | 23.983 ms |
| C-1 | 1 | 17.500 ms | 2.386 ms | 0.515 ms | 4.373 ms |
| C-1 | 2 | 17.464 ms | 2.363 ms | 0.505 ms | 56.973 ms |
| C-1 | 3 | 17.459 ms | 2.384 ms | 0.505 ms | 58.759 ms |
| D-1 | 0 | 17.476 ms | 2.405 ms | 0.510 ms | 69.397 ms |
| D-1 | 1 | 17.454 ms | 2.363 ms | 0.506 ms | 68.477 ms |
| D-1 | 2 | 17.466 ms | 2.378 ms | 0.511 ms | 3.488 ms |
| D-1 | 3 | 17.441 ms | 2.379 ms | 0.502 ms | 68.703 ms |

这组数据不支持“某个 rank 的 MoE/GEMM/MLA kernel 总工作量显著更大”。相反，计算
总量几乎一致，差异集中在通信 kernel 的等待时间。

第一组 Attention output fused all-reduce 前，各 rank 的直接前置序列也相同：

```text
MLA KV buffer
FP8 quant
q/kv GEMM
concat-K
FA3 attention
FP8 quant
attention output projection GEMM (7168 × 4096)
fused all-reduce + residual RMSNorm
```

这些前置 kernel 的单次 duration 基本一致，例如 output projection GEMM 约
`0.028–0.029 ms`；真正不同的是整段序列的绝对启动时间：

- C-1 第一组 fused all-reduce 启动：rank2 `5.758 ms`、rank0 `5.860 ms`、
  rank3 `6.018 ms`、rank1 `7.134 ms`。rank1 最晚到达且自身 fused kernel 仅
  `0.077 ms`，其他早到 rank 的 kernel 为 `1.18–1.44 ms`；
- D-1 第一组：rank0 `5.275 ms`、rank1 `5.854 ms`、rank3 `5.838 ms`，rank2
  直到 `8.050 ms` 才到达。rank2 自身 fused kernel 约 `0.077 ms`，其他 rank
  为 `2.26–2.84 ms`。

因此当前证据更像是 **per-rank host/kernel launch timeline 或 stream 调度偏斜**，
而不是某一个 GPU 计算算子本身存在明显 load imbalance。需要特别注意：每次
collective 结束时各 rank 会重新收敛；慢 rank 会在下一段 CPU launch/本地执行区间
再次落后，所以这是反复重新产生的 skew，不是 batch 入口偏移在所有层中单向累积。
现有 profile
可以定位到“哪个 rank、哪一层 collective 前开始晚到”，也可以确认直接前置 kernel；
但仅靠通用 kernel 名还不能确定为什么该 rank 的整段序列晚启动。

若要进一步归因，需要补充带 `layer_id` 的 per-rank trace marker：

1. Attention/MoE 前后时间戳；
2. `before_flashinfer_allreduce` / `after_flashinfer_allreduce`；
3. 每层每 rank 的 expert token count；
4. CPU launch timestamp、CUDA stream wait/event；
5. fake routing 是否在实际 TopK 路径中生效。

这些字段可以区分 CPU 进程调度、CUDA stream wait、MoE rank-local work 和真实
expert load imbalance；现有 profile 已经足以排除“某个 family 总计算量明显更大”，
但还不足以唯一确定 launch timeline 偏移的上游原因。

D-1 第一组 fused all-reduce 的逐事件分析见：

- `/workspace/hisim_align/hisim_sglang_compare_deep_gemm_acc_layer20_32768_tp4ep4_h100pcie/sweep_d_single_batch_point_1/rank_skew_root_cause_analysis.md`

上述判断现在也已固化到 op breakdown 诊断层，而不再只依赖一次性的手工分析。
`visualize_aic_op_breakdown.py` 会从
`torch_profile_batch_summary.jsonl` 保留的 `profile_rank_summaries` 回到每个 rank 的
原始 trace，按相同 `forward_ct` 对齐 prefill batch，并按出现顺序对齐 FlashInfer
Lamport fused collective。生成产物包括：

- JSON 的 `rank_collective_skew` 字段（schema v8）；
- `aic_sglang_rank_collective_skew.png`；
- `aic_sglang_op_breakdown.md` 中的 `Per-Rank Collective Arrival Skew` 章节。

图中依次展示三组证据：每次 collective 相对最早 rank 的 arrival delay 及结束
spread、相邻 collective 之间未被 GPU kernel busy union 覆盖的 wall gap、各 rank 的
CPU batch range/GPU busy span/kernel sum。这里使用 GPU kernel 区间的并集计算 busy
时间，避免多 stream 重叠导致简单 kernel sum 高估占用；`GPU-uncovered gap` 仍只是
host launch/stream idle 的代理量，并不等价于 OS off-CPU 时间。

现有数据自动得到：D-1 的 39 次 collective 均由 TP2/EP2 最晚到达，平均 arrival
skew 为 `1.613 ms`，平均结束 spread 仅 `0.016 ms`；C-1 则有 34/39 次由 TP1/EP1
最晚到达。二者共同说明慢 rank 来自具体运行的 worker pacing，而不是在代码中固定
假定某个 rank 或物理 GPU 更慢。

因此当前 AIC `FusedAllReduceResidualRMSNorm` 已经覆盖了 collective 的基础服务
时间，但还没有覆盖“慢 rank 到达前的等待时间”。后续若要继续收敛，应建模：

1. 实际 MoE expert load/rank-local work 的最慢 rank；
2. collective 前各 rank 的 arrival skew；
3. fused collective 的 critical-path wait，而不是给通信表加一个固定倍数。

测试脚本和结果：

- `diagnostics/benchmark_fused_collective_rank_skew.py`
- `diagnostics/fused_collective_rank_skew_tp4_h7168_20260716.log`
- `fused_collective_tp4_h7168_bf16_20260716.md`

### 独立 FlashInfer fused collective 性能表

在 4–7 号卡空闲、0–3 号卡被占用的条件下，已分别完成 TP2 和 TP4 采集：

- TP2 使用 GPU 4、5，覆盖 `token_num=1–2048`；
- TP4 使用 GPU 4–7，覆盖 `token_num=1–1024`；
- 固定 `hidden_size=7168`、BF16、residual RMSNorm；
- 同时记录 `auto/oneshot/twoshot` 和 `eager/graph`；
- 每个结果取参与 rank 的最大同步延迟，避免只保存快 rank 数据。

生成的独立表为：

```text
aiconfigurator/src/aiconfigurator/systems/data/h100_pcie/sglang/0.5.9/
flashinfer_fused_allreduce_perf.txt
```

AIC `FusedAllReduceResidualRMSNorm` 现在优先查询该表：Prefill 使用 eager，Decode
使用 graph，pattern 使用 FlashInfer `auto` 选择。未采集的 TP、hidden size 或 token
范围会结构化回退到原 `custom_allreduce_perf.txt`，不对 TP2/TP4 数据做跨 TP 外推。

D-1 CPU-only replay 验证：

| 项目 | 旧 custom-allreduce 表 | 新 fused 表 |
|---|---:|---:|
| Prefill AIC communication | 1.913 ms | 3.522 ms |
| Decode AIC communication/token | 0.195 ms | 0.221 ms |
| AIC Prefill total | 26.046 ms | 27.655 ms |

新表解决的是纯 fused collective 服务时间的算子不匹配；D-1 实机 Prefill 通信仍为
`69.397 ms`，剩余差异依然主要来自前述 rank arrival skew，不能通过扩大纯算子表
来替代同步等待建模。

### 影响

- TP=1 或非 SGLang backend 仍使用原来的普通 `ElementWise` norm。
- WideEP/DeepEP 专用模型路径不被这次修改覆盖，避免把普通 TP 通信重复加到
  DeepEP/WideEP 图上。
- AIC op 名称从 `context_add_norm_*` 变为显式的
  `context_allreduce_residual_rmsnorm_*`，因此 breakdown 能把它显示为通信；这是
  有意的可观测性变化。
- AIC 预测会比旧模型增加 TP collective，但增加量由通信表和 batch token 数决定，
  不再是“漏算为 0”。

## 4. 修改三：普通 TP Prefill MLA 使用 granular 路径

### 新的 no-prefix 路径

普通 SGLang TP 的 `context_mla_block` 现在在 prefix=0 和 prefix>0 都使用同一组
granular ops：

1. `context_q_b_proj_gemm`
2. `context_kv_b_proj_gemm`
3. `context_mla_concat_k`（SGLang backend）
4. `context_attention` / `ContextMLA`
5. `context_proj_gemm`

`context_downscale_gemm` 仍在 MLA block 外单独建模，因为它不属于 SGLang MLA
collector 的边界。generation MLA 没有在本次修改中切换，仍使用已有的
`WideEPGenerationMLA` 表；本次修复只针对 Prefill 普通 TP 路径。

### 为什么 WideEP 表在普通 TP 短 Prefill 下会高估

原来的设计意图是：prefix=0 时直接使用一个实测的 MLA module latency，避免把
granular kernel 的多个查表结果拼接得不准确。这个思路只有在“module 表和当前运行
路径的边界、实现和设备行为一致”时才成立。普通 TP 下不满足这一前提：

- `wideep_context_mla_perf.txt` 是 WideEP context MLA 的 module-level 数据，不区分
  普通 TP 与 WideEP 的 collector/launch 边界；普通 TP 的实机 profile 则把 q_b、
  kv_b、concat-K、attention、output projection 分别落在普通 MLA 边界内。
- `WideEPContextMLA` 查询到的是一个按层计数的单模块 latency，随后再乘
  `self._num_layers`。在 H100 PCIe 表中，TP4、batch=1、FA3 的 `isl=512` 行是
  `0.7198 ms/layer`，20 层即 `14.396 ms`。
- 该表在短序列上几乎不随 `isl` 变化：同一 heads/batch 下，`isl=1` 约 `0.7191 ms`，
  `isl=512` 约 `0.7198 ms`，`isl=2048` 约 `0.7827 ms`。这说明短输入时表值主要
  反映 module 固定启动、封装或同步开销，而不是普通 TP 实际 MLA kernel 的
  critical path。
- 相同 shape 用普通 granular 查询得到：

  ```text
  q_b             0.30432 ms
  kv_b            0.28167 ms
  concat-K        0.08282 ms
  attention       0.40522 ms
  output proj     0.65312 ms
  合计            1.72714 ms（20 层）
  ```

  即约 `0.0864 ms/layer`，与实机 D-1 的 `1.664 ms`（约 `0.0832 ms/layer`）一致；
  WideEP module 行则约为 `0.7198 ms/layer`，高出约 8.3 倍。

因此，问题不是“prefix=0 不能用 granular 查询”，而是把“无 prefix”错误地等同于
“必须使用 WideEP module 表”。对普通 TP，prefix=0 只应表示 prefix correction 为
0；算子边界仍应使用普通 TP 的 granular MLA 路径。长输入下 module 表偶尔接近实机，
只是 attention 工作量变大后固定 module 开销的相对影响变小，不能证明该表适合普通
TP 短 Prefill。

### 差异证据

修改前 D-1：

| 项目 | 实机 | AIC（旧） |
|---|---:|---:|
| Prefill MLA | 1.664 ms | 14.396 ms |
| AIC / 实机 | — | 8.65x |

修改后，granular 查询合计为 1.727 ms：

| 场景 | 实机 MLA | AIC MLA | AIC/实机 |
|---|---:|---:|---:|
| C-1 | 1.688 ms | 1.727 ms | 1.023 |
| D-1 | 1.664 ms | 1.727 ms | 1.038 |

这表明原来的大差异来自 module table/collector boundary 不一致，而不是 MLA
kernel 本身慢了 8 倍，也不是 profiler 把 Prefill 边界切错。

### 影响

- 短 Prefill 的 AIC 总时间会显著下降，避免 WideEP 固定模块开销被乘上层数后
  放大。
- prefix-hit 和 no-prefix 使用一致的普通 TP kernel 语义；prefix 长度仍由
  `ContextMLA.query()` 的 prefix 修正处理。
- 只影响普通 DeepSeek SGLang；WideEP 专用类和 generation module path 保持不变。

## 5. C/D-1 验证结果

修改后的 breakdown：

- [C-1 breakdown](/workspace/hisim_align/hisim_sglang_compare_deep_gemm_acc_layer20_32768_tp4ep4_h100pcie/sweep_c_single_batch_point_1/compare_aic/op_breakdown_visual/aic_sglang_op_breakdown.md)
- [D-1 breakdown](/workspace/hisim_align/hisim_sglang_compare_deep_gemm_acc_layer20_32768_tp4ep4_h100pcie/sweep_d_single_batch_point_1/compare_aic/op_breakdown_visual/aic_sglang_op_breakdown.md)

Prefill family 对比为：

| 场景 | 实机通信 | AIC 通信 | 实机 MLA | AIC MLA |
|---|---:|---:|---:|---:|
| C-1 | 23.983 ms | 1.913 ms | 1.688 ms | 1.727 ms |
| D-1 | 69.397 ms | 1.913 ms | 1.664 ms | 1.727 ms |

因此当前剩余的 Prefill MAPE 主因已从 MLA 转移到 fused TP collective 性能表/运行
时差异。`Sampling/reduce` 在 C/D-1 只有约 0.09 ms，不再是 24/69 ms 的主因。

## 6. 兼容性和使用建议

- 普通 TP+EP：按 `TP_SIZE × DP_SIZE = moe_tp_size × moe_ep_size` 配置；不启用
  DeepEP 时使用普通 DeepSeek 模型路径。
- `EP_DISPATCH_ALGORITHM=fake` 只影响实际消费 `ExpertLocationDispatchInfo` 的
  路由路径；应以 profile 和 server log 确认 fake 是否真正生效。
- `AIC_WORKLOAD_DISTRIBUTION=balanced` 仍只控制 AIC MoE 负载模型，不会改变 MLA
  或 TP collective 的 shape 查询。
- 重新生成单点 breakdown：运行 pipeline 时保留 actual/AIC replay，或直接调用
  `visualize_aic_op_breakdown.py`。已有旧点不会自动重算。
- 不建议用单次 D-1 的 69 ms 作为全局通信 scale；如需进一步收敛，应采集多个
  相同 `(TP, batch, tokens, hidden)` 的 FlashInfer fused collective 样本，按
  critical-path 分布建立独立性能表。

## 7. 代码与测试位置

- breakdown taxonomy：`hisim/src/hisim/align/visualize_aic_op_breakdown.py`
- fused collective operation：`aiconfigurator/src/aiconfigurator/sdk/operations.py`
- ordinary DeepSeek graph：`aiconfigurator/src/aiconfigurator/sdk/models/deepseek.py`
- model regression test：`aiconfigurator/tests/unit/sdk/models/test_model_config.py`
- alignment breakdown tests：`hisim/src/hisim/align/tests/test_visualize_aic_op_breakdown.py`

本轮验证包括 HiSim alignment tests `72 passed`、breakdown tests `13 passed`、
Python 编译检查和 `git diff --check`。
