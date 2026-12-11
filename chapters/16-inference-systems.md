# 第 16 章 · 推理通信、路由与容量规划

> [第 15 章](generation.md)从一条请求出发，讲了模型怎样读完输入，再逐步生成回答。在线服务里，请求会同时到来。如果服务一次只处理一条，先到的长请求还没答完，后到的短请求就要等着。怎样减少等待，又能用同样多的 GPU 服务更多请求？

本章先从一个**服务实例**讲起，也就是一张或一组 GPU 合起来运行一份模型、能够独立处理请求（§16.1）。有了多个实例，再看每条新请求交给谁（§16.2），以及何时值得把读入和生成交给不同的 GPU 组（§16.3）。最后再看混合专家模型内部的跨卡通信会怎样影响前两阶段的处理能力（§16.4）。

---

## 16.1 实例内调度

要衡量任何调度优化究竟带来多大收益，必须先建立最原始的**朴素串行**基线，并把延迟、吞吐量与达标率写成可逐项核对的数学公式。

### 朴素串行基线

这里的服务实例既可以是单卡，也可以是采用张量并行 `TP=4` 的 4 卡组。在串行基线中，一条慢请求占住实例，后面较短的请求即使已经就绪也只能等。这种等待称为**队头阻塞**（Head-of-Line Blocking，HoL）。

最简单的在线推理服务是**单实例串行**（Naive Serial Serving）：系统只有 1 个服务实例，严格按先来先服务（First-Come, First-Served，FCFS）顺序逐条处理请求。实例先处理整段输入（Prefill），再逐步生成余下的 token（Decode），直到输出结束标记（`EOS`）；此后才开始处理下一条请求。对按到达顺序编号的请求 $i$，其串行排队等待时长由上一条请求的完成时刻 $t_{i-1,\text{end}}$ 与自身到达时刻 $t_{i,\text{arr}}$ 决定：

$$W_{i,\text{queue}} = \max\!\big(0,\; t_{i-1,\text{end}} - t_{i,\text{arr}}\big).$$

用两条连续到达的请求追踪完整时间线（从客户端发出请求，一直画到客户端收到最后一个输出 token）：

- **请求 $R_1$** 在 $t_{1,\text{arr}} = 0\text{ ms}$ 到达：Prompt 长 $L_{\text{in}} = 1024$ token，需生成 $L_{\text{out}} = 5$ 个输出 token。实例空闲（$W_{1,\text{queue}} = 0$），立即执行 Prefill（耗时 $40\text{ ms}$），在 $t_{1,1} = 40\text{ ms}$ 交付首 token $y_1$；随后执行 $4$ 步 Decode，每步耗时 $15\text{ ms}$，依次在 $t = 55, 70, 85, 100\text{ ms}$ 交付 $y_2, y_3, y_4, y_5$（`EOS`），完成时刻 $t_{1,\text{end}} = 100\text{ ms}$。
- **请求 $R_2$** 在 $t_{2,\text{arr}} = 20\text{ ms}$ 到达：Prompt 与输出规格与 $R_1$ 相同。由于实例正在串行执行 $R_1$，代入上式得排队等待 $W_{2,\text{queue}} = \max(0,\; 100 - 20) = 80\text{ ms}$，直到 $t = 100\text{ ms}$ 才开始 Prefill，最终在 $t_{2,1} = 140\text{ ms}$ 交付首 token，在 $t_{2,5} = 200\text{ ms}$ 交付末 token。

[![图 16.1　朴素串行推理下 R1 与 R2 的时间线与四项核心延迟指标边界。R2 虽然仅比 R1 晚到 20 ms，却因串行队头阻塞在队外空等 80 ms，TTFT 放大至 120 ms。](../figures/inf-naive-metrics.svg)](../figures/inf-naive-metrics.svg)

---

### 推理服务的指标

评估在线推理服务不能只看单一延迟或原始吞吐，而需要把单请求的响应体验、集群的聚合产出以及服务水平目标（SLO）的达标情况放在同一套口径下度量。下面依次界定四项核心延迟指标、吞吐量与达标率，以及 P50 / P95 的统计口径。

#### 四项核心延迟指标

承接[第 15 章的时间边界约定](generation.md#151-一条请求的生成路径prefilldecode延迟与吞吐)并与主流压测工具（如 `vllm bench serve`）对齐，流式生成场景下用四项延迟指标刻画一条请求 $i$（到达时刻 $t_{i,\text{arr}}$，第 $k$ 个输出 token 到达客户端的时刻 $t_{i,k}$，共生成 $L_{\text{out},i}$ 个输出 token）的体验：[vLLM 压测指标](https://docs.vllm.ai/en/latest/cli/bench/serve/#-percentile-metrics)

| 指标 | 全称与直观含义 | 精确定义 | 上例 $R_1$ / $R_2$ |
| --- | --- | --- | --- |
| **TTFT** | Time to First Token（首字延迟） | $\text{TTFT}_i = t_{i,1} - t_{i,\text{arr}}$ | $40\text{ ms}$ / $120\text{ ms}$ |
| **ITL** | Inter-Token Latency（相邻输出间隔） | $\text{ITL}_{i,k} = t_{i,k+1} - t_{i,k},\; k = 1, \dots, L_{\text{out},i}-1$ | 每次均为 $15\text{ ms}$（各 4 个间隔） |
| **TPOT** | Time Per Output Token（首 token 后平均生成间隔） | $\text{TPOT}_i = \dfrac{t_{i,L_{\text{out},i}} - t_{i,1}}{L_{\text{out},i} - 1} = \dfrac{\text{E2EL}_i - \text{TTFT}_i}{L_{\text{out},i} - 1}$ | $15\text{ ms}$ / $15\text{ ms}$ |
| **E2EL** | End-to-End Latency（端到端总延迟） | $\text{E2EL}_i = t_{i,L_{\text{out},i}} - t_{i,\text{arr}} = \text{TTFT}_i + (L_{\text{out},i}-1)\,\text{TPOT}_i$ | $100\text{ ms}$ / $180\text{ ms}$ |

使用上述定义时有两处边界必须核对清楚：

1. **分母为何是 $L_{\text{out},i} - 1$**：生成 $L_{\text{out},i}$ 个输出 token 需要 1 次 Prefill（产出首 token $y_1$，耗时归入 TTFT）以及后续 $L_{\text{out},i} - 1$ 步 Decode。因此 TPOT 恰好等于该请求全部 $L_{\text{out},i} - 1$ 个相邻输出间隔（ITL）的算术平均值；若某条请求只输出了 1 个 token（$L_{\text{out},i} = 1$），则不存在后续解码间隔，压测脚本中需排除该条的 TPOT/ITL 以防除以零。
2. **TTFT 涵盖的系统环节**：客户端视角下，TTFT 包含网络往返、路由与排队等待、Prefill 计算、首 token 采样与回传。在 §16.3 的 P/D 分离部署中，若首 token 由 P 实例直接回传，KV 交接延迟落在首 token 之后（计入第一个 ITL）；若须等 KV 交付给 D 实例后再由 D 统一吐字，KV 交接则计入 TTFT。做跨系统对拍时，必须显式注明首 token 的交付端边界。

#### 吞吐量、有效吞吐、达标率

单条请求延迟之外，系统容量需要在一整段稳态观测窗口 $T_{\text{win}}$（单位：s）内评估四项聚合指标。设窗口内客户端共提交 $N_{\text{sub}}$ 条请求，完成 $N_{\text{comp}}$ 条请求，业务给定的**服务水平目标**（Service Level Objective，SLO）为首字上限 $\tau_{\text{TTFT}}$ 与生成间隔上限 $\tau_{\text{TPOT}}$。遵循 DistServe 的口径，定义单请求达标指示函数 $\mathbb{I}_i^{\text{SLO}} \in \{0, 1\}$（对流式卡顿敏感的业务可额外附加 ITL 上限，单输出 token 请求 $L_{\text{out},i}=1$ 则仅核验 TTFT）：[DistServe](https://arxiv.org/html/2401.09670#S1)

$$\mathbb{I}_i^{\text{SLO}} = \mathbb{I}\!\big[\text{TTFT}_i \le \tau_{\text{TTFT}} \;\wedge\; \text{TPOT}_i \le \tau_{\text{TPOT}}\big], \qquad N_{\text{good}} = \sum_{i=1}^{N_{\text{comp}}} \mathbb{I}_i^{\text{SLO}}.$$

由此得到四项标准吞吐量与达标定义：

$$X_{\text{req}} = \frac{N_{\text{comp}}}{T_{\text{win}}},\qquad X_{\text{tok}} = \frac{\sum_{i=1}^{N_{\text{comp}}} L_{\text{out},i}}{T_{\text{win}}},\qquad G_{\text{SLO}} = \frac{N_{\text{good}}}{T_{\text{win}}},\qquad \text{Attainment} = \frac{N_{\text{good}}}{N_{\text{sub}}}.$$

- **完成请求吞吐量 $X_{\text{req}}$（req/s）** 与 **输出 Token 吞吐量 $X_{\text{tok}}$（tok/s）**：衡量系统的原始聚合产出速率（工程压测常另报输入 token/s 与总 token/s，但绝不能将输入与输出 token 混加，以免廉价的 Prefill 吞吐掩盖真实的 Decode 解码能力）。
- **达标吞吐 / 有效吞吐 $G_{\text{SLO}}$（Goodput，达标 req/s）** 与 **达标率 $\text{Attainment}$**：衡量在 SLO 约束下的有效服务能力。注意 $\text{Attainment}$ 的分母必须是**提交请求总数 $N_{\text{sub}}$** 而非已完成数 $N_{\text{comp}}$——若系统过载导致大量请求超时取消或积压在队中，拿 $N_{\text{comp}}$ 当分母会制造“高完成达标率”的假象。在 DistServe 等系统评估中，集群的有效容量通常定义为「维持达标率 $\ge 90\%$（或业务指定的 95%/99%）时所能承载的最大请求到达率」。

#### P50 / P95

均值极易掩盖突发排队与长尾卡顿，生产与压测报告通常至少同时报告 **P50（中位数，反映常态体验）** 与 **P95（第 95 百分位，反映繁忙/突发时的尾部体验；严格线上服务还常加报 P99）**。对任意升序排列的样本序列 $x_{(1)} \le x_{(2)} \le \dots \le x_{(M)}$，第 $p$ 百分位 $P_p$ 表示至少有 $p\%$ 的样本不超过该阈值（按最近秩口径可写为 $P_p = x_{(\lceil pM/100 \rceil)}$；不同统计库如 NumPy 默认采用线性插值，在大样本下差异极小，但跨工具对拍时须保持同一插值口径）。

需要注意的是，两类指标对应的**统计样本池**不同：

- **TTFT、TPOT、E2EL 按「请求」统计**：样本池分别为 $\mathcal{S}_{\text{TTFT}} = \{\text{TTFT}_i\}_{i=1}^{N_{\text{comp}}}$、$\mathcal{S}_{\text{E2EL}} = \{\text{E2EL}_i\}_{i=1}^{N_{\text{comp}}}$ 与 $\mathcal{S}_{\text{TPOT}} = \{\text{TPOT}_i \mid L_{\text{out},i} > 1\}$。若窗口内完成 $1{,}000$ 条请求，P95 TTFT 就是这 $1{,}000$ 个请求级数值的第 95 百分位。
- **ITL 按「相邻输出间隔」统计**：所有完成请求的间隔汇入同一个间隔级样本池再求分位：
  $$\mathcal{S}_{\text{ITL}} = \big\{\text{ITL}_{i,k} \;\big|\; 1 \le i \le N_{\text{comp}},\; 1 \le k \le L_{\text{out},i}-1\big\}, \qquad |\mathcal{S}_{\text{ITL}}| = \sum_{i=1}^{N_{\text{comp}}} (L_{\text{out},i} - 1).$$
  这意味着一条长回答在全局 ITL 样本池中贡献的条目数远多于短回答。

为什么在已有 TPOT 的情况下仍须单独监控 **P95 ITL**？以下算例可以直观说明二者的差异：某条请求生成 $51$ 个 token（贡献 $M = 50$ 个 ITL 间隔），其中 $47$ 次间隔为平稳的 $20\text{ ms}$，但中间被其他长请求打断 $3$ 次，每次停顿 $180\text{ ms}$。分别按两种口径计算：

- 该请求的 **TPOT** $= (47 \times 20 + 3 \times 180) / 50 = \mathbf{29.6\text{ ms}}$——若业务门槛为 $\text{TPOT} \le 35\text{ ms}$，该请求在 TPOT 口径下会被判为达标；
- 但在升序排列的 $50$ 个间隔中，最高的 $3$ 个（第 $48, 49, 50$ 位，占 $6\%$）均为 $180\text{ ms}$，$\lceil 0.95 \times 50 \rceil = 48$，导致 **P95 ITL** 达到 **$\mathbf{180\text{ ms}}$**——用户在流式输出过程中会明显感知到三次停顿。

[![图 16.2　单条请求 50 个输出间隔的时间顺序与升序排序对照。47 次 20 ms 流畅输出将请求级算术平均 TPOT 摊薄至 29.6 ms（低于 35 ms 门槛），而间隔级样本池的第 48 位（P95 ITL）为 180 ms，直接暴露流式停顿。](../figures/inf-tpot-vs-p95-itl.svg)](../figures/inf-tpot-vs-p95-itl.svg)

在 vLLM 基准工具中，可以通过以下命令一次性输出上述全部四类延迟的 P50 / P95 / P99 与吞吐量口径：

```bash
vllm bench serve \
  --backend vllm \
  --model <model_path> \
  --dataset-name <trace_or_random> \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99
```

---

### Continuous Batching

回到上面的朴素串行实例：它不仅让 $R_2$ 承受了 $80\text{ ms}$ 的队头阻塞，还存在严重的硬件利用率浪费。[第 15 章](generation.md#151-一条请求的生成路径prefilldecode延迟与吞吐)已说明，自回归 Decode 每步只向模型输入 **1 个新 token**，但 GPU 仍必须把全部模型权重（例如 70B BF16 约 $130.4\text{ GiB}$）从**高带宽显存**（High Bandwidth Memory，HBM）完整读入一次。

用**屋顶线模型**（Roofline Model）将这一浪费定量化：定义**算术强度**（Arithmetic Intensity，AI）为算子执行的总浮点运算量与总显存访存字节数之比（单位：FLOPs/B），定义硬件的**算力/带宽平衡拐点**（Ridge Point）为峰值算力与显存带宽之比 $I_{\text{ridge}} = F_{\text{peak}} / \text{BW}_{\text{HBM}}$。对单个形状为 $d_{\text{in}} \times d_{\text{out}}$、单元素占 $b_w$ 字节的线性层权重矩阵，当一次前向步合并处理 $B$ 个 token（且 $B \ll d_{\text{in}}, d_{\text{out}}$ 时激活读写远小于权重读取）时，矩阵乘计算量约为 $2 B d_{\text{in}} d_{\text{out}}$ FLOPs、权重访存量约为 $b_w d_{\text{in}} d_{\text{out}}$ Bytes，因此算术强度与算力饱和临界批大小分别为：

$$\text{AI}(B) \approx \frac{2 B d_{\text{in}} d_{\text{out}}}{b_w d_{\text{in}} d_{\text{out}}} = \frac{2B}{b_w}\;\text{(FLOPs/B)}, \qquad B_{\text{crit}} \approx \frac{b_w}{2} \cdot I_{\text{ridge}} = \frac{b_w F_{\text{peak}}}{2\,\text{BW}_{\text{HBM}}}.$$

代入 H100 SXM 的 BF16 稠密规格（$b_w = 2\text{ B}$，$F_{\text{peak}} = 989\text{ TFLOPS}$，$\text{BW}_{\text{HBM}} = 3.35\text{ TB/s}$）：$I_{\text{ridge}} \approx 295\text{ FLOPs/B}$，此时 $\text{AI}(B) \approx B$，临界批大小 $B_{\text{crit}} \approx 295$ tokens。在 $B = 1$ 的串行 Decode 下，$\text{AI}(1) = 1\text{ FLOP/B}$，该线性层受 HBM 带宽约束，理论吞吐上限为 $3.35\text{ TFLOPS}$，约为峰值的 $\mathbf{0.34\%}$。[NVIDIA H100 架构白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)

[![图 16.3　H100 SXM 的 BF16 屋顶线。横轴为算术强度，纵轴为线性层理论吞吐上限，两轴均为对数刻度。组批让多个 token 分摊权重读取，沿带宽上限抬高理论吞吐，直到约 295 FLOPs/B 时触及计算上限。](../figures/inf-h100-roofline.svg)](../figures/inf-h100-roofline.svg)

要压低单位成本并提升吞吐量，实例内调度必须把多条请求放进同一个计算步中分摊权重读取。最直观的改进是**固定组批**（Static / Request-Level Batching）：调度器一次从队列中取出 $B$ 条请求打包成静态批次，先统一执行 Prefill，再同步执行 Decode；**直到批内最长的那条请求生成 `EOS`（或达到最大长度），整批才宣告结束**，释放槽位接纳下一批请求。

固定组批虽然在 Decode 初期分摊了权重读取，却因为对话输出长度方差极大而制造出严重气泡。设批内 $B$ 条请求的生成长度（含 Prefill 产出首字与后续 Decode 步数）分别为 $L_{\text{out},1}, \dots, L_{\text{out},B}$，该批次的**槽位有效利用率**为：

$$\eta_{\text{static}} = \frac{\sum_{i=1}^{B} L_{\text{out},i}}{B \cdot \max_{1 \le i \le B} L_{\text{out},i}}.$$

看一个 4 槽位小算例：4 条请求同时在 $t = 0$ 进入批次，生成长度分别为 $L_{\text{out}} = [2, 3, 2, 8]$：

- **固定组批下**：第 2 步结束时 $R_1$ 与 $R_3$ 已输出 `EOS`，第 3 步结束时 $R_2$ 也已完成，但它们占用的 3 个槽位只能保持填充空转，跟随最长的 $R_4$ 执行到第 8 步。代入上式，整个批次共消耗 $4 \times 8 = 32$ 个请求-步槽位，实际有效产出仅 $2 + 3 + 2 + 8 = 15$ 步，**槽位有效利用率仅 $\eta_{\text{static}} = 15 / 32 = 46.9\%$**（$17$ 个槽位处于空转状态）。此外，即便新请求 $R_5$ 在第 3 步就已到达，也必须等到第 8 步整批结束后才能入场，TTFT 随之拉长。

要消除短请求的尾部空转与新请求的跨批等待，就必须打破“整批同进同出”的耦合——这就是 **Orca** 提出的**连续批处理（Continuous Batching，又称迭代级调度 / Iteration-Level Scheduling）**：[Orca](https://www.usenix.org/conference/osdi22/presentation/yu)

1. **按生成步动态进出**：调度的基本原子不再是一整条请求，而是**单次前向迭代步**。每步结束后，调度器立即检查哪些请求输出了 `EOS`，随即将其移出批次并回收占用的 KV 块，同时从等待队列拉入新请求补齐空槽。沿用上例：第 2 步后 $R_1, R_3$ 退出、$R_5, R_6$ 在第 3 步立即补位；第 3 步后 $R_2$ 退出、$R_7$ 在第 4 步补位，批内空转气泡基本消除。
2. **解耦注意力与统一线性层（Selective Batching）**：不同步入场的请求所处阶段和历史长度各不相同（有的刚进入 Prefill，有的已解码到第 500 个 token），无法直接拼成传统二维矩形张量做标准 Attention。因此引擎在**线性投影（QKV/O、MLP）与归一化**处将全批待算 token 展平为统一二维矩阵 `[total_tokens, H]` 合并为大矩阵乘以提升算力利用率，而在 **Attention 算子**处按各请求各自的长度与页表（**PagedAttention**，见[第 15 章](generation.md#152-kv-cache-的生成复用与交接)）分别计算并读回各自的历史 KV。

---

### Chunked Prefill

连续批处理消除了批内气泡，但同时暴露出第二类冲突——**Prefill–Decode 调度干扰**。

假设实例上已有 $B_D = 32$ 条活跃请求正在平稳执行 Decode，每步耗时 $15\text{ ms}$（ITL 稳定在 $15\text{ ms}$）。此时新到达一条 $L_{\text{in}} = 4096$ token 的长文档请求，整段 Prefill 在该实例上需耗时 $160\text{ ms}$。在没有分块机制的连续批处理引擎里，调度器面临两难：

- **Prefill 优先（插入整段长 Prefill）**：下一步调度器将这 $4096$ 个 token 整段送入 GPU，单次前向步耗时拉长至 $160\text{ ms}$。正在解码的 $32$ 条老请求全部被迫冻结等待，共同经历一次 **$160\text{ ms}$ 的 ITL 尖峰**（生成停顿，Generation Stall）。
- **Decode 优先（推迟新 Prefill）**：保住了老请求的 ITL，但新请求迟迟无法入场，排队时间迅速累积，**TTFT 违约**。

[![图 16.4　三种实例内调度的时间线演进：固定组批产生严重槽位气泡与跨批排队；连续批处理消除气泡但整段长 Prefill 引发百毫秒级 ITL 卡顿；分块预填充把长 Prefill 切块搭车 Decode，将单步耗时锁在预算上限内。](../figures/inf-scheduling-evolution.svg)](../figures/inf-scheduling-evolution.svg)

要同时避免老请求卡顿与新请求长排队，可利用注意力机制与硬件执行的两项基本性质：

1. **数学可切分性（因果掩码性质）**：由于因果注意力只允许位置 $t$ 访问 $\le t$ 的历史 KV，一条 $L_{\text{in}} = 4096$ token 的长 Prompt 完全可以沿序列维切成若干连续块分步送入模型。第 $m$ 块只需读取前 $m-1$ 块已写入 KV Cache 的历史键值以及本块自身，全部块算完后生成的 KV Cache 与末位置 logits，在数学上与整段一次性 Prefill **完全等价**。
2. **硬件 Roofline 互补性（算力搭车 / Piggybacking）**：承接前文算出的临界批大小 $B_{\text{crit}} \approx 295$，纯 Decode 步（$B_D = 32$ 仅 32 个 token）仍深处访存受限区，读一次权重花的时间里 Tensor Core 大量空闲。**Sarathi-Serve** 的核心洞见在于利用这一算力富余，将**分块预填充**（Chunked Prefill）与活跃 Decode 拼入同一个混合批次（Stall-Free Hybrid Batching）：设每步总 token 预算为 $N_{\text{budget}}$（对应引擎参数 `max_num_batched_tokens`），在扣除活跃 Decode 所占的 $B_D$ 个 token 后，单步可用于 Prefill 的最大分块宽度为 $C \le N_{\text{budget}} - B_D$。权重只从 HBM 读一次，同时完成 $B_D$ 个 Decode token 与 $C$ 个 Prefill token 的线性投影，既不打断 Decode，又把空转算力转化为 Prefill 吞吐。[Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)

记每步分配给该请求的 Prefill 分块大小为 $C$，则完成整条 Prompt 所需的分块步数 $k$ 与零排队 TTFT 分别为：

$$k = \left\lceil \frac{L_{\text{in}}}{C} \right\rceil, \qquad \text{TTFT}_{\text{chunk}} = \sum_{m=1}^{k} t_{\text{step}}^{(m)} \approx k \cdot \bar{t}_{\text{step}},$$

其中 $t_{\text{step}}^{(m)}$ 为包含第 $m$ 个分块的第 $m$ 次混合迭代步耗时。沿用上例（$B_D = 32$ 条活跃 Decode 纯解码步长 $15\text{ ms}$；新来 1 条 $L_{\text{in}} = 4096$ token 请求整段 Prefill 需 $160\text{ ms}$），对比四种分块粒度下 **TTFT、活跃请求 ITL 与前缀 KV 重复读取量**的真实取舍：

| 策略（每步 Prefill 分块 $C$） | 分块步数 $k$ | 混合单步耗时（活跃请求 ITL） | 新请求零排队 TTFT | 前缀 KV 跨步重复读倍数 $(k+1)/2$ | 核心得失 |
| --- | ---: | ---: | ---: | ---: | --- |
| 整段 Prefill（$C = 4096$） | $1$ | **$160\text{ ms}$**（尖峰卡顿） | **$160\text{ ms}$** | $1.0\times$ | TTFT 最短，但老请求遭遇 10× ITL 尖峰 |
| 大分块（$C = 1024$） | $4$ | $48\text{ ms}$ | $192\text{ ms}$ | $2.5\times$ | 削平百毫秒尖峰，单步仍偏高 |
| 均衡分块（$C = 512$） | $8$ | **$30\text{ ms}$** | $240\text{ ms}$ | $4.5\times$ | ITL 压进流畅区间，权重搭车收益高 |
| 过小分块（$C = 256$） | $16$ | $22\text{ ms}$ | **$352\text{ ms}$** | **$8.5\times$** | TTFT 恶化超一倍，且重复读 KV 拖低吞吐 |

表中「前缀 KV 跨步重复读倍数」常在粗略估算时被忽略，却是决定分块下限的关键物理项：当一条长为 $L_{\text{in}}$ 的 Prompt 被均分为 $k$ 个长为 $C = L_{\text{in}}/k$ 的分块时，第 $m$ 步单独启动 Attention 内核，必须从 HBM 重新读取前 $m-1$ 块的全部历史 KV 以及本块自身（共 $m C = \frac{m}{k} L_{\text{in}}$ 个位置）。累加 $m = 1 \dots k$，跨步累计逻辑 KV 读取总长与总字节量为：

$$L_{\text{KV,read}} = \sum_{m=1}^{k} \frac{m}{k} L_{\text{in}} = \frac{k(k+1)}{2k} L_{\text{in}} = \frac{k + 1}{2} L_{\text{in}}, \qquad B_{\text{KV,read}} = \frac{k + 1}{2} L_{\text{in}} \cdot b_{\text{tok}},$$

其中 $b_{\text{tok}}$ 为单个 token 在全部层上的 KV 字节数（见 §16.2 精确展开式）。相比整段 Prefill（$k=1$），分成 $k = 16$ 块会让该请求在 Prefill 阶段因跨步重启内核而产生的历史 KV 访存放大 **$8.5\times$**。对 32K–128K 超长上下文而言，过小的分块不仅显著拉长 TTFT，还会使 Attention 落入 HBM 带宽瓶颈、拉低全局吞吐。

[![图 16.5　Chunked Prefill 的前缀 KV 跨步重读示意（4096 token 均分为 4 块）。4 步逐步访问历史 KV 累计 1+2+3+4 = 10 块，对照整段一次算完的 4 块得到 2.5× 逻辑访问量。](../figures/inf-chunked-kv-reread.svg)](../figures/inf-chunked-kv-reread.svg)

此外还需看清分块预填充的**能力边界**：如果线上流量持续涌入大量长 Prompt，几乎每一个混合步都会被填满 Prefill 分块，活跃 Decode 的每步耗时虽不会出现 $160\text{ ms}$ 的尖峰，却会从 $15\text{ ms}$ **长期抬升至 $30\text{ ms}$**（稳态 TPOT 翻倍）。这种无法在单池内完全解耦的耦合代价，正是 §16.3 引入 P/D 分离部署的根本动因。

---

### 预算、准入与抢占

把连续批处理与分块预填充落到真实的推理引擎（如 vLLM V1、SGLang）里，调度器在**每一个迭代步**都要同时守住两道物理红线：

1. **计算步预算（$N_{\text{budget}}$ 与 $N_{\text{seqs}}$）**：每步送入 GPU 的总 token 数（全部活跃 Decode token $B_D$ 加上本步切出的 Prefill 分块 token 之和）不得超过 `max_num_batched_tokens`（即 $B_D + \sum C_j \le N_{\text{budget}}$），以此把单步耗时（ITL 上界）与前向激活临时显存锁在可控范围内；并发活跃请求数不超过 `max_num_seqs`（即 $B_D \le N_{\text{seqs}}$）。
2. **KV 显存池容量（$M_{\text{KV}}$ 与物理页块上限 $N_{\text{blocks}}$）**：单卡总显存 $M_{\text{GPU}}$ 乘以显存利用率上限 $u_{\text{mem}}$（`gpu_memory_utilization`），扣除单卡模型权重 $M_{\text{weight}}$、前向激活工作区与 **CUDA Graph**（预捕获静态算子图以降低小批量 CPU 发射开销的显存占位）合计 $M_{\text{act+graph}}$，剩余显存即预切为定长物理 KV 页块（每块存 $S_{\text{blk}}$ 个 token，如 $16$ tokens）：

$$M_{\text{KV,gpu}} = u_{\text{mem}} \cdot M_{\text{GPU}} - M_{\text{weight,gpu}} - M_{\text{act+graph}}, \qquad N_{\text{blocks}} = \left\lfloor \frac{M_{\text{KV,gpu}}}{S_{\text{blk}} \cdot b_{\text{tok,gpu}}} \right\rfloor,$$

其中 $b_{\text{tok,gpu}}$ 为单张卡上每个 token 占用的 KV 字节数；在常规张量并行度不超过模型 KV 头数（$\text{TP} \le h_{kv}$）时，等于全实例单 token 字节数除以 $\text{TP}$。

这里体现了推理调度与传统批处理的核心差异：**一条请求通过准入检查进入 Running 队列时，系统只知道它的 Prompt 长度，并不知道它最终会生成多少输出 token。** 对当前已累计长度（含已生成部分）为 $L_i$ 的活跃请求 $i$，其占用页块数为 $\lceil L_i / S_{\text{blk}} \rceil$；每当 $L_i$ 恰好写满末尾页块（即 $L_i \bmod S_{\text{blk}} = 0$）且下一步继续追加 1 个 token 时，就需要向空闲页块池申请 1 个新页块。记当前空闲页块数为 $N_{\text{free}}$，本步 Running 队列总计新增块需求为：

$$\Delta N_{\text{need}} = \sum_{i \in \mathcal{R}} \mathbb{I}\!\big[L_i \bmod S_{\text{blk}} = 0\big].$$

一旦出现 **$\Delta N_{\text{need}} > N_{\text{free}}$**，即发生**显存水位耗尽**。以一个具体数字追踪缺块与抢占全过程：设实例 KV 池共有 $N_{\text{blocks}} = 1{,}000$ 个物理页块（$S_{\text{blk}} = 16$ tokens，总容积 $16{,}000$ tokens）。当前 $10$ 条活跃 Decode 请求合计占用了 $995$ 块（$N_{\text{free}} = 5$）。进入下一步前，其中恰好有 $7$ 条跨入新页块，即 $\Delta N_{\text{need}} = 7 > N_{\text{free}} = 5$。

[![图 16.6　单步调度的双红线与 KV 页块不足时的抢占流程。计算 token 预算仍有富余时，10 条 Decode 中 7 条同步跨块超过仅剩的 5 个空闲页块，触发 LIFO 驱逐末尾请求退回等待重算，并约束 Waiting 队列的显存准入。](../figures/inf-kv-admission-preemption.svg)](../figures/inf-kv-admission-preemption.svg)

如果不做干预，全批请求都会因无法分配新块而阻塞。在单步调度循环中，调度器按序为活跃请求逐条分配新块：前 $5$ 条跨块请求耗尽空闲池后，第 $6$ 条遇到 `free_blocks == 0` 时即触发**抢占（Preemption）**：

```python
# 伪代码：带 Token 预算、Chunked Prefill 与抢占的单步调度循环
def schedule_step(running, waiting, kv_pool,
                  token_budget, max_seqs):
    batch_tokens = 0
    scheduled = []

    # 1. 优先保障 Running 中的活跃 Decode（维持 ITL 稳定）
    for req in list(running):
        if batch_tokens + 1 > token_budget:
            break
        # 需新 KV 页块但空闲池不足时，按 LIFO 驱逐末尾请求
        while req.needs_new_block() and kv_pool.free_blocks == 0:
            victim = running.pop()
            kv_pool.free(victim.kv_blocks)
            # 将已生成 token 拼回 prompt，退回 waiting 队首
            victim.reset_to_recompute()
            waiting.appendleft(victim)
            if victim is req:
                break
        if req in running:
            kv_pool.allocate_if_needed(req)
            scheduled.append((req, 1))
            batch_tokens += 1

    # 2. 用剩余预算接纳 Waiting 中的新请求或被抢占请求分块
    while (waiting and len(running) < max_seqs
           and batch_tokens < token_budget):
        req = waiting[0]
        chunk = min(req.remaining_prefill_tokens(),
                    token_budget - batch_tokens)
        need_blocks = req.blocks_needed_for(chunk)
        if kv_pool.free_blocks < need_blocks:
            break  # 显存不足，暂缓准入，留待后续步
        kv_pool.allocate(req, need_blocks)
        scheduled.append((req, chunk))
        batch_tokens += chunk
        if req.prefill_done_after(chunk):
            running.append(waiting.popleft())
    return scheduled
```

被选中的受害请求（通常采用**后进先出，Last-In, First-Out / LIFO** 策略，即优先牺牲最晚入队、已投入解码成本最少的那条请求），设其原始输入长 $L_{\text{in}}$、已生成 $L_{\text{gen}}$ 个 token（总计 $L_{\text{cur}} = L_{\text{in}} + L_{\text{gen}}$），其历史 KV 释放后有两种恢复路径，对应不同的耗时账本：

- **KV 重算（Recomputation）开销**：将已生成 token 拼回原 Prompt 重新走 Prefill；若前缀缓存保留了其中 $L_{\text{hit}}$ 个 token，则仅重算剩余部分：$T_{\text{recomp}} \approx T_{\text{prefill}}(L_{\text{cur}} - L_{\text{hit}})$。
- **KV 换出（Swapping）开销**：经 PCIe 将受害请求的全部 KV 页块写至主机内存，显存充裕后再读回 GPU，往返传输耗时约为：
  $$T_{\text{swap}} \approx \frac{2 \cdot L_{\text{cur}} \cdot b_{\text{tok,gpu}}}{\text{BW}_{\text{PCIe,eff}}} + \alpha_{\text{swap}}.$$
  例如单卡上某受害请求占 $200\text{ MiB} \approx 209.7\text{ MB}$ 的 KV，在 $\text{BW}_{\text{PCIe,eff}} = 25\text{ GB/s}$ 下仅纯往返数据搬运就需 $2 \times 209.7 / 25{,}000 \approx \mathbf{16.8\text{ ms}}$（尚未计入同步与主机内存管理开销）。

| 恢复机制 | 原理与动作 | 代价与适用边界 | 框架实现演进 |
| --- | --- | --- | --- |
| **KV 重算（Recomputation）** | 直接丢弃受害请求的 KV 页块；将其已生成的输出 token 拼回原始 Prompt，等显存腾出后重新走一次 Prefill 恢复 KV | 消耗额外 Prefill 算力；受害请求在被抢占期间暂停吐字，触发极高的 **ITL 尖峰** 与 E2EL 拉长，但能无缝复用前缀缓存且零 PCIe 拷贝复杂度 | **vLLM V1 默认且标准化的抢占路径**（因 V1 默认启用 Chunked Prefill，重算可拆块平滑消化，开销低于换页同步）[vLLM 调优](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption) |
| **KV 换出（Swapping）** | 通过 PCIe 将受害请求的 KV 页块经**直接内存访问**（DMA）拷贝至主机内存（CPU DRAM），空闲后再拷贝回 GPU 显存 | 省去重算算力，但受限于 PCIe 有效带宽（如前算 $200\text{ MiB}$ 在 $25\text{ GB/s}$ 下纯往返约 $16.8\text{ ms}$），占用大量主机内存与异步管理开销 | 早期 vLLM V0 支持作为可选模式；**vLLM V1 标准调度已弃用常规抢占换页** |

:::flow 线上排查：发现 num_preemptions 持续上升时的四步治理
确认抢占信号｜监控引擎指标 `num_preemptions`（或日志中 `Sequence group ... is preempted by Recomputation`）；只要非零就意味着正在用重算算力换显存，P95 ITL 与有效吞吐会同步恶化 > 扩大 KV 显存水位｜在不触发**显存溢出**（Out of Memory，OOM）的前提下适度提高 `gpu_memory_utilization`（如 0.90 → 0.93），或启用 FP8 KV Cache 将每 token 显存减半 > 收紧并发准入｜调低 `max_num_seqs` 或适当收紧 `max_num_batched_tokens`，宁可让超量请求在队外多排几十毫秒（可控 TTFT），也避免放行后引发在途请求反复被抢占与重算 > 架构级扩容｜开启**前缀缓存**（Prefix Caching）压缩重复系统提示占用，或增大 TP / 增加副本数由 §16.2 的路由层分流显存负荷
:::

---

## 16.2 多实例路由

§16.1 的调度优化能让同一个实例处理更多请求。当请求再多、单个实例已经无法维持延迟目标时，可以把同一模型部署为 $R$ 个独立接单的实例（数据并行副本，DP Replicas）。**请求路由器**（Request Router / Gateway）在服务入口为每条新请求挑一个副本。

### 轮询与负载感知路由

在传统无状态微服务（如 Web API）中，单次请求的计算耗时方差较小，**轮询**（Round-Robin）或**最短队列**（Least-In-Flight / 最少活跃请求数）足以均衡集群负载。但在大模型推理中，这两项策略经常同时导致高尾延迟与高抢占率：

1. **轮询均分请求数，却无法均分工作量**：一条 $16{,}384$-token 的长文档总结请求与一条 $64$-token 的简短闲聊，Prefill 计算量相差 **$256$ 倍**；一条生成 $2{,}000$ token 的复杂推理请求与一条生成 $20$ token 的分类回复，KV 显存占用与解码耗时相差 **$100$ 倍**。轮询将多条长请求分配到同一副本时，该副本很快出现队列积压与频繁抢占，而相邻副本的 GPU 却处于半闲置状态。
2. **仅看「活跃请求数」的最短队列仍无法反映真实负载**：假设副本 A 上有 $4$ 条待处理 $8{,}192$-token Prompt 的请求（合计 $32\text{K}$ 待算 Prefill tokens），副本 B 上有 $12$ 条每条上下文仅 $300$ token 的短 Decode 请求。按「活跃请求数」选最小，路由器会把新请求继续分配给只有 4 条请求的 A——结果新请求在 A 后面遭遇严重排队，而 B 的计算与显存余量反而更充足。

因此，即便尚未引入前缀缓存，面向 LLM 的**负载感知路由**（Load-Aware Routing）也必须同时追踪两个异构状态量：

- **待处理 Prefill Token 数**（含排队及分块未完成部分）：直接决定新请求进入该副本后的排队等待时长（影响 **TTFT**）。
- **活跃 Decode 负荷与 KV 显存占用**（活跃 Decode 请求数及其已占/预计占用的 KV 页块数）：直接决定该副本的单步解码时间与抢占风险（影响 **TPOT / ITL**）。

---

### 缓存感知路由

真实生产流量（多轮对话、带长 System Prompt 与工具定义的 Agent、公共知识库**检索增强生成 / RAG**）往往具有极高的**前缀重合度**。[第 15 章](generation.md#152-kv-cache-的生成复用与交接)已经说明：只要从序列开头连续匹配相同的 token 前缀（且模型权重、低秩微调适配器 LoRA adapter、位置编码、KV 精度/布局及租户隔离策略全部一致），副本就可以直接复用显存中已算好的 KV 块，跳过对应的 Prefill 计算。

然而，如果路由器仅按最短队列把共享同一段 8K 系统提示的请求均匀分散到 $R = 8$ 个副本上，不仅每个副本都要在 HBM 中重复缓存一份相同的 8K KV（总显存占用扩大 $8\times$），在多轮对话或长文档连续追问场景下，前缀命中率也会降至 $1 / R$。

为了在复用前缀缓存的同时避免热点副本过载，路由器需要升级为**缓存感知路由**（KV Cache-Aware Routing）：不再把缓存命中当作绝对的亲和绑定，而是将排队等待、未命中重算与 KV 搬运统一折算为预计 TTFT，再择优分发。

设一条新请求的 Prompt 切分为 $N_{\text{blk}}$ 个定长 KV 块，副本 $r$ 上从开头连续命中的块数为 $H_r \in [0, N_{\text{blk}}]$。针对这条请求，路由决策最多存在三条候选路径，它们的预计 TTFT 分别写作：

- **路径 ①（送往有命中的热点副本 $r$ 就地复用）**：
  $$\widehat{\text{TTFT}}_r^{\text{local}} = W_{\text{queue}, r} + T_{\text{prefill}}\big(N_{\text{blk}} - H_r\big).$$
- **路径 ②（送往空闲冷副本 $r'$ 全量重算）**：
  $$\widehat{\text{TTFT}}_{r'}^{\text{recompute}} = W_{\text{queue}, r'} + T_{\text{prefill}}\big(N_{\text{blk}}\big).$$
- **路径 ③（送往空闲冷副本 $r'$，并跨副本/分层存储拉取远端已缓存的 $H_{\text{remote}}$ 块 KV，再本地补算剩余未命中块）**：
  $$\widehat{\text{TTFT}}_{r'}^{\text{fetch}} = W_{\text{queue}, r'} + T_{\text{lookup+xfer+load}}\big(H_{\text{remote}}\big) + T_{\text{prefill}}\big(N_{\text{blk}} - H_{\text{remote}}\big).$$

记命中 $H$ 块可省下的 Prefill 计算时间为 $\Delta T_{\text{saved}}(H) = T_{\text{prefill}}(N_{\text{blk}}) - T_{\text{prefill}}(N_{\text{blk}} - H)$。由上述三式立刻得出三条**路由切换的临界判据**：

1. **热副本就地复用 ① 优于冷副本全量重算 ②** 当且仅当热副本多出的排队时间小于缓存省下的重算时间：
   $$W_{\text{queue}, r} - W_{\text{queue}, r'} < \Delta T_{\text{saved}}(H_r).$$
2. **冷副本跨网拉取 KV ③ 优于冷副本全量重算 ②** 当且仅当端到端搬运总耗时低于省下的重算时间：
   $$T_{\text{lookup+xfer+load}}(H_{\text{remote}}) < \Delta T_{\text{saved}}(H_{\text{remote}}).$$
3. **当远端可拉取块数与热副本命中数相同（$H_{\text{remote}} = H_r$）时，③ 优于 ①** 当且仅当：
   $$W_{\text{queue}, r'} + T_{\text{lookup+xfer+load}}(H_{\text{remote}}) < W_{\text{queue}, r}.$$

#### TTFT 三路比价

固定一台贯穿本节与 §16.3 的参照机器：**Llama-3 70B 规格（BF16，$N_{\text{layer}} = 80$ 层，分组查询注意力 GQA $h_{kv} = 8$ 个 KV 头，单头 K/V 维度 $d_k = d_v = 128$，单元素字节数 $b_{\text{kv}} = 2\text{ B}$）部署在 4×H100 SXM（`TP=4`）** 上作为单个副本。承接[第 15 章逻辑 KV 公式](generation.md#一条请求如何生成并使用-kv)，全层单 token 的逻辑 KV 体积通用表达式与本机数值分别为：

$$b_{\text{tok}} = N_{\text{layer}} \cdot h_{kv} \cdot (d_k + d_v) \cdot b_{\text{kv}} = 80 \times 8 \times (128 + 128) \times 2\text{ B} = 327{,}680\text{ B} = \mathbf{320\text{ KiB/token}}.$$

> **容量与带宽单位约定**：本章沿用系统工程通用口径——显存与张量容量用**二进制单位**（$1\text{ KiB} = 1024\text{ B}$，$1\text{ MiB} = 1024^2\text{ B}$，$1\text{ GiB} = 1024^3\text{ B}$），网络与显存带宽速率用**十进制单位**（$1\text{ GB/s} = 10^9\text{ B/s}$，$1\text{ TB/s} = 10^{12}\text{ B/s}$）；计算传输耗时时先将二进制体积换算为十进制字节（例如 $960\text{ MiB} = 960 \times 1024^2\text{ B} \approx 1.007\text{ GB}$）。

现有一条 $L_{\text{in}} = 4096$ token 的请求到达（按每块 $S_{\text{blk}} = 64$ token 切分为 $N_{\text{blk}} = 64$ 块），其中前 $3072$ token（$48$ 块，KV 体积 $3072 \times 320\text{ KiB} = 960\text{ MiB} \approx 1.007\text{ GB}$）是共享文档前缀，已驻留在副本 A 显存中；副本 B 命中 $0$ 块。该 `TP=4` 副本全量计算 $4096$ token 的 Prefill 需 $250\text{ ms}$，仅补算未命中的 $16$ 块（$1024$ token）约需 $62.5\text{ ms}$（故 $\Delta T_{\text{saved}}(48) = 250 - 62.5 = 187.5\text{ ms}$）。此时副本 A 因热点堆积排队 $W_A = 140\text{ ms}$，副本 B 较为清闲、排队 $W_B = 10\text{ ms}$；若从副本 A 跨网拉取这 $1.007\text{ GB}$ 前缀，在 4 路 RDMA $120\text{ GB/s}$ 下纯传输耗时约 $8.4\text{ ms}$，叠加索引检索、握手与目标端装载约 $4.6\text{ ms}$ 后合计 $13.0\text{ ms}$（单链路有效 $32\text{ GB/s}$ 下纯传输约 $31.5\text{ ms}$，叠加同类控制面与装载开销约 $5.5\text{ ms}$ 后合计 $37.0\text{ ms}$）：

[![图 16.7　缓存感知路由架构与三路 TTFT 比价。路由器结合全局前缀索引树与本地乐观负载表，实时比较热点就地命中、冷副本全量重算与冷副本跨网拉取 KV 的端到端耗时。](../figures/inf-kv-routing.svg)](../figures/inf-kv-routing.svg)

将数值代入前述三条判据，逐项核对三条路径的 TTFT 总账：

| 候选路径 | 排队 | KV 搬运 | 未命中重算 | 预计 TTFT | 胜出与临界判据 |
| --- | ---: | ---: | ---: | ---: | --- |
| **① 热副本 A 就地复用** | $140.0\text{ ms}$ | $0\text{ ms}$ | $62.5\text{ ms}$ | $202.5\text{ ms}$ | 临界值 $W_A = \mathbf{197.5\text{ ms}}$，超过即输给 ② |
| **② 冷副本 B 全量重算** | $10.0\text{ ms}$ | $0\text{ ms}$ | $250.0\text{ ms}$ | $260.0\text{ ms}$ | 零跨机依赖，热副本排队失控时的保底路径 |
| **③ B 拉取 A 的 KV**（4 路 RDMA $120\text{ GB/s}$） | $10.0\text{ ms}$ | $13.0\text{ ms}$ | $62.5\text{ ms}$ | **$85.5\text{ ms}$** | $13.0 < 187.5$ 且 $10+13 < 140$，三路最优 |
| **③' 同上，单链路**（有效 $32\text{ GB/s}$） | $10.0\text{ ms}$ | $37.0\text{ ms}$ | $62.5\text{ ms}$ | $109.5\text{ ms}$ | 若拥塞使总搬运 $> 187.5\text{ ms}$ 则不如本地重算 |

这个算例清晰揭示了两条工程规律：第一，**前缀命中不能写成无条件粘性路由**，只要热点副本的排队增量超过 $\Delta T_{\text{saved}}(H_r)$，送往冷副本重算反而更快；第二，**跨实例或分级存储的 KV 搬运是否有净收益，取决于端到端搬运耗时与省下的重算时间之差**——只有当「全局索引检索 + 网络/PCIe 传输 + 目标端分片装载 + 传输排队」的总耗时严格低于 $\Delta T_{\text{saved}}$ 时，搬运才划算，否则还会额外占用源副本的网卡与 HBM 带宽。

#### Dynamo 路由代价函数

上面的教学式只算了 TTFT；真实生产集群中，把一条长输出请求送进一个虽然命中了前缀、但活跃 Decode 显存已达 95% 的副本，很快会触发 §16.1 的抢占重算，抬高整机 TPOT。因此，以 **NVIDIA Dynamo KV-Aware Router** 为代表的现代分布式路由器，会将 Prefill 未命中计算与 Decode 显存/并发负荷放进同一套综合代价函数中打分：[Dynamo 路由概念](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts)

$$\text{cost}_r = w_{\text{prefill}} \cdot \underbrace{\big(Q_{\text{prefill}, r} + N_{\text{blk}} - c_{\text{hit}} H_r\big)}_{\text{adjusted\_prefill\_blocks}_r} + \underbrace{\big(Q_{\text{decode}, r} + \hat{N}_{\text{req}}\big)}_{\text{potential\_decode\_blocks}_r} + \text{active\_request\_blocks}_r.$$

- **`adjusted_prefill_blocks`**（Prefill 项）：由副本 $r$ 当前在途/待算的 Prefill 块数 $Q_{\text{prefill}, r}$ 加上本请求未命中的 Prefill 块数构成——其中已命中部分 $H_r$ 按对应存储层级的抵扣系数 $c_{\text{hit}} \in [0, 1]$ 扣减（overlap credit；显存直命中时 $c_{\text{hit}}$ 接近 $1$，分层存储恢复时按搬运折扣下调）。权重 $w_{\text{prefill}}$ 用来调节「保 TTFT（看重 Prefill 命中与排队）」与「保 TPOT（看重 Decode 显存平衡）」之间的优先级。
- **`potential_decode_blocks`**（Decode 显存项）：由副本 $r$ 当前活跃 Decode 已占及预计占用的 KV 块数 $Q_{\text{decode}, r}$ 加上本请求预估带来的 KV 块增量 $\hat{N}_{\text{req}}$ 构成，防止高命中副本因 KV 显存超载而触发抢占。
- **`active_request_blocks`**（可选活跃请求惩罚项）：按当前活跃请求数附加的等效块开销，用来平衡与 batch size 相关的步级调度和内核启动成本。

路由器之所以能知道集群里哪台副本有哪些前缀块，依靠的是**事件驱动的全局 KV 索引（Global KV Indexer）**：各副本在分配新前缀块或驱逐旧前缀块时，异步发布轻量 KV 生命周期事件（如经轻量级分布式消息中间件 NATS 同步），路由器在本地维护一棵**前缀树（Radix Tree，按公共 token 前缀压缩分叉的树形索引）**，即可在微秒级完成各副本的连续命中块数查询。

---

### 线上多实例常见问题

缓存感知路由上线后，线上最常遭遇的不是“命中率太低”，而是三类与**状态同步延迟**和**流量偏斜**相关的动态失稳：

1. **热点前缀累积（Hot Prefix Accumulation）**：业务中 80% 的请求共享同一份 10K 系统提示时，第一条请求在副本 A 建立缓存后，后续请求在打分时都会因 A 的高命中抵扣持续涌向 A。除了在代价函数中提高排队与 Decode 显存项权重外，生产系统还会配合**热点信用衰减**（Hotspot Credit Decay）或主动将超高频前缀**多副本复制**（Prefix Replication）到 2–4 个副本上，用有限的显存冗余换取多副本并发吞吐。
2. **周期性遥测滞后引发的「惊群效应」（Thundering Herd）**：如果路由器只依赖各副本每 $50\text{–}100\text{ ms}$ 上报一次的队列长度快照，当一波 $20$ 条共享同一前缀的突发请求在 $5\text{ ms}$ 内连续抵达网关时，路由器读到的始终是「副本 A 排队为 0」的同一份陈旧快照，于是将 $20$ 条请求全部派发至 A，迅速造成单点过载。
   - **工程解法：本地乐观记账（Optimistic In-Flight Accounting）+ 异步校偏**。路由器每次将请求 $i$ 派发至副本 $r$ 的瞬间，不等副本回报，立刻在本地状态表中累加估计负荷：
     $$\hat{Q}_{\text{prefill}, r} \leftarrow \hat{Q}_{\text{prefill}, r} + (N_{\text{blk}, i} - H_{r, i}), \qquad \hat{Q}_{\text{decode}, r} \leftarrow \hat{Q}_{\text{decode}, r} + \hat{N}_{\text{req}, i}.$$
     待收到该请求的首 token 回执时扣除其 Prefill 记账、收到 `EOS` 或定时遥测心跳时消账并校准真实值。这样即使 $20$ 条请求在 $5\text{ ms}$ 内连续到达，第 1 条记账后第 2 条就能立刻看到 A 的负荷上升，将流量平滑摊开。

   [![图 16.8　突发流量下的状态同步对照：仅靠周期性遥测快照会把 5 ms 内抵达的 20 条同前缀请求全部派往热点副本 A；启用本地乐观记账后，路由器派发即更新本地估计负荷并按首 token 与 EOS 回执校准，将流量平滑分摊。](../figures/inf-optimistic-accounting.svg)](../figures/inf-optimistic-accounting.svg)
3. **驱逐事件滞后导致的「假命中」（Stale Cache Hit）**：当高负载副本按**最近最少使用策略**（Least Recently Used，LRU）陆续淘汰了某些前缀块，而驱逐事件尚未到达路由器时，路由器仍会误以为该副本保有热缓存而持续导流，导致新请求既排了长队又被迫全量重算。除了压缩事件发布延迟外，路由器也应对副本的预测命中率与实际回执命中率做滑动偏差监控，发现持续假命中时自动降权或触发索引刷新。

---

## 16.3 P/D 分离部署

§16.1 与 §16.2 的所有优化，仍然建立在一个共同前提上：**每一个推理副本既跑 Prefill，又跑 Decode（同部署 / Colocated）**。但 §16.1 末尾已经指出一个无法在单池内完全消解的结构性矛盾：Prefill 是算力密集型、追求高计算密度与低 TTFT；Decode 是显存带宽密集型、追求大并发批大小与稳定的低 TPOT/ITL。当长输入流量持续涌入、且业务同时给出严格的 TTFT 与 TPOT 双目标 SLO 时，即便开启 Chunked Prefill，两阶段仍会在同一组 GPU 上相互制约。

**DistServe** 由此提出了**P/D 分离部署**（Prefill/Decode Disaggregation）：把集群划分为物理隔离的 **Prefill 实例池**（P 池）与 **Decode 实例池**（D 池），各自分配独立的 GPU 与并行策略，在两阶段之间经高速网络交接 KV Cache。[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

### 同部署与 P/D 分离

在进入容量核算之前，从调度干扰、并行拓扑、KV 交接开销与队列形态四个维度，对照分块同部署与 P/D 分离部署的差异：

| 对比维度 | 分块同部署（含 Chunked Prefill） | P/D 分离部署（Disaggregated） |
| --- | --- | --- |
| **P→D 调度干扰** | **显著削弱但未根除**：无百毫秒尖峰，但持续混批会把稳态步长整体抬升，并带来 $(k+1)/2$ 倍前缀 KV 重读 | **彻底消除**：P 池与 D 池物理隔离，D 池只跑纯 Decode，ITL/TPOT 更平稳 |
| **并行方式自由度** | 耦合：P/D 被迫共用同一套 TP/PP/EP | **解耦**：P 端可按 TTFT 选最优并行度，D 端可按大 Batch 与 KV 容量独立选并行度（MoE 架构下收益尤大） |
| **KV 交接开销** | 零跨实例传输（KV 原地驻留） | **新增核心成本**：每条请求须将未命中 KV 从 P 池搬运至 D 池，消耗网络带宽与交接延迟 |
| **队列与池化弹性** | 单一共享池，无静态配比碎片，流量输入/输出比漂移时自动弹性分摊 | **双端独立排队 + 离散配比风险**：P 池与 D 池各自排队，小规模集群或流量长短比突变时易出现「一端排队积压、另一端闲置」 |

[![图 16.9　相同 16-GPU 预算下的分块同部署与 P/D 分离部署对比。同部署零跨机 KV 传输且无资源池碎片，但步长与并行拓扑受耦合制约；P/D 分离彻底切断干扰，同时引入 KV 交接通道与双端独立队列。](../figures/inf-pd-disagg.svg)](../figures/inf-pd-disagg.svg)

---

### KV 交接账本

P/D 分离能否带来净收益，首先取决于 KV 交接本身是否会成为新的性能瓶颈。估算单条请求的 KV 交接耗时，不能仅按「理论字节数 ÷ 网卡标称速率」粗算，需要依次核对以下四项：

#### 实际传输字节

沿用 §16.2 的单 token 逻辑 KV 字节公式 $b_{\text{tok}} = N_{\text{layer}} \cdot h_{kv} \cdot (d_k + d_v) \cdot b_{\text{kv}}$，每条请求需从 P 传往 D 的逻辑字节数为 $B_{\text{KV,logic}} = L_{\text{xfer}} \cdot b_{\text{tok}}$。但实际走线的物理载荷 $B_{\text{KV,actual}}$ 还须叠加页块对齐、缩放元数据与跨网复制修正：

$$B_{\text{KV,actual}} = \kappa_{\text{rep}} \cdot \left(\left\lceil \frac{L_{\text{xfer}}}{S_{\text{blk}}} \right\rceil S_{\text{blk}}\right) \cdot b_{\text{tok}} + B_{\text{meta}}, \qquad \kappa_{\text{rep}} = \left\lceil \frac{\text{TP}_D}{h_{kv}} \right\rceil\;\text{（未做目标节点内二级广播时）}.$$

逐项核对四个修正项的工程含义：

- **前缀命中扣减**：$L_{\text{xfer}}$ 只计入**未被 D 端前缀缓存命中**的新增 token 数，而非整条 Prompt 长度。
- **页块取整与量化元数据**：按页块（如 $S_{\text{blk}} = 16$ 或 $64$ tokens）对齐搬运时，发送长度向上取整至整块；若采用 FP8 KV Cache，$b_{\text{kv}}$ 从 $2\text{ B}$ 降至 $1\text{ B}$，总载荷减半，并附加量化缩放因子（scale）元数据 $B_{\text{meta}}$。
- **模型架构压缩（MLA）**：采用 **MLA**（Multi-Head Latent Attention，多头潜在注意力，如 DeepSeek 系列）的模型只需交接低秩压缩后的联合潜向量（维度 $d_c$）及解耦位置键向量（维度 $d_R$），其单 token 逻辑 KV 字节改写为：
  $$b_{\text{tok}}^{\text{MLA}} = N_{\text{layer}} \cdot (d_c + d_R) \cdot b_{\text{kv}}.$$
  以 61 层、$d_c = 512$、$d_R = 64$、BF16（$b_{\text{kv}} = 2\text{ B}$）为例，$b_{\text{tok}}^{\text{MLA}} = 61 \times 576 \times 2\text{ B} \approx \mathbf{68.6\text{ KiB/token}}$（FP8 下仅 $\mathbf{34.3\text{ KiB/token}}$），较同体量标准 GQA 压缩数倍至一个数量级（见[第 4 章 MLA 架构](attention-variants.md)）。
- **GQA 复制放大（$\kappa_{\text{rep}}$）**：当目标 D 实例的张量并行度大于 KV 头数（$\text{TP}_D > h_{kv}$）时，同一份 KV 头必须在多个 D rank 上保存副本；若传输层未先单播到目标节点再经机内 NVLink 广播，跨网发送的物理字节会按 $\kappa_{\text{rep}} = \lceil \text{TP}_D / h_{kv} \rceil$ 成倍放大。

#### 有效带宽与拓扑约束

继续沿用 §16.2 的 **Llama-3 70B BF16**（`TP=4`，$320\text{ KiB/token}$）参照实例，核对一条 $L_{\text{xfer}} = 4096$ token 请求的 KV 交接（总逻辑体积 $4096 \times 320\text{ KiB} = 1{,}280\text{ MiB} = 1.25\text{ GiB} \approx \mathbf{1.342\text{ GB}}$；`TP=4` 对齐映射下每张卡只需负责 $1/4$，即 **$320\text{ MiB} \approx 335.5\text{ MB}$**）：

| 物理互联路径 | 单卡单向有效带宽（实例 4 卡聚合） | 单请求空载纯传输耗时 | 叠加握手/排队后估计 | 相对 800 ms TTFT 占比 |
| --- | ---: | ---: | ---: | ---: |
| **同机 NVLink / NVSwitch**（如 8×H100 内 4P+4D） | $300\text{ GB/s}$（$1{,}200\text{ GB/s}$） | **$1.12\text{ ms}$** | $\sim 2.1\text{ ms}$ | $< 0.3\%$（几乎不可见） |
| **跨机每卡 400 Gbps RDMA**（4 条 Rail 并行直传） | $40\text{ GB/s}$（$160\text{ GB/s}$） | **$8.39\text{ ms}$** | $\sim 10.4\text{ ms}$ | $\sim 1.3\%$（完全可接受） |
| **跨机单条共享 100 Gbps NIC**（无多轨并行） | 共享共 $10\text{ GB/s}$ | **$134.2\text{ ms}$** | $> 150\text{ ms}$ | $> 18\%$（极易成为瓶颈） |

不同物理拓扑的传输延迟相差可达 **两个数量级**。在大规模多机架集群中，如果路由器把机架 1 的 P 实例配给跨**脊交换机（Spine Switch，叶脊数据中心网络的上层汇聚交换机）**甚至跨可用区的 D 实例，拥塞与多跳延迟会显著抵消分离部署的收益。为此，**[NVIDIA Dynamo 拓扑感知 KV 传输](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/topology-aware-kv-transfer)** 提供了显式的拓扑约束机制：

- 各推理工作节点通过运行时配置上报自身所属的物理拓扑域标签（如 NVSwitch 域、机架块、Kubernetes 集群拓扑编排分组 Grove 或可用区）；
- 当路由器为请求选定一个 P 实例后，自动提取该 P 实例的拓扑域元数据并生成路由约束，在下发至 D 池选实例时执行**硬过滤（`required`：严格禁止跨域交接）**或**软偏置（`preferred`：通过可调权重优先选择同域 D 实例）**；同时将 KV 拉取提示（KV fetch hints）也限定在目标工作节点的低延迟本地拓扑域内。

#### 传输排队与逐层流水

上表给出的 $8.39\text{ ms}$ 是**空载直达**时间。一旦多条长请求同时完成 Prefill 并涌向同一对网卡，真实交接耗时还要叠加启动注册开销 $\alpha_{\text{xfer}}$ 与链路排队等待 $W_{\text{link}}$：

$$T_{\text{xfer}} = \alpha_{\text{xfer}} + W_{\text{link}} + \frac{B_{\text{KV,actual}}}{\text{BW}_{\text{eff}}}.$$

工程上普遍采用**逐层异步流水交接**（Layer-wise Pipelined KV Transfer）来隐藏单条请求的传输延迟：P 实例每算完第 $\ell$ 层注意力，就立刻借助 **NIXL**（NVIDIA Inference Xfer Library，面向推理 KV 搬运的高性能点对点传输库）与 **GPUDirect RDMA**（绕过 CPU 主机内存、由网卡直接读写 GPU HBM 的远程直接内存访问技术），异步将该层 KV 推送至目标 D 实例预分配的页块中，与第 $\ell+1$ 层的 GPU 计算重叠。

[![图 16.10　整段算完再传与逐层异步流水交接的时间线对照。当链路快于计算时，前 N-1 层传输完全藏在计算背后、仅暴露末层尾传输；当链路慢于计算时，后层 KV 在网卡持续积压并退化为带宽暴露。](../figures/inf-layerwise-kv-pipeline.svg)](../figures/inf-layerwise-kv-pipeline.svg)

记单层 Prefill 计算时间为 $t_{P,\ell}$，单层 KV 传输时间为 $t_{\text{xfer},\ell} = B_{\text{KV,actual}} / (N_{\text{layer}} \cdot \text{BW}_{\text{eff}})$，则逐层流水后真正暴露在外的交接耗时为：

$$T_{\text{xfer,exposed}} \approx \alpha_{\text{xfer}} + W_{\text{link}} + \begin{cases} t_{\text{xfer},\ell}, & t_{\text{xfer},\ell} \le t_{P,\ell}\;\text{（前 } N_{\text{layer}}-1 \text{ 层完全隐藏）}, \\[4pt] N_{\text{layer}}\,t_{\text{xfer},\ell} - (N_{\text{layer}}-1)\,t_{P,\ell}, & t_{\text{xfer},\ell} > t_{P,\ell}\;\text{（网络传输慢于计算，退化为带宽暴露）}. \end{cases}$$

代入上例（80 层、$250\text{ ms}$ Prefill、$160\text{ GB/s}$ 跨机 4 路 RDMA）：单层计算 $t_{P,\ell} = 250 / 80 = 3.125\text{ ms}$，远大于单层传输 $t_{\text{xfer},\ell} = 8.39 / 80 = 0.105\text{ ms}$，因此前 79 层均可藏在计算背后，仅暴露最后一层的 $0.105\text{ ms}$ 尾传输。需要注意，逐层流水只能隐藏单条请求的传输延迟，并不会减少集群总带宽需求——每秒总交接流量 $\lambda \cdot \bar{B}_{\text{KV,actual}}$ 仍须低于网卡有效带宽，否则链路排队 $W_{\text{link}}$ 会迅速累积并反压上游。

#### 异构分片重排

当 P 实例与 D 实例采用相同 TP 与内存布局时，各 rank 之间是一对一连续显存块直传（`P_rank_i → D_rank_i`）。P/D 分离的另一项优势是**允许 P 与 D 采用异构并行**（例如 P 用 `TP=4`，D 用 `TP=8` 或 `TP=2`，或 P 用 `PP=2, TP=2` 而 D 用 `TP=4`）：

- **P(`TP=4`) → D(`TP=8`)（$h_{kv} = 8$）**：每张 P 卡持有 $2$ 个 KV 头，需分别拆发给 $2$ 张不同的 D 卡（各接收 $1$ 个 KV 头），连接数翻倍、单次 RDMA 报文长度减半；若在发送前张量按 `[token, head, dim]` 交错存放，还需在发送端做一次 GPU 内存重排（repack）或发起大量分散写（scatter-gather），拉高拷贝与控制面开销。
- **P(`TP=4`) → D(`TP=16`)（$\text{TP}_D > h_{kv} = 8$）**：D 端每两张卡需共享同一份 KV 头副本，物理跨网字节直接从 $1.342\text{ GB}$ 翻倍至 $2.684\text{ GB}$（除非先单播进目标节点再经机内 NVLink 广播）。
- **PP 异构（层切分不同）**：P 的不同流水级持有不同层子集，传输控制器需建立「层号 × KV 头区间 × 页块索引」的映射表，确保 D 端收齐全部层与全部块后才允许进入 Decode 队列。

[![图 16.11　8 个 KV 头在异构 TP 下的分片重排对照：TP4→TP8 按头拆发、跨网字节不变但连接翻倍；TP4→TP16 因目标 TP 大于 KV 头数须复制副本，跨网字节是否翻倍取决于副本是否分别跨网直发。](../figures/inf-hetero-tp-sharding.svg)](../figures/inf-hetero-tp-sharding.svg)

---

### P:D 容量规划

部署 P/D 分离时，不能仅凭经验设定「1P:2D」或「2P:1D」等固定比例，而应按以下四个步骤完成容量规划与核验：

#### 实测 P/D 服务率

先根据模型权重显存、单请求延迟门禁（空载 Prefill 耗时留足余量小于 $\tau_{\text{TTFT}}$、目标批大小下 Decode 单步耗时小于 $\tau_{\text{TPOT}}$）敲定候选的 P 实例拓扑（每实例 $g_P$ 卡）与 D 实例拓扑（每实例 $g_D$ 卡）。然后**在目标硬件上用与线上分布一致的长度轨迹跑微基准，直接实测两项基础服务率**：

- **单 P 实例稳态服务率 $\mu_P$**（单位：req/s，对应目标平均未命中输入长度 $\bar{L}_{\text{in}}$）；
- **单 D 实例稳态服务率 $\mu_D$**（单位：输出 decode-steps/s；除以每请求平均解码步数 $\bar{L}_{\text{out}} - 1$ 即可折算为请求级服务率 $\mu_{D,\text{req}} = \mu_D / (\bar{L}_{\text{out}} - 1)$）。

> **测量约束**：每更换一次卡数、TP/PP/EP 拓扑、量化精度或上下文分布，都应重新实测 $\mu_P$、$\mu_D$ 与单位 KV 字节数 $b_{\text{tok}}$，不宜沿用旧拓扑的数值做线性外推。

#### 计算 P:D 配比

设集群目标到达率为 $\lambda$（req/s）。定义 P 池与 D 池的**稳态平均利用率**分别为：

$$\rho_P = \frac{\lambda}{N_P \cdot \mu_P}, \qquad \rho_D = \frac{\lambda \cdot (\bar{L}_{\text{out}} - 1)}{N_D \cdot \mu_D} = \frac{\lambda}{N_D \cdot \mu_{D,\text{req}}}.$$

排队论（以 **M/G/c 队列模型**为代表，即泊松随机到达、一般服务时间分布、$c$ 个并行服务台）表明，当服务池利用率 $\rho \to 100\%$ 时，突发到达下的排队等待会按 $\frac{1}{1-\rho}$ 急剧发散并超出 P95 SLO。因此工程上必须为两池分别设定安全利用率上限 $\rho_{P,\max}, \rho_{D,\max} \in [0.70, 0.85]$，由此解出最小实例数与最优 P:D 比：

$$N_P \ge \left\lceil \frac{\lambda}{\rho_{P,\max} \cdot \mu_P} \right\rceil, \qquad N_D \ge \left\lceil \frac{\lambda \cdot (\bar{L}_{\text{out}} - 1)}{\rho_{D,\max} \cdot \mu_D} \right\rceil, \qquad \frac{N_P}{N_D} \approx \frac{\mu_{D,\text{req}} / \rho_{P,\max}}{\mu_P / \rho_{D,\max}}.$$

若总 GPU 预算固定为 $G_{\text{total}}$，还受限于总卡数约束 $N_P \cdot g_P + N_D \cdot g_D \le G_{\text{total}}$，集群稳态上限由两池较小者决定：$\lambda_{\max} = \min(N_P \rho_{P,\max} \mu_P,\; N_D \rho_{D,\max} \mu_{D,\text{req}})$。

#### 核对 KV 显存容量

算力与带宽服务率满足要求，**并不代表显存容量足够**。如果忽略这一核验，D 实例在达到标称 $\mu_D$ 之前就会触发 §16.1 的 KV 显存不足与抢占重算。由排队论**利特尔法则（Little's Law：稳态平均在途数 $=$ 到达率 $\times$ 平均停留时间）**，单台 D 实例在稳态到达率 $\lambda_D = \lambda / N_D$、平均解码停留时间 $\bar{T}_{\text{decode}} = (\bar{L}_{\text{out}} - 1) \cdot \overline{\text{TPOT}}$ 下的平均并发请求数为：

$$\bar{B}_D = \lambda_D \cdot \bar{T}_{\text{decode}} = \frac{\lambda}{N_D} \cdot (\bar{L}_{\text{out}} - 1) \cdot \overline{\text{TPOT}}.$$

单条在途请求在 Decode 期间的序列长度从 $\bar{L}_{\text{in}}$ 线性增长至 $\bar{L}_{\text{in}} + \bar{L}_{\text{out}}$，其时间平均上下文长度为 $\bar{L}_{\text{active}} = \bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}}$。计入突发波动与页块碎片安全系数 $\gamma \in [1.2, 1.5]$ 后，单台 D 实例必须满足：

$$\gamma \cdot \bar{B}_D \cdot \bar{L}_{\text{active}} \cdot b_{\text{tok}} \le M_{\text{KV,avail}}^{(D)}.$$

若该不等式不成立，说明 D 池处于**显存容量受限（KV-Capacity-Bound）**，必须增加 $N_D$、增大 $g_D$（用更大 TP 摊薄权重并扩容 KV 池）或开启 FP8 KV 量化。

#### 核对链路带宽容量

设集群稳态总交接流量为 $\Phi_{\text{KV}} = \lambda \cdot \bar{B}_{\text{KV,actual}}$（GB/s）。为避免跨机网络排队拖长交接，每台 P 实例的出口有效带宽 $\text{BW}_{\text{out}}^{(P)}$ 与每台 D 实例的入口有效带宽 $\text{BW}_{\text{in}}^{(D)}$ 均应控制在安全利用率（如 $\le 70\%$）以内：

$$\frac{\lambda}{N_P} \cdot \bar{B}_{\text{KV,actual}} \le 0.70 \cdot \text{BW}_{\text{out}}^{(P)}, \qquad \frac{\lambda}{N_D} \cdot \bar{B}_{\text{KV,actual}} \le 0.70 \cdot \text{BW}_{\text{in}}^{(D)}.$$

[![图 16.12　P/D 分离四步容量规划流程与三道核验门禁。从实测服务率出发，依次完成安全利用率配比、利特尔法则 KV 显存核验与出入链路带宽核验；下方标出 M/G/c 队列的利用率拐点及各门禁受限时的调整手段。](../figures/inf-pd-capacity-pipeline.svg)](../figures/inf-pd-capacity-pipeline.svg)

---

### 两组负载对照

为了比较三种部署方式在不同负载下的表现，下面固定**同一硬件预算、同一请求到达轨迹与同一双目标 SLO**，对两组典型业务负载进行推演对照：

- **统一硬件预算与模型**：**16 张 80 GiB H100 SXM**（2 节点 × 8 卡，单卡有效 HBM 带宽 $\text{BW}_{\text{HBM,eff}} \approx 2.4\text{ TB/s}$，机内 NVLink，跨机每卡 400 Gbps RDMA）；部署 Llama-3 70B BF16，单实例固定 `TP=4`（每卡权重 $M_{\text{weight,gpu}} = 32.6\text{ GiB} \approx 35.0\text{ GB}$，单卡可用 KV 池 $34.0\text{ GiB}$——代入 §16.1 页块式在 $S_{\text{blk}}=16$、$b_{\text{tok,gpu}} = 80\text{ KiB}$ 下可存 $27{,}852$ 块，单实例总 KV 池 $M_{\text{KV,avail}} = \mathbf{136\text{ GiB}}$；整集群共 **4 个 4-卡实例**；单实例 4 路并行 RDMA 聚合有效带宽 $160\text{ GB/s}$）。
- **参照基准能力与一阶 Decode 步长模型**（同硬件单 `TP=4` 实例微基准推演口径，非特定版本榜单跑分）：纯 Prefill(4096) $= 250\text{ ms}$（$\mu_P = 4.00\text{ req/s}$）；纯 Prefill(512) $= 32\text{ ms}$（$\mu_P = 31.25\text{ req/s}$）。纯 Decode 单步耗时由「权重读取 + 全批 KV 读取 + TP4 AllReduce 与内核开销」构成：
  $$t_{\text{decode}}(B_D, \bar{L}_{\text{active}}) \approx \frac{M_{\text{weight,gpu}} + B_D \cdot \bar{L}_{\text{active}} \cdot b_{\text{tok,gpu}}}{\text{BW}_{\text{HBM,eff}}} + t_{\text{comm+overhead}}.$$
  下表中的输出吞吐均由 $X_{\text{tok}} = G_{\text{SLO}} \cdot L_{\text{out}}$ 换算得到。

#### 长输入短输出

- **负载规格（组 A）**：输入 $L_{\text{in}} = 4096$ tokens，输出 $L_{\text{out}} = 128$ tokens（解码步数 $L_{\text{out}} - 1 = 127$，平均在途长度 $\bar{L}_{\text{active}} = 4096 + 64 = 4160$ tokens）。
- **统一 SLO 目标**：$\text{TTFT} \le 800\text{ ms}$ 且 $\text{TPOT} \le 35\text{ ms}$，要求**达标率 $\ge 90\%$**。
- **P/D 容量核算**：
  - 单 P 服务率：$\mu_P^{(A)} = 4.00\text{ req/s}$；
  - 单 D 服务率：纯 Decode 在 $B_D = 48$、$\bar{L}_{\text{active}} = 4160$ 下，代入步长模型得权重读 $35.0 / 2400 = 14.6\text{ ms}$、KV 读 $48 \times 4160 \times 80\text{ KiB} / 2400\text{ GB/s} \approx 6.8\text{ ms}$、加通信与内核开销 $\sim 6.6\text{ ms}$，合计步长 **$28.0\text{ ms}$**（低于 35 ms 红线），故 $\mu_D^{(A)} = 48 / 0.028 = 1{,}714\text{ out-tok/s}$，折合请求率 $\mu_{D,\text{req}}^{(A)} = 1{,}714 / 127 = \mathbf{13.50\text{ req/s}}$；
  - **最优 P:D 比**：$13.50 / 4.00 = 3.38 : 1$ → 在 4 个实例预算下配为 **3P : 1D**（P 池上限 $12.00\text{ req/s}$，D 池上限 $13.50\text{ req/s}$，两池容量较为均衡；按 $\rho_{\max} = 0.80$ 突发余量稳态达标约 $9.6\text{ req/s}$）；
  - **KV 显存核验**：由利特尔法则，单台 D 满载时平均在途数 $\bar{B}_D = 13.50 \times 127 \times 0.028 = 48$ 条，单条平均占 $4160 \times 320\text{ KiB} = 1.27\text{ GiB/req}$，合计 $60.9\text{ GiB}$（叠加 $\gamma = 1.3$ 安全系数为 $79.2\text{ GiB} \le 136\text{ GiB}$，显存充足）；
  - **链路容量核验**：1 台 D 满载接收 $13.50 \times 1.342 = 18.1\text{ GB/s}$，占 4 路并行 RDMA 入口带宽 $160\text{ GB/s}$ 的 **$11.3\%$**（带宽余量充足）。
  - **分块同部署上限推演**：为把混合步长压在 $t_{\text{step}} \approx 30\text{ ms} < 35\text{ ms}$ TPOT 红线内，每步 Prefill 分块上限被迫压低至 $C = 256$（需 $k = 16$ 步、零排队 TTFT 已占 $480\text{ ms}$），由此得出单实例的 Prefill 吞吐上限为：
    $$\mu_{P,\text{coloc}}^{\max} = \frac{1}{t_{\text{step}}} \cdot \frac{C}{L_{\text{in}}} = \frac{1}{0.030\text{ s}} \cdot \frac{256}{4096} = \mathbf{2.08\text{ req/s}},$$
    4 台实例满载仅 $4 \times 2.08 = 8.33\text{ req/s}$，计入 $80\%$ 突发余量后达标吞吐上限约为 **$\sim 6.7\text{ req/s}$**。

| 部署方案（16 卡 = 4 实例，组 A 推演对照） | 90% 达标率最大 Goodput | 输出吞吐（tok/s） | 瓶颈时的 P95 TTFT | 瓶颈时的 P95 TPOT | 瓶颈时的 P95 ITL | 关键机理 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **普通同部署（4 实例，无分块）** | $\sim 3.6\text{ req/s}$ | $\sim 461$ | $\sim 520\text{ ms}$ | $\sim 34\text{ ms}$ | **$250+\text{ ms}$** | 每次 4K Prefill 独占 250 ms，较高负载下易干扰在途 Decode |
| **分块同部署（4 实例，$C=256$）** | $\sim 6.7\text{ req/s}$ | $\sim 858$ | $\sim 740\text{ ms}$ | $\sim 33\text{ ms}$ | $\sim 34\text{ ms}$ | 为守住 35 ms TPOT 被迫压小分块至 256（16 步），零排队 TTFT 已占 480 ms，每实例最大 Prefill 率受限于 $2.08\text{ req/s}$ |
| **P/D 分离（3P : 1D）** | **$\sim 9.6\text{ req/s}$** | **$\sim 1{,}229$** | **$\sim 460\text{ ms}$** | **$\sim 29\text{ ms}$** | **$\sim 30\text{ ms}$** | 3P 专攻满算力 4K Prefill，1D 零干扰稳守 28 ms，10 ms 交接占比很低；**较分块同部署提升 $+43\%$** |

#### 短输入长输出

- **负载规格（组 B）**：输入 $L_{\text{in}} = 512$ tokens，输出 $L_{\text{out}} = 1024$ tokens（解码步数 $L_{\text{out}} - 1 = 1023$，平均在途长度 $\bar{L}_{\text{active}} = 512 + 512 = 1024$ tokens）。
- **统一 SLO 目标**：$\text{TTFT} \le 300\text{ ms}$ 且 $\text{TPOT} \le 25\text{ ms}$，要求**达标率 $\ge 90\%$**。
- **P/D 容量核算**：
  - 单 P 服务率：$\mu_P^{(B)} = 31.25\text{ req/s}$；
  - 单 D 服务率：上下文较短（$\bar{L}_{\text{active}} = 1024$ token），纯 Decode 在 $B_D = 64$ 并发下权重读 $14.6\text{ ms}$、KV 读仅 $2.2\text{ ms}$、加通信与内核开销 $\sim 4.2\text{ ms}$，步长仅 **$21.0\text{ ms}$**（低于 25 ms 红线），故 $\mu_D^{(B)} = 64 / 0.021 = 3{,}048\text{ out-tok/s}$，折合请求率 $\mu_{D,\text{req}}^{(B)} = 3{,}048 / 1023 = \mathbf{2.98\text{ req/s}}$；
  - **最优 P:D 比**：$2.98 / 31.25 = \mathbf{0.095 : 1}$（理论约 **1P : 10.5D**）；
  - **KV 显存与链路核验**：64 条并发仅占 $20.0\text{ GiB} \ll 136\text{ GiB}$；单条 512-token KV 仅 $160\text{ MiB} \approx 0.168\text{ GB}$，传输约 $1\text{–}2\text{ ms}$，显存与带宽均留有充足余量。
  - **16 卡（4 实例）预算下的离散配比结果**：P/D 分离即便只划出最小的 **1 台 P 实例（4 张卡，占总预算 25%）**，配成 **1P : 3D**，这 1 台 P 实例满载上限为 $31.25\text{ req/s}$，而 3 台 D 实例满载上限只有 $3 \times 2.98 = 8.94\text{ req/s}$——**P 池满载利用率仅 $8.94 / 31.25 = 28.6\%$（超过 71% 的算力长期闲置）**，按 $80\%$ 余量达标仅 $\sim 7.2\text{ req/s}$。相比之下，**分块同部署**让全部 4 台实例（16 张卡）均可参与 Decode，较轻的 512-token Prefill 按 $C=128$ 拆为 4 块搭车（稳态下约每 5 个解码步穿插 1 个 128-token 分块，仅将步长从 $21.0\text{ ms}$ 轻抬至 $22.5\text{ ms}$，仍低于 $25\text{ ms}$ TPOT 目标），4 台实例的 Decode 总容量可达 $4 \times (64/0.0225)/1023 = 11.12\text{ req/s}$（按 $80\%$ 余量达标 **$\sim 8.9\text{ req/s}$**）。

| 部署方案（16 卡 = 4 实例，组 B 推演对照） | 90% 达标率最大 Goodput | 输出吞吐（tok/s） | 瓶颈时的 P95 TTFT | 瓶颈时的 P95 TPOT | 瓶颈时的 P95 ITL | 关键机理 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **普通同部署（4 实例，无分块）** | $\sim 6.4\text{ req/s}$ | $\sim 6{,}554$ | $\sim 140\text{ ms}$ | $\sim 24\text{ ms}$ | $\sim 45\text{ ms}$ | 32 ms 整段短 Prefill 突发连续到达时仍会超出 25 ms 边界 |
| **分块同部署（4 实例，$C=128$）** | **$\sim 8.9\text{ req/s}$** | **$\sim 9{,}114$** | **$\sim 165\text{ ms}$** | **$\sim 23\text{ ms}$** | **$\sim 25\text{ ms}$** | **全部 16 卡参与 Decode**，较轻的 512-token 分块对 TPOT 影响很小，**较 1P:3D 高出 $+24\%$** |
| **P/D 分离（1P : 3D）** | $\sim 7.2\text{ req/s}$ | $\sim 7{,}373$ | **$\sim 70\text{ ms}$** | **$\sim 22\text{ ms}$** | **$\sim 22\text{ ms}$** | TTFT/ITL 更低，但受限于 4 卡最小实例粒度，1P 严重过剩（利用率 $< 29\%$），受**离散配比碎片**拖累 |

:::bars 相同 16-GPU 预算下的 90% 达标有效吞吐（req/s，受控推演对照）
组 A（4096→128）· 普通同部署|3.6 req/s
组 A（4096→128）· 分块同部署|6.7 req/s
组 A（4096→128）· P/D 分离（3P:1D）|9.6 req/s
组 B（512→1024）· 普通同部署|6.4 req/s
组 B（512→1024）· 分块同部署|8.9 req/s
组 B（512→1024）· P/D 分离（1P:3D）|7.2 req/s
:::

[![图 16.13　固定 16 卡（4 实例）下两类负载的 P/D 池服务率匹配对照。长输入短输出下 3P:1D 两池接近平衡；短输入长输出下 1P:3D 受限于 3D 较慢池（8.94 req/s），导致 1 台 P 实例超 71% 算力永久闲余。](../figures/inf-pd-two-workloads.svg)](../figures/inf-pd-two-workloads.svg)

上述两组对照表明，**P/D 分离并非在所有场景下都优于分块同部署**。在「长输入短输出 + 严格双 SLO」场景，或集群规模足以消除离散配比碎片（例如组 B 扩至 48–64 卡可配出 1P : 10D，或 P 端采用更小卡数/量化缩小实例粒度）时，P/D 分离凭借阶段隔离与异构并行可获得更高的单卡 Goodput；而在小规模集群运行「短输入长输出」或跨机网络带宽受限时，分块同部署凭借零 KV 交接开销与共享池弹性反而更具优势。

---

## 16.4 MoE 推理通信

前面三节把稠密（Dense）模型的推理调度、路由、KV 交接与容量配比算清了。在**混合专家架构**（Mixture-of-Experts，MoE，如 DeepSeek-V3/R1、Qwen3-MoE）中，每个 token 只交给选中的几个专家计算。专家分布在不同 GPU 上时，每个 MoE 层都可能需要跨卡派发和收回结果。这段通信会影响 §16.3 的 P/D 拓扑选择与配比。

### KV 交接与 MoE 激活通信

先明确推理系统中两类跨卡通信的边界：

| 对比维度 | 阶段间 KV 交接（§16.3） | MoE 层内专家通信（§16.4） |
| --- | --- | --- |
| **发生位置与频次** | 每条请求在 P → D 阶段交界处发生 **1 次**（单向） | **每一个 MoE 层、每一个前向步**发生 **2 次**（`dispatch` 去程 + `combine` 回程）；60 层模型每生成 1 个 token 就要跨卡通信 **120 次** |
| **传输对象与量级** | 整条 Prompt 的历史 K/V 状态（单请求数百 MiB 至数 GiB） | 当前步活跃 token 的隐藏激活向量（Prefill 步每卡数十至数百 MB；Decode 步每卡仅数十 KiB 至数 MB） |
| **路由主体** | 集群入口的**请求路由器**（按请求选 P/D 服务实例） | 模型每层内部的**专家路由器**（按 token 选 Top-$k$ 专家） |
| **受影响的核心指标** | 主要影响 **TTFT**（或首步解码启动）及 P/D 池间链路总容量 | 直接落在每层关键路径上，同时决定 Prefill 步长（**TTFT**）与每一步 Decode 耗时（**ITL / TPOT**） |

---

### Dispatch、专家计算与 Combine

承接[第 3 章 MoE 架构](moe.md#31-从-dense-到-moe共享专家top-k-与活跃参数)与[第 9 章专家并行（EP）](expert-parallel.md#91-ep-与-etp-的切分逻辑)，假设模型在推理集群中开启专家并行（例如 $256$ 个路由专家均分到 $\text{EP} = 32$ 张 GPU 上，每卡托管 $8$ 个专家）。在单个 MoE 层的一次前向步中，某张卡本地持有 $N_{\text{tok}}$ 个待算 token 的隐藏向量 $X \in \mathbb{R}^{N_{\text{tok}} \times H}$，专家路由器为每个 token $t$ 选出 Top-$k$ 个目标专家集合 $\mathcal{E}(t)$ 及其归一化门控权重 $\{g_{t,j}\}_{j \in \mathcal{E}(t)}$，数据按以下三个步骤流转：

1. **Dispatch（派发）**：将每个 token 的隐藏向量 $x_t \in \mathbb{R}^{H}$ 连同目标专家编号与源位置索引，经全互连/点对点通信发往对应专家所在的 EP rank。为了压低带宽开销，前沿 MoE 推理普遍在 Dispatch 前将激活量化为 **FP8**（$b_{\text{disp}} = 1\text{ B/元素}$）并随包携带分块缩放因子。
   - **去重不等于少算**：如果某条 token 选中的 $2$ 位专家恰好落在**同一个远端目标 rank**（或同一个远端节点）上，传输层可以识别重复目的地，**跨卡/跨节点只传 $1$ 份隐藏向量 $x_t$**（外加 $2$ 条轻量路由索引），到达目标卡后再展开为形状 $[2, H]$ 的输入分别送给这 $2$ 位专家。跨网络少传了 1 份字节，**绝不等于目标卡少做一次专家 GEMM**。
2. **专家计算（Grouped GEMM）**：每张卡把从所有对端收到的变长 token 集合按本地专家 ID 重排（permute），调用 **Grouped GEMM**（分组矩阵乘，在单个 GPU 内核中一次性并行执行多个不同批大小的专家矩阵乘，避免逐专家循环发射小核）算完本地各专家的前馈网络（SwiGLU）。如果路由分布极度不均（某几个「热点专家」在当前步集中收到远超均值的 token），托管热点专家的那张卡就会成为整层的**木桶短板**（Straggler），拖慢所有其他卡在下一步的汇聚等待。
3. **Combine（回传与加权合并）**：各专家算出的输出向量 $E_j(x_t)$ 沿反向路径传回原 token 所属的源卡，源卡按路由器门控权重加权求和还原出输出行 $y_t \in \mathbb{R}^H$：
   $$y_t = \sum_{j \in \mathcal{E}(t)} g_{t,j} \cdot E_j(x_t).$$
   为避免低精度累加引入数值漂移，Combine 阶段通常以 **BF16**（$b_{\text{comb}} = 2\text{ B/元素}$）回传并在寄存器/累加器中以 FP32 累加。

把三阶段合回整层墙钟时间（显式纳入最慢卡的木桶等待与已掩盖的重叠时间 $T_{\text{overlap}}$）：

$$T_{\text{MoE,layer}} = T_{\text{dispatch}} + \max_{r \in \text{EP}} T_{\text{GEMM}, r} + T_{\text{combine}} - T_{\text{overlap}}.$$

> **测量边界**：评估 MoE 专家通信优化时，应测量上式对应的整段 **`dispatch → 专家计算 → combine`**（含路由布局统计、permute/unpermute 与最慢 rank 等待）；仅测量单次裸 RDMA 拷贝会遗漏布局重排、同步等待与 SM 资源竞争开销。

---

### DeepEP V1 双路径

一次跨卡通信耗时可以用经典的 $\alpha$–$\beta$ 模型建立直觉（该式仅刻画优化方向，真实耗时还受两端同步、路由偏斜与 SM 竞争影响）：

$$T_{\text{comm}} \approx \alpha_{\text{launch+sync}} + \frac{B_{\text{payload}}}{\beta_{\text{eff}}}.$$

其中 $\alpha_{\text{launch+sync}}$ 代表内核发射、元数据握手、多跳转发与全局屏障带来的**固定启动/同步延迟**，$B_{\text{payload}} / \beta_{\text{eff}}$ 代表有效载荷除以链路有效带宽得到的**带宽传输时间**。

先写出跨 $M_{\text{node}}$ 个节点（共 $\text{EP}$ 张卡）下，每张卡单步 Dispatch 通信载荷的一般表达式（均匀独立路由近似，忽略少量路由索引元数据）：

- **不做节点去重时，单卡出节点 RDMA 期望载荷**：每条 token 选 $k$ 个专家，平均有 $\frac{M_{\text{node}}-1}{M_{\text{node}}}$ 落在远端节点，故
  $$B_{\text{disp}}^{\text{raw}} = N_{\text{tok}} \cdot k \cdot \frac{M_{\text{node}} - 1}{M_{\text{node}}} \cdot H \cdot b_{\text{disp}}.$$
- **按目标节点去重时，单卡出节点 RDMA 期望载荷**：在 $M_{\text{node}}-1$ 个远端节点中，每个远端节点至少被 $k$ 选 $1$ 命中的概率为 $1 - (1 - 1/M_{\text{node}})^k$，因此每条 token 平均命中的不同远端节点数与净载荷为：
  $$E[M_{\text{remote}}] = (M_{\text{node}} - 1)\!\left[1 - \left(1 - \frac{1}{M_{\text{node}}}\right)^{k}\right], \qquad B_{\text{disp}}^{\text{dedup}} = N_{\text{tok}} \cdot E[M_{\text{remote}}] \cdot H \cdot b_{\text{disp}}.$$
  若 Combine 阶段先在远端节点内经机内 NVLink 局部归约再单份回传，将 $b_{\text{disp}}$ 换为 $b_{\text{comb}}$ 即得回程 RDMA 载荷 $B_{\text{comb}}^{\text{dedup}}$。
- **小批量点对点发往单张远端卡的平均消息大小**：$\text{EP}$ 张卡中有 $\text{EP}-1$ 张远端卡，每卡跨卡发出总载荷为 $N_{\text{tok}} k \frac{\text{EP}-1}{\text{EP}} H b_{\text{disp}}$，均摊到每张远端卡为：
  $$\bar{B}_{\text{peer}} = \frac{N_{\text{tok}} \cdot k \cdot H \cdot b_{\text{disp}}}{\text{EP}}.$$

将同一个大 MoE 模型代入上述公式，可以看出 **Prefill 步**与 **Decode 步**的通信瓶颈截然不同。以一个接近 DeepSeek-V3 尺度的 MoE 层为例：**隐藏维 $H = 7168$，Top-$k = 8$，跨 $M_{\text{node}} = 4$ 个节点部署 $\text{EP} = 32$（每节点 8 卡），机内 NVLink 单向有效带宽 $\sim 160\text{ GB/s}$，跨节点 RDMA 单向有效带宽 $\sim 45\text{ GB/s}$，FP8 派发（$b_{\text{disp}} = 1\text{ B}$）、BF16 回传（$b_{\text{comb}} = 2\text{ B}$）**：

- **场景一：Prefill 步（大批量，$N_{\text{tok}} = 4096$ tokens/卡）**
  - 不去重时，每条 token 平均有 $8 \times \frac{3}{4} = 6.0$ 份跨节点发往远端，出节点 RDMA 载荷达到 $B_{\text{disp}}^{\text{raw}} = 4096 \times 6.0 \times 7168 \times 1\text{ B} = \mathbf{176.16\text{ MB}}$（在 $45\text{ GB/s}$ 下需 **$3.91\text{ ms}$**），BF16 Combine 载荷达到 **$352.32\text{ MB}$**（需 **$7.83\text{ ms}$**）。
  - 启用按目标节点去重（跨机 RDMA 每远端节点只传 1 份，落地后由 $3.5\times$ 更宽的机内 NVLink 扇出分发）：代入上式得 $E[M_{\text{remote}}] = 3 \times (1 - 0.75^8) \approx \mathbf{2.70}$ 个远端节点，出节点 RDMA 净载荷降至 $B_{\text{disp}}^{\text{dedup}} = \mathbf{79.26\text{ MB}}$（$1.76\text{ ms}$），节点内局部归约后的回程 BF16 Combine 同步降至 **$158.52\text{ MB}$**（$3.52\text{ ms}$），**跨节点 RDMA 流量削减 $55.0\%$（$2.22\times$ 降幅）**。此时带宽项处于毫秒级，数十微秒的启动项 $\alpha$ 占比很小，属于典型的**带宽受限（Bandwidth-bound）**。
- **场景二：Decode 步（小批量，$N_{\text{tok}} = 64$ tokens/卡）**
  - 即便完全不去重，每卡全部逻辑 Dispatch 载荷（含 $1/32$ 本地自留）也只有 $64 \times 8 \times 7168 \times 1\text{ B} = \mathbf{3.67\text{ MB}}$，其中实际跨卡发往 31 张远端卡的载荷为 $3.67 \times \frac{31}{32} = \mathbf{3.56\text{ MB}}$（理想带宽耗时仅 $79.0\;\mu\text{s}$）；代入 $\bar{B}_{\text{peer}}$ 公式，发往每张远端对端卡的平均消息只有 **$114.7\text{ KB}$**（若并发更小如 $N_{\text{tok}} = 16$，每对端仅 **$28.7\text{ KB}$**）。
  - 此时如果沿用「先同步元数据通知布局 → 跨机 RDMA 落地 → 机内 NVLink 二跳转发」的多阶段流程，每层固定启动、CPU 代理唤醒与多跳屏障延迟 $\alpha$ 通常达到 $200\text{–}400\;\mu\text{s}$，远超载荷传输本身，属于典型的**启动与同步延迟受限（Latency-bound）**。

正是这两类截然不同的通信特征，对应了 **DeepEP V1** 中的两条通信路径——**Normal**（高吞吐路径）与 **Low-Latency**（低延迟路径）：[DeepEP V1](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md)

[![图 16.14　MoE 层内 dispatch → 专家 GEMM → combine 数据流与 DeepEP V1 双路径对照。Normal 路径靠跨机去重与 RDMA→NVLink 分级转发提高大批量带宽利用率；Low-Latency 路径靠 IBGDA 网卡直发、预分配槽位与 Hook 重叠降低小批量通信延迟。](../figures/inf-moe-deepep.svg)](../figures/inf-moe-deepep.svg)

| 对比维度 | DeepEP V1 · Normal（高吞吐路径） | DeepEP V1 · Low-Latency（低延迟路径） |
| --- | --- | --- |
| **典型适用阶段** | 大批量 **Prefill** 推理（及大规模 MoE 训练） | 小批量 **Decode** 推理 |
| **核心物理着力点** | 降低跨机重复字节、提高 RDMA/NVLink 聚合带宽利用率 | 压低固定启动、元数据握手与多跳转发延迟 $\alpha$ |
| **跨节点传输拓扑** | **非对称域分级转发（RDMA → NVLink）**：跨机按目标节点去重只发 1 份，落地后由机内高带宽 NVLink 扇出（Combine 反向先机内归约再跨机回传） | **纯 RDMA 单跳直达 + IBGDA（InfiniBand GPUDirect Async）**：GPU 线程束（warp）直接写远端网卡门铃（doorbell）发起单边 RDMA，绕过 CPU 代理与机内二跳转发 |
| **缓冲与元数据机制** | 两步式动态布局：先经 `notify` 交换路由计数，按实际接收量紧凑分配与搬运，显存开销小 | **静态预分配固定接收槽位**：按最大可能接收量预先留足缓冲区，用显存空间彻底换掉每层发射前的元数据握手同步 |
| **通信-计算重叠** | 依赖通信**流式多处理器**（SM）与计算 SM 的配额切分及异步流流水 | 返回接收 **Hook**，在**网络在途等待阶段**不占用计算 SM，便于配合双微批（Two-Batch Overlap）把一个微批的专家通信藏在另一微批的 Attention/共享专家计算背后 |
| **主要代价与边界** | 两段同步与多跳转发导致固定延迟高，小批量下效率骤降 | 静态预留缓冲显存显著更大；大批量下放弃跨机节点去重，跨节点带宽消耗反而高于 Normal，**必须按实际批量与拓扑实测切换点** |

> **边界提示与版本演进（V1 → V2.x）**
> 1. **对「不占 SM」的精确界定**：DeepEP V1 文档中关于 Low-Latency 接收 hook“不占 SM”的表述，严格指**网络包在途传输与后台等待阶段**不阻塞计算 SM，不能泛化理解为整个 dispatch/combine 的数据打包、门铃发射与加权合并全流程都零 SM 开销。
> 2. **开源版本演进**：上述 Normal / Low-Latency 两条分离 API 明确对应 [DeepEP V1 固定提交 `29d31c09`](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md) 的经典实现。在后续版本演进（V2.5 / V2.6）中，DeepEP 官方仓库移除了旧 V1 接口与 **NVSHMEM**（NVIDIA 基于 OpenSHMEM 的 GPU 间单边共享内存通信库）后端，将高吞吐与低延迟能力统一收敛至模块化 `EPBuffer`（并扩展了冗余专家负载均衡与 CUDA Graph 捕获支持），EP dispatch/combine 全流程仍需占用部分 GPU SM。V1 双路径作为剖析「带宽利用 vs 固定延迟」权衡的机理模型依然成立，但工程落地与技术评审时应显式注明所用版本。

---

### 专家通信对服务率与指标的影响

最后，把本节的 MoE 专家通信放回 §16.3 的 P/D 分离容量框架中。设模型共有 $N_{\text{MoE}}$ 个 MoE 层，每层暴露在关键路径上的专家通信与同步耗时在 P 端和 D 端分别为 $\Delta t_{P,\text{ep}}$ 和 $\Delta t_{D,\text{ep}}$，则两端单次执行时间与实测服务率的修正关系为：

$$T_{P}^{\text{MoE}} = T_{P}^{\text{base}} + N_{\text{MoE}} \cdot \Delta t_{P,\text{ep}}, \qquad \mu_P^{\text{MoE}} = \frac{1}{T_{P}^{\text{MoE}}} = \frac{\mu_P^{\text{base}}}{1 + N_{\text{MoE}}\,\Delta t_{P,\text{ep}} / T_{P}^{\text{base}}},$$

$$t_{\text{decode}}^{\text{MoE}} = t_{\text{decode}}^{\text{base}} + N_{\text{MoE}} \cdot \Delta t_{D,\text{ep}}, \qquad \mu_D^{\text{MoE}} = \frac{B_D}{t_{\text{decode}}^{\text{MoE}}}.$$

以一个 **$N_{\text{MoE}} = 60$ 层 MoE 模型**（`EP=32`）为例代入核算：

1. **对 Prefill 实例（$\mu_P$ 与 TTFT）的影响**：
   - 假设 32 卡上单次每卡 4096-token 块的计算基线 $T_{P}^{\text{base}} = 160\text{ ms}$。启用 DeepEP Normal 路径并叠加部分流水重叠后，每层仍有 $\Delta t_{P,\text{ep}} = 0.6\text{ ms}$ 的通信与热点木桶等待暴露在外，60 层累计暴露 **$+36\text{ ms}$**。
   - 代入上式，单次 Prefill 耗时从 $160\text{ ms}$ 抬升至 $T_{P}^{\text{MoE}} = \mathbf{196\text{ ms}}$（$+22.5\%$）：不仅拉长空载 TTFT，更使实测服务率 $\mu_P^{\text{MoE}} / \mu_P^{\text{base}} = 160 / 196 = 0.816$（同比收缩 **$18.4\%$**）。代回 §16.3 第二步配比公式，要守住相同到达率 $\lambda$，所需 P 池实例数 $N_P$ 必须相应上浮。
2. **对 Decode 实例（$\mu_D$、TPOT 与 ITL）的影响**：
   - 假设 60 层 MoE 单步 Decode 的非 EP 通信基线 $t_{\text{decode}}^{\text{base}} = 16\text{ ms}$，业务目标 **$\text{TPOT} \le 25\text{ ms}$**。
   - **反例（Decode 误用普通 Normal 路径）**：每层暴露 $\Delta t_{D,\text{ep}} = 0.35\text{ ms}$（$350\;\mu\text{s}$），60 层累计 **$21.0\text{ ms/step}$**，通信开销已超过算力基线本身。单步总耗时升至 $16 + 21 = \mathbf{37.0\text{ ms}}$，超出 $25\text{ ms}$ TPOT 目标（整池达标率归零），且每一步路由热点变化都会导致 **P95 ITL** 剧烈抖动。
   - **正例（切换 Low-Latency IBGDA 路径 + 双微批重叠）**：每层暴露压缩至 $\Delta t_{D,\text{ep}} \le 0.10\text{ ms}$（$100\;\mu\text{s}$），60 层累计暴露仅 **$6.0\text{ ms/step}$**，单步总耗时回落至 $16 + 6 = \mathbf{22.0\text{ ms}}$（单步提速 **$1.68\times$**）——不仅重新满足 $25\text{ ms}$ TPOT 与平稳的 P95 ITL，还腾出余量进一步扩大 D 端并发批大小 $B_D$，提升有效 Decode 服务率 $\mu_D^{\text{MoE}}$。

   [![图 16.15　60 层 MoE 单步 Decode 耗时拆解与 25 ms TPOT 目标对照。在相同的 16 ms 非 EP 基线之上，Normal 路径每层 0.35 ms 的暴露通信经 60 层放大至 21 ms、总步长 37 ms 超出目标；Low-Latency 路径将累计通信压至 6 ms、总步长 22 ms 回到目标线内。](../figures/inf-moe-decode-breakdown.svg)](../figures/inf-moe-decode-breakdown.svg)
3. **为什么超大 MoE 架构通常采用「P/D 分离 + 异构 EP」**：
   - 在 §16.3 的 70B 稠密模型里，P 和 D 至少还能共用同一套 `TP=4` 与同一种通信原语。但在 256 专家的大规模 MoE 集群中，两端的并行与通信诉求存在显著差异：
     - **P 端**单步本就有数千 token，容易饱和专家 GEMM，更受跨机 RDMA 拥塞与热点长尾制约——因此倾向选用**较小 EP 域（如机内 `EP=8` 或较小多机域）+ Normal 高吞吐路径**，把大量专家通信留在机内 NVLink 中完成；
     - **D 端**为把全部 256 个专家权重装入显存、并同时聚合足够大的全局并发 batch（让每个被路由的稀疏专家都能凑够几十个 token 一起做矩阵乘，避免读一整份专家权重只算 1 个 token），往往需要扩大到**跨机 EP 域（如 `EP=32 / 64 / 128`）+ 节点内 DP Attention（数据并行注意力，各卡独立处理不同请求的注意力与本地 KV，进入 MoE 层再全局 EP 聚合 token）+ Low-Latency IBGDA 路径 + 动态冗余专家负载均衡（Expert Parallelism Load Balancer，EPLB，为高频热专家部署多份副本以摊平木桶短板）**。
   - 把两套异构拓扑下各自**实测**得到的 $\mu_P^{\text{MoE}}$、$\mu_D^{\text{MoE}}$，连同 MLA/GQA 下的真实 KV 字节数 $b_{\text{tok}}$ 重新代回 §16.3 的四步容量规划流程（配比计算 → D 端 KV 显存核验 → P→D 链路核验），即可完成大规模推理集群的端到端容量核算。

[![图 16.16　超大规模 MoE 推理的 P/D 分离与异构 EP 部署架构。P 端采用较小 EP 域与 Normal 高吞吐路径控制跨机拥塞，D 端采用跨机大 EP 域、节点内 DP Attention、Low-Latency IBGDA 与 EPLB 摊平稀疏计算瓶颈，两端实测服务率统一回代 §16.3 四步容量规划。](../figures/inf-moe-hetero-pd-ep.svg)](../figures/inf-moe-hetero-pd-ep.svg)

---

### 全章小结与诊断对照

整章四节共同服务于同一个目标：**在固定 GPU 预算下，最大化满足 TTFT 与 TPOT 双目标 SLO 的有效吞吐（Goodput）。** 任何单个算子或通信库的局部提速，只有真正进入请求的端到端关键路径、抬高实测 $\mu_P$ 或 $\mu_D$ 并通过显存与链路核验，才能转化为线上达标率的提升。

线上压测或生产巡检出现指标异常时，可按以下诊断总表快速定位回查入口：

| 线上观测症状 | 首要核查指标与信号 | 最常见根因 | 回查章节与优先治理动作 |
| --- | --- | --- | --- |
| **TPOT 看似达标，但用户体感频繁卡顿** | **P95 / P99 ITL** 出现百毫秒尖峰 | 长 Prefill 整段插入打断在途 Decode，或触发了 KV 显存抢占重算 | [§16.1](16-inference-systems.md#161-实例内调度)：开启/收紧 Chunked Prefill 预算 `max_num_batched_tokens`；排查 `num_preemptions` |
| **集群整体 GPU 利用率不高，但 P95 TTFT 飙升** | 单实例队列深度极度不均、部分副本高命中却排长队 | 轮询分配长短请求失衡，或缓存路由缺少负载惩罚/乐观记账导致热点惊群 | [§16.2](16-inference-systems.md#162-多实例路由)：按待处理 Prefill token + 活跃 Decode KV 联合打分；引入本地乐观记账与热点前缀复制 |
| **开启 P/D 分离后，长输入场景 TTFT 或首 ITL 反常偏高** | KV 交接耗时占比、网卡利用率与跨机架流量 | P→D 跨机架/弱网卡拥塞，或异构 TP 分片导致小包重排与 KV 头复制放大 | [§16.3](16-inference-systems.md#163-pd-分离部署)：核对 KV 交接账本；启用拓扑感知路由约束（同 NVLink/同机架域）；开启逐层异步流水与 FP8 KV |
| **小规模集群切 P/D 分离后，达标吞吐反不如分块同部署** | P 池或 D 池一端利用率长期 $< 35\%$、另一端满载 | 短输入长输出等极端比例下的**离散实例配比碎片** | [§16.3](16-inference-systems.md#163-pd-分离部署)：按实测 $\mu_P, \mu_D$ 重算最优比；缩小富裕端单实例卡数或退回分块同部署 |
| **MoE 模型部署后，Decode 步长远高于理论访存估算** | Profiler 中单层 `dispatch/combine` 暴露耗时与各卡等待差 | Decode 小批量误用高吞吐多跳路径，或路由偏斜引发热点专家木桶效应 | [§16.4](16-inference-systems.md#164-moe-推理通信)：Decode 切至低延迟直发路径（IBGDA + 双微批重叠）；分离 P/D 的 EP 规模并配置冗余热专家 |

#### 自检练习

1. 某条请求的 TTFT 为 $100\text{ ms}$，共输出 $21$ 个 token（含 $20$ 个相邻间隔），其中 $18$ 个间隔为 $20\text{ ms}$、$2$ 个间隔因长 Prefill 卡顿为 $220\text{ ms}$。它的 TPOT、P95 ITL 与 E2EL 各是多少？若业务 SLO 为 $\text{TPOT} \le 45\text{ ms}$，为何仅靠 TPOT 会漏报这次卡顿？

:::fold 查看参考答案
$\text{TPOT} = (18 \times 20 + 2 \times 220) / 20 = 40.0\text{ ms}$，P95 ITL（第 $\lceil 0.95 \times 20 \rceil = 19$ 个排序间隔）为 $220\text{ ms}$，$\text{E2EL} = 100 + 20 \times 40 = 900\text{ ms}$；因 TPOT 按整条请求做算术平均，被 18 个流畅间隔摊薄。
:::

2. 在 §16.2 的 70B 路由算例中，若热点副本 A 的排队等待 $W_A$ 从 $140\text{ ms}$ 涨到 $210\text{ ms}$，且系统不支持跨副本拉取 KV，路由器应选 A 还是 B？

:::fold 查看参考答案
选 B（$W_A - W_B = 200 > \Delta T_{\text{saved}} = 187.5\text{ ms}$，即 A 需 $210 + 62.5 = 272.5\text{ ms} >$ B 的 $10 + 250 = 260\text{ ms}$）。
:::

3. 在 §16.3 的 16 卡对照组 B（512→1024）中，为何 1P:3D 的达标吞吐低于 4 实例分块同部署？将集群总卡数扩大到 64 卡后结论会怎样变化？

:::fold 查看参考答案
16 卡仅 4 个 4-卡实例，1P 占去 25% 算力却只需不到 10% 的比例，造成 D 池少 1 个实例；扩到 64 卡（16 实例）后可配 1P:15D 或 2P:14D，离散碎片大幅收敛，P/D 分离得以兼顾高利用率与零干扰。
:::

---

### 参考资料

- [vLLM 压测指标与分位数口径（`vllm bench serve`）](https://docs.vllm.ai/en/latest/cli/bench/serve/#-percentile-metrics)
- [vLLM 性能调优与抢占机制（Preemption）](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [arXiv 论文第 1 节 Goodput 口径](https://arxiv.org/html/2401.09670#S1)
- [NVIDIA Dynamo 路由概念（Routing Concepts）](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts)
- [NVIDIA Dynamo v1.7.1 拓扑感知 KV 传输（Topology-Aware KV Transfer）](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/topology-aware-kv-transfer)
- [DeepEP V1 高吞吐与低延迟路径说明（固定提交 `29d31c09`）](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md) · [DeepEP 官方仓库](https://github.com/deepseek-ai/DeepEP)
