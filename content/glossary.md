# 术语速查

## Token / Batch

> 词元 | MBS | GBS | microbatch | batch size

[阅读正文](../chapters/foundations.md#用批量单位核对一次更新)

Token 是分词后的词元。MBS 数每个数据副本的一次微批槽位，GBS 数一次更新的全局槽位；还须核对微批数和有效 token 数。

## Packing

> 样本打包 | packed sequence

[阅读正文](../chapters/pretraining.md#两条样本怎样组成一个-packed-输入)

把多篇文本放进同一个序列槽以减少填充；独立文档仍须保留各自的注意力边界、位置和损失掩码。

## FLOPs / MFU / HFU

> 计算量 | 模型算力利用率 | 硬件算力利用率

[阅读正文](../chapters/foundations.md#从模型计算量推到-mfu-和-hfu)

FLOPs 计浮点运算量，一次乘加计两次。MFU 计模型有效计算相对峰值的利用率，HFU 的执行量口径还包括重算等额外计算。

## TGS / 吞吐

> tokens per second | token throughput

[阅读正文](../chapters/foundations.md#用有效-token-和墙钟时间算吞吐)

用同一计时窗口内的有效 token 数除以耗时；集群总吞吐再除以实际卡数，得到每卡吞吐。

## 显存账本

> OOM | 显存不足 | optimizer state

[阅读正文](../chapters/foundations.md#计算每张卡的常驻显存)

分别统计参数、梯度、优化器状态、激活和临时缓冲；训练能否放下取决于同一时刻的峰值。

## DP / DDP

> 数据并行 | data parallel | distributed data parallel

[阅读正文](../chapters/data-parallel.md#一个梯度为何要在两张卡上相加)

数据并行让模型副本处理不同样本，再合并参数梯度。全局 token 平均还需对齐有效标签数与归约缩放。

## ZeRO / FSDP

> 状态分片 | fully sharded data parallel

[阅读正文](../chapters/data-parallel.md#zero-3-与-fsdp-怎样按需恢复一层)

按阶段分片优化器状态、梯度和参数。全参数分片在计算前恢复所需权重，计算后按策略重新分片。

## TP

> 张量并行 | tensor parallel

[阅读正文](../chapters/model-parallel.md#两张卡手算-columnrow)

张量并行拆分层内矩阵：按输出特征分工后拼接，按输入特征分工后归约同一输出坐标的部分和。

## SP

> 序列并行 | sequence parallel

[阅读正文](../chapters/model-parallel.md#sp-的前后向和字节数)

Megatron 序列并行借用 TP 组，在逐 token 算子之间按序列保存激活，在线性投影边界配合 AllGather 与 ReduceScatter。

## CP

> 上下文并行 | context parallel | 长上下文

[阅读正文](../chapters/model-parallel.md#四条路径如何得到同一个输出)

上下文并行把一条序列的激活分给多个 rank。注意力须交换或汇总远端历史，并在反向把梯度归还原位置。

## PP / VPP

> 流水线并行 | pipeline parallel | 气泡 | bubble

[阅读正文](../chapters/model-parallel.md#从时间线读出气泡和激活峰值)

流水线并行沿模型深度分层，级间传激活与梯度。虚拟流水让同一设备持有多段层，调度同时影响气泡和激活峰值。

## EP / ETP

> 专家并行 | expert parallel | expert tensor parallel

[阅读正文](../chapters/expert-parallel.md#用-etp-切分一个专家)

EP 将不同专家放到不同设备；ETP 再切分单个专家的矩阵。派发、回程和负载偏斜都影响整步时间。

## GTP / MoT

> XLM GTP | 分片权重聚合 | mixture of transformers

[阅读正文](../chapters/parallel-layout.md#两张卡如何共同持有一张矩阵)

XLM GTP 持有权重分片，执行时按需聚合，梯度再归约回分片。MoT 的理解与生成分支须核对空输入、多步更新和缓冲寿命。

## GEMM

> 矩阵乘 | matmul | linear | 线性层

[阅读正文](../chapters/operators.md#从形状推出线性层)

矩阵乘 Y=XW。前向按输入通道求和，反向分别计算输入梯度 GWᵀ 与权重梯度 XᵀG。

## RMSNorm / LayerNorm

> 层归一化 | 均方根归一化 | normalization

[阅读正文](../chapters/operators.md#归一化的两种反向)

RMSNorm 用本行均方根缩放；LayerNorm 还先减均值。两者共享行内统计量，但反向公式不同。

## SwiGLU

> SiLU | 门控前馈 | gated MLP

[阅读正文](../chapters/architectures.md#前馈支路swiglu)

同一输入产生 gate 与 up 投影，输出为 SiLU(gate) 与 up 的逐元素乘积；反向沿乘积法则回到两支。

## RoPE

> 旋转位置编码 | rotary position embedding

[阅读正文](../chapters/architectures.md#注意力支路qkvrope-与逐行-softmax)

旋转位置编码在头内的通道对上按位置旋转向量；反向用转置旋转将梯度送回原坐标。

## Softmax

> 归一化指数 | normalized exponential

[阅读正文](../chapters/architectures.md#softmax)

将分数变成和为一的权重。稳定实现先减最大值；反向需用本行的概率与上游梯度做一次加权归约。

## 词表并行交叉熵

> cross entropy | vocab parallel | chunked CE

[阅读正文](../chapters/model-parallel.md#分片词表交叉熵的归约)

词表分片时先合并全局最大值与指数和，再取目标词分数；反向在目标所属分片减去标签贡献。

## AdamW

> 优化器 | optimizer | weight decay | 权重衰减

[阅读正文](../chapters/foundations.md#adamw-的状态更新)

保存梯度的一阶矩、二阶矩及步号，做偏差校正和自适应更新，并单独施加解耦权重衰减。

## FlashAttention

> FA2 | FA3 | FA4 | flash attention

[阅读正文](../chapters/attention.md#flashattention-四代如何迁移瓶颈)

分块计算注意力并用在线 softmax 合并结果，减少大概率矩阵的显存读写；反向可利用保存的统计量复算。

## Online Softmax / LSE

> 在线 softmax | logsumexp

[阅读正文](../chapters/attention.md#online-softmax-与反向复算)

分块维护最大值、指数和与加权输出，以统一尺度合并各块；LSE 是反向恢复概率所用的归一化统计量。

## CUDA / Triton

> CTA | thread block | program | 线程块

[阅读正文](../chapters/operators.md#线程块与-triton-program-怎样覆盖数据)

把张量工作分给线程块或 Triton program，再检查线程、warp、寄存器、共享内存和访存布局。

## Swizzle / Bank 冲突

> 共享内存 | shared memory | bank conflict

[阅读正文](../chapters/operators.md#同一个转置-tile-的-padding-与-xor-swizzle)

共享内存按 bank 服务访问；Padding 或 XOR Swizzle 改变物理地址分布，减少同轮访问的冲突。

## Roofline

> 算术强度 | arithmetic intensity | memory bound | compute bound

[阅读正文](../chapters/operators.md#资源上限与-roofline)

用 FLOPs/字节表示算术强度，以计算峰值和内存带宽估计性能上限，再用实测时间线定位瓶颈。

## BF16 / FP8 / FP4

> 混合精度 | mixed precision | 量化 | quantization

[阅读正文](../chapters/precision.md#量化尺度怎样决定码值)

低精度改变表示范围、舍入误差与传输量。核对量化尺度、累积精度、矩阵布局和多步参数更新。

## AllReduce

> AR | 全归约 | 全规约 | all-reduce

[阅读正文](../chapters/communication.md#allreduce-如何让每个副本获得同一份和)

把各 rank 对相同坐标的贡献归约，并把结果交给每个 rank；求和语义的可微反向同样归约输出梯度。

## AllGather

> AG | 全收集 | all-gather

[阅读正文](../chapters/communication.md#allgather让每个进程拿到完整拼接结果)

按来源顺序拼接分片，让每个 rank 获得完整结果；其一般可微反向将对应梯度相加并散回源分片。

## ReduceScatter

> RS | 归约散发 | reduce-scatter

[阅读正文](../chapters/communication.md#reducescatter求和后每个进程只留一块)

先对相同坐标求和，再让各 rank 只保留结果的一段；等分片 SUM 语义的反向为 AllGather。

## AllToAll

> A2A | 全交换 | all-to-all

[阅读正文](../chapters/communication.md#alltoall按目的地交换不同的数据块)

每个源按目的 rank 发送不同数据块。反向沿原路由送回梯度；变长时还须交换分割长度与排列。

## Ring / Tree

> 环算法 | 树算法 | collective

[阅读正文](../chapters/communication.md#何时-ring-更好)

环与树用不同的步骤和依赖组织集合通信；消息大小、启动成本、带宽及共享网卡影响实际选择。

## MoE

> 混合专家 | mixture of experts | 路由 | router

[阅读正文](../chapters/moe.md#同一-token-如何走不同参数)

路由器为每个 token 选少量专家，派发后各专家执行，再按槽位归还并加权合并。总参数量与活跃计算量分别记账。

## MLA

> 多头潜在注意力 | multi-head latent attention

[阅读正文](../chapters/deepseek.md#v2mla-低秩状态与投影吸收)

多头潜在注意力通过低秩状态表示历史 KV；查阅状态维度、投影吸收，以及位置分支如何参与打分。

## DSA

> DeepSeek sparse attention | 稀疏索引

[阅读正文](../chapters/deepseek.md#v32dsa-的分数可见性与训练迁移)

用索引器选出当前 query 要访问的历史位置；核对稀疏分数、因果和文档可见性，以及训练迁移的边界。

## CSA / HCA / SWA

> compressed sparse attention | 滑动窗口 | sliding window attention

[阅读正文](../chapters/deepseek.md#v4csahcaswa-与-mhc)

对照压缩历史与滑动窗口的可见范围，检查两路输出如何归一化，以及 mHC 怎样混合残差流。

## CSA2 / CED

> 压缩状态 | 压缩解码 | 状态所有权

[阅读正文](../chapters/deepseek.md#v41ced-与-csa2-的状态所有权)

沿分组压缩、缓存保存和查询使用追踪状态所有权，核对压缩状态与原始 token 之间的映射。

## Gated DeltaNet

> GDN | 门控 DeltaNet | 线性注意力

[阅读正文](../chapters/qwen.md#qwen3-nextgated-deltanet-的状态与两-chunk-手算)

用门控递推状态保存历史，通过写入规则更新状态；两 chunk 算例检查跨边界状态和反向依赖。

## QSA

> Qwen sparse attention | 索引压缩

[阅读正文](../chapters/qwen.md#flash-nextqsa-压缩的是索引)

用索引器选择历史位置，区分索引压缩与主注意力所读取的 K/V；再核对 CP 下的通信路径。

## NVLink / PCIe / IB / RoCE

> InfiniBand | RDMA | 网络拓扑 | 带宽

[阅读正文](../chapters/communication.md#每一段带宽用同一个方向计算)

区分 GPU 互联、GPU 到网卡和跨机网络；统一单向字节率，沿共享链路核算实际带宽。

## Timeline / 关键路径

> trace | profiler | 时间线 | profiling

[阅读正文](../chapters/performance.md#从-trace-还原一条关键路径)

从参数更新完成时刻回溯最晚前驱，结合计算、通信、排队与事件等待，定位真正限制整步的依赖。

## 通信重叠

> overlap | 通信暴露 | exposed communication

[阅读正文](../chapters/optimization.md#从第一位消费者量出通信暴露)

通信发起早不等于被隐藏。找到通信结果的第一位消费者，量出无法被独立工作覆盖的等待。

## 重算 / Offload

> recompute | activation checkpointing | 激活检查点 | 卸载

[阅读正文](../chapters/optimization.md#同一份门控层输入怎样保存或重放)

重算用额外计算换激活存储；卸载把存储移到其他设备。选择时同时核对存活期、回取时间与整步峰值。

## Rollout / Agent

> 轨迹 | 工具调用 | 智能体 | trajectory

[阅读正文](../chapters/agent-rollout.md#201-agent-轨迹采集rollout从单次交互到批量调度)

采样模型动作，执行工具并收集环境观察。训练记录须保留真实前缀、动作 token、行为概率、奖励和权重版本。

## PPO

> 近端策略优化 | proximal policy optimization

[阅读正文](../chapters/rl.md#ppo从策略梯度到-clipped-surrogate)

用奖励与价值预测计算优势，再以当前策略相对冻结旧策略的概率比构造裁剪目标；动作、掩码和归约分母须一致。

## DPO

> 直接偏好优化 | direct preference optimization

[阅读正文](../chapters/rl.md#dpo从偏好概率得到训练目标)

从同题的偏好回答对构造训练目标，比较策略与参考模型对优选、劣选回答的相对概率。

## GRPO

> 组相对策略优化 | group relative policy optimization

[阅读正文](../chapters/rl.md#grpo-怎样比较同题回答)

比较同题多次回答的奖励，形成组相对优势。轨迹拆成多行时仍需明确原尝试归属和损失权重。

## Checkpoint 转换

> 权重转换 | loader | converter | HF MCore

[阅读正文](../chapters/adaptation.md#232-权重转换算子对齐与数值验收-sop)

按全局参数坐标检查键名、形状、分片、轴顺序和分支映射，再用固定输入验证装载后的实际计算。

## 训练适配 / Smoke

> 新模型接入 | 冒烟测试 | 精度验收

[阅读正文](../chapters/training-onboarding.md#242-从-cpu单卡到多机对齐失败案例与恢复)

从静态与 CPU 检查、单卡或最小拓扑参考，逐步到并行轴验证、整网多步精度和稳态性能验收。

## Agent 沙箱 / 代理

> sandbox | NO_PROXY | 网络诊断

[阅读正文](../chapters/rl-onboarding.md#253-沙箱网络代理评分故障与重试去重)

按环境创建、生成请求、工具执行、评分与入队逐段计数，区分代理隧道、TLS、应用响应与轨迹接收问题。
