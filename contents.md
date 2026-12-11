# 全书目录

从手算一次参数更新出发，沿张量走过模型架构、分布式和 GPU 内核。再跟着一条请求理解推理服务，走到预训练、微调、Agent RL 和工程调优。

## Part 1 · 基础篇（Foundations）

用同一批小数字算完前向、反向和更新，先约定批量、吞吐、利用率与显存的计数口径，再拆解一层 Transformer。

- [第 1 章 · 一次完整的训练迭代](chapters/foundations.md)
- [第 2 章 · 基础模型结构与计算图解剖](chapters/architectures.md)

## Part 2 · 模型架构演化篇（Architecture Evolution）

看懂新模型时，先找出它改了哪段计算，再算新增的参数、数据和历史状态。第 5 章的六个案例页可以按家族单独查阅。

- [第 3 章 · MoE 架构演进与容量管理](chapters/moe.md)
- [第 4 章 · 注意力机制变体与上下文扩展](chapters/attention-variants.md)
- [第 5 章 · 前沿模型谱系盘点与多模态](chapters/model-variants.md)
  - [DeepSeek 案例](chapters/deepseek.md)
  - [Qwen 案例](chapters/qwen.md)
  - [GLM 案例](chapters/glm.md)
  - [MiniMax 案例](chapters/minimax.md)
  - [Kimi 案例](chapters/kimi.md)
  - [U1 案例](chapters/u1.md)

## Part 3 · 分布式与宏观扩展篇（Distributed & Scaling）

先用两张卡算懂通信，再决定怎样切分数据、模型状态、层与专家。最后把并行组放回实际的设备和链路。

- [第 6 章 · 通信原语、拓扑与底层网络](chapters/communication.md)
- [第 7 章 · 数据并行与状态切分](chapters/data-parallel.md)
- [第 8 章 · 模型切分：张量、序列、上下文与流水线并行](chapters/model-parallel.md)
- [第 9 章 · 专家并行与 MoE 路由调度](chapters/expert-parallel.md)
- [第 10 章 · 多维并行布局与权重生命周期](chapters/parallel-layout.md)

## Part 4 · 算子与微观执行篇（Operators & CUDA）

先认识 GPU 的计算单元和存储层级，再看一行矩阵乘、归一化或注意力怎样落到线程、内存和指令上。

- [第 11 章 · 训练硬件架构与物理底座](chapters/hardware.md)
- [第 12 章 · 基础算子实现与反向显存管理](chapters/operators.md)
- [第 13 章 · 注意力内核与长序列优化](chapters/attention.md)
- [第 14 章 · 低精度训练与量化算子](chapters/precision.md)

## Part 5 · 推理服务篇（Inference & Serving）

沿一条请求走完预填充和逐 token 输出，分清缓存、排队和通信各花多少时间，再用同一负载比较部署方式。

- [第 15 章 · 生成流程与 KV Cache](chapters/generation.md)
- [第 16 章 · 推理通信、路由与容量规划](chapters/16-inference-systems.md)

## Part 6 · 训练范式篇（Training Paradigms）

从原始语料、带答案的样本、偏好对到在线采样，依次核对数据从哪来、损失在哪些位置计算、训练怎样恢复。

- [第 17 章 · 预训练（PT）与持续预训练（CPT）](chapters/pretraining.md)
- [第 18 章 · 监督微调（SFT）](chapters/finetuning.md)
- [第 19 章 · 离线偏好优化与在线强化学习](chapters/rl.md)
- [第 20 章 · 外部 Agent 轨迹采集与异步训练](chapters/agent-rollout.md)

## Part 7 · 系统调优与工程实战篇（Performance & Engineering）

从可复现的训练基准查到关键路径，估算规模扩展的收益，再用固定输入、多步更新和恢复实验验收新模型。

- [第 21 章 · 性能 Profiling 与瓶颈定位](chapters/performance.md)
- [第 22 章 · 系统级优化与规模外推](chapters/optimization.md)
- [第 23 章 · 新模型接入方法论与验收标准](chapters/adaptation.md)
- [第 24 章 · 预训练与微调的新模型接入实战](chapters/24-training-onboarding.md)
- [第 25 章 · RL 训练实战与外部 Agent 联调](chapters/rl-onboarding.md)

## 附录 A · 实验与案例（Labs & Case Studies）

- [附录 A · 实验与案例](chapters/labs.md)

## 附录 R · 知识点速查（Quick Reference）

- [附录 R · 知识点速查](chapters/reference.md)
