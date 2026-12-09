# 第 23 章 · 新模型接入方法论与验收标准

新模型的权重已经载入，所有张量形状都对，为什么换到另一套训练框架后，第一步的损失就变了？也可能第一步的前向结果吻合，更新一次后才出现差异。要找出原因，需要从同一条样本出发，认清它经过哪些层、读到哪些权重，以及梯度最后交给谁更新。本章沿这条路径讨论并行选型、数值验收和三种训练栈的接入边界。

## 23.1 计算图差异分析与并行选型

拿到发布目录，先把同一份样本、配置和权重交给参考实现。它们回答的问题不同。配置和源码决定建哪些层，权重决定每层从什么数值出发，tokenizer、模板与 processor 决定模型看见哪些位置、在哪里计算损失。把这些关系记下来，后面才能区分模型算错了还是两端喂入了不同的东西。

### 先判断“新”在哪里

先固定任务范围，例如纯文本 SFT、从发布权重继续训练、保存原生 Checkpoint。若还要支持图文输入、导回发布格式或给生成服务用，就把这些路径列入验收范围。产品名、HF `model_type`、训练前端的注册键和后端模型名可以不同，应逐一对应到实际加载的类。

1. **读配置，列出全局层表。** 从 `config.json` 记录层型、头数和头宽、专家总数与每 token 的入选数、共享参数及辅助分支。有逐层配置时按层号读取。只给出间隔等规则时，沿参考源码确认默认值、起始层和例外，再生成层表。
2. **读权重，核对每类层需要的参数。** 从权重文件或索引提取键、形状、dtype 与所在文件，区分全局层号、专家号和投影名称。发布文件的分包只描述参数存在哪里。训练时每个 rank 应取哪些坐标，需要由目标布局另行决定。
3. **沿参考前向，找出新数据流。** 对每种层追一条样本，记录输入输出、读取的历史、训练时保存的中间量、状态何时更新或清零。两个形状相同的注意力层，可能分别读取逐位置 KV 和按头维护的递推状态。用同一个层规格装载，它们仍可能悄悄走成同一条路径。

拿这张层表与目标后端对照。输入编码不同，先改模板或数据适配器。计算、布局和梯度规则都相同，可以直接复用模块。若只是配置名、参数排列或层型组合不同，就在配置解析、权重映射或层规格处适配。若参考层需要后端尚未提供的状态更新、跨卡依赖或反向规则，先补最小可对照的实现，再判断是否值得写融合内核。

| 契约 | 要交给下一步的证据 |
|---|---|
| 输入 | 可重放的 token、位置、可见范围、标签及忽略位置。多模态还包括占位符与特征的对应关系 |
| 结构 | 逐个全局层的层型、参数清单、共享关系和状态接口 |
| 数值 | 源参数的逻辑坐标、目标位置，以及同输入下可对照的前向和梯度 |
| 分布式 | rank 持有的参数、token 与状态，通信前后的布局，以及梯度如何回到持有者 |
| 训练 | 固定训练目标下的多步参数更新，以及保存重启后续跑同一批的结果 |
| 性能 | 数值通过后，在规定的工作量和拓扑下量得的整步耗时、吞吐与峰值显存 |

### 并行选型从哪个约束开始

先固定一个可手算的小输入，建立单卡或最小拓扑参考。再给目标输入列出每卡的常驻状态、激活、临时缓冲和通信量。根据第一个超出的预算选并行轴。

- 多个副本的权重、梯度和优化器状态占满显存，先看 [ZeRO/FSDP 的分片范围](data-parallel.md#72-zero-123-与-fsdp优化器状态梯度和参数分片)。
- 单层投影过大，检查张量并行的切分坐标以及是否满足头数、专家数和内核限制。若主要是层堆栈太深，检查流水线的切层和最慢 stage。[模型切分](model-parallel.md)
- 单条序列仍过长，先查该层保留完整 KV、稀疏历史还是递推状态，再选择支持相应跨段依赖的 CP 路径。[CP 的跨卡历史与负载](model-parallel.md#82-cp跨卡历史因果负载与变长调度)
- 专家参数和路由载荷占主导时，分别算专家归属、单专家矩阵和最热设备的负载，判断是否需要 EP 或 ETP。[专家并行](expert-parallel.md)

每加一轴，把其他条件固定，先对齐这一轴引入的张量切片、通信和梯度，再对比目标拓扑上的峰值与整步时间。

估算时问一句：峰值那一刻，究竟有哪些数据同时留在最忙的卡上？考虑 FSDP 时，把临时聚合的完整参数和仍然活着的激活一并计入。考虑 TP 时，逐层核对头组、融合投影、矩阵尺寸和集合通信。例如只有两个 KV 头时，若候选 TP 度数为四，就先查后端允许复制 KV 头还是要求整除，并按实际布局重算显存和流量。考虑 PP 时按各层型的计算量、激活和边界传输估每段耗时，再检查实际的最慢段、全局层号与共享参数。

切序列时，要让同一个后端为每种层保留原本的跨段依赖。全注意力要读对可见的 K/V，稀疏注意力还要核对候选历史的范围与索引。对递推注意力，检查跨段状态和短卷积历史怎样传递，或后端是否通过交换布局让同一组头看到完整序列。验收用既跨 rank 又含文档边界的样本，对照边界两侧的输出、状态和梯度。

若是 MoE，EP 可减少每卡常驻的专家参数，收益还要看派发后的计算量落在哪张卡。用代表性路由统计各卡收到的任务、跨机字节数和最慢卡耗时，同时核对同一个 token 的多路输出能否回到原位置、梯度是否归到正确专家。把这些结果与显存预算和实际链路放在一起，才能判断应该改变专家放置、继续切单个专家，还是保留当前布局。

## 23.2 权重转换、算子对齐与数值验收 SOP

末尾 logits 偏了，先查哪个张量？如果输入、权重、计算精度和并行度同时变，最后的差值很难解释。每次只改变当前要验证的环节，并保存上一轮通过的输入和参考结果。

:::flow 一次模型适配的依赖顺序
固定参考发布件与精度 > 样本编码、逐层结构与权重映射 > 小算子前反向 > 模型逐层数值与首次偏差 > 多卡多步与恢复 > 稳态性能与回归
:::

### 权重分片实例：先确定坐标，再确定存储顺序

以 4 个 Q 头、2 个 K 头、2 个 V 头、TP=2 为例，每两个 Q 头共用一组 K/V。HF 线性层权重常按 `[out, in]` 存储。沿输出侧的头维分组切分时，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 应拿 `Q2,Q3,K1,V1`。本地融合内核的槽位顺序还要单独核对。

用一组教学数据检验切片。暂把每个头和输入都缩成一维，Q 行依次填 10、11、12、13，K 行填 20、21，V 行填 30、31，省略偏置。输入取 1 时，rank 0 的四个投影应为 `[10,11,20,30]`，rank 1 应为 `[12,13,21,31]`。如果把 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两卡还是各有四行，但 rank 0 会读到 `[10,11,12,13]`，rank 1 会读到 `[20,21,30,31]`。若导出只是按 rank 把这两份错误分片接回去，源张量照样能逐值复原。验收要另存一条绕过转换器的参考投影，才能察觉这类错误。

实际映射表应把全局层号、源键、逻辑轴和范围、目标模块、本地槽位及持有 rank 对起来。头内通道、RoPE 配对、偏置、词表 padding、共享参数和量化尺度也各自有坐标。逐 rank 查切片有没有漏、重或错序，特意复制的区段则检查它的复制及梯度同步规则。PP 的层号、EP 的专家号、TP 的矩阵轴是不同坐标。FSDP/ZeRO 若只切存储，可将各片聚合回逻辑参数再对照。[第 24 章的门控投影分片算例](training-onboarding.md#从全局权重追到每张卡的行号)

### 所有组合都按同一顺序验收

**1. 固定一份可以重放的参考。** 记录发布权重与 tokenizer/processor 的 revision、参考和目标代码版本、实际后端、算子版本、训练目标和初始状态。保存原始样本、编码结果及微批顺序，并固定前向、反向、累加和归约各处的精度。用高精度小实现检验语义，用同精度参考衡量候选实现的误差。初查时可关掉 dropout 等随机分支，验收目标配置时要重新覆盖它们。

**2. 检查送进模型的内容。** 逐项比对 token、位置、可见范围、标签偏移、忽略位置和 packing 边界，再核对层型、参数形状、dtype、共享关系和实际装载值。对确实要新增、忽略或复制的权重显式登记。直到输入和权重都能按同一逻辑坐标比较，才进入算子验收。

**3. 用小输入单验算子前反向。** 用简单的参考运算，给两端同样的输入、权重和上游梯度，比较输出、输入梯度和参数梯度。沿用上面的 rank 0 投影，给四个输出的上游梯度 `[1,0,0,2]`，输入梯度应为 $1\times10+2\times30=70$，四行权重的梯度应为 `[1,0,0,2]`。若误将 V0 输出从计算图中断开，前向值仍是 30，输入梯度却只剩 10，V0 权重也收不到这一路梯度。实际算子再用能触发因果边界、状态清零、跨段历史或专家归并的最小样本，分别检查它承诺支持的路径。

前向 FP8、反向 BF16 时，先按指定的 FP8 格式、缩放粒度、舍入、饱和及累加规则对照前向。再用同一上游梯度，按反向实际取用的操作数构造参考，检查输入和权重梯度。保存高精度原值与保存量化值后再反量化会得到不同的反向操作数。记录累加和归约精度，并以实际 kernel 或数据类型确认走到了指定路径。[Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

**4. 拼回模型，按同一口径对比。** 用同一批输入比较注意力、递推状态、路由、残差等观测点，再看同一词表坐标的 logits、loss 和梯度。语言模型 loss 要对齐预测位置、损失分子和分母，尤其是各微批和各 rank 的有效监督 token 数不同时。

比较前声明检查位置、指标和过线条件。本应有限的张量先查 NaN 和 Inf，token ID、监督掩码、参数来源坐标等离散量逐项比较。浮点量可同时报告最大绝对误差和相对误差，近零值用绝对误差判定。相同设置重复运行可测出非确定性波动，不同归约顺序也可能改变末位。先用这些观察和训练对梯度、更新的敏感性定各项容差，再评估候选结果。路由选择可先固定分数核对索引规则，再检查实际低精度下接近平局的选择变化及其影响。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**5. 沿计算顺序找到首次偏差。** 先比较各层边界，找到第一个超差的位置后，给两端的这一层都喂同一份参考激活，再细查中间量。若 QKV 投影已偏，查源行和本地槽位。若投影吻合、位置处理后才偏，查位置索引和 RoPE。前向与 loss 均吻合而梯度先偏时，固定上游梯度重验该子图，再查归约和累积。

**6. 从最小拓扑扩到多卡和多步。** 每次加一个并行轴，保持全局样本和训练目标，按逻辑坐标还原或归并局部激活、梯度和参数后再比。先验各轴，再验目标组合。用至少两次连续更新检查每步的梯度、参数增量与优化器状态。模型太大时，可以先在小配置覆盖每种层型和关键边界，再用能容纳完整模型的最小拓扑验正式权重。小配置通过只覆盖实际跑到的子图。

**保存与恢复要做同一下一批。** 第一次更新完成后保存模型、优化器、调度器、随机状态和数据游标，以及方案实际使用的精度状态。一路继续运行，另一路重启，让两路从各自的数据加载器取下一批。先确认取到的是同一批，再比较前向、梯度、参数增量和恢复后的优化器状态。如果梯度相同而更新不同，先查步数、学习率和优化器矩。图中每步只有一个微批。有梯度累积时，比较两路完整的下一次更新。[第 24 章的逐级对齐与恢复](training-onboarding.md#242-从-cpu单卡到多机对齐失败案例与恢复)

**7. 从数值通过的版本建立性能 Baseline。** 固定代码、模型、样本长度分布、全局批量、有效 token 口径、精度和拓扑，在预热后用相同的稳态窗口比较。一次只改一个条件，记录实际命中的内核、整步耗时、有效 token/s、各 rank 的峰值显存和时间线。一个 kernel 提速，若新增的布局转换或通信等待抵消了收益，整步吞吐就不会随之提高。优化后按影响范围重跑前反向、多步或恢复检查，再更新性能记录。[第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径)

RL 把同一方法延伸到训练端与采样端。固定前缀和动作，比较相同口径的逐 token Logprob。更新后再验证 rollout 副本读到的新权重及缓存版本。[第 25 章的训练与生成对齐](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob) · [权重发布闭环](rl-onboarding.md#252-两轮训练与权重发布闭环)

## 23.3 三种训练栈的职责划分与接入案例

### 三种组合怎样分工

同一份 HF 权重在不同训练栈里经过的路径不同。遇到偏差，先找到负责产生这份张量或状态的组件。例如，监督 token 不对就回查模板与 data loader，某层权重错位就回查模型定义和映射，恢复后下一批数据不一致就检查训练器和数据游标。

| 职责 | Qwen3-Next · Swift + Bridge + Megatron Core | Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据、模板与目标 | ms-swift 负责模板、编码与 SFT 入口 | ms-swift 编码，自建适配器交给 TorchTitan，recipe 配置 loss | HF tokenizer 和模板，TRL `SFTTrainer` 管样本、监督位置和训练循环 |
| 模型与权重 | mcore-bridge 组装层、映射 HF 配置和权重，复用 Megatron Core 模块 | TorchTitan 定义模型、规格和切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 按 HF 配置加载原生模型，PEFT 挂载 LoRA 并管理 adapter 权重 |
| 分布式执行 | Megatron Core 调度前反向及 TP、PP、EP 通信 | TorchTitan 编排 PyTorch FSDP2，按需组合其他并行轴 | Trainer 经 Accelerate 接 DeepSpeed，ZeRO 按阶段分片 |
| 训练状态 | Swift 的 Megatron 训练器调用 Core 分布式 checkpoint，Bridge 可另导出 HF 权重 | TorchTitan checkpointer 保存训练状态，自建 data loader 需能恢复数据游标 | Trainer 记录训练进度并配合 DeepSpeed 持久化分布式状态，PEFT 保存可发布的 adapter |

下面的命令用于说明入口和参数归属，均按链接中的公开源码核对。三套组合在这里均未做 GPU 端到端运行。实际接入时记录模型 revision、各包版本或 commit、PyTorch/CUDA 和算子依赖，并以匹配版本的参数解析和启动日志为准。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

Qwen3-Next-80B-A3B-Instruct 的发布配置声明 `qwen3_next`、48 层、每四层一层全注意力，以及 512 个路由专家、每 token 选 10 个。先用 Swift 的 `qwen3_nothinking` 模板对照一个短对话的 token、角色边界和标签。Thinking 版本另有模板。该模型注册要求 Transformers 4.57 或更新版本。所引 Swift 版本的 Quick Start 列出 Megatron Core 0.18 至 0.21（不含 0.21）、mcore-bridge 1.6.5 及以上、Transformer Engine 2.3 及以上。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 模型注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md)

**Bridge 决定每层怎么建、权重怎么进。** 配置解析器把 `num_key_value_heads` 变成 `num_query_groups`，把 `full_attention_interval` 映射为 `linear_attention_freq`。据全局层号构造 GDN 和全注意力，确保 PP/VPP 本地层列表合起来仍与参考顺序一致。分别核对 GDN 投影、带输出门控的全注意力投影、路由器和专家权重，再按 TP 头、EP 专家和 PP 层核对归属。记录实际选中的 GDN 实现及 MTP（多 token 预测）是否参与训练，参考端也采用同一目标。能用 Core 已有模块拼出相同语义时，改动集中在 Bridge 的注册和映射。 [Bridge 配置解析](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge Qwen3-Next Loader 与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

**从已有入口启动，再用分层证据验收。** Swift 有该模型的官方 Megatron LoRA 示例，包含 packing 的版本要求。这里保留 BF16 全参 SFT 的命令骨架，`$HF_MODEL` 指向固定 revision 的 HF 快照。Swift 在未指定 `--mcore_model` 时通过 Bridge 装载 HF 权重。先用保留两种注意力和 MoE 的缩小配置验路径，再用发布模型验证真实映射。80B 全参训练的设备数、并行度和批量需按第 23.1 节估算。 [官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh) · [参数定义](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py) · [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py)

```bash
NPROC_PER_NODE="$LOCAL_GPUS" megatron sft \
  --model "$HF_MODEL" --dataset "$SFT_DATA" \
  --bridge_backend mcore-bridge --template qwen3_nothinking \
  --tuner_type full --bf16 true --save_safetensors false \
  --tensor_model_parallel_size "$TP" \
  --pipeline_model_parallel_size "$PP" \
  --expert_model_parallel_size "$EP" \
  --micro_batch_size "$MBS" --global_batch_size "$GBS" \
  --lr "$LR" --train_iters 3 --save_steps 2 --output_dir ./qwen3-next-sft
```

验收时先对照各类层的 GDN 状态、Q/K/V 及路由结果，再对照更新和恢复。用相同拓扑和同一份非流式数据，设置 `--mcore_model` 指向第 2 步的 Core Checkpoint、`--finetune false` 继续训练，检查已消费样本数和第 3 步实际读到的样本。上面的命令只保存原生格式。需要 HF 权重时，再启用 Bridge 导出并单独核对装载。 [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py)

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

Qwen3.5-9B 的发布配置同时包含 `text_config` 与 `vision_config`。32 个文本层按三层 GDN、一层全注意力重复。TorchTitan 的 `9B` 规格构造纯文本 decoder，`9B_mm` 才加入视觉塔。`state_dict_adapter.py` 根据 HF 权重索引识别 `model.language_model.*`，纯文本规格映射其中的 decoder 权重。核对被排除的视觉键与未训练的附加模块。这里只有纯文本 SFT 的接入方案，图文数据还需要核对图像占位符、视觉特征和位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

**要补的是 Swift 到 TorchTitan 的数据接口。** Swift 负责模板和监督位置。适配器把编码结果整理成 TorchTitan 的训练微批次，保留 token、位置、忽略标签与文档边界，并实现数据迭代状态的保存和恢复。先用两段短对话逐位置确认「这个 logit 预测哪个 token」，避免因果标签被移位两次。启用 packing 后再验句首和跨样本位置，确保全注意力和 GDN 各自按边界隔离。 [微批输入类型](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py) · [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py)

**recipe 同时确定模型和分片。** 在自建的 `your_recipes.qwen35` 中先定义 `ParallelismConfig(data_parallel_shard_degree=N)`，再调用 `build_model_config("9B", parallelism=parallelism)`。返回的 `Trainer.Config` 指定 Swift 数据适配器、loss、训练步数及 checkpoint，第一次从 HF 加载时设置 `hf_assets_path` 与 `checkpointer.initial_load_in_hf`。先用单卡或能运行的最小拓扑对齐，再扩大 FSDP2 分片。FSDP2 沿数据并行 mesh 分片训练状态，只有额外启用 TP 才按头切 GDN 投影。TorchTitan 有模型和入口，此次核对的上游未提供 `9B` 的端到端验收 recipe，以下模块和函数需自行实现。准备环境时按该提交的安装文档匹配 Python、PyTorch nightly 和模型依赖。 [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)

```bash
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft \
  ./run_train.sh --print-config
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft \
  ./run_train.sh
```

单机使用时让 `NGPU` 匹配 recipe 的并行度乘积。打印配置后，依次验收 HF 装载覆盖率、FSDP2 前后的 loss 和全局梯度、数据状态恢复后的下一微批及更新。支持另外一条 TP 或 CP 路径时，对该拓扑单独复验。

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

Qwen3-0.6B 的发布配置声明 `qwen3` 且共享词嵌入与输出权重。Transformers 已有 `Qwen3ForCausalLM`，先用 HF 原生类检查装载覆盖率与一次前向。遇到尚未支持的架构，要在模型层补配置类和 `AutoModelForCausalLM` 的注册，再接训练器。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Qwen3 模型源码](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [Transformers 自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

**先验监督位置和可训练参数。** TRL 的 `assistant_only_loss` 需要能标出 assistant 位置的训练模板。此处的 TRL 版本能为识别到的 Qwen3 模板换入训练模板，仍应检查实际 mask 是否覆盖预期回复及 `<|im_end|>`。PEFT 的 `all-linear` 会选择线性层，对 `PreTrainedModel` 会排除输出层。打印实际挂载名单，检查有监督 token 的批次能更新预期 adapter。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md) · [PEFT LoRA 配置](https://huggingface.co/docs/peft/package_reference/lora)

**把分片配置交给 Trainer。** `ds_zero2.json` 设 `zero_optimization.stage` 为 `2`，`bf16.enabled`、`train_micro_batch_size_per_gpu`、`gradient_accumulation_steps`、`train_batch_size` 设为 `"auto"`，由 Trainer 按训练参数填充。下面用公开对话集展示两卡短步的参数，`--nproc_per_node` 交给 torchrun。该 TRL 提交要求 Accelerate 1.12.0、Transformers 4.56.2、PEFT 0.18.0、DeepSpeed 0.18.6 或更高版本，启用 DeepSpeed 时还要避开依赖表排除的 Transformers 5.1.0 和 5.25.0。 [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed)

```bash
trl sft --nproc_per_node 2 \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --model_revision c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset_name trl-lib/Capybara \
  --use_peft --lora_target_modules all-linear \
  --assistant_only_loss true --eos_token '<|im_end|>' \
  --deepspeed ds_zero2.json --dtype bfloat16 --bf16 true \
  --max_length 1024 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 --learning_rate 2e-4 \
  --max_steps 20 --save_strategy steps --save_steps 10 --output_dir ./qwen3-sft
```

ZeRO-2 分片优化器状态和梯度，参数仍在数据并行 rank 上复制。对照同一全局批量的更新，用 `checkpoint-10` 验证恢复后数据进度与下一步更新。另将 PEFT adapter 加载到同一 revision 的基座，核对启用及合并后的输出。若参数本身成为显存瓶颈，再按第 23.1 节评估 ZeRO-3 及其通信开销。 [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html)
