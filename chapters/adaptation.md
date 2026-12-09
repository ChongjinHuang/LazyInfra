# 第 23 章 · 新模型接入方法论与验收标准

把一个模型移到另一套训练框架，权重可能顺利载入，损失却从第一步就偏了。也有些差异要等更新一次才出现。沿着同一条样本追踪它经过的层、读到的权重和梯度的去向，就能判断该改哪一层，以及改完该怎么验。

## 23.1 计算图差异分析与并行选型

拿到发布目录，先用一组固定样本在参考实现里跑通配置、权重和输入处理。它们回答的问题不同。配置和源码决定建哪些层，权重给出各层的初值，tokenizer、模板与 processor 决定模型看见哪些位置、在哪里计算损失。这份参考记录能帮助区分计算偏差和输入差异。

### 先判断“新”在哪里

先定任务范围。纯文本 SFT 可以从发布权重继续训练，并以保存和恢复原生 Checkpoint 为交付目标。图文输入、导回发布格式、接入生成服务各有独立的验收路径，按实际需求纳入。再把产品名、HF `model_type`、训练前端与后端的注册键对应到实际加载的类。

从 `config.json` 按全局层号列出层型、头数和头宽、专家总数及每 token 入选数，同时标出共享参数和辅助分支。若配置只给出层型出现的间隔，要到源码确认默认值、起始层和例外。再从权重文件或索引把参数键、形状、dtype 与所在文件填到对应的层和专家。文件索引能定位源参数，训练时各 rank 持有的坐标由目标布局决定。

参数都能对应上后，再用参考前向检验层表。跟踪一条样本经过每种层时读到的历史、反向要用的中间量，以及状态何时更新或清零。混合注意力模型里，两种层的输出形状可能一样，一种读取逐位置的 KV，另一种按头维护递推状态。查清这段数据流后，才能判断目标后端能否复用已有模块。

输入编码有差异就改模板或数据适配器。计算、布局和梯度规则都一致时，已有模块可以直接复用。配置字段、参数排列或层型组合有差异时，适配放在配置解析、权重映射或层规格。缺少状态更新、跨卡依赖或反向规则时，先补一个能与参考对照的实现，再考虑融合。

| 契约 | 要交给下一步的证据 |
|---|---|
| 输入 | 可重放的 token、位置、可见范围、标签及忽略位置。多模态还包括占位符与特征的对应关系 |
| 结构 | 逐个全局层的层型、参数清单、共享关系和状态接口 |
| 数值 | 源参数的逻辑坐标、目标位置，以及同输入下可对照的前向和梯度 |
| 分布式 | rank 持有的参数、token 与状态，通信前后的布局，以及梯度如何回到持有者 |
| 训练 | 固定训练目标下的多步参数更新，以及保存重启后续跑同一批的结果 |
| 性能 | 数值通过后，在规定的工作量和拓扑下量得的整步耗时、吞吐与峰值显存 |

### 并行选型从哪个约束开始

先用可手算的小输入建立单卡或最小拓扑参考，再按目标批量和序列长度估算各卡的常驻状态、激活、临时缓冲、计算量和通信量。找到先超出的预算，再选能分摊这部分开销的并行轴。

- 数据并行副本的权重、梯度和优化器状态挤满显存时，考虑 ZeRO 或 FSDP。验收要看整步峰值，把临时聚合的完整参数、同时存活的激活和通信缓冲一并计入。[第 7 章的状态切分](data-parallel.md)
- 单层投影过大时，考虑 TP。逐层核对头组、融合投影的切分坐标、矩阵尺寸、内核限制和集合通信。比如两个 KV 头要配 TP=4，先查后端是复制 KV 头还是要求整除，再按实际布局算显存和流量。[第 8 章的模型切分](model-parallel.md)
- 多层堆叠超出设备预算时，考虑 PP。按各类层的计算量、激活和边界传输估每段耗时，实测最慢段，并核对全局层号和共享参数。
- 单条序列过长时，考虑能保留各类层跨段依赖的 CP。全注意力要读到可见的 K/V，稀疏注意力还要核对候选历史和索引。递推层要传递状态和短卷积历史，或交换布局让同一组头看到完整序列。用跨 rank 且含文档边界的样本检验输出、状态和梯度。
- MoE 的专家参数占主导时，考虑用 EP 分放专家，单个专家仍过大时再考虑 ETP。用代表性路由比对各卡任务量、跨机字节数和最慢卡耗时，同时验证输出回到原 token、梯度归到对应专家。[第 9 章的专家并行](expert-parallel.md)

选出候选方案后，每次只加一个并行轴。先按参考结果核对切片、通信后的布局与梯度，再用目标输入比较峰值显存和整步耗时。

## 23.2 权重转换、算子对齐与数值验收 SOP

输入、权重、精度和并行度如果同时变化，末尾 logits 的差值很难解释。验收时保留每一步通过的输入和参考结果，每次只改当前要验证的环节。发现偏差时，可以用上一阶段的记录重放。

:::flow 一次模型适配的依赖顺序
固定参考发布件与精度 > 样本编码、逐层结构与权重映射 > 小算子前反向 > 模型逐层数值与首次偏差 > 多卡多步与恢复 > 稳态性能与回归
:::

### 权重分片实例：先确定坐标，再确定存储顺序

以 4 个 Q 头、2 个 K 头、2 个 V 头、TP=2 为例，每两个 Q 头共用一组 K/V。HF 线性层权重常按 `[out, in]` 存储。沿输出侧的头维分组切分时，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 应拿 `Q2,Q3,K1,V1`。本地融合内核的槽位顺序还要单独核对。

用一组教学数据检验切片。把每个头和输入都缩成一维，Q 行填 10、11、12、13，K 行填 20、21，V 行填 30、31，省略偏置。输入取 1，rank 0 的投影应为 `[10,11,20,30]`，rank 1 应为 `[12,13,21,31]`。

如果把 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两卡仍各有四行，但 rank 0 会读到 `[10,11,12,13]`，rank 1 会读到 `[20,21,30,31]`。导出时若只按 rank 把两份错误分片接回去，源张量照样能逐值复原。参考投影须绕过转换器，才能独立查出这类错误。

实际映射表应把全局层号、源键、逻辑轴和范围、目标模块、本地槽位及持有 rank 对起来。头内通道、RoPE 配对、偏置、词表 padding、共享参数和量化尺度也各自有坐标。逐 rank 查切片有没有漏、重或错序，特意复制的区段则检查它的复制及梯度同步规则。PP 的层号、EP 的专家号、TP 的矩阵轴是不同坐标。FSDP/ZeRO 若只切存储，可将各片聚合回逻辑参数再对照。[第 24 章的门控投影分片算例](training-onboarding.md#从全局权重追到每张卡的行号)

### 所有组合都按同一顺序验收

**1. 固定一份可以重放的参考。** 记录发布权重与 tokenizer/processor 的 revision、两端代码和算子版本、实际后端、训练目标及初始状态。保存原始样本、编码结果和微批顺序，并固定前向、反向、累加和归约的精度。用高精度小实现检验语义，用同精度参考衡量误差。初查时可关闭 dropout 等随机分支，验收目标配置时再覆盖它们。

**2. 检查输入、结构和装载值。** 从固定样本比到算子入口，逐项核对 token、位置、可见范围、标签偏移、忽略位置和 packing 边界。再核对层型、参数形状、dtype、共享关系和实际装载值，登记新增、忽略或复制的权重。把两端参数对应到同一逻辑坐标，后续才能区分装载错误和计算错误。

**3. 用小输入单验算子前反向。** 用同一份输入、权重和上游梯度比较算子与参考运算的输出、输入梯度和参数梯度。沿用 rank 0 的投影，把 Q0 的输出与两倍 V0 的输出相加作为损失，四个输出的上游梯度就是 `[1,0,0,2]`。本地输入梯度为 $1\times10+2\times30=70$，四行权重的梯度为 `[1,0,0,2]`。若误将 V0 输出从计算图中断开，前向值仍是 30，输入梯度却只剩 10，V0 权重也收不到这一路梯度。实际算子还要用最小样本触发它支持的因果边界、状态清零、跨段历史或专家归并。

前向 FP8、反向 BF16 时，先按指定的 FP8 格式、缩放粒度、舍入、饱和及累加规则对照前向。再用同一上游梯度，按反向实际取用的操作数构造参考，检查输入和权重梯度。保存高精度原值与保存量化值后再反量化会得到不同的反向操作数。记录累加和归约精度，并以实际 kernel 或数据类型确认走到了指定路径。[Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

**4. 拼回模型，按同一口径对比。** 单算子通过后，用同一批输入检查它接进整网时的表现。记录注意力、递推状态、路由和残差等观测点，再比较同一词表坐标的 logits、loss 和梯度。计算 loss 时对齐预测位置及分子、分母，尤其要核对各微批、各 rank 的有效监督 token 数不同时如何归约。

比较前声明检查位置、指标和过线条件。本应有限的张量先查 NaN 和 Inf，token ID、监督掩码、参数来源坐标等离散量逐项比较。浮点量可同时报告最大绝对误差和相对误差，近零值用绝对误差判定。相同设置重复运行可测出非确定性波动，不同归约顺序也可能改变末位。先用这些观察和训练对梯度、更新的敏感性定各项容差，再评估候选结果。路由选择可先固定分数核对索引规则，再检查实际低精度下接近平局的选择变化及其影响。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**5. 沿计算顺序找到首次偏差。** 用第四步的记录找到第一个超差的层边界。先把两端这一层的输入换成同一份参考激活，并对齐掩码、位置及进入本层的状态。若偏差消失，向上游追原输入。若仍有偏差，就在同一层逐个对照中间量。QKV 投影已偏时先查源行和槽位。若投影吻合、位置处理后才偏，再查位置索引和 RoPE。

定位到单个算子后，用采集到的输入和权重重放第三步。前向和 loss 吻合而梯度偏离时，固定上游梯度再测反向。若独立重放通过而整网梯度仍偏，沿梯度的归约和累积路径查。修正后先复验算子和整网，再扩大拓扑。

**6. 从最小拓扑扩到多卡和多步。** 以通过的整网结果作为参考，保持全局样本和训练目标，每次加一个并行轴。按逻辑坐标还原或归并局部激活、梯度和参数，再验目标组合。首步的梯度或优化器状态有偏差，会改变第二步读到的权重，所以至少比较两次连续更新中的梯度、参数增量和优化器状态。模型太大时，先用小配置覆盖各层型和关键边界，再用能容纳完整模型的最小拓扑验正式权重。小配置的结论限于实际跑到的子图。

保存与恢复要做同一下一批。第一次更新完成后保存模型、优化器、调度器、随机状态、数据游标和实际使用的精度状态。一路继续运行，另一路重启。确认两路的数据加载器取到同一批后，再比较前向、梯度、参数增量和优化器状态。梯度相同、更新不同，就查步数、学习率和优化器矩。图中一步只有一个微批。有梯度累积时，比较两路完整的下一次更新。[第 24 章的逐级对齐与恢复](training-onboarding.md#242-从-cpu单卡到多机对齐失败案例与恢复)

**7. 从数值通过的版本建立性能 Baseline。** 固定代码、模型、样本长度分布、全局批量、有效 token 口径、精度和拓扑，在预热后用相同的稳态窗口比较。一次只改一个条件，记录实际命中的内核、整步耗时、有效 token/s、各 rank 的峰值显存和时间线。一个 kernel 提速，若新增的布局转换或通信等待抵消了收益，整步吞吐就不会随之提高。优化后按影响范围重跑前反向、多步或恢复检查，再更新性能记录。[第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径)

RL 把同一方法延伸到训练端与采样端。固定前缀和动作，比较相同口径的逐 token Logprob。更新后再验证 rollout 副本读到的新权重及缓存版本。[第 25 章的训练与生成对齐](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob) · [权重发布闭环](rl-onboarding.md#252-两轮训练与权重发布闭环)

## 23.3 三种训练栈的职责划分与接入案例

### 三种组合怎样分工

同样从 HF 权重起步，三套训练栈接手模型的位置各不相同。先找出产生这份张量或状态的组件，排查时会少走几步。监督位置有误，回查模板和数据加载。某层权重错位，回查模型定义和映射。恢复后读到的样本不同，回查训练器保存的数据进度。

| 职责 | Qwen3-Next · Swift + Bridge + Megatron Core | Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据、模板与目标 | ms-swift 负责模板、编码与 SFT 入口 | ms-swift 编码，自建适配器交给 TorchTitan，recipe 配置 loss | HF tokenizer 和模板，TRL `SFTTrainer` 管样本、监督位置和训练循环 |
| 模型与权重 | mcore-bridge 组装层、映射 HF 配置和权重，复用 Megatron Core 模块 | TorchTitan 定义模型、规格和切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 按 HF 配置加载原生模型，PEFT 挂载 LoRA 并管理 adapter 权重 |
| 分布式执行 | Megatron Core 调度前反向及 TP、PP、EP 通信 | TorchTitan 编排 PyTorch FSDP2，按需组合其他并行轴 | Trainer 经 Accelerate 接 DeepSpeed，ZeRO 按阶段分片 |
| 训练状态 | Swift 训练器调用 Core 保存分布式 Checkpoint，Bridge 可另导出 HF 权重 | TorchTitan checkpointer 保存训练状态，自建 data loader 负责保存和恢复数据进度 | Trainer 记录训练进度并配合 DeepSpeed 保存分布式状态，PEFT 保存可发布的 adapter |

以下命令是教学骨架，入口和参数已按公开源码核对。三套组合均未做 GPU 端到端运行。实际启动时，记下模型 revision、框架版本或 commit、PyTorch/CUDA 和算子依赖。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

同一个 Qwen3-Next 架构有 Instruct 和 Thinking 两种发布版本，Swift 给它们配了不同的模板。从一个短对话开始，检查 Instruct 的 `qwen3_nothinking` 模板生成的 token、角色边界和标签。再沿着同一批 token 往下看模型。Instruct 的 48 层里每四层有一层全注意力，每个 token 从 512 个路由专家中选 10 个，缩小模型做首次比对时应保留 GDN、全注意力和 MoE 三条路径。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 模型注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py)

Bridge 用 Core 已有的模块组装模型，并负责把权重放进正确的层和设备。先核对 PP/VPP 的局部层号与全局层号，再按 TP 头、EP 专家和 PP 层追溯 GDN 投影、带输出门控的全注意力投影、路由器和专家权重。逐层比较 GDN 状态、Q/K/V 和路由结果时，记下实际启用的 GDN 实现以及多 token 预测（MTP）是否参与训练，参考端采用同一目标。 [Bridge Qwen3-Next Loader 与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

Swift 有此模型的官方 Megatron LoRA 示例，也注明了 packing 的版本要求。下面用同一训练入口展示 BF16 全参 SFT。`$HF_MODEL` 指向固定 revision 的 HF 快照，未传 `--mcore_model` 时，Swift 调用 Bridge 装载初始权重。设备数、TP/PP/EP 和批量按第 23.1 节的约束选取。 [官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh) · [参数定义](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py) · [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py)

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

恢复时保持拓扑和非流式数据一致，用 `--mcore_model` 指向第 2 步的 Core Checkpoint，再用 `--finetune false` 继续训练。看已消费样本数和第 3 步读到的样本能否对上。上面的命令保存 Core 原生 Checkpoint。需要分发 HF 权重时，另用 Bridge 导出并检查装载。 [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py)

该模型的 HF `model_type` 为 `qwen3_next`。Bridge 将 `num_key_value_heads` 映射为 `num_query_groups`，将 `full_attention_interval` 映射为 `linear_attention_freq`。Qwen3-Next 的 Swift 注册要求 `transformers>=4.57`，所引 Quick Start 给出的环境范围为 `megatron-core>=0.18,<0.21`、`mcore-bridge>=1.6.5`、`transformer-engine>=2.3`。 [Bridge 配置解析](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md)

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

这个案例只训练文本，权重仍从发布的多模态快照读取。`text_config` 的 32 层按三层 GDN、一层全注意力排列。TorchTitan 的 `9B` 规格构造纯文本 decoder，权重适配器根据索引取 `model.language_model.*`。核对载入结果时，将排除的视觉键和未训练的附加模块逐项记下。后续接图文数据可用带视觉塔的 `9B_mm` 规格，结合 `vision_config` 核对图像占位符、视觉特征和位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

模型已有定义，实际要补的是数据适配器。它接收 Swift 编好的 token 和监督位置，按 TorchTitan 的微批接口交付位置、忽略标签和文档边界，并保存迭代进度。拿两段短对话试一下，逐个位置确认哪个 logit 预测哪个 token，防止标签被移位两次。合并样本后再检查文档边界，确保全注意力和 GDN 都在各自样本内读取历史。 [微批输入类型](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py) · [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py)

所引 TorchTitan 提交提供了模型和启动入口，`9B` 的端到端验收 recipe 由接入者实现。先用能运行的最小拓扑比对权重装载覆盖率，再扩大 FSDP2 分片，看 loss 和全局梯度是否对应，以及恢复后的下一微批和参数更新能否接上。FSDP2 沿数据并行 mesh 分片训练状态。若再用 TP 按头切 GDN 投影，或启用 CP，单独对新拓扑做数值验收。

实现下方 `your_recipes.qwen35` 的 recipe 时，先定义 `ParallelismConfig(data_parallel_shard_degree=N)`，再调用 `build_model_config("9B", parallelism=parallelism)`。`Trainer.Config` 接上自建 data loader、loss、训练步数和 Checkpoint。首次装载 HF 权重时设置 `hf_assets_path` 与 `checkpointer.initial_load_in_hf`。环境按固定提交的文档选择 Python、PyTorch nightly 和模型依赖。先打印实际配置，单机启动时令 `NGPU` 等于 recipe 的并行度乘积。 [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)

```bash
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft \
  ./run_train.sh --print-config
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft \
  ./run_train.sh
```

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

Transformers 可按发布配置中的 `qwen3` 类型直接构造 `Qwen3ForCausalLM`。装载后检查词嵌入与输出层是否共享权重，并对照一次前向。接入其他尚未支持的架构时，先补模型配置类和 `AutoModelForCausalLM` 注册，随后再接训练器。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Qwen3 模型源码](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [Transformers 自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

模型能装载后，用一条对话检查哪些 token 算 loss，哪些权重参与更新。开启 `assistant_only_loss` 后，所引 TRL 版本会为识别到的 Qwen3 模板换入训练模板。查看实际 mask 是否包含预期的回复及 `<|im_end|>`。PEFT 的 `all-linear` 会挂载线性层，并排除 `PreTrainedModel` 的输出层，实际可训练名单和更新量都可以在短步实验里检查。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md) · [PEFT LoRA 配置](https://huggingface.co/docs/peft/package_reference/lora)

两卡示例用 ZeRO-2 分片优化器状态和梯度，各数据并行 rank 仍保留模型参数。将下列配置保存为 `ds_zero2.json`，Trainer 会按训练参数填入 `"auto"` 对应的值。启动时 `--nproc_per_node` 交给 torchrun。 [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed)

```json
{
  "bf16": {"enabled": "auto"},
  "zero_optimization": {"stage": 2},
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "train_batch_size": "auto"
}
```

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

用 `checkpoint-10` 对照相同全局批量下的连续训练，核对恢复后的数据进度和下一步更新。发布时，将 PEFT adapter 加载到同一 revision 的基座，检查启用与合并后的输出。若模型参数本身占据主要显存，再按第 23.1 节评估 ZeRO-3 的额外通信。 [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html)

所引 TRL 提交的依赖范围为 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`、PEFT 扩展 `peft>=0.18.0` 和 DeepSpeed 扩展 `deepspeed>=0.18.6`。DeepSpeed 扩展也排除了 Transformers 5.1.0。 [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)
