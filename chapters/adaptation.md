# 第 23 章 · 新模型接入方法论与验收标准

假设你想用公开模型 Qwen3-0.6B 做监督微调（SFT），让模型学会只给出算术题的答案。先用 Hugging Face Transformers 跑通一条参考样本：用户问「1+1?」，助手答「2」。如果训练预算要求把优化器状态或梯度分到多张卡，就要接入能执行这些操作的训练栈。换过模板、权重布局或训练器之后，模型还能用这条样本学到同一个目标吗？本章沿这条对话追到第一次参数更新，再用同样的办法检查恢复和性能。

## 23.1 计算图差异分析与并行选型

### 从发布目录到第一个监督位置

打开固定 revision 的 Qwen3-0.6B 发布目录。Transformers 根据 `config.json` 建立 `Qwen3ForCausalLM`，再从 `model.safetensors` 读取参数初值。这个版本的权重在一个文件中。若其他发布版分成多个文件，先用随附索引找到每个参数所在的文件，再决定它在目标训练栈中的位置。

[![Qwen3-0.6B 的模型配置、单文件权重、分词文件和内嵌对话模板](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

**图 23.1　Qwen3-0.6B 发布目录。** 根据 [Hugging Face 固定 revision 文件列表](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 绘制，省略发布说明与许可文件。

Tokenizer 把文本切成 token 并查出 ID。对话模板先把角色、消息内容和结束标记排成一条序列，再交给 tokenizer。此版本的 `chat_template` 写在 `tokenizer_config.json` 中。教学样本只监督答案 `2` 和紧随其后的结束符 `<|im_end|>`，提问、角色标记、模板补入的空思考段和尾换行都置为忽略标签 `-100`。先打印训练时实际生成的样本与掩码，确认这项策略在两套框架中一致。[发布模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) · [第 18 章的监督目标](finetuning.md#181-监督目标)

因果语言模型用当前位置的 logits 预测下一位置。设答案 `2` 在位置 $i$，未移位标签就在 `labels[i]` 写入它的 ID，由 `logits[i-1]` 预测。下一行 `logits[i]` 预测结束符。若训练器要求传入已移位的标签，就在数据侧让这两个目标提前一格。总共只移一次，两个有效监督目标共同决定这条样本的平均 loss。用固定 revision 的发布模板渲染完整对话（`add_generation_prompt=False`），再用原 tokenizer 编码，可以复核下面两行。输入下标从 0 开始，其余位置都忽略。

| 预测行 $t$ | 目标在输入中的下标 $t+1$ | 监督目标及 ID |
|---:|---:|---|
| 15 | 16 | 答案 `2`，ID 17 |
| 16 | 17 | 结束符，ID 151645 |

第 23.3 节再用第二条对话检查微批累积和数据并行时的分母。

### 先判断“新”在哪里

计算图记录每个运算从哪些张量取值，结果又流向哪里。把这条对话送进去，token ID 先查词嵌入，再依次通过注意力和 MLP 等层，输出层给每个位置产生一行词表 logits。交叉熵只取标签有效的预测行。反向沿依赖关系把 loss 的梯度传回经过的层，优化器再用梯度更新可训练参数。冻结基座、只训练 LoRA 时，也要检查梯度能否穿过中间层传给上游 adapter。

这条路径也划分了适配职责。Transformers 按发布配置建模并读权重，TRL 管对话和训练循环，PEFT 把 LoRA 接入模型，DeepSpeed 改变训练状态的持有与归约方式。换后端时，用同一条对话沿边界比较。第一个差异出现在 token 或标签，就查模板和数据。出现在层型、权重或槽位，就查模型构建及映射。输入与权重都对齐后，才查算子、状态传递和梯度通信。复杂模型还要按全局层号逐层记录结构，分别确认逐位置 KV、递推状态或专家分支的读写范围。

| 契约 | 这次接入应留下的证据 |
|---|---|
| 输入 | 固定对话的 token、位置、可见范围及有效标签，打包时再记录文档边界 |
| 结构 | `model_type=qwen3` 实际建出的 28 层、每层 16 个 Q 头和 8 组 KV 头，以及词嵌入与输出层的共享关系 |
| 数值 | 参数的源键与逻辑坐标、目标槽位，以及同输入下的前向和梯度 |
| 分布式 | 每个 rank 持有的参数、token 和状态，通信后布局及梯度归属 |
| 训练 | 两次连续参数更新，及保存重启后从同一批样本继续的结果 |
| 性能 | 数值通过后，用相同样本和拓扑取得的整步耗时、有效 token/s 与峰值显存 |

### 并行选型从哪个约束开始

先保留单卡或最小拓扑参考，再以目标批量和序列长度估算常驻权重、梯度与优化器状态，以及激活和临时缓冲。若同时遇到两类压力，先找哪一项在峰值时超过预算最多，或哪一项让原方案无法启动，沿下面的路径处理，再看余下限制。

1. **按主导开销选候选。**

   - 权重副本、梯度或优化器状态占主导 → ZeRO 或 FSDP
   - 单层投影放不下 → TP
   - 单层能放下但模型太深 → PP
   - 单条序列的激活占主导 → 激活重计算，或支持跨段依赖的 CP
   - 专家权重占主导 → EP，单个专家仍过大再看 ETP

   不熟悉并行方式时可先看[第 7 章的状态切分](data-parallel.md)、[第 8 章的模型切分](model-parallel.md)和[第 9 章的专家并行](expert-parallel.md)。
2. **先过合法性检查。** 设备数必须能组成所需的并行组，批量要容纳各数据副本的微批。TP 要核对头组、矩阵维度、是否允许复制 KV 头和内核限制。PP 检查阶段内全局层号，CP 检查全注意力的 K/V 或递推层的跨段状态，EP 检查专家分组和路由回收。任何一项不满足，就减小并行度或返回上一步换候选。
3. **验正确性，再测整步。** 各候选用同一批输入核对局部布局、输出和梯度，再以目标长度及批量量峰值显存和整步耗时。显存仍超预算或步时不可接受，就回到第一步。已经过线才保留该方案，如还有瓶颈，再只加一个轴重测。

例如，计划用两张卡训练 Qwen3-0.6B，单层和 BF16 基座都放得下，估算显示全参 SFT 的梯度与优化器状态先超预算。先试两卡数据并行加 ZeRO-2，取每卡微批 1、累积 4，得到每步 8 条样本。TP=4 在两张卡上无法成组。若 ZeRO-2 仍达不到峰值预算，先查重测时最占显存的张量。参数占主导就试能分片参数的 ZeRO-3，长序列激活占主导就先试重计算。若目标允许只训练 LoRA，先按新的可训练参数量重新做这份账。这个例子给出选型和复验顺序，显存和步时取候选配置的整步实测。

## 23.2 权重转换、算子对齐与数值验收 SOP

先在参考端保留「1+1? → 2」的实际输入和计算结果。组合 C 复用 Transformers 的模型定义，第一次换训练器时可直接检查装载值和可训练参数。若目标实现要求把同一模型的 Q/K/V 合成一个投影再分片，就再加一道权重坐标验收。每一步只改正在测试的环节，遇到偏差时重放上一阶段保留的记录。

### 权重分片实例：先确定坐标，再确定存储顺序

Qwen3-0.6B 每两个 Q 头共用一组 K/V。将一层的头数缩成 4 个 Q 头和 2 组 K/V，模拟 TP=2 的两份分片，便于沿这条样本核对每个 rank 上的投影。HF 线性层权重常按 `[out, in]` 存储。沿输出侧的头维分组切分时，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 应拿 `Q2,Q3,K1,V1`。本地融合内核的槽位顺序还要单独核对。

把每个头和进入这层的激活都缩成一维。取 Q 行为 10、11、12、13，K 行为 20、21，V 行为 30、31，省略偏置。把答案前一行的输入换成标量 1 来验算，rank 0 的投影应为 `[10,11,20,30]`，rank 1 应为 `[12,13,21,31]`。

如果把 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两卡仍各有四行，但 rank 0 会读到 `[10,11,12,13]`，rank 1 会读到 `[20,21,30,31]`。导出时若只按 rank 把两份错误分片接回去，源张量照样能逐值复原。参考投影须绕过转换器，才能独立查出这类错误。

实际映射表应把全局层号、源键、逻辑轴和范围、目标模块、本地槽位及持有 rank 对起来。头内通道、RoPE 配对、偏置、词表 padding、共享参数和量化尺度也各自有坐标。逐 rank 查切片有没有漏、重或错序，特意复制的区段则检查它的复制及梯度同步规则。PP 的层号、EP 的专家号、TP 的矩阵轴是不同坐标。FSDP/ZeRO 若只切存储，可将各片聚合回逻辑参数再对照。[第 24 章的权重分片算例](24-training-onboarding.md#权重分片与本地行号)

### 所有组合都按同一顺序验收

**1. 固定一份可以重放的参考。** 记录发布权重与 tokenizer/processor 的 revision、两端代码和算子版本、实际后端、训练目标及初始状态。保存「1+1? → 2」的原始样本、编码结果和微批顺序，并固定前向、反向、累加和归约的精度。用高精度小实现检验语义，用同精度参考衡量误差。初查时可关闭 dropout 等随机分支，验收目标配置时再覆盖它们。

**2. 检查输入、结构和装载值。** 从固定样本比到算子入口，逐项核对 token、位置、可见范围、标签偏移、忽略位置和 packing 边界。再核对层型、参数形状、dtype、共享关系和实际装载值，登记新增、忽略或复制的权重。把两端参数对应到同一逻辑坐标，后续才能区分装载错误和计算错误。

**3. 用小输入单验算子前反向。** 用同一份输入、权重和上游梯度比较算子与参考运算的输出、输入梯度和参数梯度。沿用 rank 0 的投影，给检查用的标量目标取 Q0 输出加两倍 V0 输出，四个输出的上游梯度就是 `[1,0,0,2]`。本地输入梯度为 $1\times10+2\times30=70$，四行权重的梯度为 `[1,0,0,2]`。若误将 V0 输出从计算图中断开，前向值仍是 30，输入梯度却只剩 10，V0 权重也收不到这一路梯度。实际算子还要用最小样本触发它支持的因果边界、状态清零、跨段历史或专家归并。

前向 FP8、反向 BF16 时，先按指定的 FP8 格式、缩放粒度、舍入、饱和及累加规则对照前向。再用同一上游梯度，按反向实际取用的操作数构造参考，检查输入和权重梯度。保存高精度原值与保存量化值后再反量化会得到不同的反向操作数。记录累加和归约精度，并以实际 kernel 或数据类型确认走到了指定路径。[Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

**4. 拼回模型，按同一口径对比。** 单算子通过后，再把完整对话送进模型。先比第 15、16 行的词表 logits，再比较两行交叉熵的和、分母 2 和梯度。若目标模型还有递推或路由分支，就额外记录状态和专家选择。微批和数据副本的有效监督数不相同时，用第 23.3 节的两条对话核对归约。

比较前声明检查位置、指标和过线条件。本应有限的张量先查 NaN 和 Inf，token ID、监督掩码、参数来源坐标等离散量逐项比较。浮点量可同时报告最大绝对误差和相对误差，近零值用绝对误差判定。相同设置重复运行可测出非确定性波动，不同归约顺序也可能改变末位。先用这些观察和训练对梯度、更新的敏感性定各项容差，再评估候选结果。路由选择可先固定分数核对索引规则，再检查实际低精度下接近平局的选择变化及其影响。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**5. 沿计算顺序找到首次偏差。** 用第四步的记录找到第一个超差的层边界。先把两端这一层的输入换成同一份参考激活，并对齐掩码、位置及进入本层的状态。若偏差消失，向上游追原输入。若仍有偏差，就在同一层逐个对照中间量。QKV 投影已偏时先查源行和槽位。若投影吻合、位置处理后才偏，再查位置索引和 RoPE。比如本地投影已是 `[10,11,12,13]`，先用同一个标量 1 重放，确认 V0 槽位是否读成了 Q3。

定位到单个算子后，用采集到的输入和权重重放第三步。前向和 loss 吻合而梯度偏离时，固定上游梯度再测反向。若独立重放通过而整网梯度仍偏，沿梯度的归约和累积路径查。修正后先复验算子和整网，再扩大拓扑。

**6. 从最小拓扑扩到多卡和多步。** 以通过的整网结果作为参考，保持全局样本和训练目标，每次加一个并行轴。按逻辑坐标还原或归并局部激活、梯度和参数，再验目标组合。首步的梯度或优化器状态有偏差，会改变第二步读到的权重，所以至少比较两次连续更新中的梯度、参数增量和优化器状态。模型太大时，先用小配置覆盖各层型和关键边界，再用能容纳完整模型的最小拓扑验正式权重。小配置的结论限于实际跑到的子图。

保存与恢复要做同一下一批。第一次更新完成后保存模型、优化器、调度器、随机状态、数据游标和实际使用的精度状态。一路继续运行，另一路重启。确认两路的数据加载器取到同一批后，再比较前向、梯度、参数增量和优化器状态。梯度相同、更新不同，就查步数、学习率和优化器矩。有梯度累积时，比较两路完整的下一次更新。[第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准) · [连续运行与断点恢复](24-training-onboarding.md#连续运行与断点恢复)

**题目**　沿用 Q0 和 V0 的标量投影，初值为 10、30。用两批输入 1、2，SGD 学习率 0.1，动量系数 0.5，从零动量开始。第一步后保存，第二步前恢复时若漏掉动量，哪项最先暴露差异？

**解答**　第一步的梯度是 (1, 2)，权重更新为 (9.9, 29.8)。第二步前向的标量值都是 $2(9.9+2\times29.8)=139$，梯度都是 (2, 4)。连续运行时，第二步动量是 $0.5(1,2)+(2,4)=(2.5,5)$，权重到 (9.65, 29.3)。恢复时漏掉动量，权重会到 (9.7, 29.4)。检查优化器状态或第二步参数增量可找出差异。这组 CPU 算例只覆盖缩小投影和更新路径。

用同样两条对话在 CPU 上检查一次完整前反向。这个小模型取随机初始化的一层 Qwen3，保留发布词表，隐藏宽度为 32，有 4 个 Q 头和 2 组 KV 头，用带动量的 SGD。第一步后保存模型和优化器，第二步都读「2+2? → 4。」。连续和恢复两路的第二步 loss、Q 投影梯度及更新后的全部参数逐元素一致。实验覆盖随机小模型的单进程恢复，完整发布权重和真实多卡沿前面的顺序另验。

**7. 从数值通过的版本建立性能 Baseline。** 固定代码、模型、样本长度分布、全局批量、有效 token 口径、精度和拓扑，在预热后用相同的稳态窗口比较。一次只改一个条件，记录实际命中的内核、整步耗时、有效 token/s、各 rank 的峰值显存和时间线。一个 kernel 提速，若新增的布局转换或通信等待抵消了收益，整步吞吐就不会随之提高。优化后按影响范围重跑前反向、多步或恢复检查，再更新性能记录。[第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径)

RL 把同一方法延伸到训练端与采样端。固定前缀和动作，比较相同口径的逐 token Logprob。更新后再验证 rollout 副本读到的新权重及缓存版本。[第 25 章的训练与生成对齐](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob) · [权重发布闭环](rl-onboarding.md#252-两轮训练与权重发布闭环)

## 23.3 三种训练栈的职责划分与接入案例

前两节从 `1+1?` → `2` 追到了参数更新。换一套训练栈时，仍可以从这条对话开始检查角色边界、监督位置和恢复后的下一批数据。若样本相同但某层已经偏离，沿下表查负责构建这层或装载权重的组件。

### 三种组合怎样分工

| 职责 | Qwen3-Next · Swift + Bridge + Megatron Core | Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据与监督 | ms-swift 套用模板、编码并启动 SFT | ms-swift 编码，自建适配器交给 TorchTitan 并提供监督计数 | HF tokenizer 与模板编码，TRL `SFTTrainer` 构造监督标签 |
| 模型与权重 | mcore-bridge 翻译 HF 配置和权重，构建 Megatron Core 模型 | TorchTitan 定义模型与切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 直接装载 HF 模型，PEFT 注入 LoRA |
| 并行与训练状态 | Megatron Core 执行 TP、PP、EP 和训练状态保存，Bridge 可另导出 HF 权重 | TorchTitan 编排 FSDP2 并保存训练状态，自建加载器负责数据进度 | Trainer 经 Accelerate 接 DeepSpeed 并保存续训状态，PEFT 接管 adapter 导出 |

下文的启动片段是按所引版本源码核对的教学骨架。实验范围见第 23.2 节，三套训练栈均未做 GPU 端到端运行。PT/SFT 完整的启动、构建和恢复流程见[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

Swift 给 Qwen3-Next 的 Instruct 和 Thinking 版本注册了不同的模板。先用 Instruct 的 `qwen3_nothinking` 重新编码短对话，查看回答和结束符的标签。Bridge 将 HF 的 `num_key_value_heads` 映射为 `num_query_groups`，把 `full_attention_interval` 对应到 `linear_attention_freq`。Instruct 版共 48 层，每四层有一层全注意力，每个 token 从 512 个路由专家中选 10 个。缩小模型时保留 GDN、全注意力和 MoE，分别检查 GDN 状态、全注意力的 Q/K/V 与输出门控、专家编号及归并结果。按全局层号追溯 PP/VPP 的本地权重切片，启用多 token 预测（MTP）时让两端使用同一个训练目标。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L672-L691) · [Bridge 配置](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge 模型与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

所引 Swift 版本默认关闭序列并行（SP）。Core `core_v0.18.0` 的 MoE 前向在训练模式下检查注意力 TP 组，组大小大于 1 且 SP 关闭会抛出 `ValueError`。因此用 TP > 1 建这套 MoE 训练拓扑时，需显式传 `--sequence_parallel true`。TP = 1 时可以省略，Swift 会把打开的 SP 关掉。以下片段保留负责选模型、全参训练和并行的参数，实际启动还要补上设备数、PP、EP、批量、学习率与输出路径。官方 LoRA 示例另注明 packing 需要 `mcore-bridge>=1.4.0`。 [Swift 参数默认值](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L637-L643) · [TP = 1 时的处理](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L963-L966) · [Core MoE 检查](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/transformer/moe/moe_layer.py#L620-L624) · [Swift 官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh)

```bash
megatron sft --model "$HF_MODEL" --dataset "$SFT_DATA" \
  --bridge_backend mcore-bridge --template qwen3_nothinking \
  --tuner_type full --bf16 true --save_safetensors false \
  --tensor_model_parallel_size "$TP" --sequence_parallel true
```

首次用固定 HF 快照装载。恢复时维持拓扑和非流式数据一致，给 `--mcore_model` 指定 Core 原生 Checkpoint，并设置 `--finetune false`。比较已消费样本数、下一批标签与参数增量。Swift 对此模型要求 `transformers>=4.57`，Quick Start 推荐范围含 `megatron-core>=0.18,<0.21`、`mcore-bridge>=1.6.5`、`transformer-engine>=2.3`。具体三仓调用见[第 24 章的训练栈职责与入口](24-training-onboarding.md#训练栈职责与调用入口)。 [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py) · [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md#L80-L95)

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

从多模态发布权重做纯文本 SFT 时，TorchTitan 的 `9B` 规格构建文本 decoder，从 `model.language_model.*` 读取对应权重。按 `text_config` 检查 32 层里三层 GDN、一层全注意力的循环，登记跳过的视觉参数和未训练的附加模块。用 `9B_mm` 接图文任务时，再按 `vision_config` 检查图像占位符、特征及位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

接入时由数据适配器把 Swift 编好的 token 和监督位置转成 `TrainingMicrobatch`。这里沿用 `1+1?` → `2`，增加 `2+2?` → `4。`，把长前缀和 token ID 换成便于手算的符号。实际接入 Qwen3.5 时，用目标模板和 tokenizer 重新编码，再逐位检查标签。`P` 是前缀末位，前面所有预测位置均忽略。`E` 表示受监督的 `<|im_end|>`，末尾换行和 padding 均忽略。使用 TorchTitan 的交叉熵时，将与输入同位置的标签向左移一次，令 `labels[t]` 对应 `logits[t]`，再数已对齐标签内 `!= -100` 的位置。 [微批接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36) · [交叉熵实现](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)

| 对话 | 输入位置末段 | 与 logits 对齐的标签末段 | 本地 `loss_token_counts` |
|---|---|---|---|
| A `1+1?` → `2` | `P, 2, E, 换行, pad, pad` | `2, E, -100, -100, -100, -100` | 2 |
| B `2+2?` → `4。` | `P, 4, 。, E, 换行, pad` | `4, 。, E, -100, -100, -100` | 3 |

只有 A、B 各一条时，无论由一张卡累积两批，还是由两张 DP 卡各送一批，这步的分母都是 $2+3=5$。若两张卡各累积两批，rank 0 送 A、A，rank 1 送 A、B，本地先得到 $2+2=4$ 与 $2+3=5$，Trainer 再沿 DP mesh 求和，整步分母为 $4+5=9$。如果 A 的监督损失之和是 4，B 是 9，整步平均就是 $(4+4+4+9)/9=7/3$。把四个微批的平均值等权相加再除以 4，会得到 $9/4$。把提问中的非 padding 位置也计入分母，同样会改变 loss 和梯度，即使每个 `labels` 元素都正确。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)

实际 recipe 由接入者实现。用 `ParallelismConfig(data_parallel_shard_degree=N)`、`build_model_config("9B", parallelism=parallelism)` 和 `Trainer.Config` 接上自建加载器、loss、训练步数与 Checkpoint。首次装载 HF 权重时设置 `hf_assets_path` 和 `checkpointer.initial_load_in_hf`，启动时用 `MODULE` 和 `CONFIG` 指定自建 recipe，令 `NGPU` 与其并行度乘积一致，再用 `./run_train.sh --print-config` 核对解析出的配置。拼接样本时分别检查全注意力的可见范围和 GDN 的状态边界。扩大 FSDP2 分片后比对全局 loss、梯度和恢复后的下一批。再加 TP 或 CP 时，按模型规格分别核对 GDN 的头分片或跨段历史。所引版本的 Python、PyTorch nightly 和模型依赖见项目安装说明。 [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py) · [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

本章主线的 `qwen3` 已能由 Transformers 直接构造 `Qwen3ForCausalLM`。装载后检查词嵌入与输出层是否仍共享权重。换成尚未支持的架构时，先补配置类、模型实现和 `AutoModelForCausalLM` 注册。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

1. 把 `1+1?` → `2` 作为 `messages` 样本交给 TRL。设 `assistant_only_loss=True`，固定版本会为识别到的 Qwen3 模板换用带监督标记的训练模板。检查实际标签里 `2` 和 `<|im_end|>` 都参与计算，提问与填充位置为 `-100`。
2. 用 PEFT 的 `all-linear` 将 LoRA 挂在匹配的线性层上。对于 `PreTrainedModel`，它排除输出层。记录实际 `requires_grad` 名单，做一步对照，检查冻结参数和 LoRA 参数的梯度、增量是否符合预期。
3. 如果扩到两卡并选 ZeRO-2，梯度和优化器状态按 DP 分片，各卡仍持有模型参数。Trainer 与 DeepSpeed 共享的批量、累积和 BF16 设置可以在 DeepSpeed 侧写成 `"auto"`，启动后从实际配置核对。检验恢复时保存原生训练 Checkpoint，重启后取同一下一批对照更新。发布 adapter 时，再用同一 revision 的基座重载，比较启用与合并后的输出。

所引 TRL 提交依赖 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`，PEFT 扩展依赖 `peft>=0.18.0`，DeepSpeed 扩展依赖 `deepspeed>=0.18.6` 并排除 Transformers 5.1.0。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md#qwen3_trainingjinja) · [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed) · [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)
