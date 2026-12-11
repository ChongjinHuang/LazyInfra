# GLM 案例 · 自回归填空与混合注意力

## 5.2.3 GLM 的自回归填空与 KDA/DSA

填句子中间的空，空位右边也有线索。初代 GLM 怎样让模型看到线索，又让它自己写出答案？到了 GLM-5.3 系列，已经读过的词越来越多，注意力层又怎样从中取回需要的信息？

### 初代 GLM 的自回归填空怎样改变训练掩码

初代 GLM 从一段原文中随机抽出若干个连续片段。每个片段可以包含多个 token，但在原处只留下一个 `[MASK]`。论文把这份带空位的文本记作 $x_{\mathrm{corrupt}}$，称为 Part A。抽出的片段按随机选定的顺序排列，构成待恢复的 Part B。Part A 提供已知条件，训练目标是让模型根据这些条件和 Part B 已经写出的内容，预测下一个 token。 [GLM 原论文 §2.1.1](https://arxiv.org/html/2103.10360v2#S2.SS1.SSS1)

以「周一 天晴 适合 散步」为例，假设每个词算一个 token。把中间两词移到生成部分，Part A 就是「周一 `[MASK]` 散步」，Part B 要恢复的片段是「天晴 适合」。给片段加上起始标记，两部分拼成的训练输入就是「周一 `[MASK]` 散步 ｜ `[START]` 天晴 适合」，竖线标出了分界。

两部分送入同一个 Transformer，注意力掩码决定了各个位置能看到什么。在 Part A 内，每个位置都可以读取整个 Part A，因此 `[MASK]` 能同时利用左边的「周一」和右边的「散步」，而待填的词对它仍然不可见。到了 Part B，每一步都能看到整个 Part A，以及 Part B 中已经给出的前缀。模型在 `[START]` 位置预测「天晴」，训练时接着喂入真实的「天晴」，让它预测「适合」，最后喂入「适合」，让它预测片段结束标记 `[END]`。

六个输入虽然一起送进模型，预测第一个词时，掩码仍把「天晴」和「适合」挡在外面。在从零编号的注意力矩阵里，`[START]` 的查询只读第 0、1、2、3 列，正好是 Part A 的三个位置和它自己。

「天晴」和「适合」在输入里排在「散步」之后，模型怎么知道要把它们填回哪里？初代 GLM 用两个坐标记录位置。第一个指向 Part A 里的空位或上下文词。「周一」、`[MASK]`、「散步」分别在位置 0、1、2，Part B 要填的是位置 1 的空，所以 `[START]`、「天晴」、「适合」都沿用 1。第二个坐标记录写到片段的第几步，在 Part A 中恒为 0，在 Part B 中从 1 数起。这样，三个生成位置的坐标依次是 $(1,1)$、$(1,2)$、$(1,3)$。

有了空位坐标，Part B 里的片段就可以换个次序来写。假如原文有两个空，训练时可以先恢复右边那一段，再填左边的空。轮到左边时，模型既能参考 Part A，也能参考刚刚补完的右边片段。每个片段内部仍从左到右逐词生成。

:::flow 从四词原句构造填空目标
Part A 留下空位｜周一、[MASK]、散步彼此可见 > Part B 开始填空｜[START] 读取 Part A，预测天晴 > 继续写片段｜读入天晴，预测适合 > 结束片段｜读入适合，预测 [END]
:::

先断言掩码中 `[MASK]` 的查询行恰好开放第 0、1、2 列，包含它右边的「散步」，第 3、4、5 列的 Part B 全部关闭。普通因果掩码在这一行只开放第 0、1 列，会在这里被检出。再关闭随机性，只把 Part B 末尾的「适合」换成另一个 token，检查 `[START]` 的预测分数是否保持不变。两条独立样本打包时，也可以改动第一条，检查第二条的预测是否保持不变。

### GLM-5.3 与 GLM-5.3-Flash

前面的填空掩码规定了初代 GLM 在训练时哪些位置彼此可见。接下来看 GLM-5.3 系列在推理时，注意力层怎样保存历史，又怎样在生成下一个 token 时读取它。稀疏注意力保留可按位置检索的条目，让每次查询选取其中一部分。递推注意力把此前的信息累积到固定大小的状态中，新 token 到来时继续更新这个状态。

现在看一条已经读过八百个 token、还在继续生成的请求。GLM-5.3 主版的 78 层都采用 DeepSeek Sparse Attention（DSA）。对当前查询，索引器用 32 个 128 维查询头给候选位置打分，最多选出 2048 个 token。八百个位置还在这个范围内，等历史长到超过上限，主注意力就只从入选位置读取信息。

每层都重新选位，就得把历史再打一次分。主版配置用 `indexer_types` 指定哪些层可以复用上次的结果。遇到 `full`，索引器为当前查询重新选出下标。后续的 `shared` 层沿用这组下标，仍用各自的查询、键和值（Q/K/V）计算注意力。同一个历史位置在这些层里可以得到不同的注意力权重。 [主版配置](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) · [索引复用实现](https://github.com/huggingface/transformers/blob/fc1adcd98cb4fb95c0939c3e2123a673982f9e0e/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py#L280-L405)

同一条请求经过 GLM-5.3-Flash 时，前三层用 Kimi Delta Attention（KDA）把历史逐步写进固定大小的矩阵。来了一个新 token，这些层接着更新矩阵，同时为短卷积保留最近的输入。同一个头里，键的不同通道可以按各自的速率遗忘旧信息。到了第四层，池化 DSA 则保留索引键和主注意力的 KV，先选出相关的历史块，再展开成具体的 token 位置。Flash 的 45 层里，这样的四层组合重复 11 次，末尾再接一层 KDA。两条路径都将输出交回同一残差流接口，由 mHC 写回本层的多路残差，再进入前馈计算。 [Flash BF16 配置](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/blob/f9fed3bbc82291073373d67452e9f25317ef7577/config.json) · [Kimi 的递推算例](kimi.md#kda-怎样改写状态矩阵)

:::flow GLM-5.3-Flash 的层型与状态
按层号读配置｜linear_attention 对应 KDA，deepseek_sparse_attention 对应池化 DSA > 读取本层历史｜KDA 更新卷积与矩阵状态，池化 DSA 检索历史位置并读取 KV > 写回残差流｜mHC 合并本层注意力输出 > 完成本层前馈计算｜进入下一层后再按层表选分支
:::

让刚才的请求继续生成，再把一条新请求加进同一批次。对 KDA 来说，第一条请求需要续用积累了八百步的矩阵和短卷积历史，第二条则从自己的初始状态开始。调度器如果把第一条请求从批次的第 1 行挪到第 0 行，也要让它在新行找到原来的状态。两条请求单独运行都正确、合批后才出现偏差时，可以从这里查起。

跟着新请求再走几步，就能看到池化 DSA 怎样选块。在这份 BF16 配置里，`index_kpool=4`，每 4 个 token 组成一块。实现用 `index_topk // index_kpool` 得到完整块的预算，所以每个查询最多选 $2048/4=512$ 个可见完整块，再展开成最多 2048 个位置。 `index_kpool_always_select_tail=true` 会把尚未凑满一块的可见尾部直接追加到结果中，最多追加 3 个位置。

读到第 3 个 token 时，第一块还没凑满，追加尾部 `[0,1,2]`。读到第 4 个时，`[0,1,2,3]` 成了唯一能整块选中的历史，尾部为空。读到第 5 个时，先展开这块，再追加下一块的位置 `[4]`。

拿同一段无填充文本做整段前向（prefill）和逐 token 解码（decode），就可以用这三个边界检查实现。去掉 `-1` 占位，看看两次得到的下标有无遗漏或重复。若下标相同而输出有差异，可以在最早出现偏差的 DSA 层固定下标，用同一掩码的普通注意力核对主分支，再单独比较索引器的打分。 [池化索引实现](https://github.com/huggingface/transformers/blob/fc1adcd98cb4fb95c0939c3e2123a673982f9e0e/src/transformers/models/glm5_next/modeling_glm5_next.py#L891-L1002)

把 Flash 接进框架时，导入权重也要看层型。配置里的 `head_dim=0` 指用于旋转位置编码（RoPE）的维数。KDA 从 `linear_attn_config.head_dim` 读出头宽 128，分别投影 Q、K、V，再按这个顺序拼接通道做逐通道因果卷积。DSA 主注意力的 Q/K 各有 256 个非旋转维度、0 个旋转维度，值头宽也是 256。索引器用的键要窄一些，每个 token 有一个 128 维索引键，供 32 个 128 维查询头共用。 [配置解析](https://github.com/huggingface/transformers/blob/fc1adcd98cb4fb95c0939c3e2123a673982f9e0e/src/transformers/models/glm5_next/configuration_glm5_next.py#L184-L198) · [卷积权重映射](https://github.com/huggingface/transformers/blob/fc1adcd98cb4fb95c0939c3e2123a673982f9e0e/src/transformers/conversion_mapping.py#L832-L840)

映射好权重，就能用 Transformers 的 Flash 实现逐层核对前向结果。这份实现用无梯度模式选择历史位置，也省略了多 token 预测（MTP）层。继续接入训练时，还需要按目标版本验证索引器的训练目标、梯度以及 MTP 层。 [Flash 模型文档](https://huggingface.co/docs/transformers/main/en/model_doc/glm5_next#overview) · [第 23 章的数值验收顺序](adaptation.md#232-权重转换算子对齐与数值验收-sop) · [第 24 章的 GLM-5.3-Flash 接入实战](24-training-onboarding.md#241-训练入口与样本契约)
