# MiniMax 案例 · Lightning Attention 与 MSA

## 5.2.4 MiniMax 的 Lightning Attention 与 MSA

一条请求越读越长，下一步要保存多少历史，又要从中读多少？MiniMax 的几代模型分别改动了这两件事。

### MiniMax：Lightning Attention 与 MSA

MiniMax-Text-01 和 M1 每七层 Lightning Attention 接一层全量 softmax 注意力。前七层把历史累积到固定大小的状态，后一层仍能按位置回查。M2 系列改用全量分组查询注意力（GQA），让每层都能读到完整的因果前缀，同时让多个查询头共用一份 KV。 [MiniMax-01 报告](https://arxiv.org/html/2501.08313v1#S2.SS2) · [M1 报告](https://arxiv.org/html/2506.13585v1) · [M2 系列报告](https://arxiv.org/html/2605.26494v2#S2.SS2.SSS2)

M3 的前三层保留全量注意力，其余层用 MiniMax Sparse Attention（MSA）为每次查询挑选历史块，缩小主注意力读取的范围。M3.1-Flash 的前三层也改用稀疏注意力。后续 M4 采用共享 KV 的 MSA2，本节的按组选块以 M3 的 MSA 为例。 [M3 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) · [M3.1-Flash 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) · [MSA2 报告](https://arxiv.org/abs/2612.07395v1)

**Lightning Attention 怎样积累历史。** 每来一个 token，先把旧状态乘上衰减系数，再把新值沿当前键的方向加进去。对一个头，令 $q_t,k_t$ 为第 $t$ 个位置的查询和键，宽度为 $d_k$，$v_t$ 为宽度为 $d_v$ 的值。更新和读取可写成

$$
S_t=\lambda S_{t-1}+v_t k_t^\top,\qquad o_t=S_t q_t.
$$

状态 $S_t$ 有 $d_v$ 行、$d_k$ 列，$\lambda$ 是该头保留旧状态的比例。从零状态开始，第 $i$ 次写入到第 $t$ 步时已被衰减 $t-i$ 次，越早的写入权重越小。这里的 $o_t$ 是递推核心的输出。MiniMax-Text-01 的公开实现按层和头预设衰减率，还会对读出的结果做归一化、输入相关的输出门控和投影。 [Text-01 固定版本实现](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/372fb1d2051619593bfc3b7ef553745615bbbd5d/modeling_minimax_text_01.py)

取 $\lambda=1/2$，用一行两列的状态来手算。第一个键 $[1,0]^\top$ 把值 4 写进第一列。第二次写入前，第一列衰减为二，第二个键 $[0,1]^\top$ 再把值 6 写进第二列。查询 $[1,1]^\top$ 同时读两列，得到 $2+6=8$。

:::flow Lightning Attention 手算两次写入
初始状态 [0,0] > 写键 [1,0] 与值 4｜状态 [4,0] > 衰减后写键 [0,1] 与值 6｜状态 [2,6] > 查询 [1,1]｜点积输出 8
:::

如果下一次还沿第一列写，旧值和新值就会叠在一起。Gated DeltaNet（GDN）会用当前键从衰减后的状态读出一个预测值，再把预测误差按输入决定的强度沿当前键写回。GDN 的每个头在每一步共用一个随输入变化的衰减系数。Kimi Delta Attention（KDA）沿用这种更新，并给状态矩阵的各键通道分别设定衰减系数。 [Qwen 的 GDN 算例](qwen.md#qwen3-nextgated-deltanet-的状态与两-chunk-手算) · [Kimi 的 KDA 算例](kimi.md)

推理时，每条请求的每个 Lightning 头保留 $d_vd_k$ 个状态元素，状态大小与序列长度无关。在固定头宽下，单步递推的计算量也与历史长度无关。混合模型还要计入 softmax 层随长度增长的 KV。短期工作区单独计量，训练激活显存则按反向传播保存和重算的中间量估算。

**怎样检查状态能否接着算。** 训练和 Prefill 可在块内并行计算，再把块末状态传给下一块。沿用刚才交替写入的两个键和值，把序列延长到五个 token，每步仍用 $[1,1]^\top$ 查询。比较逐位置参考、按 $2+2+1$ 切块的 Prefill、前四步 Prefill 接一步 Decode。固定同一组 Q/K/V、位置和精度，在容差内逐位置比较读取结果，并核对每次交接的状态。第五步应读出 9。若尾块补了一行，状态仍应停在第五步。即使外积为零，多执行一次衰减也会把状态减半。 若接入训练，只用第五步的读取结果作损失，首个值的参考梯度是 $(1/2)^4=1/16$，可用来检查同一文档的块间梯度。

再用同一序列测试文档打包。让第二篇从第 4 个位置开始，正好落在第二块内部。保持第二篇输入和位置语义一致，替换第一篇并与第二篇单独运行的结果核对。第二篇首个 token 应从初态更新，后续输出也应一致。全量注意力层还需要对应的文档掩码。 [算子与数值验收](adaptation.md#232-权重转换算子对齐与数值验收-sop)

**M2 的 KV Cache。** M2 有 48 个 Q 头、8 个 KV 头，每 6 个 Q 头共用一个 KV 头。K 和 V 的头宽都是 128，K 仍存完整的 128 维，其中 64 维参与旋转位置编码。公开实现先把 8 个头的 K/V 写入缓存，再在注意力计算中按组使用。按 BF16 每元素 2 字节计算，一个 token 在一层的逻辑载荷是 $2\times 8\times 128\times 2=4096$ 字节，即 4 KiB。第一个 2 对应 K 和 V。缓存五个位置时，每层是 20 KiB，62 个主干层合计 1240 KiB。部署时还要按实际精度、分页和分片或复制方式计量。 [M2 固定版本配置](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/2a6104622dd83ee7e424e7d218736021a56745bd/config.json) · [缓存写入实现](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/2a6104622dd83ee7e424e7d218736021a56745bd/modeling_minimax_m2.py#L237) · [第 15 章 KV Cache](generation.md)

**MSA 怎样选块。** 同样读到第五个 token，M3 的索引分支先决定主分支要读哪里。索引分支用独立投影，每组有自己的索引查询，各组共用索引键。对当前查询，它给因果可见的 token 打分，取块内最高分，再按组取至多 $k$ 个块。组内的查询头共享选块结果，主分支再用各头自己的查询与该组的主 K/V，在入选块的可见位置上计算 softmax。M3 配置的块长是 128，$k=16$。 [MSA 报告 §3](https://arxiv.org/html/2606.13392v2#S3)

把块长和选块上限都缩到 2。前四个 token 填满块 0、1，第五个在块 2 的开头。块 3 在未来，块 2 只露出当前位置。报告正文为当前块预留一席，附录 C.2 的最终方案将强制项收窄到未满的当前块。这个例子里，块 2 都会固定占一席。部署时应核对检查点和后端的本地块设置。假设组 0 给前两块打出的块分是 $(4,2)$，组 1 是 $(2,4)$，两组分别选出 $\{0,2\}$ 和 $\{1,2\}$。 [MSA 报告附录 C.2](https://arxiv.org/html/2606.13392v2#A3.SS2)

现在让块 0、1 中的值分别为 $[0,2]$、$[2,3]$，块 2 两个位置的值为 $[4,8]$，其中 8 还不可见。两组的主分支各用一份这样的值作手算，假设所有可见位置的主注意力分数相同。组 0 得到 $(0+2+4)/3=2$，组 1 得到 $(2+3+4)/3=3$。若两组都按候选并集计算，各自会平均五个可见位置，输出都变成 $11/5$。

:::flow MSA 的层内数据路径
KV 按块组织｜查询在块 2 开头 > Index Branch 按 GQA 组打分｜未满的块 2 固定占一席 > 组 0 取 {0,2} / 组 1 取 {1,2} > Main Branch 各组对入选块中的因果可见 token 做 softmax
:::

**检查块内可见性。** 改动块 2 中晚于查询的索引键及未来块 3 的索引键，核对可见块的分数和选块结果都保持一致。再固定候选，只改块 2 最后一个位置的值 8。块首查询的输出应保持不变，块尾查询若给这个位置非零权重，输出就应随之改变。比较 Prefill 与 Decode 时，先核对每组有效的块下标，再用相同下标比较主分支输出。 [MSA 固定版本选块测试](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/tests/integration/test_proxy_kv_e2e.py#L77)

这个例子里，并集只有三个块号，主分支却用到四份「KV 头、块号」数据。两组选中的块 2 对应不同的 KV 头，实际搬运多少字节还取决于分页布局和核函数的复用。固定 $k$ 限制的是每个查询在主分支处理的历史范围，索引器仍给可见历史打分，供后续查询的主 KV 和索引键也仍随历史增长。评估实际性能时，按 Prefill 和 Decode 分别记录索引耗时、显存读写字节和延迟。 [MSA 报告 §3.3–4](https://arxiv.org/html/2606.13392v2#S3.SS3)
