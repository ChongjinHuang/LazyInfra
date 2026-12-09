# 第 15 章 · 生成流程与 KV Cache

一条请求发出去，40 ms 后收到第一个 token，之后又等了 15 ms 和 20 ms。为什么等首个 token 更久？下次有人发来相同的开头，服务器能省掉哪些计算？

## 15.1 一条请求的生成路径：Prefill、Decode、延迟与吞吐

服务先把输入转成 token ID，选定实例并让请求排队。轮到它时，**Prefill**（预填充）读入提示词，把各位置的键和值存下来，再用最后一个输入位置的预测分数选出首个输出 token。**Decode**（解码）把刚选出的 token 送回模型，再预测下一个。服务边生成边交付，直到遇到停止条件或达到输出上限。图中是 DistServe 的分离部署，两个阶段各有一组实例，中间传递 KV。同一实例也可以做完两个阶段，后续直接读本地缓存。

### 一条请求如何生成并使用 KV

把「小猫」「蹲在」「窗边」当作三个输入 token。Prefill 一次读完这三个位置，每层注意力都为它们算出键 $K$ 和值 $V$。后面还要用这两组数来读前文，服务就把它们存进 **KV Cache**。模型读到「窗边」时给出整个词表的预测分数，从中选出第一个输出。此时缓存里只有三个输入位置的 KV，因为第一个输出还没送回模型。

| 这次前向计算 | 输入 | 缓存位置数（每层） | 输出 |
| --- | --- | ---: | --- |
| Prefill | 三个提示 token | 3 | 第 1 个 token |
| 第一次 Decode | 第 1 个输出 | 4 | 第 2 个 token |
| 第二次 Decode | 第 2 个输出 | 5 | 第 3 个 token |

看第一次 Decode。第 1 个输出送回模型，成为第 4 个位置。每层为它算出新的查询 $Q$、键 $K$ 和值 $V$。可以把 $Q$ 理解成「这一位置需要找什么」，$K$ 用来判断各位置有多相关，$V$ 是按相关程度读出的内容。这一步查询只算一次，要和四个位置的 $K$ 做比较。前三个位置当时看不到第 4 个，所以它们的 $K,V$ 不用重算。下一步换一个新查询，仍要读取当时可见的缓存。 [一行注意力怎样读历史](architectures.md#同一行查询如何访问-kv)

请求在交付第 3 个 token 后结束，缓存仍只有 5 个位置。想生成第 4 个 token，才会把第 3 个输出送回去，追加第 6 个位置。这样数的是已经送进模型的位置，客户端已经收到的输出可能多一个。

提示词的 token 一开始就已知，Prefill 可以在一次前向中并行处理多个位置。Decode 要等上一轮选出 token，单条请求只能一步步续写。缓存省了重算历史的成本，但全局注意力仍要读历史 KV。上下文越长，每一步要读的历史数据就越多。 [DistServe 对 Prefill 与 Decode 的分析](https://arxiv.org/html/2401.09670v3#S2)

### 多个用户同时请求，vLLM 怎么组批？

同一个 vLLM 实例可以把不同用户的请求放进同一轮 GPU 计算。每轮都重新选要跑的请求，完成的退出，有空位时就让等候的请求加入。这叫连续批处理（Continuous Batching）。每条请求仍按自己的上下文计算，输出也各自返回。

以 vLLM V1 的分块 Prefill 为例。调度器先给正在续写的请求分配 token 预算，再用剩余预算处理等候的提示词。长提示一轮读不完，就分几轮读。假设每轮最多计算 4 个新位置，A 和 B 都在续写，此时 C 带着 4 个输入 token 到来。

| 调度轮次 | 正在续写的请求 | 其他请求 |
| --- | --- | --- |
| 第 1 轮 | A、B 各用 1 个位置。A 发完最后一个 token 后退出 | C 先算 2 个输入位置，还要等首 token |
| 第 2 轮 | B 再用 1 个位置 | C 算完剩下的 2 个输入位置，发出首 token |

第 2 轮里，B 和 C 一共用掉 3 个位置。这时来了一条只有 1 个输入 token 的请求 D，如果请求名额和 KV 块都够，它就能用剩下的 1 个位置。`max_num_batched_tokens` 限每轮算多少个位置，`max_num_seqs` 限一轮最多处理多少条序列，KV 块池则要装得下请求已有的历史和本轮追加的 KV。缩小每轮的 token 预算，可能让短的 Decode 更快轮到，长提示却要多等几轮才能发首 token。 [vLLM 的分块 Prefill 调度](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill)

### 把单条延迟与全服务吞吐分开量

用同一个客户端时钟。请求在 0 ms 发出，三个输出在 40、55、75 ms 收到。

| 指标 | 从哪里量到哪里 | 本例 |
| --- | --- | ---: |
| 首 token 延迟（TTFT） | 从发出请求到收到首个输出 | 40 ms |
| 相邻 token 间隔（ITL） | 从收到某个输出到收到下一个输出 | 15 ms、20 ms |
| 首 token 后平均间隔（TPOT） | 末个与首个输出的时间差，除以两者之间的间隔数 | (75 − 40) ÷ 2 = 17.5 ms |
| 输出吞吐 | 测量窗口内，所有请求交付的输出 token 数除以窗口时长 | 1 秒交付 240 个，即 240 token/s |

首个 token 之前要等排队、prefill 和交付。按本章的分离部署约定，Prefill 实例先交付第 1 个 token。Decode 实例还要拿到输入的 KV 才能生成第 2 个。交接可能和首 token 的采样、交付重叠，排查时把事件放在同一条时间线上。若流式接口一次交付多个 token，逐 token 的间隔要从服务端记录获取。

每轮处理更多请求时，整台服务可以发出更多 token，单条请求也可能要等更久才能轮到下一步。举个测量例子，同样的负载下，调大批量后，输出吞吐从 240 升到 320 token/s，ITL 的第 95 百分位却从 20 ms 升到 35 ms。如果目标是让 95% 的相邻输出间隔不超过 25 ms，第二个配置就没达标。比较部署方式时，固定请求到达节奏和输入、输出长度。 [第 16 章的部署与容量估算](inference-systems.md#163-prefilldecode-同部署分离部署与容量仿真)

### 动手量一次 vLLM 的首 token 延迟与吞吐

有装好 vLLM 的 GPU 环境时，可以用一个小模型重现上面的测量方法。先在一个终端启动服务。这次只比较请求到达速率，所以关闭跨请求前缀缓存，避免第二轮重复输入时多了缓存命中。 [vLLM 快速入门](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第1章-llm推理基础/12-vllm快速入门/) · [服务启动参数](https://docs.vllm.ai/en/latest/cli/serve/)

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --no-enable-prefix-caching
```

另开一个终端。下面用随机输入，固定输入和输出长度。`--ignore-eos` 让输出按设定长度生成，方便比较同样多的工作。 [vLLM 压测参数](https://docs.vllm.ai/en/latest/cli/bench/serve/)

```bash
vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset-name random --random-input-len 1024 --random-output-len 64 \
  --random-range-ratio 0 --ignore-eos --num-warmups 4 --num-prompts 64 \
  --seed 0 --request-rate 2 --percentile-metrics ttft,itl \
  --metric-percentiles 50,95
```

等这一轮跑完，只把 `--request-rate` 改成 `8` 再跑。两轮都记录成功数、输出 token/s、TTFT P95 和 ITL P95。要是吞吐涨了、TTFT 却更慢，先查 `/metrics` 里的 `vllm:num_requests_waiting` 和排队时间，判断额外延迟是否主要花在轮到计算之前。压测看到的是流式客户端收到输出的间隔，若一次收到多个 token，还要靠服务端指标判断模型每步的间隔。 [vLLM 服务指标](https://docs.vllm.ai/en/latest/usage/metrics/)

每轮还能接进多少请求，也取决于显存里还能留出多少 KV 块。多卡部署可以把历史沿 token 位置切开（DCP），每张卡少存一部分 KV，做注意力时再合并结果。 [KV 块容量算例](generation.md#一个位置要存多少字节) · [注意力与长序列内核](attention.md)

## 15.2 KV Cache 的生成、复用与交接

### 一个位置要存多少字节

设模型有 $N$ 层，每层每个位置有 $h_{kv}$ 个 KV 头。多个查询头如果共用一份 KV，这份 KV 只存一次。每个 KV 头保存 $d$ 个 K 元素和 $d_v$ 个 V 元素，每个元素占 $b$ 字节。已经缓存 $T$ 个位置时，逻辑大小为

$$
B_{\mathrm{KV}}=N\,T\,h_{kv}(d+d_v)\,b.
$$

以 32 层、8 个 KV 头、K 和 V 的头宽均为 128、每元素 2 字节为例，一个位置占 $32\times8\times(128+128)\times2=131072$ 字节，即 128 KiB。刚才三个输入位置占 384 KiB，同样的模型存 4096 个位置就是 512 MiB。

如果每块能放 16 个位置，一块就有 2 MiB。4096 个位置正好用满 256 块。再追加一个 token，就要给这条请求分配第 257 块，块容量合计 514 MiB。最后一块只用了 1 个位置，剩余 15 个留给这条请求继续写。这个账只算一份完整历史的 KV 块，不含模型权重等显存开销。

PagedAttention 论文用的是每块 4 个位置的例子。读图时先看中间的块表。左边的逻辑块 0、1、2 是请求按先后顺序看到的三块，右边对应的显存块编号是 7、1、3。模型按块表读历史，物理块不必挨在一起。当最后一块写满，找一块可用的显存块，往表里加一项就能继续写。 [PagedAttention 论文](https://arxiv.org/html/2309.06180v1#S4)

### 从头匹配同一条前缀

同一条请求里，Decode 接着用自己已经算好的 KV。两条不同的请求也可能共享一段开头，例如同一句系统提示。后一条请求可以接着用那段开头的 KV，后面的新内容照常计算。这叫**前缀缓存复用**。

假设每块有两个 token，引擎只复用完整块。旧输入是 `[A,B,C,D,E,F]`，新输入是 `[A,B,C,X,E,F]`。从左往右比，前 3 个 token 一样，真正能复用的是第一块 `[A,B]`。第二块里 `D` 换成了 `X`，所以从 `C` 开始重新计算。第三块虽然仍是 `[E,F]`，计算它时看到的前文已经变了，也得重算。

vLLM 会把上一块的标识与当前块的 token 一起用于识别缓存。两次用户文本一样，如果前面的系统提示或聊天模板变了，模型收到的前缀也可能不同。跨实例复用还要核对模型和附加权重（adapter）的版本、token 位置、KV 精度和分片布局。

命中只跳过前缀位置自己的计算。比如上面的新输入算到 `X` 时，它仍会读取前面匹配到的 `[A,B]` 的 KV，也会读取本次重算出来的 `C` 的 KV。 [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)

沿用 4096 个输入 token 的例子。三条请求的前 3072 个 token 一样，其余各不相同。如果同一个实例允许共享，后两条都命中了已经算好的前缀，那么只看三条请求同时持有的输入 KV，前缀只占一份 384 MiB，每条请求独有的 1024 个位置各占 128 MiB。合计 768 MiB，每条各存一份则要 1536 MiB。共同前缀越长，三条请求能省下的物理块越多。

### KV 块池用满了，vLLM 先回收哪块？

假设前面的请求 A 和 B 共用一个前缀块。A 结束后，这块还被 B 使用，不能拿去存别的内容。B 也结束后，引用数降到 0，这块才回到可分配队列。开启前缀缓存时，块里的 KV 可以暂时保留，后续请求仍有机会命中。重新命中就把这块移出队列，供新请求使用。

如果要给新 token 分配块，vLLM V1 从可分配队列的队头取。若取到的块还存着旧前缀，就先删除它的缓存索引，再把块交给新请求。这是空闲块上的 LRU（优先淘汰最久未用的块）。同一个请求一次释放多个块时，靠后的块先入队，让更可能被共享的开头留得久一些。腾出来的块仍在引擎的块池里，因此回收后用 `nvidia-smi` 看到的进程显存可能没变。 [vLLM 的块释放与淘汰规则](https://docs.vllm.ai/en/latest/design/prefix_caching/#eviction-lru)

如果队列里的块不够，新请求就继续排队。若正在生成的请求也需要更多块才能前进，调度器可能暂停一个运行中的请求，释放它占用的块。V1 默认在恢复执行时重算所需的 KV，再接着生成。选择暂停哪个请求由调度策略决定，LRU 管的是已经没人使用的块。 [vLLM 的抢占与重算](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption)

排查时，把等待请求数、KV 块池使用率和抢占计数放到同一段时间里看。若块池使用率一直接近上限，同时抢占计数持续增加，可以先降低并发上限做一次对照，再看重算、TTFT 和 ITL 的变化。 [vLLM 服务指标](https://docs.vllm.ai/en/latest/usage/metrics/)

### 选就地复用、搬运、恢复或重算

| 缓存在哪里 | 怎么处理 | 时间花在哪里 |
| --- | --- | --- |
| 当前实例的显存 | 就地引用 | 查找和校验 |
| 另一台实例 | 搬到当前实例 | 等传输、搬运、装入接收端 |
| 主机内存或共享存储 | 读回显存 | 读存储、传到 GPU、装入 |
| 找不到可用缓存，或取回太慢 | 在当前实例重算 | 等待算力和 prefill |

还是拿 4096 个输入 token 举例。当前 GPU 上没命中，但主机内存或共享存储里有匹配的前 3072 个 token 的完整 KV 块。引擎把这些块读回显存，再从第 3073 个 token 开始计算剩下的 1024 个位置。 [vLLM 的 KV 卸载与分层缓存](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)

比如接收端已有大部分前缀，只缺 4 个每块 2 MiB 的 KV 块。若传输速率是 4 GiB/s，搬 8 MiB 约用 2 ms。查找、等待和装入再花 3 ms，总共约 5 ms。本地排队加重算若只要 4 ms，重算更早就绪。比较时，两条路径都从决定如何获取这份 KV 算起，量到下一次模型计算能读到它为止。 [缓存感知路由](inference-systems.md#162-缓存感知路由前缀命中排队与搬运成本)

### KV 搬到一半失败，怎么接着算

收到字节以后，接收端还要把它们装到本地缓存，并核对它们对应哪一层、哪些 token 位置和哪份模型权重。支持回退重算时，可以从已确认可用的连续前缀接着算。比如六个 token 每两个一块，只有第一块 `[A,B]` 确认可用，就从 `C` 开始处理剩余输入。如果首 token 已发给客户端，恢复后把它作为第一次 decode 的输入，接着交付第 2 个 token。 [vLLM 的 KV 加载失败恢复示例](https://docs.vllm.ai/en/latest/examples/disaggregated/kv_load_failure_recovery_offline/)

用同一个输入验收。先本地重算，再用恢复或搬运得到的缓存，比较第一次 decode 的词表分数（logits）。然后给两边送入**同一个**新 token，再比较一次，确认追加后的缓存也能正确读。故意让第二块加载失败时，再核对恢复后的输出顺序和结果。

### 问：提示词都一样，为什么还要做一点 Prefill？

要采样首 token，得先拿到提示词最后一个位置的词表分数。KV Cache 存的是注意力用的 $K,V$，通常还需要把末尾输入再跑一次来得到分数。例如 vLLM 的实现会给最后一个 token 留出重算空间，按完整块复用时可能连同它所在的整块一起算。所以同一段提示再跑一次，仍可能看到少量 prefill。 [vLLM 的缓存命中实现](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)

### 问：首 token 更快了，为什么后面的 token 还是慢？

还是用 4096 个输入 token、生成 3 个 token 的例子。同一实例、相同负载，先从空缓存开始，再让同一请求命中前 3072 个 token 的 KV。下面沿用 15.1 节的到达时间，假设热缓存让 Prefill 省下 10 ms，后续 Decode 用时相同。

| 对比项 | 冷缓存 | 热缓存 |
| --- | ---: | ---: |
| 复用的输入 token 数 | 0 | 3072 |
| 本次 Prefill 要计算的输入 token 数 | 4096 | 1024 |
| 收到第 1、2、3 个输出的时间 | 40、55、75 ms | 30、45、65 ms |
| 首 token 延迟（TTFT） | 40 ms | 30 ms |
| 相邻 token 间隔（ITL） | 15、20 ms | 15、20 ms |

在这个算例里，三个输出都提前了 10 ms，彼此的间隔一样。使用全局注意力时，Decode 每一步仍要用到全部 4096 个输入位置的 KV。 [vLLM 自动前缀缓存的适用范围](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

实测时，两组都先用无关输入预热模型。冷组确认目标前缀尚未缓存，热组提前用一条请求把共享前缀填好，然后再发同一个待测请求。可以用测量前后 `vllm:prefix_cache_hits` 的增量确认命中的 token 数。这个计数在 Prometheus 文本里带 `_total` 后缀。 [vLLM 服务指标](https://docs.vllm.ai/en/latest/usage/metrics/)

### 问：KV 交接花了 6 ms，会算到 TTFT 还是 ITL？

假设请求在 0 ms 发出，KV 从 38 ms 开始传，到 44 ms 在接收端装好。客户端在 40 ms 收到首 token。Decode 实例在 44 ms 已拿到首 token，可以立即做第一次 decode，再花 4 ms 算出并交付第 2 个 token。

这样 TTFT 是 40 ms，第一个 ITL 是 $48-40=8$ ms。6 ms 的交接里，前 2 ms 和首 token 交付前的工作重叠，剩下 4 ms 才要在首 token 之后等。若服务选择等 KV 装好再发首 token，就用新的交付时间重算两个指标。 [vLLM 的 Prefill／Decode 分离部署](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
