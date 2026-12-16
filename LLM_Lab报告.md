# LLM_Lab报告

吴美琪 · 525033910001

## 1. 最终代码版本

- [GitHub 仓库](https://github.com/mickey1331/LLM-lab)
- 最终代码快照，GitHub `main` 的提交 [`edd34b1fb1478f45a3b1156072c8165e0fa6b82c`](https://github.com/mickey1331/LLM-lab/commit/edd34b1fb1478f45a3b1156072c8165e0fa6b82c)。其中算法实现截至 `44b2d49`，之后的提交添加了 M4 短训产物。
- [README 的代码改动清单](README.md#代码改动清单)以教学骨架 `c23e205` 为基准。各阶段的题目和接口见[课程说明](README.md#从哪里开始)和 [PDF 接口对照](docs/pdf_interfaces.md)。

## 2. 课程问题、实现和验证

我在 WSL Ubuntu（Python 3.13）里跑了各阶段的验收。M1 到 M5 累计分别通过 **49、68、77、86、91 项**，M4 和 M5 的实验产物也通过了检查。增量 BPE 的 9 项选做测试是单独跑的。

### M1 · Byte-level BPE

| 题目 | 完成位置 | 验证 |
|---|---|---|
| `train_bpe`，A1–A4 | [naive.py](tokenizer_lab_code/naive.py#L8) 的 `count_pairs`、`select_pair`、`merge_sequence`、`record_merge`。公开入口为 [api.py](tokenizer_lab_code/api.py) | 检查加权和重叠计数、平局顺序、非重叠合并、空语料和端到端训练 |
| `tokenizer`，C1–C2 | [tokenizer.py](tokenizer_lab_code/tokenizer.py#L55) 的 `encode_pretoken` 与 `decode`。`encode`、`encode_iterable` 和 `from_files` 走框架的公开入口 | 检查合并 rank、双文件读取、流式迭代、中文和 emoji 往返、特殊标记边界 |

分词里容易混淆的是计数和实际合并。拿 `aaa` 举例，扫描时会数到两处 `aa`，但从左往右合并一轮后，只会得到 `(aa, a)`。训练时先看频次，平局就按原始 bytes 二元组的字典序取较大者。编码时按训练留下的 merge rank 决定顺序，碰到特殊标记就把两边分开处理。

中文和 emoji 的字节可能分在几个 token 里，所以解码时先把字节拼起来，再一次性按 UTF-8 解码。仅检查能否还原原文还不够，即使只用单字节 token 也能还原。我还核对了 token ID、合并顺序和特殊标记的边界。

用仓库里的 tiny 语料试跑时，预分词得到 62 个片段，其中 33 个互不相同。词表做到 280 个词条，一共合并了 23 轮。前 3 轮依次是 `h + e`（10 次）、`t + he`（7 次）、`a + n`（7 次）。`你好，hello world!🙂` 可完整还原，`a<|endoftext|>a` 编码为 `[97, 256, 97]`。 [分词报告与合并记录](var/m1/report.md)

### M2 · Transformer

| 题目 | 完成位置 | 验证 |
|---|---|---|
| `linear`、`embedding`、`rmsnorm`、`positionwise_feedforward`、`softmax`，T1–T6 | [layers.py](transformer_lab_code/layers.py) 的 `Linear`、`Embedding`、`RMSNorm`、`silu`、`SwiGLU`、`softmax` | 模块数值快照、直接调用、归一化和 softmax 轴检查 |
| `scaled_dot_product_attention`、`rope`、`multihead_self_attention`，T7–T9 | [attention.py](transformer_lab_code/attention.py) 的 `scaled_dot_product_attention`、`RotaryPositionalEmbedding.forward` 和 `causal_mask`。框架的 `MultiHeadSelfAttention` 组装投影、多头与旋转 | 2D/4D attention、mask 方向、RoPE 零位置与范数保持、多头数值快照 |
| `transformer_block`、`transformer_lm`，T10–T11 | [model.py](transformer_lab_code/model.py) 的 `TransformerBlock.forward` 和 `TransformerLM.forward` | block 和完整模型数值快照、截短输入、因果性和有限梯度 |

这里用 B、T、D、H、F、V 分别表示 batch size、序列长度、模型宽度、头数、FFN 宽度和词表大小。我按前向传播的顺序核对张量形状。Embedding 先把 `[B,T]` 转为 `[B,T,D]`。Q、K、V 各拆为 `[B,H,T,D/H]`，attention 分数为 `[B,H,T,T]`，按 key 轴做 softmax，因为每个 query 的权重分布覆盖其可见 key。分数除以 `sqrt(D/H)`，以控制点积尺度。因果 mask 保留对角线，当前位置可以利用当前输入去预测下一个 token。我用这个性质检查 mask 的方向：只改后面的 token，前面位置的 logits 应该保持一致，测试结果也确实如此。

RoPE 在 Q、K 的相邻维对上按位置旋转，保留向量范数。Q 与 K 的内积由两者旋转角度之差决定，因此显式带入相对位置。两段 pre-norm 残差依次为 `y=x+Attention(RMSNorm(x))` 和 `z=y+FFN(RMSNorm(y))`。最终 LM head 输出 `[B,T,V]` 的 logits，由交叉熵和采样分别使用。可训练张量由 `Parameter` 注册，各 block 由 `ModuleList` 注册。RoPE 的正余弦缓存是随模型迁移设备的 buffer。

在无偏置、SwiGLU、输入和输出嵌入独立的配置下，每个 block 的参数量为 `4D²+3DF+2D`，L 层模型总参数量为 `2VD+L(4D²+3DF+2D)+D`。取 `V=10000, D=256, L=4, H=8, F=704`，得到 **8,333,568** 个参数。

每层主要矩阵运算中，Q/K/V 投影、注意力分数、对 V 加权、输出投影及 FFN 约需 `6BTD²`、`2BT²D`、`2BT²D`、`2BTD²`、`6BTDF` FLOPs。固定其余维度，T 翻倍时，分数和对 V 加权各增至四倍，其余三类增至两倍。[M2 验收记录](var/m2/test-results.txt)

### M3 · 损失函数和优化器

| 题目 | 完成位置 | 验证 |
|---|---|---|
| `cross_entropy`，O1 | [losses.py](training_lab_code/losses.py#L6) 的 `cross_entropy` | 大 logits、任意前导维度、梯度及参考结果 |
| `adamw`，O2–O3 | [optimizer.py](training_lab_code/optimizer.py#L15) 的 `AdamW.step` | 一步手算和数值快照，无梯度参数跳过更新 |
| `learning_rate_schedule`，O4 | [optimizer.py](training_lab_code/optimizer.py#L52) 的 `cosine_schedule` | 零 warmup、warmup 边界、日程终点和超出日程 |
| `gradient_clipping`，O5 | [optimizer.py](training_lab_code/optimizer.py#L70) 的 `clip_gradients` | 跨参数全局范数和裁剪后的梯度 |

算交叉熵时，我用一组很大的 logits 检查数值稳定性。每个 token 的损失是 `logsumexp(z) - z_target`。先减掉这一行的最大值，两项会减去同一个常数，而指数的输入都变成了非正数，可以避开溢出。对 logits `[10000,9999,-10000]` 选第二项作为目标，损失约为 1.313262，梯度约为 `[0.731059,-0.731059,0]`。困惑度为平均 token 损失的指数，适用于相同 tokenizer 和评估数据下的比较。

AdamW 用一阶矩平滑梯度、用二阶矩缩放更新，按步数做偏差修正，并从当前权重单独扣除衰减项。手算例中，初始参数 2、梯度 3、学习率 0.1、β₁=0.5、β₂=0.9、衰减 0.1 时，更新后 `m=1.5`、`v=0.9`、参数约为 1.88。P 个 FP32 参数的权重、梯度和两个矩共约 `16P` bytes，激活和临时张量另计。

warmup 从较小步长开始，训练初期逐渐加大学习率，随后按余弦降至下限。示例在第 0、10、55、100、110 步分别为 0、0.001、0.00055、0.0001、0.0001。裁剪把所有参数的梯度看作同一向量，超过上限时统一缩放，方向保持不变。梯度分量 3、4 裁到范数 2 后约为 1.2、1.6。PyTorch 默认累加梯度，应在新一轮更新开始时清零，有意累积时在 microbatch 之间保留梯度。

| SGD 学习率 | 起始损失 | 最后记录损失 | 观察 |
|---:|---:|---:|---|
| 1 | 26.2714 | 21.7399 | 下降较慢 |
| 10 | 26.2714 | 3.53075 | 稳定下降 |
| 100 | 26.2714 | 2.45 × 10⁻²³ | 在此目标函数上收敛 |
| 1000 | 26.2714 | 2.44 × 10¹⁸ | 发散 |

在这个小实验里，学习率 100 降得最快，换成 1000 就发散了。另一个 toy 目标上的 AdamW 损失从 6.243297 降到 0.003997。这些步长只对应这里的目标函数。[原始数值](var/m3/toy_results.json) · [学习率曲线](var/m3/schedule.svg)

### M4 · 训练、评估、恢复和生成

| 题目 | 完成位置 | 验证 |
|---|---|---|
| `data_loading`，S1 | [data.py](training_lab_code/data.py#L11) 的 `get_batch` | 输入和目标错位一格，形状均为 `[B,T]`、dtype 为 long |
| `checkpointing` | 框架 [checkpoint.py](training_lab_code/checkpoint.py#L32) 的保存与加载接口 | 序列化、加载步数与连续训练对照 |
| `training_together`，S2–S3 | [student.py](training_lab_code/student.py#L16) 的训练一步实现和框架提供的 token 加权验证汇总，由 [train.py](lab_tools/train.py#L55) 调用 | 梯度累积与等效大 batch 一致，固定 batch 可过拟合，支持暂停和恢复 |
| `decoding`，G1–G3 | [sampling.py](generation_lab_code/sampling.py) 的 `last_logits`、`temperature_probabilities`、`nucleus_keep` | greedy、top-p 阈值边界、EOS 停止和截断上下文 |

训练时从连续 token 中抽长度 T 的窗口，目标向右移一位。训练一步依次清零、前向算交叉熵、反传、全局裁剪和更新。等大小的 microbatch 各用损失除以累积次数再反传，最后只调用一次更新。验证按各 batch 的 token 数加权，可以正确处理较短的尾 batch。

正式跑短训前，我先拿同一个 batch 反复训练 100 步，损失从 5.706410 降到了 0.000510。再把直接跑 6 步和跑 3 步后保存、恢复、再跑 3 步作对比，两边每一步的对应损失一致，参数最大绝对差是 0.0。恢复时保存了模型、优化器、步数和随机状态。Windows 上导入 PyTorch 时遇到了 `c10.dll` 错误，最后换到 WSL 跑验收。[正确性数据](var/m4_checks/verification.json)

生成取最后一个位置的 logits 预测下一个 token。正 temperature 通过 logits 除以温度改变分布，温度为 0 时走 greedy。top-p 保留累积概率首次达到阈值的最短前缀，再归一化取样。超过上下文长度时使用最近窗口，抽到 EOS 或生成步数达到上限时停止。

#### 公开 TinyStories 子集短训

使用 Stanford 原作业链接的公开 TinyStories V2 GPT4 文本，从训练和验证文件分别取约 2 MiB 和 1 MiB 的前缀，截到文档结束标记。只用训练文本拟合 640 词的增量 BPE，分别得到 776,945 个训练 tokens 和 387,256 个验证 tokens。数据来自公开语料，词表为本实验自训。[数据来源](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)

在 WSL 的 CPU 上从头训练 500 步，使用 4 线程、FP32 和训练种子 42。模型为 2 层、宽度 64、4 头、上下文长度 64，batch size 为 4，梯度累积为 1。每步处理 256 tokens，每 50 步评估同一组 2,048 个验证 tokens。

| 步数 | 已训练 tokens | 验证损失 |
|---:|---:|---:|
| 0 | 0 | 6.5376 |
| 100 | 25,600 | 5.0296 |
| 250 | 64,000 | 4.2464 |
| 500 | 128,000 | 3.9552 |

跑到第 500 步时，困惑度是 52.21。日志记录耗时约 6.00 秒，平均每秒处理约 21,351 个 token。

![M4 短训曲线](var/m4_stanford_pilot/curve.svg)

以 `Once upon a time` 为 prompt，temperature 1.0、top-p 0.9，生成上限 64 tokens。续写开头为 “, there had her rom to learnnet. She had a cobugbowed heon together.”，已出现短语结构，仍有拼写和语句断裂。[训练配置](var/m4_stanford_pilot/run/config.json) · [逐步指标](var/m4_stanford_pilot/run/metrics.jsonl) · [运行摘要](var/m4_stanford_pilot/run/summary.json) · [完整生成](var/m4_stanford_pilot/sample.json)

### M5 · RoPE / NoPE 受控比较

我原本想看看，在上下文只有 64 个 token 的情况下，RoPE 能不能让验证损失更低。实验沿用 [M2 的 attention](transformer_lab_code/attention.py) 和 [M4 的训练循环](lab_tools/train.py)，两组只改变 `model.use_rope`。用仓库 TinyStories 样本切出的 500 篇训练和 100 篇验证，共用 640 词表。固定 CPU、FP32、种子 42、batch size 4、上下文 64、学习率日程、250 次更新和前 2,048 个验证 tokens。[实验计划](var/m5_submission/experiment_plan.md) · [RoPE 配置](var/local_experiments/m5_baseline/config.json) · [NoPE 配置](var/local_experiments/m5_candidate/config.json)

| 运行 | 参数量 | 训练 tokens | 用时（秒） | tokens/秒 | 验证损失（初始 → 最终） | 峰值 CUDA 显存 |
|---|---:|---:|---:|---:|---|---|
| RoPE | 188,736 | 64,000 | 4.886 | 13,099 | 6.525822 → 4.580717 | CPU，未使用 CUDA |
| NoPE | 188,736 | 64,000 | 3.527 | 18,144 | 6.527825 → 4.578185 | CPU，未使用 CUDA |

![M5 按训练 token 比较](var/m5_submission/curve.svg)

![M5 按耗时比较](var/m5_submission/time_curve.svg)

同用 `Once upon a time`、temperature 0.8、top-p 0.9、种子 42 和 64 个新 token 上限。RoPE 样例开头为 “, a b, that. These to she kles and Max anding.”，达到长度上限。NoPE 样例开头为 “, a bu tnd to from and notindered,ameing.”，在第 27 个新 token 抽到 EOS。两份输出均有句子断裂，单个样例不足以判断结束位置是否由 RoPE 造成。[RoPE 生成记录](var/local_experiments/m5_baseline/sample.json) · [NoPE 生成记录](var/local_experiments/m5_candidate/sample.json)

跑完以后，NoPE 的验证损失反而低了 0.002532 nats/token。差值很小，而且只跑了一个种子，这次结果不足以支持原来的猜测。关闭 RoPE 的一组用时更短，不过两组都只跑了几秒，初始化、验证、保存和机器负载都可能影响计时。如果继续做，我会固定训练 token 数，拉长上下文，并多换几个种子。

## 3. 额外实验与探索

- **增量 BPE（B1–B3）。** 在 [incremental.py](tokenizer_lab_code/incremental.py#L12) 实现 pair 到受影响词条的索引、词频加权的计数增量更新和索引维护。用同一缓存检查与朴素版逐轮一致，并通过 9 项测试。该实验验证了输出等价，未在同规模语料上做严格速度对比。[增量测试日志](var/m1/incremental-test-results.txt)
- **两种 TinyStories 来源上的短训。** 除公开前缀外，还在仓库 fixture 子集上完成 50 步、12,800 tokens 的试验。fixture 运行最终的验证损失为 5.9207，耗时 41.25 秒。两次运行使用的语料和 tokenizer 不同，两份损失各自描述对应运行。[fixture 运行摘要](var/m4_tinystories_fixture_short/run/summary.json)
- **按时间和 token 两种横轴展示 M5。** 相同 token 预算的曲线用于观察统计效率，耗时曲线反映这台 CPU 上包含验证和保存的整体进度。原始运行记录与相同生成条件一起保存在 M5 清单中。[M5 清单](var/m5_submission/submission.json)

### OpenWebText 选做实验

从 Stanford CS336 发布的 OpenWebText 子样本中分别取约 8 MiB 训练文本和 2 MiB 验证文本，各截到最后一个完整的 `<|endoftext|>`。训练、验证前缀分别包含 1,731 和 423 个结束标记。只用训练文本训练增量 BPE，得到 32,000 个词条，执行 31,743 次合并，最长词条为 32 字节。预分词约 0.41 秒，BPE 合并阶段约 6.94 秒。编码后训练集和验证集分别有 1,867,630 和 478,464 个 token。[语料来源及 SHA-256](var/owt_exploration/source.json) · [数据清单](var/owt_exploration/data/manifest.json)

换成这套数据和词表后，我用同一个 Transformer 和训练循环从头跑了 300 步。模型还是 2 层、宽度 64、4 头、上下文长度 64，每步处理 256 个 token。训练用 CPU、FP32、4 线程和种子 42，每次都评估同一组 2,048 个验证 token。

| 步数 | 已训练 token | 验证损失 |
|---:|---:|---:|
| 0 | 0 | 10.3725 |
| 100 | 25,600 | 7.9981 |
| 200 | 51,200 | 7.8300 |
| 300 | 76,800 | 7.7671 |

最终困惑度为 2,361.51，训练入口记录耗时 20.59 秒，平均吞吐约 3,730 tokens/秒。用 `The history of science` 作为 prompt，temperature 1.0、top-p 0.9、种子 42，模型能接上一些英语短语，但连起来还读不成通顺的句子。增量 BPE 与 tokenizer 回归测试共 19 项通过。两种语料的词表、验证文本和训练规模不同，因此这里仅比较同一次运行中损失的变化。[训练配置](var/owt_exploration/run/config.json) · [训练指标](var/owt_exploration/run/metrics.jsonl) · [生成样例](var/owt_exploration/sample.json)

![OpenWebText 短训的损失曲线](var/owt_exploration/curve.svg)

`var/` 下保留了本报告引用的小型实验材料，包括配置、日志、曲线和生成样例。模型 checkpoint 和训练数据需从原实验目录或数据来源取得。
