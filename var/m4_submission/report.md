# M4 实验报告

## 实现与版本

- 姓名/学号：吴美琪 / 525033910001
- 代码提交：`44b2d49`。
- 主要修改：在 `training_lab_code/data.py` 实现 S1，在 `training_lab_code/student.py` 实现 S2，在 `generation_lab_code/sampling.py` 实现 G1–G3。S3、checkpoint 和训练主循环沿用框架实现。
- 本次复核：2026-12-10，在 WSL Ubuntu、Python 3.13 环境按当前 HEAD `44b2d49` 重跑，M1–M4 累计 86 项通过，M4 提交产物检查也通过。记录见 `var/m4_submission/test-results.txt` 和 `var/m4_submission/local-evidence-check.txt`。

## 正确性

连续数据 `[0,1,2,3]` 取长度 3 的窗口时，输入为 `[0,1,2]`，目标为 `[1,2,3]`，即目标始终向右错一位。

固定 batch 过拟合 100 步时，loss 从 `5.706410` 降到 `0.000510`。连续训练和三步保存后恢复训练的参数最大绝对差为 `0.0`，两种训练的对应 loss 完全一致。恢复内容包括模型参数、优化器状态、训练步数和随机状态。

梯度累积测试比较了多个等大小 microbatch 与一次等效大 batch，参数更新结果一致。验证 loss 按每个 batch 的有效 token 数加权，而不是直接平均 batch 平均值。

排查过的问题是 Windows 下 PyTorch 加载 `c10.dll` 时出现 `WinError 1114`。PyTorch 包和 DLL 文件存在，但 Windows 导入仍失败，因此改用 WSL 中的独立 Python 环境运行验收。WSL 中 M4 累计测试通过，项目代码无需为了这个环境问题修改依赖。

## 公开 TinyStories 子集短训

使用 Stanford 原作业链接的公开 TinyStories V2 GPT4 文本，从训练和验证文件分别取约 2 MiB 和 1 MiB 的前缀，截到文档结束标记。只用训练文本拟合 640 词的增量 BPE，分别得到 776,945 个训练 tokens 和 387,256 个验证 tokens。数据来自公开语料，词表为本实验自训。[数据来源](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)

在 WSL 的 CPU 上从头训练 500 步，使用 4 线程、FP32 和训练种子 42。模型为 2 层、宽度 64、4 头、上下文长度 64，batch size 为 4，梯度累积为 1。每步处理 256 tokens，每 50 步评估同一组 2,048 个验证 tokens。

| 步数 | 已训练 tokens | 验证损失 |
|---:|---:|---:|
| 0 | 0 | 6.5376 |
| 100 | 25,600 | 5.0296 |
| 250 | 64,000 | 4.2464 |
| 500 | 128,000 | 3.9552 |

最终困惑度为 52.21，训练入口记录耗时约 6.00 秒，平均吞吐约 21,351 tokens/秒。

![M4 短训曲线](../m4_stanford_pilot/curve.svg)

以 `Once upon a time` 为 prompt，temperature 1.0、top-p 0.9，生成上限 64 tokens。续写开头为 “, there had her rom to learnnet. She had a cobugbowed heon together.”，已出现短语结构，仍有拼写和语句断裂。[训练配置](../m4_stanford_pilot/run/config.json) · [逐步指标](../m4_stanford_pilot/run/metrics.jsonl) · [运行摘要](../m4_stanford_pilot/run/summary.json) · [完整生成](../m4_stanford_pilot/sample.json)

## 流程理解

训练一步依次执行 `zero_grad`、前向计算、交叉熵、反向传播、全局梯度裁剪和 `optimizer.step()`。梯度累积时，每个 microbatch 的 loss 除以累积次数后再反传，最后只更新一次参数。

验证时确认的一个不变量是输入和目标都为 `[B,T]`，并且每个目标位置对应输入右侧紧邻的 token。断点恢复实验还确认，恢复后的参数轨迹与连续训练一致。
