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

## 短训练

本次从仓库文档列出的公开 TinyStories 数据集（Hugging Face）下载了训练集和验证集的开头字节范围。训练前缀为 2,097,152 bytes，验证前缀为 1,048,576 bytes；分别保留最后一个完整 `<|endoftext|>` 边界之前的数据，得到 2,528 个以文档结束标记结尾的训练片段和 1,293 个验证片段。验证文本开头是一段疑似不完整的故事，本次按源文件保留。前缀 SHA256 分别为 `419109ded912b404dd33edf2984b0f00753f33f6f39f5dbe0c22b354962b003a` 和 `3b68bec657af4c8b7c5ee5e994c4142c65d9ca08970dc17957ab32742906f108`；截断后文本 SHA256 为 `e6b53e06a5af3ec0234190230ce6d6a50cbbf55d94bfc19a3938c1d9b036a0e6` 和 `f44454fd625aaa76d5c7ba2122801a29e6e9c57e3572189eae9286b82eba82ff`。下载文件和记录位于 `var/m4_tinystories_online_short/source/`。数据仍是公开原始 TinyStories 子集，不是课程平台预处理好的 tokenizer/NPY 数据；仓库没有公开该平台 bundle 的下载地址。

只用训练子集训练了 640 大小的增量 BPE tokenizer，再将训练和验证文本分别编码为 776,945 和 387,256 tokens。M4 短训练在 CPU 上运行 50 步，模型为 2 层、`d_model=64`、上下文长度 64、4 个 attention heads、batch size 4、梯度累积 1、随机种子 42、FP32。每次更新处理 256 tokens，总计处理 12,800 training tokens。验证固定评估前 2,048 tokens。验证 loss 从第 0 步的 `6.5376` 降到第 50 步的 `5.8957`，耗时 `41.42` 秒，速度约 `309.06` tokens/秒，峰值 CUDA 显存不适用。tokenizer、数据 manifest、运行配置、曲线、checkpoint 和指标位于 `var/m4_tinystories_online_data/` 与 `var/m4_tinystories_online_short/`；提交清单中的曲线副本是 `var/m4_submission/curve.svg`。

## 生成

- Prompt：`Once upon a time`
- 随机种子：42
- temperature：0.8
- top-p：0.9
- 最大新 token 数：64
- 实际生成：`they was so g them tre lot L had4 plain ux�very the he He he named Itful…`。完整记录见 `var/m4_tinystories_online_short/sample.json`。模型未在 64 tokens 内生成 EOS，输出较粗糙并包含 byte-level 解码产生的替换字符。

生成时只取最后一个位置的 logits，因为该位置负责预测下一个 token。temperature 调整概率分布的尖锐程度，top-p 保留按概率排序后达到阈值的最短前缀。输入超过上下文长度时只保留最近窗口，遇到 EOS 后停止。本次生成未触发 EOS，达到 64 token 上限后结束。

## 流程理解

训练一步依次执行 `zero_grad`、前向计算、交叉熵、反向传播、全局梯度裁剪和 `optimizer.step()`。梯度累积时，每个 microbatch 的 loss 除以累积次数后再反传，最后只更新一次参数。

验证时确认的一个不变量是输入和目标都为 `[B,T]`，并且每个目标位置对应输入右侧紧邻的 token。断点恢复实验还确认，恢复后的参数轨迹与连续训练一致。
