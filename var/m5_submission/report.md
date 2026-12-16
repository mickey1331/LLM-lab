# M5 RoPE 对照实验

实验配置提交 `64d9078`，复用 M4 的训练和采样代码。2026-12-10 在 WSL Ubuntu、Python 3.13 环境按当前 HEAD `44b2d49` 重跑，M1–M5 累计 91 项通过，M5 提交产物检查也通过。记录见 `var/m5_submission/test-results.txt` 和 `var/m5_submission/local-evidence-check.txt`。训练前的假设是短上下文里 RoPE 会降低验证损失，计划见 `experiment_plan.md`。

数据由仓库 TinyStories 样本切出 500 篇训练和 100 篇验证，词表大小 640。两组都在同一台 Windows CPU 上用 FP32 训练，以 4×64 token 为一次更新，共 250 步。模型结构、训练种子 42、日程和验证集前 2,048 个 token 固定。两份配置只改变 `model.use_rope`。逐 token 损失用自然对数计算。

| 运行 | 参数量 | 训练 token | 用时（秒） | 起始验证损失 | 最终验证损失 | token/秒 | 峰值 CUDA 显存 |
|---|---:|---:|---:|---:|---:|---:|---|
| RoPE | 188,736 | 64,000 | 4.886 | 6.525822 | 4.580717 | 13,099 | CPU |
| NoPE | 188,736 | 64,000 | 3.527 | 6.527825 | 4.578185 | 18,144 | CPU |

按训练 token 和耗时作图分别见 `curve.svg`、`time_curve.svg`。两组都按计划结束。关闭 RoPE 后少了对 Q 和 K 的旋转操作。单次测试耗时只有几秒，报告的时间包含初始化、验证和保存，计时也可能受缓存和机器负载影响。

## 同条件生成

两组使用 `Once upon a time`、temperature 0.8、top-p 0.9、种子 42，上限均为 64 个 token。完整续写如下。

**RoPE，64 个 token**

```text
, a b, that. These to she kles and Max anding. She cl it.
The took the hisound, there re, "Iaref away to thoughta hed to found theitedw
Once upon to f a s bom o dog
Tay. The
```

**NoPE，27 个 token，最后抽到 EOS**

```text
, a bu tnd to from and notindered,ameing.
L could sake. Theed.<|endoftext|>
```

两组都能拼出一些高频词和标点，句子仍断裂。RoPE 输出里再次出现了 “Once upon”，NoPE 更早结束。单个样本不足以把重复和结束位置归因到位置编码。

最终每 token 损失差只有 0.002532，本轮数据没有支持 RoPE 能降低损失的假设。一个可能的原因是，长度 64 的短窗口里局部词形和搭配能解释不少预测，而因果掩码限制了每个位置可见的前缀。若要检验位置编码在远距离信息上的作用，可以固定训练 token 数，增加上下文长度，并换多个训练种子重复同一对照。当前数据和词表都是本地小样本，结果的适用范围也限于这次短训练。
