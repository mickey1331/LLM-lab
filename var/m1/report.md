# M1 分词实验

- 姓名/学号：吴美琪 / 525033910001
- 代码提交：A 版 `06777e5`，增量 B 版 `60489e1`。
- 本次复核：2026-12-10，在 WSL Ubuntu、Python 3.13 环境按当前 HEAD `44b2d49` 重跑。M1 必做测试结果为 49 项通过，B 版选做测试为 9 项通过，记录见 `var/m1/test-results.txt` 和 `var/m1/incremental-test-results.txt`。

使用 `tokenizer_lab_data/tiny.txt` 生成预分词缓存。缓存包含 62 次片段出现和 33 种不同片段。目标词表大小为 280，实际词表大小为 280，共完成 23 次合并。前三次合并分别是 `h` 与 `e`（10 次）、`t` 与 `he`（7 次）、`a` 与 `n`（7 次）。频次相同时选择原始 bytes 二元组字典序较大的 pair，编码新文本时按训练得到的 merge rank 执行。

`aaa` 中有两个重叠的 `aa` 位置，因此统计频次是 2。一次从左向右的非重叠合并先合并前两个字节，结果为 `(aa, a)`。统计频次和一次合并实际减少的 token 数因此可能不同。

测试文本 `你好，hello world!🙂` 编码为 `[279, 274, 267, 271, 111, 114, 108, 100, 33, 240, 159, 153, 130]`，解码后恢复原文。`a<|endoftext|>a` 编码为 `[97, 256, 97]`，特殊 token 形成硬边界。emoji 的 UTF-8 字节在 token 序列中拼接后再统一解码。

roundtrip 只能证明当前 token 序列能够还原字节，不能单独证明编码规则正确。即使始终使用单字节 token，也可能通过 roundtrip，因此还需要检查 merge rank、平局规则和特殊 token 边界。

选做 B 版位于 `tokenizer_lab_code/incremental.py`。运行 `uv run pytest tokenizer_lab_tests/test_incremental.py -q` 得到 9 项通过，包含 B1–B3 以及逐轮和 A 版的一致性检查。原规模 TinyStories/OWT 训练及其资源记录未纳入本报告。
