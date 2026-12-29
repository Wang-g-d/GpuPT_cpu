# 合成模拟卷 · 50 题

来自 v0.5 的 `holdout.jsonl` 与 `holdout_keys.json`，按十类知识点新编，题型比例为 45 道单选与 5 道多选。[逐题依据](holdout_notes.md) 含参考答案，切勿将此文件加入检索库。该卷已用于历史检查，不再作为未使用的盲测集。

[仅题面](questions.jsonl) · [参考答案](answers.json) · [评测输入](benchmark.jsonl)

在仓库根目录运行以下命令。纯 CPU 可追加 `--cpu`，并根据需要换用 `--profiles fast`。

```bash
python -m gpupt.benchmark --input resources/evaluation/holdout50/benchmark.jsonl --output runs/holdout50 --profiles original --modes retry
```
