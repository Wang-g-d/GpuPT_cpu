# 调参题 · 48 题

来自 v0.5 的 `tune.jsonl` 与 `tune_keys.json`。这 48 道题取自 [V10R](../../training/V10R-500/README.md)，题号与答案逐条一致。仅用于调参，避免与训练集重复计数。

[仅题面](questions.jsonl) · [参考答案](answers.json) · [评测输入](benchmark.jsonl)

在仓库根目录运行以下命令。纯 CPU 可追加 `--cpu`，并根据需要换用 `--profiles fast`。

```bash
python -m gpupt.benchmark --input resources/evaluation/tune48/benchmark.jsonl --output runs/tune48 --profiles original --modes retry
```
