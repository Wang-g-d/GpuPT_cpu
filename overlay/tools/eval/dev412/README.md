# 开发题 · 412 题

来源为 GPU-Course-Lab 的 93 条 paper-c、99 条 simple 与 220 条 hard 记录，经项目整理为统一格式。沿用 v0.5 中的 `dev.jsonl`、`dev_keys.json`。代码中的 Triton 装饰器是题面的一部分。该组参加过方案选择。

[仅题面](questions.jsonl) · [参考答案](answers.json) · [评测输入](benchmark.jsonl)

在仓库根目录运行以下命令。纯 CPU 可追加 `--cpu`，并根据需要换用 `--profiles fast`。

```bash
python -m gpupt.benchmark --input resources/evaluation/dev412/benchmark.jsonl --output runs/dev412 --profiles original --modes retry
```

GPU-Course-Lab 的原创题目、解析与编排按其说明仅供非商用学习和研究，请保留来源。课程内容及第三方材料的权利归相应权利人。整理版题面与参考答案不代表教师或学校的正式认定。
