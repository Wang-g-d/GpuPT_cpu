# 往年题 · 171 题

题面按原有 `budget_inputs.json` 的 items 顺序排列，与同轮 171 题对照用 `paper.jsonl` 的题面逐条相同。题型来自对照题面记录。参考答案使用同轮 `cases.csv` 的 gold 列，逐题核对过 v0.5 的评测结果。

原料来自 GPU-Course-Lab 往年题修复版，含 2023 秋期中 99 题、2023 期末 50 题、2024 期末 22 题。共 171 个题号、170 个不同题面。保留重复编号以便核对历史统计。这份题集没有 2025 年试题。题面与答案用于复现既有计分，可能与 [讲评汇编](../exams/README.md) 的归纳不同。

[仅题面](questions.jsonl) · [参考答案](answers.json) · [评测输入](benchmark.jsonl)

在仓库根目录运行以下命令。纯 CPU 可追加 `--cpu`，并根据需要换用 `--profiles fast`。

```bash
python -m gpupt.benchmark --input resources/evaluation/exam171/benchmark.jsonl --output runs/exam171 --profiles original --modes retry
```

GPU-Course-Lab 的原创题目、解析与编排按其说明仅供非商用学习和研究，请保留来源。课程内容及第三方材料的权利归相应权利人。整理版题面与参考答案不代表教师或学校的正式认定。
