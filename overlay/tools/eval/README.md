# 评测资料

| 入口 | 题号数 | 单选 | 多选 | 不定项 |
|---|---:|---:|---:|---:|
| [往年题](exam171/README.md) | 171 | 135 | 36 | 0 |
| [开发题](dev412/README.md) | 412 | 264 | 68 | 80 |
| [合成模拟卷](holdout50/README.md) | 50 | 45 | 5 | 0 |
| [调参题](tune48/README.md) | 48 | 20 | 28 | 0 |

每组的 `questions.jsonl` 仅含题号、题型与题面，`answers.json` 单独保存参考答案，`benchmark.jsonl` 供评测命令读取。四组数据均已用 GpuPT 解析器检查题型与选项范围，并核对参考答案。结构检查不保证每一题的答案均无争议。

以下示例在仓库根目录运行。第一条只输入题面，第二条按完整答案集合计分。CPU 用户在命令末尾加入 `--cpu`。每次重新评测请使用新的输出目录。

```bash
python -m gpupt --file resources/evaluation/holdout50/questions.jsonl --jsonl --mode retry --letters
python -m gpupt.benchmark --input resources/evaluation/exam171/benchmark.jsonl --output runs/exam171 --profiles original --modes grounded retry
```

[2023–2025 真题与讲评汇编](exams/README.md) 是另一份带解析的阅读材料。评测时只将获准的学习笔记用于检索，避免把试题、讲评和标答引入模型输入。

GPU-Course-Lab 的原创题目、解析与编排按其说明仅供非商用学习和研究，请保留来源。课程内容及第三方材料的权利归相应权利人。整理版题面与参考答案不代表教师或学校的正式认定。
