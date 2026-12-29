# GPU9-PT 评测工具（迁自 GpuPT v0.5.2）

本目录是 GpuPT 仓库评测体系的迁入部分，用于量化 GPU9-PT 每次改动的准确率与耗时。

- `bench_gpu9_http.py`：通过本机 HTTP 接口（`/api/tasks`）逐题评测 GPU9-PT，可用 `--resume` 续跑；
  输出逐题 JSONL 和 `*.summary.json`（准确率、单选/多选拆分、规则直出数、模型题平均/中位/P90 耗时）。
- `eval/`：评测数据集（与 GpuPT `resources/evaluation` 相同）：
  `exam171`（171 题，2023 期中/期末 + 2024 期末）、`holdout50`（50 题留出集）、`dev412`、`tune48`，以及历年真题讲评。
- `results/`：GpuPT 的匿名观测与历史汇总（`observations.csv` / `summary.csv` / `replication.csv`），供 `audit` 离线复算。
- `notes/`：GpuPT 的课件检索资料（`slides_structured.jsonl` 等），可配合 GpuPT 的 BM25 检索使用。
- 评测算法的核心模块随 `inkling-system/src/gpupt_core/` 一起迁入：
  `benchmark.py`（可续跑基准）、`audit.py`（历史指标复算）、`router.py`（策略路由）等。

## 常用命令（在 GPU9-PT 根目录，PowerShell）

```powershell
# 1) 在线评测正在运行的 GPU9-PT 服务（默认端口 17652）
.\python\python.exe -X utf8 tools\bench_gpu9_http.py --input tools\eval\exam171\benchmark.jsonl --output tools\runs\exam171.jsonl --port 17652 --resume

# 2) 复算 GpuPT 历史匿名记录（纯离线）
$env:PYTHONPATH="$PWD\inkling-system\src"
.\python\python.exe -X utf8 -m gpupt_core.audit --results tools\results

# 3) GpuPT 原生 benchmark（可选：直接驱动 gpupt_core 的流水线，需要显式指定模型与 llama-server）
.\python\python.exe -X utf8 -m gpupt_core.benchmark --help
```

## 评测注意

- **数据泄漏**：GPU9 的内置课程库包含历年真题与讲评（2023 试卷、2025 题库等），`exam171` 的 2023 部分题面/答案可能被 RAG 检索命中，分数会偏高。评估泛化能力请优先用 `holdout50`，或先屏蔽真题库。
- GPU9-PT 默认纯 CPU 推理，171 题全量评测耗时较长（每题几十秒到数分钟），建议分批跑并用 `--resume` 续跑。
