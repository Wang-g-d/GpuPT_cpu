# GpuPT_cpu

把 **GpuPT**（Qwen3.5-4B 本地 GPU 课程选择题练习/评测工程）的**规则求解、受限读出 + 双向复核、benchmark/audit 评测体系**迁入 **UCAS GPU 架构与编程离线网页助手（GPU9-Windows）**，保留其网页前端，并固定为**纯 CPU 推理**的 4B 版本。

本仓库只收录**可复现的部分**：增量/修改后的源码（`overlay/`）、统一 diff（`patches/`）、评测工具与数据集（`overlay/tools/`）、实测结果（`results/`）与复现脚本。不含模型权重、Python 运行时、llama.cpp 二进制、课程资料库等大体积/受限内容。

## 组成

| 路径 | 内容 |
|---|---|
| `overlay/` | 安装到 GPU9-Windows 基础包上的文件（保持目录结构） |
| `overlay/inkling-system/src/gpupt_bridge.py` | **适配层**：规则直出 `rule_answer()`、受限读出 + 双向复核 `review_choice()` |
| `overlay/inkling-system/src/gpupt_core/` | GpuPT v0.5.2 的 28 个模块（protocol / decisions / backend / recheck / retry / evidence / rules + 规则计算器 / benchmark / audit 等），`backend.py` 增加了 `think=False` 快速读出模式 |
| `overlay/inkling-system/src/{server.py,rag_server.py}`、`windows_start.py`、`boot.py` | 挂接点与纯 CPU 配置（diff 见 `patches/`） |
| `overlay/inkling-system/src/note_cards.py`、`overlay/inkling-system/data/official_cards.jsonl` | **官方文档补充知识卡层**：24 张 NVIDIA CUDA 官方文档事实卡（英文事实 + 中文概括，V0–V6 实验 V5/V6 同款 `official.jsonl`），词项 IDF + 标识符锚点匹配，与 `course_notes` 去重后最多注入 1 张 |
| `overlay/tools/` | HTTP 评测器 `bench_gpu9_http.py`、GpuPT 评测数据集（exam171 / holdout50 / dev412 / tune48）、`results/` 审计数据、`notes/` 课件检索资料 |
| `patches/` | 相对 GPU9-Windows 的 4 个文件 unified diff + `gpupt_core/backend.py` 相对 GpuPT v0.5.2 的 diff |
| `scripts/apply_to_package.py` | 一键把 `overlay/` 装进 GPU9-Windows 基础包并同步 `support/files.json` 哈希 |
| `results/` | 本次实测的逐题结果与汇总（[summary.md](results/summary.md)） |
| `PT版说明.md` | 运行说明、环境变量、实测记录 |

## 迁移内容一览

1. **GpuPT 规则求解器（规则差集）**
   - 挂在 `/api/tasks`：`photo_checks.check` 未命中后、GPU9 课程验算之前执行 `gpupt_bridge.rule_answer`；结果沿用 GPU9 既有的 `direct = {mode, pick, answer}` 格式，页面显示为“GpuPT 规则求解 · 选项轮换校验”。
   - GpuPT 的规则求解会对每个候选题做**选项循环轮换一致性校验**（旋转选项再解，结果映射回来必须一致才采信；多个规则冲突则放弃），exam171 上 97/97 正确。
   - 实测差集（exam171）：GPU9 原规则命中 45 题（44 对 1 错），GpuPT 规则命中 97 题（全对），其中 **59 题是 GPU9 规则解不了的**。
2. **受限读出 + 双向复核（`backend.py` + `decisions.py`）**
   - 选择题主答复生成后，用同一个本地 llama-server 做受限读出：在 `ANSWER:`/`VERDICT:` 之后只解码 1 个 token，用 `logit_bias` 把候选字母（或 YES/NO）等权放开，比较 log 概率差 gap。
   - 多选/不定项：逐项问“是否应包含”（YES/NO）；与整题初答冲突的选项再做**双向复核**（正问“应包含？”+反问卷“应排除？”，两种选项顺序），统一方向后要求两次 gap **同号且 |gap| ≥ 1.0** 才允许改判，否则保留初答并在答复末尾追加【GpuPT 复核】备注。单选只做 1 次字母读出作一致性提示，不单独翻案。
   - GPU9-PT 默认档 `cpu` 使用 `think=False` 快速模式（预关闭 `</think>` 直接读出，不生成思考），适配纯 CPU；`fast/balanced/quality/original` 为 GpuPT 原生带受限思考的档位。
   - `retry.py` 也随包迁入（风险信号触发一次不看初答的独立重答），默认关闭，`GPU9_PT_RETRY=1` 开启。
3. **评测体系（benchmark / audit + 数据集）**
   - `tools/bench_gpu9_http.py`：经 `/api/tasks` 逐题评测（可 `--resume`），输出逐题 JSONL 与 summary（准确率、单选/多选拆分、规则直出数、模型题平均/中位/P90 耗时）。
   - `gpupt_core/benchmark.py`、`audit.py`、`router.py` 等与 `tools/results/` 可离线复算 GpuPT 历史匿名观测。
   - 数据集：exam171（171 题）、holdout50（留出集）、dev412、tune48。
   - ⚠ exam171 的 2023 题可能与 GPU9 内置真题库/讲评重叠（RAG 可检索到答案），泛化评测优先用 holdout50 或屏蔽真题库。
4. **官方文档补充知识卡（`note_cards.py` + `data/official_cards.jsonl`）**
   - 24 张卡取自 NVIDIA CUDA 官方文档（CUDA C Best Practices、Runtime API 同步行为、Binary Utilities、Programming Guide），内容是通用事实，不含题目/选项/答案键。
   - 匹配算法复刻 `GpuPT-V0-V6/experiment/retrieval.py` 的 `_best`：题干词项 IDF 加权，`cuda*` 标识符、带 `.`/`_` 的符号与工具名作为锚点；选项词只加分不单独触发。
   - 挂在检索阶段 `rag_server.context_with_rag`：未命中规则且 `course_notes` 未覆盖同主题时，以“【官方文档补充·章节】……”前缀注入 RAG 上下文（最多 1 张，总长截断 5600 字符），同时注册为 `gpu-doc-*` 检索记录；不改变生成/复核流程，不出现在 `/api/tasks` 的规则直出里。异常或 `gpupt_core` 缺失时静默跳过。
   - V0–V6 实验（A800，GPU9 原生链路）中该层加 `confusions.jsonl` 使 clean 模式 147→151/171，native 162→161（基本持平）；接入 GpuPT_cpu 后的收益以 `tools/bench_gpu9_http.py` 实测为准。

## 实测结果（本机 RTX 3060 Laptop + Ryzen 7 5800H，2026-12-29）

详见 [results/summary.md](results/summary.md)。

| 实验 | 结果 |
|---|---|
| GPU9-Windows 原版（4B，Vulkan GPU 路径）· exam171 | **150/171 = 87.72%**（单选 123/135，多选 27/36；规则直出 47 题对 44；模型题 124 题平均 25.9s、中位 16.8s、P90 59.5s） |
| GPU9-PT 规则直出（纯 CPU） | F23-6.4 → C（0.84s）；F24-3.6 → CD（0.02s，GPU9 原规则错答 ABCD） |
| GpuPT 复核层附加时延（纯 CPU） | 单选约 +2.6s；多选（4 选项投票 + 4 次正反复核）约 +11.0s |
| GPU9-PT 端到端多选题（复核开启） | 65.7s，答案 AB，末尾追加【GpuPT 复核】备注 |
| GPU9-PT 开放式问答（无选项） | 走原 RAG 生成，127s 返回完整解答（不受复核层影响） |
| 参照：GpuPT 历史 3060 记录（非本次实测） | original+retry 162/171（94.74%）；本轮 rtx3060 report review 91.81% / consensus 92.40% / grounded 94.15% |

## 复现步骤

### 0. 前置条件

- Windows 10/11 x64，建议 16 GB 内存；**本版本固定纯 CPU 推理**，不需要独显。
- **GPU9-Windows 基础包**（本仓库不包含）：上游为 [ls-Ji/UCAS-GPU-Arch-Exam-Assistant](https://github.com/ls-Ji/UCAS-GPU-Arch-Exam-Assistant)（MIT）的 Windows 适配包，已按 [docs/4B换装说明.md](docs/4B换装说明.md) 把原 9B 换成 Qwen3.5-4B-Q4_K_M。基础包自带嵌入式 Python 3.12、llama.cpp Vulkan 运行时、OCR 组件与完整课程库。
- 模型文件（基础包内应已就位，大小与 SHA-256 如下）：
  - `qwen9-system/models/Qwen3.5-4B-Q4_K_M.gguf` — 2,740,937,888 字节，SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`
  - `qwen9-system/models/mmproj-F16.gguf` — 672,423,616 字节，SHA-256 `cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864`
  - `inkling-system/models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf` — 639,150,592 字节（检索用）
  - 下载源：`unsloth/Qwen3.5-4B-GGUF`（model + mmproj）、`Qwen/Qwen3-Embedding-0.6B-GGUF`（modelscope / hf-mirror / huggingface 均可，见基础包 `fetch_models.py`）。

### 1. 安装 overlay 到基础包

```powershell
# 在任意 Python 3.10+ 环境执行；会覆盖目标包同名文件并更新 support/files.json 哈希
python scripts\apply_to_package.py --target "E:\GPUfinal\GPU9-Windows"
# 或手动把 overlay\ 下的文件按目录结构复制进基础包，然后重算 4 个被改文件的 SHA-256 写入 support/files.json
```

`patches/` 中提供了 4 个被改文件（`boot.py`、`inkling-system/windows_start.py`、`inkling-system/src/rag_server.py`、`inkling-system/src/server.py`）相对 GPU9-Windows 的 unified diff，以及 `gpupt_core/backend.py` 相对 GpuPT v0.5.2 的 diff，便于人工审阅或手工打补丁。

### 2. 自检与启动（在基础包目录）

```powershell
& .\python\python.exe -X utf8 -B .\boot.py check     # 清单哈希 + 模型 SHA-256 + OCR 样题
& .\python\python.exe -X utf8 -B .\boot.py start     # 打开 http://127.0.0.1:17651/（被占用则顺延 17652…）
```

### 3. 快速验证

```powershell
# 服务运行后，规则直出（0 秒级）：F24-3.6 应直接返回 “GpuPT 规则求解 · 选项轮换校验” pick=CD
$q = Get-Content overlay\tools\eval\exam171\benchmark.jsonl | Select-String '"F24-3.6"'
# 或直接用仓库里的 HTTP 评测器跑任意子集/全量（可续跑）：
& .\python\python.exe -X utf8 -B tools\bench_gpu9_http.py --input tools\eval\exam171\benchmark.jsonl --output tools\runs\exam171.jsonl --port 17651 --resume
```

## 环境变量（GPU9-PT 新增）

| 变量 | 默认 | 说明 |
|---|---|---|
| `GPU9_PT_REVIEW` | `1` | `0` 关闭 GpuPT 复核层（规则直出与 GPU9 原流程不受影响） |
| `GPU9_PT_PROFILE` | `cpu` | 复核档位：`cpu`（无思考直读，快）/`fast`/`balanced`/`quality`/`original`（带受限思考，纯 CPU 上很慢） |
| `GPU9_PT_RETRY` | `0` | `1` 开启 GpuPT retry 风险触发独立重答 |

## 已知限制

- 纯 CPU 4B 速度有限：选择题端到端几十秒到一分多钟，开放式长回答可达 2 分钟。
- GPU9-PT 尚未跑全量 exam171 评测（仅做了规则直出、复核层计时与端到端抽测）；`tools/bench_gpu9_http.py --resume` 可直接接续跑。
- exam171 与 GPU9 内置真题库存在潜在泄漏，比较两版分数时应使用 holdout50 或屏蔽真题库。
- 复核层 `cpu` 档为无思考直读，逐项 YES/NO 在边界选项上信号较弱，多数情况下会给出“请核对”提示而保留初答（保守策略）；对质量要求更高可设 `GPU9_PT_PROFILE=fast` 换取更长的 CPU 时间。

## 许可与致谢

- 上游基础包及改动文件基于 [UCAS-GPU-Arch-Exam-Assistant](https://github.com/ls-Ji/UCAS-GPU-Arch-Exam-Assistant) 的 Windows 适配版，保留其 MIT 许可（见 [LICENSE](LICENSE)）与 SlideTrace / sql.js 等声明。
- GpuPT 模块来自 [Wang-g-d/GpuPT](https://github.com/Wang-g-d/GpuPT) v0.5.2（本仓库 `overlay/inkling-system/src/gpupt_core/` 仅改动 `backend.py` 的 `think` 参数），规则与部分课程解析改编自 [UCAS-GPU-Study-Flow](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow)（MIT，见 [THIRD_PARTY_NOTICES_gpupt.md](THIRD_PARTY_NOTICES_gpupt.md)）。
- 课程笔记、真题与讲评等资料仅供个人学习与学术交流参考，本仓库不收录课程资料库与模型权重。
