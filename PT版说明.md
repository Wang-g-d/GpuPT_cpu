# GpuPT_cpu（项目曾用名 GPU9-PT）说明

本目录是 `GPU9-Windows` 的独立新版本，**前端页面（inkling-system/app）完全保持原样**，后端做了三块 GpuPT v0.5.2（https://github.com/Wang-g-d/GpuPT）能力迁入，并固定为**纯 CPU 推理**（Qwen3.5-4B-Q4_K_M + mmproj，与 GPU9-Windows 相同模型文件）。

## 与 GPU9-Windows 的差别

| 项 | GPU9-Windows | GPU9-PT（本目录） |
|---|---|---|
| 推理设备 | Vulkan 自动（本机曾回退 CPU） | **固定 CPU**（`windows_start.py` 中 `GPU_KB_USE_GPU="0"`） |
| 规则层 | `photo_checks` + `course_checks`（课程验算） | 新增 **GpuPT 规则求解器**（选项轮换一致性校验），在 `photo_checks` 未命中时优先于课程验算执行 |
| 选择题复核 | 生成后 `choice_output` 规范化 + 多选 Pass-2 专检 | 追加 **GpuPT 受限读出 + 双向复核**（`gpupt_bridge.review_choice`） |
| 评测能力 | 无 | 迁入 `tools/`：benchmark HTTP 评测器、GpuPT `benchmark/audit` 模块与 exam171/holdout50/dev412/tune48 数据集、`results/` 审计数据 |
| 检索补充知识卡 | 18 条课程卡（`course_notes`） | 追加 24 张 NVIDIA CUDA 官方文档补充卡（`note_cards.py` + `data/official_cards.jsonl`）：题干词项 IDF + 标识符锚点匹配，最多注入 1 张，主题与 `course_notes` 重复且已命中时跳过 |
| 默认端口 | 17651 | 17652（17651 被占用时自动顺延） |

## 迁入的模块

- `inkling-system/src/gpupt_core/`：GpuPT v0.5.2 的 `protocol / decisions / backend / recheck / retry / evidence / rules + 规则计算器（course_checks、mapping、simt、occupancy、tiles、transactions、stencil、extra_math、banks、cfg、api_facts、course_parser）/ handbook / router / benchmark / audit / runtime / fetch / vectors / hybrid`。
  - `backend.py` 有一处适配：`GGUF(..., think=True)` 新增 `think=False` 模式（GPU9-PT 的 `cpu` 档）：不做受限思考，直接把 `</think>` 预先关闭后读出候选 token 概率，适合 CPU 速度。
- `inkling-system/src/gpupt_bridge.py`：适配层。
  - `rule_answer(q)`：`/api/tasks` 规则直出（返回与 `photo_checks` 相同格式的 `direct` 字典）。
  - `review_choice(q, letters, spec)`：受限读出 + 双向复核；`_decide` 是 GpuPT `decisions.choose` 的变体——整题初答（GPU9 主答复）恒为基准，只有与逐项读出冲突的选项经正/反两次复核且 |gap| 同号 ≥1.0 才改判；改动或标记时在“最终答案 X”之前追加一行【GpuPT …】备注。
- 挂接点：
  - `inkling-system/src/server.py` `/api/tasks`：`photo_checks.check` 未命中后调用 `gpupt_bridge.rule_answer`。
  - `inkling-system/src/rag_server.py` `generate_rag_8k`：选择题最终答复经 `gpupt_finalize()`（异常/不适用时原样返回，不影响原流程）。
- 官方文档补充知识卡（V0–V6 实验 V5/V6 同款 `official.jsonl`）：`inkling-system/data/official_cards.jsonl`（24 张，英文事实 + 中文概括，来源 NVIDIA CUDA 官方文档，不含题目或答案键）；`note_cards.py` 复刻 V0-V6 `experiment/retrieval.py` 的 `_best` 匹配；`rag_server.py` 在 `context_with_rag` 把命中的卡片以“【官方文档补充·章节】”前缀注入检索上下文，并在 `init_with_rag`/`find_with_rag` 注册为 `gpu-doc-*` 检索记录。块大小/占用率/bank 冲突/锁页与异步拷贝等与 `course_notes` 主题重复的卡在课程卡已命中时跳过；`gpupt_core` 不可用或异常时静默跳过。
- `tools/`：评测工具与数据集（详见 `tools/README.md`）。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `GPU9_PT_REVIEW` | `1` | `0` 关闭 GpuPT 复核层（恢复为纯 GPU9 行为 + GpuPT 规则） |
| `GPU9_PT_PROFILE` | `cpu` | 复核档位：`cpu`（无思考直接读出）/`fast`/`balanced`/`quality`/`original`（带受限思考，慢很多） |
| `GPU9_PT_RETRY` | `0` | `1` 开启 GpuPT `retry` 风险触发独立重答（仅在复核后仍有风险信号时，额外一次不看初答的生成；CPU 上较慢） |

## 日常使用

与 GPU9-Windows 相同：`02-离线启动.cmd` 启动、`06-退出服务.cmd` 关闭、`04-离线自检.cmd` 自检；`03-创建桌面快捷方式.cmd` 会创建“GpuPT_cpu（千问4B·纯CPU）”快捷方式（与旧版并存）。

## 注意

- 本版本修改了 `boot.py`、`windows_start.py`、`rag_server.py`、`server.py`，新增 `note_cards.py` 与 `data/official_cards.jsonl`，对应哈希已同步到 `support/files.json`（共 1396 项）；其余新增文件（`gpupt_core/`、`gpupt_bridge.py`、`tools/`）不在清单内。
- GpuPT 规则与部分课程计算规则改编自 UCAS-GPU-Study-Flow（MIT），见 GpuPT 仓库 `THIRD_PARTY_NOTICES.md`。
- 评测时注意 `exam171` 的 2023 题可能与 GPU9 内置真题库重叠（RAG 可检索到讲评/答案），泛化评测请优先 `holdout50`。

## 实测记录（本机 RTX 3060 Laptop / 纯 CPU 推理，2026-12-29）

- 自检 `boot.py check`：通过；服务 `/api/exam_status`：`accelerator=cpu`、`modelName=Qwen3.5-4B`、`loaded=true`（端口 17652）。
- 规则直出（GpuPT 规则求解）：exam171 的 F23-6.4 用 0.84 秒给出 C（标准 C），F24-3.6 用 0.02 秒给出 CD（标准 CD，GPU9 原课程验算会错答 ABCD）。
- 复核层附加时延（干净 CPU，单独测量）：单选约 2.6 秒（1 次受限读出）；多选/不定项约 11.0 秒（4 个选项各 1 次受限读出 + 4 次正反复核）。
- 端到端（复核开启）：多选题实测 65.7 秒，答案 AB，末尾追加“【GpuPT 复核】…”备注。
- 复核层单独验证：多选题逐项投票 gap、分歧项正反复核 gap 均正确记录；未达阈值时保留初答并提示“请核对”。
