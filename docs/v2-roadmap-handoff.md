# CodeScope 下一阶段演进规划交接文档

本文档汇总当前仓库已落地的架构基线、实测结论以及下一阶段拟新增的 5 项核心改进需求，供后续规划与架构设计阶段直接使用。

---

## 一、当前架构基线（截至提交 `09d523e`）

### 1. 已完成的核心能力
- **冻结基线 + 统一增量 Diff（`context.update_mode = "diff_overlay"`，默认开启）**
  - 初始化或重建分片时，将脱敏后的冻结基线内容、目录树、模块冷区文件顺序与文件指纹（`mtime_ns` / `size` / `sha256`）压缩保存至 `data/state/<repo_hash>/baseline_snapshot.json.gz`（内存 LRU 缓存，不向目标仓库写入文件）。
  - 干净 Git 仓库记录初始 `baseline_git_commit` 并执行 `git diff -W`（单文件超过 `diff_max_function_lines=300` 行时自动降级 `-U5`）；非 Git 目录或初始化时已有未提交改动的仓库自动使用纯 Python `difflib`（同样支持函数级上下文扩展与超长降级）。
  - 支持配置化自动刷新基线（`auto_rebase_enabled=true`、`auto_rebase_max_tokens=20000`、`auto_rebase_max_ratio=0.15`），刷新时保留已有模块摘要；保留 `cold_hot` 传统冷热迁移模式切换开关。
  - 配置支持全局热改（面板 Settings）与仓库级 `.codescope.json` 安全覆盖（`sharding` / `expert` / `context` / `scanner`）。
- **大仓本地性能优化**
  - Layer 3 目录树支持分层折叠（上限 `4,000` tokens，3,529 文件仓实测从 `27,871` tokens 降至 `1,707` tokens）。
  - `scan_workspace` 支持复用快照 `(mtime_ns, size) -> tokens` 指纹跳过未改文件读取。
  - `resolve_shard_files` 采用精确路径 + 目录前缀 O(1)/O(深度) 索引，3,529 文件 / 27 分片仓 `compute_diff_overlay` 从 `2,181ms` 降至 `13.0ms`。
- **本地工具免初始化边界**
  - `grep_search`（内置 `rg`）与 `codescope_lsp`（Serena）在任意代码仓库内免 `init_workspace` 直接可用；`init_workspace` 仅作为模块专家问答前置条件。

### 2. 已验证的实测基线数据（`deepseek-v4.1-flash-1214`，纯上下文 `enable_rg=False`）
- **400K 双专家（`pydantic` Python 子集）**：冻结基线 + `git diff -W` 准确率 100%，热轮缓存命中率 99.1%–99.8%，迭代费用为冷热迁移的 1/3～1/8。
- **230K–248K 真实 PR 盲测（`hono` v5.0.6，40 个真实提交、27 个文件同时修改）**：在累计 `20.2K` 复杂多文件 diff 压力下，冻结基线 + `git diff -W` 与 `-U5` 均达 100% 准确率；`-W` 迭代缓存命中率 98.0%、迭代总费 ¥0.37（冷热迁移 ¥1.50）；`-U5` diff 体积较 `-W` 减少约 38%（`12.5K` vs `20.2K`）。
- **1.47M / 11 生产专家（`pydantic` Python + Rust 混合）**：本地热扫 139–215ms；跨语言 3 跳接力准确率 100%（仅调用 3/11 专家）；Python + Rust 双文件热改并行查询耗时 4.4s、命中率 99.8%–99.9%、合计费用 ¥0.07。

---

## 二、下一阶段拟新增改进清单

### 需求 1（P0）：本地模块级粗召回路由器（BM25 + 符号索引）

- **背景与目标**  
  当仓库规模扩展至数百万～上千万 Token（拆分为 30–150+ 模块专家）时，单靠扁平通讯录难以准确选出目标专家，全仓并发扫描费用与汇总负担过高。需要在主会话与专家之间增加一层**纯本地、离线、无外部模型费用**的模块级初筛路由，先将候选专家收敛至 Top 3–5，再交由长上下文专家进行完整源码精读。
- **核心能力设计**
  1. **本地轻量索引落盘**：在 `init_workspace` / 重建基线时，在 `data/state/<repo_hash>/` 生成模块级倒排词典（抽取文件名、路径分段、类/函数/常量符号名及注释关键词），文件体积控制在几十～几百 KB，改动文件时支持增量更新。
  2. **BM25F 分层打分**：对文件名与符号名赋予高权重、普通正文赋予低权重，过滤高频停用词；按查询词在各模块内的稀有度与出现频次计算相关度得分，十几毫秒内返回 Top-K 候选模块、命中关键词与代表性文件列表。
  3. **分层通讯录（适用于 20+ 分片大仓）**：支持按顶层业务域聚合为两级目录结构（大域摘要 → 域内分片列表），避免几十上百行平铺表格挤占主会话上下文。
- **待规划决策点**
  - 符号提取优先使用纯 Python 多语言正则，还是引入可选 `tree-sitter` 提升调用图/符号精度？
  - 暴露形式：新增独立 MCP 工具 `route_modules(workspace_path, query, top_k=5)`，还是同时增强 `list_modules`？

---

### 需求 2（P0）：并行专家查询的本地门控过滤（`NOT_IN_MODULE` 裁剪）

- **背景与目标**  
  通过 `ask_modules_parallel` 并发调查多个候选模块时，大量无关模块的长篇排查说明会白白消耗输出 Token 并污染主会话上下文。
- **核心能力设计**
  1. 为 `ask_modules_parallel` 增加门控选项（如 `filter_irrelevant: bool = True`）。
  2. 在并发查询提示词中约定：若当前模块明确不含相关实现，仅输出固定标记 `NOT_IN_MODULE`（极短输出，降低延迟与输出费用）。
  3. 服务端在汇总返回主会话前，自动过滤所有 `NOT_IN_MODULE` 条目，仅保留真正命中源码证据的专家正文，并附带一行紧凑摘要（如 `已排除 6 个无关模块: [...]`）。
- **明确边界（本期不做）**  
  常规场景不引入额外 AI 二次归并总结（Map-Reduce），避免引入额外等待耗时和二次转述的信息失真。

---

### 需求 3（P1）：按需动态专题分片（Task-Scoped Virtual Expert）

- **背景与目标**  
  当一次功能开发或重构横跨 4–8 个静态目录分片时，逐一唤醒多个静态专家会产生多余跨模块协调成本。需要支持按当前专题任务动态组合一组高相关文件，构成临时“专题虚拟专家”，在单次专题开发周期内享受冻结前缀缓存与末尾 `git diff` 增量更新。
- **核心能力设计**
  1. **双轨分片模型**：保留长期稳定的静态业务分片（负责跨天跨任务缓存复用）；新增可创建、可销毁的动态专题分片（受 `max_tokens` 与脱敏规则约束）。
  2. **两种创建入口**：支持由主会话显式传入 `paths` / `globs` 列表创建，或基于需求 1 的本地 BM25 粗召回按 `query` 自动装箱高分文件生成。
  3. **复用冻结快照与 Diff 引擎**：动态专题分片创建时生成独立基线快照，专题开发期间反复修改代码仍维持 99%+ 前缀缓存命中；支持手动移除或按闲置时长自动过期清理。
  4. **面板可视化**：在 Dashboard 的 Shards 视图中以独立徽章区分静态分片与动态专题分片，支持一键清理。
- **待规划决策点**
  - 动态分片是否单独持久化在 `data/state/<repo_hash>/virtual_shards.json` 以避免污染主 `shards.json`？
  - 过期回收策略（例如 24 小时无提问自动清理 + 数量上限）。

---

### 需求 4（P1）：两阶段查询模式（轻量初筛 → Top-K 深度追问）

- **背景与目标**  
  当面对跨多个候选模块的开放式调查（仅靠关键词难以确认主模块，但直接并发生成长回复成本高）时，通过两阶段并发兼顾查全率与输出成本。
- **核心能力设计**
  1. **Stage 1（轻量举手）**：向候选模块并发发送结构化短查询，强制返回精简 JSON（`{"relevant": bool, "confidence": 0.0-1.0, "summary": "<=40字", "files": [...]}`），并限制较小 `max_tokens`；借助热缓存可在 1–2 秒内以极低输出成本完成筛选。
  2. **Stage 2（聚焦深挖）**：按置信度自动选取 Top-K（默认 2–3 个）相关模块，执行完整深度问答并返回带源码锚点与跨模块线索的详尽结果。
- **待规划决策点**
  - 作为新 MCP 工具（如 `investigate_modules`）暴露，还是作为 `ask_modules_parallel` 的 `two_stage: bool = False` 模式开关？
  - 与需求 1（BM25 粗筛）和需求 2（`NOT_IN_MODULE` 过滤）的组合编排顺序。

---

### 需求 5（P2）：管理面板体验、长缓存适配与压测可观测性优化

- **具体改进项**
  1. **长缓存厂商预设**：针对 DeepSeek 官方等提供 24–72 小时长期缓存的接口，在面板 Settings 保活区域增加快捷预设/提示（一键关闭主动保活 `keepalive.enabled = false`），减少无意义的探针消耗。
  2. **老工作区快照迁移快捷入口**：当面板 Shards 视图检测到 `update_mode = "pending_snapshot"` 时，在工作区卡片内联提供醒目的「立即生成快照并启用 Diff」按钮，降低操作路径。
  3. **压测脚本与面板联调开关**：为 `bench/*.py` 压测脚本增加可选 `--record-telemetry` 参数（默认仍写临时目录隔离日常账单；开启后以独立 `kind = "bench"` 写入 `data/telemetry.db`，并在面板 Requests 页增加「压测」筛选标签）。
  4. **Diff 上下文策略预设评估**：结合 Hono 实测（`-U5` 与 `-W` 准确率相同且 diff 体积减少约 38%），评估在面板 Settings 中提供「省 Token 紧凑模式（`-U5`）」与「完整函数模式（`-W`）」的清晰说明与快捷切换。

---

## 三、相关代码与评测文件锚点

| 模块 / 用途 | 文件路径 |
| :--- | :--- |
| 配置模型与 `.codescope.json` 合并 | `src/codescope/config.py`、`config.example.json` |
| 文件扫描、脱敏与快照指纹加速 | `src/codescope/scanner.py` |
| 分片装箱与 O(1)/O(深度) glob 索引 | `src/codescope/sharder.py` |
| 冻结基线快照、Git/difflib 双引擎与自动刷新 | `src/codescope/snapshot.py` |
| 4 层提示词组装与 4K 折叠目录树 | `src/codescope/prompt_builder.py` |
| 异步并发请求、重试与遥测统计 | `src/codescope/llm_client.py`、`src/codescope/telemetry.py` |
| MCP 工具接口定义 | `src/codescope/server.py` |
| 缓存保活状态机 | `src/codescope/keepalive.py` |
| 独立本地网页管理面板 | `src/codescope/web_dashboard.py`、`src/codescope/static/dashboard.html` |
| 自动化测试套件（32 项全绿） | `tests/test_snapshot_diff.py` 及 `tests/test_*.py` |
| 基准评测脚本（400K / 1.47M / 真实 PR 盲测） | `bench/diff_vs_hot_bench.py`、`bench/mega_repo_bench.py`、`bench/real_pr_blind_bench.py` |

> 注：`bench/real_pr_blind_bench.py` 与本文档目前位于本地工作区，尚未提交至远程仓库，新会话规划时可按需纳入版本管理。
