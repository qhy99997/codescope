---
name: codescope-init
description: >-
  Explicit startup and initialization workflow for CodeScope on a target code repository:
  verify the workspace is a real project directory, inspect existing shard status (read-only),
  run init_workspace to build or refresh module expert shards (fast zero-token local heuristic
  sharding by default, with optional non-blocking background LLM summaries and dry-run preview),
  and surface the local web dashboard when needed. Keep Serena LSP lazy/on-demand rather than
  cold-starting it during initialization. Use ONLY when the user explicitly asks to start,
  enable, initialize, or re-shard CodeScope for a repository (e.g., "启动 CodeScope",
  "初始化当前仓库分片", "重建模块分片"). Never activate during casual chat, general Q&A,
  non-code folders, or small single-file tasks.
---

# CodeScope 启动与仓库初始化指南

本技能用于在**明确需要启用 CodeScope 的代码仓库**中完成首次分片初始化或基线重建，避免全局插件在日常聊天、非代码目录或小型任务中误扫描与误消耗 Token。

## 一、适用前提

仅在满足以下条件之一时执行本流程：
- 用户明确要求为当前或指定代码仓库启动、初始化或重建 CodeScope 分片。
- 面临中大型/跨模块代码库深度调查，且已向用户说明并获得同意启用模块专家。

> 不要对系统根目录、用户主目录（`~`）、`Desktop`、`Downloads`、`Documents` 等个人非代码目录执行初始化。

## 二、标准启动步骤

### 1. 只读检查现有分片状态
先调用只读工具确认该仓库是否已经初始化（此步骤不会扫描未初始化目录，也不会产生 API 调用）：
- `codescope_experts.list_modules(workspace_path="<repo_root>")`

如果已经初始化且分片合理，直接展示模块通讯录即可，无需重复重建；若用户明确要求重新分片/收敛热区，再继续第 2 步并设 `refresh=True`。

### 2. 构建或刷新模块分片基线
调用：
- 默认零费用本地启发式分片（推荐首次启用，秒级返回）：
  `codescope_experts.init_workspace(workspace_path="<repo_root>", refresh=False, generate_summaries=False)`
- 若用户希望同时调用外部模型生成中文模块摘要（且已配置 API Key）：
  `codescope_experts.init_workspace(workspace_path="<repo_root>", refresh=False, generate_summaries=True)`
  （默认**后台异步生成**并自动写回 `shards.json`，不阻塞初始化返回；仅在需要同步等待摘要文本时传 `wait_for_summaries=True`）。
- 若需重建已有分片并收敛热区回冷区：将 `refresh=True`。
- 若需先查看目录 Token 分布与拆分预览再决定 `.codescope.json` 阈值：传 `preview=True`（只读 dry-run，不写基线）。

说明：
- 分片元数据保存在插件运行数据目录（`${PLUGIN_ROOT}/data/state/<repo-hash>/shards.json`），不会向目标仓库写入任何文件。
- 内置黑名单已自动忽略 `.serena/`、`*.uid`、构建产物、锁文件与敏感凭据；如需为特定仓库追加排除已入库的生成物，可在仓库根目录 `.codescope.json` 中配置 `scanner.ignore_globs`（支持 `sharding` / `expert` / `scanner` 三个安全节）。
- 当存在接近或超过阈值的模块时，`init_workspace` 会自动附带“目录 Token 分布（调参参考）”，无需额外写脚本统计。
- 如果扫描结果显示仓库体量很小（例如少于 10 个源码文件且低于 20,000 tokens），提醒用户平时直接读文件或用 `grep_search` 更快且零外部模型费用。

### 3. 配套边界（保持初始化轻快）
- **不要在初始化阶段顺带激活 Serena LSP**：Serena 首次激活需拉起语言服务并建立项目符号索引（耗时几十秒）；留到后续真正需要符号跳转、全量引用或安全重构时再按需调用 `codescope_lsp.activate_project(project="<repo_root>")`。
- **本地观测与 API 配置面板**：`init_workspace` 输出已附带面板地址；仅当用户显式需要打开面板或排查端口时再调用 `codescope_experts.get_dashboard_url(open_in_browser=False)`。

### 4. 输出初始化摘要
向用户简明汇报：
1. 生成的模块数量、共享底座文件数及各模块冷/热 Token 水位。
2. 后续在该仓库发起跨模块调查或大文件排查时，可直接复用已初始化的模块专家，无需再次初始化。
3. 若所有模块均无 `OVER-MAX` 告警，直接结束汇报，不要主动引导用户再做额外的调参、生成摘要或预激活 Serena。
