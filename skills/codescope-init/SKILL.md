---
name: codescope-init
description: >-
  Explicit startup, initialization, and shutdown workflow for CodeScope on a target code
  repository: verify the workspace is a real project directory, inspect existing shard and
  runtime status (read-only), run init_workspace to build/preview/refresh static baselines
  or start_workspace / stop_workspace to activate/deactivate all module experts for the repo,
  and surface the local web dashboard when needed. Keep Serena LSP lazy/on-demand rather than
  cold-starting it during initialization. Use ONLY when the user explicitly asks to start,
  stop, enable, initialize, or re-shard CodeScope for a repository (e.g., "启动 CodeScope",
  "停止仓库专家", "初始化当前仓库分片", "重建模块分片"). Never activate during casual chat,
  general Q&A, non-code folders, or small single-file tasks.
---

# CodeScope 启动与仓库初始化指南

本技能用于在**明确需要启用 CodeScope 的代码仓库**中完成首次分片初始化或基线重建，避免全局插件在日常聊天、非代码目录或小型任务中误扫描与误消耗 Token。

## 一、适用前提

仅在满足以下条件之一时执行本流程：
- 用户明确要求为当前或指定代码仓库启动、初始化或重建 CodeScope 分片。
- 面临中大型/跨模块代码库深度调查，且已向用户说明并获得同意启用模块专家。

> 不要对系统根目录、用户主目录（`~`）、`Desktop`、`Downloads`、`Documents` 等个人非代码目录执行初始化。

## 二、标准启动步骤

### 1. 只读检查现有分片与运行态
先调用只读工具确认该仓库是否已经初始化及当前运行态（此步骤不会扫描未初始化目录，也不会产生 API 调用）：
- `codescope_experts.list_modules(workspace_path="<repo_root>")`

根据返回状态选择下一步：
- 若用户要求**启动专家**，且仓库已初始化并处于 `running` 态，直接展示模块通讯录即可；若已初始化但处于 `stopped` 态，或尚未初始化，执行第 2 步调用 `start_workspace`。
- 若用户要求**停止专家**，直接调用 `stop_workspace`。
- 若用户要求**仅建档、预览或重建分片/收敛热区**，调用 `init_workspace`（重建传 `refresh=True`，预览传 `preview=True`）。

### 2. 构建/刷新静态基线与启停全仓专家
`init_workspace`（静态建档与调参）与 `start_workspace` / `stop_workspace`（全仓专家运行态管理）职责分离：

- **一步启用全仓专家（推荐默认启用方式）**：
  `codescope_experts.start_workspace(workspace_path="<repo_root>", warmup=False)`
  若仓库尚未初始化，会自动先执行本地静态分片、快照与路由索引构建，再将全仓专家切换为 `running` 态；可选在启动时传 `warmup=True` 并发预热非测试模块专家（如需一并预热测试分片，再加 `include_tests=True`）。
- **仅构建、预览或重建分片基线（不自动上线或保持现有运行态）**：
  - 默认本地启发式分片（秒级返回，新建工作区保持 `stopped` 态待显式启动；对已 `running` 工作区执行刷新时保留 `running` 态）：
    `codescope_experts.init_workspace(workspace_path="<repo_root>", refresh=False, generate_summaries=False)`
  - 如需同时生成中文模块摘要（且已配置后端模型）：传 `generate_summaries=True`（默认后台异步写回 `shards.json`，仅需同步等待时传 `wait_for_summaries=True`）。
  - 如需重建已有分片并收敛热区/Diff 回基线：传 `refresh=True`。
  - 如需先查看目录 Token 分布与拆分预览再决定 `.codescope.json` 阈值：传 `preview=True`（只读 dry-run，不写基线）。
- **停止全仓专家（切换项目或结束开发时）**：
  `codescope_experts.stop_workspace(workspace_path="<repo_root>")`（或 `all_workspaces=True` 停止全部已管理仓库）。
  停机后立即拦截该仓库的外部专家问答、暂停后台自适应保活并关闭常驻 `agy` 热管道释放内存；分片基线、冻结快照、路由索引与历史统计均完整保留，且本地 `grep_search` / `list_modules` / `route_modules` 仍可只读使用。

说明：
- 分片元数据保存在插件运行数据目录（`${PLUGIN_ROOT}/data/state/<repo-hash>/shards.json`），运行态持久化在 `${PLUGIN_ROOT}/data/workspace_runtime.db`，不会向目标仓库写入任何文件。
- 内置黑名单已自动忽略 `.serena/`、`*.uid`、构建产物、锁文件与敏感凭据；如需为特定仓库追加排除已入库的生成物，可在仓库根目录 `.codescope.json` 中配置 `scanner.ignore_globs`（支持 `sharding` / `expert` / `context` / `scanner` 四个安全节）。
- 当存在接近或超过阈值的模块时，`init_workspace` 会自动附带“目录 Token 分布（调参参考）”，无需额外写脚本统计。
- 如果扫描结果显示仓库体量很小（例如少于 10 个源码文件且低于 20,000 tokens），提醒用户平时直接读文件或用 `grep_search` 更快。

### 3. 后端尚未配置时的引导
当新环境首次安装插件、`start_workspace` 提示「后端尚未就绪 / 预热已跳过」，或 `ask_module` 返回缺少 API Key / 找不到 `agy` 时，先明确告知用户本地只读工具（`grep_search`、`list_modules`、`route_modules`）已可直接使用，并按以下二选一方式引导用户完成配置（配置存于插件 `data/config.json`）：
1. **Antigravity 内置模型（`agy_cli`，无需 API Key）**：确保本机已安装并登录 Antigravity CLI（`agy`），在本地管理面板（默认 `http://127.0.0.1:18765` → **Settings**）将 `provider` 设为 `agy_cli`（或设置环境变量 `CODESCOPE_PROVIDER=agy_cli`；可选 `CODESCOPE_AGY_BIN`）。专家 Agent 默认复用插件内置的 `codescope-expert`，无需手动创建。
2. **OpenAI 兼容 API（`openai`）**：在本地管理面板 **Settings** 填写 `base_url`、`api_key`、`model` 并保存（可点击 **Ping API** 验证连通性），或设置环境变量 `CODESCOPE_API_KEY`（及可选 `CODESCOPE_BASE_URL`、`CODESCOPE_MODEL`）。

### 4. 配套边界（保持初始化轻快）
- **不要在初始化阶段顺带激活 Serena LSP**：Serena 首次激活需拉起语言服务并建立项目符号索引（耗时几十秒）；留到后续真正需要符号跳转、全量引用或安全重构时再按需调用 `codescope_lsp.activate_project(project="<repo_root>")`。
- **本地观测与 API 配置面板**：`init_workspace` 输出已附带面板地址；仅当用户显式需要打开面板或排查端口时再调用 `codescope_experts.get_dashboard_url(open_in_browser=False)`。

### 5. 输出操作摘要
向用户简明汇报：
1. 生成或加载的模块数量、共享底座文件数、当前运行态（`running` / `stopped`）及各模块冷/热 Token 水位。
2. 若执行的是 `start_workspace`（已进入 `running` 态），说明后续跨模块调查可直接复用模块专家；若仅执行 `init_workspace`（仍处于 `stopped` 态），提醒需在启用问答前调用 `start_workspace`；若后端尚未配置，按第 3 节给出简洁配置指引。
3. 若所有模块均无 `OVER-MAX` 告警，直接结束汇报，不要主动引导用户再做额外的调参、生成摘要或预激活 Serena。
