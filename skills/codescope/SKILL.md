---
name: codescope
description: >-
  Workflow guide for CodeScope: initialize sharded long-context module experts,
  run parallel cross-module investigations with prefix-cache stability, combine
  bundled ripgrep search and Serena LSP symbol navigation, inspect telemetry on
  the standalone local web dashboard, and configure per-repo overrides.
---

# CodeScope 使用指南

CodeScope 将宏观分片模块专家（`codescope_experts`）、内置高速文本检索（`grep_search`）、Serena 符号级 LSP 导航（`codescope_lsp`）以及独立本地网页管理面板整合为统一的代码库调查工作流。

## 一、三层工具分工

| 调查目标 | 首选工具 | 说明 |
| :--- | :--- | :--- |
| 精确文本、报错信息、配置键与行号反查 | `codescope_experts.grep_search` | 优先使用内置 `bin/rg.exe`，自动遵循 `.gitignore` 与安全过滤 |
| 大仓模块归属粗筛（> 8 模块或归属不明） | `codescope_experts.route_modules` | 纯本地 BM25F 索引（零 LLM 费用，约 10ms），实时对账增删改移并输出 Top 3–5 候选模块与符号锚点 |
| 符号定义、全量引用、重构边界 | `codescope_lsp`（Serena） | 首次使用前须调用 `activate_project(project=<workspace_root>)` |
| 宏观架构、跨模块影响、大文件（>400 行）或跨层 Bug 诊断 | `codescope_experts.ask_module` / `ask_modules_parallel` | 长上下文模块专家，4 层前缀缓存布局 + 并行 `NOT_IN_MODULE` 门控裁剪，收敛根因与可检索锚点 |

## 二、标准调查工作流

### 1. 生命周期管理、初始化与查看模块通讯录
- **防打扰机制**：作为全局插件，日常聊天、通用问答、非代码目录和小规模单文件任务不会触发分片或外部专家调用。
- **只读探测状态与大仓分层通讯录**：调用 `list_modules(workspace_path="<repo_root>", domain=None, detailed=False)` 仅执行只读检查（同时展示当前专家运行态 `running` / `stopped` 与活跃热管道数）。当模块数 `> 20` 且未指定 `domain` / `detailed=True` 时，自动按顶层业务域两级折叠；可传 `domain="src/payment"` 展开单个域，或传 `detailed=True` 查看完整明细表。
- **静态建档与全仓专家启停（推荐使用 `codescope-init` 技能）**：
  - `start_workspace(workspace_path="<repo_root>", warmup=False)`：一键启用整仓模块专家进入 `running` 态；若仓库尚未初始化则自动先执行本地静态分片、快照与路由索引构建；可选传 `warmup=True` 启动时并发预热非测试模块专家。
  - `init_workspace(workspace_path="<repo_root>", refresh=False, generate_summaries=False)`：显式构建、预览（`preview=True`）或重建（`refresh=True`）分片基线与本地路由索引；新建工作区默认保持 `stopped` 态待显式启动（刷新已运行工作区时保留 `running` 态）。如需同时生成中文业务摘要，传 `generate_summaries=True`（默认后台异步写回基线）。
  - `stop_workspace(workspace_path="<repo_root>")`（或 `all_workspaces=True`）：立即停止整仓专家，拦截后续外部模型问答、暂停后台自适应保活并关闭常驻 `agy` 热管道释放内存，同时完整保留分片基线、冻结快照、路由索引与遥测记录。
- 分片元数据与本地路由索引均存储在 `${PLUGIN_ROOT}/data/state/<repo-hash>/`（`shards.json`、`baseline_snapshot.json.gz`、`module_index.json.gz`），运行态存储在 `${PLUGIN_ROOT}/data/workspace_runtime.db`，保持目标仓库目录整洁。
- `route_modules` 与 `list_modules` 在工作区已初始化后随时可只读使用（包括 `stopped` 态）；`ask_module` / `ask_modules_parallel` 要求目标仓库已初始化且处于 `running` 态。

### 2. 本地路由粗筛与并发多模块调查
- 单点业务调查：调用 `ask_module(workspace_path, module_id, question, enable_rg=True)`。
- 跨模块链路追踪与全仓核查（如审核交接文档、对照需求盘点实现进度，或准备批量读取多个 >400 行大文件时）：
  1. 先用只读 `list_modules` 确认已分片，避免在主会话直接批量整篇 `read_file` 塞爆上下文。
  2. **锁定候选模块**：
     - 小型仓库（≤ 8 模块）：直接从 `list_modules` 通讯录挑选目标模块。
     - 中大型仓库（> 8 模块）或归属不明：先调用 `route_modules(workspace_path, query="auth refresh token jwt 鉴权 刷新令牌", top_k=5)`，建议传入**中英双语关键词与代码符号词**。工具会在约 10ms 内实时对账新增/修改/删除/改名及忽略规则并输出 Top 3–5 候选模块与核心文件/符号锚点；默认排除测试分片（`is_test=True`），仅在 `query` 包含 `test/spec/mock/单测/测试` 或显式 `include_tests=True` 时纳入。若返回低置信度提示，可换用更具体的英文代码符号词重试。
  3. **并发查询与自动门控裁剪**：使用 `ask_modules_parallel(workspace_path, queries=[...], filter_irrelevant=True)` 并发提问。默认开启的 `NOT_IN_MODULE` 门控指令仅追加在 `[QUESTION]` 末尾（不破坏 Layer 1–3 前缀缓存），无关模块仅输出 `NOT_IN_MODULE` 并在服务端自动剔除（顶部保留紧凑排除摘要，且无关模块不进入后台保活队列）。
  4. 检查每个命中专家返回的 **`跨模块线索`** 小节，围绕新增线索发起下一轮 `ask_modules_parallel` 接力调查。

### 3. 结合 Serena LSP 与源码核实
- **按需延迟激活**：`codescope-init` 分片阶段不要顺带预激活 Serena（首次激活需加载语言服务与项目索引，冷启动较慢）；仅在确实需要符号定义跳转、全量引用追踪或安全重构时，再调用 `activate_project(project="<repo_root>")`。
- 若本机首次触发 `uvx` 拉取 Serena 导致超时，可在本机终端运行一次预热命令：
  ```powershell
  uvx --from git+https://github.com/oraios/serena serena --help
  ```
- 专家上下文按原始源码拼接，不注入行号（以节省冷区 Token 并保护前缀缓存）。执行任何代码修改前，按专家给出的 `相对路径` 与可检索锚点（符号名、选择器、DOM ID 或配置键），先用 `grep_search`（配合 `path_glob`）或 Serena LSP 定位精确行号，再按行号切片读取原文核实，保持主会话上下文精简。

## 三、独立本地网页管理面板

- MCP 服务启动时会自动在本地回环地址 `127.0.0.1:18765` 启动或复用独立管理面板。
- 调用 `get_dashboard_url(open_in_browser=False)` 可查看当前面板地址；设置 `open_in_browser=True` 或直接运行插件目录下的 `bin\open-dashboard.cmd` 可在浏览器打开。
- 面板支持四项核心操作：
  1. **Overview**：总 Token 消耗、综合前缀缓存命中率、估算费用与缓存节省、平均/P95 耗时及各模块柱状分布。
  2. **Requests**：查看 `assemble_ms / llm_ms / rg_ms / total_ms` 分阶段耗时、内部 `rg` 工具轮数、单次缓存命中率，展开查看冷区/共享底座/热区 Token 构成与报错信息。
  3. **Shards**：检查各工作区模块分片的目录 glob、三段冷热水位条、专家运行态（`running` / `stopped` 与活跃热管道数）与超限告警，支持一键启动专家、启动并预热、停止专家以及重建分片基线。
  4. **Settings**：热修改 API 地址/密钥/模型、Antigravity CLI 会话模式（默认 `acp_fork` 锚点分叉，可切换 `stream_json` 兼容兜底）与临时分支自动清理、分片目标与上限 Token、并发数、计费单价与面板端口，并支持 `Ping` 测试连通性与清空统计日志。

## 四、单仓库配置覆盖（`.codescope.json`）

可在特定代码仓库根目录放置 `.codescope.json`，仅覆盖需要定制的字段（与全局 `data/config.json` 深度合并，且支持环境变量 `CODESCOPE_PROVIDER`、`CODESCOPE_API_KEY`、`CODESCOPE_BASE_URL`、`CODESCOPE_MODEL`、`CODESCOPE_AGY_SESSION_MODE` 覆盖）。

**安全与支持边界**：
- `.codescope.json` **仅允许覆盖** `sharding`、`expert`、`context`、`scanner` 四个安全节；`api`、`dashboard`、`pricing`、`keepalive` 始终以全局配置为准，不会受仓库内文件影响。
- `context` 支持配置 `update_mode`（`diff_overlay` 冻结基线 + 增量 Diff / `cold_hot` 冷热迁移）、`diff_context_mode`（`function` 函数上下文 `-W` / `unified` 固定行数 `-U`）、`diff_unified_lines`、`diff_max_function_lines` 以及自动刷新基线开关与阈值（`auto_rebase_enabled`、`auto_rebase_max_tokens`、`auto_rebase_max_ratio`）。
- `scanner.ignore_globs` 接受相对路径的 gitignore 风格规则（仅追加忽略，不支持 `!` 反选、绝对路径或 `..`），**仅作用于模块分片与专家扫描**，不影响仓库自身的 `.gitignore` 追踪，适合排除“需进 Git 但不该占专家 Token 预算”的生成物（如 `**/Gen/**`、`*.generated.cs`）。
- 插件内置黑名单已默认忽略 `.serena/`、`.codescope.json`、`.godot/`、`.import/`、`*.uid`、各类 lock 文件、二进制与敏感凭据文件，无需在仓库中重复配置。

```json
{
  "sharding": {
    "target_tokens": 160000,
    "max_tokens": 240000,
    "shared_base_max_tokens": 20000,
    "separate_tests": true,
    "max_concurrency": 4
  },
  "expert": {
    "enable_internal_rg": true,
    "max_tool_rounds": 2
  },
  "context": {
    "update_mode": "diff_overlay",
    "diff_context_mode": "function",
    "diff_unified_lines": 5,
    "diff_max_function_lines": 300,
    "auto_rebase_enabled": true,
    "auto_rebase_max_tokens": 20000,
    "auto_rebase_max_ratio": 0.15
  },
  "scanner": {
    "ignore_globs": [
      "src/**/Gen/**"
    ]
  }
}
```
