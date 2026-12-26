# CodeScope

CodeScope 是一个自包含的本地 Antigravity 插件，面向中大型代码仓库提供三层协同代码理解能力与独立本地网页观测面板：

- **宏观模块专家（`codescope_experts` MCP）**：按业务目录自动将仓库划分为模块专家分片（默认目标 `180,000` tokens、上限 `260,000` tokens），采用**冻结基线 + 末尾增量 Diff** 的 4 层前缀稳定布局（固定 System Prompt → 冻结模块基线 → 冻结共享底座 → 增量 Diff / 新增与删除清单），最大化服务端前缀缓存命中率；支持 Git 仓库 `git diff -W`（超长自动降级 `-U N`）与非 Git 目录本地快照 `difflib` 统一计算、超阈值自动刷新基线，并保留传统冷热迁移切换开关。并发查询默认启用末尾 `NOT_IN_MODULE` 门控裁剪（保持 Layer 1–3 前缀字节不变），自动剔除无关模块输出并避免无关模块进入保活队列。
- **本地模块粗召回路由（`route_modules`）与大仓分层通讯录**：纯 Python 实现文件级增量索引（落盘于 `data/state/<repo-hash>/module_index.json.gz`）与 4 档权重 BM25F 模块打分，支持中英文混合及驼峰/下划线拆词、多语言正则符号抽取与工作区增删改移实时对账，10–30ms 内为中大型仓库筛选 Top 3–5 候选模块及符号锚点；`list_modules` 在模块数 `> 20` 时自动按顶层业务域两级折叠，支持按 `domain` 下钻或 `detailed=True` 展开。
- **内置精确检索（`grep_search`）**：打包独立 `bin/rg.exe`（并保留 `PATH rg` 与纯 Python 正则降级链），既供主会话调用，也作为模块专家内部的只读搜索工具（最多 2 轮）。
- **符号级 LSP 导航（`codescope_lsp` MCP）**：集成开源 `oraios/serena`，提供跨文件定义跳转与全量引用追踪。
- **独立本地网页管理面板（`http://127.0.0.1:18765`）**：纯标准库 HTTP 服务提供的离线单页应用，实时观测 Token 消耗、前缀缓存命中率、分阶段请求耗时与分片水位，并支持在线热改配置与 API 连通性测试。

## 目录结构

```text
codescope/
├── plugin.json                 # Antigravity 插件清单
├── mcp_config.json             # codescope_experts 与 codescope_lsp 服务定义
├── config.example.json         # 默认配置模板
├── pyproject.toml              # Python 3.11+ 依赖与打包配置
├── assets/logo.svg             # 插件图标
├── agents/
│   └── codescope-expert.md     # agy_cli 后端使用的纯上下文只读专家 Agent 容器
├── bin/
│   ├── rg.exe                  # 独立内置 ripgrep 可执行文件
│   └── open-dashboard.cmd      # 独立启动/打开管理面板脚本
├── rules/AGENTS.md             # 全局防打扰边界、工具路由与源码核实规范
├── skills/
│   ├── codescope/SKILL.md      # 详细调查工作流说明
│   ├── codescope-init/SKILL.md # 仓库分片初始化、预览与基线重建技能
│   ├── codescope-start/SKILL.md# 一键启动当前或指定仓库专家（/codescope-start）
│   └── codescope-stop/SKILL.md # 一键停止当前或全部仓库专家（/codescope-stop）
├── src/codescope/              # MCP 服务端、分片引擎、遥测与独立面板源码
├── tests/                      # 单元与端到端测试套件
└── data/                       # 运行态配置、分片状态与 SQLite 统计库（自动生成）
```

## 快速开始

1. **配置模型后端**：
   - 运行 `bin\open-dashboard.cmd` 或在浏览器打开 `http://127.0.0.1:18765`，进入 **Settings** 页面选择模型后端：
     - **OpenAI 兼容 API（`provider = "openai"`）**：配置 `base_url`、`api_key`、`model`，点击 **测试连接** 验证连通性。
     - **Antigravity 内置模型（`provider = "agy_cli"`）**：直接复用本机 Antigravity CLI（`agy`）的共享登录态与内置模型（如 `gemini-helium-medium`），无需 API Key；默认采用 **ACP 锚点分叉模式（`agy_session_mode = "acp_fork"`）**，通过工作区级复用的 `agy acp --stdio` 进程为每个模块维护纯净源码锚点（Layer 1–3），每次提问与保活并发 `session/fork` 仅发送最新增量 Diff 与问题，结束后立即 `session/close` 并在后台异步清理临时分支，实现零历史问答残留与同模块真并发；同时保留 `stream_json` 长会话兜底模式（检测到不支持 ACP `fork` 能力的旧版 CLI 时自动降级），并支持点击 **获取模型** 拉取 `agy models` 列表。
   - 也可通过环境变量 `CODESCOPE_PROVIDER`、`CODESCOPE_API_KEY`、`CODESCOPE_BASE_URL`、`CODESCOPE_MODEL`、`CODESCOPE_AGY_BIN`、`CODESCOPE_AGY_AGENT`、`CODESCOPE_AGY_SESSION_MODE` 覆盖接口参数，或通过目标仓库根目录的 `.codescope.json` 覆盖 `sharding` / `expert` / `context` / `scanner` 参数。

2. **初始化与全仓专家启停管理**：
   - 作为全局插件，日常聊天、通用问答、非代码目录与小规模单文件任务不会触发扫描或调用外部模型；`list_modules` 与 `route_modules` 仅作只读检查，`ask_module` / `ask_modules_parallel` 仅对处于 `running` 态的工作区放行。
   - **一步启动全仓专家**：调用 `start_workspace(workspace_path="<repo_root>")`（或在网页管理面板 **Shards** 页点击「启动专家」）。若仓库尚未初始化，将自动先执行本地启发式分片与路由索引构建，再上线全仓专家；如需启动时并发预热模块缓存，可传 `warmup=True`。
   - **独立建档与重建基线**：调用 `init_workspace(workspace_path="<repo_root>")` 仅构建、预览（`preview=True`）或刷新（`refresh=True`）静态分片基线（新初始化仓库默认保持 `stopped` 态待显式启动，刷新已运行仓库则保持 `running` 态；需要 AI 摘要可传 `generate_summaries=True`）。
   - **停机释放资源**：切换项目或结束开发时，调用 `stop_workspace(workspace_path="<repo_root>")`（或 `all_workspaces=True`）或在面板点击「停止专家」，即可暂停该仓库的自适应保活并立即关闭常驻 `agy` 热管道，同时保留分片基线、快照与统计数据；停机期间本地 `grep_search`、`list_modules`、`route_modules` 仍可只读使用。

3. **预热 Serena 缓存（可选）**：
   ```powershell
   uvx --from git+https://github.com/oraios/serena serena --help
   ```

## MCP 工具列表（`codescope_experts`）

| 工具名 | 用途 |
| :--- | :--- |
| `init_workspace` | 显式扫描代码仓库、构建/预览/刷新静态模块分片基线与本地路由索引（新建工作区默认保持 `stopped` 态，可选后台异步 LLM 摘要；拒绝系统/个人根目录） |
| `start_workspace` | 激活整仓所有模块专家进入 `running` 态（若仓库尚未初始化则自动先执行本地静态初始化，可选 `warmup=True` 并发预热非测试模块） |
| `stop_workspace` | 停止单个仓库（或传 `all_workspaces=True` 停止全部仓库）的模块专家，立即暂停自适应保活并关闭常驻 `agy` 热管道，保留分片、快照与历史遥测 |
| `list_modules` | 只读查看仓库模块通讯录、运行态（`running` / `stopped` 与活跃热管道数）、目录规则、Token 水位与模块摘要；模块数 `> 20` 时自动按顶层业务域两级折叠 |
| `route_modules` | 纯本地 BM25F 模块路由器，实时对账工作区增删改移并在毫秒级返回 Top-K 候选模块、命中词与核心文件/符号锚点（默认排除测试分片，支持测试意图自动识别或 `include_tests=True`） |
| `ask_module` | 向单个模块专家发起无状态提问，返回带文件与符号证据及跨模块线索的回答 |
| `ask_modules_parallel` | 在受控并发下同时向多个模块专家提问，默认启用 `NOT_IN_MODULE` 门控裁剪无关回复并在顶部输出紧凑排除摘要 |
| `grep_search` | 执行遵循忽略规则的快速正则/文本检索，返回 `rel_path:line:text` |
| `get_dashboard_url` | 返回独立本地管理面板地址，可选直接在系统浏览器打开 |

## 开发与测试

```powershell
Set-Location <PLUGIN_ROOT>
uv sync --extra dev
.\.venv\Scripts\pytest.exe -v
```
