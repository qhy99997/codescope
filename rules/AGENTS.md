# CodeScope 代码检索与模块专家路由规范

当 `codescope` 插件全局启用时，严格遵守以下防打扰边界与分层工具分工：

## 0. 触发边界与零打扰原则（最高优先级）

- **纯聊天、通用知识问答、概念讨论、文案/翻译、非代码目录，或无需读取源码即可回答的问题**：**严禁调用** `codescope_experts`（`init_workspace` / `list_modules` / `ask_module` / `ask_modules_parallel` / `grep_search`）及 `codescope_lsp`（Serena）。
- **小范围代码任务（仅涉及 1–2 个已知小文件 <400 行、单点小改动或小型脚本仓库）**：直接读取目标文件或使用轻量检索，**不要**初始化或调用模块专家。
- **未初始化仓库禁止静默分片**：`list_modules` 为只读检查。如果目标仓库尚未初始化 CodeScope，**禁止静默自动调用 `init_workspace` 或向外部模型发送源码**；仅当用户主动触发 `codescope-init` 技能（如要求“启动/初始化 CodeScope”），或确实面对大型跨模块源码调查且**先征得用户同意**后，再执行 `init_workspace`。

## 1. 精确文本、错误码、字面量与行号反查

- 在代码仓库内检索精确文本时，调用 `codescope_experts.grep_search(workspace_path, pattern, path_glob=...)`，优先走内置 ripgrep 引擎快速返回 `path:line:text`（纯本地执行，零 LLM 费用）。

## 2. 符号定义、类型跳转与全量引用追踪

- 仅在需要跨文件符号级分析时调用 `codescope_lsp`（Serena MCP）。
- 首次进入目标代码仓库调用 Serena 前，先执行 `activate_project(project=<workspace_root>)` 激活工作区。
- 若首次冷启动拉取较慢，提示用户在本机运行 `uvx --from git+https://github.com/oraios/serena serena --help` 预热缓存后重试。

## 3. 宏观模块调研、大文件深度排查与跨层 Bug 诊断

- 涉及宏观业务链路、跨模块影响分析、大文件（约 >400 行）内部排查，或归属层未明（前端/后端/数据层）的 Bug 诊断时：
  1. 先调用只读 `list_modules(workspace_path)` 检查当前仓库是否已初始化分片。
  2. **已初始化**：通过 `ask_module` 或 `ask_modules_parallel` 交由模块专家在外部消费源码，收敛根因、`相对路径` 与可检索锚点（符号名、选择器、DOM ID 或配置键）；当回答列出 `跨模块线索` 时，使用 `ask_modules_parallel` 并发追查关联模块。
  3. **未初始化**：不要静默初始化；先向用户确认是否通过 `codescope-init` 技能为该仓库建立分片，或在用户拒绝/仓库较小时改用 `grep_search` 与切片读取。

## 4. 源码切片核实与修改纪律

- 模块专家的上下文源码不含行号，回答作为调查线索与定位依据。
- 修改代码、重构接口或下最终架构结论前，先按专家给出的 `相对路径` 与符号/锚点调用 `grep_search`（配合 `path_glob`）或 `codescope_lsp` 获取精确行号，再以 `read_file(StartLine, EndLine)` 切片读取目标片段及必要上下文进行核实；大文件保持切片读取，仅短小文件整篇读取。

## 5. 观测与调参入口

- 仅当用户需要查看 Token 消耗、前缀缓存命中率、分阶段耗时或修改 API 与分片参数时，调用 `get_dashboard_url` 获取本地管理面板地址（默认 `http://127.0.0.1:18765`）。
