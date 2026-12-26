# CodeScope 代码检索与模块专家路由规范

当 `codescope` 插件全局启用时，严格遵守以下防打扰边界与分层工具分工：

## 0. 触发边界与零打扰原则（最高优先级）

- **纯聊天、通用知识问答、概念讨论、文案/翻译、非代码目录，或无需读取源码即可回答的问题**：**严禁调用** CodeScope 插件的任意工具（含 `codescope_experts` 与 `codescope_lsp`）。
- **免初始化的本地工具（任意代码仓库直接可用）**：
  - `codescope_experts.grep_search`（内置 ripgrep，纯本地执行）与 `codescope_lsp`（Serena，按需 `activate_project`）**均不依赖 `init_workspace` 或 `start_workspace`**；只要当前任务是在代码仓库内检索文本、查符号定义或追引用，无论该仓库是否初始化或已停止，都可以直接使用。
  - `init_workspace` 负责构建/刷新静态分片基线、冻结快照与本地路由索引，初始化后工作区专家默认处于 `stopped`（已停止）态；`start_workspace` 负责激活整仓专家进入 `running` 态（若仓库尚未初始化则自动先完成本地初始化），`stop_workspace` 负责停止整仓专家、暂停后台保活并立即关闭常驻热管道（保留分片与历史数据）。
- **小范围代码任务（仅涉及 1–2 个已知小文件 <400 行、单点小改动或小型脚本仓库）**：直接读取目标文件或使用 `grep_search` / 按需 `codescope_lsp`，**不要**初始化或启动模块专家。
- **未初始化或已停止仓库禁止静默启动**：`list_modules` 与 `route_modules` 均为只读检查。如果目标仓库尚未初始化或处于 `stopped` 状态，**禁止静默自动调用 `init_workspace` / `start_workspace` 或向外部模型发送源码**；仅当用户主动触发 `codescope-init` 技能（如要求“启动/初始化 CodeScope”）、显式指令启停，或确实面对大型跨模块源码调查且**先征得用户同意**后，再执行 `init_workspace` / `start_workspace`。

## 1. 精确文本、错误码、字面量与行号反查

- 在代码仓库内检索精确文本时，调用 `codescope_experts.grep_search(workspace_path, pattern, path_glob=...)`，优先走内置 ripgrep 引擎快速返回 `path:line:text`（纯本地执行，零 LLM 费用）。

## 2. 符号定义、类型跳转与全量引用追踪

- 仅在需要跨文件符号级分析或重构时按需调用 `codescope_lsp`（Serena MCP）；**不要在 `codescope-init` 阶段预激活 Serena**，以免冷启动拖慢初始化。
- 首次进入目标代码仓库调用 Serena 前，先执行 `activate_project(project=<workspace_root>)` 激活工作区。
- 若首次冷启动拉取较慢，提示用户在本机运行 `uvx --from git+https://github.com/oraios/serena serena --help` 预热缓存后重试。

## 3. 宏观调研、跨模块核查与大文件批量读取刹车

- **典型触发场景**：宏观业务链路、跨模块影响分析、**审核交接文档 / 对照需求或提交盘点多模块实现进度**、大文件（约 >400 行）内部排查、归属层未明（前端/后端/数据层）的 Bug 诊断。
- **批量 `read_file` 前置刹车**：只要发现本次任务需要**跨文件核对 ≥3 个源码文件**，或准备**整篇读取 >400 行大文件**，在发起批量 `read_file` 之前**先停一步**调用只读 `list_modules(workspace_path)`（纯本地读元数据，零 LLM 费用；模块数 `> 20` 时自动按顶层业务域两级折叠，可传 `domain` 展开单域或 `detailed=True` 查看明细）：
  1. **已初始化且处于 `running` 态**：**禁止**在主会话连续整篇 `read_file` 把大批源码灌入主上下文。
     - **选模块路由**：小仓（≤ 8 模块）直接依据 `list_modules` 选模块；中大仓（> 8 模块）或归属不明时，先调用 `route_modules(workspace_path, query="中英双语关键词与代码符号")` 本地粗筛 Top 3–5 候选模块及命中文件/符号锚点（纯本地执行、实时同步增删改移，默认排除测试分片，查测试时含 `test/测试` 或传 `include_tests=True`）。
     - **并发消化与接力**：将锁定模块交给 `ask_module` 或 `ask_modules_parallel`（默认 `filter_irrelevant=True` 自动裁剪 `NOT_IN_MODULE` 无关回复）在外部并行消化，仅回收结论、`相对路径` 与可检索锚点（符号名、选择器、DOM ID 或配置键）；若回答列出 `跨模块线索`，继续用 `ask_modules_parallel` 并发追查关联模块。
     - **工具职责分工**：`grep_search`（内置 `rg`）负责精确字面量/错误码与行号反查，`codescope_lsp`（Serena）负责符号定义与全量引用，`route_modules` 负责大仓模块级粗筛。
  2. **已初始化但处于 `stopped` 态**：`list_modules` 与 `route_modules` 仍可只读使用；在调用外部专家前先向用户确认是否执行 `start_workspace` 启动全仓专家（或在面板点击「启动专家」）。
  3. **未初始化**：不要静默初始化；先向用户确认是否通过 `codescope-init` 技能或 `start_workspace` 为该仓库建立分片并启用专家，或在用户拒绝/仓库较小时改用 `grep_search` 与按行切片读取。

## 4. 源码切片核实与修改纪律

- 模块专家的上下文源码不含行号，回答作为调查线索与定位依据。
- 修改代码、重构接口或下最终架构结论前，先按专家给出的 `相对路径` 与符号/锚点调用 `grep_search`（配合 `path_glob`）或 `codescope_lsp` 获取精确行号，再以 `read_file(StartLine, EndLine)` 切片读取目标片段及必要上下文进行核实；大文件保持切片读取，仅短小文件整篇读取。

## 5. 观测与调参入口

- 仅当用户需要查看 Token 消耗、前缀缓存命中率、分阶段耗时或修改 API 与分片参数时，调用 `get_dashboard_url` 获取本地管理面板地址（默认 `http://127.0.0.1:18765`）。
