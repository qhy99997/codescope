---
name: codescope-start
description: >-
  Start CodeScope module experts for the current or specified code repository via
  `codescope_experts.start_workspace` (auto-initializing static shards, frozen snapshots,
  and routing index if not yet initialized, with optional `warmup=True` and
  `include_tests=True`). Use ONLY when the user explicitly invokes `/codescope-start` or
  asks to start CodeScope for a repository. Never activate during casual chat, general Q&A,
  or non-code folders.
---

# 启动 CodeScope 仓库专家

一键激活当前（或指定）代码仓库的全部模块专家进入 `running` 态；若仓库尚未初始化，自动完成本地静态分片、冻结快照与路由索引构建。

## 执行步骤

1. **确定目标仓库路径**：默认使用当前工作区根目录；若用户在命令后指定了路径则使用该路径。拒绝系统根目录、用户主目录（`~`）及 `Desktop` / `Downloads` / `Documents` 等个人非代码目录。
2. **解析可选参数**：
   - 用户提及 `warmup` / `预热` → 传 `warmup=True`（并发预热非测试模块锚点/缓存）；
   - 用户提及 `tests` / `测试` → 额外传 `include_tests=True`。
3. **调用启动工具**：
   - 调用 `codescope_experts.start_workspace(workspace_path="<repo_root>", warmup=<bool>, include_tests=<bool>)`。
   - 启动阶段**不要**顺带激活 `codescope_lsp`（Serena 保持按需懒加载）。
4. **输出简明摘要**：
   - 汇报仓库路径、模块数量、是否自动完成首次初始化、当前运行态（`running`）、预热结果（若开启）与活跃常驻进程数；
   - 若返回后端尚未配置，提示前往本地面板（`http://127.0.0.1:18765` → Settings）配置 `agy_cli` 或 OpenAI 兼容 API。
