---
name: codescope-stop
description: >-
  Stop CodeScope module experts for the current repository, a specified repository, or all
  managed repositories via `codescope_experts.stop_workspace`, immediately pausing
  background keep-alive probes and closing warm `agy` processes while preserving shard
  baselines, snapshots, and telemetry. Use ONLY when the user explicitly invokes
  `/codescope-stop` or asks to stop CodeScope experts.
---

# 停止 CodeScope 仓库专家

一键停用当前（指定或全部）代码仓库的模块专家，立即暂停后台自适应保活并关闭常驻 `agy` 进程释放资源；分片基线、冻结快照、路由索引与历史统计均完整保留，本地只读工具（`grep_search`、`list_modules`、`route_modules`）仍可继续使用。

## 执行步骤

1. **解析停机范围**：
   - 若用户传入 `all` / `全部` / `所有` → 调用 `codescope_experts.stop_workspace(all_workspaces=True)`；
   - 否则以用户指定的路径（未指定时默认当前工作区根目录）调用 `codescope_experts.stop_workspace(workspace_path="<repo_root>")`。
2. **输出简明摘要**：
   - 汇报已停止的仓库列表与已关闭的常驻进程数，并说明随时可通过 `/codescope-start` 重新上线。
