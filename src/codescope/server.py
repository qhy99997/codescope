"""FastMCP stdio server for CodeScope module experts, bundled grep, and web dashboard."""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from codescope import get_data_dir
from codescope.config import load_config
from codescope.grep_engine import grep_search as run_grep_search
from codescope.keepalive import KeepAliveManager
from codescope.llm_client import (
    ask_module_async,
    ask_modules_parallel_async,
    generate_module_summaries_async,
)
from codescope.prompt_builder import get_git_dirty_files, inspect_workspace_shards
from codescope.scanner import scan_workspace
from codescope.sharder import ensure_shard_plan, load_shard_plan, save_shard_plan
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.web_dashboard import DashboardServerManager

# CRITICAL: route all logging strictly to stderr so stdout stays 100% pure MCP JSON-RPC frames.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="[codescope] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("codescope.server")

_SERENA_HINT = (
    "提示：追踪符号定义与全量引用请结合 codescope_lsp (Serena)，进入目标工作区首次使用前先调用 "
    "`activate_project(project=<workspace_root>)`；若首次冷启动拉取较慢，可在终端运行 "
    "`uvx --from git+https://github.com/oraios/serena serena --help` 预热缓存。"
)

_BLOCKED_HOME_SUBDIRS: frozenset[str] = frozenset(
    {"desktop", "downloads", "documents", "pictures", "videos", "music", "appdata"}
)


def _check_unsafe_init_root(ws_root: Path) -> str | None:
    """Return a refusal reason if ws_root is a filesystem root or personal non-project folder."""
    if ws_root.parent == ws_root:
        return f"目标路径 `{ws_root}` 是磁盘/系统根目录，已拒绝自动扫描与分片。"
    try:
        home = Path.home().resolve()
    except Exception:
        home = None
    if home is not None:
        if ws_root == home:
            return f"目标路径 `{ws_root}` 是用户主目录，已拒绝自动扫描与分片。"
        if ws_root.parent == home and ws_root.name.lower() in _BLOCKED_HOME_SUBDIRS:
            return f"目标路径 `{ws_root}` 属于个人通用目录，已拒绝自动扫描与分片。"
    return None


def _format_uninitialized_notice(ws_root: Path, *, action: str) -> str:
    return (
        f"工作区 `{ws_root}` 尚未初始化 CodeScope 模块分片（{action}已跳过扫描与外部模型调用）。\n"
        f"- 若确需在该代码仓库启用模块专家，请通过 `codescope-init` 技能或显式调用 "
        f"`init_workspace(workspace_path=\"{ws_root}\")` 完成初始化。\n"
        f"- 若为日常聊天、通用问答或小规模单文件任务，无需初始化，直接回答或使用轻量文件读取/`grep_search` 即可。"
    )


def _format_module_directory(
    workspace_root: Path,
    plan_created_at: str,
    shard_rows: list[dict[str, Any]],
    shared_base_files: list[str],
    dashboard_url: str | None,
    rebuilt: bool,
    summaries_updated: int = 0,
) -> str:
    status_note = "已重新构建分片基线" if rebuilt else "已加载现有分片基线"
    lines = [
        f"# CodeScope 模块通讯录 — `{workspace_root}`",
        f"- 状态：{status_note}（基线时间：`{plan_created_at}`）",
        f"- 模块总数：{len(shard_rows)} | 共享底座文件数：{len(shared_base_files)}",
    ]
    if summaries_updated:
        lines.append(f"- LLM 自动摘要：已更新 {summaries_updated} 个模块摘要")
    if dashboard_url:
        lines.append(f"- 独立网页管理面板：{dashboard_url}")

    lines.append("")
    lines.append("| module_id | 覆盖规则 (globs) | 文件数 (冷/热) | Token 水位 (冷/共享/热/总计) | 模块摘要 |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for row in shard_rows:
        globs_txt = ", ".join(row["globs"][:3]) + (" ..." if len(row["globs"]) > 3 else "")
        flags = []
        if row["is_test"]:
            flags.append("test")
        if row["is_catchall"]:
            flags.append("catch-all")
        if row["over_budget"]:
            flags.append("OVER-MAX")
        mod_label = row["module_id"] + (f" ({','.join(flags)})" if flags else "")
        files_col = f"{row['file_count']} ({row['cold_file_count']}/{row['hot_file_count']})"
        tok_col = f"{row['cold_tokens']:,} / {row['shared_base_tokens']:,} / {row['hot_tokens']:,} / {row['total_tokens']:,}"
        summary_txt = str(row["summary"]).replace("|", "/")
        lines.append(f"| `{mod_label}` | `{globs_txt}` | {files_col} | {tok_col} | {summary_txt} |")

    lines.append("")
    lines.append(f"> {_SERENA_HINT}")
    return "\n".join(lines)


def create_server(data_dir: str | Path | None = None, *, start_dashboard: bool = True) -> tuple[_MCPServer, DashboardServerManager]:
    resolved_data_dir = get_data_dir(data_dir)
    resolved_data_dir.mkdir(parents=True, exist_ok=True)
    telemetry = TelemetryStore(data_dir=resolved_data_dir)
    keepalive_mgr = KeepAliveManager(data_dir=resolved_data_dir)
    dashboard_mgr = DashboardServerManager(data_dir=resolved_data_dir)

    if start_dashboard:
        cfg = load_config(data_dir=resolved_data_dir, apply_env=True)
        if cfg.dashboard.enabled:
            try:
                dashboard_mgr.ensure_running(daemon=True)
            except Exception as exc:
                logger.warning("Failed to start background web dashboard: %s", exc)

    mcp = _MCPServer(
        "codescope",
        instructions=(
            "CodeScope sharded long-context module experts & bundled ripgrep server. "
            "Do NOT invoke CodeScope tools for casual chat, general Q&A, non-code directories, or tiny single-file edits. "
            "`list_modules` is strictly read-only and never auto-initializes uninitialized repos; "
            "use the `codescope-init` skill (or explicit user-confirmed `init_workspace`) before calling `ask_module`/`ask_modules_parallel`. "
            "Always verify target source files directly before editing. "
            "For symbol definitions and references, use codescope_lsp (Serena) and call "
            "activate_project(project=<workspace_root>) first; pre-warm with "
            "`uvx --from git+https://github.com/oraios/serena serena --help` if needed."
        ),
        log_level="WARNING",
    )

    @mcp.tool()
    async def init_workspace(
        workspace_path: str,
        refresh: bool = False,
        generate_summaries: bool = False,
        force: bool = False,
    ) -> str:
        """Scan a code repository, build or refresh sharded module experts and cold baseline, and return the module directory.

        Defaults to zero-token local heuristic summaries (`generate_summaries=False`); pass `generate_summaries=True`
        to also generate LLM summaries. Refuses filesystem roots and personal home folders unless `force=True`.
        Prefer triggering via the `codescope-init` skill or explicit user confirmation on first use.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        if not force:
            refusal = _check_unsafe_init_root(ws_root)
            if refusal:
                return f"{refusal}如确需扫描该目录，请在明确知晓风险后传入 `force=True`。"

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        plan, scan, rebuilt = ensure_shard_plan(
            ws_root,
            cfg.sharding,
            data_dir=resolved_data_dir,
            refresh=refresh,
        )
        summaries_updated = 0
        if generate_summaries and rebuilt and cfg.api.api_key:
            summaries_updated = await generate_module_summaries_async(plan, scan, cfg, telemetry=telemetry)
            if summaries_updated:
                save_shard_plan(plan, data_dir=resolved_data_dir)

        shard_rows = inspect_workspace_shards(plan, scan)
        output = _format_module_directory(
            ws_root,
            plan.created_at,
            shard_rows,
            plan.shared_base_files,
            dashboard_mgr.url,
            rebuilt=rebuilt,
            summaries_updated=summaries_updated,
        )
        if len(scan.files) < 10 and scan.total_tokens < 20_000:
            output += (
                f"\n\n> 提示：当前仓库体量较小（{len(scan.files)} 个文件 / 约 {scan.total_tokens:,} tokens），"
                "日常局部排查也可直接读取文件或调用 `grep_search`，无需频繁调用外部模块专家。"
            )
        return output

    @mcp.tool()
    async def list_modules(workspace_path: str) -> str:
        """Read-only check of CodeScope module experts, glob rules, live Cold/Shared/Hot token water levels, and summaries.

        Strictly read-only: if the workspace has not been initialized yet, returns a lightweight status notice without
        scanning files, creating shard metadata, or calling external APIs.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="只读状态检查")

        scan = scan_workspace(ws_root)
        shard_rows = inspect_workspace_shards(plan, scan)
        return _format_module_directory(
            ws_root,
            plan.created_at,
            shard_rows,
            plan.shared_base_files,
            dashboard_mgr.url,
            rebuilt=False,
        )

    @mcp.tool()
    async def ask_module(
        workspace_path: str,
        module_id: str,
        question: str,
        enable_rg: bool = True,
    ) -> str:
        """Ask a stateless long-context module expert a focused architecture or codebase investigation question.

        Requires the workspace to be initialized first via `init_workspace` (or the `codescope-init` skill);
        never auto-shards uninitialized directories.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="模块专家问答")

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        scan = scan_workspace(ws_root)
        dirty = get_git_dirty_files(ws_root)
        answer = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=module_id,
            question=question,
            config=cfg,
            telemetry=telemetry,
            enable_rg=enable_rg,
            dashboard_url=dashboard_mgr.url,
            dirty_files=dirty,
        )
        if answer.ok:
            keepalive_mgr.record_real_activity(ws_root, module_id, cfg, hit_rate=answer.cache_hit_rate)
        return answer.text

    @mcp.tool()
    async def ask_modules_parallel(
        workspace_path: str,
        queries: list[dict[str, str]],
        enable_rg: bool = True,
    ) -> str:
        """Ask multiple module experts concurrently under bounded concurrency (max_concurrency).

        Each item in `queries` must be `{"module_id": "<id>", "question": "<question>"}`.
        Requires prior initialization via `init_workspace` (or the `codescope-init` skill).
        """
        if not queries:
            return "No queries provided. Pass a non-empty list of {'module_id': ..., 'question': ...} items."

        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="并行模块调查")

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        scan = scan_workspace(ws_root)
        dirty = get_git_dirty_files(ws_root)
        answers = await ask_modules_parallel_async(
            plan=plan,
            scan=scan,
            queries=queries,
            config=cfg,
            telemetry=telemetry,
            enable_rg=enable_rg,
            dashboard_url=dashboard_mgr.url,
            dirty_files=dirty,
        )
        for ans in answers:
            if ans.ok:
                keepalive_mgr.record_real_activity(ws_root, ans.module_id, cfg, hit_rate=ans.cache_hit_rate)

        sections = [f"# CodeScope 并行模块调查结果（共 {len(answers)} 个查询）"]
        for idx, ans in enumerate(answers, start=1):
            status_tag = "OK" if ans.ok else "ERROR"
            sections.append(f"\n## [{idx}] Module `{ans.module_id}` ({status_tag})\n{ans.text}")
        return "\n".join(sections)

    @mcp.tool()
    async def grep_search(
        workspace_path: str,
        pattern: str,
        path_glob: str | None = None,
        case_sensitive: bool = True,
        max_results: int = 100,
    ) -> str:
        """Fast regex/literal text search using bundled ripgrep (bin/rg.exe -> PATH rg -> Python fallback).

        Honors .gitignore, noise/binary filters, secret-file blocking, and inline secret redaction.
        Returns `rel_path:line:text` matches.
        """
        res = run_grep_search(
            workspace_path,
            pattern,
            path_glob=path_glob,
            case_sensitive=case_sensitive,
            max_results=max_results,
        )
        ws_root = Path(workspace_path).expanduser().resolve()
        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        telemetry.record(
            RequestTelemetry(
                workspace_path=str(ws_root),
                module_id="_grep",
                model=res.engine,
                question_preview=f"[grep] {pattern}" + (f" ({path_glob})" if path_glob else ""),
                status="ok",
                kind="grep",
                rg_ms=res.elapsed_ms,
                total_ms=res.elapsed_ms,
                currency=cfg.pricing.currency,
            )
        )
        header = (
            f"[grep_search] engine={res.engine} | matches={len(res.matches)}"
            f"{' (truncated)' if res.truncated else ''} | elapsed={res.elapsed_ms:.1f}ms"
        )
        return f"{header}\n{res.format_lines()}"

    @mcp.tool()
    async def get_dashboard_url(open_in_browser: bool = False) -> str:
        """Return the standalone local CodeScope Web Dashboard URL (http://127.0.0.1:<port>) and optionally open it."""
        url, reused = dashboard_mgr.ensure_running(daemon=True)
        opened_note = ""
        if open_in_browser:
            try:
                webbrowser.open(url)
                opened_note = " (已尝试在默认浏览器打开)"
            except Exception as exc:
                opened_note = f" (打开浏览器失败: {exc})"

        mode = "复用已有本地面板" if reused else "已启动本地面板"
        return (
            f"CodeScope 独立网页管理面板地址：{url}{opened_note}\n"
            f"- 状态：{mode}\n"
            f"- 数据目录：{resolved_data_dir}\n"
            f"- 可在面板查看 Token 消耗、前缀缓存命中率、分阶段耗时、模块分片冷热水位，并热修改配置或测试 API 连通性。"
        )

    return mcp, dashboard_mgr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CodeScope MCP stdio server")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to persistent CodeScope data directory")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable auto-starting local web dashboard")
    args = parser.parse_args(argv)

    mcp, dashboard_mgr = create_server(data_dir=args.data_dir, start_dashboard=not args.no_dashboard)
    try:
        mcp.run(transport="stdio")
    finally:
        dashboard_mgr.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
