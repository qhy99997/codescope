"""FastMCP stdio server for CodeScope module experts, bundled grep, and web dashboard."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
import threading
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from codescope import get_data_dir
from codescope.agy_backend import get_default_agy_pool
from codescope.config import load_config
from codescope.grep_engine import grep_search as run_grep_search
from codescope.keepalive import KeepAliveManager
from codescope.lifecycle import (
    check_unsafe_init_root,
    start_workspace_lifecycle,
    stop_workspace_lifecycle,
)
from codescope.llm_client import (
    ask_module_async,
    ask_modules_parallel_async,
    format_backend_setup_hint,
    generate_module_summaries_async,
    is_backend_configured,
)
from codescope.prompt_builder import get_git_dirty_files, inspect_workspace_shards
from codescope.router import RouteResult, route_workspace_modules, sync_repo_index
from codescope.scanner import ScanResult, scan_workspace
from codescope.sharder import (
    ShardPlan,
    build_shard_plan,
    ensure_shard_plan,
    load_shard_plan,
    save_shard_plan,
)
from codescope.snapshot import (
    ensure_baseline_snapshot,
    load_baseline_snapshot,
    prepare_workspace_context,
    snapshot_known_files,
)
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.web_dashboard import DashboardServerManager
from codescope.workspace_state import STATUS_RUNNING, STATUS_STOPPED, WorkspaceStateStore

# CRITICAL: route all logging strictly to stderr so stdout stays 100% pure MCP JSON-RPC frames.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="[codescope] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("codescope.server")

_SERENA_HINT = (
    "提示：仅在需要跨文件符号定义、全量引用或重构时再按需调用 codescope_lsp (Serena) 并执行 "
    "`activate_project(project=<workspace_root>)`（初始化分片阶段无需预激活）；若首次冷启动拉取较慢，"
    "可在终端运行 `uvx --from git+https://github.com/oraios/serena@5e4f5cd173c7ff3eed37ee3f1de6c266b937c5dc serena --help` 预热缓存。"
)

_DOMAIN_CONTAINER_DIRS: frozenset[str] = frozenset(
    {
        "src",
        "lib",
        "libs",
        "packages",
        "pkg",
        "apps",
        "app",
        "services",
        "service",
        "modules",
        "crates",
        "internal",
        "cmd",
        "plugins",
        "components",
        "backend",
        "frontend",
    }
)


def _derive_row_domain(row: dict[str, Any], *, collapse_containers: bool = True) -> str:
    if row.get("is_test"):
        return "tests"
    dirs = [str(d).replace("\\", "/").strip("/") for d in (row.get("dirs") or [])]
    non_root = [d for d in dirs if d and d != "."]
    if not non_root:
        return "."
    parts = [p for p in non_root[0].split("/") if p]
    if not parts:
        return "."
    if collapse_containers and len(parts) >= 2 and parts[0].lower() in _DOMAIN_CONTAINER_DIRS:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _row_matches_domain(row: dict[str, Any], norm_domain: str) -> bool:
    target = norm_domain.lower()
    if target == "tests" and row.get("is_test"):
        return True
    dom2 = _derive_row_domain(row, collapse_containers=True).lower()
    dom1 = _derive_row_domain(row, collapse_containers=False).lower()
    if dom2 == target or dom1 == target:
        return True
    for raw_dir in row.get("dirs") or []:
        d = str(raw_dir).replace("\\", "/").strip("/").lower() or "."
        if d == target or (target != "." and d.startswith(target + "/")):
            return True
    return False


def _format_route_result(workspace_root: Path, result: RouteResult) -> str:
    sync_note = ""
    if result.sync_stats is not None:
        st = result.sync_stats
        delta_parts = []
        if st.updated:
            delta_parts.append(f"+{st.updated}")
        if st.removed:
            delta_parts.append(f"-{st.removed}")
        delta_str = f" ({'/'.join(delta_parts)})" if delta_parts else " (0 变更)"
        sync_note = f"sync {st.elapsed_ms:.1f}ms{delta_str} + "

    lines = [
        f"# CodeScope 本地模块路由 — `{workspace_root}`",
        f"- 查询：`{result.query}`",
        (
            f"- 范围：返回 Top {len(result.candidates)} / 共 {result.total_modules} 个模块"
            f"（已索引 {result.indexed_files} 文件，测试分片：{'纳入' if result.include_tests else '默认排除'}）"
            f" | 耗时：{sync_note}route {result.route_ms:.1f}ms"
        ),
    ]

    if result.low_confidence:
        lines.append("")
        lines.append(
            f"> ⚠️ **低置信度告警**：{result.low_confidence_reason}。"
            "建议换一组更具体的英文代码符号/文件名关键词重试 `route_modules`，"
            "或按顶层业务域查看 `list_modules` 后并发调用 `ask_modules_parallel`。"
        )

    if result.candidates:
        lines.append("")
        lines.append("| 排名 | module_id | 相关度 | 得分 | 文件 / Token | 命中词 | 核心命中文件与符号锚点 | 模块摘要 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for idx, cand in enumerate(result.candidates, start=1):
            mod_tag = f"`{cand.module_id}`" + (" (test)" if cand.is_test else "")
            terms_str = ", ".join(cand.matched_terms[:6]) if cand.matched_terms else "-"
            file_hints: list[str] = []
            for fm in cand.top_files[:3]:
                if fm.matched_symbols:
                    syms = ", ".join(fm.matched_symbols[:2])
                    file_hints.append(f"`{fm.rel_path}` ({syms})")
                else:
                    file_hints.append(f"`{fm.rel_path}`")
            files_col = "<br>".join(file_hints) if file_hints else "(模块元数据命中)"
            summary_txt = (cand.summary or "").replace("|", "/")
            lines.append(
                f"| {idx} | {mod_tag} | {cand.confidence} | {cand.score:.2f} | "
                f"{cand.file_count} / {cand.total_tokens:,} | {terms_str} | {files_col} | {summary_txt} |"
            )

    if result.skipped_test_modules > 0:
        lines.append("")
        lines.append(
            f"- 提示：已默认略过 {result.skipped_test_modules} 个测试分片；"
            "如需排查测试代码，请传 `include_tests=True` 或在查询词中包含 `test`/`测试`。"
        )

    if result.candidates and not result.low_confidence:
        top_ids = ", ".join(f"`{c.module_id}`" for c in result.candidates[:3])
        lines.append(
            f"- 下一步：可直接将候选模块（如 {top_ids}）并发传入 `ask_modules_parallel`（默认自动裁剪 `NOT_IN_MODULE` 无关回复）。"
        )
    return "\n".join(lines)


def _format_uninitialized_notice(ws_root: Path, *, action: str) -> str:
    return (
        f"工作区 `{ws_root}` 尚未初始化 CodeScope 模块分片（{action}已跳过扫描与外部模型调用）。\n"
        f"- 若需直接启用该仓库的全部模块专家，请调用 `start_workspace(workspace_path=\"{ws_root}\")`（会自动完成零费用初始化并上线）；"
        f"若仅需建档/预览分片，请调用 `init_workspace(workspace_path=\"{ws_root}\")`。\n"
        f"- 若为日常聊天、通用问答或小规模单文件任务，无需初始化，直接回答或使用轻量文件读取/`grep_search` 即可。"
    )


def _format_stopped_notice(ws_root: Path, *, action: str) -> str:
    return (
        f"工作区 `{ws_root}` 的模块专家当前处于已停止状态（`stopped`），{action}已拦截（未发起外部模型调用）。\n"
        f"- 请先调用 `start_workspace(workspace_path=\"{ws_root}\")`（或在本地管理面板点击「启动专家」）以启用全仓专家。\n"
        f"- 停机期间，本地零费用的 `grep_search`、`list_modules` 与 `route_modules` 仍可正常只读使用。"
    )


def _format_dir_breakdown(
    scan: ScanResult,
    shard_rows: list[dict[str, Any]],
    *,
    force: bool = False,
) -> str:
    """Format top directory/subdirectory token distribution for sharding threshold tuning."""
    should_show = force or any(
        (not row["is_test"])
        and (
            row["over_target"]
            or row["over_budget"]
            or row["total_tokens"] >= int(row["target_tokens"] * 0.8)
        )
        for row in shard_rows
    )
    if not should_show:
        return ""

    prod_files = [f for f in scan.files if not f.is_test]
    if not prod_files:
        return ""

    top_stats: dict[str, list[int]] = {}
    sub_by_top: dict[str, dict[str, list[int]]] = {}
    total_prod_tokens = 0
    for sf in prod_files:
        parts = sf.rel_path.split("/")
        top = parts[0] if len(parts) > 1 else "."
        total_prod_tokens += sf.tokens
        st = top_stats.setdefault(top, [0, 0])
        st[0] += 1
        st[1] += sf.tokens
        if len(parts) > 2:
            sub = f"{parts[0]}/{parts[1]}"
            sub_st = sub_by_top.setdefault(top, {}).setdefault(sub, [0, 0])
            sub_st[0] += 1
            sub_st[1] += sf.tokens
        elif len(parts) == 2:
            sub_st = sub_by_top.setdefault(top, {}).setdefault(f"{parts[0]} (直属文件)", [0, 0])
            sub_st[0] += 1
            sub_st[1] += sf.tokens

    buckets: list[tuple[str, int, int]] = []
    for top, (fcount, tokens) in top_stats.items():
        subs = sub_by_top.get(top) or {}
        real_subs = [k for k in subs if not k.endswith("(直属文件)")]
        if len(real_subs) >= 2 and (tokens >= 20_000 or (total_prod_tokens > 0 and tokens / total_prod_tokens >= 0.4)):
            for sub_key, (sf_cnt, sf_tok) in subs.items():
                buckets.append((sub_key, sf_cnt, sf_tok))
        else:
            buckets.append((top, fcount, tokens))

    buckets.sort(key=lambda item: (-item[2], item[0]))
    lines = ["### 目录 Token 分布（调参参考）"]
    for label, fcount, tokens in buckets[:10]:
        lines.append(f"- `{label}`: {fcount} 文件 / {tokens:,} tokens")
    if len(buckets) > 10:
        lines.append(f"- （其余 {len(buckets) - 10} 个较小目录已省略）")
    return "\n".join(lines)


def _format_module_directory(
    workspace_root: Path,
    plan_created_at: str,
    shard_rows: list[dict[str, Any]],
    shared_base_files: list[str],
    dashboard_url: str | None,
    rebuilt: bool,
    summaries_updated: int = 0,
    summaries_async_count: int = 0,
    summaries_skipped_unconfigured: bool = False,
    preview: bool = False,
    dir_breakdown: str = "",
    domain: str | None = None,
    detailed: bool = False,
    collapse_threshold: int = 20,
    runtime_status: str = "",
    warm_workers: int = 0,
) -> str:
    if preview:
        status_note = "预览模式（未写入基线）"
    else:
        status_note = "已重新构建分片基线" if rebuilt else "已加载现有分片基线"
    mode_label = (
        "冻结基线 + 增量 Diff"
        if any(row.get("update_mode") == "diff_overlay" for row in shard_rows)
        else "冷热迁移"
    )
    layer4_header = "Diff" if mode_label.startswith("冻结") else "热"

    norm_domain = (domain or "").strip().replace("\\", "/").strip("/")
    display_rows = shard_rows
    domain_note = ""
    if norm_domain:
        display_rows = [row for row in shard_rows if _row_matches_domain(row, norm_domain)]
        domain_note = f" | 当前筛选域：`{norm_domain}`（命中 {len(display_rows)}/{len(shard_rows)} 个模块）"

    runtime_note = ""
    if runtime_status == STATUS_RUNNING:
        pipes = f" · 活跃常驻进程 {warm_workers} 个" if warm_workers > 0 else ""
        runtime_note = f" · 专家运行态：`running`（运行中{pipes}）"
    elif runtime_status == STATUS_STOPPED:
        runtime_note = " · 专家运行态：`stopped`（已停止，需调用 `start_workspace` 启动后再提问）"

    lines = [
        f"# CodeScope 模块通讯录 — `{workspace_root}`",
        f"- 状态：{status_note}（基线时间：`{plan_created_at}` · 更新模式：`{mode_label}`{runtime_note}）",
        f"- 模块总数：{len(shard_rows)} | 共享底座文件数：{len(shared_base_files)}{domain_note}",
    ]
    if summaries_updated:
        lines.append(f"- LLM 自动摘要：已更新 {summaries_updated} 个模块摘要")
    elif summaries_async_count:
        lines.append(
            f"- LLM 自动摘要：已转为后台异步生成（共 {summaries_async_count} 个模块，完成后自动写回基线，不阻塞本次初始化）"
        )
    elif summaries_skipped_unconfigured:
        lines.append("- LLM 自动摘要：已跳过（后端模型尚未配置，保留本地启发式摘要）")
    if dashboard_url:
        lines.append(f"- 独立网页管理面板：{dashboard_url}")

    should_collapse = (
        not norm_domain
        and not detailed
        and collapse_threshold > 0
        and len(shard_rows) > collapse_threshold
    )

    if norm_domain and not display_rows:
        available_domains = sorted({_derive_row_domain(r, collapse_containers=True) for r in shard_rows})
        lines.append("")
        lines.append(
            f"未找到与域 `{norm_domain}` 匹配的模块。可用业务域：{', '.join(f'`{d}`' for d in available_domains[:30])}"
            + (f" 等共 {len(available_domains)} 个" if len(available_domains) > 30 else "")
        )
    elif should_collapse:
        # Group by two-level domain (container/subdir) first; fall back to top-level dir if still > threshold
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in shard_rows:
            dom = _derive_row_domain(row, collapse_containers=True)
            groups.setdefault(dom, []).append(row)
        if len(groups) > collapse_threshold:
            top_groups: dict[str, list[dict[str, Any]]] = {}
            for row in shard_rows:
                dom = _derive_row_domain(row, collapse_containers=False)
                top_groups.setdefault(dom, []).append(row)
            if len(top_groups) < len(groups):
                groups = top_groups

        ordered_groups = sorted(
            groups.items(),
            key=lambda kv: (1 if kv[0] == "tests" else 0, -sum(r["total_tokens"] for r in kv[1]), kv[0]),
        )
        lines.append(
            f"- 展示模式：已按顶层业务域自动两级折叠（共 {len(ordered_groups)} 个域，原 {len(shard_rows)} 个模块 > 阈值 {collapse_threshold}）"
        )
        lines.append("")
        lines.append("| 业务域 (domain) | 模块数 | 文件总数 | Token 总计 | 代表模块 ID | 摘要概览 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for dom, rows in ordered_groups:
            mod_cnt = len(rows)
            file_sum = sum(r["file_count"] for r in rows)
            tok_sum = sum(r["total_tokens"] for r in rows)
            rep_ids = ", ".join(f"`{r['module_id']}`" for r in rows[:3]) + (
                f" 等{mod_cnt}个" if mod_cnt > 3 else ""
            )
            rep_sum = str(rows[0].get("summary") or "").replace("|", "/")
            if len(rep_sum) > 48:
                rep_sum = rep_sum[:45] + "..."
            lines.append(f"| `{dom}` | {mod_cnt} | {file_sum:,} | {tok_sum:,} | {rep_ids} | {rep_sum} |")
        lines.append("")
        lines.append(
            "- 提示：大型仓库推荐先调用 `route_modules(workspace_path, query=\"中英双语关键词\")` 毫秒级筛选 Top 3–5 候选模块，"
            "或传入 `list_modules(workspace_path, domain=\"<业务域>\")` / `detailed=True` 查看完整明细。"
        )
    else:
        lines.append("")
        lines.append(
            f"| module_id | 覆盖规则 (globs) | 文件数 (基线/变更) | Token 水位 (冷/共享/{layer4_header}/总计) | 模块摘要 |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for row in display_rows:
            globs_txt = ", ".join(row["globs"][:3]) + (" ..." if len(row["globs"]) > 3 else "")
            flags = []
            if row["is_test"]:
                flags.append("test")
            if row["is_catchall"]:
                flags.append("catch-all")
            if row["over_budget"]:
                flags.append("OVER-MAX")
            if row.get("needs_rebase"):
                flags.append("AUTO-REBASE-DUE")
            mod_label = row["module_id"] + (f" ({','.join(flags)})" if flags else "")
            files_col = f"{row['file_count']} ({row['cold_file_count']}/{row['hot_file_count']})"
            tok_col = f"{row['cold_tokens']:,} / {row['shared_base_tokens']:,} / {row['hot_tokens']:,} / {row['total_tokens']:,}"
            summary_txt = str(row["summary"]).replace("|", "/")
            lines.append(f"| `{mod_label}` | `{globs_txt}` | {files_col} | {tok_col} | {summary_txt} |")

    if dir_breakdown:
        lines.append("")
        lines.append(dir_breakdown)

    lines.append("")
    lines.append(f"> {_SERENA_HINT}")
    return "\n".join(lines)


def create_server(
    data_dir: str | Path | None = None,
    *,
    start_dashboard: bool = True,
    start_keepalive: bool = True,
) -> tuple[_MCPServer, DashboardServerManager]:
    resolved_data_dir = get_data_dir(data_dir)
    resolved_data_dir.mkdir(parents=True, exist_ok=True)
    telemetry = TelemetryStore(data_dir=resolved_data_dir)
    keepalive_mgr = KeepAliveManager(data_dir=resolved_data_dir)
    dashboard_mgr = DashboardServerManager(data_dir=resolved_data_dir)
    dashboard_mgr.register_stop_callback(keepalive_mgr.stop)
    ws_state = WorkspaceStateStore(data_dir=resolved_data_dir)
    summary_tasks: dict[str, asyncio.Task[None]] = {}

    def _schedule_background_summaries(ws_root: Path, plan: ShardPlan, scan: ScanResult, cfg: Any) -> int:
        repo_hash = plan.repo_hash
        prev = summary_tasks.get(repo_hash)
        if prev is not None and not prev.done():
            prev.cancel()

        expected_baseline = plan.baseline_mtime_ns

        async def _run() -> None:
            try:
                updated = await generate_module_summaries_async(
                    plan, scan, cfg, telemetry=telemetry, data_dir=resolved_data_dir
                )
                if not updated:
                    return
                latest = load_shard_plan(ws_root, data_dir=resolved_data_dir)
                if latest is None or latest.baseline_mtime_ns != expected_baseline:
                    return
                by_id = {s.module_id: s.summary for s in plan.shards if s.summary}
                changed = False
                for shard in latest.shards:
                    new_sum = by_id.get(shard.module_id)
                    if new_sum and shard.summary != new_sum:
                        shard.summary = new_sum
                        changed = True
                if changed:
                    save_shard_plan(latest, data_dir=resolved_data_dir)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background module summary generation failed for %s: %s", ws_root, exc)

        task = asyncio.create_task(_run(), name=f"codescope-summary-{repo_hash}")
        summary_tasks[repo_hash] = task

        def _cleanup(done_task: asyncio.Task[None]) -> None:
            if summary_tasks.get(repo_hash) is done_task:
                summary_tasks.pop(repo_hash, None)

        task.add_done_callback(_cleanup)
        return sum(1 for s in plan.shards if s.baseline_file_count > 0) or len(plan.shards)

    if start_keepalive:
        try:
            keepalive_mgr.start_background(poll_interval_seconds=30.0)
        except Exception as exc:
            logger.warning("Failed to start background keep-alive scheduler: %s", exc)

    if start_dashboard:
        cfg = load_config(data_dir=resolved_data_dir, apply_env=True)
        if cfg.dashboard.enabled:
            try:
                dashboard_mgr.ensure_running(daemon=True, start_keepalive=False)
            except Exception as exc:
                logger.warning("Failed to start background web dashboard: %s", exc)

    mcp = _MCPServer(
        "codescope",
        instructions=(
            "CodeScope sharded long-context module experts, local BM25F module router, & bundled ripgrep server. "
            "Do NOT invoke CodeScope tools for casual chat, general Q&A, or non-code directories. "
            "In any code repository, `grep_search` (local ripgrep, zero LLM cost) and `codescope_lsp` (Serena, on-demand) "
            "work directly without `init_workspace`. "
            "`init_workspace` builds static shard baselines and leaves experts `stopped` until explicitly started; "
            "`start_workspace` activates all experts for a repository (auto-running zero-cost `init` if not initialized yet, "
            "with optional `warmup=True`), and `stop_workspace` halts keep-alive probes and closes warm `agy` pipes while preserving state. "
            "`list_modules` and `route_modules` are strictly read-only on uninitialized or stopped repos. "
            "On large repositories (> 8 modules) or when ownership is unclear, call `route_modules` with bilingual/code keywords first "
            "to shortlist Top 3-5 modules locally (~10ms), then query them with `ask_modules_parallel` (which auto-filters NOT_IN_MODULE). "
            "Always verify target source files directly before editing. "
            "For symbol definitions and references, use codescope_lsp (Serena) and call "
            "activate_project(project=<workspace_root>) first; pre-warm with "
            "`uvx --from git+https://github.com/oraios/serena@5e4f5cd173c7ff3eed37ee3f1de6c266b937c5dc serena --help` if needed."
        ),
        log_level="WARNING",
    )

    @mcp.tool()
    async def init_workspace(
        workspace_path: str,
        refresh: bool = False,
        generate_summaries: bool = False,
        force: bool = False,
        wait_for_summaries: bool = False,
        preview: bool = False,
    ) -> str:
        """Scan a code repository, build or refresh sharded module experts and cold baseline, and return the module directory.

        Defaults to zero-token local heuristic summaries (`generate_summaries=False`). When `generate_summaries=True`,
        summaries run asynchronously in the background by default so initialization returns immediately (pass
        `wait_for_summaries=True` to block until summaries finish). Pass `preview=True` for a read-only dry-run
        including subdirectory token breakdown without writing shards.json.
        Refuses filesystem roots and personal home folders unless `force=True`.
        Prefer triggering via the `codescope-init` skill or explicit user confirmation on first use.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        if not force:
            refusal = check_unsafe_init_root(ws_root)
            if refusal:
                return f"{refusal}如确需扫描该目录，请在明确知晓风险后传入 `force=True`。"
        if not ws_root.is_dir():
            return f"目标目录不存在：`{ws_root}`。请确认仓库路径后再初始化。"

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        if preview:
            scan = scan_workspace(ws_root, ignore_globs=cfg.scanner.ignore_globs)
            plan = build_shard_plan(scan, cfg.sharding)
            shard_rows = inspect_workspace_shards(plan, scan)
            dir_breakdown = _format_dir_breakdown(scan, shard_rows, force=True)
            return _format_module_directory(
                ws_root,
                plan.created_at,
                shard_rows,
                plan.shared_base_files,
                dashboard_mgr.url,
                rebuilt=False,
                preview=True,
                dir_breakdown=dir_breakdown,
            )

        plan, scan, rebuilt = ensure_shard_plan(
            ws_root,
            cfg.sharding,
            data_dir=resolved_data_dir,
            refresh=refresh,
            ignore_globs=cfg.scanner.ignore_globs,
        )
        summaries_updated = 0
        summaries_async_count = 0
        summaries_skipped_unconfigured = False
        if generate_summaries:
            if is_backend_configured(cfg):
                if wait_for_summaries:
                    summaries_updated = await generate_module_summaries_async(
                        plan, scan, cfg, telemetry=telemetry, data_dir=resolved_data_dir
                    )
                    if summaries_updated:
                        save_shard_plan(plan, data_dir=resolved_data_dir)
                else:
                    summaries_async_count = _schedule_background_summaries(ws_root, plan, scan, cfg)
            else:
                summaries_skipped_unconfigured = True

        snapshot = (
            ensure_baseline_snapshot(ws_root, plan, scan, data_dir=resolved_data_dir, force_rebuild=False)
            if cfg.context.update_mode == "diff_overlay"
            else None
        )
        # Pre-warm local BM25F router index (reuses snapshot in-memory text with near-zero extra disk IO)
        sync_repo_index(ws_root, scan, data_dir=resolved_data_dir, snapshot=snapshot)
        effective_status = ws_state.ensure_default_stopped(ws_root)
        warm_workers = get_default_agy_pool().count_workspace_workers(ws_root, data_dir=resolved_data_dir)
        shard_rows = inspect_workspace_shards(plan, scan, context_cfg=cfg.context, snapshot=snapshot)
        dir_breakdown = _format_dir_breakdown(scan, shard_rows, force=False)
        output = _format_module_directory(
            ws_root,
            plan.created_at,
            shard_rows,
            plan.shared_base_files,
            dashboard_mgr.url,
            rebuilt=rebuilt,
            summaries_updated=summaries_updated,
            summaries_async_count=summaries_async_count,
            summaries_skipped_unconfigured=summaries_skipped_unconfigured,
            dir_breakdown=dir_breakdown,
            runtime_status=effective_status,
            warm_workers=warm_workers,
        )
        if len(scan.files) < 10 and scan.total_tokens < 20_000:
            output += (
                f"\n\n> 提示：当前仓库体量较小（{len(scan.files)} 个文件 / 约 {scan.total_tokens:,} tokens），"
                "日常局部排查也可直接读取文件或调用 `grep_search`，无需频繁调用外部模块专家。"
            )
        return output

    @mcp.tool()
    async def start_workspace(
        workspace_path: str,
        warmup: bool = False,
        include_tests: bool = False,
        force: bool = False,
    ) -> str:
        """Activate all module experts for a code repository (enabling expert queries and adaptive keep-alive).

        If the repository has not been initialized yet, automatically runs a zero-token local `init` first
        (building shard baselines, frozen snapshots, and the local BM25F router index) before switching status
        to `running`. Pass `warmup=True` to pre-warm non-test module experts concurrently (or include test shards
        with `include_tests=True`). Refuses filesystem roots and personal home folders unless `force=True`.
        """
        try:
            res = await start_workspace_lifecycle(
                workspace_path,
                data_dir=resolved_data_dir,
                warmup=warmup,
                include_tests=include_tests,
                force=force,
                telemetry=telemetry,
                keepalive_mgr=keepalive_mgr,
            )
        except (ValueError, FileNotFoundError) as exc:
            return str(exc)

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=Path(res.workspace_path), apply_env=True)
        backend_ready = is_backend_configured(cfg)
        warmup_line = ""
        if warmup:
            if res.warmup_skipped_reason == "backend_not_configured":
                warmup_line = "- 预热：已跳过（后端模型尚未配置）"
            elif res.warmup_skipped_reason == "no_matching_shards":
                warmup_line = "- 预热：已跳过（无符合条件的非测试模块分片；如需预热测试分片请传 `include_tests=True`）"
            elif res.warmup_skipped_reason == "stopped_during_warmup":
                warmup_line = f"- 预热：中途收到停机指令已中止（已完成 {res.warmed_count} 个专家）"
            else:
                total_w = res.warmed_count + res.failed_count
                warmup_line = f"- 预热完成：成功 {res.warmed_count}/{total_w} 个专家"
                if res.failed_modules:
                    err_ids = ", ".join(f"`{m}`" for m in res.failed_modules)
                    warmup_line += f"（失败：{err_ids}）"

        title = (
            f"# CodeScope 专家已启动 — `{res.workspace_path}`"
            if res.runtime_status == STATUS_RUNNING
            else f"# CodeScope 专家启动已中止（当前已停止） — `{res.workspace_path}`"
        )
        provider_label = (
            f"{res.provider} ({res.session_mode})"
            if res.provider == "agy_cli" and res.session_mode
            else res.provider
        )
        worker_status = (
            f"活跃常驻 ACP 进程 {res.warm_workers} 个"
            if res.provider == "agy_cli" and res.session_mode == "acp_fork"
            else f"活跃常驻进程 {res.warm_workers} 个"
        )
        lines = [
            title,
            f"- 运行态：`{res.runtime_status}`（全仓共 {res.shard_count} 个模块专家，{worker_status}）",
            f"- 初始化状态：{'已自动执行本地初始化并上线' if res.auto_initialized else '复用已有分片基线并上线'}",
            f"- 后端配置：`{provider_label}` / `{res.model}` · 自适应保活：{'开启' if res.keepalive_enabled else '关闭'}",
        ]
        if warmup_line:
            lines.append(warmup_line)
        if not backend_ready:
            lines.append(
                "\n> **后端尚未就绪**：\n"
                + "\n".join(
                    f"> {ln}"
                    for ln in format_backend_setup_hint(dashboard_mgr.url, provider=res.provider).splitlines()
                )
            )
        if dashboard_mgr.url:
            lines.append(f"- 本地管理面板：{dashboard_mgr.url}")
        if backend_ready:
            lines.append("- 下一步：可直接调用 `route_modules` / `ask_module` / `ask_modules_parallel`；结束开发或切换项目时调用 `stop_workspace` 停保活并释放常驻进程。")
        else:
            lines.append("- 下一步：本地只读工具 `grep_search`、`list_modules` 与 `route_modules` 已可用；完成上方后端配置后即可调用 `ask_module` / `ask_modules_parallel`。")
        return "\n".join(lines)

    @mcp.tool()
    async def stop_workspace(
        workspace_path: str | None = None,
        all_workspaces: bool = False,
    ) -> str:
        """Stop all module experts for a repository (or all repositories when `all_workspaces=True`).

        Immediately pauses adaptive keep-alive probes and closes live warm `agy` subprocess pipes to reclaim
        memory and prevent idle quota burn, while preserving shard plans, snapshots, router indexes, and telemetry.
        """
        try:
            res = await stop_workspace_lifecycle(
                workspace_path,
                all_workspaces=all_workspaces,
                data_dir=resolved_data_dir,
            )
        except ValueError as exc:
            return str(exc)

        if res.all_workspaces:
            return (
                "# CodeScope 已停止全部工作区专家\n"
                f"- 停机工作区数：{len(res.stopped_workspaces)}\n"
                f"- 已关闭常驻进程：{res.closed_workers} 个\n"
                "- 后台自适应保活已全部暂停；分片基线、快照与历史日志均已保留，随时可调用 `start_workspace` 恢复。\n"
                "- 停机期间，本地只读工具 `grep_search`、`list_modules` 与 `route_modules` 仍可正常使用。"
            )

        if res.ignored_untracked:
            return (
                f"工作区 `{Path(str(workspace_path)).expanduser().resolve()}` 尚未初始化且无 CodeScope 运行记录，"
                f"已跳过状态写入（关闭匹配常驻进程 {res.closed_workers} 个）。"
            )

        ws_label = res.stopped_workspaces[0] if res.stopped_workspaces else str(workspace_path)
        return (
            f"# CodeScope 专家已停止 — `{ws_label}`\n"
            "- 运行态：`stopped`（已拦截该仓库后续专家提问并暂停后台保活探针）\n"
            f"- 已关闭常驻进程：{res.closed_workers} 个\n"
            "- 分片基线、冻结快照、本地路由索引与历史统计均已保留；再次开发时调用 `start_workspace` 即可秒级恢复。\n"
            "- 停机期间，本地只读工具 `grep_search`、`list_modules` 与 `route_modules` 仍可正常使用。"
        )

    @mcp.tool()
    async def list_modules(
        workspace_path: str,
        domain: str | None = None,
        detailed: bool = False,
    ) -> str:
        """Read-only check of CodeScope module experts, glob rules, live Cold/Shared/Hot token water levels, and summaries.

        Strictly read-only: if the workspace has not been initialized yet, returns a lightweight status notice without
        scanning files, creating shard metadata, or calling external APIs.
        When the repository has > 20 modules and neither `domain` nor `detailed=True` is set, automatically folds into a
        two-level domain overview; pass `domain="<top/sub>"` to expand one domain or `detailed=True` for the full table.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="只读状态检查")

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        existing_snap = load_baseline_snapshot(ws_root, data_dir=resolved_data_dir)
        scan = scan_workspace(
            ws_root,
            ignore_globs=cfg.scanner.ignore_globs,
            known_files=snapshot_known_files(existing_snap),
        )
        snapshot = (
            existing_snap
            if (cfg.context.update_mode == "diff_overlay" and existing_snap is not None and existing_snap.baseline_mtime_ns == plan.baseline_mtime_ns)
            else None
        )
        shard_rows = inspect_workspace_shards(plan, scan, context_cfg=cfg.context, snapshot=snapshot)
        return _format_module_directory(
            ws_root,
            plan.created_at,
            shard_rows,
            plan.shared_base_files,
            dashboard_mgr.url,
            rebuilt=False,
            domain=domain,
            detailed=detailed,
            runtime_status=ws_state.get_status(ws_root),
            warm_workers=get_default_agy_pool().count_workspace_workers(ws_root, data_dir=resolved_data_dir),
        )

    @mcp.tool()
    async def route_modules(
        workspace_path: str,
        query: str,
        top_k: int = 5,
        include_tests: bool | None = None,
    ) -> str:
        """Fast local BM25F router (zero LLM tokens, ~10ms) that ranks the most relevant module experts for a query.

        Pass bilingual keywords and code symbol terms (e.g. `"auth refresh token jwt 鉴权 刷新令牌"`) for highest recall.
        Prefer this on medium/large repositories (> 8 modules) or when module ownership is unclear; on small repos
        (<= 8 modules), reading `list_modules` directly is usually sufficient.
        Automatically excludes test shards (`is_test=True`) unless `query` contains test-intent keywords or
        `include_tests=True`. Refuses uninitialized workspaces without scanning or writing state.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="本地模块路由")

        if not (query or "").strip():
            return "请提供非空的 `query` 检索词（建议包含中英双语关键词或代码符号名，例如 `\"auth refresh token 鉴权 刷新令牌\"`）。"

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        existing_snap = load_baseline_snapshot(ws_root, data_dir=resolved_data_dir)
        scan = scan_workspace(
            ws_root,
            ignore_globs=cfg.scanner.ignore_globs,
            known_files=snapshot_known_files(existing_snap),
        )
        index, sync_stats = sync_repo_index(
            ws_root,
            scan,
            data_dir=resolved_data_dir,
            snapshot=existing_snap,
        )
        route_res = route_workspace_modules(
            plan,
            scan,
            index,
            query,
            top_k=top_k,
            include_tests=include_tests,
            sync_stats=sync_stats,
        )
        return _format_route_result(ws_root, route_res)

    @mcp.tool()
    async def ask_module(
        workspace_path: str,
        module_id: str,
        question: str,
        enable_rg: bool = True,
    ) -> str:
        """Ask a stateless long-context module expert a focused architecture or codebase investigation question.

        Requires the workspace to be initialized and started (`running`) via `start_workspace`;
        never auto-shards uninitialized directories or invokes models for `stopped` workspaces.
        """
        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="模块专家问答")
        if not ws_state.is_running(ws_root):
            return _format_stopped_notice(ws_root, action="模块专家问答")

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        existing_snap = load_baseline_snapshot(ws_root, data_dir=resolved_data_dir)
        scan = scan_workspace(
            ws_root,
            ignore_globs=cfg.scanner.ignore_globs,
            known_files=snapshot_known_files(existing_snap),
        )
        plan, snapshot, _, rebase_reason = prepare_workspace_context(
            ws_root,
            plan,
            scan,
            cfg,
            data_dir=resolved_data_dir,
            module_ids=[module_id],
            allow_auto_rebase=True,
        )
        dirty = None if snapshot is not None else get_git_dirty_files(ws_root)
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
            snapshot=snapshot,
            auto_rebase_reason=rebase_reason,
            data_dir=resolved_data_dir,
        )
        if answer.ok:
            try:
                keepalive_mgr.record_real_activity(ws_root, module_id, cfg, hit_rate=answer.cache_hit_rate)
            except Exception as exc:
                logger.warning("Failed to record keep-alive activity for %s/%s: %s", ws_root, module_id, exc)
        return answer.text

    @mcp.tool()
    async def ask_modules_parallel(
        workspace_path: str,
        queries: list[dict[str, str]],
        enable_rg: bool = True,
        filter_irrelevant: bool = True,
    ) -> str:
        """Ask multiple module experts concurrently under bounded concurrency (max_concurrency).

        Each item in `queries` must be `{"module_id": "<id>", "question": "<question>"}`.
        With `filter_irrelevant=True` (default), modules without relevant code reply `NOT_IN_MODULE` and are pruned
        before returning, saving output tokens and main-context budget without breaking Layer 1-3 prefix caches.
        Requires the workspace to be initialized and started (`running`) via `start_workspace`.
        """
        if not queries:
            return "No queries provided. Pass a non-empty list of {'module_id': ..., 'question': ...} items."

        ws_root = Path(workspace_path).expanduser().resolve()
        plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
        if plan is None:
            return _format_uninitialized_notice(ws_root, action="并行模块调查")
        if not ws_state.is_running(ws_root):
            return _format_stopped_notice(ws_root, action="并行模块调查")

        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        existing_snap = load_baseline_snapshot(ws_root, data_dir=resolved_data_dir)
        scan = scan_workspace(
            ws_root,
            ignore_globs=cfg.scanner.ignore_globs,
            known_files=snapshot_known_files(existing_snap),
        )
        target_mod_ids = [
            str(q.get("module_id") or "").strip() for q in queries if str(q.get("module_id") or "").strip()
        ]
        plan, snapshot, _, rebase_reason = prepare_workspace_context(
            ws_root,
            plan,
            scan,
            cfg,
            data_dir=resolved_data_dir,
            module_ids=target_mod_ids,
            allow_auto_rebase=True,
        )
        dirty = None if snapshot is not None else get_git_dirty_files(ws_root)
        answers = await ask_modules_parallel_async(
            plan=plan,
            scan=scan,
            queries=queries,
            config=cfg,
            telemetry=telemetry,
            enable_rg=enable_rg,
            dashboard_url=dashboard_mgr.url,
            dirty_files=dirty,
            snapshot=snapshot,
            auto_rebase_reason=rebase_reason,
            filter_irrelevant=filter_irrelevant,
            data_dir=resolved_data_dir,
        )
        relevant_ok = [ans for ans in answers if ans.ok and not ans.is_irrelevant]
        excluded = [ans for ans in answers if ans.ok and ans.is_irrelevant]
        errors = [ans for ans in answers if not ans.ok]

        # Only record real activity for relevant modules so excluded modules are NOT pulled into keep-alive
        for ans in relevant_ok:
            try:
                keepalive_mgr.record_real_activity(ws_root, ans.module_id, cfg, hit_rate=ans.cache_hit_rate)
            except Exception as exc:
                logger.warning("Failed to record keep-alive activity for %s/%s: %s", ws_root, ans.module_id, exc)

        summary_bits = [f"共 {len(answers)} 个查询"]
        if excluded:
            summary_bits.append(f"命中 {len(relevant_ok)} 个")
            summary_bits.append(f"排除 {len(excluded)} 个无关")
        if errors:
            summary_bits.append(f"失败 {len(errors)} 个")
        sections = [f"# CodeScope 并行模块调查结果（{'，'.join(summary_bits)}）"]
        if excluded:
            excluded_ids = ", ".join(f"`{ans.module_id}`" for ans in excluded)
            sections.append(
                f"- 门控过滤：已排除 {len(excluded)} 个无关模块（{excluded_ids}），节省输出上下文"
            )
        if not relevant_ok and not errors and excluded:
            sections.append(
                "\n> 所选模块均未找到与该问题直接相关的实现（均返回 `NOT_IN_MODULE`）。"
                "建议调用 `route_modules(workspace_path, query=\"中英双语关键词\")` 扩大候选模块或更换关键词重试。"
            )
        kept = [*relevant_ok, *errors]
        for idx, ans in enumerate(kept, start=1):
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
        ws_root = Path(workspace_path).expanduser().resolve()
        cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
        res = await asyncio.to_thread(
            run_grep_search,
            workspace_path,
            pattern,
            path_glob=path_glob,
            case_sensitive=case_sensitive,
            max_results=max_results,
            ignore_globs=cfg.scanner.ignore_globs,
        )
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
    async def get_dashboard_url(open_in_browser: bool = False, force_start: bool = False) -> str:
        """Return the standalone local CodeScope Web Dashboard URL (http://127.0.0.1:<port>) and optionally open it.

        Reuses any already-running matching local dashboard instance. When dashboard auto-start is disabled
        (`dashboard.enabled=false` or `--no-dashboard`) and no live instance exists, reports the disabled state
        without launching a new HTTP server unless `force_start=True` is passed.
        """
        existing_url = dashboard_mgr.probe_existing()
        if existing_url is not None:
            url, reused = existing_url, True
        else:
            cfg = load_config(data_dir=resolved_data_dir, apply_env=True)
            if (not start_dashboard or not cfg.dashboard.enabled) and not force_start:
                reason = (
                    "服务端以 `--no-dashboard` 启动"
                    if not start_dashboard
                    else "配置中 `dashboard.enabled = false`"
                )
                return (
                    f"CodeScope 独立网页管理面板当前未运行，且因{reason}已禁用自动拉起。\n"
                    f"- 数据目录：{resolved_data_dir}\n"
                    "- 如需临时拉起面板，请传 `force_start=True` 调用 `get_dashboard_url`，或手动运行本地面板入口。"
                )
            url, reused = dashboard_mgr.ensure_running(daemon=True, start_keepalive=False)

        display_url = dashboard_mgr.access_url or url
        opened_note = ""
        if open_in_browser:
            try:
                webbrowser.open(display_url)
                opened_note = " (已尝试在默认浏览器打开)"
            except Exception as exc:
                opened_note = f" (打开浏览器失败: {exc})"

        mode = "复用已有本地面板" if reused else "已启动本地面板"
        return (
            f"CodeScope 独立网页管理面板地址：{display_url}{opened_note}\n"
            f"- 状态：{mode}\n"
            f"- 数据目录：{resolved_data_dir}\n"
            f"- 可在面板查看 Token 消耗、前缀缓存命中率、分阶段耗时、模块分片冷热水位，并热修改配置或测试 API 连通性。"
        )

    return mcp, dashboard_mgr


@contextlib.contextmanager
def _graceful_termination_signals() -> Iterator[None]:
    """Register main-thread SIGTERM / Windows SIGBREAK handlers to guarantee finally cleanup."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous: list[tuple[int, Any]] = []
    sig_nums: list[int] = []
    for name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            sig_nums.append(int(sig))

    def _handle_terminate(_signum: int, _frame: Any) -> None:
        raise SystemExit(0)

    for sig in sig_nums:
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, _handle_terminate)
            previous.append((sig, prev))
        except (OSError, ValueError, RuntimeError):
            continue
    try:
        yield
    finally:
        for sig, prev in previous:
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError, RuntimeError):
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CodeScope MCP stdio server")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to persistent CodeScope data directory")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable auto-starting local web dashboard")
    args = parser.parse_args(argv)

    with _graceful_termination_signals():
        mcp, dashboard_mgr = create_server(data_dir=args.data_dir, start_dashboard=not args.no_dashboard)
        try:
            mcp.run(transport="stdio")
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            get_default_agy_pool().kill_all_sync()
            dashboard_mgr.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
