"""Shared workspace lifecycle orchestration (unsafe-root guard, start/warmup, stop) for MCP & Dashboard."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

from codescope import get_data_dir
from codescope.agy_backend import AgyWorkerPool, get_default_agy_pool
from codescope.config import load_config
from codescope.keepalive import KeepAliveManager
from codescope.llm_client import is_backend_configured, probe_module_cache_async
from codescope.prompt_builder import get_git_dirty_files
from codescope.router import sync_repo_index
from codescope.scanner import scan_workspace
from codescope.sharder import ensure_shard_plan, list_persisted_shard_plans, load_shard_plan
from codescope.snapshot import (
    ensure_baseline_snapshot,
    load_baseline_snapshot,
    prepare_workspace_context,
    snapshot_known_files,
)
from codescope.telemetry import TelemetryStore
from codescope.workspace_state import STATUS_RUNNING, STATUS_STOPPED, WorkspaceStateStore

logger = logging.getLogger("codescope.lifecycle")

_BLOCKED_HOME_SUBDIRS: frozenset[str] = frozenset(
    {"desktop", "downloads", "documents", "pictures", "videos", "music", "appdata"}
)


def check_unsafe_init_root(ws_root: Path) -> str | None:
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


@dataclass
class WorkspaceStartResult:
    workspace_path: str
    runtime_status: str
    auto_initialized: bool
    shard_count: int
    warmed_count: int = 0
    failed_count: int = 0
    failed_modules: list[str] = field(default_factory=list)
    warmup_skipped_reason: str = ""
    warm_workers: int = 0
    provider: str = ""
    session_mode: str = ""
    model: str = ""
    keepalive_enabled: bool = True


@dataclass
class WorkspaceStopResult:
    all_workspaces: bool
    runtime_status: str
    stopped_workspaces: list[str]
    closed_workers: int
    ignored_untracked: bool = False


async def start_workspace_lifecycle(
    workspace_path: str | Path,
    *,
    data_dir: str | Path | None = None,
    warmup: bool = False,
    include_tests: bool = False,
    force: bool = False,
    telemetry: TelemetryStore | None = None,
    keepalive_mgr: KeepAliveManager | None = None,
    agy_pool: AgyWorkerPool | None = None,
) -> WorkspaceStartResult:
    """Activate all module experts for a repository, auto-initializing if needed and optionally warming up."""
    resolved_data_dir = get_data_dir(data_dir)
    ws_root = Path(workspace_path).expanduser().resolve()

    if not force:
        refusal = check_unsafe_init_root(ws_root)
        if refusal:
            raise ValueError(f"{refusal}如确需扫描或启动该目录，请在明确知晓风险后传入 `force=True`。")
    if not ws_root.is_dir():
        raise FileNotFoundError(f"目标目录不存在：`{ws_root}`。")

    cfg = load_config(data_dir=resolved_data_dir, workspace_path=ws_root, apply_env=True)
    ws_state = WorkspaceStateStore(data_dir=resolved_data_dir)
    pool = agy_pool or get_default_agy_pool()
    tel = telemetry or TelemetryStore(data_dir=resolved_data_dir)
    ka = keepalive_mgr

    existing_plan = load_shard_plan(ws_root, data_dir=resolved_data_dir)
    auto_initialized = existing_plan is None
    scan = None
    snapshot = None

    if auto_initialized:
        plan, scan, _ = ensure_shard_plan(
            ws_root,
            cfg.sharding,
            data_dir=resolved_data_dir,
            refresh=False,
            ignore_globs=cfg.scanner.ignore_globs,
        )
        snapshot = (
            ensure_baseline_snapshot(ws_root, plan, scan, data_dir=resolved_data_dir, force_rebuild=False)
            if cfg.context.update_mode == "diff_overlay"
            else None
        )
        sync_repo_index(ws_root, scan, data_dir=resolved_data_dir, snapshot=snapshot)
    else:
        plan = existing_plan

    ws_state.set_status(ws_root, STATUS_RUNNING)

    warmed_count = 0
    failed_modules: list[str] = []
    warmup_skipped_reason = ""

    if warmup:
        if not is_backend_configured(cfg):
            warmup_skipped_reason = "backend_not_configured"
        else:
            target_shards = [s for s in plan.shards if include_tests or not s.is_test]
            if not target_shards:
                warmup_skipped_reason = "no_matching_shards"
            else:
                if scan is None:
                    existing_snap = load_baseline_snapshot(ws_root, data_dir=resolved_data_dir)
                    scan = scan_workspace(
                        ws_root,
                        ignore_globs=cfg.scanner.ignore_globs,
                        known_files=snapshot_known_files(existing_snap),
                    )
                    snapshot = (
                        existing_snap
                        if (
                            cfg.context.update_mode == "diff_overlay"
                            and existing_snap is not None
                            and existing_snap.baseline_mtime_ns == plan.baseline_mtime_ns
                        )
                        else None
                    )

                plan, snapshot, _, _ = prepare_workspace_context(
                    ws_root,
                    plan,
                    scan,
                    cfg,
                    data_dir=resolved_data_dir,
                    module_ids=[s.module_id for s in target_shards],
                    allow_auto_rebase=True,
                )
                target_shards = [s for s in plan.shards if include_tests or not s.is_test]
                if not target_shards:
                    warmup_skipped_reason = "no_matching_shards"
                else:
                    dirty = None if snapshot is not None else get_git_dirty_files(ws_root)
                    sem = asyncio.Semaphore(max(1, cfg.sharding.max_concurrency))
                    stopped_midway = False

                    async def _warm_one(mod_id: str) -> tuple[str, bool, float, bool]:
                        nonlocal stopped_midway
                        async with sem:
                            try:
                                if not ws_state.is_running(ws_root):
                                    stopped_midway = True
                                    return mod_id, False, 0.0, True
                                ans = await probe_module_cache_async(
                                    plan=plan,
                                    scan=scan,
                                    module_id=mod_id,
                                    config=cfg,
                                    telemetry=tel,
                                    dirty_files=dirty,
                                    snapshot=snapshot,
                                    data_dir=resolved_data_dir,
                                    agy_pool=pool,
                                    allow_cold_init=True,
                                    question_preview="[Module Warmup]",
                                )
                                if not ws_state.is_running(ws_root):
                                    stopped_midway = True
                                    return mod_id, False, 0.0, True
                                return mod_id, ans.ok, ans.cache_hit_rate, False
                            except Exception as exc:
                                logger.warning(
                                    "Warmup failed for module %s in %s: %s",
                                    mod_id,
                                    ws_root,
                                    exc,
                                )
                                return mod_id, False, 0.0, False

                    results = await asyncio.gather(*(_warm_one(s.module_id) for s in target_shards))
                    for mod_id, ok, hit_rate, aborted in results:
                        if aborted:
                            continue
                        if ok:
                            warmed_count += 1
                            if ws_state.is_running(ws_root):
                                try:
                                    if ka is None:
                                        ka = KeepAliveManager(data_dir=resolved_data_dir)
                                    ka.record_real_activity(ws_root, mod_id, cfg, hit_rate=hit_rate)
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to record keep-alive activity for %s/%s: %s",
                                        ws_root,
                                        mod_id,
                                        exc,
                                    )
                        else:
                            failed_modules.append(mod_id)
                    if stopped_midway:
                        warmup_skipped_reason = "stopped_during_warmup"

    current_status = ws_state.get_status(ws_root)
    warm_workers = pool.count_workspace_workers(ws_root, data_dir=resolved_data_dir)
    return WorkspaceStartResult(
        workspace_path=str(ws_root),
        runtime_status=current_status,
        auto_initialized=auto_initialized,
        shard_count=len(plan.shards),
        warmed_count=warmed_count,
        failed_count=len(failed_modules),
        failed_modules=failed_modules,
        warmup_skipped_reason=warmup_skipped_reason,
        warm_workers=warm_workers,
        provider=cfg.api.provider,
        session_mode=cfg.api.agy_session_mode if cfg.api.provider == "agy_cli" else "",
        model=cfg.api.model,
        keepalive_enabled=cfg.keepalive.enabled,
    )


async def stop_workspace_lifecycle(
    workspace_path: str | Path | None = None,
    *,
    all_workspaces: bool = False,
    data_dir: str | Path | None = None,
    agy_pool: AgyWorkerPool | None = None,
) -> WorkspaceStopResult:
    """Stop one or all repositories' module experts, pausing keep-alive and closing warm agy pipes."""
    resolved_data_dir = get_data_dir(data_dir)
    ws_state = WorkspaceStateStore(data_dir=resolved_data_dir)
    pool = agy_pool or get_default_agy_pool()

    if all_workspaces:
        persisted_ws = [p.workspace_path for p in list_persisted_shard_plans(data_dir=resolved_data_dir)]
        stopped_list = ws_state.stop_all(extra_workspaces=persisted_ws)
        closed_workers = await pool.close_all_workers(data_dir=resolved_data_dir)
        return WorkspaceStopResult(
            all_workspaces=True,
            runtime_status=STATUS_STOPPED,
            stopped_workspaces=stopped_list,
            closed_workers=closed_workers,
        )

    raw = str(workspace_path or "").strip()
    if not raw:
        raise ValueError("请传入 `workspace_path` 指定要停止的仓库，或传 `all_workspaces=True` 停止全部仓库专家。")

    ws_root = Path(raw).expanduser().resolve()
    has_plan = load_shard_plan(ws_root, data_dir=resolved_data_dir) is not None
    has_state = ws_state.get(ws_root) is not None
    if not ws_root.is_dir() and not has_plan and not has_state:
        closed_workers = await pool.close_workspace_workers(ws_root, data_dir=resolved_data_dir)
        return WorkspaceStopResult(
            all_workspaces=False,
            runtime_status=STATUS_STOPPED,
            stopped_workspaces=[],
            closed_workers=closed_workers,
            ignored_untracked=True,
        )

    ws_state.set_status(ws_root, STATUS_STOPPED)
    closed_workers = await pool.close_workspace_workers(ws_root, data_dir=resolved_data_dir)
    return WorkspaceStopResult(
        all_workspaces=False,
        runtime_status=STATUS_STOPPED,
        stopped_workspaces=[str(ws_root)],
        closed_workers=closed_workers,
    )
