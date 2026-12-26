"""Adaptive TTL probe and cache keep-alive scheduler for CodeScope module experts.

State machine per (base_url, model) provider:
- Starts in `probing_up` at `initial_minutes` (default 30m).
- On HIT at interval T: confirms T as safe, steps up by `+step_up_minutes` (default +10m)
  for the next probe until hitting `max_minutes` or a MISS (which locks `last_confirmed_hit_min`).
- On MISS at initial T (no confirmed hit yet): immediately pauses all older/idle experts so
  no cold-miss tokens are wasted, enters `probing_down` at `T - step_down_minutes` (default 25m),
  and probes ONLY the single most recently active expert when it reaches the new target interval.
- Steps down (`-step_down_minutes`) until a HIT locks the real TTL, or below `min_minutes`
  which transitions to `disabled_low_ttl`.
- Enforces both per-expert sleep (`max_refreshes_per_expert`, `expert_idle_sleep_minutes`)
  and global sleep (`global_idle_sleep_minutes`) to prevent unattended overnight spend.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from codescope import get_data_dir
from codescope.config import CodeScopeConfig, load_config
from codescope.llm_client import ExpertAnswer, is_backend_configured, probe_module_cache_async
from codescope.prompt_builder import get_git_dirty_files
from codescope.sharder import ensure_shard_plan
from codescope.snapshot import prepare_workspace_context
from codescope.telemetry import TelemetryStore
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore, normalize_workspace_key

logger = logging.getLogger("codescope.keepalive")

ProbeFn = Callable[[str, str, CodeScopeConfig, TelemetryStore], Awaitable[ExpertAnswer]]

_norm_ws = normalize_workspace_key


def make_provider_key(base_url: str, model: str) -> str:
    return f"{base_url.strip().rstrip('/')}::{model.strip()}"


def make_provider_key_for_config(cfg: CodeScopeConfig) -> str:
    if cfg.api.provider == "agy_cli":
        agent = (cfg.api.agy_agent or "codescope-expert").strip()
        return f"agy_cli://{agent}::{cfg.api.model.strip()}"
    return make_provider_key(cfg.api.base_url, cfg.api.model)


def make_expert_key(workspace_path: str | Path, module_id: str) -> str:
    return f"{_norm_ws(workspace_path)}::{module_id.strip()}"


@dataclass
class ProviderTTLState:
    provider_key: str
    mode: str = "probing_up"  # probing_up | probing_down | locked | disabled_low_ttl
    current_interval_min: int = 30
    last_confirmed_hit_min: int | None = None
    failed_upper_min: int | None = None
    consecutive_locked_misses: int = 0
    last_probe_at: float = 0.0
    last_probe_result: str = "等待首次闲置探测"
    total_probes: int = 0
    total_hits: int = 0


@dataclass
class TrackedExpertState:
    expert_key: str
    workspace_path: str
    module_id: str
    provider_key: str
    last_real_ask_at: float
    last_activity_at: float
    refreshes_since_real_ask: int = 0
    paused_after_miss: bool = False
    last_hit_rate: float = 0.0


class KeepAliveManager:
    """Thread-safe adaptive cache TTL discovery & keep-alive manager."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        now_fn: Callable[[], float] | None = None,
        probe_fn: ProbeFn | None = None,
    ) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.state_path = self.data_dir / "keepalive_state.json"
        self._now = now_fn or time.time
        self._probe_fn = probe_fn or self._default_probe
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.global_last_real_ask_at: float = 0.0
        self.providers: dict[str, ProviderTTLState] = {}
        self.experts: dict[str, TrackedExpertState] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            self.global_last_real_ask_at = float(raw.get("global_last_real_ask_at", 0.0) or 0.0)
            self.providers = {}
            for k, v in (raw.get("providers") or {}).items():
                if isinstance(v, dict):
                    self.providers[k] = ProviderTTLState(**v)
            self.experts = {}
            for k, v in (raw.get("experts") or {}).items():
                if isinstance(v, dict):
                    self.experts[k] = TrackedExpertState(**v)
        except Exception as exc:
            logger.debug("Failed to load keepalive_state.json: %s", exc)

    def _save_state_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "global_last_real_ask_at": self.global_last_real_ask_at,
            "providers": {k: asdict(v) for k, v in self.providers.items()},
            "experts": {k: asdict(v) for k, v in self.experts.items()},
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".keepalive_", suffix=".tmp", dir=str(self.data_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
            os.replace(tmp_name, self.state_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _ensure_provider_locked(self, provider_key: str, cfg: CodeScopeConfig) -> ProviderTTLState:
        p = self.providers.get(provider_key)
        if p is None:
            p = ProviderTTLState(
                provider_key=provider_key,
                mode="probing_up",
                current_interval_min=cfg.keepalive.initial_minutes,
            )
            self.providers[provider_key] = p
        return p

    def record_real_activity(
        self,
        workspace_path: str | Path,
        module_id: str,
        cfg: CodeScopeConfig,
        *,
        hit_rate: float = 0.0,
    ) -> None:
        """Record a real user/MCP ask_module event, waking both the expert and global scheduler."""
        now = self._now()
        ws_str = str(Path(workspace_path).expanduser().resolve())
        pkey = make_provider_key_for_config(cfg)
        ekey = make_expert_key(ws_str, module_id)
        with self._lock:
            self._load_state()
            self.global_last_real_ask_at = now
            self._ensure_provider_locked(pkey, cfg)
            self.experts[ekey] = TrackedExpertState(
                expert_key=ekey,
                workspace_path=ws_str,
                module_id=module_id,
                provider_key=pkey,
                last_real_ask_at=now,
                last_activity_at=now,
                refreshes_since_real_ask=0,
                paused_after_miss=False,
                last_hit_rate=float(hit_rate),
            )
            self._save_state_locked()

    def reset_provider(self, provider_key: str | None = None, cfg: CodeScopeConfig | None = None) -> None:
        """Reset learned TTL state for a specific provider or all providers."""
        with self._lock:
            self._load_state()
            if provider_key:
                self.providers.pop(provider_key, None)
                for exp in self.experts.values():
                    if exp.provider_key == provider_key:
                        exp.paused_after_miss = False
                        exp.refreshes_since_real_ask = 0
                if cfg is not None:
                    self._ensure_provider_locked(provider_key, cfg)
            else:
                self.providers.clear()
                for exp in self.experts.values():
                    exp.paused_after_miss = False
                    exp.refreshes_since_real_ask = 0
            self._save_state_locked()

    def remove_workspace(self, workspace_path: str | Path) -> int:
        """Remove all tracked experts belonging to `workspace_path` from keepalive_state.json."""
        target = _norm_ws(workspace_path)
        with self._lock:
            self._load_state()
            to_remove = [k for k, exp in self.experts.items() if _norm_ws(exp.workspace_path) == target]
            for k in to_remove:
                self.experts.pop(k, None)
            if to_remove:
                self._save_state_locked()
            return len(to_remove)

    def _is_global_sleeping_locked(self, now: float, cfg: CodeScopeConfig) -> bool:
        if self.global_last_real_ask_at <= 0:
            return True
        return (now - self.global_last_real_ask_at) >= cfg.keepalive.global_idle_sleep_minutes * 60.0

    def _load_running_workspaces(self) -> set[str]:
        return WorkspaceStateStore.list_status_keys_if_exists(self.data_dir, STATUS_RUNNING) or set()

    def _expert_sleep_reason_locked(
        self,
        exp: TrackedExpertState,
        now: float,
        cfg: CodeScopeConfig,
        *,
        running_workspaces: set[str] | None = None,
    ) -> str | None:
        if running_workspaces is not None and _norm_ws(exp.workspace_path) not in running_workspaces:
            return "workspace_stopped"
        if exp.paused_after_miss:
            return "paused_after_miss"
        if exp.refreshes_since_real_ask >= cfg.keepalive.max_refreshes_per_expert:
            return "max_refreshes"
        if (now - exp.last_real_ask_at) >= cfg.keepalive.expert_idle_sleep_minutes * 60.0:
            return "expert_idle_sleep"
        return None

    def select_next_probe_locked(self, now: float, cfg: CodeScopeConfig) -> TrackedExpertState | None:
        """Select at most one due expert to probe next under the adaptive TTL rules."""
        if not cfg.keepalive.enabled or not is_backend_configured(cfg):
            return None
        if self._is_global_sleeping_locked(now, cfg):
            return None

        pkey = make_provider_key_for_config(cfg)
        provider = self._ensure_provider_locked(pkey, cfg)
        if provider.mode == "disabled_low_ttl":
            return None

        running_ws = self._load_running_workspaces()
        active = [
            e
            for e in self.experts.values()
            if e.provider_key == pkey
            and self._expert_sleep_reason_locked(e, now, cfg, running_workspaces=running_ws) is None
        ]
        if not active:
            return None

        threshold_sec = provider.current_interval_min * 60.0

        if provider.mode == "probing_down":
            # Only probe the single most recently active/modified expert
            newest = max(active, key=lambda e: (e.last_real_ask_at, e.last_activity_at))
            idle_sec = now - newest.last_activity_at
            if idle_sec < threshold_sec:
                return None
            # If even the newest expert already passed a known failed upper bound (e.g. PC sleep), skip wasted probe
            if provider.failed_upper_min is not None and idle_sec >= provider.failed_upper_min * 60.0:
                newest.paused_after_miss = True
                self._save_state_locked()
                return None
            return newest

        # For `probing_up` and `locked`: pick one due expert (closest to threshold first to measure TTL accurately)
        due = [e for e in active if (now - e.last_activity_at) >= threshold_sec]
        if not due:
            return None
        due.sort(key=lambda e: (now - e.last_activity_at))
        return due[0]

    def apply_probe_outcome_locked(
        self,
        expert_key: str,
        *,
        ok: bool,
        cache_hit_rate: float,
        now: float,
        cfg: CodeScopeConfig,
        error_message: str = "",
    ) -> dict[str, Any]:
        """Update provider TTL state machine & expert pause flags after a probe finishes."""
        exp = self.experts.get(expert_key)
        if exp is None:
            return {"updated": False}
        provider = self._ensure_provider_locked(exp.provider_key, cfg)
        provider.last_probe_at = now
        provider.total_probes += 1

        if not ok:
            exp.last_activity_at = now
            exp.refreshes_since_real_ask += 1
            provider.last_probe_result = f"探测请求失败: {error_message[:100]}"
            self._save_state_locked()
            return {"updated": True, "ok": False, "mode": provider.mode}

        hit = cache_hit_rate >= cfg.keepalive.hit_threshold
        hit_pct = cache_hit_rate * 100.0
        old_min = provider.current_interval_min
        exp.last_activity_at = now
        exp.refreshes_since_real_ask += 1
        exp.last_hit_rate = cache_hit_rate
        if hit:
            provider.total_hits += 1

        if provider.mode == "probing_up":
            if hit:
                provider.last_confirmed_hit_min = old_min
                next_up = old_min + cfg.keepalive.step_up_minutes
                if next_up <= cfg.keepalive.max_minutes:
                    provider.current_interval_min = next_up
                    provider.last_probe_result = f"{old_min}m 命中 ({hit_pct:.1f}%) → 下次上探 {next_up}m"
                else:
                    provider.mode = "locked"
                    provider.last_probe_result = f"{old_min}m 命中 ({hit_pct:.1f}%) → 已达上限，锁定 {old_min}m"
            else:
                provider.failed_upper_min = old_min
                if provider.last_confirmed_hit_min is not None:
                    provider.mode = "locked"
                    provider.current_interval_min = provider.last_confirmed_hit_min
                    provider.last_probe_result = (
                        f"{old_min}m 失效 ({hit_pct:.1f}%) → 锁定上次命中周期 {provider.current_interval_min}m"
                    )
                else:
                    # Initial interval (e.g. 30m) missed: pause all other older experts immediately!
                    next_down = old_min - cfg.keepalive.step_down_minutes
                    running_ws = self._load_running_workspaces()
                    newest_other = None
                    other_active = [
                        e
                        for e in self.experts.values()
                        if e.provider_key == exp.provider_key
                        and e.expert_key != exp.expert_key
                        and _norm_ws(e.workspace_path) in running_ws
                    ]
                    if other_active:
                        newest_other = max(other_active, key=lambda e: e.last_real_ask_at)
                    for other in self.experts.values():
                        if other.provider_key != exp.provider_key:
                            continue
                        if other.expert_key == exp.expert_key:
                            other.paused_after_miss = True
                        elif (
                            newest_other is not None
                            and other.expert_key == newest_other.expert_key
                            and (now - other.last_activity_at) < max(1, next_down) * 60.0
                        ):
                            # Keep only the single newest still-fresh expert eligible for the 25m down-probe
                            other.paused_after_miss = False
                        else:
                            other.paused_after_miss = True

                    if next_down < cfg.keepalive.min_minutes:
                        provider.mode = "disabled_low_ttl"
                        provider.last_probe_result = (
                            f"{old_min}m 失效 ({hit_pct:.1f}%) 且低于下限 {cfg.keepalive.min_minutes}m → 自动停用保活"
                        )
                    else:
                        provider.mode = "probing_down"
                        provider.current_interval_min = next_down
                        provider.last_probe_result = (
                            f"{old_min}m 失效 ({hit_pct:.1f}%) → 暂停其余闲置专家，等待最新专家 {next_down}m 单点探测"
                        )

        elif provider.mode == "probing_down":
            if hit:
                provider.last_confirmed_hit_min = old_min
                provider.mode = "locked"
                provider.consecutive_locked_misses = 0
                provider.last_probe_result = f"{old_min}m 单点命中 ({hit_pct:.1f}%) → 锁定保活周期 {old_min}m"
            else:
                provider.failed_upper_min = min(provider.failed_upper_min or old_min, old_min)
                exp.paused_after_miss = True
                next_down = old_min - cfg.keepalive.step_down_minutes
                if next_down < cfg.keepalive.min_minutes:
                    provider.mode = "disabled_low_ttl"
                    provider.last_probe_result = (
                        f"{old_min}m 仍失效 ({hit_pct:.1f}%) → 低于下限 {cfg.keepalive.min_minutes}m，自动停用保活"
                    )
                else:
                    provider.current_interval_min = next_down
                    provider.last_probe_result = (
                        f"{old_min}m 仍失效 ({hit_pct:.1f}%) → 降至 {next_down}m，等待最新活跃专家探测"
                    )

        elif provider.mode == "locked":
            if hit:
                provider.consecutive_locked_misses = 0
                provider.last_probe_result = f"保活命中 ({hit_pct:.1f}%) · 周期 {old_min}m"
            else:
                provider.consecutive_locked_misses += 1
                exp.paused_after_miss = True
                if provider.consecutive_locked_misses >= 2:
                    next_down = old_min - cfg.keepalive.step_down_minutes
                    if next_down < cfg.keepalive.min_minutes:
                        provider.mode = "disabled_low_ttl"
                        provider.last_probe_result = f"锁定周期 {old_min}m 连续失效 → 自动停用保活"
                    else:
                        provider.mode = "probing_down"
                        provider.failed_upper_min = old_min
                        provider.current_interval_min = next_down
                        provider.last_probe_result = f"锁定周期 {old_min}m 连续失效 → 退回 {next_down}m 重新探测"
                else:
                    provider.last_probe_result = f"保活未命中 ({hit_pct:.1f}%) · 观察中 (1/2)"

        self._save_state_locked()
        return {
            "updated": True,
            "ok": True,
            "hit": hit,
            "cache_hit_rate": cache_hit_rate,
            "mode": provider.mode,
            "current_interval_min": provider.current_interval_min,
            "result": provider.last_probe_result,
        }

    async def _default_probe(
        self,
        workspace_path: str,
        module_id: str,
        cfg: CodeScopeConfig,
        telemetry: TelemetryStore,
    ) -> ExpertAnswer:
        ws_dir = Path(workspace_path).expanduser().resolve()
        if not ws_dir.is_dir():
            return ExpertAnswer(module_id=module_id, ok=False, text="", error_message=f"Workspace missing: {ws_dir}")
        ws_cfg = load_config(data_dir=self.data_dir, workspace_path=ws_dir, apply_env=True)
        plan, scan, _ = ensure_shard_plan(
            ws_dir,
            ws_cfg.sharding,
            data_dir=self.data_dir,
            refresh=False,
            ignore_globs=ws_cfg.scanner.ignore_globs,
        )
        plan, snapshot, _, _ = prepare_workspace_context(
            ws_dir,
            plan,
            scan,
            ws_cfg,
            data_dir=self.data_dir,
            module_ids=[module_id],
            allow_auto_rebase=False,
        )
        dirty = None if snapshot is not None else get_git_dirty_files(ws_dir)
        return await probe_module_cache_async(
            plan=plan,
            scan=scan,
            module_id=module_id,
            config=ws_cfg,
            telemetry=telemetry,
            dirty_files=dirty,
            snapshot=snapshot,
            data_dir=self.data_dir,
        )

    async def run_tick_async(self, *, cfg: CodeScopeConfig | None = None) -> dict[str, Any]:
        """Evaluate scheduler once; if a probe is due, execute it and advance the state machine."""
        active_cfg = cfg or load_config(data_dir=self.data_dir, apply_env=True)
        now = self._now()
        with self._lock:
            self._load_state()
            due = self.select_next_probe_locked(now, active_cfg)
        if due is None:
            return {"probed": False}

        telemetry = TelemetryStore(data_dir=self.data_dir)
        try:
            ans = await self._probe_fn(due.workspace_path, due.module_id, active_cfg, telemetry)
        except Exception as exc:
            ans = ExpertAnswer(module_id=due.module_id, ok=False, text="", error_message=str(exc))

        with self._lock:
            self._load_state()
            outcome = self.apply_probe_outcome_locked(
                due.expert_key,
                ok=ans.ok,
                cache_hit_rate=ans.cache_hit_rate,
                now=self._now(),
                cfg=active_cfg,
                error_message=ans.error_message,
            )
        return {
            "probed": True,
            "workspace_path": due.workspace_path,
            "module_id": due.module_id,
            **outcome,
        }

    def get_snapshot(self, cfg: CodeScopeConfig | None = None) -> dict[str, Any]:
        """Return dashboard-friendly snapshot of adaptive TTL states & tracked experts."""
        active_cfg = cfg or load_config(data_dir=self.data_dir, apply_env=True)
        now = self._now()
        pkey = make_provider_key_for_config(active_cfg)
        with self._lock:
            self._load_state()
            provider = self.providers.get(pkey) or ProviderTTLState(
                provider_key=pkey,
                mode="probing_up",
                current_interval_min=active_cfg.keepalive.initial_minutes,
            )
            global_sleeping = self._is_global_sleeping_locked(now, active_cfg)
            global_idle_min = (
                round((now - self.global_last_real_ask_at) / 60.0, 1)
                if self.global_last_real_ask_at > 0
                else None
            )

            running_ws = self._load_running_workspaces()
            experts_out: list[dict[str, Any]] = []
            for e in sorted(self.experts.values(), key=lambda x: -x.last_real_ask_at):
                sleep_reason = self._expert_sleep_reason_locked(e, now, active_cfg, running_workspaces=running_ws)
                if global_sleeping and sleep_reason is None:
                    sleep_reason = "global_sleep"
                idle_min = max(0.0, round((now - e.last_activity_at) / 60.0, 1))
                next_due_in = (
                    max(0.0, round(provider.current_interval_min - idle_min, 1))
                    if sleep_reason is None and e.provider_key == pkey and provider.mode != "disabled_low_ttl"
                    else None
                )
                experts_out.append(
                    {
                        "workspace_path": e.workspace_path,
                        "module_id": e.module_id,
                        "provider_key": e.provider_key,
                        "idle_min": idle_min,
                        "refreshes_since_real_ask": e.refreshes_since_real_ask,
                        "max_refreshes": active_cfg.keepalive.max_refreshes_per_expert,
                        "last_hit_rate": e.last_hit_rate,
                        "sleep_reason": sleep_reason,
                        "next_due_in_min": next_due_in,
                        "last_real_ask_iso": datetime.fromtimestamp(e.last_real_ask_at, timezone.utc).isoformat()
                        if e.last_real_ask_at > 0
                        else "",
                    }
                )

            return {
                "enabled": active_cfg.keepalive.enabled,
                "active_provider_key": pkey,
                "active_provider": asdict(provider),
                "all_providers": [asdict(p) for p in self.providers.values()],
                "global_sleeping": global_sleeping,
                "global_idle_min": global_idle_min,
                "global_idle_sleep_minutes": active_cfg.keepalive.global_idle_sleep_minutes,
                "experts": experts_out,
            }

    def start_background(self, *, poll_interval_seconds: float = 30.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(poll_interval_seconds):
                try:
                    asyncio.run(self.run_tick_async())
                except Exception as exc:
                    logger.debug("keepalive tick error: %s", exc)

        self._thread = threading.Thread(target=_loop, name="codescope-keepalive", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
