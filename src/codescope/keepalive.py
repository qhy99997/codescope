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
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from codescope import get_data_dir
from codescope.config import CodeScopeConfig, load_config
from codescope.llm_client import ExpertAnswer, is_backend_configured, probe_module_cache_async
from codescope.prompt_builder import get_git_dirty_files
from codescope.scanner import scan_workspace
from codescope.sharder import load_shard_plan
from codescope.snapshot import load_baseline_snapshot, prepare_workspace_context, snapshot_known_files
from codescope.telemetry import TelemetryStore
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore, normalize_workspace_key

logger = logging.getLogger("codescope.keepalive")

ProbeFn = Callable[[str, str, CodeScopeConfig, TelemetryStore], Awaitable[ExpertAnswer]]

_norm_ws = normalize_workspace_key

_DEFAULT_PROBE_LEASE_SECONDS = 120.0

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS keepalive_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS keepalive_providers (
    provider_key TEXT PRIMARY KEY,
    mode TEXT NOT NULL DEFAULT 'probing_up',
    current_interval_min INTEGER NOT NULL DEFAULT 30,
    last_confirmed_hit_min INTEGER,
    failed_upper_min INTEGER,
    consecutive_locked_misses INTEGER NOT NULL DEFAULT 0,
    last_probe_at REAL NOT NULL DEFAULT 0.0,
    last_probe_result TEXT NOT NULL DEFAULT '等待首次闲置探测',
    total_probes INTEGER NOT NULL DEFAULT 0,
    total_hits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS keepalive_experts (
    expert_key TEXT PRIMARY KEY,
    workspace_path TEXT NOT NULL,
    module_id TEXT NOT NULL,
    provider_key TEXT NOT NULL,
    last_real_ask_at REAL NOT NULL DEFAULT 0.0,
    last_activity_at REAL NOT NULL DEFAULT 0.0,
    refreshes_since_real_ask INTEGER NOT NULL DEFAULT 0,
    paused_after_miss INTEGER NOT NULL DEFAULT 0,
    last_hit_rate REAL NOT NULL DEFAULT 0.0,
    probe_in_flight_until REAL NOT NULL DEFAULT 0.0
);
"""

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED: set[str] = set()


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
    probe_in_flight_until: float = 0.0


def _is_stale_idle(idle_sec: float, threshold_sec: float, provider: ProviderTTLState) -> bool:
    """Return True if an expert is obviously stale (e.g. after PC sleep) and would waste a cold-miss probe."""
    if idle_sec >= max(threshold_sec * 1.5, threshold_sec + 300.0):
        return True
    if provider.failed_upper_min is not None and idle_sec >= provider.failed_upper_min * 60.0:
        return True
    return False


class KeepAliveManager:
    """Cross-process SQLite WAL adaptive cache TTL discovery & keep-alive manager."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        now_fn: Callable[[], float] | None = None,
        probe_fn: ProbeFn | None = None,
    ) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.db_path = self.data_dir / "keepalive.db"
        self.state_path = self.data_dir / "keepalive_state.json"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._now = now_fn or time.time
        self._probe_fn = probe_fn or self._default_probe
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.global_last_real_ask_at: float = 0.0
        self.providers: dict[str, ProviderTTLState] = {}
        self.experts: dict[str, TrackedExpertState] = {}
        self._init_db()
        with self._lock:
            self._load_state_locked()

    def _init_db(self) -> None:
        db_key = os.path.normcase(str(self.db_path.resolve()))
        if db_key in _DB_INITIALIZED and self.db_path.is_file():
            return
        with _DB_INIT_LOCK:
            if db_key in _DB_INITIALIZED and self.db_path.is_file():
                return
            self.data_dir.mkdir(parents=True, exist_ok=True)
            for attempt in range(6):
                conn: sqlite3.Connection | None = None
                try:
                    conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA busy_timeout=10000;")
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.executescript(_SCHEMA_SQL)
                    existing = {
                        str(r["name"])
                        for r in conn.execute("PRAGMA table_info(keepalive_experts)").fetchall()
                    }
                    if "probe_in_flight_until" not in existing:
                        try:
                            conn.execute(
                                "ALTER TABLE keepalive_experts "
                                "ADD COLUMN probe_in_flight_until REAL NOT NULL DEFAULT 0.0"
                            )
                        except sqlite3.OperationalError as exc:
                            if "duplicate column name" not in str(exc).lower():
                                raise
                    self._migrate_legacy_json_if_needed(conn)
                    _DB_INITIALIZED.add(db_key)
                    return
                except sqlite3.OperationalError as exc:
                    if attempt >= 5 or ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()):
                        raise
                    time.sleep(0.05 * (attempt + 1))
                finally:
                    if conn is not None:
                        conn.close()

    def _migrate_legacy_json_if_needed(self, conn: sqlite3.Connection) -> None:
        """Import legacy keepalive_state.json once when initializing an empty keepalive.db."""
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Skipping legacy keepalive_state.json migration: %s", exc)
            return
        if not isinstance(raw, dict):
            return

        try:
            global_ts = float(raw.get("global_last_real_ask_at", 0.0) or 0.0)
            raw_providers = raw.get("providers")
            if raw_providers is not None and not isinstance(raw_providers, dict):
                raise TypeError(f"Expected dict for legacy providers, got {type(raw_providers).__name__}")
            raw_experts = raw.get("experts")
            if raw_experts is not None and not isinstance(raw_experts, dict):
                raise TypeError(f"Expected dict for legacy experts, got {type(raw_experts).__name__}")

            migrated_providers: list[ProviderTTLState] = []
            for k, v in (raw_providers or {}).items():
                if not isinstance(v, dict):
                    continue
                migrated_providers.append(
                    ProviderTTLState(
                        provider_key=str(v.get("provider_key") or k),
                        mode=str(v.get("mode") or "probing_up"),
                        current_interval_min=int(v.get("current_interval_min", 30)),
                        last_confirmed_hit_min=(
                            int(v["last_confirmed_hit_min"])
                            if v.get("last_confirmed_hit_min") is not None
                            else None
                        ),
                        failed_upper_min=(
                            int(v["failed_upper_min"]) if v.get("failed_upper_min") is not None else None
                        ),
                        consecutive_locked_misses=int(v.get("consecutive_locked_misses", 0) or 0),
                        last_probe_at=float(v.get("last_probe_at", 0.0) or 0.0),
                        last_probe_result=str(v.get("last_probe_result") or "等待首次闲置探测"),
                        total_probes=int(v.get("total_probes", 0) or 0),
                        total_hits=int(v.get("total_hits", 0) or 0),
                    )
                )
            migrated_experts: list[TrackedExpertState] = []
            for k, v in (raw_experts or {}).items():
                if not isinstance(v, dict):
                    continue
                if not v.get("workspace_path") or not v.get("module_id") or not v.get("provider_key"):
                    continue
                migrated_experts.append(
                    TrackedExpertState(
                        expert_key=str(v.get("expert_key") or k),
                        workspace_path=str(v["workspace_path"]),
                        module_id=str(v["module_id"]),
                        provider_key=str(v["provider_key"]),
                        last_real_ask_at=float(v.get("last_real_ask_at", 0.0) or 0.0),
                        last_activity_at=float(v.get("last_activity_at", 0.0) or 0.0),
                        refreshes_since_real_ask=int(v.get("refreshes_since_real_ask", 0) or 0),
                        paused_after_miss=bool(v.get("paused_after_miss", False)),
                        last_hit_rate=float(v.get("last_hit_rate", 0.0) or 0.0),
                        probe_in_flight_until=float(v.get("probe_in_flight_until", 0.0) or 0.0),
                    )
                )
        except (TypeError, ValueError) as exc:
            logger.debug("Skipping malformed legacy keepalive_state.json: %s", exc)
            return

        conn.execute("BEGIN IMMEDIATE;")
        try:
            meta_count = int(conn.execute("SELECT COUNT(*) FROM keepalive_meta").fetchone()[0])
            prov_count = int(conn.execute("SELECT COUNT(*) FROM keepalive_providers").fetchone()[0])
            exp_count = int(conn.execute("SELECT COUNT(*) FROM keepalive_experts").fetchone()[0])
            if meta_count > 0 or prov_count > 0 or exp_count > 0:
                conn.execute("COMMIT;")
                return
            conn.execute(
                "INSERT OR REPLACE INTO keepalive_meta (key, value) VALUES ('global_last_real_ask_at', ?)",
                (repr(global_ts),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO keepalive_meta (key, value) VALUES ('legacy_migrated', '1')"
            )
            for p in migrated_providers:
                self._upsert_provider_conn(conn, p)
            for e in migrated_experts:
                self._upsert_expert_conn(conn, e)
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    @contextmanager
    def _session(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        self._init_db()
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=10000;")
            begin_sql = "BEGIN IMMEDIATE;" if immediate else "BEGIN;"
            for attempt in range(6):
                try:
                    conn.execute(begin_sql)
                    break
                except sqlite3.OperationalError as exc:
                    if attempt >= 5 or ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()):
                        raise
                    time.sleep(0.05 * (attempt + 1))
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
        finally:
            conn.close()

    @staticmethod
    def _upsert_provider_conn(conn: sqlite3.Connection, p: ProviderTTLState) -> None:
        conn.execute(
            """
            INSERT INTO keepalive_providers (
                provider_key, mode, current_interval_min, last_confirmed_hit_min,
                failed_upper_min, consecutive_locked_misses, last_probe_at,
                last_probe_result, total_probes, total_hits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider_key) DO UPDATE SET
                mode = excluded.mode,
                current_interval_min = excluded.current_interval_min,
                last_confirmed_hit_min = excluded.last_confirmed_hit_min,
                failed_upper_min = excluded.failed_upper_min,
                consecutive_locked_misses = excluded.consecutive_locked_misses,
                last_probe_at = excluded.last_probe_at,
                last_probe_result = excluded.last_probe_result,
                total_probes = excluded.total_probes,
                total_hits = excluded.total_hits
            """,
            (
                p.provider_key,
                p.mode,
                int(p.current_interval_min),
                p.last_confirmed_hit_min,
                p.failed_upper_min,
                int(p.consecutive_locked_misses),
                float(p.last_probe_at),
                p.last_probe_result,
                int(p.total_probes),
                int(p.total_hits),
            ),
        )

    @staticmethod
    def _insert_provider_if_missing_conn(conn: sqlite3.Connection, p: ProviderTTLState) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO keepalive_providers (
                provider_key, mode, current_interval_min, last_confirmed_hit_min,
                failed_upper_min, consecutive_locked_misses, last_probe_at,
                last_probe_result, total_probes, total_hits
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p.provider_key,
                p.mode,
                int(p.current_interval_min),
                p.last_confirmed_hit_min,
                p.failed_upper_min,
                int(p.consecutive_locked_misses),
                float(p.last_probe_at),
                p.last_probe_result,
                int(p.total_probes),
                int(p.total_hits),
            ),
        )

    @staticmethod
    def _upsert_expert_conn(conn: sqlite3.Connection, e: TrackedExpertState) -> None:
        conn.execute(
            """
            INSERT INTO keepalive_experts (
                expert_key, workspace_path, module_id, provider_key,
                last_real_ask_at, last_activity_at, refreshes_since_real_ask,
                paused_after_miss, last_hit_rate, probe_in_flight_until
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(expert_key) DO UPDATE SET
                workspace_path = excluded.workspace_path,
                module_id = excluded.module_id,
                provider_key = excluded.provider_key,
                last_real_ask_at = excluded.last_real_ask_at,
                last_activity_at = excluded.last_activity_at,
                refreshes_since_real_ask = excluded.refreshes_since_real_ask,
                paused_after_miss = excluded.paused_after_miss,
                last_hit_rate = excluded.last_hit_rate,
                probe_in_flight_until = excluded.probe_in_flight_until
            """,
            (
                e.expert_key,
                e.workspace_path,
                e.module_id,
                e.provider_key,
                float(e.last_real_ask_at),
                float(e.last_activity_at),
                int(e.refreshes_since_real_ask),
                1 if e.paused_after_miss else 0,
                float(e.last_hit_rate),
                float(e.probe_in_flight_until),
            ),
        )

    def _load_state_from_conn_locked(self, conn: sqlite3.Connection) -> None:
        """Load complete state from SQLite into in-memory mirror; raises on DB error without wiping state."""
        meta_row = conn.execute(
            "SELECT value FROM keepalive_meta WHERE key = 'global_last_real_ask_at'"
        ).fetchone()
        new_global = float(meta_row["value"]) if meta_row is not None and meta_row["value"] else 0.0

        prov_rows = conn.execute(
            """
            SELECT provider_key, mode, current_interval_min, last_confirmed_hit_min,
                   failed_upper_min, consecutive_locked_misses, last_probe_at,
                   last_probe_result, total_probes, total_hits
            FROM keepalive_providers
            """
        ).fetchall()
        new_providers: dict[str, ProviderTTLState] = {}
        for r in prov_rows:
            p = ProviderTTLState(
                provider_key=str(r["provider_key"]),
                mode=str(r["mode"] or "probing_up"),
                current_interval_min=int(r["current_interval_min"]),
                last_confirmed_hit_min=(
                    int(r["last_confirmed_hit_min"]) if r["last_confirmed_hit_min"] is not None else None
                ),
                failed_upper_min=(int(r["failed_upper_min"]) if r["failed_upper_min"] is not None else None),
                consecutive_locked_misses=int(r["consecutive_locked_misses"] or 0),
                last_probe_at=float(r["last_probe_at"] or 0.0),
                last_probe_result=str(r["last_probe_result"] or "等待首次闲置探测"),
                total_probes=int(r["total_probes"] or 0),
                total_hits=int(r["total_hits"] or 0),
            )
            new_providers[p.provider_key] = p

        exp_rows = conn.execute(
            """
            SELECT expert_key, workspace_path, module_id, provider_key,
                   last_real_ask_at, last_activity_at, refreshes_since_real_ask,
                   paused_after_miss, last_hit_rate, probe_in_flight_until
            FROM keepalive_experts
            """
        ).fetchall()
        new_experts: dict[str, TrackedExpertState] = {}
        for r in exp_rows:
            e = TrackedExpertState(
                expert_key=str(r["expert_key"]),
                workspace_path=str(r["workspace_path"]),
                module_id=str(r["module_id"]),
                provider_key=str(r["provider_key"]),
                last_real_ask_at=float(r["last_real_ask_at"] or 0.0),
                last_activity_at=float(r["last_activity_at"] or 0.0),
                refreshes_since_real_ask=int(r["refreshes_since_real_ask"] or 0),
                paused_after_miss=bool(r["paused_after_miss"]),
                last_hit_rate=float(r["last_hit_rate"] or 0.0),
                probe_in_flight_until=float(r["probe_in_flight_until"] or 0.0),
            )
            new_experts[e.expert_key] = e

        self.global_last_real_ask_at = new_global
        self.providers = new_providers
        self.experts = new_experts

    def _load_state_locked(self) -> None:
        with self._session(immediate=False) as conn:
            self._load_state_from_conn_locked(conn)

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
        default_provider = ProviderTTLState(
            provider_key=pkey,
            mode="probing_up",
            current_interval_min=cfg.keepalive.initial_minutes,
        )
        expert = TrackedExpertState(
            expert_key=ekey,
            workspace_path=ws_str,
            module_id=module_id,
            provider_key=pkey,
            last_real_ask_at=now,
            last_activity_at=now,
            refreshes_since_real_ask=0,
            paused_after_miss=False,
            last_hit_rate=float(hit_rate),
            probe_in_flight_until=0.0,
        )
        with self._lock:
            with self._session(immediate=True) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO keepalive_meta (key, value) VALUES ('global_last_real_ask_at', ?)",
                    (repr(float(now)),),
                )
                self._insert_provider_if_missing_conn(conn, default_provider)
                self._upsert_expert_conn(conn, expert)
                self._load_state_from_conn_locked(conn)

    def reset_provider(self, provider_key: str | None = None, cfg: CodeScopeConfig | None = None) -> None:
        """Reset learned TTL state for a specific provider or all providers."""
        with self._lock:
            with self._session(immediate=True) as conn:
                if provider_key:
                    conn.execute("DELETE FROM keepalive_providers WHERE provider_key = ?", (provider_key,))
                    conn.execute(
                        """
                        UPDATE keepalive_experts
                        SET paused_after_miss = 0, refreshes_since_real_ask = 0, probe_in_flight_until = 0.0
                        WHERE provider_key = ?
                        """,
                        (provider_key,),
                    )
                    if cfg is not None:
                        self._upsert_provider_conn(
                            conn,
                            ProviderTTLState(
                                provider_key=provider_key,
                                mode="probing_up",
                                current_interval_min=cfg.keepalive.initial_minutes,
                            ),
                        )
                else:
                    conn.execute("DELETE FROM keepalive_providers")
                    conn.execute(
                        "UPDATE keepalive_experts SET paused_after_miss = 0, refreshes_since_real_ask = 0, probe_in_flight_until = 0.0"
                    )
                self._load_state_from_conn_locked(conn)

    def remove_workspace(self, workspace_path: str | Path) -> int:
        """Remove all tracked experts belonging to `workspace_path` from keepalive.db."""
        target = _norm_ws(workspace_path)
        with self._lock:
            with self._session(immediate=True) as conn:
                rows = conn.execute("SELECT expert_key, workspace_path FROM keepalive_experts").fetchall()
                to_remove = [str(r["expert_key"]) for r in rows if _norm_ws(str(r["workspace_path"])) == target]
                for k in to_remove:
                    conn.execute("DELETE FROM keepalive_experts WHERE expert_key = ?", (k,))
                self._load_state_from_conn_locked(conn)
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

    def _select_next_probe_with_conn_locked(
        self,
        conn: sqlite3.Connection,
        now: float,
        cfg: CodeScopeConfig,
    ) -> TrackedExpertState | None:
        self._load_state_from_conn_locked(conn)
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
            if newest.probe_in_flight_until > now:
                return None
            idle_sec = now - newest.last_activity_at
            if idle_sec < threshold_sec:
                return None
            # If even the newest expert already passed a known failed upper bound or PC sleep gap, skip wasted probe
            if _is_stale_idle(idle_sec, threshold_sec, provider):
                newest.paused_after_miss = True
                conn.execute(
                    "UPDATE keepalive_experts SET paused_after_miss = 1 WHERE expert_key = ?",
                    (newest.expert_key,),
                )
                return None
            return newest

        # For `probing_up` and `locked`: pick one due expert (closest to threshold first to measure TTL accurately)
        due = [
            e
            for e in active
            if e.probe_in_flight_until <= now and (now - e.last_activity_at) >= threshold_sec
        ]
        if not due:
            return None
        due.sort(key=lambda e: (now - e.last_activity_at))
        for candidate in due:
            idle_sec = now - candidate.last_activity_at
            if _is_stale_idle(idle_sec, threshold_sec, provider):
                candidate.paused_after_miss = True
                conn.execute(
                    "UPDATE keepalive_experts SET paused_after_miss = 1 WHERE expert_key = ?",
                    (candidate.expert_key,),
                )
                continue
            return candidate
        return None

    def select_next_probe_locked(self, now: float, cfg: CodeScopeConfig) -> TrackedExpertState | None:
        """Select at most one due expert to probe next under the adaptive TTL rules."""
        with self._session(immediate=True) as conn:
            return self._select_next_probe_with_conn_locked(conn, now, cfg)

    def _clear_probe_lease_locked(
        self,
        expert_key: str,
        *,
        expected_lease_until: float | None = None,
    ) -> None:
        with self._session(immediate=True) as conn:
            if expected_lease_until is not None:
                conn.execute(
                    """
                    UPDATE keepalive_experts
                    SET probe_in_flight_until = 0.0
                    WHERE expert_key = ? AND probe_in_flight_until = ?
                    """,
                    (expert_key, float(expected_lease_until)),
                )
            else:
                conn.execute(
                    "UPDATE keepalive_experts SET probe_in_flight_until = 0.0 WHERE expert_key = ?",
                    (expert_key,),
                )
            self._load_state_from_conn_locked(conn)

    def apply_probe_outcome_locked(
        self,
        expert_key: str,
        *,
        ok: bool,
        cache_hit_rate: float,
        now: float,
        cfg: CodeScopeConfig,
        error_message: str = "",
        skipped_reason: str = "",
    ) -> dict[str, Any]:
        """Update provider TTL state machine & expert pause flags after a probe finishes."""
        with self._session(immediate=True) as conn:
            self._load_state_from_conn_locked(conn)
            exp = self.experts.get(expert_key)
            if exp is None:
                return {"updated": False}
            provider = self._ensure_provider_locked(exp.provider_key, cfg)
            exp.probe_in_flight_until = 0.0
            modified_experts: dict[str, TrackedExpertState] = {exp.expert_key: exp}

            reason_clean = (skipped_reason or "").strip()
            if not ok and reason_clean:
                if reason_clean == "workspace_stopped":
                    self._upsert_expert_conn(conn, exp)
                    self._load_state_from_conn_locked(conn)
                    return {
                        "updated": True,
                        "ok": False,
                        "skipped": True,
                        "skipped_reason": reason_clean,
                        "mode": provider.mode,
                    }

                exp.paused_after_miss = True
                skip_notes = {
                    "no_matching_anchor": "基线或锚点已变更，已暂停旧锚点保活（等待下次真实提问）",
                    "no_matching_session": "基线或会话已变更，已暂停旧会话保活（等待下次真实提问）",
                    "session_rotation_pending": "会话已达轮次上限待轮换，已暂停保活（等待下次真实提问）",
                    "shards_missing": "分片基线已移除，已暂停该专家保活",
                    "workspace_missing": "工作区目录不存在，已暂停该专家保活",
                }
                provider.last_probe_result = skip_notes.get(
                    reason_clean,
                    f"已跳过保活探测 ({reason_clean})，暂停等待下次真实提问",
                )
                self._upsert_provider_conn(conn, provider)
                self._upsert_expert_conn(conn, exp)
                self._load_state_from_conn_locked(conn)
                return {
                    "updated": True,
                    "ok": False,
                    "skipped": True,
                    "skipped_reason": reason_clean,
                    "mode": provider.mode,
                    "result": provider.last_probe_result,
                }

            provider.last_probe_at = now
            provider.total_probes += 1

            if not ok:
                exp.last_activity_at = now
                exp.refreshes_since_real_ask += 1
                provider.last_probe_result = f"探测请求失败: {error_message[:100]}"
                self._upsert_provider_conn(conn, provider)
                self._upsert_expert_conn(conn, exp)
                self._load_state_from_conn_locked(conn)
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
                            modified_experts[other.expert_key] = other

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

            self._upsert_provider_conn(conn, provider)
            for mod_exp in modified_experts.values():
                self._upsert_expert_conn(conn, mod_exp)
            self._load_state_from_conn_locked(conn)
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
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message=f"Workspace missing: {ws_dir}",
                probe_skipped_reason="workspace_missing",
            )
        if WorkspaceStateStore.is_stopped_if_tracked(self.data_dir, ws_dir):
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message="Workspace stopped; probe aborted.",
                probe_skipped_reason="workspace_stopped",
            )
        plan = load_shard_plan(ws_dir, data_dir=self.data_dir)
        if plan is None:
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message="Workspace shards missing",
                probe_skipped_reason="shards_missing",
            )
        ws_cfg = load_config(data_dir=self.data_dir, workspace_path=ws_dir, apply_env=True)
        existing_snap = load_baseline_snapshot(ws_dir, data_dir=self.data_dir)
        scan = scan_workspace(
            ws_dir,
            ignore_globs=ws_cfg.scanner.ignore_globs,
            known_files=snapshot_known_files(existing_snap),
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
        if WorkspaceStateStore.is_stopped_if_tracked(self.data_dir, ws_dir):
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message="Workspace stopped; probe aborted.",
                probe_skipped_reason="workspace_stopped",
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
        """Evaluate scheduler once; atomically lease and probe at most one due expert."""
        active_cfg = cfg or load_config(data_dir=self.data_dir, apply_env=True)
        now = self._now()
        due: TrackedExpertState | None = None
        claimed_lease_until: float | None = None
        with self._lock:
            with self._session(immediate=True) as conn:
                candidate = self._select_next_probe_with_conn_locked(conn, now, active_cfg)
                if candidate is not None:
                    lease_until = now + _DEFAULT_PROBE_LEASE_SECONDS
                    cur = conn.execute(
                        """
                        UPDATE keepalive_experts
                        SET probe_in_flight_until = ?
                        WHERE expert_key = ? AND probe_in_flight_until <= ?
                        """,
                        (lease_until, candidate.expert_key, now),
                    )
                    if cur.rowcount == 1:
                        candidate.probe_in_flight_until = lease_until
                        claimed_lease_until = lease_until
                        due = candidate
                    self._load_state_from_conn_locked(conn)
        if due is None:
            return {"probed": False}

        outcome_applied = False
        try:
            telemetry = TelemetryStore(data_dir=self.data_dir)
            try:
                ans = await self._probe_fn(due.workspace_path, due.module_id, active_cfg, telemetry)
            except Exception as exc:
                ans = ExpertAnswer(module_id=due.module_id, ok=False, text="", error_message=str(exc))

            with self._lock:
                outcome = self.apply_probe_outcome_locked(
                    due.expert_key,
                    ok=ans.ok,
                    cache_hit_rate=ans.cache_hit_rate,
                    now=self._now(),
                    cfg=active_cfg,
                    error_message=ans.error_message,
                    skipped_reason=ans.probe_skipped_reason,
                )
                outcome_applied = True
            return {
                "probed": True,
                "workspace_path": due.workspace_path,
                "module_id": due.module_id,
                **outcome,
            }
        finally:
            if not outcome_applied:
                try:
                    with self._lock:
                        self._clear_probe_lease_locked(
                            due.expert_key,
                            expected_lease_until=claimed_lease_until,
                        )
                except Exception as exc:
                    logger.debug("Failed to clear keepalive probe lease for %s: %s", due.expert_key, exc)

    def get_snapshot(self, cfg: CodeScopeConfig | None = None) -> dict[str, Any]:
        """Return dashboard-friendly snapshot of adaptive TTL states & tracked experts."""
        active_cfg = cfg or load_config(data_dir=self.data_dir, apply_env=True)
        now = self._now()
        pkey = make_provider_key_for_config(active_cfg)
        with self._lock:
            self._load_state_locked()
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
