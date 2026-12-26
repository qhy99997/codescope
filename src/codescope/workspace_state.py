"""Cross-process ACID SQLite WAL store for per-workspace expert runtime state (running | stopped)."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from codescope import get_data_dir

logger = logging.getLogger("codescope.workspace_state")

STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
_VALID_STATUSES: frozenset[str] = frozenset({STATUS_RUNNING, STATUS_STOPPED})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspace_runtime (
    workspace_key TEXT PRIMARY KEY,
    workspace_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'stopped',
    updated_at TEXT NOT NULL
);
"""

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED: set[str] = set()


def normalize_workspace_key(workspace_path: str | Path) -> str:
    return os.path.normcase(str(Path(workspace_path).expanduser().resolve())).replace("\\", "/").rstrip("/")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WorkspaceRuntimeState:
    workspace_key: str
    workspace_path: str
    status: str = STATUS_STOPPED
    updated_at: str = ""


class WorkspaceStateStore:
    """Multi-process safe SQLite WAL repository tracking whether each repo's experts are running or stopped."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.db_path = self.data_dir / "workspace_runtime.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=10000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        db_key = os.path.normcase(str(self.db_path.resolve()))
        if db_key in _DB_INITIALIZED and self.db_path.is_file():
            return
        with _DB_INIT_LOCK:
            if db_key in _DB_INITIALIZED and self.db_path.is_file():
                return
            for attempt in range(6):
                try:
                    with self._session() as conn:
                        conn.execute("PRAGMA journal_mode=WAL;")
                        conn.execute("PRAGMA synchronous=NORMAL;")
                        conn.executescript(_SCHEMA_SQL)
                    _DB_INITIALIZED.add(db_key)
                    return
                except sqlite3.OperationalError as exc:
                    if attempt >= 5 or ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()):
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def get(self, workspace_path: str | Path) -> WorkspaceRuntimeState | None:
        wkey = normalize_workspace_key(workspace_path)
        try:
            with self._session() as conn:
                row = conn.execute(
                    "SELECT workspace_key, workspace_path, status, updated_at FROM workspace_runtime WHERE workspace_key = ?",
                    (wkey,),
                ).fetchone()
        except sqlite3.Error as exc:
            logger.debug("Failed to query workspace_runtime.db: %s", exc)
            return None
        if row is None:
            return None
        status = str(row["status"] or STATUS_STOPPED).strip().lower()
        if status not in _VALID_STATUSES:
            status = STATUS_STOPPED
        return WorkspaceRuntimeState(
            workspace_key=str(row["workspace_key"]),
            workspace_path=str(row["workspace_path"]),
            status=status,
            updated_at=str(row["updated_at"] or ""),
        )

    def get_status(self, workspace_path: str | Path) -> str:
        rec = self.get(workspace_path)
        return rec.status if rec is not None else STATUS_STOPPED

    def is_running(self, workspace_path: str | Path) -> bool:
        return self.get_status(workspace_path) == STATUS_RUNNING

    @classmethod
    def list_status_keys_if_exists(cls, data_dir: str | Path, status: str) -> set[str] | None:
        """Read-only lookup of normalized workspace keys matching `status`; returns None if DB does not exist or on transient DB error."""
        resolved_dir = get_data_dir(data_dir)
        if not (resolved_dir / "workspace_runtime.db").is_file():
            return None
        norm_status = str(status or "").strip().lower()
        try:
            states = cls(data_dir=resolved_dir)._list_all_strict()
        except sqlite3.Error as exc:
            logger.warning("Transient workspace_runtime.db error while listing %s workspaces: %s", norm_status, exc)
            return None
        return {k for k, rec in states.items() if rec.status == norm_status}

    @classmethod
    def is_stopped_if_tracked(cls, data_dir: str | Path, workspace_path: str | Path) -> bool:
        """Return True iff `workspace_runtime.db` exists and `workspace_path` is not currently `running`."""
        running = cls.list_status_keys_if_exists(data_dir, STATUS_RUNNING)
        if running is None:
            return False
        return normalize_workspace_key(workspace_path) not in running

    def ensure_default_stopped(self, workspace_path: str | Path) -> str:
        """Record status='stopped' if no entry exists yet; preserve existing status (e.g. 'running' on refresh)."""
        resolved = str(Path(workspace_path).expanduser().resolve())
        wkey = normalize_workspace_key(resolved)
        now_iso = _utc_now_iso()
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO workspace_runtime (workspace_key, workspace_path, status, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(workspace_key) DO NOTHING
                """,
                (wkey, resolved, STATUS_STOPPED, now_iso),
            )
            row = conn.execute(
                "SELECT status FROM workspace_runtime WHERE workspace_key = ?",
                (wkey,),
            ).fetchone()
        status = str(row["status"]) if row is not None else STATUS_STOPPED
        return status if status in _VALID_STATUSES else STATUS_STOPPED

    def set_status(self, workspace_path: str | Path, status: str) -> WorkspaceRuntimeState:
        norm_status = str(status or "").strip().lower()
        if norm_status not in _VALID_STATUSES:
            raise ValueError(f"Invalid workspace status {status!r}; expected 'running' or 'stopped'.")
        resolved = str(Path(workspace_path).expanduser().resolve())
        wkey = normalize_workspace_key(resolved)
        now_iso = _utc_now_iso()
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO workspace_runtime (workspace_key, workspace_path, status, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(workspace_key) DO UPDATE SET
                    workspace_path = excluded.workspace_path,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (wkey, resolved, norm_status, now_iso),
            )
        return WorkspaceRuntimeState(
            workspace_key=wkey,
            workspace_path=resolved,
            status=norm_status,
            updated_at=now_iso,
        )

    def stop_all(self, extra_workspaces: Iterable[str | Path] = ()) -> list[str]:
        """Mark all tracked workspaces (plus any extra known workspaces) as 'stopped'."""
        now_iso = _utc_now_iso()
        stopped_paths: dict[str, str] = {}
        with self._session() as conn:
            rows = conn.execute("SELECT workspace_key, workspace_path FROM workspace_runtime").fetchall()
            for r in rows:
                stopped_paths[str(r["workspace_key"])] = str(r["workspace_path"])
            conn.execute(
                "UPDATE workspace_runtime SET status = ?, updated_at = ?",
                (STATUS_STOPPED, now_iso),
            )
            for ws in extra_workspaces:
                resolved = str(Path(ws).expanduser().resolve())
                wkey = normalize_workspace_key(resolved)
                stopped_paths[wkey] = resolved
                conn.execute(
                    """
                    INSERT INTO workspace_runtime (workspace_key, workspace_path, status, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(workspace_key) DO UPDATE SET
                        workspace_path = excluded.workspace_path,
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (wkey, resolved, STATUS_STOPPED, now_iso),
                )
        return sorted(stopped_paths.values())

    def delete(self, workspace_path: str | Path) -> None:
        wkey = normalize_workspace_key(workspace_path)
        try:
            with self._session() as conn:
                conn.execute("DELETE FROM workspace_runtime WHERE workspace_key = ?", (wkey,))
        except sqlite3.Error as exc:
            logger.debug("Failed to delete workspace_runtime row: %s", exc)

    def _list_all_strict(self) -> dict[str, WorkspaceRuntimeState]:
        out: dict[str, WorkspaceRuntimeState] = {}
        with self._session() as conn:
            rows = conn.execute(
                "SELECT workspace_key, workspace_path, status, updated_at FROM workspace_runtime"
            ).fetchall()
        for row in rows:
            status = str(row["status"] or STATUS_STOPPED).strip().lower()
            if status not in _VALID_STATUSES:
                status = STATUS_STOPPED
            rec = WorkspaceRuntimeState(
                workspace_key=str(row["workspace_key"]),
                workspace_path=str(row["workspace_path"]),
                status=status,
                updated_at=str(row["updated_at"] or ""),
            )
            out[rec.workspace_key] = rec
        return out

    def list_all(self) -> dict[str, WorkspaceRuntimeState]:
        try:
            return self._list_all_strict()
        except sqlite3.Error as exc:
            logger.debug("Failed to list workspace_runtime.db: %s", exc)
            return {}
