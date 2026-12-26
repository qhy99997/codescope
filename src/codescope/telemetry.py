"""SQLite WAL telemetry store for CodeScope request timings, token usage, cache hits, and costs."""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codescope import get_data_dir
from codescope.config import PricingConfig

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    workspace_path TEXT NOT NULL,
    module_id TEXT NOT NULL,
    model TEXT NOT NULL,
    question_preview TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT NOT NULL DEFAULT '',
    assemble_ms REAL NOT NULL DEFAULT 0.0,
    llm_ms REAL NOT NULL DEFAULT 0.0,
    rg_ms REAL NOT NULL DEFAULT 0.0,
    total_ms REAL NOT NULL DEFAULT 0.0,
    tool_rounds INTEGER NOT NULL DEFAULT 0,
    cold_tokens INTEGER NOT NULL DEFAULT 0,
    shared_base_tokens INTEGER NOT NULL DEFAULT 0,
    hot_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cache_hit_rate REAL NOT NULL DEFAULT 0.0,
    estimated_cost REAL NOT NULL DEFAULT 0.0,
    saved_cost REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT '¥',
    kind TEXT NOT NULL DEFAULT 'ask',
    tool_loop_cost REAL NOT NULL DEFAULT 0.0,
    tool_loop_tokens INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_requests_ws_mod ON requests(workspace_path, module_id);
"""

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED: set[str] = set()


@dataclass
class RequestTelemetry:
    workspace_path: str
    module_id: str
    model: str
    question_preview: str
    status: str = "ok"
    error_message: str = ""
    assemble_ms: float = 0.0
    llm_ms: float = 0.0
    rg_ms: float = 0.0
    total_ms: float = 0.0
    tool_rounds: int = 0
    cold_tokens: int = 0
    shared_base_tokens: int = 0
    hot_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_rate: float = 0.0
    estimated_cost: float = 0.0
    saved_cost: float = 0.0
    currency: str = "¥"
    kind: str = "ask"
    tool_loop_cost: float = 0.0
    tool_loop_tokens: int = 0
    created_at: str = ""


def compute_cost_metrics(
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    pricing: PricingConfig,
) -> tuple[float, float, float]:
    """Return (cache_hit_rate, estimated_cost, saved_cost)."""
    pt = max(0, int(prompt_tokens))
    ct = min(max(0, int(cached_tokens)), pt)
    ot = max(0, int(completion_tokens))
    uncached = max(0, pt - ct)

    cache_hit_rate = (ct / pt) if pt > 0 else 0.0
    estimated_cost = (
        uncached * pricing.input_per_1m
        + ct * pricing.cached_input_per_1m
        + ot * pricing.output_per_1m
    ) / 1_000_000.0
    full_cost = (
        pt * pricing.input_per_1m + ot * pricing.output_per_1m
    ) / 1_000_000.0
    saved_cost = max(0.0, full_cost - estimated_cost)
    return cache_hit_rate, estimated_cost, saved_cost


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct) - 1))
    return float(ordered[idx])


class TelemetryStore:
    """Multi-process safe SQLite WAL telemetry repository."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.db_path = self.data_dir / "telemetry.db"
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

    def close(self) -> None:
        """No-op hook; connections are closed immediately after each operation."""
        return

    def _init_db(self) -> None:
        db_key = os.path.normcase(str(self.db_path.resolve()))
        if db_key in _DB_INITIALIZED and self.db_path.is_file():
            return
        with _DB_INIT_LOCK:
            if db_key in _DB_INITIALIZED and self.db_path.is_file():
                return
            self.data_dir.mkdir(parents=True, exist_ok=True)
            for attempt in range(6):
                try:
                    with self._session() as conn:
                        conn.execute("PRAGMA journal_mode=WAL;")
                        conn.execute("PRAGMA synchronous=NORMAL;")
                        conn.executescript(_SCHEMA_SQL)
                        existing = {
                            str(r["name"])
                            for r in conn.execute("PRAGMA table_info(requests)").fetchall()
                        }
                        for col_name, col_ddl in (
                            ("kind", "ALTER TABLE requests ADD COLUMN kind TEXT NOT NULL DEFAULT 'ask'"),
                            (
                                "tool_loop_cost",
                                "ALTER TABLE requests ADD COLUMN tool_loop_cost REAL NOT NULL DEFAULT 0.0",
                            ),
                            (
                                "tool_loop_tokens",
                                "ALTER TABLE requests ADD COLUMN tool_loop_tokens INTEGER NOT NULL DEFAULT 0",
                            ),
                        ):
                            if col_name not in existing:
                                try:
                                    conn.execute(col_ddl)
                                except sqlite3.OperationalError as exc:
                                    if "duplicate column name" not in str(exc).lower():
                                        raise
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_kind ON requests(kind)")
                    _DB_INITIALIZED.add(db_key)
                    return
                except sqlite3.OperationalError as exc:
                    if attempt >= 5 or ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()):
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def record(self, item: RequestTelemetry) -> int:
        created_at = item.created_at or datetime.now(timezone.utc).isoformat()
        question_preview = (item.question_preview or "").strip().replace("\r\n", "\n")[:500]
        kind = (item.kind or "ask").strip().lower()
        with self._session() as conn:
            cursor = conn.execute(
                """
                INSERT INTO requests (
                    created_at, workspace_path, module_id, model, question_preview,
                    status, error_message, assemble_ms, llm_ms, rg_ms, total_ms, tool_rounds,
                    cold_tokens, shared_base_tokens, hot_tokens,
                    prompt_tokens, cached_tokens, completion_tokens,
                    cache_hit_rate, estimated_cost, saved_cost, currency,
                    kind, tool_loop_cost, tool_loop_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    item.workspace_path,
                    item.module_id,
                    item.model,
                    question_preview,
                    item.status,
                    item.error_message,
                    float(item.assemble_ms),
                    float(item.llm_ms),
                    float(item.rg_ms),
                    float(item.total_ms),
                    int(item.tool_rounds),
                    int(item.cold_tokens),
                    int(item.shared_base_tokens),
                    int(item.hot_tokens),
                    int(item.prompt_tokens),
                    int(item.cached_tokens),
                    int(item.completion_tokens),
                    float(item.cache_hit_rate),
                    float(item.estimated_cost),
                    float(item.saved_cost),
                    item.currency,
                    kind,
                    float(item.tool_loop_cost),
                    int(item.tool_loop_tokens),
                ),
            )
            return int(cursor.lastrowid or 0)

    def _build_where(
        self,
        workspace_path: str | None = None,
        module_id: str | None = None,
        status: str | None = None,
        kind: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if workspace_path:
            clauses.append("workspace_path = ?")
            params.append(workspace_path)
        if module_id:
            clauses.append("module_id = ?")
            params.append(module_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if not clauses:
            return "", params
        return " WHERE " + " AND ".join(clauses), params

    def list_requests(
        self,
        *,
        workspace_path: str | None = None,
        module_id: str | None = None,
        status: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 1000))
        where, params = self._build_where(workspace_path, module_id, status, kind)
        query = f"SELECT * FROM requests{where} ORDER BY id DESC LIMIT ?"
        params.append(capped)
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_summary(
        self,
        *,
        workspace_path: str | None = None,
        module_id: str | None = None,
    ) -> dict[str, Any]:
        where, params = self._build_where(workspace_path, module_id)
        mod_filter = "COALESCE(NULLIF(kind, ''), 'ask') NOT IN ('ping', 'grep')"
        mod_where = f"{where} AND {mod_filter}" if where else f" WHERE {mod_filter}"

        with self._session() as conn:
            conn.execute("BEGIN DEFERRED;")
            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END), 0) AS success_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS total_cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                    COALESCE(SUM(estimated_cost), 0.0) AS total_estimated_cost,
                    COALESCE(SUM(saved_cost), 0.0) AS total_saved_cost,
                    COALESCE(SUM(tool_loop_cost), 0.0) AS total_tool_loop_cost,
                    COALESCE(SUM(tool_loop_tokens), 0) AS total_tool_loop_tokens,
                    COALESCE(
                        SUM(
                            CASE
                                WHEN COALESCE(NULLIF(kind, ''), 'ask') IN ('summary', 'ping', 'keepalive')
                                THEN estimated_cost
                                ELSE 0.0
                            END
                        ),
                        0.0
                    ) AS auxiliary_cost,
                    COALESCE(
                        SUM(CASE WHEN COALESCE(NULLIF(kind, ''), 'ask') = 'grep' THEN 1 ELSE 0 END),
                        0
                    ) AS total_grep_calls,
                    COALESCE(AVG(total_ms), 0.0) AS avg_total_ms,
                    COALESCE(AVG(assemble_ms), 0.0) AS avg_assemble_ms,
                    COALESCE(AVG(llm_ms), 0.0) AS avg_llm_ms,
                    COALESCE(AVG(rg_ms), 0.0) AS avg_rg_ms
                FROM requests{where}
                """,
                params,
            ).fetchone()

            total_requests = int(agg["total_requests"]) if agg is not None else 0
            if total_requests == 0:
                return {
                    "total_requests": 0,
                    "success_requests": 0,
                    "error_requests": 0,
                    "success_rate": 0.0,
                    "total_prompt_tokens": 0,
                    "total_cached_tokens": 0,
                    "total_completion_tokens": 0,
                    "overall_cache_hit_rate": 0.0,
                    "total_estimated_cost": 0.0,
                    "total_saved_cost": 0.0,
                    "currency": "¥",
                    "avg_total_ms": 0.0,
                    "p95_total_ms": 0.0,
                    "avg_assemble_ms": 0.0,
                    "avg_llm_ms": 0.0,
                    "avg_rg_ms": 0.0,
                    "total_tool_loop_cost": 0.0,
                    "total_tool_loop_tokens": 0,
                    "auxiliary_cost": 0.0,
                    "total_grep_calls": 0,
                    "by_kind": {},
                    "by_module": [],
                }

            cur_row = conn.execute(
                f"SELECT currency FROM requests{where} ORDER BY id DESC LIMIT 1",
                params,
            ).fetchone()
            currency = str(cur_row["currency"] or "¥") if cur_row is not None else "¥"

            total_ms_rows = conn.execute(
                f"SELECT total_ms FROM requests{where} ORDER BY total_ms ASC",
                params,
            ).fetchall()
            if total_ms_rows:
                p95_idx = max(0, min(len(total_ms_rows) - 1, math.ceil(len(total_ms_rows) * 0.95) - 1))
                p95_total_ms = round(float(total_ms_rows[p95_idx][0]), 2)
            else:
                p95_total_ms = 0.0

            kind_rows = conn.execute(
                f"""
                SELECT
                    COALESCE(NULLIF(kind, ''), 'ask') AS kind_key,
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(estimated_cost), 0.0) AS estimated_cost,
                    COALESCE(SUM(saved_cost), 0.0) AS saved_cost,
                    COALESCE(SUM(tool_loop_cost), 0.0) AS tool_loop_cost,
                    COALESCE(AVG(total_ms), 0.0) AS avg_total_ms
                FROM requests{where}
                GROUP BY COALESCE(NULLIF(kind, ''), 'ask')
                """,
                params,
            ).fetchall()

            mod_rows = conn.execute(
                f"""
                SELECT
                    workspace_path,
                    module_id,
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(estimated_cost), 0.0) AS estimated_cost,
                    COALESCE(SUM(saved_cost), 0.0) AS saved_cost,
                    COALESCE(AVG(total_ms), 0.0) AS avg_total_ms
                FROM requests{mod_where}
                GROUP BY workspace_path, module_id
                ORDER BY prompt_tokens DESC, module_id ASC
                """,
                params,
            ).fetchall()

        success_requests = int(agg["success_requests"])
        error_requests = total_requests - success_requests
        total_prompt = int(agg["total_prompt_tokens"])
        total_cached = int(agg["total_cached_tokens"])
        total_completion = int(agg["total_completion_tokens"])
        total_cost = float(agg["total_estimated_cost"])
        total_saved = float(agg["total_saved_cost"])
        total_tool_loop_cost = float(agg["total_tool_loop_cost"])
        total_tool_loop_tokens = int(agg["total_tool_loop_tokens"])
        auxiliary_cost = float(agg["auxiliary_cost"])
        total_grep_calls = int(agg["total_grep_calls"])

        by_kind: dict[str, dict[str, Any]] = {}
        for r in kind_rows:
            pt = int(r["prompt_tokens"])
            ct = int(r["cached_tokens"])
            by_kind[str(r["kind_key"])] = {
                "requests": int(r["requests"]),
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "completion_tokens": int(r["completion_tokens"]),
                "cache_hit_rate": (ct / pt) if pt > 0 else 0.0,
                "estimated_cost": round(float(r["estimated_cost"]), 6),
                "saved_cost": round(float(r["saved_cost"]), 6),
                "tool_loop_cost": round(float(r["tool_loop_cost"]), 6),
                "avg_total_ms": round(float(r["avg_total_ms"]), 2),
            }

        by_module: list[dict[str, Any]] = []
        for r in mod_rows:
            pt = int(r["prompt_tokens"])
            ct = int(r["cached_tokens"])
            by_module.append(
                {
                    "workspace_path": str(r["workspace_path"]),
                    "module_id": str(r["module_id"]),
                    "requests": int(r["requests"]),
                    "prompt_tokens": pt,
                    "cached_tokens": ct,
                    "completion_tokens": int(r["completion_tokens"]),
                    "cache_hit_rate": (ct / pt) if pt > 0 else 0.0,
                    "estimated_cost": round(float(r["estimated_cost"]), 6),
                    "saved_cost": round(float(r["saved_cost"]), 6),
                    "avg_total_ms": round(float(r["avg_total_ms"]), 2),
                }
            )

        return {
            "total_requests": total_requests,
            "success_requests": success_requests,
            "error_requests": error_requests,
            "success_rate": success_requests / total_requests,
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "total_completion_tokens": total_completion,
            "overall_cache_hit_rate": (total_cached / total_prompt) if total_prompt > 0 else 0.0,
            "total_estimated_cost": round(total_cost, 6),
            "total_saved_cost": round(total_saved, 6),
            "currency": currency,
            "avg_total_ms": round(float(agg["avg_total_ms"]), 2),
            "p95_total_ms": p95_total_ms,
            "avg_assemble_ms": round(float(agg["avg_assemble_ms"]), 2),
            "avg_llm_ms": round(float(agg["avg_llm_ms"]), 2),
            "avg_rg_ms": round(float(agg["avg_rg_ms"]), 2),
            "total_tool_loop_cost": round(total_tool_loop_cost, 6),
            "total_tool_loop_tokens": total_tool_loop_tokens,
            "auxiliary_cost": round(auxiliary_cost, 6),
            "total_grep_calls": total_grep_calls,
            "by_kind": by_kind,
            "by_module": by_module,
        }

    def list_workspaces(self) -> list[str]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT DISTINCT workspace_path FROM requests WHERE workspace_path != '' ORDER BY workspace_path ASC"
            ).fetchall()
        return [str(r["workspace_path"]) for r in rows]

    def clear(self, *, workspace_path: str | None = None) -> int:
        with self._session() as conn:
            if workspace_path:
                cursor = conn.execute(
                    "DELETE FROM requests WHERE workspace_path = ?",
                    (workspace_path,),
                )
            else:
                cursor = conn.execute("DELETE FROM requests")
            return int(cursor.rowcount)
