"""SQLite WAL telemetry store for CodeScope request timings, token usage, cache hits, and costs."""

from __future__ import annotations

import math
import sqlite3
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
        with self._session() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(_SCHEMA_SQL)
            existing = {str(r["name"]) for r in conn.execute("PRAGMA table_info(requests)").fetchall()}
            if "kind" not in existing:
                conn.execute("ALTER TABLE requests ADD COLUMN kind TEXT NOT NULL DEFAULT 'ask'")
            if "tool_loop_cost" not in existing:
                conn.execute("ALTER TABLE requests ADD COLUMN tool_loop_cost REAL NOT NULL DEFAULT 0.0")
            if "tool_loop_tokens" not in existing:
                conn.execute("ALTER TABLE requests ADD COLUMN tool_loop_tokens INTEGER NOT NULL DEFAULT 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_kind ON requests(kind)")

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
        with self._session() as conn:
            rows = conn.execute(
                f"SELECT * FROM requests{where} ORDER BY id DESC",
                params,
            ).fetchall()

        total_requests = len(rows)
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

        success_requests = sum(1 for r in rows if r["status"] == "ok")
        error_requests = total_requests - success_requests
        total_prompt = sum(int(r["prompt_tokens"]) for r in rows)
        total_cached = sum(int(r["cached_tokens"]) for r in rows)
        total_completion = sum(int(r["completion_tokens"]) for r in rows)
        total_cost = sum(float(r["estimated_cost"]) for r in rows)
        total_saved = sum(float(r["saved_cost"]) for r in rows)
        total_tool_loop_cost = sum(float(r["tool_loop_cost"]) for r in rows)
        total_tool_loop_tokens = sum(int(r["tool_loop_tokens"]) for r in rows)
        auxiliary_cost = sum(
            float(r["estimated_cost"]) for r in rows if str(r["kind"] or "ask") in ("summary", "ping", "keepalive")
        )
        total_grep_calls = sum(1 for r in rows if str(r["kind"] or "ask") == "grep")
        totals_ms = [float(r["total_ms"]) for r in rows]
        currency = str(rows[0]["currency"] or "¥")

        by_kind_raw: dict[str, dict[str, Any]] = {}
        for r in rows:
            k = str(r["kind"] or "ask")
            kb = by_kind_raw.get(k)
            if kb is None:
                kb = {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost": 0.0,
                    "saved_cost": 0.0,
                    "tool_loop_cost": 0.0,
                    "total_ms_sum": 0.0,
                }
                by_kind_raw[k] = kb
            kb["requests"] += 1
            kb["prompt_tokens"] += int(r["prompt_tokens"])
            kb["cached_tokens"] += int(r["cached_tokens"])
            kb["completion_tokens"] += int(r["completion_tokens"])
            kb["estimated_cost"] += float(r["estimated_cost"])
            kb["saved_cost"] += float(r["saved_cost"])
            kb["tool_loop_cost"] += float(r["tool_loop_cost"])
            kb["total_ms_sum"] += float(r["total_ms"])

        by_kind: dict[str, dict[str, Any]] = {}
        for k, kb in by_kind_raw.items():
            pt = kb["prompt_tokens"]
            reqs = kb["requests"]
            by_kind[k] = {
                "requests": reqs,
                "prompt_tokens": pt,
                "cached_tokens": kb["cached_tokens"],
                "completion_tokens": kb["completion_tokens"],
                "cache_hit_rate": (kb["cached_tokens"] / pt) if pt > 0 else 0.0,
                "estimated_cost": round(kb["estimated_cost"], 6),
                "saved_cost": round(kb["saved_cost"], 6),
                "tool_loop_cost": round(kb["tool_loop_cost"], 6),
                "avg_total_ms": round(kb["total_ms_sum"] / reqs, 2) if reqs else 0.0,
            }

        mod_agg: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            k = str(r["kind"] or "ask")
            if k in ("ping", "grep"):
                continue
            key = (str(r["workspace_path"]), str(r["module_id"]))
            bucket = mod_agg.get(key)
            if bucket is None:
                bucket = {
                    "workspace_path": key[0],
                    "module_id": key[1],
                    "requests": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost": 0.0,
                    "saved_cost": 0.0,
                    "total_ms_sum": 0.0,
                }
                mod_agg[key] = bucket
            bucket["requests"] += 1
            bucket["prompt_tokens"] += int(r["prompt_tokens"])
            bucket["cached_tokens"] += int(r["cached_tokens"])
            bucket["completion_tokens"] += int(r["completion_tokens"])
            bucket["estimated_cost"] += float(r["estimated_cost"])
            bucket["saved_cost"] += float(r["saved_cost"])
            bucket["total_ms_sum"] += float(r["total_ms"])

        by_module: list[dict[str, Any]] = []
        for bucket in mod_agg.values():
            pt = bucket["prompt_tokens"]
            reqs = bucket["requests"]
            by_module.append(
                {
                    "workspace_path": bucket["workspace_path"],
                    "module_id": bucket["module_id"],
                    "requests": reqs,
                    "prompt_tokens": pt,
                    "cached_tokens": bucket["cached_tokens"],
                    "completion_tokens": bucket["completion_tokens"],
                    "cache_hit_rate": (bucket["cached_tokens"] / pt) if pt > 0 else 0.0,
                    "estimated_cost": round(bucket["estimated_cost"], 6),
                    "saved_cost": round(bucket["saved_cost"], 6),
                    "avg_total_ms": round(bucket["total_ms_sum"] / reqs, 2) if reqs else 0.0,
                }
            )
        by_module.sort(key=lambda item: (-item["prompt_tokens"], item["module_id"]))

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
            "avg_total_ms": round(sum(totals_ms) / total_requests, 2),
            "p95_total_ms": round(_percentile(totals_ms, 0.95), 2),
            "avg_assemble_ms": round(sum(float(r["assemble_ms"]) for r in rows) / total_requests, 2),
            "avg_llm_ms": round(sum(float(r["llm_ms"]) for r in rows) / total_requests, 2),
            "avg_rg_ms": round(sum(float(r["rg_ms"]) for r in rows) / total_requests, 2),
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
