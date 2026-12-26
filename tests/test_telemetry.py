"""Tests for codescope.telemetry: SQLite WAL concurrency, KPI aggregation, P95, filtering, clear."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import sqlite3
from pathlib import Path

import pytest

from codescope.config import PricingConfig
from codescope.telemetry import RequestTelemetry, TelemetryStore, compute_cost_metrics


def test_telemetry_concurrent_wal_writes_and_kpis(tmp_path: Path) -> None:
    store = TelemetryStore(data_dir=tmp_path)
    pricing = PricingConfig(currency="¥", input_per_1m=2.0, cached_input_per_1m=0.2, output_per_1m=3.0)

    def _write_one(idx: int) -> int:
        prompt_t = 100_000
        cached_t = 80_000 if idx % 2 == 0 else 0
        out_t = 1_000
        hit, cost, saved = compute_cost_metrics(prompt_t, cached_t, out_t, pricing)
        return store.record(
            RequestTelemetry(
                workspace_path="/repo/alpha" if idx < 15 else "/repo/beta",
                module_id="auth" if idx % 3 == 0 else "billing",
                model="deepseek-chat",
                question_preview=f"Question #{idx}",
                status="error" if idx == 19 else "ok",
                error_message="boom" if idx == 19 else "",
                assemble_ms=10.0,
                llm_ms=float((idx + 1) * 100),
                rg_ms=5.0,
                total_ms=float((idx + 1) * 100 + 15),
                tool_rounds=1 if idx % 4 == 0 else 0,
                cold_tokens=70_000,
                shared_base_tokens=15_000,
                hot_tokens=15_000,
                prompt_tokens=prompt_t,
                cached_tokens=cached_t,
                completion_tokens=out_t,
                cache_hit_rate=hit,
                estimated_cost=cost,
                saved_cost=saved,
                currency="¥",
            )
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(_write_one, range(20)))
    assert len(ids) == 20
    assert all(i > 0 for i in ids)

    summary = store.get_summary()
    assert summary["total_requests"] == 20
    assert summary["success_requests"] == 19
    assert summary["error_requests"] == 1
    assert abs(summary["success_rate"] - 0.95) < 1e-6
    assert summary["total_prompt_tokens"] == 2_000_000
    assert summary["total_cached_tokens"] == 800_000
    assert abs(summary["overall_cache_hit_rate"] - 0.4) < 1e-6
    # Totals are 115, 215, ..., 2015 -> 95th percentile (ceil(20*0.95)=19th item, 0-based index 18) = 1915.0
    assert summary["p95_total_ms"] == 1915.0
    assert summary["total_saved_cost"] > 0
    assert len(summary["by_module"]) >= 2

    # Filtered queries
    err_rows = store.list_requests(status="error")
    assert len(err_rows) == 1
    assert err_rows[0]["error_message"] == "boom"

    alpha_summary = store.get_summary(workspace_path="/repo/alpha")
    assert alpha_summary["total_requests"] == 15

    # Selective clear & full clear
    deleted_beta = store.clear(workspace_path="/repo/beta")
    assert deleted_beta == 5
    assert store.get_summary()["total_requests"] == 15

    deleted_rest = store.clear()
    assert deleted_rest == 15
    assert store.get_summary()["total_requests"] == 0


def test_telemetry_closes_sqlite_handles_cleanly(tmp_path: Path) -> None:
    import shutil

    db_dir = tmp_path / "ephemeral_data"
    store = TelemetryStore(data_dir=db_dir)
    store.record(
        RequestTelemetry(
            workspace_path="/repo/test",
            module_id="src",
            model="deepseek-chat",
            question_preview="handle leak check",
            status="ok",
        )
    )
    assert store.get_summary()["total_requests"] == 1
    assert len(store.list_requests()) == 1
    assert store.list_workspaces() == ["/repo/test"]

    # Must succeed immediately on Windows without WinError 32 file-in-use errors
    shutil.rmtree(db_dir)
    assert not db_dir.exists()


def test_telemetry_concurrent_multi_thread_init_and_writes(tmp_path: Path) -> None:
    # 1. Concurrent cold initialization + writes on an empty directory
    cold_dir = tmp_path / "cold_concurrent"

    def _init_and_write(idx: int) -> int:
        st = TelemetryStore(data_dir=cold_dir)
        return st.record(
            RequestTelemetry(
                workspace_path="/repo/conc",
                module_id=f"mod_{idx % 3}",
                model="deepseek-chat",
                question_preview=f"Concurrent init #{idx}",
                status="ok",
                total_ms=float(100 + idx),
            )
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        row_ids = list(pool.map(_init_and_write, range(24)))
    assert len(row_ids) == 24
    assert all(rid > 0 for rid in row_ids)
    assert TelemetryStore(data_dir=cold_dir).get_summary()["total_requests"] == 24

    # 2. Concurrent idempotent ALTER TABLE migration on a legacy DB missing `kind` / `tool_loop_*`
    legacy_dir = tmp_path / "legacy_concurrent"
    legacy_dir.mkdir(parents=True)
    conn = sqlite3.connect(str(legacy_dir / "telemetry.db"))
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE requests (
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
                    currency TEXT NOT NULL DEFAULT '¥'
                );
                """
            )
    finally:
        conn.close()

    def _migrate_and_write(idx: int) -> int:
        st = TelemetryStore(data_dir=legacy_dir)
        return st.record(
            RequestTelemetry(
                workspace_path="/repo/legacy",
                module_id="core",
                model="deepseek-chat",
                question_preview=f"Migrated #{idx}",
                kind="keepalive",
                tool_loop_cost=0.01,
                tool_loop_tokens=100,
            )
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        mig_ids = list(pool.map(_migrate_and_write, range(16)))
    assert len(mig_ids) == 16
    assert TelemetryStore(data_dir=legacy_dir).get_summary()["by_kind"]["keepalive"]["requests"] == 16


def test_telemetry_sql_summary_exact_parity_with_reference(tmp_path: Path) -> None:
    store = TelemetryStore(data_dir=tmp_path / "parity")
    entries = [
        RequestTelemetry(
            workspace_path="/repo/a", module_id="auth", model="m1", question_preview="q1",
            status="ok", kind="ask", assemble_ms=10.5, llm_ms=420.0, rg_ms=12.0, total_ms=442.5,
            prompt_tokens=100_000, cached_tokens=80_000, completion_tokens=500,
            estimated_cost=0.0575, saved_cost=0.144, tool_loop_cost=0.012, tool_loop_tokens=12_000, currency="¥",
        ),
        RequestTelemetry(
            workspace_path="/repo/a", module_id="auth", model="m1", question_preview="q2",
            status="error", kind="ask", assemble_ms=8.0, llm_ms=150.0, rg_ms=0.0, total_ms=158.0,
            prompt_tokens=20_000, cached_tokens=10_000, completion_tokens=50,
            estimated_cost=0.02215, saved_cost=0.018, currency="¥",
        ),
        RequestTelemetry(
            workspace_path="/repo/a", module_id="billing", model="m1", question_preview="[sum]",
            status="ok", kind="summary", assemble_ms=0.0, llm_ms=300.0, rg_ms=0.0, total_ms=300.0,
            prompt_tokens=2_000, cached_tokens=0, completion_tokens=80,
            estimated_cost=0.00424, saved_cost=0.0, currency="¥",
        ),
        RequestTelemetry(
            workspace_path="/repo/b", module_id="core", model="m2", question_preview="[ka]",
            status="ok", kind="keepalive", assemble_ms=5.0, llm_ms=900.0, rg_ms=0.0, total_ms=905.0,
            prompt_tokens=50_000, cached_tokens=49_000, completion_tokens=10,
            estimated_cost=0.01183, saved_cost=0.0882, currency="$",
        ),
        RequestTelemetry(
            workspace_path="/repo/a", module_id="_grep", model="rg", question_preview="[grep]",
            status="ok", kind="grep", assemble_ms=0.0, llm_ms=0.0, rg_ms=9.5, total_ms=9.5,
            currency="$",
        ),
        RequestTelemetry(
            workspace_path="", module_id="_ping", model="m2", question_preview="[ping]",
            status="ok", kind="ping", assemble_ms=0.0, llm_ms=120.0, rg_ms=0.0, total_ms=120.0,
            prompt_tokens=10, cached_tokens=0, completion_tokens=5,
            estimated_cost=0.000035, saved_cost=0.0, currency="$",
        ),
    ]
    for e in entries:
        store.record(e)

    def _ref_summary(rows: list[dict]) -> dict:
        total = len(rows)
        succ = sum(1 for r in rows if r["status"] == "ok")
        tp = sum(int(r["prompt_tokens"]) for r in rows)
        tc = sum(int(r["cached_tokens"]) for r in rows)
        to = sum(int(r["completion_tokens"]) for r in rows)
        totals = sorted(float(r["total_ms"]) for r in rows)
        p95 = totals[max(0, min(total - 1, math.ceil(total * 0.95) - 1))]
        return {
            "total_requests": total,
            "success_requests": succ,
            "error_requests": total - succ,
            "success_rate": succ / total,
            "total_prompt_tokens": tp,
            "total_cached_tokens": tc,
            "total_completion_tokens": to,
            "overall_cache_hit_rate": (tc / tp) if tp > 0 else 0.0,
            "total_estimated_cost": round(sum(float(r["estimated_cost"]) for r in rows), 6),
            "total_saved_cost": round(sum(float(r["saved_cost"]) for r in rows), 6),
            "currency": str(rows[0]["currency"] or "¥"),
            "avg_total_ms": round(sum(totals) / total, 2),
            "p95_total_ms": round(p95, 2),
            "avg_assemble_ms": round(sum(float(r["assemble_ms"]) for r in rows) / total, 2),
            "avg_llm_ms": round(sum(float(r["llm_ms"]) for r in rows) / total, 2),
            "avg_rg_ms": round(sum(float(r["rg_ms"]) for r in rows) / total, 2),
            "total_tool_loop_cost": round(sum(float(r["tool_loop_cost"]) for r in rows), 6),
            "total_tool_loop_tokens": sum(int(r["tool_loop_tokens"]) for r in rows),
            "auxiliary_cost": round(
                sum(float(r["estimated_cost"]) for r in rows if r["kind"] in ("summary", "ping", "keepalive")), 6
            ),
            "total_grep_calls": sum(1 for r in rows if r["kind"] == "grep"),
        }

    for filt in ({}, {"workspace_path": "/repo/a"}, {"workspace_path": "/repo/a", "module_id": "auth"}):
        actual = store.get_summary(**filt)
        raw_rows = store.list_requests(**filt, limit=100)
        expected = _ref_summary(raw_rows)
        for key, exp_val in expected.items():
            if isinstance(exp_val, float):
                assert actual[key] == pytest.approx(exp_val, rel=1e-6, abs=1e-6), f"mismatch on {key} ({filt})"
            else:
                assert actual[key] == exp_val, f"mismatch on {key} ({filt})"

    full = store.get_summary()
    assert full["currency"] == "$"
    assert set(full["by_kind"].keys()) == {"ask", "summary", "keepalive", "grep", "ping"}
    assert full["by_kind"]["ask"]["requests"] == 2
    assert full["by_kind"]["ask"]["tool_loop_cost"] == pytest.approx(0.012, rel=1e-6)
    # ping and grep must be excluded from by_module, sorted by (-prompt_tokens, module_id)
    mod_ids = [m["module_id"] for m in full["by_module"]]
    assert mod_ids == ["auth", "core", "billing"]
    assert "_grep" not in mod_ids and "_ping" not in mod_ids


def test_telemetry_get_summary_consistent_snapshot_under_concurrent_writes(tmp_path: Path) -> None:
    store = TelemetryStore(data_dir=tmp_path / "snapshot_consistency")
    errors: list[Exception] = []

    def _writer() -> None:
        try:
            for idx in range(40):
                store.record(
                    RequestTelemetry(
                        workspace_path="/repo/snap",
                        module_id=f"m{idx % 3}",
                        model="m",
                        question_preview=f"q{idx}",
                        status="ok" if idx % 5 else "error",
                        kind="ask" if idx % 2 == 0 else "keepalive",
                        prompt_tokens=1000,
                        cached_tokens=500,
                        total_ms=float(50 + idx),
                    )
                )
        except Exception as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(30):
                s = store.get_summary()
                kind_total = sum(v["requests"] for v in s["by_kind"].values())
                mod_total = sum(m["requests"] for m in s["by_module"])
                assert s["total_requests"] == kind_total
                assert s["total_requests"] == mod_total
                assert s["total_requests"] == s["success_requests"] + s["error_requests"]
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_writer), pool.submit(_reader), pool.submit(_reader)]
        for f in futs:
            f.result()
    assert errors == []
    assert store.get_summary()["total_requests"] == 40
