"""Tests for codescope.telemetry: SQLite WAL concurrency, KPI aggregation, P95, filtering, clear."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
