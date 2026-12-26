"""Tests for adaptive TTL cache keep-alive state machine, global/expert sleep, and full tool cost accounting."""

from __future__ import annotations

from pathlib import Path

import pytest

from codescope.config import ApiConfig, CodeScopeConfig, KeepAliveConfig, PricingConfig
from codescope.keepalive import KeepAliveManager, make_provider_key
from codescope.llm_client import ExpertAnswer
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_min(self, minutes: float) -> None:
        self.now += minutes * 60.0


def _make_cfg(**ka_overrides) -> CodeScopeConfig:
    ka = KeepAliveConfig(**ka_overrides)
    return CodeScopeConfig(
        api=ApiConfig(base_url="https://mock.local/v1", api_key="sk-test", model="deepseek-flash"),
        keepalive=ka,
        pricing=PricingConfig(currency="¥", input_per_1m=2.0, cached_input_per_1m=0.2, output_per_1m=3.0),
    )


@pytest.mark.asyncio
async def test_keepalive_probe_up_then_lock(tmp_path: Path) -> None:
    clock = _FakeClock()
    probed: list[tuple[str, float]] = []
    outcomes = [0.99, 0.98, 0.05]  # 30m HIT -> 40m HIT -> 50m MISS => lock 40m

    async def fake_probe(ws: str, mod: str, cfg: CodeScopeConfig, tel: TelemetryStore) -> ExpertAnswer:
        rate = outcomes.pop(0)
        probed.append((mod, rate))
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=rate)

    cfg = _make_cfg(
        initial_minutes=30,
        step_up_minutes=10,
        step_down_minutes=5,
        max_refreshes_per_expert=5,
        expert_idle_sleep_minutes=300,
        global_idle_sleep_minutes=300,
    )
    mgr = KeepAliveManager(data_dir=tmp_path / "data", now_fn=clock, probe_fn=fake_probe)
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=tmp_path / "data").set_status(ws, STATUS_RUNNING)

    # Expert A at t=0, Expert B at t=10m
    mgr.record_real_activity(ws, "mod_a", cfg)
    clock.advance_min(10)
    mgr.record_real_activity(ws, "mod_b", cfg)

    # t=30m: mod_a hits 30m -> probes mod_a -> HIT -> next interval becomes 40m
    clock.advance_min(20)
    res1 = await mgr.run_tick_async(cfg=cfg)
    assert res1["probed"] is True
    assert res1["module_id"] == "mod_a"
    assert res1["mode"] == "probing_up"
    assert res1["current_interval_min"] == 40

    # t=40m: mod_b is only 30m idle (interval is now 40m) -> must NOT probe yet
    clock.advance_min(10)
    res_none = await mgr.run_tick_async(cfg=cfg)
    assert res_none["probed"] is False

    # t=50m: mod_b reaches 40m idle -> probes mod_b -> HIT -> next interval becomes 50m
    clock.advance_min(10)
    res2 = await mgr.run_tick_async(cfg=cfg)
    assert res2["probed"] is True
    assert res2["module_id"] == "mod_b"
    assert res2["mode"] == "probing_up"
    assert res2["current_interval_min"] == 50

    # t=80m: mod_a reaches 50m since its t=30m refresh -> MISS -> locks at last confirmed HIT (40m)
    clock.advance_min(30)
    res3 = await mgr.run_tick_async(cfg=cfg)
    assert res3["probed"] is True
    assert res3["module_id"] == "mod_a"
    assert res3["mode"] == "locked"
    assert res3["current_interval_min"] == 40
    assert [m for m, _ in probed] == ["mod_a", "mod_b", "mod_a"]


@pytest.mark.asyncio
async def test_keepalive_30m_miss_pauses_older_and_probes_newest_at_25m(tmp_path: Path) -> None:
    clock = _FakeClock()
    probed: list[str] = []
    outcomes = [0.02, 0.96]  # 30m MISS on mod_a -> pause mod_b -> 25m HIT on newest mod_c => lock 25m

    async def fake_probe(ws: str, mod: str, cfg: CodeScopeConfig, tel: TelemetryStore) -> ExpertAnswer:
        probed.append(mod)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=outcomes.pop(0))

    cfg = _make_cfg(
        initial_minutes=30,
        step_down_minutes=5,
        min_minutes=5,
        expert_idle_sleep_minutes=240,
        global_idle_sleep_minutes=240,
    )
    mgr = KeepAliveManager(data_dir=tmp_path / "data", now_fn=clock, probe_fn=fake_probe)
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=tmp_path / "data").set_status(ws, STATUS_RUNNING)

    # mod_a at t=0, mod_b at t=4m, newest mod_c at t=20m
    mgr.record_real_activity(ws, "mod_a", cfg)
    clock.advance_min(4)
    mgr.record_real_activity(ws, "mod_b", cfg)
    clock.advance_min(16)
    mgr.record_real_activity(ws, "mod_c", cfg)

    # t=30m: mod_a reaches 30m -> MISS -> must enter probing_down=25m and pause mod_b!
    clock.advance_min(10)
    r1 = await mgr.run_tick_async(cfg=cfg)
    assert r1["probed"] is True
    assert r1["module_id"] == "mod_a"
    assert r1["mode"] == "probing_down"
    assert r1["current_interval_min"] == 25

    # t=35m: mod_b would have been 31m idle, MUST BE SKIPPED! mod_c is only 15m idle -> no probe
    clock.advance_min(5)
    r_skip = await mgr.run_tick_async(cfg=cfg)
    assert r_skip["probed"] is False

    # t=45m: newest mod_c reaches exactly 25m idle -> probes mod_c -> HIT -> locked at 25m!
    clock.advance_min(10)
    r2 = await mgr.run_tick_async(cfg=cfg)
    assert r2["probed"] is True
    assert r2["module_id"] == "mod_c"
    assert r2["mode"] == "locked"
    assert r2["current_interval_min"] == 25
    assert probed == ["mod_a", "mod_c"]  # mod_b was NEVER wasted


@pytest.mark.asyncio
async def test_keepalive_global_and_expert_sleep_and_low_ttl_disable(tmp_path: Path) -> None:
    clock = _FakeClock()
    probed: list[str] = []

    async def always_hit(ws: str, mod: str, cfg: CodeScopeConfig, tel: TelemetryStore) -> ExpertAnswer:
        probed.append(mod)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.99)

    # 1. Per-expert max_refreshes=2 & global_idle_sleep=90m
    cfg = _make_cfg(
        initial_minutes=20,
        step_up_minutes=10,
        max_refreshes_per_expert=2,
        expert_idle_sleep_minutes=120,
        global_idle_sleep_minutes=90,
    )
    mgr = KeepAliveManager(data_dir=tmp_path / "data1", now_fn=clock, probe_fn=always_hit)
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=tmp_path / "data1").set_status(ws, STATUS_RUNNING)

    mgr.record_real_activity(ws, "mod_a", cfg)
    clock.advance_min(20)  # t=20: refresh #1 (interval -> 30m)
    assert (await mgr.run_tick_async(cfg=cfg))["probed"] is True
    clock.advance_min(30)  # t=50: refresh #2 (max_refreshes=2 reached!)
    assert (await mgr.run_tick_async(cfg=cfg))["probed"] is True
    clock.advance_min(40)  # t=90: BOTH max_refreshes AND global_idle_sleep triggered -> zero probe!
    assert (await mgr.run_tick_async(cfg=cfg))["probed"] is False
    snap = mgr.get_snapshot(cfg=cfg)
    assert snap["global_sleeping"] is True

    # New real activity wakes both global & expert immediately
    mgr.record_real_activity(ws, "mod_a", cfg)
    snap2 = mgr.get_snapshot(cfg=cfg)
    assert snap2["global_sleeping"] is False

    # 2. Low TTL (< min_minutes) auto-disables provider
    async def always_miss(ws: str, mod: str, cfg: CodeScopeConfig, tel: TelemetryStore) -> ExpertAnswer:
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.0)

    cfg_low = _make_cfg(initial_minutes=10, step_down_minutes=5, min_minutes=10)
    mgr_low = KeepAliveManager(data_dir=tmp_path / "data2", now_fn=clock, probe_fn=always_miss)
    WorkspaceStateStore(data_dir=tmp_path / "data2").set_status(ws, STATUS_RUNNING)
    mgr_low.record_real_activity(ws, "mod_x", cfg_low)
    clock.advance_min(10)
    res_dis = await mgr_low.run_tick_async(cfg=cfg_low)
    assert res_dis["mode"] == "disabled_low_ttl"

    # Reset restores probing_up
    pkey = make_provider_key(cfg_low.api.base_url, cfg_low.api.model)
    mgr_low.reset_provider(pkey, cfg=cfg_low)
    assert mgr_low.get_snapshot(cfg=cfg_low)["active_provider"]["mode"] == "probing_up"


def test_telemetry_all_tool_kinds_and_cost_breakdown(tmp_path: Path) -> None:
    store = TelemetryStore(data_dir=tmp_path / "data")
    ws = str(tmp_path / "repo")
    store.record(
        RequestTelemetry(
            workspace_path=ws,
            module_id="src",
            model="deepseek-v4.1-flash-1214",
            question_preview="q1",
            kind="ask",
            tool_rounds=1,
            prompt_tokens=60000,
            cached_tokens=50000,
            completion_tokens=1000,
            cache_hit_rate=50000 / 60000,
            estimated_cost=0.05,
            saved_cost=0.09,
            tool_loop_cost=0.015,
            tool_loop_tokens=30500,
            total_ms=8000.0,
        )
    )
    store.record(
        RequestTelemetry(
            workspace_path=ws,
            module_id="src",
            model="deepseek-v4.1-flash-1214",
            question_preview="[Module Summary]",
            kind="summary",
            prompt_tokens=500,
            completion_tokens=40,
            estimated_cost=0.0011,
            total_ms=600.0,
        )
    )
    store.record(
        RequestTelemetry(
            workspace_path=ws,
            module_id="src",
            model="deepseek-v4.1-flash-1214",
            question_preview="[Cache Keep-Alive Probe]",
            kind="keepalive",
            prompt_tokens=50000,
            cached_tokens=49900,
            completion_tokens=10,
            cache_hit_rate=0.998,
            estimated_cost=0.0102,
            saved_cost=0.0898,
            total_ms=1200.0,
        )
    )
    store.record(
        RequestTelemetry(
            workspace_path=ws,
            module_id="_grep",
            model="bundled_rg",
            question_preview="[grep] foo",
            kind="grep",
            rg_ms=12.5,
            total_ms=12.5,
        )
    )

    summary = store.get_summary()
    assert summary["total_requests"] == 4
    assert summary["total_grep_calls"] == 1
    assert summary["total_tool_loop_cost"] == pytest.approx(0.015, rel=1e-4)
    assert summary["auxiliary_cost"] == pytest.approx(0.0113, rel=1e-4)
    assert set(summary["by_kind"].keys()) == {"ask", "summary", "keepalive", "grep"}
    assert len(store.list_requests(kind="keepalive")) == 1


def test_telemetry_migrates_legacy_db_without_kind_column(tmp_path: Path) -> None:
    import sqlite3

    data_dir = tmp_path / "legacy_data"
    data_dir.mkdir(parents=True)
    db_path = data_dir / "telemetry.db"
    with sqlite3.connect(str(db_path)) as conn:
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
            INSERT INTO requests (created_at, workspace_path, module_id, model, question_preview, status, prompt_tokens)
            VALUES ('2026-12-26T00:00:00+00:00', '/repo', 'src', 'old-model', 'legacy q', 'ok', 1000);
            """
        )

    store = TelemetryStore(data_dir=data_dir)
    rows = store.list_requests()
    assert len(rows) == 1
    assert rows[0]["kind"] == "ask"
    assert rows[0]["tool_loop_cost"] == 0.0
    assert store.get_summary()["by_kind"]["ask"]["requests"] == 1
