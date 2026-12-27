"""Tests for adaptive TTL cache keep-alive state machine, global/expert sleep, and full tool cost accounting."""

from __future__ import annotations

from pathlib import Path
import asyncio
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from codescope.config import ApiConfig, CodeScopeConfig, KeepAliveConfig, PricingConfig
from codescope.keepalive import KeepAliveManager, make_expert_key, make_provider_key
from codescope.llm_client import ExpertAnswer
from codescope.scanner import scan_workspace
from codescope.sharder import build_shard_plan, get_shards_state_path, save_shard_plan
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.workspace_state import STATUS_RUNNING, STATUS_STOPPED, WorkspaceStateStore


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


def test_keepalive_sqlite_wal_persistence_and_legacy_json_migration(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    ws = (tmp_path / "repo").resolve()
    ws.mkdir()
    cfg = _make_cfg(initial_minutes=30, step_up_minutes=10)
    pkey = make_provider_key(cfg.api.base_url, cfg.api.model)
    ekey = make_expert_key(ws, "core")

    legacy_payload = {
        "version": 1,
        "global_last_real_ask_at": 1_700_000_500.0,
        "providers": {
            pkey: {
                "provider_key": pkey,
                "mode": "locked",
                "current_interval_min": 25,
                "last_confirmed_hit_min": 25,
                "failed_upper_min": 30,
                "consecutive_locked_misses": 0,
                "last_probe_at": 1_700_000_400.0,
                "last_probe_result": "25m locked",
                "total_probes": 3,
                "total_hits": 2,
            }
        },
        "experts": {
            ekey: {
                "expert_key": ekey,
                "workspace_path": str(ws),
                "module_id": "core",
                "provider_key": pkey,
                "last_real_ask_at": 1_700_000_500.0,
                "last_activity_at": 1_700_000_500.0,
                "refreshes_since_real_ask": 1,
                "paused_after_miss": False,
                "last_hit_rate": 0.92,
            }
        },
    }
    (data_dir / "keepalive_state.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    clock = _FakeClock(start=1_700_000_600.0)
    mgr = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    db_path = data_dir / "keepalive.db"
    assert db_path.is_file()

    conn = sqlite3.connect(str(db_path))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "wal"

    snap = mgr.get_snapshot(cfg=cfg)
    assert snap["active_provider"]["mode"] == "locked"
    assert snap["active_provider"]["current_interval_min"] == 25
    assert len(snap["experts"]) == 1
    assert snap["experts"][0]["module_id"] == "core"
    assert snap["experts"][0]["last_hit_rate"] == pytest.approx(0.92)

    # Removing workspace must NOT be re-imported from legacy JSON on a new manager instance
    assert mgr.remove_workspace(ws) == 1
    mgr2 = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    assert mgr2.get_snapshot(cfg=cfg)["experts"] == []
    assert mgr2.get_snapshot(cfg=cfg)["active_provider"]["mode"] == "locked"

    # Clean handle release on Windows
    shutil.rmtree(data_dir)
    assert not data_dir.exists()


@pytest.mark.asyncio
async def test_keepalive_concurrent_multi_instance_activity_and_atomic_probe_lease(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=data_dir).set_status(ws, STATUS_RUNNING)
    cfg = _make_cfg(
        initial_minutes=20,
        step_up_minutes=10,
        expert_idle_sleep_minutes=240,
        global_idle_sleep_minutes=240,
    )
    clock = _FakeClock(start=1_700_000_000.0)

    # 1. Concurrent multi-instance record_real_activity preserves all experts (no lost JSON overwrite)
    def _record_one(idx: int) -> None:
        inst = KeepAliveManager(data_dir=data_dir, now_fn=clock)
        inst.record_real_activity(ws, f"mod_{idx}", cfg, hit_rate=0.8)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_record_one, range(12)))

    checker = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    assert len(checker.get_snapshot(cfg=cfg)["experts"]) == 12

    # 2. Concurrent run_tick_async racing on a single due expert executes ONLY ONE probe via atomic lease
    lease_dir = tmp_path / "lease_data"
    WorkspaceStateStore(data_dir=lease_dir).set_status(ws, STATUS_RUNNING)
    probe_started = asyncio.Event()
    release_probe = asyncio.Event()
    probe_calls: list[str] = []

    async def slow_probe(ws_path: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        probe_calls.append(mod)
        probe_started.set()
        await release_probe.wait()
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.95)

    mgr1 = KeepAliveManager(data_dir=lease_dir, now_fn=clock, probe_fn=slow_probe)
    mgr2 = KeepAliveManager(data_dir=lease_dir, now_fn=clock, probe_fn=slow_probe)
    mgr1.record_real_activity(ws, "mod_only", cfg)
    clock.advance_min(20)

    t1 = asyncio.create_task(mgr1.run_tick_async(cfg=cfg))
    await probe_started.wait()
    # While t1 holds the lease, mgr2 sees probe_in_flight_until > now and must NOT probe!
    res2 = await mgr2.run_tick_async(cfg=cfg)
    assert res2["probed"] is False
    assert len(probe_calls) == 1

    release_probe.set()
    res1 = await t1
    assert res1["probed"] is True
    assert res1["module_id"] == "mod_only"
    assert probe_calls == ["mod_only"]

    # Lease is cleared back to 0.0 after completion
    ekey = make_expert_key(ws, "mod_only")
    assert mgr1.experts[ekey].probe_in_flight_until == 0.0

    # 3. Cancelled probe releases lease in finally so subsequent ticks are not stuck
    cancel_started = asyncio.Event()

    async def cancellable_probe(ws_path: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        cancel_started.set()
        await asyncio.sleep(60)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.95)

    mgr3 = KeepAliveManager(data_dir=lease_dir, now_fn=clock, probe_fn=cancellable_probe)
    clock.advance_min(30)  # interval stepped up to 30m after HIT
    t_cancel = asyncio.create_task(mgr3.run_tick_async(cfg=cfg))
    await cancel_started.wait()
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    with mgr3._lock:
        due_after_cancel = mgr3.select_next_probe_locked(clock(), cfg)
    assert due_after_cancel is not None and due_after_cancel.module_id == "mod_only"
    assert due_after_cancel.probe_in_flight_until == 0.0


@pytest.mark.asyncio
async def test_keepalive_default_probe_does_not_recreate_shards_and_respects_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    repo_removed = tmp_path / "removed_repo"
    (repo_removed / "src").mkdir(parents=True)
    (repo_removed / "src" / "a.py").write_text("X = 1\n", encoding="utf-8")
    WorkspaceStateStore(data_dir=data_dir).set_status(repo_removed, STATUS_RUNNING)

    cfg = _make_cfg()
    mgr = KeepAliveManager(data_dir=data_dir)
    tel = TelemetryStore(data_dir=data_dir)

    # 1. Missing shards.json -> returns error immediately and NEVER recreates shards.json
    ans_missing = await mgr._default_probe(str(repo_removed), "src", cfg, tel)
    assert ans_missing.ok is False
    assert "shards missing" in ans_missing.error_message.lower()
    assert not get_shards_state_path(repo_removed, data_dir=data_dir).exists()

    # 2. Existing shards.json but workspace stopped -> aborts before calling probe_module_cache_async
    scan = scan_workspace(repo_removed)
    plan = build_shard_plan(scan, cfg.sharding)
    save_shard_plan(plan, data_dir=data_dir)
    WorkspaceStateStore(data_dir=data_dir).set_status(repo_removed, STATUS_STOPPED)

    called = False

    async def _fail_if_called(**_kwargs):
        nonlocal called
        called = True
        return ExpertAnswer(module_id="src", ok=True, text="OK", cache_hit_rate=1.0)

    monkeypatch.setattr("codescope.keepalive.probe_module_cache_async", _fail_if_called)
    ans_stopped = await mgr._default_probe(str(repo_removed), plan.shards[0].module_id, cfg, tel)
    assert ans_stopped.ok is False
    assert "stopped" in ans_stopped.error_message.lower()
    assert called is False


@pytest.mark.asyncio
async def test_keepalive_pc_sleep_stale_guard_pauses_long_idle_experts(tmp_path: Path) -> None:
    clock = _FakeClock()
    probed: list[str] = []

    async def always_hit(ws: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        probed.append(mod)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.98)

    data_dir = tmp_path / "data"
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=data_dir).set_status(ws, STATUS_RUNNING)

    cfg = _make_cfg(
        initial_minutes=20,
        step_up_minutes=10,
        step_down_minutes=5,
        expert_idle_sleep_minutes=300,
        global_idle_sleep_minutes=300,
    )
    mgr = KeepAliveManager(data_dir=data_dir, now_fn=clock, probe_fn=always_hit)

    # 1. probing_up: PC sleeps 60m (>= max(20*1.5, 20+5)=30m) -> stale mod_stale paused, no probe fired!
    mgr.record_real_activity(ws, "mod_stale", cfg)
    clock.advance_min(60)
    res_sleep = await mgr.run_tick_async(cfg=cfg)
    assert res_sleep["probed"] is False
    assert probed == []

    # Persisted paused_after_miss=True survives reload in a fresh KeepAliveManager
    reloaded = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    assert reloaded.experts[make_expert_key(ws, "mod_stale")].paused_after_miss is True

    # 2. locked mode with failed_upper_min=30 & current_interval_min=20:
    #    mod_old is 35m idle (stale >= failed_upper_min=30m) while mod_fresh is 22m idle (valid).
    #    Stale mod_old is paused & skipped; fresh mod_fresh IS probed!
    data_dir2 = tmp_path / "data_locked"
    WorkspaceStateStore(data_dir=data_dir2).set_status(ws, STATUS_RUNNING)
    outcomes = [0.99, 0.01, 0.97]  # 20m HIT -> 30m MISS (locks 20m, failed_upper=30m) -> 22m HIT on mod_fresh

    async def scripted_probe(ws_p: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        probed.append(mod)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=outcomes.pop(0))

    mgr_l = KeepAliveManager(data_dir=data_dir2, now_fn=clock, probe_fn=scripted_probe)
    mgr_l.record_real_activity(ws, "mod_cal", cfg)
    clock.advance_min(20)
    assert (await mgr_l.run_tick_async(cfg=cfg))["current_interval_min"] == 30
    clock.advance_min(30)
    r_lock = await mgr_l.run_tick_async(cfg=cfg)
    assert r_lock["mode"] == "locked" and r_lock["current_interval_min"] == 20

    probed.clear()
    mgr_l.record_real_activity(ws, "mod_old", cfg)
    clock.advance_min(13)
    mgr_l.record_real_activity(ws, "mod_fresh", cfg)
    clock.advance_min(22)  # mod_old is 35m idle (>= 30m failed_upper_min), mod_fresh is 22m idle (< 30m)
    r_fresh = await mgr_l.run_tick_async(cfg=cfg)
    assert r_fresh["probed"] is True
    assert r_fresh["module_id"] == "mod_fresh"
    # Next tick sees only mod_old (35m idle >= 30m) -> pauses mod_old without probing!
    r_stale = await mgr_l.run_tick_async(cfg=cfg)
    assert r_stale["probed"] is False
    assert mgr_l.experts[make_expert_key(ws, "mod_old")].paused_after_miss is True
    assert probed == ["mod_fresh"]


def test_workspace_state_transient_sqlite_error_is_failsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "ws_state_data"
    repo_a = tmp_path / "repo_a"
    repo_untracked = tmp_path / "repo_untracked"
    repo_a.mkdir()
    repo_untracked.mkdir()

    store = WorkspaceStateStore(data_dir=data_dir)
    store.set_status(repo_a, STATUS_RUNNING)
    assert store.is_running(repo_a) is True
    assert store.is_running(repo_untracked) is False

    def _raise_locked(self) -> dict:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(WorkspaceStateStore, "_list_all_strict", _raise_locked)

    # list_status_keys_if_exists returns None (not empty set!) so callers do NOT falsely reap running workers
    assert WorkspaceStateStore.list_status_keys_if_exists(data_dir, STATUS_RUNNING) is None
    assert WorkspaceStateStore.is_stopped_if_tracked(data_dir, repo_a) is False
    # list_all stays backward-compatible returning {}
    assert store.list_all() == {}
    # is_running remains fail-closed on missing rows
    assert store.is_running(repo_untracked) is False


@pytest.mark.asyncio
async def test_keepalive_lease_released_on_telemetry_init_error_and_cas_preserves_newer_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "lease_cas_data"
    ws = tmp_path / "repo"
    ws.mkdir()
    WorkspaceStateStore(data_dir=data_dir).set_status(ws, STATUS_RUNNING)
    cfg = _make_cfg(
        initial_minutes=20,
        step_up_minutes=10,
        expert_idle_sleep_minutes=240,
        global_idle_sleep_minutes=240,
    )
    clock = _FakeClock(start=1_700_000_000.0)
    ekey = make_expert_key(ws, "mod_a")

    # 1. TelemetryStore init failure inside run_tick_async MUST release the claimed lease via finally
    mgr_err = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    mgr_err.record_real_activity(ws, "mod_a", cfg)
    clock.advance_min(20)

    real_telemetry_cls = TelemetryStore

    def _broken_telemetry(*_args, **_kwargs):
        raise sqlite3.OperationalError("telemetry.db locked on init")

    monkeypatch.setattr("codescope.keepalive.TelemetryStore", _broken_telemetry)
    with pytest.raises(sqlite3.OperationalError, match="telemetry.db locked"):
        await mgr_err.run_tick_async(cfg=cfg)

    # Lease must be cleared back to 0.0 (zero leak), so expert is immediately eligible again
    monkeypatch.setattr("codescope.keepalive.TelemetryStore", real_telemetry_cls)
    fresh = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    assert fresh.experts[ekey].probe_in_flight_until == 0.0
    with fresh._lock:
        due = fresh.select_next_probe_locked(clock(), cfg)
    assert due is not None and due.module_id == "mod_a"

    # 2. Stalled probe1 whose lease expired MUST NOT clear probe2's newer active lease (CAS check)
    p1_started = asyncio.Event()
    p2_started = asyncio.Event()
    p2_release = asyncio.Event()

    async def probe1(_ws: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        p1_started.set()
        await asyncio.sleep(60)
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.95)

    async def probe2(_ws: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        p2_started.set()
        await p2_release.wait()
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=0.95)

    mgr1 = KeepAliveManager(data_dir=data_dir, now_fn=clock, probe_fn=probe1)
    mgr2 = KeepAliveManager(data_dir=data_dir, now_fn=clock, probe_fn=probe2)
    mgr3 = KeepAliveManager(data_dir=data_dir, now_fn=clock, probe_fn=probe2)

    t1 = asyncio.create_task(mgr1.run_tick_async(cfg=cfg))
    await p1_started.wait()
    lease1 = mgr1.experts[ekey].probe_in_flight_until
    assert lease1 > clock()

    # Clock advances past lease1 (+125s, still well below stale guard), so mgr2 legitimately acquires lease2
    clock.now += 125.0
    t2 = asyncio.create_task(mgr2.run_tick_async(cfg=cfg))
    await p2_started.wait()
    lease2 = mgr2.experts[ekey].probe_in_flight_until
    assert lease2 > lease1

    # Cancel stalled t1 -> its finally runs CAS clear with expected_lease_until=lease1 and MUST NOT clobber lease2!
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    checker = KeepAliveManager(data_dir=data_dir, now_fn=clock)
    assert checker.experts[ekey].probe_in_flight_until == pytest.approx(lease2)
    # Concurrent mgr3 still sees mgr2's active lease and does not double-probe
    assert (await mgr3.run_tick_async(cfg=cfg))["probed"] is False

    # Allow mgr2 to complete cleanly and release lease2
    p2_release.set()
    res2 = await t2
    assert res2["probed"] is True
    assert KeepAliveManager(data_dir=data_dir, now_fn=clock).experts[ekey].probe_in_flight_until == 0.0


def test_keepalive_malformed_legacy_json_structure_does_not_crash_init(tmp_path: Path) -> None:
    cfg = _make_cfg()
    ws = tmp_path / "repo"
    ws.mkdir()

    corrupt_payloads = [
        {"global_last_real_ask_at": 1_700_000_000.0, "providers": "corrupt", "experts": ["bad"]},
        {"global_last_real_ask_at": 1_700_000_000.0, "providers": {"p1": {}}, "experts": "not_a_dict"},
        {"global_last_real_ask_at": 1_700_000_000.0, "providers": 123, "experts": {}},
    ]
    for idx, payload in enumerate(corrupt_payloads):
        dd = tmp_path / f"corrupt_{idx}"
        dd.mkdir(parents=True)
        (dd / "keepalive_state.json").write_text(json.dumps(payload), encoding="utf-8")

        mgr = KeepAliveManager(data_dir=dd)
        assert mgr.providers == {}
        assert mgr.experts == {}
        # Subsequent real activity works normally on the initialized SQLite DB
        mgr.record_real_activity(ws, "core", cfg, hit_rate=0.9)
        assert len(mgr.get_snapshot(cfg=cfg)["experts"]) == 1


@pytest.mark.asyncio
async def test_keepalive_expected_probe_skip_pauses_immediately_without_error_pollution(tmp_path: Path) -> None:
    clock = _FakeClock()
    ws = tmp_path / "repo"
    ws.mkdir()
    data_dir = tmp_path / "data"
    WorkspaceStateStore(data_dir=data_dir).set_status(ws, STATUS_RUNNING)

    cfg = _make_cfg(
        initial_minutes=20,
        step_up_minutes=10,
        max_refreshes_per_expert=3,
        expert_idle_sleep_minutes=240,
        global_idle_sleep_minutes=240,
    )

    scripted_answers: list[ExpertAnswer] = [
        ExpertAnswer(
            module_id="mod_a",
            ok=False,
            text="",
            error_message="No matching warm agy anchor",
            probe_skipped_reason="no_matching_anchor",
        ),
        ExpertAnswer(module_id="mod_a", ok=True, text="OK", cache_hit_rate=0.97),
        ExpertAnswer(
            module_id="mod_a",
            ok=False,
            text="",
            error_message="Workspace stopped during probe.",
            probe_skipped_reason="workspace_stopped",
        ),
        ExpertAnswer(
            module_id="mod_a",
            ok=False,
            text="",
            error_message="HTTP 503 upstream failure",
            probe_skipped_reason="",
        ),
    ]
    probe_calls: list[str] = []

    async def scripted_probe(_ws: str, mod: str, _cfg: CodeScopeConfig, _tel: TelemetryStore) -> ExpertAnswer:
        probe_calls.append(mod)
        return scripted_answers.pop(0)

    mgr = KeepAliveManager(data_dir=data_dir, now_fn=clock, probe_fn=scripted_probe)
    ekey = make_expert_key(ws, "mod_a")
    pkey = make_provider_key(cfg.api.base_url, cfg.api.model)

    # 1. Expected skip (`no_matching_anchor`) immediately pauses expert without counting probe/refresh or error
    mgr.record_real_activity(ws, "mod_a", cfg)
    clock.advance_min(20)
    r_skip = await mgr.run_tick_async(cfg=cfg)
    assert r_skip["probed"] is True
    assert r_skip["ok"] is False
    assert r_skip["skipped"] is True
    assert r_skip["skipped_reason"] == "no_matching_anchor"
    assert mgr.experts[ekey].paused_after_miss is True
    assert mgr.experts[ekey].refreshes_since_real_ask == 0
    assert mgr.experts[ekey].probe_in_flight_until == 0.0
    assert mgr.providers[pkey].total_probes == 0
    assert "失败" not in mgr.providers[pkey].last_probe_result

    # Subsequent ticks do NOT repeat futile probes
    clock.advance_min(20)
    assert (await mgr.run_tick_async(cfg=cfg))["probed"] is False
    assert len(probe_calls) == 1

    # 2. New real activity resumes keep-alive and hits normally
    mgr.record_real_activity(ws, "mod_a", cfg)
    assert mgr.experts[ekey].paused_after_miss is False
    clock.advance_min(20)
    r_hit = await mgr.run_tick_async(cfg=cfg)
    assert r_hit["probed"] is True and r_hit["ok"] is True and r_hit["hit"] is True
    assert mgr.providers[pkey].total_probes == 1
    assert mgr.providers[pkey].total_hits == 1
    last_good_result = mgr.providers[pkey].last_probe_result

    # 3. `workspace_stopped` skip clears lease without mutating last_probe_result, total_probes, or paused_after_miss
    clock.advance_min(30)
    r_stopped = await mgr.run_tick_async(cfg=cfg)
    assert r_stopped["probed"] is True
    assert r_stopped["skipped"] is True
    assert r_stopped["skipped_reason"] == "workspace_stopped"
    assert mgr.providers[pkey].total_probes == 1
    assert mgr.providers[pkey].last_probe_result == last_good_result
    assert mgr.experts[ekey].paused_after_miss is False
    assert mgr.experts[ekey].refreshes_since_real_ask == 1

    # 4. Real failure (empty probe_skipped_reason) preserves legacy error accounting
    r_err = await mgr.run_tick_async(cfg=cfg)
    assert r_err["probed"] is True and r_err["ok"] is False
    assert "skipped" not in r_err
    assert mgr.providers[pkey].total_probes == 2
    assert mgr.experts[ekey].refreshes_since_real_ask == 2
    assert "探测请求失败" in mgr.providers[pkey].last_probe_result

