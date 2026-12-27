"""Tests for workspace-level expert lifecycle (start/stop, SQLite WAL state, keep-alive gating, agy pool, dashboard)."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from codescope.agy_backend import AgySessionRecord, AgySessionStore, AgyWorkerPool
from codescope.config import (
    ApiConfig,
    CodeScopeConfig,
    ContextConfig,
    KeepAliveConfig,
    ShardingConfig,
    ensure_config_file,
    load_config,
    save_config,
)
from codescope.keepalive import KeepAliveManager
from codescope.lifecycle import start_workspace_lifecycle, stop_workspace_lifecycle
from codescope.llm_client import ExpertAnswer, ask_module_async
from codescope.scanner import scan_workspace
from codescope.server import create_server
from codescope.sharder import build_shard_plan, load_shard_plan, save_shard_plan
from codescope.snapshot import build_baseline_snapshot, get_snapshot_path, save_baseline_snapshot
from codescope.telemetry import TelemetryStore
from codescope.web_dashboard import DashboardServerManager
from codescope.workspace_state import (
    STATUS_RUNNING,
    STATUS_STOPPED,
    WorkspaceStateStore,
    normalize_workspace_key,
)
from test_agy_backend import _create_fake_agy_fixture, _read_log


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_mock_openai() -> tuple[ThreadingHTTPServer, str, list[dict[str, Any]]]:
    seen_bodies: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_bodies.append(body)
            messages = body.get("messages") or []
            user_msg = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
            if "Reply with OK only." in user_msg:
                reply = "OK"
            elif "模块ID:" in user_msg:
                reply = "LLM 补生成的中文模块摘要。"
            else:
                reply = "MOCK_ANSWER\n\n## 跨模块线索\n- 无"
            payload = {
                "id": "chatcmpl-lifecycle",
                "model": body.get("model", "mock-model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            }
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}/v1", seen_bodies


def test_workspace_state_store_transitions_and_concurrency(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    # Before DB exists, read-only class helpers return None / False without creating DB
    assert WorkspaceStateStore.list_status_keys_if_exists(data_dir, STATUS_RUNNING) is None
    assert WorkspaceStateStore.is_stopped_if_tracked(data_dir, repo_a) is False
    assert not (data_dir / "workspace_runtime.db").exists()

    store = WorkspaceStateStore(data_dir=data_dir)
    assert store.get(repo_a) is None
    assert store.get_status(repo_a) == STATUS_STOPPED
    assert store.is_running(repo_a) is False
    assert WorkspaceStateStore.is_stopped_if_tracked(data_dir, repo_a) is True

    # ensure_default_stopped writes 'stopped' once and preserves 'running' on subsequent refreshes
    assert store.ensure_default_stopped(repo_a) == STATUS_STOPPED
    rec_a = store.get(repo_a)
    assert rec_a is not None and rec_a.status == STATUS_STOPPED
    store.set_status(repo_a, STATUS_RUNNING)
    assert store.is_running(repo_a) is True
    assert WorkspaceStateStore.is_stopped_if_tracked(data_dir, repo_a) is False
    assert store.ensure_default_stopped(repo_a) == STATUS_RUNNING
    assert WorkspaceStateStore.list_status_keys_if_exists(data_dir, STATUS_RUNNING) == {
        normalize_workspace_key(repo_a)
    }

    # stop_all stops tracked + extra workspaces
    stopped = store.stop_all(extra_workspaces=[repo_b])
    assert str(repo_a.resolve()) in stopped
    assert str(repo_b.resolve()) in stopped
    assert store.is_running(repo_a) is False
    rec_b = store.get(repo_b)
    assert rec_b is not None and rec_b.status == STATUS_STOPPED

    # delete removes row cleanly and is_stopped_if_tracked treats deleted workspace as inactive
    store.delete(repo_b)
    assert store.get(repo_b) is None
    assert WorkspaceStateStore.is_stopped_if_tracked(data_dir, repo_b) is True

    # Concurrent WAL initialization and updates across threads never raise database locked
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            ws = tmp_path / f"concurrent_repo_{idx}"
            ws.mkdir(exist_ok=True)
            st = WorkspaceStateStore(data_dir=tmp_path / "concurrent_data")
            st.ensure_default_stopped(ws)
            st.set_status(ws, STATUS_RUNNING)
            assert st.is_running(ws) is True
            st.set_status(ws, STATUS_STOPPED)
            rec = st.get(ws)
            assert rec is not None and rec.status == STATUS_STOPPED
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []


@pytest.mark.asyncio
async def test_keepalive_fail_closed_and_probing_down_workspace_isolation(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    probed: list[tuple[str, str]] = []
    next_rates: list[float] = [0.98, 0.01, 0.97]

    async def fake_probe(ws: str, mod: str, cfg: CodeScopeConfig, tel: TelemetryStore) -> ExpertAnswer:
        probed.append((Path(ws).name, mod))
        rate = next_rates.pop(0) if next_rates else 0.98
        return ExpertAnswer(module_id=mod, ok=True, text="OK", cache_hit_rate=rate)

    data_dir = tmp_path / "data"
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    cfg = CodeScopeConfig(
        api=ApiConfig(base_url="https://mock.local/v1", api_key="sk-test", model="mock-model"),
        keepalive=KeepAliveConfig(
            initial_minutes=20,
            step_up_minutes=10,
            step_down_minutes=5,
            min_minutes=5,
            expert_idle_sleep_minutes=240,
            global_idle_sleep_minutes=240,
        ),
    )
    mgr = KeepAliveManager(data_dir=data_dir, now_fn=lambda: now[0], probe_fn=fake_probe)

    # 1. Pre-upgrade / untracked workspaces (workspace_runtime.db does not exist yet) must NOT be probed!
    mgr.record_real_activity(repo_a, "mod_a", cfg)
    mgr.record_real_activity(repo_b, "mod_b", cfg)
    now[0] += 25 * 60.0
    tick_unstarted = await mgr.run_tick_async(cfg=cfg)
    assert tick_unstarted["probed"] is False
    snap0 = mgr.get_snapshot(cfg=cfg)
    assert all(e["sleep_reason"] == "workspace_stopped" for e in snap0["experts"])

    # 2. Starting ONLY repo_a allows repo_a probes while repo_b stays paused
    ws_state = WorkspaceStateStore(data_dir=data_dir)
    ws_state.set_status(repo_a, STATUS_RUNNING)
    ws_state.set_status(repo_b, STATUS_STOPPED)
    tick_a = await mgr.run_tick_async(cfg=cfg)
    assert tick_a["probed"] is True
    assert tick_a["module_id"] == "mod_a"
    assert probed == [("repo_a", "mod_a")]

    # Next tick must NOT probe stopped repo_b
    tick_b = await mgr.run_tick_async(cfg=cfg)
    assert tick_b["probed"] is False

    # 3. Multi-workspace probing_down isolation: stopped repo_b has NEWEST last_real_ask_at,
    #    running repo_a has mod_a1 (miss at 20m) and mod_a2 (recent running expert).
    #    probing_down MUST pick running mod_a2 (NOT stopped repo_b) so TTL discovery does NOT stall!
    mgr2 = KeepAliveManager(data_dir=tmp_path / "data_iso", now_fn=lambda: now[0], probe_fn=fake_probe)
    ws_state2 = WorkspaceStateStore(data_dir=tmp_path / "data_iso")
    ws_state2.set_status(repo_a, STATUS_RUNNING)
    ws_state2.set_status(repo_b, STATUS_STOPPED)
    next_rates[:] = [0.01, 0.97]  # 20m MISS on mod_a1 -> 15m HIT on mod_a2
    probed.clear()

    mgr2.record_real_activity(repo_a, "mod_a1", cfg)
    now[0] += 10 * 60.0
    mgr2.record_real_activity(repo_a, "mod_a2", cfg)
    now[0] += 2 * 60.0
    mgr2.record_real_activity(repo_b, "mod_stopped_newest", cfg)  # newest overall, but repo_b is STOPPED!
    now[0] += 8 * 60.0  # mod_a1 is 20m idle, mod_a2 is 10m idle (< 15m down target)

    r_miss = await mgr2.run_tick_async(cfg=cfg)
    assert r_miss["probed"] is True and r_miss["module_id"] == "mod_a1" and r_miss["mode"] == "probing_down"
    assert r_miss["current_interval_min"] == 15

    now[0] += 5 * 60.0  # mod_a2 reaches 15m idle -> MUST be probed and lock 15m!
    r_down_hit = await mgr2.run_tick_async(cfg=cfg)
    assert r_down_hit["probed"] is True
    assert r_down_hit["module_id"] == "mod_a2"
    assert r_down_hit["mode"] == "locked"
    assert r_down_hit["current_interval_min"] == 15
    assert probed == [("repo_a", "mod_a1"), ("repo_a", "mod_a2")]

    # 4. remove_workspace purges tracked experts cleanly
    removed = mgr2.remove_workspace(repo_b)
    assert removed == 1
    assert all(e["module_id"] != "mod_stopped_newest" for e in mgr2.get_snapshot(cfg=cfg)["experts"])


@pytest.mark.asyncio
async def test_agy_worker_pool_stop_isolation_reaper_and_inflight_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin, log_path = _create_fake_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    other_data_dir = tmp_path / "other_data"
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    (repo_a / "svc_a").mkdir(parents=True)
    (repo_b / "svc_b").mkdir(parents=True)
    (repo_a / "svc_a" / "a.py").write_text("def run_a():\n    return 'A'\n", encoding="utf-8")
    (repo_b / "svc_b" / "b.py").write_text("def run_b():\n    return 'B'\n", encoding="utf-8")

    cfg = CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model="gemini-helium-medium",
            agy_bin=str(fake_bin),
            agy_agent="codescope-expert",
            agy_idle_close_seconds=2400,
            max_retries=2,
        ),
        sharding=ShardingConfig(target_tokens=5000, max_tokens=10000),
        context=ContextConfig(update_mode="diff_overlay"),
    )

    def _prep(ws: Path, dd: Path):
        scan = scan_workspace(ws)
        plan = build_shard_plan(scan, cfg.sharding)
        save_shard_plan(plan, data_dir=dd)
        snap = build_baseline_snapshot(plan, scan)
        save_baseline_snapshot(snap, data_dir=dd)
        return plan, scan, snap, plan.shards[0].module_id

    plan_a, scan_a, snap_a, mod_a = _prep(repo_a, data_dir)
    plan_b, scan_b, snap_b, mod_b = _prep(repo_b, data_dir)
    plan_other, scan_other, snap_other, mod_other = _prep(repo_b, other_data_dir)

    ws_state = WorkspaceStateStore(data_dir=data_dir)
    ws_state.set_status(repo_a, STATUS_RUNNING)
    ws_state.set_status(repo_b, STATUS_RUNNING)
    WorkspaceStateStore(data_dir=other_data_dir).set_status(repo_b, STATUS_RUNNING)

    store = TelemetryStore(data_dir=data_dir)
    other_store = TelemetryStore(data_dir=other_data_dir)
    pool = AgyWorkerPool(reaper_interval_seconds=60.0)
    try:
        ans_a = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="Q A1",
            config=cfg, telemetry=store, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        ans_b = await ask_module_async(
            plan=plan_b, scan=scan_b, module_id=mod_b, question="Q B1",
            config=cfg, telemetry=store, snapshot=snap_b, data_dir=data_dir, agy_pool=pool,
        )
        ans_other = await ask_module_async(
            plan=plan_other, scan=scan_other, module_id=mod_other, question="Q OTHER",
            config=cfg, telemetry=other_store, snapshot=snap_other, data_dir=other_data_dir, agy_pool=pool,
        )
        assert ans_a.ok and ans_b.ok and ans_other.ok
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 1
        assert pool.count_workspace_workers(repo_b, data_dir=data_dir) == 1
        assert pool.count_workspace_workers(repo_b, data_dir=other_data_dir) == 1
        logs_initial = _read_log(log_path)
        pid_b = logs_initial[1]["pid"]

        # 1. Stop ONLY repo_a -> repo_a pipe closes immediately, repo_b pipe stays warm on the exact same PID
        closed_a = await pool.close_workspace_workers(repo_a, data_dir=data_dir)
        assert closed_a == 1
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 0
        assert pool.count_workspace_workers(repo_b, data_dir=data_dir) == 1

        ans_b2 = await ask_module_async(
            plan=plan_b, scan=scan_b, module_id=mod_b, question="Q B2",
            config=cfg, telemetry=store, snapshot=snap_b, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_b2.ok
        assert _read_log(log_path)[-1]["pid"] == pid_b

        # 2. In-flight stop race: start slow Turn 2 on repo_a, then stop repo_a mid-flight.
        #    Must abort cleanly without destroying persisted conversation_id, without Turn-1 retry, and with 0 zombie workers!
        ws_state.set_status(repo_a, STATUS_RUNNING)
        sess_store = AgySessionStore(data_dir=data_dir)
        skey_a = sess_store.make_key(repo_a, mod_a, cfg.api.model, cfg.api.agy_agent)
        saved_before = sess_store.get(skey_a)
        assert saved_before is not None and saved_before.conversation_id

        log_count_before_race = len(_read_log(log_path))
        inflight_task = asyncio.create_task(
            ask_module_async(
                plan=plan_a, scan=scan_a, module_id=mod_a, question="SLEEP_CANCEL slow turn",
                config=cfg, telemetry=store, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
            )
        )
        await asyncio.sleep(0.35)
        stop_res = await stop_workspace_lifecycle(repo_a, data_dir=data_dir, agy_pool=pool)
        assert stop_res.runtime_status == STATUS_STOPPED
        race_ans = await inflight_task
        assert race_ans.ok is False
        assert "stopped" in race_ans.error_message.lower()
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 0
        # Persisted conversation_id was NOT deleted by the stop-induced pipe kill
        saved_after = sess_store.get(skey_a)
        assert saved_after is not None and saved_after.conversation_id == saved_before.conversation_id
        # No Turn-1 fallback or retries happened after stop
        logs_after_race = _read_log(log_path)[log_count_before_race:]
        assert not any(entry.get("has_layer2") for entry in logs_after_race)

        # 3. Cross-process remove (deleting row from workspace_runtime.db) is reaped by idle reaper
        ws_state.delete(repo_b)
        reaped = await pool.reap_idle(idle_seconds=2400.0)
        assert reaped == 1
        assert pool.count_workspace_workers(repo_b, data_dir=data_dir) == 0
        # other_data_dir worker is untouched
        assert pool.count_workspace_workers(repo_b, data_dir=other_data_dir) == 1

        # 4. close_all_workers(data_dir=data_dir) is scoped to data_dir and keeps other_data_dir & pool loop alive
        ws_state.set_status(repo_a, STATUS_RUNNING)
        ans_a2 = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="Q A2 after restart",
            config=cfg, telemetry=store, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_a2.ok
        assert await pool.close_all_workers(data_dir=data_dir) == 1
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 0
        assert pool.count_workspace_workers(repo_b, data_dir=other_data_dir) == 1

        # delete_workspace purges agy_sessions.db rows for that repo
        assert sess_store.delete_workspace(repo_a) >= 1
        assert sess_store.get(skey_a) is None
    finally:
        await pool.close_current_loop_workers()


def test_dashboard_workspace_start_stop_warmup_remove_and_safety_guards(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    repo1 = tmp_path / "repo_one"
    repo2 = tmp_path / "repo_two"
    test_only_repo = tmp_path / "test_only_repo"
    (repo1 / "src").mkdir(parents=True)
    (repo1 / "src" / "app.py").write_text("def hello():\n    return 'one'\n", encoding="utf-8")
    (repo2 / "core").mkdir(parents=True)
    (repo2 / "core" / "engine.py").write_text("def run():\n    return 'two'\n", encoding="utf-8")
    (repo2 / "tests").mkdir(parents=True)
    (repo2 / "tests" / "test_engine.py").write_text("def test_run():\n    assert True\n", encoding="utf-8")
    (test_only_repo / "tests").mkdir(parents=True)
    (test_only_repo / "tests" / "test_only.py").write_text("def test_only():\n    assert True\n", encoding="utf-8")

    mock_srv, mock_url, seen_bodies = _start_mock_openai()
    save_config(
        {
            "api": {
                "provider": "openai",
                "base_url": mock_url,
                "api_key": "sk-test-lifecycle",
                "model": "mock-model",
            },
            "sharding": {"target_tokens": 5000, "max_tokens": 10000},
            "expert": {"enable_internal_rg": True, "max_tool_rounds": 2},
        },
        data_dir=data_dir,
    )

    port = _pick_free_port()
    mgr = DashboardServerManager(data_dir=data_dir)
    dash_url, _ = mgr.ensure_running(host="127.0.0.1", port=port)
    try:
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr.auth_token or ""}) as client:
            # 0. Unsafe root guard enforced on BOTH /api/workspaces/init and /api/workspaces/start
            r_unsafe_init = client.post(f"{dash_url}/api/workspaces/init", json={"workspace_path": str(Path.home())})
            assert r_unsafe_init.status_code == 400 and "拒绝" in r_unsafe_init.json()["error"]
            r_unsafe_start = client.post(f"{dash_url}/api/workspaces/start", json={"workspace_path": str(Path.home())})
            assert r_unsafe_start.status_code == 400 and "拒绝" in r_unsafe_start.json()["error"]

            # 1. /api/workspaces/init leaves repo1 in 'stopped' state and blocks /api/ask
            r_init = client.post(
                f"{dash_url}/api/workspaces/init",
                json={"workspace_path": str(repo1), "generate_summaries": False},
            )
            assert r_init.status_code == 200
            assert r_init.json()["runtime_status"] == STATUS_STOPPED
            mod1 = r_init.json()["shards"][0]["module_id"]

            r_ask_blocked = client.post(
                f"{dash_url}/api/ask",
                json={"workspace_path": str(repo1), "module_id": mod1, "question": "Blocked?", "enable_rg": False},
            )
            assert r_ask_blocked.status_code == 400
            assert "已停止" in r_ask_blocked.json()["error"]
            assert seen_bodies == []

            # 2. /api/workspaces/start on repo1 switches to 'running'; refreshing shards preserves 'running'
            r_start1 = client.post(
                f"{dash_url}/api/workspaces/start",
                json={"workspace_path": str(repo1), "warmup": False},
            )
            assert r_start1.status_code == 200
            assert r_start1.json()["runtime_status"] == STATUS_RUNNING
            assert r_start1.json()["auto_initialized"] is False

            r_ref1 = client.post(
                f"{dash_url}/api/shards/refresh",
                json={"workspace_path": str(repo1), "generate_summaries": False},
            )
            assert r_ref1.status_code == 200
            assert r_ref1.json()["runtime_status"] == STATUS_RUNNING

            r_ask_ok = client.post(
                f"{dash_url}/api/ask",
                json={"workspace_path": str(repo1), "module_id": mod1, "question": "Explain app", "enable_rg": False},
            )
            assert r_ask_ok.status_code == 200 and r_ask_ok.json()["ok"] is True

            # 3. /api/workspaces/start on UNINITIALIZED repo2 with warmup=True:
            #    - auto-inits & warms ONLY non-test shards
            #    - preserves OpenAI `tools` + `tool_choice="none"` for byte-identical prefix cache key
            #    - records telemetry under kind="keepalive" (NOT polluting kind="ask")
            seen_before_warm = len(seen_bodies)
            r_start2 = client.post(
                f"{dash_url}/api/workspaces/start",
                json={"workspace_path": str(repo2), "warmup": True, "include_tests": False},
            )
            assert r_start2.status_code == 200
            s2 = r_start2.json()
            assert s2["auto_initialized"] is True
            assert s2["runtime_status"] == STATUS_RUNNING
            assert s2["warmed_count"] == 1
            assert s2["failed_count"] == 0

            warm_bodies = seen_bodies[seen_before_warm:]
            assert len(warm_bodies) == 1
            assert "tools" in warm_bodies[0] and warm_bodies[0].get("tool_choice") == "none"

            st_after_warm = client.get(f"{dash_url}/api/state").json()
            assert st_after_warm["summary"]["by_kind"]["ask"]["requests"] == 1
            assert st_after_warm["summary"]["by_kind"]["keepalive"]["requests"] == 1

            # 4. Test-only repo with warmup=True & include_tests=False skips warmup honestly; include_tests=True warms it
            r_t_skip = client.post(
                f"{dash_url}/api/workspaces/start",
                json={"workspace_path": str(test_only_repo), "warmup": True, "include_tests": False},
            )
            assert r_t_skip.status_code == 200
            assert r_t_skip.json()["warmed_count"] == 0
            assert r_t_skip.json()["warmup_skipped_reason"] == "no_matching_shards"

            r_t_inc = client.post(
                f"{dash_url}/api/workspaces/start",
                json={"workspace_path": str(test_only_repo), "warmup": True, "include_tests": True},
            )
            assert r_t_inc.status_code == 200
            assert r_t_inc.json()["warmed_count"] == 1

            # 5. Stopping non-existent untracked path does NOT insert a ghost row into workspace_runtime.db
            ghost_path = tmp_path / "never_existed_repo"
            r_ghost = client.post(
                f"{dash_url}/api/workspaces/stop",
                json={"workspace_path": str(ghost_path)},
            )
            assert r_ghost.status_code == 200
            assert r_ghost.json()["ignored_untracked"] is True
            assert WorkspaceStateStore(data_dir=data_dir).get(ghost_path) is None

            # 6. /api/workspaces/remove cleans up workspace_runtime.db, keepalive_state.json, AND agy_sessions.db
            AgySessionStore(data_dir=data_dir).upsert(
                AgySessionRecord(
                    session_key=AgySessionStore.make_key(repo2, "core", "gemini-helium-medium", "codescope-expert"),
                    workspace_path=str(repo2.resolve()),
                    module_id="core",
                    model="gemini-helium-medium",
                    agent="codescope-expert",
                    conversation_id="conv-test-cleanup",
                    prefix_hash="abc",
                    layer4_hash="def",
                    turn_count=1,
                    mutation_seq=1,
                    last_used_at=1.0,
                )
            )
            r_rm2 = client.post(
                f"{dash_url}/api/workspaces/remove",
                json={"workspace_path": str(repo2), "clear_telemetry": False},
            )
            assert r_rm2.status_code == 200
            rm_data = r_rm2.json()
            assert rm_data["removed_state"] is True
            assert rm_data["removed_keepalive"] >= 1
            assert rm_data["removed_agy_sessions"] == 1
            assert WorkspaceStateStore(data_dir=data_dir).get(repo2) is None
            st_after_rm = client.get(f"{dash_url}/api/state").json()
            assert all(
                normalize_workspace_key(e["workspace_path"]) != normalize_workspace_key(repo2)
                for e in st_after_rm["keepalive"]["experts"]
            )

            # 7. /api/workspaces/stop with all_workspaces=True stops remaining repos cleanly
            r_stop_all = client.post(
                f"{dash_url}/api/workspaces/stop",
                json={"all_workspaces": True},
            )
            assert r_stop_all.status_code == 200
            st_end = client.get(f"{dash_url}/api/state").json()
            assert st_end["shards_by_workspace"][str(repo1.resolve())]["runtime_status"] == STATUS_STOPPED
            assert st_end["shards_by_workspace"][str(test_only_repo.resolve())]["runtime_status"] == STATUS_STOPPED
    finally:
        mgr.stop()
        mock_srv.shutdown()
        mock_srv.server_close()


def test_config_atomic_concurrent_read_write_preserves_updates(tmp_path: Path) -> None:
    data_dir = tmp_path / "cfg_data"
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    # 4 writers updating disjoint config sections + 4 concurrent readers / initializers
    section_updates = [
        {"sharding": {"target_tokens": 123456}},
        {"pricing": {"input_per_1m": 4.25}},
        {"keepalive": {"initial_minutes": 42}},
        {"context": {"diff_unified_lines": 9}},
    ]

    def _writer(patch: dict[str, Any]) -> None:
        try:
            barrier.wait()
            for _ in range(10):
                save_config(patch, data_dir=data_dir)
        except Exception as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            barrier.wait()
            for _ in range(15):
                ensure_config_file(data_dir)
                cfg = load_config(data_dir=data_dir, apply_env=False)
                assert cfg.sharding.target_tokens >= 1000
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(u,)) for u in section_updates]
    threads += [threading.Thread(target=_reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert errors == []
    assert (data_dir / ".config.lock").exists()
    final_cfg = load_config(data_dir=data_dir, apply_env=False)
    assert final_cfg.sharding.target_tokens == 123456
    assert final_cfg.pricing.input_per_1m == 4.25
    assert final_cfg.keepalive.initial_minutes == 42
    assert final_cfg.context.diff_unified_lines == 9


@pytest.mark.asyncio
async def test_stop_workspace_existing_uninitialized_dir_is_ignored_without_db_write(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    plain_dir = tmp_path / "plain_uninitialized_folder"
    plain_dir.mkdir()

    res = await stop_workspace_lifecycle(plain_dir, data_dir=data_dir)
    assert res.ignored_untracked is True
    assert res.stopped_workspaces == []
    assert WorkspaceStateStore(data_dir=data_dir).get(plain_dir) is None


@pytest.mark.asyncio
async def test_init_workspace_missing_dir_and_existing_repo_summary_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODESCOPE_API_KEY", raising=False)
    monkeypatch.delenv("CODESCOPE_PROVIDER", raising=False)
    monkeypatch.delenv("CODESCOPE_BASE_URL", raising=False)
    monkeypatch.delenv("CODESCOPE_MODEL", raising=False)

    data_dir = tmp_path / "data"
    repo = tmp_path / "demo_repo"
    (repo / "core").mkdir(parents=True)
    (repo / "core" / "service.py").write_text("def handle():\n    return 'ok'\n", encoding="utf-8")

    def _text(res: Any) -> str:
        return "\n".join(getattr(c, "text", str(c)) for c in (res.content or []))

    mcp, dash_mgr = create_server(data_dir=data_dir, start_dashboard=False)
    mock_srv, mock_url, _ = _start_mock_openai()
    try:
        # 1. Missing directory returns clear error without creating state directory
        missing_dir = tmp_path / "no_such_repo_dir"
        out_missing = _text(await mcp.call_tool("init_workspace", {"workspace_path": str(missing_dir)}))
        assert "目标目录不存在" in out_missing
        assert not (data_dir / "state").exists()

        # 2. First init with generate_summaries=True while backend is unconfigured surfaces explicit skip notice
        save_config({"api": {"provider": "openai", "api_key": ""}}, data_dir=data_dir)
        out_unconf = _text(
            await mcp.call_tool(
                "init_workspace",
                {"workspace_path": str(repo), "generate_summaries": True, "wait_for_summaries": True},
            )
        )
        assert "已重新构建分片基线" in out_unconf
        assert "后端模型尚未配置" in out_unconf

        plan_before = load_shard_plan(repo, data_dir=data_dir)
        assert plan_before is not None
        snap_path = get_snapshot_path(repo, data_dir=data_dir)
        snap_bytes_before = snap_path.read_bytes()

        # 3. Configure backend and call init_workspace(refresh=False, generate_summaries=True, wait_for_summaries=True)
        #    Must generate summaries on existing shards WITHOUT rebuilding baseline or snapshot!
        save_config(
            {
                "api": {
                    "provider": "openai",
                    "base_url": mock_url,
                    "api_key": "sk-summary-test",
                    "model": "mock-model",
                }
            },
            data_dir=data_dir,
        )
        out_sum = _text(
            await mcp.call_tool(
                "init_workspace",
                {
                    "workspace_path": str(repo),
                    "refresh": False,
                    "generate_summaries": True,
                    "wait_for_summaries": True,
                },
            )
        )
        assert "已加载现有分片基线" in out_sum
        assert "已更新 1 个模块摘要" in out_sum
        assert "LLM 补生成的中文模块摘要。" in out_sum

        plan_after = load_shard_plan(repo, data_dir=data_dir)
        assert plan_after is not None
        assert plan_after.baseline_mtime_ns == plan_before.baseline_mtime_ns
        assert snap_path.read_bytes() == snap_bytes_before
        assert plan_after.shards[0].summary == "LLM 补生成的中文模块摘要。"

        # 4. stop_workspace MCP tool on existing uninitialized folder reports untracked without writing DB
        uninit_dir = tmp_path / "existing_but_uninit"
        uninit_dir.mkdir()
        out_stop = _text(await mcp.call_tool("stop_workspace", {"workspace_path": str(uninit_dir)}))
        assert "尚未初始化且无 CodeScope 运行记录" in out_stop
        assert WorkspaceStateStore(data_dir=data_dir).get(uninit_dir) is None
    finally:
        dash_mgr.stop()
        mock_srv.shutdown()
        mock_srv.server_close()
