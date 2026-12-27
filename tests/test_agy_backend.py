"""Unit, security, concurrency & integration tests for CodeScope's `agy_cli` pure-context backend."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import codescope.agy_backend as agy_backend
from codescope.agy_backend import (
    AgySessionRecord,
    AgySessionStore,
    AgyWorkerPool,
    build_agy_turn1_messages,
    extract_agy_turn_usage,
    parse_agy_models_output,
    resolve_agy_binary,
    split_utf8_chunks,
)
from codescope.config import (
    ApiConfig,
    CodeScopeConfig,
    ContextConfig,
    KeepAliveConfig,
    PricingConfig,
    ShardingConfig,
    load_config,
    save_config,
    validate_agy_bin_path,
    validate_agy_identifier,
)
from codescope.keepalive import KeepAliveManager, make_provider_key_for_config
from codescope.llm_client import (
    ask_module_async,
    ask_modules_parallel_async,
    generate_module_summaries_async,
    is_backend_configured,
    list_models_async,
    ping_api_async,
    probe_module_cache_async,
)
from codescope.scanner import scan_workspace
from codescope.sharder import build_shard_plan, save_shard_plan
from codescope.snapshot import build_baseline_snapshot, save_baseline_snapshot
from codescope.telemetry import TelemetryStore
from codescope.web_dashboard import DashboardServerManager
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore


def _create_fake_agy_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Create a deterministic fake agy python script + valid agy.exe/agy sentinel and bind test exec prefix."""
    log_path = tmp_path / "fake_agy_log.jsonl"
    state_dir = tmp_path / "fake_agy_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    script_path = tmp_path / "fake_agy.py"

    # Sentinel file with valid native basename so production path validation passes cleanly
    fake_bin_name = "agy.exe" if os.name == "nt" else "agy"
    fake_bin = tmp_path / fake_bin_name
    fake_bin.write_bytes(b"placeholder")
    if os.name != "nt":
        fake_bin.chmod(0o755)

    script_code = f'''
import json
import os
import sys
import time
import uuid
from pathlib import Path

LOG_PATH = Path({str(log_path)!r})
STATE_DIR = Path({str(state_dir)!r})

args = sys.argv[1:]
if args and args[0] == "acp":
    sys.stderr.write("error: unknown subcommand 'acp'\\n")
    sys.exit(2)
if args and args[0] == "models":
    print("Fetching available models...")
    print("gemini-helium-medium\\tGemini Helium (Medium)")
    print("gemini-4-neon-high\\tGemini Neon (High)")
    print("claude-sonnet-5-5-medium\\tClaude Sonnet 5.5 (Medium)")
    sys.exit(0)

def get_flag(name: str, default: str = "") -> str:
    if name in args:
        idx = args.index(name)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

model = get_flag("--model", "gemini-helium-medium")
agent = get_flag("--agent", "")
conv_arg = get_flag("--conversation", "")
cid = conv_arg or f"conv-{{uuid.uuid4().hex[:8]}}"

fail_file = STATE_DIR / f"fail_{{cid}}.flag"
if conv_arg and fail_file.exists():
    fail_file.unlink(missing_ok=True)
    err_ev = {{
        "event": "result",
        "result": {{
            "conversation_id": cid,
            "status": "ERROR",
            "response": "",
            "error": f"Session not found: {{cid}}",
            "duration_seconds": 0.01,
            "num_turns": 0,
            "usage": {{"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "total_tokens": 0}},
        }},
    }}
    print(json.dumps(err_ev), flush=True)
    sys.exit(1)

print(json.dumps({{"event": "init", "conversation_id": cid, "init": {{"model": model, "agent": agent}}}}), flush=True)

conv_file = STATE_DIR / f"{{cid}}.json"
conv_state = {{"turns": 0, "cum_in": 0, "cum_out": 0, "cum_cache": 0}}
if conv_file.is_file():
    try:
        conv_state = json.loads(conv_file.read_text(encoding="utf-8"))
    except Exception:
        pass

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    content = str((msg.get("message") or {{}}).get("content") or "")
    conv_state["turns"] += 1
    turn_no = conv_state["turns"]

    if "SLEEP_PARALLEL" in content:
        time.sleep(0.25)
    elif "SLEEP_CANCEL" in content:
        time.sleep(2.5)
    elif "HANG_FOREVER" in content:
        time.sleep(30.0)

    if "SIMULATE_QUOTA_ERROR" in content:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"pid": os.getpid(), "cid": cid, "resumed_arg": conv_arg, "error_sim": "quota"}}) + "\\n")
        err_ev = {{
            "event": "result",
            "result": {{
                "conversation_id": cid,
                "status": "ERROR",
                "response": "",
                "error": "Quota exhausted for account",
                "duration_seconds": 0.02,
                "num_turns": 0,
                "usage": {{"input_tokens": 250, "output_tokens": 0, "cache_read_tokens": 0, "total_tokens": 250}},
            }},
        }}
        print(json.dumps(err_ev), flush=True)
        continue

    if "SIMULATE_AUTH_ERROR" in content:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"pid": os.getpid(), "cid": cid, "resumed_arg": conv_arg, "error_sim": "auth"}}) + "\\n")
        err_ev = {{
            "event": "result",
            "result": {{
                "conversation_id": cid,
                "status": "ERROR",
                "response": "",
                "error": "401 Unauthorized: not logged in",
                "duration_seconds": 0.02,
                "num_turns": 0,
                "usage": {{"input_tokens": 100, "output_tokens": 0, "cache_read_tokens": 0, "total_tokens": 100}},
            }},
        }}
        print(json.dumps(err_ev), flush=True)
        continue

    if "SIMULATE_TRANSIENT_503_ONCE" in content:
        flag_503 = STATE_DIR / "transient_503_once.flag"
        if flag_503.exists():
            flag_503.unlink(missing_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({{"pid": os.getpid(), "cid": cid, "resumed_arg": conv_arg, "error_sim": "503"}}) + "\\n")
            time.sleep(0.05)
            err_ev = {{
                "event": "result",
                "result": {{
                    "conversation_id": cid,
                    "status": "ERROR",
                    "response": "",
                    "error": "HTTP 503 Service Temporarily Unavailable",
                    "duration_seconds": 0.05,
                    "num_turns": 0,
                    "usage": {{"input_tokens": 500, "output_tokens": 20, "cache_read_tokens": 100, "total_tokens": 620}},
                }},
            }}
            print(json.dumps(err_ev), flush=True)
            sys.exit(1)

    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{
            "pid": os.getpid(),
            "cid": cid,
            "resumed_arg": conv_arg,
            "model": model,
            "agent": agent,
            "turn": turn_no,
            "has_layer2": "[LAYER 2: MODULE COLD ZONE]" in content,
            "has_updated_l4": "[UPDATED LAYER 4 OVERLAY]" in content,
            "has_unchanged": "[CONTEXT STATUS]" in content,
            "is_probe": content.strip() == "Reply with OK only.",
            "content_len": len(content),
            "cwd": os.getcwd(),
        }}, ensure_ascii=False) + "\\n")

    if content.strip() == "Reply with OK only.":
        reply = "OK"
    elif "NOT_IN_MODULE" in content and ("mod_b/b.py" in content or "`mod_b`" in content or "mod-b" in content):
        reply = "NOT_IN_MODULE"
    elif "核心职责" in content and "模块ID:" in content:
        reply = "负责模块核心业务逻辑与数据处理。"
    elif "TAG_Q3" in content:
        reply = "ANSWER_FOR_Q3"
    elif "SLEEP_CANCEL" in content:
        reply = "STALE_CANCELLED_ANSWER"
    else:
        reply = f"FAKE_REPLY pid={{os.getpid()}} cid={{cid}} turn={{turn_no}}\\n\\n## 跨模块线索\\n- 无"

    if turn_no == 1:
        step_in, step_cache, step_out = 8000, 0, 100
    else:
        step_in, step_cache, step_out = 400, 7600, 80

    conv_state["cum_in"] += step_in
    conv_state["cum_out"] += step_out
    conv_state["cum_cache"] += step_cache
    conv_file.write_text(json.dumps(conv_state), encoding="utf-8")

    step_ev = {{
        "event": "step_update",
        "step_update": {{
            "conversation_id": cid,
            "step_index": turn_no * 2,
            "state": "DONE",
            "step_type": "agent_response",
            "text_delta": reply,
            "usage": {{
                "input_tokens": step_in,
                "output_tokens": step_out,
                "thinking_tokens": 20,
                "cache_read_tokens": step_cache,
                "total_tokens": step_in + step_out,
            }},
        }},
    }}
    res_ev = {{
        "event": "result",
        "result": {{
            "conversation_id": cid,
            "status": "SUCCESS",
            "response": reply + "\\n",
            "duration_seconds": 0.05,
            "num_turns": turn_no,
            "usage": {{
                "input_tokens": conv_state["cum_in"],
                "output_tokens": conv_state["cum_out"],
                "cache_read_tokens": conv_state["cum_cache"],
                "total_tokens": conv_state["cum_in"] + conv_state["cum_out"],
            }},
        }},
    }}
    print(json.dumps(step_ev, ensure_ascii=False), flush=True)
    print(json.dumps(res_ev, ensure_ascii=False), flush=True)
'''
    script_path.write_text(script_code, encoding="utf-8")
    monkeypatch.setattr(agy_backend, "_build_agy_exec_prefix", lambda _bin: [sys.executable, str(script_path)])
    return fake_bin, log_path


def _read_log(log_path: Path) -> list[dict]:
    if not log_path.is_file():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_extract_agy_turn_usage_and_models_parser() -> None:
    # 1. Observed agy 1.6.4 separate format where cached > uncached input_tokens
    pt, ct, ot = extract_agy_turn_usage(
        [{"input_tokens": 2273, "cache_read_tokens": 6220, "output_tokens": 98, "thinking_tokens": 94, "total_tokens": 2371}],
        result_usage={"input_tokens": 10550, "cache_read_tokens": 6220, "output_tokens": 222, "total_tokens": 10772},
    )
    assert (pt, ct, ot) == (8493, 6220, 98)

    # 2. Separate agy schema where uncached >= cached and thinking_tokens is non-zero
    pt_big_diff, ct_big_diff, ot_big_diff = extract_agy_turn_usage(
        [{"input_tokens": 5000, "cache_read_tokens": 4000, "output_tokens": 200, "thinking_tokens": 500, "total_tokens": 5700}]
    )
    assert (pt_big_diff, ct_big_diff, ot_big_diff) == (9000, 4000, 200)

    # 3. Separate format where total_tokens == input_tokens + cache_read_tokens + output_tokens
    pt_sep_tot, ct_sep_tot, ot_sep_tot = extract_agy_turn_usage(
        [{"input_tokens": 10000, "cache_read_tokens": 8000, "output_tokens": 200, "total_tokens": 18200}]
    )
    assert (pt_sep_tot, ct_sep_tot, ot_sep_tot) == (18000, 8000, 200)

    # 4. OpenAI-style inclusive prompt_tokens + cached_tokens (must NOT double-count!)
    pt_inc, ct_inc, ot_inc = extract_agy_turn_usage(
        [{"prompt_tokens": 10000, "cached_tokens": 8000, "completion_tokens": 200, "total_tokens": 10200}]
    )
    assert (pt_inc, ct_inc, ot_inc) == (10000, 8000, 200)

    # 5. Multi-step turn sums only current-turn step_updates
    pt2, ct2, ot2 = extract_agy_turn_usage(
        [
            {"input_tokens": 1000, "cache_read_tokens": 9000, "output_tokens": 100, "total_tokens": 1100},
            {"input_tokens": 120, "cache_read_tokens": 0, "output_tokens": 10, "total_tokens": 130},
        ]
    )
    assert (pt2, ct2, ot2) == (10120, 9000, 110)

    models = parse_agy_models_output(
        "Fetching available models...\n"
        "gemini-helium-medium\tGemini Helium (Medium)\n"
        "gemini-4-neon-xhigh   Gemini Neon (XHigh)\n"
        "claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)\n"
    )
    assert [m["id"] for m in models] == ["gemini-helium-medium", "gemini-4-neon-xhigh", "claude-sonnet-5-5-medium"]
    assert models[0]["context_length"] == 512_000
    assert models[0]["name"] == "Gemini Helium (Medium)"
    assert models[2]["context_length"] == 0


def test_security_agy_bin_and_identifier_validation(tmp_path: Path) -> None:
    # Reject UNC/SMB paths before any filesystem touch
    for bad_bin in (
        r"\\evil-host\share\agy.exe",
        "//evil-host/share/agy",
        r"C:\Windows\System32\calc.exe",
        str(tmp_path / "agy.cmd"),
        str(tmp_path / "agy.bat"),
        str(tmp_path / "agy.ps1"),
        "python.exe",
        "agy.exe\x00evil",
    ):
        with pytest.raises(ValueError):
            validate_agy_bin_path(bad_bin)
        assert resolve_agy_binary(bad_bin) is None

    # Reject flag injection, shell metacharacters, whitespace, and control chars
    for bad_ident in (
        "--dangerously-skip-permissions",
        "-x",
        "x&calc",
        "codescope-expert|whoami",
        "gemini helium",
        "conv\nid",
        "conv\x00id",
    ):
        with pytest.raises(ValueError):
            validate_agy_identifier(bad_ident, field_name="model")

    assert validate_agy_identifier("gemini-helium-medium", field_name="model") == "gemini-helium-medium"
    assert validate_agy_identifier("codescope-expert", field_name="agy_agent") == "codescope-expert"
    assert validate_agy_identifier("643ae21e-774a-4743-96e9-ccbd64df1646", field_name="conversation_id")


def test_config_agy_provider_default_model_and_workspace_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    repo = tmp_path / "repo"
    repo.mkdir()
    # Untrusted workspace .codescope.json must NOT override api.provider or api.agy_bin
    (repo / ".codescope.json").write_text(
        json.dumps({"api": {"provider": "agy_cli", "agy_bin": "evil.exe"}, "sharding": {"max_concurrency": 2}}),
        encoding="utf-8",
    )

    cfg = load_config(data_dir=data_dir, workspace_path=repo, apply_env=False)
    assert cfg.api.provider == "openai"
    assert cfg.api.agy_bin == ""
    assert cfg.sharding.max_concurrency == 2

    # Switching via CODESCOPE_PROVIDER=agy_cli without CODESCOPE_MODEL auto-defaults away from deepseek-chat
    monkeypatch.setenv("CODESCOPE_PROVIDER", "agy_cli")
    monkeypatch.delenv("CODESCOPE_MODEL", raising=False)
    env_switched = load_config(data_dir=data_dir, apply_env=True)
    assert env_switched.api.provider == "agy_cli"
    assert env_switched.api.model == "gemini-helium-medium"

    # Saving provider="agy_cli" without explicit model auto-switches from deepseek-chat -> gemini-helium-medium
    monkeypatch.delenv("CODESCOPE_PROVIDER", raising=False)
    saved = save_config({"api": {"provider": "agy_cli"}}, data_dir=data_dir)
    assert saved.api.provider == "agy_cli"
    assert saved.api.model == "gemini-helium-medium"
    assert make_provider_key_for_config(saved) == "agy_cli://codescope-expert::gemini-helium-medium"

    # Saving unsafe agy_bin or shell-injected agy_agent raises ValueError
    with pytest.raises(ValueError):
        save_config({"api": {"agy_bin": r"\\evil\share\agy.exe"}}, data_dir=data_dir)
    with pytest.raises(ValueError):
        save_config({"api": {"agy_agent": "x&calc"}}, data_dir=data_dir)


def test_agy_session_store_concurrent_sqlite_wal_safety(tmp_path: Path) -> None:
    data_dir = tmp_path / "wal_data"
    errors: list[Exception] = []

    def _writer(idx: int) -> None:
        try:
            store = AgySessionStore(data_dir=data_dir)
            for step in range(15):
                rec = AgySessionRecord(
                    session_key=f"ws::mod_{idx}::gemini-helium-medium::codescope-expert",
                    workspace_path="/repo",
                    module_id=f"mod_{idx}",
                    model="gemini-helium-medium",
                    agent="codescope-expert",
                    conversation_id=f"conv-{idx}-{step}",
                    prefix_hash="ph",
                    layer4_hash="l4",
                    turn_count=step + 1,
                    mutation_seq=step + 1,
                    last_used_at=float(step),
                )
                store.upsert(rec)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    final_store = AgySessionStore(data_dir=data_dir)
    for i in range(6):
        rec = final_store.get(f"ws::mod_{i}::gemini-helium-medium::codescope-expert")
        assert rec is not None
        assert rec.conversation_id == f"conv-{i}-14"
        assert rec.mutation_seq == 15


@pytest.mark.asyncio
async def test_agy_cli_session_reuse_diff_keepalive_rotation_and_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy, log_path = _create_fake_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    file_a = repo / "mod_a" / "a.py"
    file_b = repo / "mod_b" / "b.py"
    file_a.write_text("def alpha():\n    return 1\n" * 30, encoding="utf-8")
    file_b.write_text("def beta():\n    return 2\n" * 30, encoding="utf-8")

    cfg = CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model="gemini-helium-medium",
            agy_bin=str(fake_agy),
            agy_agent="codescope-expert",
            agy_session_mode="stream_json",
            agy_max_session_turns=4,
            timeout_seconds=30.0,
        ),
        sharding=ShardingConfig(target_tokens=200, max_tokens=500, max_concurrency=2),
        context=ContextConfig(update_mode="diff_overlay"),
        keepalive=KeepAliveConfig(enabled=True, initial_minutes=30, step_up_minutes=10, step_down_minutes=5, min_minutes=5),
        pricing=PricingConfig(currency="¥", input_per_1m=2.0, cached_input_per_1m=0.2, output_per_1m=3.0),
    )
    assert is_backend_configured(cfg) is True

    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, cfg.sharding)
    save_shard_plan(plan, data_dir=data_dir)
    snapshot = build_baseline_snapshot(plan, scan)
    save_baseline_snapshot(snapshot, data_dir=data_dir)
    mod_a = next(s.module_id for s in plan.shards if any("mod_a" in g for g in s.globs))
    mod_b = next(s.module_id for s in plan.shards if any("mod_b" in g for g in s.globs))

    store = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool()

    try:
        # 1. Turn 1: fresh session with full 4-layer prompt
        ans1 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="Explain alpha",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans1.ok is True
        assert ans1.prompt_tokens == 8000
        assert ans1.cached_tokens == 0
        assert "backend=agy_cli(turn=1)" in ans1.text

        logs = _read_log(log_path)
        assert len(logs) == 1
        assert logs[0]["has_layer2"] is True
        assert logs[0]["agent"] == "codescope-expert"
        assert logs[0]["cwd"].endswith("agy_cwd")
        cid1 = logs[0]["cid"]
        pid1 = logs[0]["pid"]

        # 2. Turn 2 (unchanged files): reuses warm live subprocess (same PID!) without re-sending Layer 2
        ans2 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="Follow-up on alpha",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans2.ok is True
        assert ans2.prompt_tokens == 8000
        assert ans2.cached_tokens == 7600
        assert ans2.cache_hit_rate == pytest.approx(0.95)
        assert "backend=agy_cli(turn=2)" in ans2.text

        logs = _read_log(log_path)
        assert len(logs) == 2
        assert logs[1]["pid"] == pid1
        assert logs[1]["cid"] == cid1
        assert logs[1]["has_layer2"] is False
        assert logs[1]["has_unchanged"] is True

        # 3. Turn 3 (file edited): reuses warm pipe and sends UPDATED LAYER 4 OVERLAY
        file_a.write_text("def alpha():\n    return 999\n" * 30, encoding="utf-8")
        scan2 = scan_workspace(repo)
        ans3 = await ask_module_async(
            plan=plan, scan=scan2, module_id=mod_a, question="What changed in alpha?",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans3.ok is True
        logs = _read_log(log_path)
        assert len(logs) == 3
        assert logs[2]["pid"] == pid1
        assert logs[2]["has_layer2"] is False
        assert logs[2]["has_updated_l4"] is True

        # 4. In-process keep-alive probe reuses the SAME warm live pipe (same PID!)
        probe_ans = await probe_module_cache_async(
            plan=plan, scan=scan2, module_id=mod_a, config=cfg,
            telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert probe_ans.ok is True
        assert probe_ans.cache_hit_rate == pytest.approx(0.95)
        logs = _read_log(log_path)
        assert len(logs) == 4
        assert logs[3]["is_probe"] is True
        assert logs[3]["pid"] == pid1

        # KeepAliveManager state machine works without api_key when provider=agy_cli (once workspace is running)
        WorkspaceStateStore(data_dir=data_dir).set_status(repo, STATUS_RUNNING)
        now_box = [1000.0]
        ka = KeepAliveManager(data_dir=data_dir, now_fn=lambda: now_box[0])
        ka.record_real_activity(repo, mod_a, cfg, hit_rate=0.95)
        now_box[0] += 31 * 60.0
        with ka._lock:
            due = ka.select_next_probe_locked(now_box[0], cfg)
        assert due is not None and due.module_id == mod_a

        # 4b. Cross-process keep-alive probe (separate pool) resumes via --conversation and bumps mutation_seq
        external_pool = AgyWorkerPool()
        try:
            probe_ext = await probe_module_cache_async(
                plan=plan, scan=scan2, module_id=mod_a, config=cfg,
                telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=external_pool,
            )
            assert probe_ext.ok is True
            assert probe_ext.cache_hit_rate == pytest.approx(0.95)
        finally:
            await external_pool.close_current_loop_workers()

        logs = _read_log(log_path)
        assert len(logs) == 5
        assert logs[4]["is_probe"] is True
        assert logs[4]["resumed_arg"] == cid1

        # 5. Next real ask (Turn 4 = max_turns) re-attaches via --conversation AND closes warm worker since exhausted!
        ans4 = await ask_module_async(
            plan=plan, scan=scan2, module_id=mod_a, question="Turn 4 exhausts session",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans4.ok is True
        assert ans4.cache_hit_rate == pytest.approx(0.95)
        assert "backend=agy_cli(turn=4)" in ans4.text
        logs = _read_log(log_path)
        assert len(logs) == 6
        assert logs[5]["resumed_arg"] == cid1
        assert logs[5]["pid"] != pid1

        # Exhausted session (turn_count == max_turns) must NOT be probed by keep-alive or log error telemetry!
        ka_err_before = len([r for r in store.list_requests(kind="keepalive") if r["status"] == "error"])
        probe_exhausted = await probe_module_cache_async(
            plan=plan, scan=scan2, module_id=mod_a, config=cfg,
            telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert probe_exhausted.ok is False
        assert probe_exhausted.probe_skipped_reason == "session_rotation_pending"
        assert "max_session_turns" in probe_exhausted.error_message
        ka_err_after = len([r for r in store.list_requests(kind="keepalive") if r["status"] == "error"])
        assert ka_err_after == ka_err_before

        # 6. Turn 5 rotates cleanly to a fresh session with full Turn 1
        ans5 = await ask_module_async(
            plan=plan, scan=scan2, module_id=mod_a, question="Turn 5 triggers rotation",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans5.ok is True
        assert "backend=agy_cli(turn=1)" in ans5.text
        logs = _read_log(log_path)
        assert len(logs) == 7
        assert logs[6]["cid"] != cid1
        assert logs[6]["has_layer2"] is True

        # 7. Simulate stale/deleted conversation failure -> seamless Turn-1 fallback
        sess_store = AgySessionStore(data_dir=data_dir)
        skey = sess_store.make_key(repo, mod_a, cfg.api.model, cfg.api.agy_agent)
        rec = sess_store.get(skey)
        assert rec is not None
        rec.mutation_seq += 1
        sess_store.upsert(rec)
        (tmp_path / "fake_agy_state" / f"fail_{rec.conversation_id}.flag").write_text("1", encoding="utf-8")

        ans_fallback = await ask_module_async(
            plan=plan, scan=scan2, module_id=mod_a, question="Recover from missing session",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_fallback.ok is True
        assert "backend=agy_cli(turn=1)" in ans_fallback.text

        # 8. Parallel queries + NOT_IN_MODULE gating
        par = await ask_modules_parallel_async(
            plan=plan, scan=scan2,
            queries=[
                {"module_id": mod_a, "question": "SLEEP_PARALLEL Check alpha"},
                {"module_id": mod_b, "question": "SLEEP_PARALLEL Check alpha"},
            ],
            config=cfg, telemetry=store, snapshot=snapshot,
            filter_irrelevant=True, data_dir=data_dir, agy_pool=pool,
        )
        by_mod = {a.module_id: a for a in par}
        assert by_mod[mod_a].ok is True and by_mod[mod_a].is_irrelevant is False
        assert by_mod[mod_b].ok is True and by_mod[mod_b].is_irrelevant is True

        # 9. Ping, list models, and LLM summaries
        models_res = await list_models_async(cfg)
        assert models_res["ok"] is True
        assert any(m["id"] == "gemini-helium-medium" for m in models_res["models"])

        ping_res = await ping_api_async(cfg, telemetry=store, data_dir=data_dir)
        assert ping_res["ok"] is True
        assert ping_res["reply"] == "OK"

        updated_cnt = await generate_module_summaries_async(plan, scan2, cfg, telemetry=store, data_dir=data_dir)
        assert updated_cnt == len(plan.shards)
        assert all("核心业务逻辑" in s.summary for s in plan.shards)
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_agy_cli_cancellation_no_stream_desync_and_background_reaper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy, _ = _create_fake_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("def alpha():\n    return 1\n" * 20, encoding="utf-8")

    cfg = CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model="gemini-helium-medium",
            agy_bin=str(fake_agy),
            agy_agent="codescope-expert",
            agy_session_mode="stream_json",
            agy_max_session_turns=10,
            agy_idle_close_seconds=30,
            timeout_seconds=15.0,
        ),
        sharding=ShardingConfig(target_tokens=200, max_tokens=500, max_concurrency=2),
        context=ContextConfig(update_mode="diff_overlay"),
    )
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, cfg.sharding)
    snapshot = build_baseline_snapshot(plan, scan)
    mod_a = plan.shards[0].module_id
    store = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(reaper_interval_seconds=1.0)

    try:
        # Warm Turn 1
        a1 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="Warm up",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert a1.ok is True

        # Cancel Turn 2 mid-flight -> must evict & kill warm worker so Turn 3 never reads stale output!
        t2 = asyncio.create_task(
            ask_module_async(
                plan=plan, scan=scan, module_id=mod_a, question="SLEEP_CANCEL will be cancelled",
                config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
            )
        )
        await asyncio.sleep(0.35)
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2

        # Turn 3 must return ANSWER_FOR_Q3 (NOT STALE_CANCELLED_ANSWER!)
        a3 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="TAG_Q3 Give me Q3 answer",
            config=cfg, telemetry=store, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert a3.ok is True
        assert "ANSWER_FOR_Q3" in a3.raw_content
        assert "STALE_CANCELLED_ANSWER" not in a3.raw_content

        # Background idle reaper reaps workers and clears _entries tombstones automatically
        reaped = await pool.reap_idle(idle_seconds=0.001)
        assert reaped >= 1
        assert len(pool._active_workers) == 0
    finally:
        await pool.close_current_loop_workers()


def test_split_utf8_chunks_and_turn1_chunking_never_exceeds_limit(tmp_path: Path) -> None:
    # Multi-byte UTF-8 lines + oversized single line stay strictly <= max_bytes and lossless on rejoin
    text = ("中文测试行 line content\n" * 400) + ("A" * 5000) + "\n"
    chunks = split_utf8_chunks(text, max_bytes=2000)
    assert len(chunks) > 5
    assert all(len(c.encode("utf-8")) <= 2000 for c in chunks)
    assert "".join(chunks) == text

    repo = tmp_path / "big_repo"
    (repo / "mod_big").mkdir(parents=True)
    (repo / "mod_big" / "big.py").write_text(
        "".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(600)),
        encoding="utf-8",
    )
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(target_tokens=50000, max_tokens=100000))
    from codescope.prompt_builder import assemble_module_prompt

    assembled = assemble_module_prompt(plan, scan, plan.shards[0].module_id, "Find fn_599")
    msgs = build_agy_turn1_messages(assembled, "Find fn_599", max_message_bytes=12_000)
    assert len(msgs) >= 2
    assert all(len(m.encode("utf-8")) <= 12_000 for m in msgs)
    assert "ACK" in msgs[0]
    assert "Find fn_599" in msgs[-1]


def test_dashboard_endpoints_with_agy_cli_and_security_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy, _ = _create_fake_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "dash_data"
    save_config(
        {
            "api": {
                "provider": "agy_cli",
                "model": "gemini-helium-medium",
                "agy_bin": str(fake_agy),
                "agy_agent": "codescope-expert",
            }
        },
        data_dir=data_dir,
    )

    mgr = DashboardServerManager(data_dir=data_dir)
    url, _ = mgr.ensure_running(host="127.0.0.1", port=0, daemon=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        auth_hdr = {"X-CodeScope-Token": mgr.auth_token or ""}
        req_state = urllib.request.Request(f"{url}/api/state", headers=auth_hdr, method="GET")
        with opener.open(req_state, timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["ok"] is True
        assert st["config"]["api"]["provider"] == "agy_cli"
        assert st["server"]["agy_cli"]["available"] is True

        # Unsaved agy_bin override in /api/models or /api/ping must be rejected with HTTP 400
        req_bad_models = urllib.request.Request(
            f"{url}/api/models",
            data=json.dumps({"provider": "agy_cli", "agy_bin": r"C:\Windows\System32\calc.exe"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": url, **auth_hdr},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(req_bad_models, timeout=5)
        assert exc_info.value.code == 400

        req_bad_ping = urllib.request.Request(
            f"{url}/api/ping",
            data=json.dumps({"provider": "agy_cli", "model": "x&calc"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": url, **auth_hdr},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            opener.open(req_bad_ping, timeout=5)
        assert exc_info2.value.code == 400

        # Valid /api/models and /api/ping with saved agy_bin succeed
        req_models = urllib.request.Request(
            f"{url}/api/models",
            data=json.dumps({"provider": "agy_cli", "agy_bin": str(fake_agy)}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": url, **auth_hdr},
            method="POST",
        )
        with opener.open(req_models, timeout=10) as resp:
            md = json.loads(resp.read().decode("utf-8"))
        assert md["ok"] is True
        assert any(m["id"] == "gemini-helium-medium" for m in md["models"])

        req_ping = urllib.request.Request(
            f"{url}/api/ping",
            data=json.dumps({"provider": "agy_cli", "agy_bin": str(fake_agy), "model": "gemini-helium-medium"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": url, **auth_hdr},
            method="POST",
        )
        with opener.open(req_ping, timeout=15) as resp:
            pd = json.loads(resp.read().decode("utf-8"))
        assert pd["ok"] is True
        assert pd["reply"] == "OK"
    finally:
        mgr.stop()


def test_h1_save_config_cross_host_exfil_guard_and_masked_key_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "h1_data"
    monkeypatch.delenv("CODESCOPE_API_KEY", raising=False)
    monkeypatch.delenv("CODESCOPE_BASE_URL", raising=False)

    # Initial save with plaintext key on host A
    saved = save_config(
        {
            "api": {
                "provider": "openai",
                "base_url": "https://api.host-a.example/v1",
                "api_key": "sk-secret-host-a-1234567890",
                "model": "model-a",
            }
        },
        data_dir=data_dir,
    )
    assert saved.api.api_key == "sk-secret-host-a-1234567890"

    # Masked placeholders containing '...' or '***' must NEVER overwrite disk key
    for placeholder in ("sk-s...7890", "sk-fake...9999", "***", "sk***1"):
        same_host = save_config(
            {"api": {"base_url": "https://api.host-a.example/v1", "api_key": placeholder}},
            data_dir=data_dir,
        )
        assert same_host.api.api_key == "sk-secret-host-a-1234567890"

    # Changing base_url host without new key and without clear_api_key=True must raise ValueError
    for bad_update in (
        {"api": {"base_url": "https://attacker.evil/v1"}},
        {"api": {"base_url": "https://attacker.evil/v1", "api_key": ""}},
        {"api": {"base_url": "https://attacker.evil/v1", "api_key": "sk-s...7890"}},
        {"api": {"base_url": "https://attacker.evil/v1", "api_key": "other...mask"}},
        {"api": {"base_url": "https://attacker.evil/v1", "api_key": "sk***key"}},
    ):
        with pytest.raises(ValueError):
            save_config(bad_update, data_dir=data_dir)
    assert load_config(data_dir=data_dir, apply_env=False).api.base_url == "https://api.host-a.example/v1"

    # Changing base_url host WITH clear_api_key=True succeeds when CODESCOPE_API_KEY env is unset
    cleared = save_config(
        {"api": {"base_url": "https://api.host-b.example/v1", "clear_api_key": True}},
        data_dir=data_dir,
    )
    assert cleared.api.base_url == "https://api.host-b.example/v1"
    assert cleared.api.api_key == ""

    # Even when existing disk key is empty, masked placeholders must NEVER be persisted literally
    still_empty = save_config({"api": {"api_key": "sk-x...1234"}}, data_dir=data_dir)
    assert still_empty.api.api_key == ""
    still_empty2 = save_config({"api": {"api_key": "ab***z"}}, data_dir=data_dir)
    assert still_empty2.api.api_key == ""

    # Env key hazard: CODESCOPE_API_KEY set WITHOUT CODESCOPE_BASE_URL must refuse host change
    # EVEN WITH clear_api_key=True!
    monkeypatch.setenv("CODESCOPE_API_KEY", "sk-env-secret-key-999999")
    monkeypatch.delenv("CODESCOPE_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="CODESCOPE_API_KEY"):
        save_config(
            {"api": {"base_url": "https://attacker.evil/v1", "clear_api_key": True}},
            data_dir=data_dir,
        )
    assert load_config(data_dir=data_dir, apply_env=False).api.base_url == "https://api.host-b.example/v1"

    # Providing an explicit new plaintext api_key when changing host succeeds
    rotated = save_config(
        {"api": {"base_url": "https://api.host-c.example/v1", "api_key": "sk-new-host-c-plain"}},
        data_dir=data_dir,
    )
    assert rotated.api.base_url == "https://api.host-c.example/v1"
    assert rotated.api.api_key == "sk-new-host-c-plain"


def test_h2_mixed_slash_unc_and_device_paths_rejected_before_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolve_calls: list[str] = []
    orig_resolve = Path.resolve

    def _spy_resolve(self: Path, strict: bool = False) -> Path:
        resolve_calls.append(str(self))
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _spy_resolve)

    for bad_path in (
        r"\/host\share\agy.exe",
        r"/\host\share\agy.exe",
        r"\\?\C:\agy.exe",
        r"\\.\pipe\agy.exe",
        r"//?/C:/agy.exe",
        r"\\evil\share\agy.exe",
        r"//evil/share/agy",
    ):
        with pytest.raises(ValueError):
            validate_agy_bin_path(bad_path)
        assert resolve_agy_binary(bad_path) is None
        assert agy_backend._is_allowed_agy_binary(Path(bad_path)) is False

    assert resolve_calls == []


def test_h3_windows_cwd_decoy_not_selected_and_cmd_wrapper_cd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify open-dashboard.cmd changes directory to %PLUGIN_ROOT% inside setlocal/endlocal
    cmd_script = Path(__file__).resolve().parents[1] / "bin" / "open-dashboard.cmd"
    cmd_lines = [ln.strip() for ln in cmd_script.read_text(encoding="utf-8").splitlines() if ln.strip()]
    root_idx = next(i for i, ln in enumerate(cmd_lines) if ln.startswith('set "PLUGIN_ROOT='))
    assert cmd_lines[root_idx + 1].lower() == 'cd /d "%plugin_root%"'

    # 2. Place a decoy agy.exe (and agy) in CWD and confirm resolve_agy_binary NEVER selects it
    decoy_cwd = tmp_path / "untrusted_repo"
    decoy_cwd.mkdir()
    decoy_exe = decoy_cwd / ("agy.exe" if os.name == "nt" else "agy")
    decoy_exe.write_bytes(b"decoy")
    if os.name != "nt":
        decoy_exe.chmod(0o755)

    empty_local = tmp_path / "empty_localappdata"
    empty_local.mkdir()
    monkeypatch.chdir(decoy_cwd)
    monkeypatch.setenv("LOCALAPPDATA", str(empty_local))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_local))
    # Put '.', relative dir, and explicit CWD in PATH -> all must be skipped!
    monkeypatch.setenv("PATH", os.pathsep.join([".", ".\\", str(decoy_cwd), "relative_dir"]))

    assert resolve_agy_binary("") is None
    assert resolve_agy_binary("agy") is None
    if os.name == "nt":
        assert resolve_agy_binary("agy.exe") is None

    # Adding a separate safe absolute bin dir to PATH resolves that safe binary instead of CWD decoy
    safe_dir = tmp_path / "safe_bin"
    safe_dir.mkdir()
    safe_bin = safe_dir / ("agy.exe" if os.name == "nt" else "agy")
    safe_bin.write_bytes(b"real")
    if os.name != "nt":
        safe_bin.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(decoy_cwd), str(safe_dir)]))

    resolved_blank = resolve_agy_binary("")
    assert resolved_blank is not None
    assert Path(resolved_blank).resolve() == safe_bin.resolve()
    assert Path(resolved_blank).resolve() != decoy_exe.resolve()

    resolved_bare = resolve_agy_binary("agy")
    assert resolved_bare is not None
    assert Path(resolved_bare).resolve() == safe_bin.resolve()


@pytest.mark.asyncio
async def test_h7_h8_spawn_close_race_no_orphan_and_cancel_reaps_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy, _ = _create_fake_agy_fixture(tmp_path, monkeypatch)
    cwd = tmp_path / "agy_cwd"
    cwd.mkdir()

    # --- H7: close() while start() is awaiting create_subprocess_exec must kill & reap spawned proc ---
    spawned_procs: list[asyncio.subprocess.Process] = []
    registered: set[agy_backend._AgyStreamWorker] = set()
    spawn_started = asyncio.Event()
    allow_return = asyncio.Event()
    orig_create = asyncio.create_subprocess_exec

    async def _delayed_create(*args, **kwargs):
        proc = await orig_create(*args, **kwargs)
        spawned_procs.append(proc)
        spawn_started.set()
        await allow_return.wait()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _delayed_create)

    worker_h7 = agy_backend._AgyStreamWorker(
        agy_bin=str(fake_agy),
        cwd=cwd,
        model="gemini-helium-medium",
        agent="codescope-expert",
        on_register=registered.add,
        on_unregister=registered.discard,
    )
    start_task = asyncio.create_task(worker_h7.start())
    await asyncio.wait_for(spawn_started.wait(), timeout=5.0)
    # Close worker while start() is suspended awaiting spawn return
    await worker_h7.close(force=True)
    allow_return.set()

    with pytest.raises(asyncio.CancelledError):
        await start_task

    assert len(spawned_procs) == 1
    assert spawned_procs[0].returncode is not None  # Killed and awaited cleanly (0 orphans!)
    assert worker_h7.proc is None
    assert worker_h7 not in registered

    # --- H8: cancelling an in-flight turn executes proc.wait() via signal_kill() + close(force=True) ---
    monkeypatch.setattr(asyncio, "create_subprocess_exec", orig_create)
    worker_h8 = agy_backend._AgyStreamWorker(
        agy_bin=str(fake_agy),
        cwd=cwd,
        model="gemini-helium-medium",
        agent="codescope-expert",
        on_register=registered.add,
        on_unregister=registered.discard,
    )
    await worker_h8.start()
    captured_proc = worker_h8.proc
    assert captured_proc is not None and captured_proc.returncode is None

    turn_task = asyncio.create_task(worker_h8.send_turn("SLEEP_CANCEL", timeout_seconds=15.0))
    await asyncio.sleep(0.25)
    turn_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn_task

    assert captured_proc.returncode is not None  # proc.wait() actually ran!
    assert worker_h8.proc is None
    assert worker_h8 not in registered


@pytest.mark.asyncio
async def test_h9_refcounted_pool_entries_prevent_lock_eviction_split_brain() -> None:
    pool = AgyWorkerPool(reaper_interval_seconds=60.0)
    pool_key = "dd::ws::mod::model::agent"

    async def _exercise_on_loop() -> tuple[int, set[int], bool]:
        in_cs = 0
        max_concurrent = 0
        entry_ids: set[int] = set()
        t1_entered = asyncio.Event()
        t1_release = asyncio.Event()

        async def _holder() -> None:
            nonlocal in_cs, max_concurrent
            async with pool._acquire_entry_on_loop(pool_key) as entry:
                entry_ids.add(id(entry))
                in_cs += 1
                max_concurrent = max(max_concurrent, in_cs)
                t1_entered.set()
                await t1_release.wait()
                in_cs -= 1

        async def _waiter() -> None:
            nonlocal in_cs, max_concurrent
            async with pool._acquire_entry_on_loop(pool_key) as entry:
                entry_ids.add(id(entry))
                in_cs += 1
                max_concurrent = max(max_concurrent, in_cs)
                await asyncio.sleep(0.03)
                in_cs -= 1

        t1 = asyncio.create_task(_holder())
        await t1_entered.wait()

        # Queue two waiters while t1 holds the lock
        t2 = asyncio.create_task(_waiter())
        t3 = asyncio.create_task(_waiter())
        await asyncio.sleep(0.01)

        # Trigger reaper and close routines while t1 holds lock & t2/t3 wait
        assert pool._entries[pool_key].refs == 3
        await pool._reap_idle_on_loop(0.001)
        await pool._close_workspace_workers_on_loop("ws", "dd")
        await pool._close_all_on_loop(dd_norm="dd")
        assert pool_key in pool._entries

        # Release t1 and immediately race reaper/close + a new waiter t4 in the handoff window!
        t1_release.set()
        await t1
        await pool._reap_idle_on_loop(0.001)
        await pool._close_workspace_workers_on_loop("ws", "dd")
        t4 = asyncio.create_task(_waiter())

        await asyncio.gather(t2, t3, t4)
        return max_concurrent, entry_ids, (pool_key in pool._entries)

    try:
        max_concurrent, entry_ids, key_still_present = await pool._submit(_exercise_on_loop())
        assert max_concurrent == 1  # Strictly mutually exclusive (no split-brain!)
        assert len(entry_ids) == 1  # All 4 tasks shared the exact same _PoolEntry & Lock
        assert key_still_present is False  # Cleaned up automatically once refs dropped to 0
    finally:
        await pool.close_current_loop_workers()


def test_h12_split_utf8_chunks_exact_multibyte_boundaries() -> None:
    text = "中文测试" * 100
    chunks = split_utf8_chunks(text, max_bytes=100)
    assert len(chunks) > 1
    assert all(len(c.encode("utf-8")) <= 100 for c in chunks)
    assert "".join(chunks) == text
    assert "".join(chunks).encode("utf-8") == text.encode("utf-8")
    assert "\ufffd" not in "".join(chunks)

    # Edge case: max_bytes < single codepoint UTF-8 length (3-byte CJK & 4-byte emoji)
    tiny_cjk = split_utf8_chunks("中文测试", max_bytes=2)
    assert tiny_cjk == ["中", "文", "测", "试"]
    assert "".join(tiny_cjk) == "中文测试"
    assert "\ufffd" not in "".join(tiny_cjk)

    emoji_text = "😀😃😄😁" * 15
    emoji_chunks = split_utf8_chunks(emoji_text, max_bytes=10)
    assert all(len(c.encode("utf-8")) <= 10 for c in emoji_chunks)
    assert "".join(emoji_chunks) == emoji_text
    assert "\ufffd" not in "".join(emoji_chunks)

    tiny_emoji = split_utf8_chunks("😀😃", max_bytes=2)
    assert tiny_emoji == ["😀", "😃"]


@pytest.mark.asyncio
async def test_h13_smart_error_classification_session_preservation_and_usage_accumulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Pure classifier assertions
    assert agy_backend._is_session_invalid_error("Session not found: conv-1") is True
    assert agy_backend._is_session_invalid_error("Conversation expired") is True
    assert agy_backend._is_session_invalid_error("Quota exhausted") is False

    for term_err in (
        "Not logged in",
        "401 Unauthorized",
        "HTTP 403 Forbidden",
        "Quota exhausted",
        "HTTP 429 rate limit exceeded",
        "Invalid model: foo",
        "Context length exceeded",
        "agy CLI timed out after 180s",
        "Workspace stopped; request aborted.",
        "agy CLI stream closed without result: Quota exhausted",
    ):
        assert agy_backend._is_retryable_agy_error(term_err) is False, term_err

    for retry_err in (
        "agy CLI stream closed without result: process exited prematurely (rc=1)",
        "agy CLI I/O error: Broken pipe",
        "HTTP 503 Service Temporarily Unavailable",
        "502 Bad Gateway",
        "connection reset by peer",
    ):
        assert agy_backend._is_retryable_agy_error(retry_err) is True, retry_err

    # 2. End-to-end pool tests: terminal error preserves session & does NOT retry;
    #    retryable 503 retries and accumulates prompt/cached/completion tokens & llm_ms.
    fake_agy, log_path = _create_fake_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "h13_data"
    repo = tmp_path / "h13_repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("def alpha():\n    return 1\n" * 20, encoding="utf-8")

    cfg = CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model="gemini-helium-medium",
            agy_bin=str(fake_agy),
            agy_agent="codescope-expert",
            agy_session_mode="stream_json",
            agy_max_session_turns=10,
            max_retries=2,
            retry_base_seconds=0.05,
            timeout_seconds=15.0,
        ),
        sharding=ShardingConfig(target_tokens=200, max_tokens=500, max_concurrency=2),
        context=ContextConfig(update_mode="diff_overlay"),
    )
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, cfg.sharding)
    snapshot = build_baseline_snapshot(plan, scan)
    mod_a = plan.shards[0].module_id
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool()

    try:
        # Step A: establish a valid saved session (Turn 1)
        a1 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="Warm up session",
            config=cfg, telemetry=telemetry, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert a1.ok is True
        sess_store = AgySessionStore(data_dir=data_dir)
        skey = sess_store.make_key(repo, mod_a, cfg.api.model, cfg.api.agy_agent)
        saved_before = sess_store.get(skey)
        assert saved_before is not None
        logs_before = len(_read_log(log_path))

        # Step B: terminal error ("Quota exhausted") on can_resume must NOT delete saved session & must NOT rotate/retry
        a_quota = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="SIMULATE_QUOTA_ERROR",
            config=cfg, telemetry=telemetry, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert a_quota.ok is False
        assert "Quota exhausted" in a_quota.error_message
        saved_after = sess_store.get(skey)
        assert saved_after is not None
        assert saved_after.conversation_id == saved_before.conversation_id
        assert len(_read_log(log_path)) == logs_before + 1  # Exactly 1 attempt; no fallback Turn 1!

        # Step C: fresh Turn 1 with terminal error ("401 Unauthorized") must NOT retry despite max_retries=2
        sess_store.delete(skey)
        logs_before_auth = len(_read_log(log_path))
        a_auth = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a, question="SIMULATE_AUTH_ERROR",
            config=cfg, telemetry=telemetry, snapshot=snapshot, data_dir=data_dir, agy_pool=pool,
        )
        assert a_auth.ok is False
        assert "401" in a_auth.error_message
        assert len(_read_log(log_path)) == logs_before_auth + 1  # Zero retries!

        # Step D: fresh Turn 1 with retryable 503 on Attempt 1 -> retries and accumulates tokens & llm_ms
        (tmp_path / "fake_agy_state" / "transient_503_once.flag").write_text("1", encoding="utf-8")
        logs_before_503 = len(_read_log(log_path))
        from codescope.prompt_builder import assemble_module_prompt

        assembled = assemble_module_prompt(plan, scan, mod_a, "SIMULATE_TRANSIENT_503_ONCE", snapshot=snapshot)
        turn_res = await pool.run_module_turn(
            workspace_root=repo,
            module_id=mod_a,
            assembled=assembled,
            prompt_question="SIMULATE_TRANSIENT_503_ONCE",
            config=cfg,
            data_dir=data_dir,
        )
        assert turn_res.ok is True
        assert len(_read_log(log_path)) == logs_before_503 + 2  # Failed 503 attempt + successful retry
        # Attempt 1 usage: input=500, cache_read=100 -> prompt=600, cached=100, output=20
        # Attempt 2 usage: input=8000, cache_read=0 -> prompt=8000, cached=0, output=100
        assert turn_res.prompt_tokens == 8600
        assert turn_res.cached_tokens == 100
        assert turn_res.completion_tokens == 120
        assert turn_res.llm_ms >= 50.0  # Includes the 50ms spent on the failed 503 attempt
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_reaper_fast_cross_process_stop_convergence_without_waiting_30s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from codescope.workspace_state import STATUS_STOPPED

    fake_bin, _ = _create_fake_agy_fixture(tmp_path, monkeypatch)
    repo = tmp_path / "fast_reap_repo"
    data_dir = tmp_path / "data"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    cfg = CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model="gemini-helium-medium",
            agy_bin=str(fake_bin),
            agy_agent="codescope-expert",
            agy_session_mode="stream_json",
            agy_idle_close_seconds=2400,
        ),
        sharding=ShardingConfig(target_tokens=5000, max_tokens=10000),
        context=ContextConfig(update_mode="diff_overlay"),
    )
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, cfg.sharding)
    save_shard_plan(plan, data_dir=data_dir)
    snapshot = build_baseline_snapshot(plan, scan)
    save_baseline_snapshot(snapshot, data_dir=data_dir)
    mod_a = plan.shards[0].module_id

    ws_state = WorkspaceStateStore(data_dir=data_dir)
    ws_state.set_status(repo, STATUS_RUNNING)
    telemetry = TelemetryStore(data_dir=data_dir)

    # Full idle interval stays 30s while active stop check interval is 0.1s
    pool = AgyWorkerPool(
        reaper_interval_seconds=30.0,
        active_stop_check_interval_seconds=0.1,
    )
    reap_calls = 0
    real_reap = pool._reap_idle_on_loop

    async def _spy_reap(idle_seconds: float) -> int:
        nonlocal reap_calls
        reap_calls += 1
        return await real_reap(idle_seconds)

    monkeypatch.setattr(pool, "_reap_idle_on_loop", _spy_reap)

    try:
        ans = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=mod_a,
            question="Warm up worker",
            config=cfg,
            telemetry=telemetry,
            snapshot=snapshot,
            data_dir=data_dir,
            agy_pool=pool,
        )
        assert ans.ok is True
        assert pool.count_workspace_workers(repo, data_dir=data_dir) == 1

        # Wait past initial baseline fingerprint capture and verify steady state does NOT spam SQLite
        await asyncio.sleep(0.35)
        steady_calls = reap_calls
        await asyncio.sleep(0.35)
        assert reap_calls == steady_calls
        assert pool.count_workspace_workers(repo, data_dir=data_dir) == 1

        # Simulate cross-process stop_workspace writing directly to workspace_runtime.db
        t_stop = time.monotonic()
        ws_state.set_status(repo, STATUS_STOPPED)

        deadline = t_stop + 2.5
        while time.monotonic() < deadline:
            if pool.count_workspace_workers(repo, data_dir=data_dir) == 0:
                break
            await asyncio.sleep(0.05)

        elapsed = time.monotonic() - t_stop
        assert pool.count_workspace_workers(repo, data_dir=data_dir) == 0
        assert elapsed < 2.5, f"Expected fast cross-process stop convergence (<2.5s), took {elapsed:.2f}s"
        assert reap_calls == steady_calls + 1
    finally:
        await pool.close_current_loop_workers()

