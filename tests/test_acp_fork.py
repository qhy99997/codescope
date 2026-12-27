"""Comprehensive unit and integration tests for CodeScope's ACP Anchor+Fork (`acp_fork`) backend."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import codescope.agy_backend as agy_backend
from codescope.acp_client import (
    AcpForkCleaner,
    build_acp_anchor_messages,
    build_acp_fork_messages,
    extract_acp_usage,
)
from codescope.agy_backend import (
    AgySessionRecord,
    AgySessionStore,
    AgyWorkerPool,
)
from codescope.config import (
    ApiConfig,
    CodeScopeConfig,
    ContextConfig,
    PricingConfig,
    ShardingConfig,
    load_config,
    save_config,
)
from codescope.lifecycle import stop_workspace_lifecycle
from codescope.llm_client import (
    ask_module_async,
    probe_module_cache_async,
)
from codescope.prompt_builder import assemble_module_prompt
from codescope.scanner import scan_workspace
from codescope.sharder import build_shard_plan, save_shard_plan
from codescope.snapshot import build_baseline_snapshot, save_baseline_snapshot
from codescope.telemetry import TelemetryStore
from codescope.web_dashboard import DashboardServerManager
from codescope.workspace_state import STATUS_RUNNING, STATUS_STOPPED, WorkspaceStateStore


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _create_fake_acp_agy_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    supports_fork: bool = True,
) -> dict[str, Path]:
    """Create a multi-threaded fake `agy` subprocess supporting `acp --stdio`, `conversations clean`, and `stream-json`."""
    acp_log = tmp_path / "fake_acp_log.jsonl"
    clean_log = tmp_path / "fake_clean_log.jsonl"
    stream_log = tmp_path / "fake_stream_log.jsonl"
    state_dir = tmp_path / "fake_acp_state"
    sessions_dir = state_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    mode_file = state_dir / "acp_mode.json"
    mode_file.write_text(json.dumps({"supports_fork": supports_fork}), encoding="utf-8")

    script_path = tmp_path / "fake_acp_agy.py"
    fake_bin_name = "agy.exe" if os.name == "nt" else "agy"
    fake_bin = tmp_path / fake_bin_name
    fake_bin.write_bytes(b"placeholder")
    if os.name != "nt":
        fake_bin.chmod(0o755)

    script_code = f'''
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

ACP_LOG = Path({str(acp_log)!r})
CLEAN_LOG = Path({str(clean_log)!r})
STREAM_LOG = Path({str(stream_log)!r})
STATE_DIR = Path({str(state_dir)!r})
SESSIONS_DIR = Path({str(sessions_dir)!r})
MODE_FILE = Path({str(mode_file)!r})

DEFAULT_CLI_MODEL = "gemini-4-neon-high"

args = sys.argv[1:]

# 1. `agy conversations clean --yes <id1> <id2> ...`
if len(args) >= 2 and args[0] == "conversations" and args[1] == "clean":
    ids = [a for a in args[2:] if not a.startswith("-")]
    with CLEAN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"pid": os.getpid(), "args": args, "ids": ids, "cwd": os.getcwd()}}) + "\\n")
    for sid in ids:
        (SESSIONS_DIR / f"{{sid}}.json").unlink(missing_ok=True)
    sys.exit(0)

# 2. `agy acp --stdio --agent <agent>`
if args and args[0] == "acp":
    agent = ""
    if "--agent" in args:
        i = args.index("--agent")
        if i + 1 < len(args):
            agent = args[i + 1]

    cfg_mode = json.loads(MODE_FILE.read_text(encoding="utf-8"))
    supports_fork = bool(cfg_mode.get("supports_fork", True))

    stdout_lock = threading.Lock()
    state_lock = threading.Lock()
    perm_events = {{}}
    perm_responses = {{}}
    active_prompts = [0]
    max_concurrent = [0]

    def emit(obj):
        line = json.dumps(obj, ensure_ascii=False)
        with stdout_lock:
            sys.stdout.write(line + "\\n")
            sys.stdout.flush()

    def log_acp(event):
        event["pid"] = os.getpid()
        event["agent"] = agent
        event["proc_cwd"] = os.getcwd()
        with stdout_lock:
            with ACP_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\\n")

    def load_session(sid):
        p = SESSIONS_DIR / f"{{sid}}.json"
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save_session(sess):
        p = SESSIONS_DIR / f"{{sess['id']}}.json"
        p.write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

    def handle_prompt_thread(req_id, params):
        sid = str(params.get("sessionId") or "")
        prompt_parts = params.get("prompt") or []
        text = "".join(str(p.get("text") or "") for p in prompt_parts if isinstance(p, dict))

        with state_lock:
            sess = load_session(sid)
            if sess is None:
                emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": f"Session not found: {{sid}}"}}}})
                return
            active_prompts[0] += 1
            if active_prompts[0] > max_concurrent[0]:
                max_concurrent[0] = active_prompts[0]
            cur_conc = active_prompts[0]
            peak_conc = max_concurrent[0]

        try:
            if "SLEEP_CONCURRENT" in text:
                time.sleep(0.35)
            elif "SLEEP_SLOW" in text:
                time.sleep(2.5)

            if "SIMULATE_503_ONCE" in text:
                flag = STATE_DIR / "acp_503_once.flag"
                if flag.exists():
                    flag.unlink(missing_ok=True)
                    log_acp({{"method": "session/prompt", "sessionId": sid, "error_sim": "503"}})
                    emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": "HTTP 503 Service Temporarily Unavailable"}}}})
                    return

            if "SIMULATE_QUOTA_ERROR" in text:
                log_acp({{"method": "session/prompt", "sessionId": sid, "error_sim": "quota"}})
                emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": "Quota exhausted for account"}}}})
                return

            perm_outcome = None
            if "REQUEST_PERMISSION_TEST" in text:
                perm_id = 9901
                ev = threading.Event()
                with state_lock:
                    perm_events[perm_id] = ev
                emit({{
                    "jsonrpc": "2.0",
                    "id": perm_id,
                    "method": "session/request_permission",
                    "params": {{"sessionId": sid, "toolCall": {{"title": "read_file"}}}},
                }})
                if not ev.wait(timeout=5.0):
                    emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": "Permission request timed out"}}}})
                    return
                with state_lock:
                    perm_outcome = perm_responses.pop(perm_id, None)
                    perm_events.pop(perm_id, None)

            with state_lock:
                sess = load_session(sid)
                prior_history = "\\n".join(sess.get("messages") or [])
                leaked_secret = "SECRET_TOKEN_ALPHA" in prior_history
                sess["messages"].append(text)
                save_session(sess)
                parent_id = sess.get("parent_id") or ""
                model = sess.get("model") or DEFAULT_CLI_MODEL
                parent_model = sess.get("parent_model") or ""
                msg_count = len(sess["messages"])

            is_anchor_seed = "[ANCHOR CONTEXT" in text
            if is_anchor_seed:
                reply = "ACK" if "仅回复 `ACK`" in text else "READY"
                in_tok, cached_tok, out_tok = 4000, 0, 10
            else:
                if "Reply with OK only." in text:
                    reply = "OK"
                else:
                    reply = (
                        f"ACP_ANSWER sid={{sid}} parent={{parent_id}} model={{model}} "
                        f"leaked={{leaked_secret}} perm={{perm_outcome}} text_len={{len(text)}}\\n\\n"
                        "## 跨模块线索\\n- 无"
                    )
                # Faithfully reflect live agy behavior: cache hits ONLY when forked session restored parent's model
                if parent_id and model == parent_model:
                    in_tok, cached_tok, out_tok = 350, 7650, 85
                else:
                    in_tok, cached_tok, out_tok = 8000, 0, 85

            log_acp({{
                "method": "session/prompt",
                "sessionId": sid,
                "parent_id": parent_id,
                "model": model,
                "is_anchor_seed": is_anchor_seed,
                "has_layer2": "[LAYER 2: MODULE COLD ZONE]" in text,
                "has_question": "[QUESTION]" in text,
                "has_secret": "SECRET_TOKEN_ALPHA" in text,
                "leaked_secret": leaked_secret,
                "perm_outcome": perm_outcome,
                "msg_count": msg_count,
                "text_bytes": len(text.encode("utf-8")),
                "active_prompts": cur_conc,
                "max_concurrent_prompts": peak_conc,
                "cached_tok": cached_tok,
                "text_preview": text[:160],
            }})

            # Emit two streaming text chunks + two intermediate usage_updates (to verify zero double-counting)
            mid = max(1, len(reply) // 2)
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{"sessionUpdate": "agent_message_chunk", "content": {{"type": "text", "text": reply[:mid]}}}},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{"sessionUpdate": "usage_update", "usage": {{"inputTokens": 99999, "cachedReadTokens": 0, "outputTokens": 1}}}},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{"sessionUpdate": "agent_message_chunk", "content": {{"type": "text", "text": reply[mid:]}}}},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {{
                    "stopReason": "end_turn",
                    "usage": {{
                        "inputTokens": in_tok,
                        "cachedReadTokens": cached_tok,
                        "outputTokens": out_tok,
                        "thoughtTokens": 15,
                        "totalTokens": in_tok + cached_tok + out_tok,
                    }},
                }},
            }})
        finally:
            with state_lock:
                active_prompts[0] = max(0, active_prompts[0] - 1)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)

        # Client response to server-to-client request (e.g. session/request_permission)
        if "id" in msg and "method" not in msg:
            rid = msg["id"]
            with state_lock:
                perm_responses[rid] = msg.get("result") or msg.get("error")
                ev = perm_events.get(rid)
            if ev is not None:
                ev.set()
            continue

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {{}}

        if method == "initialize":
            sess_caps = {{"fork": {{}}}} if supports_fork else {{}}
            log_acp({{"method": "initialize", "supports_fork": supports_fork}})
            emit({{
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {{
                    "protocolVersion": 1,
                    "agentCapabilities": {{"loadSession": True, "sessionCapabilities": sess_caps}},
                }},
            }})
        elif method == "session/new":
            sid = f"anc-{{uuid.uuid4().hex[:8]}}"
            sess = {{
                "id": sid,
                "parent_id": "",
                "model": DEFAULT_CLI_MODEL,
                "parent_model": "",
                "cwd": params.get("cwd", ""),
                "mcpServers": params.get("mcpServers"),
                "messages": [],
                "closed": False,
            }}
            with state_lock:
                save_session(sess)
            log_acp({{"method": "session/new", "sessionId": sid, "cwd": params.get("cwd"), "mcpServers": params.get("mcpServers")}})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": sid}}}})
        elif method == "session/fork":
            parent_id = str(params.get("sessionId") or "")
            fail_flag = STATE_DIR / f"fail_fork_{{parent_id}}.flag"
            with state_lock:
                parent = load_session(parent_id)
            if fail_flag.exists():
                fail_flag.unlink(missing_ok=True)
                parent = None
            if parent is None:
                log_acp({{"method": "session/fork", "parentId": parent_id, "error": "Session not found"}})
                emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": f"Session not found: {{parent_id}}"}}}})
                continue
            fid = f"frk-{{uuid.uuid4().hex[:8]}}"
            # Faithfully reset forked session model to CLI default (must call session/set_model afterward)
            fork_sess = {{
                "id": fid,
                "parent_id": parent_id,
                "model": DEFAULT_CLI_MODEL,
                "parent_model": parent.get("model") or DEFAULT_CLI_MODEL,
                "cwd": params.get("cwd", ""),
                "mcpServers": params.get("mcpServers"),
                "messages": list(parent.get("messages") or []),
                "closed": False,
            }}
            with state_lock:
                save_session(fork_sess)
            log_acp({{"method": "session/fork", "parentId": parent_id, "sessionId": fid, "cwd": params.get("cwd"), "mcpServers": params.get("mcpServers")}})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": fid}}}})
        elif method == "session/set_model":
            sid = str(params.get("sessionId") or "")
            mid = str(params.get("modelId") or "")
            with state_lock:
                sess = load_session(sid)
                if sess is None:
                    emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32000, "message": f"Session not found: {{sid}}"}}}})
                    continue
                sess["model"] = mid
                save_session(sess)
            log_acp({{"method": "session/set_model", "sessionId": sid, "modelId": mid}})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}})
        elif method == "session/prompt":
            th = threading.Thread(target=handle_prompt_thread, args=(req_id, params), daemon=True)
            th.start()
        elif method == "session/close":
            sid = str(params.get("sessionId") or "")
            with state_lock:
                sess = load_session(sid)
                if sess is not None:
                    sess["closed"] = True
                    save_session(sess)
            log_acp({{"method": "session/close", "sessionId": sid}})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}})
        else:
            emit({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": f"Unknown method: {{method}}"}}}})
    sys.exit(0)

# 3. Fallback stream-json handler (for verifying automatic degradation when ACP fork is unsupported)
cid = f"stream-{{uuid.uuid4().hex[:8]}}"
print(json.dumps({{"event": "init", "conversation_id": cid}}), flush=True)
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    content = str((msg.get("message") or {{}}).get("content") or "")
    with STREAM_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"pid": os.getpid(), "cid": cid, "len": len(content)}}) + "\\n")
    reply = "STREAM_FALLBACK_OK"
    print(json.dumps({{
        "event": "step_update",
        "step_update": {{
            "conversation_id": cid,
            "state": "DONE",
            "usage": {{"input_tokens": 2000, "cache_read_tokens": 0, "output_tokens": 40, "total_tokens": 2040}},
        }},
    }}), flush=True)
    print(json.dumps({{
        "event": "result",
        "result": {{
            "conversation_id": cid,
            "status": "SUCCESS",
            "response": reply,
            "usage": {{"input_tokens": 2000, "cache_read_tokens": 0, "output_tokens": 40, "total_tokens": 2040}},
        }},
    }}), flush=True)
'''
    script_path.write_text(script_code, encoding="utf-8")
    monkeypatch.setattr(agy_backend, "_build_agy_exec_prefix", lambda _bin: [sys.executable, str(script_path)])
    return {
        "bin": fake_bin,
        "acp_log": acp_log,
        "clean_log": clean_log,
        "stream_log": stream_log,
        "state_dir": state_dir,
        "sessions_dir": sessions_dir,
        "mode_file": mode_file,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_acp_cfg(
    fake_bin: Path,
    *,
    model: str = "gemini-helium-medium",
    cleanup_forks: bool = True,
    max_retries: int = 2,
    retry_base_seconds: float = 0.05,
    timeout_seconds: float = 30.0,
) -> CodeScopeConfig:
    return CodeScopeConfig(
        api=ApiConfig(
            provider="agy_cli",
            model=model,
            agy_bin=str(fake_bin),
            agy_agent="codescope-expert",
            agy_session_mode="acp_fork",
            agy_cleanup_forks=cleanup_forks,
            agy_max_session_turns=12,
            agy_idle_close_seconds=2400,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            timeout_seconds=timeout_seconds,
        ),
        sharding=ShardingConfig(target_tokens=5000, max_tokens=20000, max_concurrency=4),
        context=ContextConfig(update_mode="diff_overlay"),
        pricing=PricingConfig(currency="¥", input_per_1m=2.0, cached_input_per_1m=0.2, output_per_1m=3.0),
    )


def _setup_repo(repo: Path, data_dir: Path, cfg: CodeScopeConfig, content_a: str = "def alpha():\n    return 1\n" * 20):
    (repo / "mod_a").mkdir(parents=True, exist_ok=True)
    (repo / "mod_a" / "a.py").write_text(content_a, encoding="utf-8")
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, cfg.sharding)
    save_shard_plan(plan, data_dir=data_dir)
    snap = build_baseline_snapshot(plan, scan)
    save_baseline_snapshot(snap, data_dir=data_dir)
    WorkspaceStateStore(data_dir=data_dir).set_status(repo, STATUS_RUNNING)
    return plan, scan, snap, plan.shards[0].module_id


def test_acp_config_env_save_usage_and_keyspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "cfg_data"

    # Defaults
    cfg0 = load_config(data_dir=data_dir, apply_env=False)
    assert cfg0.api.agy_session_mode == "acp_fork"
    assert cfg0.api.agy_cleanup_forks is True

    # Save valid values and reject invalid session mode
    saved = save_config(
        {"api": {"agy_session_mode": "stream_json", "agy_cleanup_forks": False}},
        data_dir=data_dir,
    )
    assert saved.api.agy_session_mode == "stream_json"
    assert saved.api.agy_cleanup_forks is False
    with pytest.raises(ValueError, match="agy_session_mode"):
        save_config({"api": {"agy_session_mode": "invalid_mode"}}, data_dir=data_dir)

    # Env override CODESCOPE_AGY_SESSION_MODE valid + invalid fallback to default "acp_fork"
    monkeypatch.setenv("CODESCOPE_AGY_SESSION_MODE", "acp_fork")
    assert load_config(data_dir=data_dir, apply_env=True).api.agy_session_mode == "acp_fork"
    monkeypatch.setenv("CODESCOPE_AGY_SESSION_MODE", "not-a-mode")
    assert load_config(data_dir=data_dir, apply_env=True).api.agy_session_mode == "acp_fork"
    monkeypatch.delenv("CODESCOPE_AGY_SESSION_MODE", raising=False)

    # Keyspace separation & dual-mode delete_workspace / list_workspace_conversation_ids
    repo = tmp_path / "ws_key"
    repo.mkdir()
    store = AgySessionStore(data_dir=data_dir)
    k_legacy = store.make_key(repo, "mod_a", "gemini-helium-medium", "codescope-expert")
    k_acp = store.make_key(repo, "mod_a", "gemini-helium-medium", "codescope-expert", mode="acp_fork")
    assert not k_legacy.startswith("acp_fork::")
    assert k_acp == f"acp_fork::{k_legacy}"

    store.upsert(
        AgySessionRecord(
            session_key=k_legacy, workspace_path=str(repo), module_id="mod_a",
            model="gemini-helium-medium", agent="codescope-expert",
            conversation_id="legacy-conv-1", prefix_hash="p1", layer4_hash="l1",
        )
    )
    store.upsert(
        AgySessionRecord(
            session_key=k_acp, workspace_path=str(repo), module_id="mod_a",
            model="gemini-helium-medium", agent="codescope-expert",
            conversation_id="acp-anchor-1", prefix_hash="p1", layer4_hash="",
        )
    )
    assert store.list_workspace_conversation_ids(repo, mode="acp_fork") == ["acp-anchor-1"]
    assert store.list_workspace_conversation_ids(repo, mode="stream_json") == ["legacy-conv-1"]
    assert set(store.list_workspace_conversation_ids(repo)) == {"legacy-conv-1", "acp-anchor-1"}
    assert store.delete_workspace(repo) == 2
    assert store.get(k_legacy) is None
    assert store.get(k_acp) is None

    # Usage normalization (camelCase, no multi-step double-count, fallback to latest update)
    assert extract_acp_usage(
        {"inputTokens": 350, "cachedReadTokens": 7650, "outputTokens": 85, "thoughtTokens": 15, "totalTokens": 8085},
        [{"inputTokens": 99999, "cachedReadTokens": 0, "outputTokens": 1}],
    ) == (8000, 7650, 85)
    assert extract_acp_usage(
        None,
        [
            {"inputTokens": 100, "cachedReadTokens": 0, "outputTokens": 5},
            {"inputTokens": 500, "cachedReadTokens": 3000, "outputTokens": 60},
        ],
    ) == (3500, 3000, 60)
    assert extract_acp_usage(None, []) == (0, 0, 0)


@pytest.mark.asyncio
async def test_acp_anchor_purity_zero_leak_set_model_and_permission_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "repo"
    cfg = _make_acp_cfg(fx["bin"])
    plan, scan, snap, mod_a = _setup_repo(repo, data_dir, cfg)
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1, fork_cleanup_batch_size=8)

    try:
        # Ask 1: seeds clean anchor (Layer 1-3 only), forks + set_model, sends Q1 with SECRET_TOKEN_ALPHA
        ans1 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a,
            question="Remember SECRET_TOKEN_ALPHA and explain alpha()",
            config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
        )
        assert ans1.ok is True
        assert "backend=agy_cli(acp_fork)" in ans1.text
        assert "model=gemini-helium-medium" in ans1.raw_content
        assert "leaked=False" in ans1.raw_content

        # Ask 2: reuses the SAME anchor, forks + set_model, must have ZERO leak of Q1 and hit cache!
        ans2 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a,
            question="Do you know any secret from previous turn?",
            config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
        )
        assert ans2.ok is True
        assert "backend=agy_cli(acp_fork)" in ans2.text
        assert "leaked=False" in ans2.raw_content
        assert ans2.prompt_tokens == 8000
        assert ans2.cached_tokens == 7650
        assert ans2.cache_hit_rate == pytest.approx(7650 / 8000)

        # Ask 3: server sends reverse JSON-RPC `session/request_permission` -> auto-rejected cleanly without deadlock
        ans3 = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a,
            question="REQUEST_PERMISSION_TEST verify non-blocking permission rejection",
            config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
        )
        assert ans3.ok is True
        assert "cancelled" in ans3.raw_content

        await pool.flush_fork_cleaner()

        events = _read_jsonl(fx["acp_log"])
        new_events = [e for e in events if e["method"] == "session/new"]
        fork_events = [e for e in events if e["method"] == "session/fork"]
        set_model_events = [e for e in events if e["method"] == "session/set_model"]
        close_events = [e for e in events if e["method"] == "session/close"]
        prompt_events = [e for e in events if e["method"] == "session/prompt"]

        # Exactly 1 anchor created with clean isolated cwd & mcpServers=[]
        assert len(new_events) == 1
        anchor_id = new_events[0]["sessionId"]
        assert str(new_events[0]["cwd"]).endswith("agy_cwd")
        assert new_events[0]["mcpServers"] == []

        # Anchor received ONLY Layer 1-3 (zero business question or secret)
        anchor_prompts = [e for e in prompt_events if e["sessionId"] == anchor_id]
        assert len(anchor_prompts) == 1
        assert anchor_prompts[0]["has_layer2"] is True
        assert anchor_prompts[0]["has_question"] is False
        assert anchor_prompts[0]["has_secret"] is False

        # All 3 forks branched from the exact same anchor, isolated cwd/mcpServers, and each called set_model
        assert len(fork_events) == 3
        fork_ids = [e["sessionId"] for e in fork_events]
        assert all(e["parentId"] == anchor_id for e in fork_events)
        assert all(str(e["cwd"]).endswith("agy_cwd") and e["mcpServers"] == [] for e in fork_events)

        set_model_sids = [e["sessionId"] for e in set_model_events]
        assert anchor_id in set_model_sids
        for fid in fork_ids:
            assert fid in set_model_sids
        assert all(e["modelId"] == "gemini-helium-medium" for e in set_model_events)

        # Every ephemeral fork was closed via session/close AND cleaned on disk via `conversations clean --yes`
        closed_sids = {e["sessionId"] for e in close_events}
        assert set(fork_ids).issubset(closed_sids)
        assert anchor_id not in closed_sids

        clean_events = _read_jsonl(fx["clean_log"])
        cleaned_ids = {sid for e in clean_events for sid in e["ids"]}
        assert set(fork_ids).issubset(cleaned_ids)
        assert anchor_id not in cleaned_ids
        assert all("--yes" in e["args"] for e in clean_events)
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_acp_large_context_chunking_anchor_and_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "big_repo"
    big_source = "".join(f"def generated_fn_{i}(x):\n    return x * {i} + {i}\n" for i in range(4200))
    assert len(big_source.encode("utf-8")) > 175_000

    cfg = _make_acp_cfg(fx["bin"])
    cfg.sharding.target_tokens = 80_000
    cfg.sharding.max_tokens = 120_000
    plan, scan, snap, mod_a = _setup_repo(repo, data_dir, cfg, content_a=big_source)

    # Verify fork message builder also splits oversized Layer 4 cleanly under 160KB
    assembled_check = assemble_module_prompt(plan, scan, mod_a, "Check big diff", snapshot=snap)
    anchor_msgs_check = build_acp_anchor_messages(assembled_check, max_message_bytes=160_000)
    assert len(anchor_msgs_check) >= 2
    assert all(len(m.encode("utf-8")) <= 160_000 for m in anchor_msgs_check)
    assert "ACK" in anchor_msgs_check[0] and "READY" in anchor_msgs_check[-1]

    assembled_check.layer4_hot = "[LAYER 4]\n" + ("+ changed line content\n" * 10_000)
    fork_msgs_check = build_acp_fork_messages(assembled_check, "Explain huge diff", max_message_bytes=160_000)
    assert len(fork_msgs_check) >= 2
    assert all(len(m.encode("utf-8")) <= 160_000 for m in fork_msgs_check)
    assert "Explain huge diff" in fork_msgs_check[-1]

    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)
    try:
        ans = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_a,
            question="Locate generated_fn_4199",
            config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
        )
        assert ans.ok is True
        events = _read_jsonl(fx["acp_log"])
        anchor_id = next(e["sessionId"] for e in events if e["method"] == "session/new")
        anchor_prompts = [e for e in events if e["method"] == "session/prompt" and e["sessionId"] == anchor_id]
        assert len(anchor_prompts) >= 2
        assert all(e["text_bytes"] <= 160_000 for e in anchor_prompts)
        # Aggregated tokens across anchor chunks (4000 each) + fork prompt (8000 total: 350 uncached + 7650 cached)
        expected_pt = len(anchor_prompts) * 4000 + 8000
        assert ans.prompt_tokens == expected_pt
        assert ans.cached_tokens == 7650
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_acp_singleflight_anchor_and_true_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "conc_repo"
    cfg = _make_acp_cfg(fx["bin"])
    plan, scan, snap, mod_a = _setup_repo(repo, data_dir, cfg)
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)

    try:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            ask_module_async(
                plan=plan, scan=scan, module_id=mod_a, question="SLEEP_CONCURRENT Q1",
                config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
            ),
            ask_module_async(
                plan=plan, scan=scan, module_id=mod_a, question="SLEEP_CONCURRENT Q2",
                config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
            ),
            ask_module_async(
                plan=plan, scan=scan, module_id=mod_a, question="SLEEP_CONCURRENT Q3",
                config=cfg, telemetry=telemetry, snapshot=snap, data_dir=data_dir, agy_pool=pool,
            ),
        )
        elapsed = time.perf_counter() - t0
        assert all(r.ok for r in results)

        await pool.flush_fork_cleaner()

        events = _read_jsonl(fx["acp_log"])
        new_events = [e for e in events if e["method"] == "session/new"]
        fork_events = [e for e in events if e["method"] == "session/fork"]
        fork_prompts = [e for e in events if e["method"] == "session/prompt" and not e["is_anchor_seed"]]

        # Singleflight lock ensures cold module anchor is created strictly ONCE
        assert len(new_events) == 1
        anchor_id = new_events[0]["sessionId"]
        assert len(fork_events) == 3
        assert all(e["parentId"] == anchor_id for e in fork_events)

        # All 3 forks ran concurrently on the single multiplexed ACP process
        assert max(e["max_concurrent_prompts"] for e in fork_prompts) >= 2
        assert elapsed < 1.0  # 3 * 0.35s serial would exceed 1.05s+

        clean_events = _read_jsonl(fx["clean_log"])
        cleaned_ids = {sid for e in clean_events for sid in e["ids"]}
        assert {e["sessionId"] for e in fork_events}.issubset(cleaned_ids)
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_acp_baseline_change_reanchor_and_workspace_remove_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "rebase_repo"
    cfg = _make_acp_cfg(fx["bin"])
    plan, scan1, snap1, mod_a = _setup_repo(repo, data_dir, cfg, content_a="def v1():\n    return 1\n" * 20)
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)

    try:
        # 1. Seed anchor_1 on baseline v1
        a1 = await ask_module_async(
            plan=plan, scan=scan1, module_id=mod_a, question="Explain v1",
            config=cfg, telemetry=telemetry, snapshot=snap1, data_dir=data_dir, agy_pool=pool,
        )
        assert a1.ok is True

        sess_store = AgySessionStore(data_dir=data_dir)
        skey = sess_store.make_key(repo, mod_a, cfg.api.model, cfg.api.agy_agent, mode="acp_fork")
        rec1 = sess_store.get(skey)
        assert rec1 is not None
        anchor1 = rec1.conversation_id

        # 2. Rebuild baseline snapshot -> prefix_hash changes -> auto-creates anchor_2 and retires anchor_1
        (repo / "mod_a" / "a.py").write_text("def v2():\n    return 222\n" * 20, encoding="utf-8")
        scan2 = scan_workspace(repo)
        plan2 = build_shard_plan(scan2, cfg.sharding)
        save_shard_plan(plan2, data_dir=data_dir)
        snap2 = build_baseline_snapshot(plan2, scan2)
        save_baseline_snapshot(snap2, data_dir=data_dir)

        a2 = await ask_module_async(
            plan=plan2, scan=scan2, module_id=mod_a, question="Explain v2",
            config=cfg, telemetry=telemetry, snapshot=snap2, data_dir=data_dir, agy_pool=pool,
        )
        assert a2.ok is True

        rec2 = sess_store.get(skey)
        assert rec2 is not None
        anchor2 = rec2.conversation_id
        assert anchor2 != anchor1

        await pool.flush_fork_cleaner()

        events = _read_jsonl(fx["acp_log"])
        fork_ids = {e["sessionId"] for e in events if e["method"] == "session/fork"}
        clean_events = _read_jsonl(fx["clean_log"])
        cleaned_ids = {sid for e in clean_events for sid in e["ids"]}
        assert anchor1 in cleaned_ids
        assert fork_ids.issubset(cleaned_ids)
        assert anchor2 not in cleaned_ids
    finally:
        await pool.close_current_loop_workers()

    # 3. Dashboard /api/workspaces/remove also cleans persisted acp_fork anchor via AcpForkCleaner
    save_config(
        {
            "api": {
                "provider": "agy_cli",
                "model": "gemini-helium-medium",
                "agy_bin": str(fx["bin"]),
                "agy_agent": "codescope-expert",
                "agy_session_mode": "acp_fork",
                "agy_cleanup_forks": True,
            }
        },
        data_dir=data_dir,
    )
    mgr = DashboardServerManager(data_dir=data_dir)
    port = _pick_free_port()
    dash_url, _ = mgr.ensure_running(host="127.0.0.1", port=port)
    try:
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr.auth_token or ""}) as client:
            r_cfg = client.post(
                f"{dash_url}/api/config",
                json={"api": {"agy_session_mode": "acp_fork", "agy_cleanup_forks": True}},
            )
            assert r_cfg.status_code == 200
            assert r_cfg.json()["config"]["api"]["agy_session_mode"] == "acp_fork"
            assert r_cfg.json()["config"]["api"]["agy_cleanup_forks"] is True

            r_rm = client.post(
                f"{dash_url}/api/workspaces/remove",
                json={"workspace_path": str(repo), "clear_telemetry": False},
            )
            assert r_rm.status_code == 200
            assert r_rm.json()["removed_agy_sessions"] == 1
        await agy_backend.get_default_agy_pool().flush_fork_cleaner()
        cleaned_after_rm = {sid for e in _read_jsonl(fx["clean_log"]) for sid in e["ids"]}
        assert anchor2 in cleaned_after_rm
    finally:
        mgr.stop()


@pytest.mark.asyncio
async def test_acp_keepalive_and_warmup_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    data_dir = tmp_path / "data"
    repo = tmp_path / "ka_repo"
    cfg = _make_acp_cfg(fx["bin"])
    plan, scan, snap, mod_a = _setup_repo(repo, data_dir, cfg)
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)

    try:
        # 1. Scheduled keepalive (allow_cold_init=False) on cold module MUST NOT create an anchor, spawn ACP, or log error telemetry
        cold_probe = await probe_module_cache_async(
            plan=plan, scan=scan, module_id=mod_a, config=cfg,
            telemetry=telemetry, snapshot=snap, data_dir=data_dir,
            agy_pool=pool, allow_cold_init=False,
        )
        assert cold_probe.ok is False
        assert cold_probe.probe_skipped_reason == "no_matching_anchor"
        assert telemetry.list_requests(kind="keepalive") == []
        assert _read_jsonl(fx["acp_log"]) == []
        assert pool.count_workspace_workers(repo, data_dir=data_dir) == 0

        # 2. Explicit warmup (allow_cold_init=True) seeds ONLY the clean anchor with ZERO extra fork
        warm = await probe_module_cache_async(
            plan=plan, scan=scan, module_id=mod_a, config=cfg,
            telemetry=telemetry, snapshot=snap, data_dir=data_dir,
            agy_pool=pool, allow_cold_init=True, question_preview="[Module Warmup]",
        )
        assert warm.ok is True
        events_after_warm = _read_jsonl(fx["acp_log"])
        assert len([e for e in events_after_warm if e["method"] == "session/new"]) == 1
        assert len([e for e in events_after_warm if e["method"] == "session/fork"]) == 0
        anchor_id = next(e["sessionId"] for e in events_after_warm if e["method"] == "session/new")

        # 3. Scheduled keepalive on warm anchor forks, sends OK, reports high cache hit rate, closes & cleans fork
        probe_ok = await probe_module_cache_async(
            plan=plan, scan=scan, module_id=mod_a, config=cfg,
            telemetry=telemetry, snapshot=snap, data_dir=data_dir,
            agy_pool=pool, allow_cold_init=False,
        )
        assert probe_ok.ok is True
        assert probe_ok.cache_hit_rate == pytest.approx(7650 / 8000)

        await pool.flush_fork_cleaner()
        events_after_probe = _read_jsonl(fx["acp_log"])
        probe_forks = [e for e in events_after_probe if e["method"] == "session/fork"]
        assert len(probe_forks) == 1
        assert probe_forks[0]["parentId"] == anchor_id
        probe_fid = probe_forks[0]["sessionId"]

        # Anchor itself was never touched by the probe prompt
        anchor_prompts = [e for e in events_after_probe if e["method"] == "session/prompt" and e["sessionId"] == anchor_id]
        assert len(anchor_prompts) == 1
        assert probe_fid in {sid for e in _read_jsonl(fx["clean_log"]) for sid in e["ids"]}

        # 4. If anchor disappeared on disk: allow_cold_init=False clears stale DB record without cold-seeding
        (fx["state_dir"] / f"fail_fork_{anchor_id}.flag").write_text("1", encoding="utf-8")
        probe_stale = await probe_module_cache_async(
            plan=plan, scan=scan, module_id=mod_a, config=cfg,
            telemetry=telemetry, snapshot=snap, data_dir=data_dir,
            agy_pool=pool, allow_cold_init=False,
        )
        assert probe_stale.ok is False
        skey = AgySessionStore.make_key(repo, mod_a, cfg.api.model, cfg.api.agy_agent, mode="acp_fork")
        assert AgySessionStore(data_dir=data_dir).get(skey) is None
    finally:
        await pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_acp_anchor_recovery_retries_fallback_and_workspace_stop_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch, supports_fork=True)
    data_dir = tmp_path / "data"
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    cfg = _make_acp_cfg(fx["bin"])
    plan_a, scan_a, snap_a, mod_a = _setup_repo(repo_a, data_dir, cfg, content_a="def a():\n    return 'A'\n" * 15)
    plan_b, scan_b, snap_b, mod_b = _setup_repo(repo_b, data_dir, cfg, content_a="def b():\n    return 'B'\n" * 15)
    telemetry = TelemetryStore(data_dir=data_dir)
    pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)

    try:
        # 1. Seed anchors for both repo_a and repo_b (separate workspace ACP processes)
        ans_a1 = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="Explain A",
            config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        ans_b1 = await ask_module_async(
            plan=plan_b, scan=scan_b, module_id=mod_b, question="Explain B",
            config=cfg, telemetry=telemetry, snapshot=snap_b, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_a1.ok and ans_b1.ok
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 1
        assert pool.count_workspace_workers(repo_b, data_dir=data_dir) == 1

        sess_store = AgySessionStore(data_dir=data_dir)
        skey_a = sess_store.make_key(repo_a, mod_a, cfg.api.model, cfg.api.agy_agent, mode="acp_fork")
        old_anchor_a = sess_store.get(skey_a).conversation_id

        events_before = _read_jsonl(fx["acp_log"])
        pid_a = next(e["pid"] for e in events_before if e["method"] == "session/new" and e["sessionId"] == old_anchor_a)
        pid_b = next(e["pid"] for e in events_before if e["method"] == "session/new" and e["sessionId"] != old_anchor_a)
        assert pid_a != pid_b

        # 2. Simulate missing anchor on disk -> auto-rebuilds anchor and retries once seamlessly
        (fx["state_dir"] / f"fail_fork_{old_anchor_a}.flag").write_text("1", encoding="utf-8")
        ans_recover = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="Recover after anchor deletion",
            config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_recover.ok is True
        rebuilt_anchor_a = sess_store.get(skey_a).conversation_id
        assert rebuilt_anchor_a != old_anchor_a

        # 2b. Fresh AgyWorkerPool (cross-process restart) directly forks persisted anchor without session/new
        new_count_before_cross = len([e for e in _read_jsonl(fx["acp_log"]) if e["method"] == "session/new"])
        cross_pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)
        try:
            ans_cross = await ask_module_async(
                plan=plan_a, scan=scan_a, module_id=mod_a, question="Cross-process direct fork",
                config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=cross_pool,
            )
            assert ans_cross.ok is True
            assert len([e for e in _read_jsonl(fx["acp_log"]) if e["method"] == "session/new"]) == new_count_before_cross
            # Idle reaper closes idle ACP client cleanly
            reaped = await cross_pool.reap_idle(idle_seconds=0.001)
            assert reaped == 1
            assert cross_pool.count_workspace_workers(repo_a, data_dir=data_dir) == 0
        finally:
            await cross_pool.close_current_loop_workers()

        # 3. Retryable transient 503 retries and succeeds; terminal quota error preserves anchor without retry
        (fx["state_dir"] / "acp_503_once.flag").write_text("1", encoding="utf-8")
        ans_503 = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="SIMULATE_503_ONCE transient retry",
            config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_503.ok is True

        ans_quota = await ask_module_async(
            plan=plan_a, scan=scan_a, module_id=mod_a, question="SIMULATE_QUOTA_ERROR",
            config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_quota.ok is False
        assert "Quota exhausted" in ans_quota.error_message
        assert sess_store.get(skey_a).conversation_id == rebuilt_anchor_a

        # 4. stop_workspace(repo_a) mid-flight aborts repo_a cleanly, closes repo_a ACP process, preserves anchor,
        #    and leaves repo_b's ACP process alive on the EXACT same PID!
        inflight = asyncio.create_task(
            ask_module_async(
                plan=plan_a, scan=scan_a, module_id=mod_a, question="SLEEP_SLOW inflight stop",
                config=cfg, telemetry=telemetry, snapshot=snap_a, data_dir=data_dir, agy_pool=pool,
            )
        )
        await asyncio.sleep(0.25)
        stop_res = await stop_workspace_lifecycle(repo_a, data_dir=data_dir, agy_pool=pool)
        assert stop_res.runtime_status == STATUS_STOPPED
        assert stop_res.closed_workers == 1
        race_ans = await inflight
        assert race_ans.ok is False
        assert "stopped" in race_ans.error_message.lower()
        assert pool.count_workspace_workers(repo_a, data_dir=data_dir) == 0
        assert pool.count_workspace_workers(repo_b, data_dir=data_dir) == 1
        assert sess_store.get(skey_a).conversation_id == rebuilt_anchor_a

        # repo_b still runs on the exact same ACP process PID
        ans_b2 = await ask_module_async(
            plan=plan_b, scan=scan_b, module_id=mod_b, question="Follow-up on B after A stopped",
            config=cfg, telemetry=telemetry, snapshot=snap_b, data_dir=data_dir, agy_pool=pool,
        )
        assert ans_b2.ok is True
        b2_prompts = [e for e in _read_jsonl(fx["acp_log"]) if e["method"] == "session/prompt"]
        assert b2_prompts[-1]["pid"] == pid_b
    finally:
        await pool.close_current_loop_workers()

    # 5. Legacy agy exposing ACP without `sessionCapabilities.fork` falls back seamlessly to stream_json
    fx["mode_file"].write_text(json.dumps({"supports_fork": False}), encoding="utf-8")
    fallback_pool = AgyWorkerPool(fork_cleanup_delay_seconds=0.1)
    try:
        ans_fb = await ask_module_async(
            plan=plan_b, scan=scan_b, module_id=mod_b, question="Fallback without fork capability",
            config=cfg, telemetry=telemetry, snapshot=snap_b, data_dir=data_dir, agy_pool=fallback_pool,
        )
        assert ans_fb.ok is True
        assert "STREAM_FALLBACK_OK" in ans_fb.raw_content
        assert "backend=agy_cli(turn=1)" in ans_fb.text
        assert len(_read_jsonl(fx["stream_log"])) == 1
    finally:
        await fallback_pool.close_current_loop_workers()


@pytest.mark.asyncio
async def test_acp_fork_cleaner_validation_and_batch_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _create_fake_acp_agy_fixture(tmp_path, monkeypatch)
    cleaner = AcpForkCleaner(
        flush_delay_seconds=5.0,
        batch_size=3,
        exec_prefix_fn=lambda b: agy_backend._build_agy_exec_prefix(b),
    )

    # Reject flag injection / invalid identifiers while accepting valid IDs
    added = cleaner.enqueue(
        str(fx["bin"]),
        ["--all", "bad&id", "frk-valid-1", "frk-valid-2", "frk-valid-1"],
    )
    assert added == 2
    assert cleaner.pending_count() == 2

    # Adding 3rd valid ID crosses batch_size=3 -> triggers immediate flush without waiting 5s
    added2 = cleaner.enqueue(str(fx["bin"]), ["frk-valid-3"])
    assert added2 == 1

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if _read_jsonl(fx["clean_log"]):
            break
        await asyncio.sleep(0.05)

    clean_events = _read_jsonl(fx["clean_log"])
    assert len(clean_events) == 1
    assert clean_events[0]["ids"] == ["frk-valid-1", "frk-valid-2", "frk-valid-3"]
    assert cleaner.pending_count() == 0
