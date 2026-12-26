"""Tests for codescope.llm_client: mock OpenAI server, cached_tokens variants, rg tool loop, 400 fallback, concurrency."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from codescope.config import ApiConfig, CodeScopeConfig, ContextConfig, ExpertConfig, PricingConfig, ShardingConfig
from codescope.llm_client import (
    append_irrelevant_gate_instruction,
    ask_module_async,
    ask_modules_parallel_async,
    compute_retry_delay,
    extract_usage,
    is_not_in_module_response,
    ping_api_async,
)
from codescope.prompt_builder import assemble_module_prompt
from codescope.scanner import scan_workspace
from codescope.sharder import build_shard_plan
from codescope.snapshot import build_baseline_snapshot
from codescope.telemetry import TelemetryStore


class _MockLLMState:
    def __init__(self) -> None:
        self.mode = "openai_cached"
        self.requests: list[dict[str, Any]] = []
        self.inflight = 0
        self.max_inflight = 0
        self.delay_s = 0.0
        self.fail_429_remaining = 0
        self.lock = threading.Lock()


def _start_mock_llm_server(state: _MockLLMState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            with state.lock:
                state.inflight += 1
                state.max_inflight = max(state.max_inflight, state.inflight)
                state.requests.append(body)

            try:
                if state.delay_s > 0:
                    time.sleep(state.delay_s)

                mode = state.mode
                with state.lock:
                    should_429 = state.fail_429_remaining > 0
                    if should_429:
                        state.fail_429_remaining -= 1
                if should_429:
                    resp = json.dumps({"error": {"code": "429", "message": "rate limit 2000000 tokens per minute"}}).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0.02")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if mode == "reject_tools_400" and "tools" in body:
                    resp = json.dumps({"error": {"message": "tools parameter not supported"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                messages = body.get("messages") or []
                tool_msgs = [m for m in messages if m.get("role") == "tool"]

                if mode == "rg_two_rounds" and len(tool_msgs) < 2 and "tools" in body:
                    pattern = "MAGIC_TOKEN_1" if len(tool_msgs) == 0 else "MAGIC_TOKEN_2"
                    payload = {
                        "id": f"chatcmpl-round-{len(tool_msgs)}",
                        "model": body.get("model", "mock-model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"call_{len(tool_msgs) + 1}",
                                            "type": "function",
                                            "function": {
                                                "name": "rg_search",
                                                "arguments": json.dumps({"pattern": pattern}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 5000,
                            "completion_tokens": 30,
                            "prompt_cache_hit_tokens": 4000,
                        },
                    }
                else:
                    if mode == "deepseek_cached":
                        usage = {
                            "prompt_tokens": 10000,
                            "completion_tokens": 120,
                            "prompt_cache_hit_tokens": 7500,
                        }
                        tool_summary = f" (saw {len(tool_msgs)} rg results)" if tool_msgs else ""
                        content = (
                            f"分析结论：已定位核心逻辑{tool_summary}。\n\n"
                            "## 跨模块线索\n- 无额外外部依赖"
                        )
                        payload = {
                            "id": "chatcmpl-final",
                            "model": body.get("model", "mock-model"),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                            "usage": usage,
                        }
                    elif mode == "gateway_cached":
                        usage = {
                            "prompt_tokens": 10000,
                            "completion_tokens": 100,
                            "cached_tokens": 6000,
                        }
                        tool_summary = f" (saw {len(tool_msgs)} rg results)" if tool_msgs else ""
                        content = (
                            f"分析结论：已定位核心逻辑{tool_summary}。\n\n"
                            "## 跨模块线索\n- 无额外外部依赖"
                        )
                        payload = {
                            "id": "chatcmpl-final",
                            "model": body.get("model", "mock-model"),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                            "usage": usage,
                        }
                    elif mode == "not_in_module_on_b":
                        user_text = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
                        sys_text = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
                        if "`mod-b`" in sys_text or "`mod_b`" in sys_text or "mod_b/b.py" in user_text:
                            content = "  `NOT_IN_MODULE`。 \n"
                        else:
                            content = "核心逻辑在 mod_a/a.py 中。\n\n## 跨模块线索\n- 无"
                        usage = {
                            "prompt_tokens": 10000,
                            "completion_tokens": 10,
                            "prompt_tokens_details": {"cached_tokens": 8000},
                        }
                        payload = {
                            "id": "chatcmpl-gate",
                            "model": body.get("model", "mock-model"),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                            "usage": usage,
                        }
                    else:
                        usage = {
                            "prompt_tokens": 10000,
                            "completion_tokens": 150,
                            "prompt_tokens_details": {"cached_tokens": 8000},
                        }

                        tool_summary = f" (saw {len(tool_msgs)} rg results)" if tool_msgs else ""
                        content = (
                            f"分析结论：已定位核心逻辑{tool_summary}。\n\n"
                            "## 跨模块线索\n- 无额外外部依赖"
                        )
                        payload = {
                            "id": "chatcmpl-final",
                            "model": body.get("model", "mock-model"),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                            "usage": usage,
                        }

                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            finally:
                with state.lock:
                    state.inflight -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


def test_extract_usage_multi_vendor() -> None:
    assert extract_usage({"usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 800}}}) == (1000, 800, 50)
    assert extract_usage({"usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": 700}}) == (1000, 700, 50)
    assert extract_usage({"usage": {"prompt_tokens": 1000, "completion_tokens": 50, "cached_tokens": 600}}) == (1000, 600, 50)


@pytest.mark.asyncio
async def test_llm_client_tool_loop_fallback_concurrency_and_telemetry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("MAGIC_TOKEN_1 = 'alpha'\n" * 40, encoding="utf-8")
    (repo / "mod_b" / "b.py").write_text("MAGIC_TOKEN_2 = 'beta'\n" * 40, encoding="utf-8")

    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(target_tokens=300, max_tokens=500))
    mod_ids = [s.module_id for s in plan.shards]
    assert len(mod_ids) >= 2

    state = _MockLLMState()
    server, base_url = _start_mock_llm_server(state)
    store = TelemetryStore(data_dir=tmp_path / "data")

    try:
        cfg = CodeScopeConfig(
            api=ApiConfig(base_url=base_url, api_key="sk-mock-1234567890", model="deepseek-chat", timeout_seconds=15),
            sharding=ShardingConfig(target_tokens=300, max_tokens=500, max_concurrency=2),
            expert=ExpertConfig(enable_internal_rg=True, max_tool_rounds=2),
            pricing=PricingConfig(currency="¥", input_per_1m=2.0, cached_input_per_1m=0.2, output_per_1m=3.0),
        )

        # 1. Two-round internal rg_search loop + DeepSeek cache field
        state.mode = "rg_two_rounds"
        ans = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=mod_ids[0],
            question="Find MAGIC_TOKEN_1 and MAGIC_TOKEN_2",
            config=cfg,
            telemetry=store,
            enable_rg=True,
        )
        assert ans.ok is True
        assert ans.tool_rounds == 2
        assert ans.rg_ms > 0
        assert ans.cached_tokens > 0
        assert "saw 2 rg results" in ans.text
        assert "[CodeScope Stats]" in ans.text
        assert "activate_project" in ans.text

        # 2. HTTP 400 on tools -> automatic fallback without tools
        state.mode = "reject_tools_400"
        ans_fb = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=mod_ids[0],
            question="Fallback test",
            config=cfg,
            telemetry=store,
            enable_rg=True,
        )
        assert ans_fb.ok is True
        assert ans_fb.tool_rounds == 0

        # 3. Bounded concurrency (max_concurrency=2 across 4 parallel queries)
        state.mode = "deepseek_cached"
        state.delay_s = 0.08
        state.max_inflight = 0
        queries = [{"module_id": mod_ids[i % len(mod_ids)], "question": f"Q{i}"} for i in range(4)]
        par_answers = await ask_modules_parallel_async(
            plan=plan,
            scan=scan,
            queries=queries,
            config=cfg,
            telemetry=store,
            enable_rg=False,
        )
        assert len(par_answers) == 4
        assert all(a.ok for a in par_answers)
        assert state.max_inflight <= 2

        # 4. Graceful handling when api_key is empty
        state.delay_s = 0.0
        no_key_cfg = CodeScopeConfig(api=ApiConfig(base_url=base_url, api_key="", model="deepseek-chat"))
        no_key_ans = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=mod_ids[0],
            question="No key test",
            config=no_key_cfg,
            telemetry=store,
            dashboard_url="http://127.0.0.1:18765",
        )
        assert no_key_ans.ok is False
        assert "127.0.0.1:18765" in no_key_ans.text

        # 5. Ping API
        ping_res = await ping_api_async(cfg)
        assert ping_res["ok"] is True
        assert ping_res["latency_ms"] >= 0

        # Telemetry recorded every single call (1 + 1 + 4 + 1 = 7)
        summary = store.get_summary()
        assert summary["total_requests"] == 7
        assert summary["success_requests"] == 6
        assert summary["error_requests"] == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_llm_client_rate_limit_429_auto_retry(tmp_path: Path) -> None:
    import httpx

    # Auto-detect Retry-After & x-ratelimit-reset-tokens & TPM body
    r_hdr = httpx.Response(429, headers={"Retry-After": "3.5"})
    assert compute_retry_delay(r_hdr, 0, 5.0) == pytest.approx(3.5)

    r_dur = httpx.Response(429, headers={"x-ratelimit-reset-tokens": "12s"})
    assert compute_retry_delay(r_dur, 0, 5.0) == pytest.approx(12.0)

    r_tpm = httpx.Response(429, text='{"error":{"message":"rate limit 2000000 tokens per minute"}}')
    assert compute_retry_delay(r_tpm, 0, 5.0) >= 10.0

    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("X = 1\n" * 20, encoding="utf-8")
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(target_tokens=300, max_tokens=500))
    mod_id = plan.shards[0].module_id

    state = _MockLLMState()
    server, base_url = _start_mock_llm_server(state)
    store = TelemetryStore(data_dir=tmp_path / "data")
    try:
        # With max_retries=2, transient 429 recovers automatically
        state.fail_429_remaining = 1
        cfg_retry = CodeScopeConfig(
            api=ApiConfig(base_url=base_url, api_key="sk-mock", model="mock", max_retries=2, retry_base_seconds=0.05),
        )
        ans_ok = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_id, question="Retry test", config=cfg_retry, telemetry=store, enable_rg=False
        )
        assert ans_ok.ok is True
        assert state.fail_429_remaining == 0

        # With max_retries=0, 429 fails immediately without retry
        state.fail_429_remaining = 1
        cfg_no_retry = CodeScopeConfig(
            api=ApiConfig(base_url=base_url, api_key="sk-mock", model="mock", max_retries=0, retry_base_seconds=0.05),
        )
        ans_fail = await ask_module_async(
            plan=plan, scan=scan, module_id=mod_id, question="No retry test", config=cfg_no_retry, telemetry=store, enable_rg=False
        )
        assert ans_fail.ok is False
        assert "HTTP 429" in ans_fail.error_message
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_llm_client_preserves_tools_schema_on_final_round_for_prefix_cache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("MAGIC_TOKEN_1 = 'alpha'\nMAGIC_TOKEN_2 = 'beta'\n" * 20, encoding="utf-8")
    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(target_tokens=300, max_tokens=500))
    mod_id = plan.shards[0].module_id

    state = _MockLLMState()
    state.mode = "rg_two_rounds"
    server, base_url = _start_mock_llm_server(state)
    store = TelemetryStore(data_dir=tmp_path / "data")
    try:
        cfg = CodeScopeConfig(
            api=ApiConfig(base_url=base_url, api_key="sk-mock", model="mock", timeout_seconds=15),
            expert=ExpertConfig(enable_internal_rg=True, max_tool_rounds=2),
        )
        ans = await ask_module_async(
            plan=plan,
            scan=scan,
            module_id=mod_id,
            question="Use two rg rounds then conclude",
            config=cfg,
            telemetry=store,
            enable_rg=True,
        )
        assert ans.ok is True
        assert ans.tool_rounds == 2
        assert len(state.requests) == 3
        # Round 1 & 2: auto; Round 3 (final synthesis): tools kept intact with tool_choice='none'
        assert "tools" in state.requests[0] and state.requests[0]["tool_choice"] == "auto"
        assert "tools" in state.requests[1] and state.requests[1]["tool_choice"] == "auto"
        assert "tools" in state.requests[2] and state.requests[2]["tool_choice"] == "none"
    finally:
        server.shutdown()
        server.server_close()


def test_is_not_in_module_response_edge_cases() -> None:
    assert is_not_in_module_response("NOT_IN_MODULE") is True
    assert is_not_in_module_response("  not_in_module \n") is True
    assert is_not_in_module_response("`NOT_IN_MODULE`.") is True
    assert is_not_in_module_response("“NOT_IN_MODULE”。") is True
    assert is_not_in_module_response("```text\nNOT_IN_MODULE\n```") is True
    assert is_not_in_module_response("") is False
    assert is_not_in_module_response("   ") is False
    # Never false-positive on substantive answers that merely mention the sentinel token
    assert is_not_in_module_response("该模块包含关键逻辑，因此不应输出 NOT_IN_MODULE。\n- 路径：`src/auth.py`") is False
    assert is_not_in_module_response("NOT_IN_MODULE，但 src/auth.py 中有相关常量定义。") is False


@pytest.mark.asyncio
async def test_irrelevant_gate_preserves_prefix_cache_and_flags_answers(tmp_path: Path) -> None:
    repo = tmp_path / "gate_repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    (repo / "mod_a" / "a.py").write_text("def handle_alpha():\n    return 'alpha'\n" * 40, encoding="utf-8")
    (repo / "mod_b" / "b.py").write_text("def handle_beta():\n    return 'beta'\n" * 40, encoding="utf-8")

    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(target_tokens=300, max_tokens=500))
    snapshot = build_baseline_snapshot(plan, scan)
    mod_a = next(s.module_id for s in plan.shards if "mod-a" in s.module_id or "mod_a" in s.module_id)
    mod_b = next(s.module_id for s in plan.shards if "mod-b" in s.module_id or "mod_b" in s.module_id)

    # Byte-exact prefix stability assertion in BOTH diff_overlay and cold_hot modes
    base_q = "Where is handle_alpha implemented?"
    gated_q = append_irrelevant_gate_instruction(base_q)
    for ctx_cfg, snap in [
        (ContextConfig(update_mode="diff_overlay"), snapshot),
        (ContextConfig(update_mode="cold_hot"), None),
    ]:
        p_plain = assemble_module_prompt(plan, scan, mod_a, base_q, context_cfg=ctx_cfg, snapshot=snap)
        p_gated = assemble_module_prompt(plan, scan, mod_a, gated_q, context_cfg=ctx_cfg, snapshot=snap)
        assert p_plain.layer1_system == p_gated.layer1_system
        assert p_plain.prefix_1_2 == p_gated.prefix_1_2
        assert p_plain.prefix_1_2_3 == p_gated.prefix_1_2_3
        assert "NOT_IN_MODULE" not in p_gated.layer1_system
        assert "NOT_IN_MODULE" in p_gated.messages[1]["content"].rsplit("[QUESTION]", 1)[-1]

    # Parallel execution flags irrelevant module while keeping raw question in telemetry
    state = _MockLLMState()
    state.mode = "not_in_module_on_b"
    server, base_url = _start_mock_llm_server(state)
    store = TelemetryStore(data_dir=tmp_path / "data")
    try:
        cfg = CodeScopeConfig(
            api=ApiConfig(base_url=base_url, api_key="sk-mock", model="mock", timeout_seconds=15),
            sharding=ShardingConfig(target_tokens=300, max_tokens=500, max_concurrency=2),
        )
        answers = await ask_modules_parallel_async(
            plan=plan,
            scan=scan,
            queries=[
                {"module_id": mod_a, "question": base_q},
                {"module_id": mod_b, "question": base_q},
            ],
            config=cfg,
            telemetry=store,
            enable_rg=False,
            snapshot=snapshot,
            filter_irrelevant=True,
        )
        by_mod = {a.module_id: a for a in answers}
        assert by_mod[mod_a].ok is True and by_mod[mod_a].is_irrelevant is False
        assert "核心逻辑在 mod_a/a.py" in by_mod[mod_a].raw_content
        assert by_mod[mod_b].ok is True and by_mod[mod_b].is_irrelevant is True
        assert "NOT_IN_MODULE" in by_mod[mod_b].raw_content

        # Telemetry must store the clean user question without gating template noise
        reqs = store.list_requests(limit=10)
        assert len(reqs) == 2
        assert all(r["question_preview"] == base_q for r in reqs)
    finally:
        server.shutdown()
        server.server_close()
