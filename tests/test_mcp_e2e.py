"""End-to-end stdio MCP test spawning real codescope.server and invoking all 9 tools."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from codescope.config import save_config


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_mock_openai(summary_delay_sec: float = 0.0) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
            is_summary = "模块ID:" in raw_body
            if is_summary and summary_delay_sec > 0:
                time.sleep(summary_delay_sec)
            messages = body.get("messages") or []
            sys_content = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
            user_content = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
            if is_summary:
                reply_text = "异步生成的测试模块中文摘要。"
            elif "TRIGGER_IRRELEVANT_PAYMENTS" in user_content and "`payments`" in sys_content:
                reply_text = "NOT_IN_MODULE"
            else:
                reply_text = "E2E 模块分析完成。\n\n## 跨模块线索\n- 无额外跨模块依赖"
            payload = {
                "id": "chatcmpl-e2e",
                "model": body.get("model", "e2e-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": reply_text,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 900},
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
    return srv, f"http://{host}:{port}/v1"


def _extract_text(tool_result: Any) -> str:
    return "\n".join(getattr(c, "text", str(c)) for c in (tool_result.content or []))


@pytest.mark.asyncio
async def test_mcp_stdio_server_all_six_tools(tmp_path: Path) -> None:
    repo = tmp_path / "e2e_repo"
    data_dir = tmp_path / "e2e_data"
    (repo / "auth").mkdir(parents=True)
    (repo / "payments").mkdir(parents=True)
    (repo / "generated").mkdir(parents=True)
    (repo / "auth" / "login.py").write_text("def login_user(user_id, session_token):\n    return 'LOGIN_OK'\n" * 160, encoding="utf-8")
    (repo / "payments" / "charge.py").write_text("def charge_card(order_id, amount_cents):\n    return 'CHARGE_OK'\n" * 160, encoding="utf-8")
    (repo / "generated" / "huge.py").write_text("GEN_TOKEN = 1\n" * 400, encoding="utf-8")
    (repo / ".codescope.json").write_text(
        json.dumps({"scanner": {"ignore_globs": ["generated/**"]}}),
        encoding="utf-8",
    )

    mock_srv, mock_base_url = _start_mock_openai(summary_delay_sec=0.5)
    dash_port = _pick_free_port()

    save_config(
        {
            "api": {
                "base_url": mock_base_url,
                "api_key": "sk-e2e-test-1234567890",
                "model": "e2e-model",
            },
            "sharding": {
                "target_tokens": 1200,
                "max_tokens": 2000,
            },
            "dashboard": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": dash_port,
            },
        },
        data_dir=data_dir,
    )

    env = os.environ.copy()
    env["CODESCOPE_DATA_DIR"] = str(data_dir)
    env["PYTHONUNBUFFERED"] = "1"
    # Ensure no user env vars override our isolated mock config
    env.pop("CODESCOPE_API_KEY", None)
    env.pop("CODESCOPE_BASE_URL", None)
    env.pop("CODESCOPE_MODEL", None)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "codescope.server", "--data-dir", str(data_dir)],
        env=env,
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Verify exact 9 tools exposed (including start_workspace, stop_workspace, route_modules)
                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                assert tool_names == {
                    "init_workspace",
                    "start_workspace",
                    "stop_workspace",
                    "list_modules",
                    "route_modules",
                    "ask_module",
                    "ask_modules_parallel",
                    "grep_search",
                    "get_dashboard_url",
                }

                # 1. get_dashboard_url + verify live HTTP health and session token file
                dash_out = _extract_text(await session.call_tool("get_dashboard_url", {"open_in_browser": False}))
                m_url = re.search(r"http://127\.0\.0\.1:\d+", dash_out)
                assert m_url is not None, f"Dashboard URL missing from output: {dash_out}"
                assert "/?token=" in dash_out
                dash_url = m_url.group(0)
                session_data = json.loads((data_dir / "dashboard_session.json").read_text(encoding="utf-8"))
                assert session_data.get("auth_token") and session_data.get("instance_id")
                auth_headers = {"X-CodeScope-Token": session_data["auth_token"]}
                health_resp = httpx.get(f"{dash_url}/api/health", timeout=3.0)
                assert health_resp.status_code == 200
                health_json = health_resp.json()
                assert health_json["service"] == "codescope-dashboard"
                assert health_json["instance_id"] == session_data["instance_id"]
                assert "auth_token" not in health_json
                assert httpx.get(f"{dash_url}/api/state", timeout=3.0).status_code == 401

                # 1b. Uninitialized workspace guard: list_modules, route_modules & ask_module must NOT auto-shard or call LLM
                uninit_list = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "尚未初始化" in uninit_list
                uninit_route = _extract_text(
                    await session.call_tool(
                        "route_modules",
                        {"workspace_path": str(repo), "query": "login_user"},
                    )
                )
                assert "尚未初始化" in uninit_route
                uninit_ask = _extract_text(
                    await session.call_tool(
                        "ask_module",
                        {"workspace_path": str(repo), "module_id": "auth", "question": "Should block"},
                    )
                )
                assert "尚未初始化" in uninit_ask
                assert not (data_dir / "state").exists()

                # 1c. Dangerous root guard on init_workspace & start_workspace (home dir refused unless force=True)
                home_refusal = _extract_text(
                    await session.call_tool("init_workspace", {"workspace_path": str(Path.home())})
                )
                assert "拒绝" in home_refusal
                start_home_refusal = _extract_text(
                    await session.call_tool("start_workspace", {"workspace_path": str(Path.home())})
                )
                assert "拒绝" in start_home_refusal

                # 1d. Dry-run preview returns directory breakdown without writing shards.json
                preview_out = _extract_text(
                    await session.call_tool(
                        "init_workspace",
                        {"workspace_path": str(repo), "preview": True},
                    )
                )
                assert "预览模式（未写入基线）" in preview_out
                assert "目录 Token 分布（调参参考）" in preview_out
                assert "generated" not in preview_out
                assert not (data_dir / "state").exists()

                # 2. init_workspace (non-blocking background summaries return before the 0.5s mock finishes)
                t_init = time.perf_counter()
                init_out = _extract_text(
                    await session.call_tool(
                        "init_workspace",
                        {"workspace_path": str(repo), "refresh": True, "generate_summaries": True},
                    )
                )
                init_elapsed = time.perf_counter() - t_init
                assert "CodeScope 模块通讯录" in init_out
                assert "后台异步生成" in init_out
                assert "activate_project" in init_out
                assert "generated" not in init_out
                assert "`stopped`" in init_out
                assert init_elapsed < 0.45, f"Expected non-blocking init_workspace, took {init_elapsed:.2f}s"

                # 2b. Newly initialized workspace defaults to stopped: ask_module / ask_modules_parallel are blocked,
                #     while read-only list_modules, route_modules, and grep_search remain usable.
                stopped_ask = _extract_text(
                    await session.call_tool(
                        "ask_module",
                        {"workspace_path": str(repo), "module_id": "auth", "question": "Blocked while stopped"},
                    )
                )
                assert "已停止" in stopped_ask
                stopped_par = _extract_text(
                    await session.call_tool(
                        "ask_modules_parallel",
                        {
                            "workspace_path": str(repo),
                            "queries": [{"module_id": "auth", "question": "Blocked while stopped"}],
                        },
                    )
                )
                assert "已停止" in stopped_par

                # 3. list_modules & route_modules (including hot-add & hot-delete realtime sync)
                list_out = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "auth" in list_out
                assert "payments" in list_out
                assert "generated" not in list_out
                assert "`stopped`" in list_out

                route_out = _extract_text(
                    await session.call_tool(
                        "route_modules",
                        {"workspace_path": str(repo), "query": "login_user session_token"},
                    )
                )
                assert "CodeScope 本地模块路由" in route_out
                assert "`auth`" in route_out
                assert "auth/login.py" in route_out

                hot_file = repo / "payments" / "refund_webhook.py"
                hot_file.write_text("def handle_stripe_dispute_webhook():\n    return 'ok'\n", encoding="utf-8")
                route_hot = _extract_text(
                    await session.call_tool(
                        "route_modules",
                        {"workspace_path": str(repo), "query": "handle_stripe_dispute_webhook"},
                    )
                )
                assert "`payments`" in route_hot
                assert "payments/refund_webhook.py" in route_hot

                hot_file.unlink()
                route_del = _extract_text(
                    await session.call_tool(
                        "route_modules",
                        {"workspace_path": str(repo), "query": "handle_stripe_dispute_webhook"},
                    )
                )
                assert "低置信度告警" in route_del
                assert "refund_webhook.py" not in route_del

                # 4. grep_search (also verifies scanner.ignore_globs is honored via M4)
                grep_out = _extract_text(
                    await session.call_tool(
                        "grep_search",
                        {"workspace_path": str(repo), "pattern": "LOGIN_OK"},
                    )
                )
                assert "bundled_rg" in grep_out
                assert "auth/login.py:2:" in grep_out

                grep_ignored = _extract_text(
                    await session.call_tool(
                        "grep_search",
                        {"workspace_path": str(repo), "pattern": "GEN_TOKEN"},
                    )
                )
                assert "generated/huge.py" not in grep_ignored

                # 4b. start_workspace activates all experts (reusing existing shards)
                start_out = _extract_text(
                    await session.call_tool("start_workspace", {"workspace_path": str(repo)})
                )
                assert "CodeScope 专家已启动" in start_out
                assert "`running`" in start_out
                assert "复用已有分片基线" in start_out

                # 5. ask_module
                ask_out = _extract_text(
                    await session.call_tool(
                        "ask_module",
                        {
                            "workspace_path": str(repo),
                            "module_id": "auth",
                            "question": "How does login_user work?",
                            "enable_rg": False,
                        },
                    )
                )
                assert "E2E 模块分析完成" in ask_out
                assert "[CodeScope Stats]" in ask_out

                # 6. ask_modules_parallel
                par_out = _extract_text(
                    await session.call_tool(
                        "ask_modules_parallel",
                        {
                            "workspace_path": str(repo),
                            "queries": [
                                {"module_id": "auth", "question": "Check auth"},
                                {"module_id": "payments", "question": "Check payments"},
                            ],
                            "enable_rg": False,
                        },
                    )
                )
                assert "Module `auth` (OK)" in par_out
                assert "Module `payments` (OK)" in par_out

                # Confirm background summaries completed and full telemetry (2 summaries + 1 ask + 2 parallel asks + 2 greps = 7)
                deadline = time.perf_counter() + 4.0
                st: dict[str, Any] = {}
                while time.perf_counter() < deadline:
                    st = httpx.get(f"{dash_url}/api/state", headers=auth_headers, timeout=3.0).json()
                    if st["summary"]["by_kind"].get("summary", {}).get("requests", 0) >= 2:
                        break
                    await asyncio.sleep(0.05)

                assert st["summary"]["total_requests"] == 7
                assert st["summary"]["by_kind"]["ask"]["requests"] == 3
                assert st["summary"]["by_kind"]["summary"]["requests"] == 2
                assert st["summary"]["by_kind"]["grep"]["requests"] == 2
                assert len(st["keepalive"]["experts"]) == 2

                # Verify persisted shards.json picked up the background LLM summaries and running state is visible
                list_after = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "异步生成的测试模块中文摘要" in list_after
                assert "`running`" in list_after

                # Refreshing shards on an already-running workspace preserves running state
                refresh_out = _extract_text(
                    await session.call_tool("init_workspace", {"workspace_path": str(repo), "refresh": True})
                )
                assert "`running`" in refresh_out

                # 7. stop_workspace halts experts while keeping read-only tools & state intact
                stop_out = _extract_text(
                    await session.call_tool("stop_workspace", {"workspace_path": str(repo)})
                )
                assert "CodeScope 专家已停止" in stop_out
                assert "`stopped`" in stop_out
                ask_after_stop = _extract_text(
                    await session.call_tool(
                        "ask_module",
                        {"workspace_path": str(repo), "module_id": "auth", "question": "Should block after stop"},
                    )
                )
                assert "已停止" in ask_after_stop
                grep_after_stop = _extract_text(
                    await session.call_tool(
                        "grep_search",
                        {"workspace_path": str(repo), "pattern": "LOGIN_OK"},
                    )
                )
                assert "auth/login.py:2:" in grep_after_stop
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()


@pytest.mark.asyncio
async def test_mcp_e2e_large_repo_folding_and_not_in_module_pruning(tmp_path: Path) -> None:
    repo = tmp_path / "mega25_repo"
    data_dir = tmp_path / "mega25_data"

    # Build 25 modules across 5 domains under src/ (5 subdirs per domain) so module count > 20
    domains = ["auth", "payments", "orders", "shipping", "analytics"]
    for dom in domains:
        for idx in range(5):
            sub = repo / "src" / dom / f"part_{idx}"
            sub.mkdir(parents=True)
            (sub / f"{dom}_service_{idx}.py").write_text(
                f"def run_{dom}_worker_{idx}(req):\n    return '{dom}_{idx}'\n" * 60,
                encoding="utf-8",
            )

    # Also build a 2-module repo for clean NOT_IN_MODULE + keepalive isolation verification
    gate_repo = tmp_path / "gate_repo"
    (gate_repo / "auth").mkdir(parents=True)
    (gate_repo / "payments").mkdir(parents=True)
    (gate_repo / "auth" / "login.py").write_text("def verify_session():\n    return True\n" * 160, encoding="utf-8")
    (gate_repo / "payments" / "charge.py").write_text("def process_charge():\n    return True\n" * 160, encoding="utf-8")

    mock_srv, mock_base_url = _start_mock_openai(summary_delay_sec=0.0)
    dash_port = _pick_free_port()

    save_config(
        {
            "api": {
                "base_url": mock_base_url,
                "api_key": "sk-e2e-test-1234567890",
                "model": "e2e-model",
            },
            "sharding": {
                "target_tokens": 500,
                "max_tokens": 900,
            },
            "dashboard": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": dash_port,
            },
        },
        data_dir=data_dir,
    )

    env = os.environ.copy()
    env["CODESCOPE_DATA_DIR"] = str(data_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("CODESCOPE_API_KEY", None)
    env.pop("CODESCOPE_BASE_URL", None)
    env.pop("CODESCOPE_MODEL", None)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "codescope.server", "--data-dir", str(data_dir)],
        env=env,
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # 1. Init 25-module repo -> list_modules automatically folds into 2-level domains
                init25 = _extract_text(
                    await session.call_tool("init_workspace", {"workspace_path": str(repo), "refresh": True})
                )
                assert "自动两级折叠" in init25

                folded = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "自动两级折叠" in folded
                assert "| `src/auth` |" in folded
                assert "| `src/payments` |" in folded
                assert "route_modules" in folded

                # 2. Expand a single domain with domain="src/payments"
                dom_view = _extract_text(
                    await session.call_tool(
                        "list_modules",
                        {"workspace_path": str(repo), "domain": "src/payments"},
                    )
                )
                assert "自动两级折叠" not in dom_view
                assert "当前筛选域：`src/payments`" in dom_view
                assert "src/payments/part_0" in dom_view
                assert "src/auth/part_0" not in dom_view

                # 3. Expand full table with detailed=True
                full_view = _extract_text(
                    await session.call_tool(
                        "list_modules",
                        {"workspace_path": str(repo), "detailed": True},
                    )
                )
                assert "自动两级折叠" not in full_view
                assert "src/auth/part_0" in full_view
                assert "src/analytics/part_4" in full_view

                # 4. start_workspace auto-inits uninitialized gate_repo + parallel NOT_IN_MODULE pruning & keepalive isolation
                auto_start = _extract_text(
                    await session.call_tool("start_workspace", {"workspace_path": str(gate_repo)})
                )
                assert "CodeScope 专家已启动" in auto_start
                assert "自动执行本地初始化" in auto_start
                par_gated = _extract_text(
                    await session.call_tool(
                        "ask_modules_parallel",
                        {
                            "workspace_path": str(gate_repo),
                            "queries": [
                                {"module_id": "auth", "question": "Check TRIGGER_IRRELEVANT_PAYMENTS"},
                                {"module_id": "payments", "question": "Check TRIGGER_IRRELEVANT_PAYMENTS"},
                            ],
                            "enable_rg": False,
                            "filter_irrelevant": True,
                        },
                    )
                )
                assert "排除 1 个无关" in par_gated
                assert "已排除 1 个无关模块（`payments`）" in par_gated
                assert "Module `auth` (OK)" in par_gated
                assert "Module `payments` (OK)" not in par_gated

                # Confirm excluded module `payments` was NOT registered into keepalive
                dash_out = _extract_text(await session.call_tool("get_dashboard_url", {"open_in_browser": False}))
                m_url = re.search(r"http://127\.0\.0\.1:\d+", dash_out)
                assert m_url is not None
                session_data = json.loads((data_dir / "dashboard_session.json").read_text(encoding="utf-8"))
                auth_headers = {"X-CodeScope-Token": session_data["auth_token"]}
                st = httpx.get(f"{m_url.group(0)}/api/state", headers=auth_headers, timeout=3.0).json()
                ka_mods = [e["module_id"] for e in st["keepalive"]["experts"]]
                assert ka_mods == ["auth"]
                assert st["keepalive"]["experts"][0]["sleep_reason"] is None

                # stop_workspace(all_workspaces=True) marks all workspaces stopped & pauses keep-alive
                stop_all_out = _extract_text(
                    await session.call_tool("stop_workspace", {"all_workspaces": True})
                )
                assert "已停止全部工作区专家" in stop_all_out
                st_after = httpx.get(f"{m_url.group(0)}/api/state", headers=auth_headers, timeout=3.0).json()
                assert st_after["keepalive"]["experts"][0]["sleep_reason"] == "workspace_stopped"
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
