"""End-to-end stdio MCP test spawning real codescope.server and invoking all 6 tools."""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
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


def _start_mock_openai() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            payload = {
                "id": "chatcmpl-e2e",
                "model": body.get("model", "e2e-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "E2E 模块分析完成。\n\n## 跨模块线索\n- 无额外跨模块依赖",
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
    (repo / "auth" / "login.py").write_text("def login_user(user_id, session_token):\n    return 'LOGIN_OK'\n" * 160, encoding="utf-8")
    (repo / "payments" / "charge.py").write_text("def charge_card(order_id, amount_cents):\n    return 'CHARGE_OK'\n" * 160, encoding="utf-8")

    mock_srv, mock_base_url = _start_mock_openai()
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

                # Verify exact 6 tools exposed
                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                assert tool_names == {
                    "init_workspace",
                    "list_modules",
                    "ask_module",
                    "ask_modules_parallel",
                    "grep_search",
                    "get_dashboard_url",
                }

                # 1. get_dashboard_url + verify live HTTP health
                dash_out = _extract_text(await session.call_tool("get_dashboard_url", {"open_in_browser": False}))
                m_url = re.search(r"http://127\.0\.0\.1:\d+", dash_out)
                assert m_url is not None, f"Dashboard URL missing from output: {dash_out}"
                dash_url = m_url.group(0)
                health_resp = httpx.get(f"{dash_url}/api/health", timeout=3.0)
                assert health_resp.status_code == 200
                assert health_resp.json()["service"] == "codescope-dashboard"

                # 1b. Uninitialized workspace guard: list_modules & ask_module must NOT auto-shard or call LLM
                uninit_list = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "尚未初始化" in uninit_list
                uninit_ask = _extract_text(
                    await session.call_tool(
                        "ask_module",
                        {"workspace_path": str(repo), "module_id": "auth", "question": "Should block"},
                    )
                )
                assert "尚未初始化" in uninit_ask
                assert not (data_dir / "state").exists()

                # 1c. Dangerous root guard on init_workspace (home dir refused unless force=True)
                home_refusal = _extract_text(
                    await session.call_tool("init_workspace", {"workspace_path": str(Path.home())})
                )
                assert "拒绝" in home_refusal

                # 2. init_workspace
                init_out = _extract_text(
                    await session.call_tool(
                        "init_workspace",
                        {"workspace_path": str(repo), "refresh": True, "generate_summaries": True},
                    )
                )
                assert "CodeScope 模块通讯录" in init_out
                assert "activate_project" in init_out

                # 3. list_modules
                list_out = _extract_text(await session.call_tool("list_modules", {"workspace_path": str(repo)}))
                assert "auth" in list_out
                assert "payments" in list_out

                # 4. grep_search
                grep_out = _extract_text(
                    await session.call_tool(
                        "grep_search",
                        {"workspace_path": str(repo), "pattern": "LOGIN_OK"},
                    )
                )
                assert "bundled_rg" in grep_out
                assert "auth/login.py:2:" in grep_out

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

                # Confirm full tool telemetry (2 summaries + 1 ask + 2 parallel asks + 1 grep = 6) and keepalive state
                st = httpx.get(f"{dash_url}/api/state", timeout=3.0).json()
                assert st["summary"]["total_requests"] == 6
                assert st["summary"]["by_kind"]["ask"]["requests"] == 3
                assert st["summary"]["by_kind"]["summary"]["requests"] == 2
                assert st["summary"]["by_kind"]["grep"]["requests"] == 1
                assert len(st["keepalive"]["experts"]) == 2
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
