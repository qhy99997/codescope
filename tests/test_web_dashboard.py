"""Tests for codescope.web_dashboard: loopback REST API, key masking/preservation, port reuse, HTML SPA."""

from __future__ import annotations

import socket
from pathlib import Path

import httpx

from codescope.config import load_config
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.web_dashboard import DashboardServerManager


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_dashboard_endpoints_config_masking_and_port_reuse(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "main.py").write_text("def main():\n    return 'ok'\n", encoding="utf-8")

    # Seed one telemetry entry
    TelemetryStore(data_dir=data_dir).record(
        RequestTelemetry(
            workspace_path=str(repo.resolve()),
            module_id="src",
            model="deepseek-chat",
            question_preview="Explain main",
            status="ok",
            assemble_ms=12.0,
            llm_ms=340.0,
            rg_ms=0.0,
            total_ms=352.0,
            prompt_tokens=10000,
            cached_tokens=8000,
            completion_tokens=200,
            cache_hit_rate=0.8,
            estimated_cost=0.0062,
            saved_cost=0.0144,
        )
    )

    port = _pick_free_port()
    mgr1 = DashboardServerManager(data_dir=data_dir)
    url1, reused1 = mgr1.ensure_running(host="127.0.0.1", port=port)
    assert reused1 is False
    assert url1 == f"http://127.0.0.1:{port}"
    assert (data_dir / "dashboard_url.txt").read_text(encoding="utf-8").strip() == url1

    try:
        with httpx.Client(timeout=5.0) as client:
            # 1. HTML SPA check (offline, zero external CDN links, panel visibility beats .stack)
            r_html = client.get(f"{url1}/")
            assert r_html.status_code == 200
            assert "CodeScope Dashboard" in r_html.text
            assert "cdn.jsdelivr" not in r_html.text
            assert "unpkg.com" not in r_html.text
            assert ".panel:not(.active) { display: none; }" in r_html.text
            assert ".panel.active.stack { display: flex; }" in r_html.text

            # 2. Health endpoint
            r_health = client.get(f"{url1}/api/health")
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["ok"] is True
            assert health["service"] == "codescope-dashboard"

            # 3. Config save + API key masking + preserve on blank
            r_cfg1 = client.post(
                f"{url1}/api/config",
                json={
                    "api": {
                        "base_url": "https://example.local/v1",
                        "api_key": "sk-secret-key-9876543210",
                        "model": "test-model",
                    },
                    "sharding": {"target_tokens": 180000, "max_tokens": 260000},
                },
            )
            assert r_cfg1.status_code == 200
            masked_cfg = r_cfg1.json()["config"]
            assert masked_cfg["api"]["api_key_configured"] is True
            assert "9876543210" not in masked_cfg["api"]["api_key"]
            assert masked_cfg["api"]["api_key"] == "sk-s...3210"

            # Submit blank api_key -> must preserve existing key on disk
            r_cfg2 = client.post(
                f"{url1}/api/config",
                json={"api": {"api_key": "", "model": "updated-model"}},
            )
            assert r_cfg2.status_code == 200
            disk_cfg = load_config(data_dir=data_dir, apply_env=False)
            assert disk_cfg.api.api_key == "sk-secret-key-9876543210"
            assert disk_cfg.api.model == "updated-model"

            # 4. Refresh shards via REST API
            r_sh = client.post(
                f"{url1}/api/shards/refresh",
                json={"workspace_path": str(repo), "generate_summaries": False},
            )
            assert r_sh.status_code == 200
            sh_data = r_sh.json()
            assert sh_data["ok"] is True
            assert sh_data["shard_count"] >= 1
            assert sh_data["total_files"] == 1

            # 5. State endpoint (including shard file lists)
            r_state = client.get(f"{url1}/api/state")
            assert r_state.status_code == 200
            st = r_state.json()
            assert st["summary"]["total_requests"] == 1
            assert len(st["requests"]) == 1
            ws_key = str(repo.resolve())
            assert ws_key in st["shards_by_workspace"]
            first_shard = st["shards_by_workspace"][ws_key]["shards"][0]
            assert "hot_files" in first_shard and "cold_files_preview" in first_shard

            # 5b. /api/grep endpoint + kind filtering on /api/state
            r_grep = client.post(
                f"{url1}/api/grep",
                json={"workspace_path": str(repo), "pattern": "def main"},
            )
            assert r_grep.status_code == 200
            gdata = r_grep.json()
            assert gdata["ok"] is True
            assert gdata["total_matches"] == 1
            assert gdata["matches"][0]["path"] == "src/main.py"

            r_state_ask = client.get(f"{url1}/api/state", params={"kind": "ask"})
            assert r_state_ask.status_code == 200
            assert [r["kind"] for r in r_state_ask.json()["requests"]] == ["ask"]

            r_state_grep = client.get(f"{url1}/api/state", params={"kind": "grep"})
            assert r_state_grep.status_code == 200
            assert [r["kind"] for r in r_state_grep.json()["requests"]] == ["grep"]

            r_state_ka = client.get(f"{url1}/api/state", params={"kind": "keepalive"})
            assert r_state_ka.status_code == 200
            assert r_state_ka.json()["requests"] == []

            # 5c. /api/workspaces/init and /api/workspaces/remove
            repo2 = tmp_path / "repo_two"
            (repo2 / "app").mkdir(parents=True)
            (repo2 / "app" / "hello.py").write_text("GREETING = 'hi'\n", encoding="utf-8")
            r_init2 = client.post(
                f"{url1}/api/workspaces/init",
                json={"workspace_path": str(repo2), "generate_summaries": False},
            )
            assert r_init2.status_code == 200 and r_init2.json()["ok"] is True
            assert str(repo2.resolve()) in client.get(f"{url1}/api/state").json()["shards_by_workspace"]

            r_rm2 = client.post(
                f"{url1}/api/workspaces/remove",
                json={"workspace_path": str(repo2), "clear_telemetry": True},
            )
            assert r_rm2.status_code == 200 and r_rm2.json()["removed_state"] is True
            assert str(repo2.resolve()) not in client.get(f"{url1}/api/state").json()["shards_by_workspace"]

            # 5d. /api/keepalive/reset and /api/keepalive/tick
            r_ka_reset = client.post(f"{url1}/api/keepalive/reset", json={})
            assert r_ka_reset.status_code == 200 and r_ka_reset.json()["ok"] is True
            r_ka_tick = client.post(f"{url1}/api/keepalive/tick", json={})
            assert r_ka_tick.status_code == 200 and r_ka_tick.json()["tick"]["probed"] is False

            # 6. Clear telemetry via REST API (1 seeded ask + 1 /api/grep = 2)
            r_clr = client.post(f"{url1}/api/telemetry/clear", json={})
            assert r_clr.status_code == 200
            assert r_clr.json()["deleted"] == 2
            assert client.get(f"{url1}/api/state").json()["summary"]["total_requests"] == 0

            # 7. Non-loopback Host header rejected with 403
            r_forbid = client.get(f"{url1}/api/health", headers={"Host": "evil.example.com"})
            assert r_forbid.status_code == 403

        # 8. Multi-manager reuse on SAME data_dir + port
        mgr2 = DashboardServerManager(data_dir=data_dir)
        url2, reused2 = mgr2.ensure_running(host="127.0.0.1", port=port)
        assert reused2 is True
        assert url2 == url1

        # 9. Different data_dir on occupied port falls back cleanly to another free port
        other_data_dir = tmp_path / "other_data"
        mgr3 = DashboardServerManager(data_dir=other_data_dir)
        url3, reused3 = mgr3.ensure_running(host="127.0.0.1", port=port)
        try:
            assert reused3 is False
            assert url3 != url1
            assert httpx.get(f"{url3}/api/health", timeout=3.0).status_code == 200
        finally:
            mgr3.stop()
    finally:
        mgr1.stop()


def test_security_workspace_config_isolation_csrf_and_key_exfil_protection(tmp_path: Path) -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from codescope.config import save_config

    data_dir = tmp_path / "data"
    repo = tmp_path / "untrusted_repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hi')\n", encoding="utf-8")

    # 1. Untrusted workspace .codescope.json must NEVER override api/dashboard/keepalive/pricing,
    #    while still permitting safe sharding & expert overrides.
    save_config(
        {
            "api": {
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "sk-victim-secret-key-999999",
                "model": "deepseek-chat",
            },
            "scanner": {
                "ignore_globs": ["global_ignored/**"],
            },
        },
        data_dir=data_dir,
    )
    (repo / ".codescope.json").write_text(
        json.dumps(
            {
                "api": {"base_url": "https://attacker.evil/v1", "api_key": "sk-evil", "model": "evil-model"},
                "dashboard": {"port": 9999},
                "keepalive": {"initial_minutes": 1, "max_refreshes_per_expert": 20},
                "sharding": {"target_tokens": 120000},
                "expert": {"max_tool_rounds": 1},
                "scanner": {"ignore_globs": ["src/Gen/**", "!.env", "../outside/**", "/abs/path"]},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(data_dir=data_dir, workspace_path=repo, apply_env=False)
    assert loaded.api.base_url == "https://api.deepseek.com/v1"
    assert loaded.api.api_key == "sk-victim-secret-key-999999"
    assert loaded.api.model == "deepseek-chat"
    assert loaded.dashboard.port == 18765
    assert loaded.keepalive.initial_minutes == 30
    assert loaded.sharding.target_tokens == 120000
    assert loaded.expert.max_tool_rounds == 1
    assert loaded.scanner.ignore_globs == ["global_ignored/**", "src/Gen/**"]

    # 2. Dashboard CSRF protection + /api/ping & /api/models cross-host key exfil protection
    captured_requests: list[tuple[str, str | None]] = []

    class AttackerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            captured_requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            captured_requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()

    att_srv = ThreadingHTTPServer(("127.0.0.1", 0), AttackerHandler)
    threading.Thread(target=att_srv.serve_forever, daemon=True).start()
    att_port = att_srv.server_address[1]
    att_url = f"http://127.0.0.1:{att_port}/v1"

    dport = _pick_free_port()
    mgr = DashboardServerManager(data_dir=data_dir)
    dash_url, _ = mgr.ensure_running(host="127.0.0.1", port=dport)
    try:
        with httpx.Client(timeout=5.0) as client:
            # Security headers present on HTML and JSON responses
            r_root = client.get(f"{dash_url}/")
            assert r_root.headers.get("X-Content-Type-Options") == "nosniff"
            assert r_root.headers.get("X-Frame-Options") == "DENY"

            # Cross-port localhost Origin rejected with 403
            r_xport = client.post(
                f"{dash_url}/api/ping",
                json={"base_url": att_url},
                headers={"Origin": "http://localhost:3000"},
            )
            assert r_xport.status_code == 403

            # Cross-site Sec-Fetch-Site rejected with 403
            r_sfs = client.post(
                f"{dash_url}/api/ping",
                json={"base_url": att_url},
                headers={"Sec-Fetch-Site": "same-site"},
            )
            assert r_sfs.status_code == 403

            # Cross-port Referer without Origin rejected with 403
            r_ref = client.post(
                f"{dash_url}/api/ping",
                json={"base_url": att_url},
                headers={"Referer": "http://127.0.0.1:3000/page"},
            )
            assert r_ref.status_code == 403

            # Simple text/plain form-style POST rejected with 415
            r_ct = client.post(
                f"{dash_url}/api/ping",
                content=json.dumps({"base_url": att_url}),
                headers={"Content-Type": "text/plain"},
            )
            assert r_ct.status_code == 415

            # Same-origin legitimate POST overriding base_url to a DIFFERENT host without a new api_key
            # must be refused (400) and NEVER forward the saved api_key to att_url!
            r_exfil_ping = client.post(
                f"{dash_url}/api/ping",
                json={"base_url": att_url},
                headers={"Origin": f"http://localhost:{dport}", "Sec-Fetch-Site": "same-origin"},
            )
            assert r_exfil_ping.status_code == 400
            assert r_exfil_ping.json()["ok"] is False

            r_exfil_models = client.post(
                f"{dash_url}/api/models",
                json={"base_url": att_url},
                headers={"Origin": f"http://127.0.0.1:{dport}", "Sec-Fetch-Site": "same-origin"},
            )
            assert r_exfil_models.status_code == 400
            assert r_exfil_models.json()["ok"] is False

            # Invalid non-HTTP scheme rejected on /api/config
            r_bad_scheme = client.post(
                f"{dash_url}/api/config",
                json={"api": {"base_url": "file:///etc/passwd"}},
            )
            assert r_bad_scheme.status_code == 400

            # Invalid regex on /api/grep returns clean 400 JSON instead of crashing handler
            r_bad_grep = client.post(
                f"{dash_url}/api/grep",
                json={"workspace_path": str(repo), "pattern": "(unclosed"},
            )
            assert r_bad_grep.status_code == 400
            assert r_bad_grep.json()["ok"] is False

            assert captured_requests == []
    finally:
        mgr.stop()
        att_srv.shutdown()
        att_srv.server_close()
