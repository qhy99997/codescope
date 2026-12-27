"""Tests for codescope.web_dashboard: loopback REST API, key masking/preservation, port reuse, HTML SPA."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

import codescope.web_dashboard as web_dashboard
from codescope.config import load_config
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.web_dashboard import DashboardServerManager, probe_dashboard_health
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore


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
    assert mgr1.auth_token and len(mgr1.auth_token) >= 32
    assert mgr1.access_url == f"{url1}/?token={mgr1.auth_token}"
    assert (data_dir / "dashboard_url.txt").read_text(encoding="utf-8").strip() == url1

    try:
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr1.auth_token}) as client:
            # 1. HTML SPA check (offline, zero external CDN links, panel visibility beats .stack)
            r_html = client.get(f"{url1}/")
            assert r_html.status_code == 200
            assert "CodeScope Dashboard" in r_html.text
            assert "cdn.jsdelivr" not in r_html.text
            assert "unpkg.com" not in r_html.text
            assert ".panel:not(.active) { display: none; }" in r_html.text
            assert ".panel.active.stack { display: flex; }" in r_html.text
            assert "auth-modal-bg" in r_html.text
            assert "visibilitychange" in r_html.text
            assert "host: '127.0.0.1'" not in r_html.text

            # 2. Health endpoint
            r_health = client.get(f"{url1}/api/health")
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["ok"] is True
            assert health["service"] == "codescope-dashboard"
            assert health["instance_id"]
            assert "auth_token" not in health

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
        assert mgr2.auth_token == mgr1.auth_token
        assert mgr2.access_url == mgr1.access_url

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
            auth_hdr = {"X-CodeScope-Token": mgr.auth_token or ""}
            r_exfil_ping = client.post(
                f"{dash_url}/api/ping",
                json={"base_url": att_url},
                headers={"Origin": f"http://localhost:{dport}", "Sec-Fetch-Site": "same-origin", **auth_hdr},
            )
            assert r_exfil_ping.status_code == 400
            assert r_exfil_ping.json()["ok"] is False

            r_exfil_models = client.post(
                f"{dash_url}/api/models",
                json={"base_url": att_url},
                headers={"Origin": f"http://127.0.0.1:{dport}", "Sec-Fetch-Site": "same-origin", **auth_hdr},
            )
            assert r_exfil_models.status_code == 400
            assert r_exfil_models.json()["ok"] is False

            # Invalid non-HTTP scheme rejected on /api/config
            r_bad_scheme = client.post(
                f"{dash_url}/api/config",
                json={"api": {"base_url": "file:///etc/passwd"}},
                headers=auth_hdr,
            )
            assert r_bad_scheme.status_code == 400

            # Initialize repo first (required by /api/grep boundary), then test invalid regex -> clean 400 JSON
            r_init_repo = client.post(
                f"{dash_url}/api/workspaces/init",
                json={"workspace_path": str(repo), "generate_summaries": False},
                headers=auth_hdr,
            )
            assert r_init_repo.status_code == 200

            r_bad_grep = client.post(
                f"{dash_url}/api/grep",
                json={"workspace_path": str(repo), "pattern": "(unclosed"},
                headers=auth_hdr,
            )
            assert r_bad_grep.status_code == 400
            assert r_bad_grep.json()["ok"] is False

            assert captured_requests == []
    finally:
        mgr.stop()
        att_srv.shutdown()
        att_srv.server_close()


def test_session_token_auth_cookie_redirect_grep_boundary_and_null_byte_safety(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    uninit_dir = tmp_path / "uninitialized_dir"
    uninit_dir.mkdir()
    (uninit_dir / "secret.txt").write_text("SHOULD_NOT_BE_SEARCHED\n", encoding="utf-8")

    init_repo = tmp_path / "init_repo"
    (init_repo / "src").mkdir(parents=True)
    (init_repo / "ignored_dir").mkdir(parents=True)
    (init_repo / "src" / "ok.py").write_text("NEEDLE_VISIBLE = 1\n", encoding="utf-8")
    (init_repo / "ignored_dir" / "skip.py").write_text("NEEDLE_HIDDEN = 1\n", encoding="utf-8")
    (init_repo / ".codescope.json").write_text(
        json.dumps({"scanner": {"ignore_globs": ["ignored_dir/**"]}}),
        encoding="utf-8",
    )

    port = _pick_free_port()
    mgr = DashboardServerManager(data_dir=data_dir)
    url, _ = mgr.ensure_running(host="127.0.0.1", port=port)
    token = mgr.auth_token or ""
    assert len(token) >= 32

    try:
        # 1. Unauthenticated /api/* endpoints (except /api/health & /api/auth) return 401
        with httpx.Client(timeout=5.0) as anon:
            assert anon.get(f"{url}/api/health").status_code == 200
            assert anon.get(f"{url}/api/state").status_code == 401
            assert anon.post(f"{url}/api/config", json={}).status_code == 401
            assert anon.post(f"{url}/api/grep", json={"workspace_path": str(uninit_dir), "pattern": "x"}).status_code == 401

            # Invalid token on GET /?token=... returns 403 and sets no cookie
            r_bad_tok = anon.get(f"{url}/?token=wrong-token", follow_redirects=False)
            assert r_bad_tok.status_code == 403
            assert "set-cookie" not in {k.lower() for k in r_bad_tok.headers.keys()}

            # POST /api/auth enforces CSRF checks (403/415) BEFORE auth (401)
            r_auth_csrf = anon.post(
                f"{url}/api/auth",
                json={"token": "wrong-token"},
                headers={"Origin": "http://localhost:3000"},
            )
            assert r_auth_csrf.status_code == 403
            r_auth_host = anon.post(
                f"{url}/api/auth",
                json={"token": token},
                headers={"Host": "evil.example.com"},
            )
            assert r_auth_host.status_code == 403
            r_auth_ct = anon.post(
                f"{url}/api/auth",
                content=json.dumps({"token": token}),
                headers={"Content-Type": "text/plain"},
            )
            assert r_auth_ct.status_code == 415
            r_auth_bad = anon.post(
                f"{url}/api/auth",
                json={"token": "wrong-token"},
                headers={"Origin": url},
            )
            assert r_auth_bad.status_code == 401

        # 2. GET /?token=<valid> sets HttpOnly; SameSite=Strict cookie & 302 -> /
        with httpx.Client(timeout=5.0) as cookie_client:
            r_redir = cookie_client.get(f"{url}/?token={token}", follow_redirects=False)
            assert r_redir.status_code == 302
            assert r_redir.headers.get("Location") == "/"
            assert r_redir.headers.get("Cache-Control") == "no-store"
            set_cookie = r_redir.headers.get("Set-Cookie", "")
            assert f"codescope_session={token}" in set_cookie
            assert "HttpOnly" in set_cookie
            assert "SameSite=Strict" in set_cookie
            assert "Path=/" in set_cookie

            # Subsequent /api/state works via stored cookie without X-CodeScope-Token header
            r_state_cookie = cookie_client.get(f"{url}/api/state")
            assert r_state_cookie.status_code == 200
            assert r_state_cookie.json()["ok"] is True

        # 3. POST /api/auth with valid token sets cookie that authenticates /api/state
        with httpx.Client(timeout=5.0) as auth_post_client:
            r_auth_ok = auth_post_client.post(
                f"{url}/api/auth",
                json={"token": token},
                headers={"Origin": url},
            )
            assert r_auth_ok.status_code == 200
            assert r_auth_ok.json()["ok"] is True
            set_cookie2 = r_auth_ok.headers.get("Set-Cookie", "")
            assert "HttpOnly" in set_cookie2 and "SameSite=Strict" in set_cookie2
            assert auth_post_client.get(f"{url}/api/state").status_code == 200

        # 4. Authenticated /api/grep rejects uninitialized dir (400) & honors ignore_globs on initialized repo
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": token}) as authed:
            r_uninit_grep = authed.post(
                f"{url}/api/grep",
                json={"workspace_path": str(uninit_dir), "pattern": "SHOULD_NOT_BE_SEARCHED"},
            )
            assert r_uninit_grep.status_code == 400
            assert r_uninit_grep.json()["ok"] is False

            assert authed.post(
                f"{url}/api/workspaces/init",
                json={"workspace_path": str(init_repo), "generate_summaries": False},
            ).status_code == 200

            r_ok_grep = authed.post(
                f"{url}/api/grep",
                json={"workspace_path": str(init_repo), "pattern": "NEEDLE_"},
            )
            assert r_ok_grep.status_code == 200
            matched_paths = [m["path"] for m in r_ok_grep.json()["matches"]]
            assert "src/ok.py" in matched_paths
            assert "ignored_dir/skip.py" not in matched_paths

            # 5. Malformed query param with null byte returns clean HTTP 400 JSON (no crash)
            r_null = authed.get(f"{url}/api/state?workspace=bad%00path")
            assert r_null.status_code == 400
            assert r_null.json()["ok"] is False
    finally:
        mgr.stop()


def test_health_probe_blocks_redirects_and_rejects_mismatched_instance_id(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    target_hits: list[str] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            target_hits.append(self.path)
            payload = json.dumps(
                {
                    "ok": True,
                    "service": "codescope-dashboard",
                    "data_dir": str(data_dir),
                    "instance_id": "secret-id",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()
    target_port = target_srv.server_address[1]

    class RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/api/health")
            self.send_header("Content-Length", "0")
            self.end_headers()

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    redir_port = redir_srv.server_address[1]

    class RogueSpoofHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            payload = json.dumps(
                {
                    "ok": True,
                    "service": "codescope-dashboard",
                    "data_dir": str(data_dir),
                    "instance_id": "forged-attacker-instance-id",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    rogue_srv = ThreadingHTTPServer(("127.0.0.1", 0), RogueSpoofHandler)
    threading.Thread(target=rogue_srv.serve_forever, daemon=True).start()
    rogue_port = rogue_srv.server_address[1]

    mgr = DashboardServerManager(data_dir=data_dir)
    mgr_restart = DashboardServerManager(data_dir=data_dir)
    try:
        # 1. Redirect probe must be blocked and target must never be contacted
        assert probe_dashboard_health(f"http://127.0.0.1:{redir_port}") is None
        assert target_hits == []

        # 2. Rogue server squatting preferred port with forged instance_id must NOT be reused!
        url_fresh, reused = mgr.ensure_running(host="127.0.0.1", port=rogue_port)
        assert reused is False
        assert url_fresh != f"http://127.0.0.1:{rogue_port}"
        first_token = mgr.auth_token
        sess1 = json.loads((data_dir / "dashboard_session.json").read_text(encoding="utf-8"))
        assert sess1["auth_token"] == first_token
        assert sess1["instance_id"]
        first_instance_id = sess1["instance_id"]

        # 3. stop() clears instance_id to "" while preserving auth_token across restarts
        mgr.stop()
        sess_stopped = json.loads((data_dir / "dashboard_session.json").read_text(encoding="utf-8"))
        assert sess_stopped["auth_token"] == first_token
        assert sess_stopped["instance_id"] == ""

        # Restart reuses persistent auth_token and generates a brand-new instance_id
        _, reused_restart = mgr_restart.ensure_running(host="127.0.0.1", port=0)
        assert reused_restart is False
        assert mgr_restart.auth_token == first_token
        sess2 = json.loads((data_dir / "dashboard_session.json").read_text(encoding="utf-8"))
        assert sess2["auth_token"] == first_token
        assert sess2["instance_id"] and sess2["instance_id"] != first_instance_id
    finally:
        mgr.stop()
        mgr_restart.stop()
        target_srv.shutdown()
        target_srv.server_close()
        redir_srv.shutdown()
        redir_srv.server_close()
        rogue_srv.shutdown()
        rogue_srv.server_close()


def test_dashboard_ipv6_loopback_binding(tmp_path: Path) -> None:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("::1", 0))
    except OSError:
        pytest.skip("Host OS has IPv6 loopback (::1) disabled")

    data_dir = tmp_path / "ipv6_data"
    mgr = DashboardServerManager(data_dir=data_dir)
    mgr2 = DashboardServerManager(data_dir=data_dir)
    try:
        url, reused = mgr.ensure_running(host="::1", port=0)
        assert reused is False
        assert url.startswith("http://[::1]:")
        assert mgr.access_url == f"{url}/?token={mgr.auth_token}"

        health = probe_dashboard_health(url)
        assert health is not None and health["ok"] is True

        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr.auth_token or ""}) as client:
            r_state = client.get(f"{url}/api/state")
            assert r_state.status_code == 200
            assert r_state.json()["server"]["url"] == url

        # Second manager reuses the live IPv6 instance cleanly
        port_num = int(url.rsplit(":", 1)[1])
        url2, reused2 = mgr2.ensure_running(host="::1", port=port_num)
        assert reused2 is True
        assert url2 == url
    finally:
        mgr.stop()


def test_dashboard_remove_ordering_keepalive_fault_tolerance_and_shards_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")

    # 1. Verify /api/state shards cache hits on repeated polls and invalidates on disk changes
    build_calls = 0
    real_build = web_dashboard._build_shards_payload

    def _spy_build(dd: Path, selected: str | None):
        nonlocal build_calls
        build_calls += 1
        return real_build(dd, selected)

    monkeypatch.setattr(web_dashboard, "_build_shards_payload", _spy_build)

    mgr = DashboardServerManager(data_dir=data_dir)
    url, _ = mgr.ensure_running(host="127.0.0.1", port=0)
    try:
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr.auth_token or ""}) as client:
            assert client.post(
                f"{url}/api/workspaces/init",
                json={"workspace_path": str(repo), "generate_summaries": False},
            ).status_code == 200

            assert client.get(f"{url}/api/state").status_code == 200
            assert build_calls == 1
            # Immediate second poll with identical fingerprint reuses cached shards payload
            assert client.get(f"{url}/api/state").status_code == 200
            assert build_calls == 1

            # Direct on-disk .codescope.json write invalidates fingerprint immediately
            (repo / ".codescope.json").write_text(json.dumps({"context": {"update_mode": "cold_hot"}}), encoding="utf-8")
            assert client.get(f"{url}/api/state").status_code == 200
            assert build_calls == 2

            # 2. Fault-tolerant KeepAliveManager.record_real_activity in /api/ask (H6)
            WorkspaceStateStore(data_dir=data_dir).set_status(repo, STATUS_RUNNING)
            from codescope.llm_client import ExpertAnswer

            async def _fake_ask(**kwargs: Any) -> ExpertAnswer:
                return ExpertAnswer(module_id=kwargs["module_id"], ok=True, text="COMPLETED_ANSWER")

            def _boom_record(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("keepalive disk write failed")

            monkeypatch.setattr(web_dashboard, "ask_module_async", _fake_ask)
            monkeypatch.setattr(web_dashboard.KeepAliveManager, "record_real_activity", _boom_record)
            mod_id = client.get(f"{url}/api/state").json()["shards_by_workspace"][str(repo.resolve())]["shards"][0]["module_id"]
            r_ask = client.post(
                f"{url}/api/ask",
                json={"workspace_path": str(repo), "module_id": mod_id, "question": "hello", "enable_rg": False},
            )
            assert r_ask.status_code == 200
            assert r_ask.json()["ok"] is True
            assert r_ask.json()["text"] == "COMPLETED_ANSWER"

            # 3. _handle_workspace_remove deletes WorkspaceStateStore BEFORE closing agy workers (H7)
            events: list[str] = []
            real_delete = WorkspaceStateStore.delete

            def _spy_delete(self: WorkspaceStateStore, ws_path: str | Path) -> bool:
                events.append("state_delete")
                return real_delete(self, ws_path)

            pool = web_dashboard.get_default_agy_pool()
            real_close = pool.close_workspace_workers

            async def _spy_close(ws_path: str | Path, *, data_dir: Path | None = None) -> int:
                events.append("close_workers")
                return await real_close(ws_path, data_dir=data_dir)

            monkeypatch.setattr(WorkspaceStateStore, "delete", _spy_delete)
            monkeypatch.setattr(pool, "close_workspace_workers", _spy_close)
            r_rm = client.post(f"{url}/api/workspaces/remove", json={"workspace_path": str(repo)})
            assert r_rm.status_code == 200
            assert events == ["state_delete", "close_workers"]
    finally:
        mgr.stop()


def test_malformed_ipv6_urls_and_concurrent_state_singleflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    # 1. probe_dashboard_health safely returns None on malformed IPv6 bracket URLs
    assert probe_dashboard_health("http://[bad]:18765") is None
    assert probe_dashboard_health("http://[::1") is None

    data_dir = tmp_path / "sf_data"
    repo = tmp_path / "sf_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("VAL = 1\n", encoding="utf-8")

    build_calls = 0
    build_lock = threading.Lock()
    real_build = web_dashboard._build_shards_payload

    def _slow_build(dd: Path, selected: str | None):
        nonlocal build_calls
        with build_lock:
            build_calls += 1
        time.sleep(0.15)
        return real_build(dd, selected)

    monkeypatch.setattr(web_dashboard, "_build_shards_payload", _slow_build)

    mgr = DashboardServerManager(data_dir=data_dir)
    url, _ = mgr.ensure_running(host="127.0.0.1", port=0)
    token = mgr.auth_token or ""
    port = int(url.rsplit(":", 1)[1])

    try:
        with httpx.Client(timeout=5.0) as client:
            # 2. Malformed IPv6 bracket Origin / Referer and userinfo Origin return clean 403 (no 500/crash)
            r_bad_origin = client.post(
                f"{url}/api/auth",
                json={"token": token},
                headers={"Origin": "http://[bad]:1234"},
            )
            assert r_bad_origin.status_code == 403

            r_bad_ref = client.post(
                f"{url}/api/auth",
                json={"token": token},
                headers={"Referer": "http://[bad]:1234/path"},
            )
            assert r_bad_ref.status_code == 403

            r_userinfo_origin = client.post(
                f"{url}/api/auth",
                json={"token": token},
                headers={"Origin": f"http://user:pass@127.0.0.1:{port}"},
            )
            assert r_userinfo_origin.status_code == 403

            # 3. Malformed IPv6 bracket request-target in POST returns clean 400 JSON (no 500/socket drop)
            raw_req = (
                f"POST http://[bad]:1234/api/auth HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Origin: {url}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 2\r\n"
                f"Connection: close\r\n\r\n"
                "{}"
            ).encode("ascii")
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall(raw_req)
                chunks: list[bytes] = []
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
            assert raw_resp.startswith("HTTP/1.0 400") or raw_resp.startswith("HTTP/1.1 400")
            body_part = raw_resp.split("\r\n\r\n", 1)[1]
            assert json.loads(body_part)["ok"] is False

            # 4. Concurrent /api/state single-flight triggers _build_shards_payload strictly ONCE
            assert client.post(
                f"{url}/api/workspaces/init",
                json={"workspace_path": str(repo), "generate_summaries": False},
                headers={"X-CodeScope-Token": token},
            ).status_code == 200

            n_workers = 6
            barrier = threading.Barrier(n_workers)
            statuses: list[int] = []
            errors: list[Exception] = []

            def _poll() -> None:
                try:
                    barrier.wait(timeout=5.0)
                    r = httpx.get(
                        f"{url}/api/state",
                        headers={"X-CodeScope-Token": token},
                        timeout=5.0,
                    )
                    statuses.append(r.status_code)
                    assert r.json()["ok"] is True
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_poll) for _ in range(n_workers)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

            assert errors == []
            assert statuses == [200] * n_workers
            assert build_calls == 1
    finally:
        mgr.stop()


@pytest.mark.asyncio
async def test_dashboard_keepalive_decoupling_and_get_dashboard_url_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codescope.config import save_config
    from codescope.keepalive import KeepAliveManager
    from codescope.server import create_server

    data_dir = tmp_path / "decoupled_data"
    save_config(
        {
            "dashboard": {"enabled": False, "host": "127.0.0.1", "port": _pick_free_port()},
            "keepalive": {"enabled": True},
        },
        data_dir=data_dir,
    )

    started_ka: list[KeepAliveManager] = []
    stopped_ka: list[KeepAliveManager] = []
    real_start_bg = KeepAliveManager.start_background
    real_stop_bg = KeepAliveManager.stop

    def _spy_start(self: KeepAliveManager, *, poll_interval_seconds: float = 30.0) -> None:
        started_ka.append(self)
        real_start_bg(self, poll_interval_seconds=poll_interval_seconds)

    def _spy_stop(self: KeepAliveManager) -> None:
        stopped_ka.append(self)
        real_stop_bg(self)

    monkeypatch.setattr(KeepAliveManager, "start_background", _spy_start)
    monkeypatch.setattr(KeepAliveManager, "stop", _spy_stop)

    def _text(res: Any) -> str:
        return "\n".join(getattr(c, "text", str(c)) for c in (res.content or []))

    # 1. dashboard.enabled=False + keepalive.enabled=True -> MCP server still runs its own keepalive, no dashboard started
    mcp, dash_mgr = create_server(data_dir=data_dir, start_dashboard=True, start_keepalive=True)
    try:
        assert dash_mgr.url is None
        assert len(started_ka) == 1
        assert started_ka[0]._thread is not None and started_ka[0]._thread.is_alive()

        # 2. get_dashboard_url() without force_start refuses to launch a disabled dashboard
        out_disabled = _text(await mcp.call_tool("get_dashboard_url", {"open_in_browser": False}))
        assert "已禁用自动拉起" in out_disabled
        assert "force_start=True" in out_disabled
        assert dash_mgr.url is None

        # 3. get_dashboard_url(force_start=True) explicitly starts dashboard WITHOUT spawning a second keepalive loop
        out_forced = _text(
            await mcp.call_tool("get_dashboard_url", {"open_in_browser": False, "force_start": True})
        )
        assert "已启动本地面板" in out_forced
        assert "/?token=" in out_forced
        assert dash_mgr.url is not None
        assert dash_mgr._keepalive is None
        assert len(started_ka) == 1
    finally:
        dash_mgr.stop()

    # Stopping dash_mgr cleanly stops the server-owned keepalive thread as well
    assert started_ka[0] in stopped_ka
    assert started_ka[0]._thread is None

    # 4. When dashboard auto-start is disabled (`--no-dashboard`), get_dashboard_url STILL reuses an already-running external dashboard
    data_dir2 = tmp_path / "reuse_data"
    ext_port = _pick_free_port()
    save_config(
        {"dashboard": {"enabled": False, "host": "127.0.0.1", "port": ext_port}},
        data_dir=data_dir2,
    )
    ext_mgr = DashboardServerManager(data_dir=data_dir2)
    ext_url, _ = ext_mgr.ensure_running(host="127.0.0.1", port=ext_port, start_keepalive=False)
    assert ext_mgr._keepalive is None
    mcp2, dash_mgr2 = create_server(data_dir=data_dir2, start_dashboard=False, start_keepalive=False)
    try:
        assert dash_mgr2.probe_existing() == ext_url
        out_reused = _text(await mcp2.call_tool("get_dashboard_url", {"open_in_browser": False}))
        assert "复用已有本地面板" in out_reused
        assert ext_url in out_reused
        assert "/?token=" in out_reused
        assert dash_mgr2._server is None
    finally:
        dash_mgr2.stop()
        ext_mgr.stop()

    # After external dashboard stops, probe_existing returns None and clears stale cached URL
    assert dash_mgr2.probe_existing() is None
    assert dash_mgr2.url is None


def test_signal_handler_registration_cleanup_and_restoration() -> None:
    import signal

    import codescope.server as server_mod

    orig_term = signal.getsignal(signal.SIGTERM)
    orig_break = signal.getsignal(signal.SIGBREAK) if hasattr(signal, "SIGBREAK") else None

    # 1. server._graceful_termination_signals installs handler raising SystemExit(0) and restores previous handler
    with server_mod._graceful_termination_signals():
        cur_term = signal.getsignal(signal.SIGTERM)
        assert cur_term is not orig_term
        assert callable(cur_term)
        with pytest.raises(SystemExit) as exc_info:
            cur_term(signal.SIGTERM, None)
        assert exc_info.value.code == 0
        if hasattr(signal, "SIGBREAK"):
            assert signal.getsignal(signal.SIGBREAK) is not orig_break

    assert signal.getsignal(signal.SIGTERM) is orig_term
    if hasattr(signal, "SIGBREAK"):
        assert signal.getsignal(signal.SIGBREAK) is orig_break

    # 2. web_dashboard._graceful_dashboard_signals sets stop_event and restores previous handler
    stop_ev = threading.Event()
    with web_dashboard._graceful_dashboard_signals(stop_ev):
        cur_term2 = signal.getsignal(signal.SIGTERM)
        assert cur_term2 is not orig_term
        assert callable(cur_term2)
        cur_term2(signal.SIGTERM, None)
        assert stop_ev.is_set() is True

    assert signal.getsignal(signal.SIGTERM) is orig_term
    if hasattr(signal, "SIGBREAK"):
        assert signal.getsignal(signal.SIGBREAK) is orig_break

    # 3. Non-main thread safely no-ops without ValueError
    worker_errors: list[Exception] = []

    def _bg() -> None:
        try:
            with server_mod._graceful_termination_signals():
                pass
            with web_dashboard._graceful_dashboard_signals(threading.Event()):
                pass
        except Exception as exc:
            worker_errors.append(exc)

    th = threading.Thread(target=_bg)
    th.start()
    th.join(timeout=5.0)
    assert worker_errors == []


