"""Standalone loopback HTTP server and REST API for the CodeScope web dashboard."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable, Iterator
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from codescope import __version__, get_data_dir
from codescope.agy_backend import AgySessionStore, get_default_agy_pool, resolve_agy_binary
from codescope.config import (
    CodeScopeConfig,
    get_masked_config,
    load_config,
    mask_api_key,
    save_config,
    url_origin,
    validate_agy_identifier,
    validate_http_url,
)
from codescope.grep_engine import grep_search as run_grep_search, resolve_rg_binary
from codescope.keepalive import KeepAliveManager
from codescope.lifecycle import (
    check_unsafe_init_root,
    start_workspace_lifecycle,
    stop_workspace_lifecycle,
)
from codescope.llm_client import (
    ask_module_async,
    generate_module_summaries_async,
    is_backend_configured,
    list_models_async,
    ping_api_async,
)
from codescope.prompt_builder import get_git_dirty_files, inspect_workspace_shards
from codescope.router import sync_repo_index
from codescope.scanner import scan_workspace
from codescope.sharder import (
    ensure_shard_plan,
    get_shards_state_path,
    list_persisted_shard_plans,
    load_shard_plan,
    save_shard_plan,
)
from codescope.snapshot import (
    ensure_baseline_snapshot,
    load_baseline_snapshot,
    prepare_workspace_context,
    snapshot_known_files,
)
from codescope.telemetry import RequestTelemetry, TelemetryStore
from codescope.workspace_state import (
    STATUS_RUNNING,
    STATUS_STOPPED,
    WorkspaceStateStore,
    normalize_workspace_key,
)

logger = logging.getLogger("codescope.dashboard")

_LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
_STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"
_SESSION_COOKIE_NAME = "codescope_session"
_SESSION_FILENAME = "dashboard_session.json"
_HEALTH_MAX_BYTES = 65536
_SHARDS_CACHE_TTL_SECONDS = 4.0

_norm_path = normalize_workspace_key


def _format_http_url(host: str, port: int) -> str:
    h = (host or "").strip()
    if ":" in h and not h.startswith("["):
        return f"http://[{h}]:{port}"
    return f"http://{h}:{port}"


def _canonicalize_loopback_url(url: str) -> str | None:
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except ValueError:
        return None
    if parsed.scheme.lower() != "http":
        return None
    if parsed.username or parsed.password:
        return None
    hostname = (parsed.hostname or "").lower()
    if hostname not in _LOOPBACK_HOSTNAMES:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None or not (1 <= port <= 65535):
        return None
    return _format_http_url(hostname, port)


def _session_file_path(data_dir: Path) -> Path:
    return data_dir / _SESSION_FILENAME


def _read_session_file(data_dir: Path) -> dict[str, Any]:
    path = _session_file_path(data_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_session_file(data_dir: Path, payload: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    target = _session_file_path(data_dir)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".dashboard_session.", suffix=".tmp", dir=str(data_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        if os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except (OSError, ValueError):
        return None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block all HTTP 3xx redirects during health probing."""

    def redirect_request(  # type: ignore[override]
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked: {msg}", headers, fp)


def _is_loopback_host_header(host_header: str, expected_port: int | None = None) -> bool:
    raw = (host_header or "").strip()
    if not raw:
        return False
    port_str = ""
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return False
        hostname = raw[1:end]
        rest = raw[end + 1 :]
        if rest.startswith(":"):
            port_str = rest[1:]
        elif rest:
            return False
    elif ":" in raw:
        hostname, port_str = raw.rsplit(":", 1)
    else:
        hostname = raw
    if hostname.lower() not in _LOOPBACK_HOSTNAMES:
        return False
    if port_str:
        try:
            port = int(port_str)
        except ValueError:
            return False
        if expected_port is not None and port != expected_port:
            return False
    return True


def _is_same_dashboard_origin(url_header: str, expected_port: int) -> bool:
    raw = (url_header or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username or parsed.password:
        return False
    if (parsed.hostname or "").lower() not in _LOOPBACK_HOSTNAMES:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    return port == expected_port


def probe_dashboard_health(url: str, timeout: float = 0.5) -> dict[str, Any] | None:
    """Probe a candidate loopback dashboard URL's /api/health endpoint (bypassing proxies, blocking redirects)."""
    canonical_base = _canonicalize_loopback_url(url)
    if not canonical_base:
        return None
    health_url = f"{canonical_base}/api/health"
    req = urllib.request.Request(health_url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read(_HEALTH_MAX_BYTES)
            payload = json.loads(raw.decode("utf-8"))
            if isinstance(payload, dict) and payload.get("service") == "codescope-dashboard":
                return payload
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return None
    except Exception:
        return None
    return None


class _LoopbackHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR permits duplicate binds on the same port; disable so port conflict detection works.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        data_dir: Path,
        *,
        auth_token: str = "",
        instance_id: str = "",
    ) -> None:
        bind_host = str(server_address[0]).strip()
        if bind_host.startswith("[") and bind_host.endswith("]"):
            bind_host = bind_host[1:-1]
        bind_port = int(server_address[1])
        self.address_family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
        self.data_dir = data_dir
        self.auth_token = auth_token
        self.instance_id = instance_id
        self.telemetry = TelemetryStore(data_dir=data_dir)
        self.dashboard_url = _format_http_url(bind_host, bind_port)
        self._shards_cache_lock = threading.Lock()
        self._shards_cache_cond = threading.Condition(self._shards_cache_lock)
        self._shards_cache: dict[tuple[Any, ...], tuple[float, list[str], dict[str, Any]]] = {}
        self._shards_inflight: set[tuple[Any, ...]] = set()
        self._shards_ws_path_cache: dict[str, tuple[tuple[int, int], str]] = {}
        self._shards_cache_epoch = 0
        super().__init__((bind_host, bind_port), handler_cls)
        actual_host, actual_port = str(self.server_address[0]), int(self.server_address[1])
        self.dashboard_url = _format_http_url(actual_host, actual_port)

    def _compute_shards_fingerprint(self, workspace_filter: str | None) -> tuple[Any, ...]:
        norm_filter = _norm_path(workspace_filter) if workspace_filter else ""
        base_sigs = (
            _stat_sig(self.data_dir / "config.json"),
            _stat_sig(self.data_dir / "workspace_runtime.db"),
            _stat_sig(self.data_dir / "workspace_runtime.db-wal"),
        )
        shard_sigs: list[tuple[str, tuple[int, int]]] = []
        ws_paths: set[str] = set()
        if workspace_filter:
            ws_paths.add(workspace_filter)
        state_dir = self.data_dir / "state"
        if state_dir.is_dir():
            try:
                entries = sorted(os.scandir(state_dir), key=lambda e: e.name)
            except OSError:
                entries = []
            for entry in entries:
                try:
                    if not entry.is_dir():
                        continue
                except OSError:
                    continue
                sp = Path(entry.path) / "shards.json"
                sig = _stat_sig(sp)
                if sig is None:
                    continue
                shard_sigs.append((entry.name, sig))
                sp_key = str(sp)
                with self._shards_cache_lock:
                    cached_ws = self._shards_ws_path_cache.get(sp_key)
                if cached_ws is not None and cached_ws[0] == sig:
                    ws_p = cached_ws[1]
                else:
                    ws_p = ""
                    try:
                        raw = json.loads(sp.read_text(encoding="utf-8"))
                        if isinstance(raw, dict):
                            ws_p = str(raw.get("workspace_path") or "").strip()
                    except Exception:
                        ws_p = ""
                    with self._shards_cache_lock:
                        self._shards_ws_path_cache[sp_key] = (sig, ws_p)
                if ws_p:
                    ws_paths.add(ws_p)

        ws_cfg_sigs = tuple(
            (ws_p, _stat_sig(Path(ws_p) / ".codescope.json"))
            for ws_p in sorted(ws_paths)
        )
        return (norm_filter, base_sigs, tuple(shard_sigs), ws_cfg_sigs)

    def get_shards_payload(self, selected_workspace: str | None) -> tuple[list[str], dict[str, Any]]:
        while True:
            with self._shards_cache_cond:
                epoch_before = self._shards_cache_epoch
            fp = self._compute_shards_fingerprint(selected_workspace)
            with self._shards_cache_cond:
                if self._shards_cache_epoch != epoch_before:
                    continue
                key = (epoch_before, fp)
                now = time.monotonic()
                cached = self._shards_cache.get(key)
                if cached is not None and (now - cached[0]) < _SHARDS_CACHE_TTL_SECONDS:
                    return cached[1], cached[2]
                if key in self._shards_inflight:
                    self._shards_cache_cond.wait(timeout=5.0)
                    continue
                self._shards_inflight.add(key)
                break

        built: tuple[list[str], dict[str, Any]] | None = None
        try:
            built = _build_shards_payload(self.data_dir, selected_workspace)
        finally:
            with self._shards_cache_cond:
                if built is not None and key[0] == self._shards_cache_epoch:
                    if len(self._shards_cache) >= 16:
                        self._shards_cache.clear()
                    self._shards_cache[key] = (time.monotonic(), built[0], built[1])
                self._shards_inflight.discard(key)
                self._shards_cache_cond.notify_all()
        return built

    def invalidate_shards_cache(self) -> None:
        with self._shards_cache_cond:
            self._shards_cache_epoch += 1
            self._shards_cache.clear()
            self._shards_cache_cond.notify_all()


def _build_shards_payload(data_dir: Path, selected_workspace: str | None) -> tuple[list[str], dict[str, Any]]:
    plans = list_persisted_shard_plans(data_dir=data_dir)
    ws_state = WorkspaceStateStore(data_dir=data_dir)
    pool = get_default_agy_pool()
    shards_by_ws: dict[str, Any] = {}
    workspaces: list[str] = []

    for plan in plans:
        ws = plan.workspace_path
        workspaces.append(ws)
        if selected_workspace and _norm_path(ws) != _norm_path(selected_workspace):
            continue

        runtime_status = ws_state.get_status(ws)
        warm_workers = pool.count_workspace_workers(ws, data_dir=data_dir)

        ws_path = Path(ws)
        if ws_path.is_dir():
            try:
                ws_cfg = load_config(data_dir=data_dir, workspace_path=ws_path, apply_env=True)
                existing_snap = load_baseline_snapshot(ws_path, data_dir=data_dir)
                scan = scan_workspace(
                    ws_path,
                    ignore_globs=ws_cfg.scanner.ignore_globs,
                    known_files=snapshot_known_files(existing_snap),
                )
                snapshot = (
                    existing_snap
                    if (ws_cfg.context.update_mode == "diff_overlay" and existing_snap is not None and existing_snap.baseline_mtime_ns == plan.baseline_mtime_ns)
                    else None
                )
                shard_rows = inspect_workspace_shards(
                    plan, scan, context_cfg=ws_cfg.context, snapshot=snapshot
                )
                effective_mode = (
                    "cold_hot"
                    if ws_cfg.context.update_mode != "diff_overlay"
                    else ("diff_overlay" if snapshot is not None else "pending_snapshot")
                )
                shards_by_ws[ws] = {
                    "workspace_path": ws,
                    "repo_hash": plan.repo_hash,
                    "created_at": plan.created_at,
                    "baseline_mtime_ns": plan.baseline_mtime_ns,
                    "runtime_status": runtime_status,
                    "warm_workers": warm_workers,
                    "update_mode": effective_mode,
                    "configured_update_mode": ws_cfg.context.update_mode,
                    "snapshot_ready": snapshot is not None,
                    "has_git_baseline": bool(snapshot and snapshot.baseline_git_commit),
                    "target_tokens": plan.target_tokens,
                    "max_tokens": plan.max_tokens,
                    "shared_base_max_tokens": plan.shared_base_max_tokens,
                    "shared_base_files": plan.shared_base_files,
                    "shared_base_tokens": plan.shared_base_tokens,
                    "total_files": len(scan.files),
                    "total_tokens": scan.total_tokens,
                    "missing_on_disk": False,
                    "shards": shard_rows,
                }
                continue
            except Exception as exc:
                logger.debug("Failed live shard inspection for %s: %s", ws, exc)

        shards_by_ws[ws] = {
            "workspace_path": ws,
            "repo_hash": plan.repo_hash,
            "created_at": plan.created_at,
            "baseline_mtime_ns": plan.baseline_mtime_ns,
            "runtime_status": runtime_status,
            "warm_workers": warm_workers,
            "target_tokens": plan.target_tokens,
            "max_tokens": plan.max_tokens,
            "shared_base_max_tokens": plan.shared_base_max_tokens,
            "shared_base_files": plan.shared_base_files,
            "shared_base_tokens": plan.shared_base_tokens,
            "total_files": sum(s.baseline_file_count for s in plan.shards),
            "total_tokens": sum(s.baseline_tokens for s in plan.shards),
            "missing_on_disk": True,
            "shards": [
                {
                    "module_id": s.module_id,
                    "name": s.name,
                    "dirs": s.dirs,
                    "globs": s.globs,
                    "is_test": s.is_test,
                    "is_catchall": s.is_catchall,
                    "summary": s.summary,
                    "file_count": s.baseline_file_count,
                    "cold_file_count": s.baseline_file_count,
                    "hot_file_count": 0,
                    "cold_tokens": s.baseline_tokens,
                    "shared_base_tokens": plan.shared_base_tokens,
                    "hot_tokens": 0,
                    "total_tokens": s.baseline_tokens + plan.shared_base_tokens,
                    "target_tokens": plan.target_tokens,
                    "max_tokens": plan.max_tokens,
                    "over_target": (s.baseline_tokens + plan.shared_base_tokens) > plan.target_tokens,
                    "over_budget": (s.baseline_tokens + plan.shared_base_tokens) > plan.max_tokens,
                }
                for s in plan.shards
            ],
        }

    return workspaces, shards_by_ws


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the offline SPA and JSON REST API on loopback only."""

    server: _LoopbackHTTPServer
    timeout = 30.0

    def log_message(self, format: str, *args: Any) -> None:
        # Never write HTTP request logs to stdout; log quietly to stderr logger only.
        logger.debug("dashboard http: " + format, *args)

    def _is_valid_token(self, candidate: str) -> bool:
        expected = getattr(self.server, "auth_token", "") or ""
        if not expected or not candidate:
            return False
        return hmac.compare_digest(candidate, expected)

    def _extract_cookie_token(self) -> str:
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return ""
        jar = SimpleCookie()
        try:
            jar.load(raw_cookie)
            morsel = jar.get(_SESSION_COOKIE_NAME)
            if morsel is not None:
                return morsel.value.strip()
        except Exception:
            pass
        for part in raw_cookie.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == _SESSION_COOKIE_NAME:
                    return v.strip().strip('"')
        return ""

    def _session_cookie_header(self) -> str:
        return f"{_SESSION_COOKIE_NAME}={self.server.auth_token}; HttpOnly; SameSite=Strict; Path=/"

    def _check_session_auth(self) -> bool:
        header_token = (self.headers.get("X-CodeScope-Token") or "").strip()
        if header_token and self._is_valid_token(header_token):
            return True
        cookie_token = self._extract_cookie_token()
        if cookie_token and self._is_valid_token(cookie_token):
            return True
        self._send_json(
            {"ok": False, "error": "Unauthorized: missing or invalid CodeScope session token"},
            status=HTTPStatus.UNAUTHORIZED,
        )
        return False

    def _check_loopback_security(self, *, require_origin_check: bool = False) -> bool:
        expected_port = int(self.server.server_port)
        host_hdr = self.headers.get("Host", "")
        if not _is_loopback_host_header(host_hdr, expected_port=expected_port):
            self._send_json({"ok": False, "error": "Forbidden host"}, status=HTTPStatus.FORBIDDEN)
            return False
        if require_origin_check:
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if fetch_site and fetch_site not in {"same-origin", "none"}:
                self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=HTTPStatus.FORBIDDEN)
                return False
            origin_hdr = (self.headers.get("Origin") or "").strip()
            if origin_hdr:
                if not _is_same_dashboard_origin(origin_hdr, expected_port):
                    self._send_json({"ok": False, "error": "Forbidden origin"}, status=HTTPStatus.FORBIDDEN)
                    return False
            else:
                referer_hdr = (self.headers.get("Referer") or "").strip()
                if referer_hdr and not _is_same_dashboard_origin(referer_hdr, expected_port):
                    self._send_json({"ok": False, "error": "Forbidden referer"}, status=HTTPStatus.FORBIDDEN)
                    return False
            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                self._send_json(
                    {"ok": False, "error": "Content-Type must be application/json"},
                    status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return False
        return True

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(
        self,
        payload: dict[str, Any],
        status: int = HTTPStatus.OK,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_html(self, html_bytes: bytes, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_loopback_security():
            return
        try:
            self._dispatch_get()
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            logger.exception("Unhandled error in GET %s", self.path)
            self._send_json({"ok": False, "error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _dispatch_get(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if route == "/":
            if "token" in qs:
                cand_token = (qs.get("token", [""])[0] or "").strip()
                if self._is_valid_token(cand_token):
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", "/")
                    self.send_header("Set-Cookie", self._session_cookie_header())
                    self.send_header("Cache-Control", "no-store")
                    self._send_security_headers()
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json({"ok": False, "error": "Invalid session token"}, status=HTTPStatus.FORBIDDEN)
                return
            try:
                html_bytes = _STATIC_HTML_PATH.read_bytes()
            except OSError as exc:
                self._send_json({"ok": False, "error": f"Dashboard HTML missing: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_html(html_bytes)
            return

        if route == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "service": "codescope-dashboard",
                    "version": __version__,
                    "data_dir": str(self.server.data_dir),
                    "instance_id": self.server.instance_id,
                    "url": self.server.dashboard_url,
                }
            )
            return

        if route.startswith("/api/"):
            if not self._check_session_auth():
                return

        if route == "/api/state":
            workspace = (qs.get("workspace", [""])[0] or "").strip() or None
            module_id = (qs.get("module", [""])[0] or "").strip() or None
            status_filter = (qs.get("status", [""])[0] or "").strip() or None
            kind_filter = (qs.get("kind", [""])[0] or "").strip() or None
            if any("\x00" in val for val in (workspace, module_id, status_filter, kind_filter) if val):
                raise ValueError("Invalid query parameter: contains null byte")
            try:
                limit = int(qs.get("limit", ["100"])[0])
            except ValueError:
                limit = 100

            telemetry = self.server.telemetry
            summary = telemetry.get_summary(workspace_path=workspace, module_id=module_id)
            requests = telemetry.list_requests(
                workspace_path=workspace,
                module_id=module_id,
                status=status_filter,
                kind=kind_filter,
                limit=limit,
            )
            shard_workspaces, shards_by_ws = self.server.get_shards_payload(workspace)
            all_workspaces = sorted(set(shard_workspaces) | set(telemetry.list_workspaces()))
            _, rg_engine = resolve_rg_binary()
            cfg_live = load_config(data_dir=self.server.data_dir, apply_env=True)
            agy_path = resolve_agy_binary(cfg_live.api.agy_bin)
            keepalive_snap = KeepAliveManager(data_dir=self.server.data_dir).get_snapshot(cfg=cfg_live)

            self._send_json(
                {
                    "ok": True,
                    "server": {
                        "version": __version__,
                        "data_dir": str(self.server.data_dir),
                        "url": self.server.dashboard_url,
                        "rg_engine": rg_engine,
                        "agy_cli": {
                            "available": agy_path is not None,
                            "path": agy_path or "",
                        },
                    },
                    "config": get_masked_config(data_dir=self.server.data_dir, apply_env=True),
                    "summary": summary,
                    "requests": requests,
                    "workspaces": all_workspaces,
                    "shards_by_workspace": shards_by_ws,
                    "keepalive": keepalive_snap,
                }
            )
            return

        self._send_json({"ok": False, "error": f"Not found: {route}"}, status=HTTPStatus.NOT_FOUND)

    def _handle_workspace_init_or_refresh(self, route: str, body: dict[str, Any]) -> None:
        workspace_path = str(body.get("workspace_path") or "").strip()
        if not workspace_path:
            self._send_json({"ok": False, "error": "workspace_path is required"}, status=HTTPStatus.BAD_REQUEST)
            return
        ws_dir = Path(workspace_path).expanduser().resolve()
        force = bool(body.get("force", False))
        already_initialized = load_shard_plan(ws_dir, data_dir=self.server.data_dir) is not None
        if not force and (route == "/api/workspaces/init" or not already_initialized):
            refusal = check_unsafe_init_root(ws_dir)
            if refusal:
                self._send_json({"ok": False, "error": refusal}, status=HTTPStatus.BAD_REQUEST)
                return
        if not ws_dir.is_dir():
            self._send_json({"ok": False, "error": f"Directory not found: {ws_dir}"}, status=HTTPStatus.BAD_REQUEST)
            return

        cfg = load_config(data_dir=self.server.data_dir, workspace_path=ws_dir, apply_env=True)
        plan, scan, _ = ensure_shard_plan(
            ws_dir,
            cfg.sharding,
            data_dir=self.server.data_dir,
            refresh=True,
            ignore_globs=cfg.scanner.ignore_globs,
        )
        summaries_updated = 0
        if bool(body.get("generate_summaries", False)) and is_backend_configured(cfg):
            summaries_updated = asyncio.run(
                generate_module_summaries_async(
                    plan, scan, cfg, telemetry=self.server.telemetry, data_dir=self.server.data_dir
                )
            )
            if summaries_updated:
                save_shard_plan(plan, data_dir=self.server.data_dir)
        snapshot = (
            ensure_baseline_snapshot(ws_dir, plan, scan, data_dir=self.server.data_dir, force_rebuild=False)
            if cfg.context.update_mode == "diff_overlay"
            else None
        )
        sync_repo_index(ws_dir, scan, data_dir=self.server.data_dir, snapshot=snapshot)
        runtime_status = WorkspaceStateStore(data_dir=self.server.data_dir).ensure_default_stopped(ws_dir)
        shard_rows = inspect_workspace_shards(plan, scan, context_cfg=cfg.context, snapshot=snapshot)
        self.server.invalidate_shards_cache()
        self._send_json(
            {
                "ok": True,
                "workspace_path": str(ws_dir),
                "runtime_status": runtime_status,
                "shard_count": len(plan.shards),
                "total_files": len(scan.files),
                "total_tokens": scan.total_tokens,
                "summaries_updated": summaries_updated,
                "shards": shard_rows,
            }
        )

    def _handle_workspace_start(self, body: dict[str, Any]) -> None:
        workspace_path = str(body.get("workspace_path") or "").strip()
        if not workspace_path:
            self._send_json({"ok": False, "error": "workspace_path is required"}, status=HTTPStatus.BAD_REQUEST)
            return
        try:
            res = asyncio.run(
                start_workspace_lifecycle(
                    workspace_path,
                    data_dir=self.server.data_dir,
                    warmup=bool(body.get("warmup", False)),
                    include_tests=bool(body.get("include_tests", False)),
                    force=bool(body.get("force", False)),
                    telemetry=self.server.telemetry,
                )
            )
        except (ValueError, FileNotFoundError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self.server.invalidate_shards_cache()
        self._send_json(
            {
                "ok": True,
                "workspace_path": res.workspace_path,
                "runtime_status": res.runtime_status,
                "auto_initialized": res.auto_initialized,
                "shard_count": res.shard_count,
                "warmed_count": res.warmed_count,
                "failed_count": res.failed_count,
                "failed_modules": res.failed_modules,
                "warmup_skipped_reason": res.warmup_skipped_reason,
                "warm_workers": res.warm_workers,
            }
        )

    def _handle_workspace_stop(self, body: dict[str, Any]) -> None:
        all_ws = bool(body.get("all_workspaces", False))
        workspace_path = str(body.get("workspace_path") or "").strip() or None
        try:
            res = asyncio.run(
                stop_workspace_lifecycle(
                    workspace_path,
                    all_workspaces=all_ws,
                    data_dir=self.server.data_dir,
                )
            )
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self.server.invalidate_shards_cache()
        payload: dict[str, Any] = {
            "ok": True,
            "runtime_status": res.runtime_status,
            "stopped_workspaces": res.stopped_workspaces,
            "closed_workers": res.closed_workers,
            "ignored_untracked": res.ignored_untracked,
        }
        if not all_ws and workspace_path:
            payload["workspace_path"] = (
                res.stopped_workspaces[0] if res.stopped_workspaces else str(Path(workspace_path).expanduser().resolve())
            )
        self._send_json(payload)

    def _handle_workspace_remove(self, body: dict[str, Any]) -> None:
        workspace_path = str(body.get("workspace_path") or "").strip()
        if not workspace_path:
            self._send_json({"ok": False, "error": "workspace_path is required"}, status=HTTPStatus.BAD_REQUEST)
            return
        WorkspaceStateStore(data_dir=self.server.data_dir).delete(workspace_path)
        asyncio.run(get_default_agy_pool().close_workspace_workers(workspace_path, data_dir=self.server.data_dir))
        removed_keepalive = KeepAliveManager(data_dir=self.server.data_dir).remove_workspace(workspace_path)
        removed_agy_sessions = 0
        removed_anchor_ids: list[str] = []
        if (self.server.data_dir / "agy_sessions.db").is_file():
            sess_store = AgySessionStore(data_dir=self.server.data_dir)
            removed_anchor_ids = sess_store.list_workspace_conversation_ids(workspace_path, mode="acp_fork")
            removed_agy_sessions = sess_store.delete_workspace(workspace_path)
        if removed_anchor_ids:
            try:
                cfg_rm = load_config(data_dir=self.server.data_dir, apply_env=True)
                agy_bin = resolve_agy_binary(cfg_rm.api.agy_bin)
                if cfg_rm.api.agy_cleanup_forks and agy_bin:
                    get_default_agy_pool().enqueue_cleanup(
                        agy_bin, removed_anchor_ids, data_dir=self.server.data_dir
                    )
            except Exception as exc:
                logger.debug("Failed to enqueue ACP anchor cleanup on workspace remove: %s", exc)
        removed_state = False
        state_path = get_shards_state_path(workspace_path, data_dir=self.server.data_dir)
        if state_path.parent.is_dir():
            shutil.rmtree(state_path.parent, ignore_errors=True)
            removed_state = True
        cleared_logs = 0
        if bool(body.get("clear_telemetry", False)):
            cleared_logs = self.server.telemetry.clear(workspace_path=workspace_path)
        self.server.invalidate_shards_cache()
        self._send_json(
            {
                "ok": True,
                "workspace_path": workspace_path,
                "removed_state": removed_state,
                "removed_keepalive": removed_keepalive,
                "removed_agy_sessions": removed_agy_sessions,
                "cleared_logs": cleared_logs,
            }
        )

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_loopback_security(require_origin_check=True):
            return

        try:
            parsed = urllib.parse.urlparse(self.path)
        except ValueError as exc:
            self._send_json({"ok": False, "error": f"Invalid request path: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return
        route = parsed.path.rstrip("/") or "/"

        if route.startswith("/api/") and route != "/api/auth":
            if not self._check_session_auth():
                return

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            self._dispatch_post(route, body)
        except Exception as exc:
            logger.exception("Unhandled error in POST %s", route)
            self._send_json({"ok": False, "error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _dispatch_post(self, route: str, body: dict[str, Any]) -> None:

        if route == "/api/auth":
            token = str(body.get("token") or "").strip()
            if self._is_valid_token(token):
                self._send_json(
                    {"ok": True},
                    status=HTTPStatus.OK,
                    extra_headers={"Set-Cookie": self._session_cookie_header()},
                )
            else:
                self._send_json(
                    {"ok": False, "error": "Invalid session token"},
                    status=HTTPStatus.UNAUTHORIZED,
                )
            return

        if route == "/api/config":
            try:
                save_config(body, data_dir=self.server.data_dir)
                self.server.invalidate_shards_cache()
                masked = get_masked_config(data_dir=self.server.data_dir, apply_env=False)
                self._send_json({"ok": True, "config": masked})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if route == "/api/ping":
            cfg = load_config(data_dir=self.server.data_dir, apply_env=True)
            orig_origin = url_origin(cfg.api.base_url)
            orig_masked = mask_api_key(cfg.api.api_key)
            api_override = body.get("api") if isinstance(body.get("api"), dict) else body
            new_key_supplied = False
            if isinstance(api_override, dict):
                if api_override.get("provider"):
                    cand_prov = str(api_override["provider"]).strip().lower()
                    if cand_prov in {"openai", "agy_cli"}:
                        cfg.api.provider = cand_prov
                if "agy_bin" in api_override:
                    submitted_bin = str(api_override.get("agy_bin") or "").strip()
                    if submitted_bin and submitted_bin != cfg.api.agy_bin:
                        self._send_json(
                            {
                                "ok": False,
                                "status_code": 0,
                                "latency_ms": 0.0,
                                "model": cfg.api.model,
                                "reply": "",
                                "error": "agy_bin changed; please save the validated path in Settings before testing.",
                            },
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                if "agy_agent" in api_override and str(api_override.get("agy_agent") or "").strip():
                    try:
                        cfg.api.agy_agent = validate_agy_identifier(
                            api_override["agy_agent"], field_name="agy_agent", allow_empty=False
                        )
                    except ValueError as exc:
                        self._send_json(
                            {"ok": False, "status_code": 0, "latency_ms": 0.0, "model": cfg.api.model, "reply": "", "error": str(exc)},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                if api_override.get("model"):
                    submitted_model = str(api_override["model"]).strip()
                    if cfg.api.provider == "agy_cli":
                        try:
                            submitted_model = validate_agy_identifier(
                                submitted_model, field_name="model", allow_empty=False
                            )
                        except ValueError as exc:
                            self._send_json(
                                {"ok": False, "status_code": 0, "latency_ms": 0.0, "model": cfg.api.model, "reply": "", "error": str(exc)},
                                status=HTTPStatus.BAD_REQUEST,
                            )
                            return
                    cfg.api.model = submitted_model
                if cfg.api.provider == "openai":
                    if api_override.get("base_url"):
                        try:
                            cfg.api.base_url = validate_http_url(api_override["base_url"])
                        except ValueError as exc:
                            self._send_json(
                                {"ok": False, "status_code": 0, "latency_ms": 0.0, "model": cfg.api.model, "reply": "", "error": str(exc)},
                                status=HTTPStatus.BAD_REQUEST,
                            )
                            return
                    submitted_key = str(api_override.get("api_key") or "").strip()
                    if (
                        submitted_key
                        and submitted_key != orig_masked
                        and "..." not in submitted_key
                        and "***" not in submitted_key
                    ):
                        cfg.api.api_key = submitted_key
                        new_key_supplied = True
                if api_override.get("timeout_seconds"):
                    try:
                        cfg.api.timeout_seconds = max(5.0, float(api_override["timeout_seconds"]))
                    except (TypeError, ValueError):
                        pass
            if (
                cfg.api.provider == "openai"
                and not new_key_supplied
                and cfg.api.api_key
                and url_origin(cfg.api.base_url) != orig_origin
            ):
                self._send_json(
                    {
                        "ok": False,
                        "status_code": 0,
                        "latency_ms": 0.0,
                        "model": cfg.api.model,
                        "reply": "",
                        "error": "Base URL host changed; please enter an API key for the new endpoint instead of sending the saved key to another host.",
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            result = asyncio.run(ping_api_async(cfg, telemetry=self.server.telemetry, data_dir=self.server.data_dir))
            self._send_json(result, status=HTTPStatus.OK)
            return

        if route == "/api/models":
            cfg = load_config(data_dir=self.server.data_dir, apply_env=True)
            orig_origin = url_origin(cfg.api.base_url)
            orig_masked = mask_api_key(cfg.api.api_key)
            api_override = body.get("api") if isinstance(body.get("api"), dict) else body
            new_key_supplied = False
            if isinstance(api_override, dict):
                if api_override.get("provider"):
                    cand_prov = str(api_override["provider"]).strip().lower()
                    if cand_prov in {"openai", "agy_cli"}:
                        cfg.api.provider = cand_prov
                if "agy_bin" in api_override:
                    submitted_bin = str(api_override.get("agy_bin") or "").strip()
                    if submitted_bin and submitted_bin != cfg.api.agy_bin:
                        self._send_json(
                            {
                                "ok": False,
                                "status_code": 0,
                                "latency_ms": 0.0,
                                "models": [],
                                "error": "agy_bin changed; please save the validated path in Settings before fetching models.",
                            },
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                if cfg.api.provider == "openai":
                    if api_override.get("base_url"):
                        try:
                            cfg.api.base_url = validate_http_url(api_override["base_url"])
                        except ValueError as exc:
                            self._send_json(
                                {"ok": False, "status_code": 0, "latency_ms": 0.0, "models": [], "error": str(exc)},
                                status=HTTPStatus.BAD_REQUEST,
                            )
                            return
                    submitted_key = str(api_override.get("api_key") or "").strip()
                    if (
                        submitted_key
                        and submitted_key != orig_masked
                        and "..." not in submitted_key
                        and "***" not in submitted_key
                    ):
                        cfg.api.api_key = submitted_key
                        new_key_supplied = True
            if (
                cfg.api.provider == "openai"
                and not new_key_supplied
                and cfg.api.api_key
                and url_origin(cfg.api.base_url) != orig_origin
            ):
                self._send_json(
                    {
                        "ok": False,
                        "status_code": 0,
                        "latency_ms": 0.0,
                        "models": [],
                        "error": "Base URL host changed; please enter an API key for the new endpoint instead of sending the saved key to another host.",
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            result = asyncio.run(list_models_async(cfg))
            self._send_json(result, status=HTTPStatus.OK)
            return

        if route in ("/api/shards/refresh", "/api/workspaces/init"):
            self._handle_workspace_init_or_refresh(route, body)
            return

        if route == "/api/workspaces/start":
            self._handle_workspace_start(body)
            return

        if route == "/api/workspaces/stop":
            self._handle_workspace_stop(body)
            return

        if route == "/api/workspaces/remove":
            self._handle_workspace_remove(body)
            return

        if route == "/api/ask":
            workspace_path = str(body.get("workspace_path") or "").strip()
            module_id = str(body.get("module_id") or "").strip()
            question = str(body.get("question") or "").strip()
            enable_rg = bool(body.get("enable_rg", True))
            if not workspace_path or not module_id or not question:
                self._send_json(
                    {"ok": False, "error": "workspace_path, module_id, and question are required"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            ws_dir = Path(workspace_path).expanduser().resolve()
            if not ws_dir.is_dir():
                self._send_json({"ok": False, "error": f"Directory not found: {ws_dir}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not WorkspaceStateStore(data_dir=self.server.data_dir).is_running(ws_dir):
                self._send_json(
                    {
                        "ok": False,
                        "error": f"当前工作区专家已停止（stopped），请先点击「启动专家」或调用 start_workspace 后再试问。",
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            cfg = load_config(data_dir=self.server.data_dir, workspace_path=ws_dir, apply_env=True)
            plan, scan, _ = ensure_shard_plan(
                ws_dir,
                cfg.sharding,
                data_dir=self.server.data_dir,
                refresh=False,
                ignore_globs=cfg.scanner.ignore_globs,
            )
            plan, snapshot, _, rebase_reason = prepare_workspace_context(
                ws_dir,
                plan,
                scan,
                cfg,
                data_dir=self.server.data_dir,
                module_ids=[module_id],
                allow_auto_rebase=True,
            )
            dirty = None if snapshot is not None else get_git_dirty_files(ws_dir)
            try:
                ans = asyncio.run(
                    ask_module_async(
                        plan=plan,
                        scan=scan,
                        module_id=module_id,
                        question=question,
                        config=cfg,
                        telemetry=self.server.telemetry,
                        enable_rg=enable_rg,
                        dashboard_url=self.server.dashboard_url,
                        dirty_files=dirty,
                        snapshot=snapshot,
                        auto_rebase_reason=rebase_reason,
                        data_dir=self.server.data_dir,
                        keep_warm=True,
                    )
                )
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if rebase_reason:
                self.server.invalidate_shards_cache()
            if ans.ok:
                try:
                    KeepAliveManager(data_dir=self.server.data_dir).record_real_activity(
                        ws_dir, module_id, cfg, hit_rate=ans.cache_hit_rate
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to record keep-alive activity for %s/%s: %s",
                        ws_dir,
                        module_id,
                        exc,
                    )
            self._send_json(
                {
                    "ok": ans.ok,
                    "module_id": ans.module_id,
                    "model": cfg.api.model,
                    "text": ans.text,
                    "error": ans.error_message,
                    "stats": {
                        "prompt_tokens": ans.prompt_tokens,
                        "cached_tokens": ans.cached_tokens,
                        "completion_tokens": ans.completion_tokens,
                        "cache_hit_rate": ans.cache_hit_rate,
                        "assemble_ms": round(ans.assemble_ms, 1),
                        "llm_ms": round(ans.llm_ms, 1),
                        "rg_ms": round(ans.rg_ms, 1),
                        "total_ms": round(ans.total_ms, 1),
                        "tool_rounds": ans.tool_rounds,
                        "estimated_cost": ans.estimated_cost,
                        "saved_cost": ans.saved_cost,
                        "currency": ans.currency,
                    },
                }
            )
            return

        if route == "/api/grep":
            workspace_path = str(body.get("workspace_path") or "").strip()
            pattern = str(body.get("pattern") or "").strip()
            if not workspace_path or not pattern:
                self._send_json(
                    {"ok": False, "error": "workspace_path and pattern are required"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                ws_dir = Path(workspace_path).expanduser().resolve()
            except (ValueError, OSError) as exc:
                self._send_json({"ok": False, "error": f"Invalid workspace_path: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not ws_dir.is_dir():
                self._send_json({"ok": False, "error": f"Directory not found: {ws_dir}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if load_shard_plan(ws_dir, data_dir=self.server.data_dir) is None:
                self._send_json(
                    {
                        "ok": False,
                        "error": f"Workspace is not initialized in CodeScope: {ws_dir}. Initialize it first before using /api/grep.",
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            path_glob = str(body.get("path_glob") or "").strip() or None
            case_sensitive = bool(body.get("case_sensitive", True))
            try:
                max_results = max(1, min(int(body.get("max_results", 100)), 500))
            except (TypeError, ValueError):
                max_results = 100
            cfg = load_config(data_dir=self.server.data_dir, workspace_path=ws_dir, apply_env=True)
            try:
                res = run_grep_search(
                    ws_dir,
                    pattern,
                    path_glob=path_glob,
                    case_sensitive=case_sensitive,
                    max_results=max_results,
                    ignore_globs=cfg.scanner.ignore_globs,
                )
            except (ValueError, FileNotFoundError, TimeoutError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.server.telemetry.record(
                RequestTelemetry(
                    workspace_path=str(ws_dir),
                    module_id="_grep",
                    model=res.engine,
                    question_preview=f"[grep] {pattern}" + (f" ({path_glob})" if path_glob else ""),
                    status="ok",
                    kind="grep",
                    rg_ms=res.elapsed_ms,
                    total_ms=res.elapsed_ms,
                    currency=cfg.pricing.currency,
                )
            )
            self._send_json(
                {
                    "ok": True,
                    "engine": res.engine,
                    "elapsed_ms": round(res.elapsed_ms, 2),
                    "truncated": res.truncated,
                    "total_matches": len(res.matches),
                    "matches": [
                        {"path": m.rel_path, "line": m.line, "text": m.text}
                        for m in res.matches
                    ],
                }
            )
            return

        if route == "/api/keepalive/reset":
            provider_key = str(body.get("provider_key") or "").strip() or None
            cfg = load_config(data_dir=self.server.data_dir, apply_env=True)
            ka = KeepAliveManager(data_dir=self.server.data_dir)
            ka.reset_provider(provider_key=provider_key, cfg=cfg)
            self._send_json({"ok": True, "keepalive": ka.get_snapshot(cfg=cfg)})
            return

        if route == "/api/keepalive/tick":
            cfg = load_config(data_dir=self.server.data_dir, apply_env=True)
            ka = KeepAliveManager(data_dir=self.server.data_dir)
            tick_res = asyncio.run(ka.run_tick_async(cfg=cfg))
            self._send_json({"ok": True, "tick": tick_res, "keepalive": ka.get_snapshot(cfg=cfg)})
            return

        if route == "/api/telemetry/clear":
            workspace_path = str(body.get("workspace_path") or "").strip() or None
            deleted = self.server.telemetry.clear(workspace_path=workspace_path)
            self._send_json({"ok": True, "deleted": deleted})
            return

        self._send_json({"ok": False, "error": f"Not found: {route}"}, status=HTTPStatus.NOT_FOUND)


class DashboardServerManager:
    """Manages lifecycle, multi-process port reuse, and fallback binding for the web dashboard."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = get_data_dir(data_dir)
        self._lock = threading.Lock()
        self._server: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._keepalive: KeepAliveManager | None = None
        self._url: str | None = None
        self._auth_token: str | None = None
        self._instance_id: str | None = None
        self._stop_callbacks: list[Callable[[], None]] = []

    def register_stop_callback(self, callback: Callable[[], None]) -> None:
        """Register an auxiliary stop callback (e.g. server-owned keepalive) invoked on stop()."""
        with self._lock:
            self._stop_callbacks.append(callback)

    @property
    def url(self) -> str | None:
        return self._url

    @property
    def auth_token(self) -> str | None:
        return self._auth_token

    @property
    def access_url(self) -> str | None:
        if self._url and self._auth_token:
            return f"{self._url}/?token={self._auth_token}"
        return self._url

    def _url_file(self) -> Path:
        return self.data_dir / "dashboard_url.txt"

    def _write_url_file(self, url: str) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._url_file().write_text(url + "\n", encoding="utf-8")

    def _is_matching_instance(
        self,
        health: dict[str, Any] | None,
        *,
        expected_instance_id: str = "",
    ) -> bool:
        if not health or not expected_instance_id:
            return False
        remote_instance_id = str(health.get("instance_id") or "").strip()
        if not remote_instance_id or not hmac.compare_digest(remote_instance_id, expected_instance_id):
            return False
        remote_dir = health.get("data_dir")
        if not remote_dir:
            return False
        return _norm_path(str(remote_dir)) == _norm_path(self.data_dir)

    def _resolve_bind_target(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> tuple[str, int]:
        cfg: CodeScopeConfig = load_config(data_dir=self.data_dir, apply_env=True)
        bind_host = (host or cfg.dashboard.host or "127.0.0.1").strip()
        if bind_host.startswith("[") and bind_host.endswith("]"):
            bind_host = bind_host[1:-1]
        if bind_host not in _LOOPBACK_HOSTNAMES:
            bind_host = "127.0.0.1"
        preferred_port = int(port if port is not None else cfg.dashboard.port)
        return bind_host, preferred_port

    def _probe_existing_locked(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> str | None:
        if self._server is not None and self._url is not None:
            return self._url

        bind_host, preferred_port = self._resolve_bind_target(host=host, port=port)
        local_session = _read_session_file(self.data_dir)
        existing_token = str(local_session.get("auth_token") or "").strip()
        existing_instance_id = str(local_session.get("instance_id") or "").strip()
        existing_session_url = str(local_session.get("url") or "").strip()

        if existing_instance_id and existing_token:
            probe_candidates: list[str] = []
            if preferred_port > 0:
                probe_candidates.append(_format_http_url(bind_host, preferred_port))
            if existing_session_url:
                canon_sess = _canonicalize_loopback_url(existing_session_url)
                if canon_sess and canon_sess not in probe_candidates:
                    probe_candidates.append(canon_sess)
            url_file = self._url_file()
            if url_file.is_file():
                saved_url = url_file.read_text(encoding="utf-8").strip()
                canon_saved = _canonicalize_loopback_url(saved_url)
                if canon_saved and canon_saved not in probe_candidates:
                    probe_candidates.append(canon_saved)

            for cand_url in probe_candidates:
                if self._is_matching_instance(
                    probe_dashboard_health(cand_url),
                    expected_instance_id=existing_instance_id,
                ):
                    self._url = cand_url
                    self._auth_token = existing_token
                    self._instance_id = existing_instance_id
                    return cand_url

        if self._server is None:
            self._url = None
            self._auth_token = None
            self._instance_id = None
        return None

    def probe_existing(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> str | None:
        """Read-only probe for an existing live dashboard instance without starting one."""
        with self._lock:
            return self._probe_existing_locked(host=host, port=port)

    def ensure_running(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        daemon: bool = True,
        start_keepalive: bool = True,
    ) -> tuple[str, bool]:
        """Ensure dashboard is reachable. Returns (url, reused_existing)."""
        with self._lock:
            if self._server is not None and self._url is not None:
                return self._url, True

            bind_host, preferred_port = self._resolve_bind_target(host=host, port=port)

            # 1-2. Probe existing CodeScope instance ONLY when local dashboard_session.json has a live instance_id
            existing_url = self._probe_existing_locked(host=bind_host, port=preferred_port)
            if existing_url is not None:
                self._write_url_file(existing_url)
                return existing_url, True

            local_session = _read_session_file(self.data_dir)
            existing_token = str(local_session.get("auth_token") or "").strip()

            # 3. Bind preferred port or fall back to next available loopback port
            auth_token = existing_token if len(existing_token) >= 32 else secrets.token_urlsafe(32)
            instance_id = secrets.token_hex(16)
            server: _LoopbackHTTPServer | None = None
            last_exc: Exception | None = None
            candidate_ports = (
                [0]
                if preferred_port <= 0
                else (list(range(preferred_port, min(preferred_port + 50, 65535))) + [0])
            )
            for cand_port in candidate_ports:
                try:
                    server = _LoopbackHTTPServer(
                        (bind_host, cand_port),
                        DashboardRequestHandler,
                        self.data_dir,
                        auth_token=auth_token,
                        instance_id=instance_id,
                    )
                    break
                except OSError as exc:
                    last_exc = exc
                    continue

            if server is None:
                raise RuntimeError(f"Failed to bind CodeScope dashboard on {bind_host}: {last_exc}")

            self._server = server
            self._url = server.dashboard_url
            self._auth_token = auth_token
            self._instance_id = instance_id
            self._write_url_file(self._url)
            _write_session_file(
                self.data_dir,
                {
                    "auth_token": auth_token,
                    "instance_id": instance_id,
                    "url": self._url,
                    "pid": os.getpid(),
                },
            )

            self._thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="codescope-dashboard",
                daemon=daemon,
            )
            self._thread.start()
            if start_keepalive:
                self._keepalive = KeepAliveManager(data_dir=self.data_dir)
                self._keepalive.start_background(poll_interval_seconds=30.0)
            return self._url, False

    def stop(self) -> None:
        with self._lock:
            callbacks = list(self._stop_callbacks)
            if self._keepalive is not None:
                try:
                    self._keepalive.stop()
                finally:
                    self._keepalive = None
            if self._server is not None:
                stopped_instance_id = self._instance_id or ""
                try:
                    self._server.shutdown()
                    self._server.server_close()
                finally:
                    self._server = None
                    self._thread = None
                    self._url = None
                    self._instance_id = None
                    self._auth_token = None
                if stopped_instance_id:
                    try:
                        current_session = _read_session_file(self.data_dir)
                        if str(current_session.get("instance_id") or "") == stopped_instance_id:
                            current_session["instance_id"] = ""
                            _write_session_file(self.data_dir, current_session)
                    except Exception:
                        pass
        for cb in callbacks:
            try:
                cb()
            except Exception as exc:
                logger.debug("Dashboard auxiliary stop callback error: %s", exc)


@contextlib.contextmanager
def _graceful_dashboard_signals(stop_event: threading.Event) -> Iterator[None]:
    """Register main-thread SIGTERM / Windows SIGBREAK handlers to exit the dashboard cleanly."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous: list[tuple[int, Any]] = []
    sig_nums: list[int] = []
    for name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            sig_nums.append(int(sig))

    def _handle_terminate(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in sig_nums:
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, _handle_terminate)
            previous.append((sig, prev))
        except (OSError, ValueError, RuntimeError):
            continue
    try:
        yield
    finally:
        for sig, prev in previous:
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError, RuntimeError):
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CodeScope standalone web dashboard server")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to CodeScope persistent data directory")
    parser.add_argument("--host", type=str, default=None, help="Loopback bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Preferred port (default from config.json)")
    parser.add_argument("--open", dest="open_browser", action="store_true", help="Open dashboard URL in default browser")
    args = parser.parse_args(argv)

    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[codescope-dashboard] %(message)s")

    stop_requested = threading.Event()
    with _graceful_dashboard_signals(stop_requested):
        manager = DashboardServerManager(data_dir=args.data_dir)
        url, reused = manager.ensure_running(host=args.host, port=args.port, daemon=False)
        open_url = manager.access_url or url

        if args.open_browser:
            try:
                webbrowser.open(open_url)
            except Exception as exc:
                sys.stderr.write(f"[codescope-dashboard] Failed to open browser: {exc}\n")

        if reused:
            sys.stderr.write(f"[codescope-dashboard] Reusing active dashboard at {open_url}\n")
            return 0

        sys.stderr.write(
            f"[codescope-dashboard] Running at {open_url} (data_dir={manager.data_dir}). Press Ctrl+C to stop.\n"
        )
        sys.stderr.flush()
        try:
            while not stop_requested.is_set() and manager._thread is not None and manager._thread.is_alive():
                if stop_requested.wait(timeout=0.5):
                    break
        except KeyboardInterrupt:
            sys.stderr.write("\n[codescope-dashboard] Shutting down...\n")
        finally:
            get_default_agy_pool().kill_all_sync()
            manager.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
