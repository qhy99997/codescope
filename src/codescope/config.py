"""Configuration loading, hot-reload, masking, and safe persistence for CodeScope."""

from __future__ import annotations

import copy
import json
import os
import re
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from codescope import get_data_dir, get_plugin_root
from codescope.fs_atomic import atomic_write_text, read_text_with_retry, repo_file_lock

_WORKSPACE_OVERRIDE_SECTIONS: frozenset[str] = frozenset({"sharding", "expert", "scanner", "context"})
_ALLOWED_API_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_DEFAULT_API_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_OPENAI_MODEL = "deepseek-chat"
_DEFAULT_AGY_MODEL = "gemini-helium-medium"
_VALID_API_PROVIDERS: frozenset[str] = frozenset({"openai", "agy_cli"})
_DEFAULT_AGY_AGENT = "codescope-expert"
_VALID_AGY_SESSION_MODES: frozenset[str] = frozenset({"acp_fork", "stream_json"})
_DEFAULT_AGY_SESSION_MODE = "acp_fork"
_AGY_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,127}$")
_ALLOWED_AGY_BASENAMES: frozenset[str] = frozenset({"agy", "agy.exe"})
_FORBIDDEN_AGY_EXTS: frozenset[str] = frozenset({".cmd", ".bat", ".ps1", ".vbs", ".js", ".jse", ".msc", ".hta", ".sh"})
_VALID_UPDATE_MODES: frozenset[str] = frozenset({"diff_overlay", "cold_hot"})
_VALID_DIFF_CONTEXT_MODES: frozenset[str] = frozenset({"function", "unified"})

DEFAULT_CONFIG_DICT: dict[str, Any] = {
    "api": {
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "api_key": "",
        "model": "deepseek-chat",
        "agy_bin": "",
        "agy_agent": "codescope-expert",
        "agy_session_mode": "acp_fork",
        "agy_cleanup_forks": True,
        "agy_max_session_turns": 12,
        "agy_idle_close_seconds": 2400,
        "timeout_seconds": 180,
        "temperature": 0.1,
        "max_output_tokens": 0,
        "max_retries": 2,
        "retry_base_seconds": 5.0,
    },
    "sharding": {
        "target_tokens": 180000,
        "max_tokens": 260000,
        "shared_base_max_tokens": 20000,
        "separate_tests": True,
        "max_concurrency": 4,
    },
    "expert": {
        "enable_internal_rg": True,
        "max_tool_rounds": 2,
    },
    "context": {
        "update_mode": "diff_overlay",
        "diff_context_mode": "function",
        "diff_unified_lines": 5,
        "diff_max_function_lines": 300,
        "auto_rebase_enabled": True,
        "auto_rebase_max_tokens": 20000,
        "auto_rebase_max_ratio": 0.15,
    },
    "scanner": {
        "ignore_globs": [],
    },
    "pricing": {
        "currency": "¥",
        "input_per_1m": 2.0,
        "cached_input_per_1m": 0.2,
        "output_per_1m": 3.0,
    },
    "dashboard": {
        "enabled": True,
        "host": "127.0.0.1",
        "port": 18765,
    },
    "keepalive": {
        "enabled": True,
        "initial_minutes": 30,
        "step_up_minutes": 10,
        "step_down_minutes": 5,
        "min_minutes": 5,
        "max_minutes": 120,
        "hit_threshold": 0.8,
        "max_refreshes_per_expert": 3,
        "expert_idle_sleep_minutes": 120,
        "global_idle_sleep_minutes": 120,
    },
}

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass
class ApiConfig:
    provider: str = "openai"  # openai | agy_cli
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    agy_bin: str = ""
    agy_agent: str = "codescope-expert"
    agy_session_mode: str = "acp_fork"  # acp_fork | stream_json
    agy_cleanup_forks: bool = True
    agy_max_session_turns: int = 12
    agy_idle_close_seconds: int = 2400
    timeout_seconds: float = 180.0
    temperature: float = 0.1
    max_output_tokens: int = 0
    max_retries: int = 2
    retry_base_seconds: float = 5.0


@dataclass
class ShardingConfig:
    target_tokens: int = 180000
    max_tokens: int = 260000
    shared_base_max_tokens: int = 20000
    separate_tests: bool = True
    max_concurrency: int = 4


@dataclass
class ExpertConfig:
    enable_internal_rg: bool = True
    max_tool_rounds: int = 2


@dataclass
class ContextConfig:
    update_mode: str = "diff_overlay"  # diff_overlay | cold_hot
    diff_context_mode: str = "function"  # function (-W) | unified (-U N)
    diff_unified_lines: int = 5
    diff_max_function_lines: int = 300
    auto_rebase_enabled: bool = True
    auto_rebase_max_tokens: int = 20000
    auto_rebase_max_ratio: float = 0.15


@dataclass
class ScannerConfig:
    ignore_globs: list[str] = field(default_factory=list)


@dataclass
class PricingConfig:
    currency: str = "¥"
    input_per_1m: float = 2.0
    cached_input_per_1m: float = 0.2
    output_per_1m: float = 3.0


@dataclass
class DashboardConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 18765


@dataclass
class KeepAliveConfig:
    enabled: bool = True
    initial_minutes: int = 30
    step_up_minutes: int = 10
    step_down_minutes: int = 5
    min_minutes: int = 5
    max_minutes: int = 120
    hit_threshold: float = 0.8
    max_refreshes_per_expert: int = 3
    expert_idle_sleep_minutes: int = 120
    global_idle_sleep_minutes: int = 120


@dataclass
class CodeScopeConfig:
    api: ApiConfig = field(default_factory=ApiConfig)
    sharding: ShardingConfig = field(default_factory=ShardingConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    scanner: ScannerConfig = field(default_factory=ScannerConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    keepalive: KeepAliveConfig = field(default_factory=KeepAliveConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


def _coerce_int(value: Any, default: int, min_val: int, max_val: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


def _coerce_float(value: Any, default: float, min_val: float, max_val: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


def sanitize_ignore_globs(value: Any, *, max_items: int = 200, max_len: int = 256) -> list[str]:
    """Validate and deduplicate relative gitignore-style glob patterns (additive ignore-only)."""
    if not isinstance(value, (list, tuple)):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        pat = item.strip().replace("\\", "/")
        if not pat or len(pat) > max_len:
            continue
        if pat.startswith(("#", "!", "/")):
            continue
        if len(pat) >= 2 and pat[1] == ":" and pat[0].isalpha():
            continue
        if any(seg == ".." for seg in pat.split("/")):
            continue
        if pat not in seen:
            seen.add(pat)
            cleaned.append(pat)
            if len(cleaned) >= max_items:
                break
    return cleaned


def validate_agy_identifier(raw: Any, *, field_name: str, allow_empty: bool = False) -> str:
    """Validate an agy CLI identifier (model, agent, conversation_id) against flag/shell injection."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} must not be empty.")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in cleaned):
        raise ValueError(f"{field_name} contains invalid control characters.")
    if not _AGY_IDENT_RE.match(cleaned):
        raise ValueError(
            f"Invalid {field_name} {cleaned!r}: must start with alphanumeric and contain only [A-Za-z0-9._:@/-]."
        )
    return cleaned


def validate_agy_bin_path(raw: Any) -> str:
    """Validate optional custom `agy_bin` path (reject UNC/network/device paths, scripts, and non-agy binaries)."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    if any(ord(ch) < 32 or ch == "\x7f" for ch in cleaned):
        raise ValueError("api.agy_bin contains invalid control characters.")
    norm_slashes = cleaned.replace("/", "\\")
    if norm_slashes.startswith("\\\\"):
        raise ValueError("api.agy_bin must be a local path; UNC/network or device paths are not allowed.")
    p = Path(cleaned)
    if p.suffix.lower() in _FORBIDDEN_AGY_EXTS:
        raise ValueError("api.agy_bin must point to a native agy executable, not a script wrapper.")
    if p.name.lower() not in _ALLOWED_AGY_BASENAMES:
        raise ValueError("api.agy_bin executable filename must be 'agy' or 'agy.exe'.")
    return cleaned


def validate_http_url(raw_url: Any) -> str:
    """Validate and normalize an HTTP(S) API base URL, raising ValueError if invalid."""
    cleaned = str(raw_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("API base_url must not be empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("API base_url must not contain whitespace or control characters.")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_API_SCHEMES or not parsed.hostname:
        raise ValueError("API base_url must be a valid http:// or https:// URL with a hostname.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"API base_url has an invalid port: {exc}") from exc
    return cleaned


def url_origin(raw_url: str) -> tuple[str, str, int] | None:
    """Return normalized (scheme, hostname, effective_port) for an HTTP(S) URL, or None."""
    try:
        cleaned = validate_http_url(raw_url)
    except ValueError:
        return None
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def normalize_config_dict(raw: dict[str, Any]) -> CodeScopeConfig:
    merged = _deep_merge(DEFAULT_CONFIG_DICT, raw if isinstance(raw, dict) else {})

    api_raw = merged.get("api", {})
    sharding_raw = merged.get("sharding", {})
    expert_raw = merged.get("expert", {})
    context_raw = merged.get("context", {})
    scanner_raw = merged.get("scanner", {})
    pricing_raw = merged.get("pricing", {})
    dashboard_raw = merged.get("dashboard", {})
    keepalive_raw = merged.get("keepalive", {})

    update_mode = str(context_raw.get("update_mode", "diff_overlay")).strip().lower()
    if update_mode not in _VALID_UPDATE_MODES:
        update_mode = "diff_overlay"
    diff_context_mode = str(context_raw.get("diff_context_mode", "function")).strip().lower()
    if diff_context_mode not in _VALID_DIFF_CONTEXT_MODES:
        diff_context_mode = "function"

    ka_min = _coerce_int(keepalive_raw.get("min_minutes"), 5, 1, 60)
    ka_max = _coerce_int(keepalive_raw.get("max_minutes"), 120, max(10, ka_min), 360)
    ka_init = _coerce_int(keepalive_raw.get("initial_minutes"), 30, ka_min, ka_max)

    target_tokens = _coerce_int(sharding_raw.get("target_tokens"), 180000, 1000, 2_000_000)
    max_tokens = _coerce_int(sharding_raw.get("max_tokens"), 260000, target_tokens, 2_500_000)
    shared_base_max = _coerce_int(sharding_raw.get("shared_base_max_tokens"), 20000, 0, max_tokens // 2)

    host = str(dashboard_raw.get("host", "127.0.0.1")).strip() or "127.0.0.1"
    if host not in _LOOPBACK_HOSTS:
        host = "127.0.0.1"

    provider = str(api_raw.get("provider", "openai")).strip().lower()
    if provider not in _VALID_API_PROVIDERS:
        provider = "openai"
    try:
        agy_bin = validate_agy_bin_path(api_raw.get("agy_bin", ""))
    except ValueError:
        agy_bin = ""
    try:
        agy_agent = validate_agy_identifier(
            api_raw.get("agy_agent", _DEFAULT_AGY_AGENT) or _DEFAULT_AGY_AGENT,
            field_name="agy_agent",
            allow_empty=False,
        )
    except ValueError:
        agy_agent = _DEFAULT_AGY_AGENT

    agy_session_mode = str(api_raw.get("agy_session_mode", _DEFAULT_AGY_SESSION_MODE)).strip().lower()
    if agy_session_mode not in _VALID_AGY_SESSION_MODES:
        agy_session_mode = _DEFAULT_AGY_SESSION_MODE
    agy_cleanup_forks = _coerce_bool(api_raw.get("agy_cleanup_forks"), True)

    try:
        base_url = validate_http_url(api_raw.get("base_url", _DEFAULT_API_BASE_URL))
    except ValueError:
        base_url = _DEFAULT_API_BASE_URL

    default_model = _DEFAULT_AGY_MODEL if provider == "agy_cli" else _DEFAULT_OPENAI_MODEL
    model_val = str(api_raw.get("model", default_model)).strip() or default_model
    if provider == "agy_cli":
        try:
            model_val = validate_agy_identifier(model_val, field_name="model", allow_empty=False)
        except ValueError:
            model_val = _DEFAULT_AGY_MODEL

    return CodeScopeConfig(
        api=ApiConfig(
            provider=provider,
            base_url=base_url,
            api_key=str(api_raw.get("api_key", "")).strip(),
            model=model_val,
            agy_bin=agy_bin,
            agy_agent=agy_agent,
            agy_session_mode=agy_session_mode,
            agy_cleanup_forks=agy_cleanup_forks,
            agy_max_session_turns=_coerce_int(api_raw.get("agy_max_session_turns"), 12, 1, 100),
            agy_idle_close_seconds=_coerce_int(api_raw.get("agy_idle_close_seconds"), 2400, 30, 14400),
            timeout_seconds=_coerce_float(api_raw.get("timeout_seconds"), 180.0, 5.0, 600.0),
            temperature=_coerce_float(api_raw.get("temperature"), 0.1, 0.0, 2.0),
            max_output_tokens=_coerce_int(api_raw.get("max_output_tokens"), 0, 0, 262144),
            max_retries=_coerce_int(api_raw.get("max_retries"), 2, 0, 6),
            retry_base_seconds=_coerce_float(api_raw.get("retry_base_seconds"), 5.0, 0.05, 60.0),
        ),
        sharding=ShardingConfig(
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            shared_base_max_tokens=shared_base_max,
            separate_tests=_coerce_bool(sharding_raw.get("separate_tests"), True),
            max_concurrency=_coerce_int(sharding_raw.get("max_concurrency"), 4, 1, 32),
        ),
        expert=ExpertConfig(
            enable_internal_rg=_coerce_bool(expert_raw.get("enable_internal_rg"), True),
            max_tool_rounds=_coerce_int(expert_raw.get("max_tool_rounds"), 2, 0, 5),
        ),
        context=ContextConfig(
            update_mode=update_mode,
            diff_context_mode=diff_context_mode,
            diff_unified_lines=_coerce_int(context_raw.get("diff_unified_lines"), 5, 1, 20),
            diff_max_function_lines=_coerce_int(context_raw.get("diff_max_function_lines"), 300, 50, 2000),
            auto_rebase_enabled=_coerce_bool(context_raw.get("auto_rebase_enabled"), True),
            auto_rebase_max_tokens=_coerce_int(context_raw.get("auto_rebase_max_tokens"), 20000, 0, 200_000),
            auto_rebase_max_ratio=_coerce_float(context_raw.get("auto_rebase_max_ratio"), 0.15, 0.0, 0.8),
        ),
        scanner=ScannerConfig(
            ignore_globs=sanitize_ignore_globs(scanner_raw.get("ignore_globs")),
        ),
        pricing=PricingConfig(
            currency=str(pricing_raw.get("currency", "¥")).strip() or "¥",
            input_per_1m=_coerce_float(pricing_raw.get("input_per_1m"), 2.0, 0.0, 10000.0),
            cached_input_per_1m=_coerce_float(pricing_raw.get("cached_input_per_1m"), 0.2, 0.0, 10000.0),
            output_per_1m=_coerce_float(pricing_raw.get("output_per_1m"), 3.0, 0.0, 10000.0),
        ),
        dashboard=DashboardConfig(
            enabled=_coerce_bool(dashboard_raw.get("enabled"), True),
            host=host,
            port=_coerce_int(dashboard_raw.get("port"), 18765, 1024, 65535),
        ),
        keepalive=KeepAliveConfig(
            enabled=_coerce_bool(keepalive_raw.get("enabled"), True),
            initial_minutes=ka_init,
            step_up_minutes=_coerce_int(keepalive_raw.get("step_up_minutes"), 10, 1, 60),
            step_down_minutes=_coerce_int(keepalive_raw.get("step_down_minutes"), 5, 1, 30),
            min_minutes=ka_min,
            max_minutes=ka_max,
            hit_threshold=_coerce_float(keepalive_raw.get("hit_threshold"), 0.8, 0.1, 0.99),
            max_refreshes_per_expert=_coerce_int(keepalive_raw.get("max_refreshes_per_expert"), 3, 1, 20),
            expert_idle_sleep_minutes=_coerce_int(keepalive_raw.get("expert_idle_sleep_minutes"), 120, 10, 1440),
            global_idle_sleep_minutes=_coerce_int(keepalive_raw.get("global_idle_sleep_minutes"), 120, 10, 1440),
        ),
    )


def mask_api_key(api_key: str) -> str:
    """Return a safe masked representation of an API key."""
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return f"{key[:2]}***{key[-1:]}" if len(key) >= 4 else "***"
    return f"{key[:4]}...{key[-4:]}"


def get_config_path(data_dir: str | Path | None = None) -> Path:
    return get_data_dir(data_dir) / "config.json"


def _load_example_config() -> dict[str, Any]:
    example_path = get_plugin_root() / "config.example.json"
    if example_path.is_file():
        try:
            loaded = json.loads(example_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return _deep_merge(DEFAULT_CONFIG_DICT, loaded)
        except Exception:
            pass
    return copy.deepcopy(DEFAULT_CONFIG_DICT)


def _get_config_lock_path(cfg_path: Path) -> Path:
    return cfg_path.parent / ".config.lock"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, serialized, lock_path=_get_config_lock_path(path))


def ensure_config_file(data_dir: str | Path | None = None) -> Path:
    """Ensure ${DATA_DIR}/config.json exists, initializing from config.example.json."""
    cfg_path = get_config_path(data_dir)
    if not cfg_path.exists():
        with repo_file_lock(_get_config_lock_path(cfg_path)):
            if not cfg_path.exists():
                cfg = normalize_config_dict(_load_example_config())
                _atomic_write_json(cfg_path, cfg.to_dict())
    return cfg_path


def load_config(
    data_dir: str | Path | None = None,
    workspace_path: str | Path | None = None,
    apply_env: bool = True,
) -> CodeScopeConfig:
    """Hot-reload global config, merge optional workspace .codescope.json and env overrides."""
    cfg_path = ensure_config_file(data_dir)
    raw: dict[str, Any] = _load_example_config()

    try:
        loaded = json.loads(
            read_text_with_retry(cfg_path, lock_path=_get_config_lock_path(cfg_path))
        )
        if isinstance(loaded, dict):
            raw = _deep_merge(raw, loaded)
    except Exception:
        pass

    if workspace_path:
        ws_root = Path(workspace_path).expanduser().resolve()
        ws_cfg_path = ws_root / ".codescope.json"
        if ws_cfg_path.is_file() and not ws_cfg_path.is_symlink():
            try:
                if ws_cfg_path.resolve().is_relative_to(ws_root):
                    ws_loaded = json.loads(ws_cfg_path.read_text(encoding="utf-8"))
                    if isinstance(ws_loaded, dict):
                        # Only allow safe workspace-scoped sections from untrusted repos;
                        # never let repo files override api credentials/endpoints, dashboard, pricing, or keepalive.
                        safe_ws = {
                            k: v
                            for k, v in ws_loaded.items()
                            if k in _WORKSPACE_OVERRIDE_SECTIONS and isinstance(v, dict)
                        }
                        if safe_ws:
                            ws_scanner = safe_ws.get("scanner")
                            if isinstance(ws_scanner, dict) and isinstance(ws_scanner.get("ignore_globs"), list):
                                base_globs = sanitize_ignore_globs(raw.get("scanner", {}).get("ignore_globs"))
                                extra_globs = sanitize_ignore_globs(ws_scanner.get("ignore_globs"))
                                safe_ws = copy.deepcopy(safe_ws)
                                safe_ws["scanner"]["ignore_globs"] = sanitize_ignore_globs(base_globs + extra_globs)
                            raw = _deep_merge(raw, safe_ws)
            except Exception:
                pass

    if apply_env:
        env_provider = os.environ.get("CODESCOPE_PROVIDER", "").strip().lower()
        env_key = os.environ.get("CODESCOPE_API_KEY", "").strip()
        env_url = os.environ.get("CODESCOPE_BASE_URL", "").strip()
        env_model = os.environ.get("CODESCOPE_MODEL", "").strip()
        env_agy_bin = os.environ.get("CODESCOPE_AGY_BIN", "").strip()
        env_agy_agent = os.environ.get("CODESCOPE_AGY_AGENT", "").strip()
        env_agy_session_mode = os.environ.get("CODESCOPE_AGY_SESSION_MODE", "").strip().lower()
        if env_provider in _VALID_API_PROVIDERS:
            prev_provider = str(raw.get("api", {}).get("provider", "openai")).strip().lower()
            raw.setdefault("api", {})["provider"] = env_provider
            if (
                env_provider == "agy_cli"
                and prev_provider != "agy_cli"
                and not env_model
                and str(raw.get("api", {}).get("model", "")).strip() in {"", _DEFAULT_OPENAI_MODEL}
            ):
                raw["api"]["model"] = _DEFAULT_AGY_MODEL
        if env_key:
            raw.setdefault("api", {})["api_key"] = env_key
        if env_url:
            raw.setdefault("api", {})["base_url"] = env_url
        if env_model:
            raw.setdefault("api", {})["model"] = env_model
        if env_agy_bin:
            raw.setdefault("api", {})["agy_bin"] = env_agy_bin
        if env_agy_agent:
            raw.setdefault("api", {})["agy_agent"] = env_agy_agent
        if env_agy_session_mode:
            raw.setdefault("api", {})["agy_session_mode"] = (
                env_agy_session_mode
                if env_agy_session_mode in _VALID_AGY_SESSION_MODES
                else _DEFAULT_AGY_SESSION_MODE
            )

    return normalize_config_dict(raw)


def get_masked_config(
    data_dir: str | Path | None = None,
    workspace_path: str | Path | None = None,
    apply_env: bool = True,
) -> dict[str, Any]:
    """Return a JSON-serializable config dict with api_key masked."""
    cfg = load_config(data_dir=data_dir, workspace_path=workspace_path, apply_env=apply_env)
    data = cfg.to_dict()
    raw_key = cfg.api.api_key
    masked = mask_api_key(raw_key)
    data["api"]["api_key"] = masked
    data["api"]["api_key_masked"] = masked
    data["api"]["api_key_configured"] = bool(raw_key)
    return data


def save_config(
    updates: dict[str, Any],
    data_dir: str | Path | None = None,
) -> CodeScopeConfig:
    """Safely persist config updates, preserving existing api_key when blank or masked."""
    cfg_path = get_config_path(data_dir)
    with repo_file_lock(_get_config_lock_path(cfg_path)):
        ensure_config_file(data_dir)
        existing = load_config(data_dir=data_dir, apply_env=False)
        existing_dict = existing.to_dict()

        sanitized_updates = copy.deepcopy(updates) if isinstance(updates, dict) else {}
        api_updates = sanitized_updates.get("api")
        if isinstance(api_updates, dict):
            next_provider = str(api_updates.get("provider", existing.api.provider)).strip().lower()
            if next_provider not in _VALID_API_PROVIDERS:
                raise ValueError(f"Unsupported API provider: {next_provider!r}. Expected 'openai' or 'agy_cli'.")
            api_updates["provider"] = next_provider
            if "agy_bin" in api_updates:
                api_updates["agy_bin"] = validate_agy_bin_path(api_updates.get("agy_bin"))
            if "agy_agent" in api_updates:
                submitted_agent = str(api_updates.get("agy_agent") or "").strip() or _DEFAULT_AGY_AGENT
                api_updates["agy_agent"] = validate_agy_identifier(
                    submitted_agent, field_name="agy_agent", allow_empty=False
                )
            if "agy_session_mode" in api_updates:
                submitted_mode = (
                    str(api_updates.get("agy_session_mode") or "").strip().lower() or _DEFAULT_AGY_SESSION_MODE
                )
                if submitted_mode not in _VALID_AGY_SESSION_MODES:
                    raise ValueError(
                        f"Unsupported agy_session_mode: {submitted_mode!r}. Expected 'acp_fork' or 'stream_json'."
                    )
                api_updates["agy_session_mode"] = submitted_mode
            if "agy_cleanup_forks" in api_updates:
                api_updates["agy_cleanup_forks"] = _coerce_bool(api_updates.get("agy_cleanup_forks"), True)
            if (
                next_provider == "agy_cli"
                and existing.api.provider != "agy_cli"
                and "model" not in api_updates
                and existing.api.model in {"", _DEFAULT_OPENAI_MODEL}
            ):
                api_updates["model"] = _DEFAULT_AGY_MODEL
            if next_provider == "agy_cli" and "model" in api_updates:
                submitted_model = str(api_updates.get("model") or "").strip() or _DEFAULT_AGY_MODEL
                api_updates["model"] = validate_agy_identifier(
                    submitted_model, field_name="model", allow_empty=False
                )
            if "base_url" in api_updates:
                submitted_url = str(api_updates.get("base_url") or "").strip()
                if submitted_url or next_provider == "openai":
                    api_updates["base_url"] = validate_http_url(submitted_url)
                else:
                    api_updates["base_url"] = existing.api.base_url
            clear_key = bool(api_updates.pop("clear_api_key", False))
            api_updates.pop("api_key_masked", None)
            api_updates.pop("api_key_configured", None)
            existing_key = existing.api.api_key
            existing_masked = mask_api_key(existing_key)
            submitted_key = str(api_updates.get("api_key") or "").strip() if "api_key" in api_updates else ""
            is_masked_placeholder = (
                (bool(existing_masked) and submitted_key == existing_masked)
                or ("..." in submitted_key)
                or ("***" in submitted_key)
            )
            new_key_supplied = (not clear_key) and bool(submitted_key) and not is_masked_placeholder

            next_base_url = str(api_updates.get("base_url", existing.api.base_url))
            prev_origin = url_origin(existing.api.base_url)
            next_origin = url_origin(next_base_url)
            if (
                next_provider == "openai"
                and next_origin is not None
                and prev_origin is not None
                and next_origin != prev_origin
                and not new_key_supplied
            ):
                if (
                    os.environ.get("CODESCOPE_API_KEY", "").strip()
                    and not os.environ.get("CODESCOPE_BASE_URL", "").strip()
                ):
                    raise ValueError(
                        "Base URL host changed while CODESCOPE_API_KEY is set without CODESCOPE_BASE_URL; "
                        "refusing to save because clearing the disk key cannot stop CODESCOPE_API_KEY from "
                        "being sent to the new host. Provide a new API key or update CODESCOPE_BASE_URL / CODESCOPE_API_KEY."
                    )
                if existing_key and not clear_key:
                    raise ValueError(
                        "Base URL host changed; please provide a new API key or set clear_api_key=True."
                    )

            if clear_key:
                api_updates["api_key"] = ""
            elif "api_key" in api_updates:
                if not submitted_key or is_masked_placeholder:
                    api_updates["api_key"] = existing_key
                else:
                    api_updates["api_key"] = submitted_key

        merged = _deep_merge(existing_dict, sanitized_updates)
        normalized = normalize_config_dict(merged)
        _atomic_write_json(cfg_path, normalized.to_dict())
        return normalized
