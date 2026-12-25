"""Configuration loading, hot-reload, masking, and safe persistence for CodeScope."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from codescope import get_data_dir, get_plugin_root

_WORKSPACE_OVERRIDE_SECTIONS: frozenset[str] = frozenset({"sharding", "expert"})
_ALLOWED_API_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_DEFAULT_API_BASE_URL = "https://api.deepseek.com/v1"

DEFAULT_CONFIG_DICT: dict[str, Any] = {
    "api": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key": "",
        "model": "deepseek-chat",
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
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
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
    pricing_raw = merged.get("pricing", {})
    dashboard_raw = merged.get("dashboard", {})
    keepalive_raw = merged.get("keepalive", {})

    ka_min = _coerce_int(keepalive_raw.get("min_minutes"), 5, 1, 60)
    ka_max = _coerce_int(keepalive_raw.get("max_minutes"), 120, max(10, ka_min), 360)
    ka_init = _coerce_int(keepalive_raw.get("initial_minutes"), 30, ka_min, ka_max)

    target_tokens = _coerce_int(sharding_raw.get("target_tokens"), 180000, 1000, 2_000_000)
    max_tokens = _coerce_int(sharding_raw.get("max_tokens"), 260000, target_tokens, 2_500_000)
    shared_base_max = _coerce_int(sharding_raw.get("shared_base_max_tokens"), 20000, 0, max_tokens // 2)

    host = str(dashboard_raw.get("host", "127.0.0.1")).strip() or "127.0.0.1"
    if host not in _LOOPBACK_HOSTS:
        host = "127.0.0.1"

    try:
        base_url = validate_http_url(api_raw.get("base_url", _DEFAULT_API_BASE_URL))
    except ValueError:
        base_url = _DEFAULT_API_BASE_URL

    return CodeScopeConfig(
        api=ApiConfig(
            base_url=base_url,
            api_key=str(api_raw.get("api_key", "")).strip(),
            model=str(api_raw.get("model", "deepseek-chat")).strip() or "deepseek-chat",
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".cfg_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_config_file(data_dir: str | Path | None = None) -> Path:
    """Ensure ${DATA_DIR}/config.json exists, initializing from config.example.json."""
    cfg_path = get_config_path(data_dir)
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
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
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
                            raw = _deep_merge(raw, safe_ws)
            except Exception:
                pass

    if apply_env:
        env_key = os.environ.get("CODESCOPE_API_KEY", "").strip()
        env_url = os.environ.get("CODESCOPE_BASE_URL", "").strip()
        env_model = os.environ.get("CODESCOPE_MODEL", "").strip()
        if env_key:
            raw.setdefault("api", {})["api_key"] = env_key
        if env_url:
            raw.setdefault("api", {})["base_url"] = env_url
        if env_model:
            raw.setdefault("api", {})["model"] = env_model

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
    cfg_path = ensure_config_file(data_dir)
    existing = load_config(data_dir=data_dir, apply_env=False)
    existing_dict = existing.to_dict()

    sanitized_updates = copy.deepcopy(updates) if isinstance(updates, dict) else {}
    api_updates = sanitized_updates.get("api")
    if isinstance(api_updates, dict):
        if "base_url" in api_updates:
            api_updates["base_url"] = validate_http_url(api_updates.get("base_url"))
        clear_key = bool(api_updates.pop("clear_api_key", False))
        api_updates.pop("api_key_masked", None)
        api_updates.pop("api_key_configured", None)
        existing_key = existing.api.api_key
        existing_masked = mask_api_key(existing_key)
        if clear_key:
            api_updates["api_key"] = ""
        elif "api_key" in api_updates:
            submitted = str(api_updates.get("api_key") or "").strip()
            if not submitted or (existing_masked and submitted == existing_masked):
                api_updates["api_key"] = existing_key

    merged = _deep_merge(existing_dict, sanitized_updates)
    normalized = normalize_config_dict(merged)
    _atomic_write_json(cfg_path, normalized.to_dict())
    return normalized
