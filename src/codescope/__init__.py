"""CodeScope: sharded long-context codebase experts and standalone web dashboard."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "1.0.0"


def get_plugin_root() -> Path:
    """Resolve the CodeScope plugin root directory."""
    env_root = os.environ.get("CODESCOPE_PLUGIN_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    # src/codescope/__init__.py -> parents[2] is plugin root
    return Path(__file__).resolve().parents[2]


def get_data_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the persistent runtime data directory."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("CODESCOPE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (get_plugin_root() / "data").resolve()
