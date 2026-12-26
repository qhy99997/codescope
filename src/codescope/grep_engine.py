"""Fast grep engine: bundled bin/rg.exe -> PATH rg -> pure-Python regex fallback."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from codescope import get_plugin_root
from codescope.scanner import (
    is_ignored_dir_name,
    is_noise_or_binary_filename,
    is_secret_file,
    redact_secrets,
    scan_workspace,
)

_MAX_MATCH_LINE_CHARS = 1000
_RG_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class GrepMatch:
    rel_path: str
    line: int
    text: str


@dataclass
class GrepResult:
    engine: str
    matches: list[GrepMatch] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: float = 0.0

    def format_lines(self) -> str:
        if not self.matches:
            return "(no matches)"
        lines = [f"{m.rel_path}:{m.line}:{m.text}" for m in self.matches]
        if self.truncated:
            lines.append(f"... (truncated at {len(self.matches)} matches)")
        return "\n".join(lines)


def _is_windows() -> bool:
    return os.name == "nt"


def resolve_rg_binary() -> tuple[str | None, str]:
    """Return (rg_executable_path, engine_label)."""
    plugin_root = get_plugin_root()
    is_win = _is_windows()
    candidates = (
        [plugin_root / "bin" / "rg.exe"]
        if is_win
        else [plugin_root / "bin" / "rg"]
    )
    for candidate in candidates:
        if candidate.is_file() and (is_win or os.access(candidate, os.X_OK)):
            return str(candidate), "bundled_rg"

    system_rg = shutil.which("rg")
    if system_rg:
        return system_rg, "system_rg"
    return None, "python_fallback"


def _truncate_line(text: str) -> str:
    if len(text) <= _MAX_MATCH_LINE_CHARS:
        return text
    return f"{text[:_MAX_MATCH_LINE_CHARS]} ... [line truncated]"


def _matches_path_glob(rel_path: str, path_glob: str | None) -> bool:
    if not path_glob or not path_glob.strip():
        return True
    glob_norm = path_glob.strip().replace("\\", "/")
    rel_norm = rel_path.replace("\\", "/")
    if fnmatch.fnmatch(rel_norm, glob_norm):
        return True
    # Also match basename when glob contains no directory slash (matches rg -g behavior)
    if "/" not in glob_norm and fnmatch.fnmatch(rel_norm.rsplit("/", 1)[-1], glob_norm):
        return True
    # Match "**/*.ext" against root-level files too
    if glob_norm.startswith("**/") and fnmatch.fnmatch(rel_norm, glob_norm[3:]):
        return True
    return False


def _run_rg_subprocess(
    rg_bin: str,
    engine_label: str,
    root: Path,
    pattern: str,
    *,
    path_glob: str | None,
    case_sensitive: bool,
    max_results: int,
) -> GrepResult:
    start = time.perf_counter()
    cmd = [
        rg_bin,
        "--no-heading",
        "--line-number",
        "--color",
        "never",
        "--with-filename",
        "--no-messages",
        "--no-require-git",
        "--sort",
        "path",
        "--max-filesize",
        "2M",
        "--max-columns",
        str(_MAX_MATCH_LINE_CHARS),
        "--max-columns-preview",
    ]
    if not case_sensitive:
        cmd.append("--ignore-case")

    # Exclude common high-noise directories early (negative globs only so ripgrep stays in search-all mode)
    for d in ("node_modules", ".venv", "venv", "__pycache__", ".git", "target", "dist", "build", ".serena"):
        cmd.append(f"--glob=!{d}/**")
    cmd.append("--glob=!.env")

    if path_glob and path_glob.strip():
        cmd.append(f"--glob={path_glob.strip().replace(chr(92), '/')}")

    cmd.extend(["--", pattern, "."])

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )

    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(_RG_TIMEOUT_SECONDS, _on_timeout)
    timer.daemon = True
    timer.start()

    matches: list[GrepMatch] = []
    truncated = False
    early_stopped = False
    stderr_text = ""

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line_clean = raw_line.rstrip("\r\n")
            # Format: ./rel/path:line:text  (or rel\path:line:text on Windows)
            parts = line_clean.split(":", 2)
            if len(parts) < 3:
                continue
            raw_path, line_str, text = parts[0], parts[1], parts[2]
            rel_posix = raw_path.replace("\\", "/")
            if rel_posix.startswith("./"):
                rel_posix = rel_posix[2:]

            if is_secret_file(rel_posix) or is_noise_or_binary_filename(rel_posix):
                continue
            path_parts = rel_posix.split("/")
            if any(is_ignored_dir_name(p) for p in path_parts[:-1]):
                continue
            try:
                line_no = int(line_str)
            except ValueError:
                continue

            redacted_text, _ = redact_secrets(_truncate_line(text))
            matches.append(GrepMatch(rel_path=rel_posix, line=line_no, text=redacted_text))
            if len(matches) > max_results:
                matches = matches[:max_results]
                truncated = True
                early_stopped = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break

        if early_stopped and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if not early_stopped and proc.stderr is not None:
            stderr_text = proc.stderr.read()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except OSError:
                pass
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    if timed_out.is_set():
        raise TimeoutError(f"grep_search timed out after {_RG_TIMEOUT_SECONDS:.0f}s")

    if not early_stopped and proc.returncode == 2:
        err = stderr_text.strip() or "ripgrep failed to compile or run pattern"
        raise ValueError(f"grep_search error: {err}")

    matches.sort(key=lambda m: (m.rel_path, m.line))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GrepResult(engine=engine_label, matches=matches, truncated=truncated, elapsed_ms=elapsed_ms)


def _run_python_fallback(
    root: Path,
    pattern: str,
    *,
    path_glob: str | None,
    case_sensitive: bool,
    max_results: int,
) -> GrepResult:
    start = time.perf_counter()
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern: {exc}") from exc

    scan = scan_workspace(root)
    matches: list[GrepMatch] = []
    truncated = False

    for sf in scan.files:
        if not _matches_path_glob(sf.rel_path, path_glob):
            continue
        try:
            content = sf.abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for idx, line_text in enumerate(content.splitlines(), start=1):
            if regex.search(line_text):
                redacted_text, _ = redact_secrets(_truncate_line(line_text))
                matches.append(GrepMatch(rel_path=sf.rel_path, line=idx, text=redacted_text))
                if len(matches) > max_results:
                    matches = matches[:max_results]
                    truncated = True
                    break
        if truncated:
            break

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GrepResult(engine="python_fallback", matches=matches, truncated=truncated, elapsed_ms=elapsed_ms)


def grep_search(
    workspace_path: str | Path,
    pattern: str,
    *,
    path_glob: str | None = None,
    case_sensitive: bool = True,
    max_results: int = 100,
    force_engine: Literal["auto", "rg", "python"] = "auto",
) -> GrepResult:
    """Search workspace files with bundled rg.exe -> system rg -> Python regex fallback."""
    if not pattern:
        raise ValueError("Search pattern must not be empty.")
    root = Path(workspace_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {root}")

    capped_max = max(1, min(int(max_results), 1000))

    if force_engine == "python":
        return _run_python_fallback(
            root,
            pattern,
            path_glob=path_glob,
            case_sensitive=case_sensitive,
            max_results=capped_max,
        )

    rg_bin, label = resolve_rg_binary()
    if rg_bin is not None:
        try:
            return _run_rg_subprocess(
                rg_bin,
                label,
                root,
                pattern,
                path_glob=path_glob,
                case_sensitive=case_sensitive,
                max_results=capped_max,
            )
        except OSError:
            if force_engine == "rg":
                raise
            if label == "bundled_rg":
                system_rg = shutil.which("rg")
                if system_rg and system_rg != rg_bin:
                    try:
                        return _run_rg_subprocess(
                            system_rg,
                            "system_rg",
                            root,
                            pattern,
                            path_glob=path_glob,
                            case_sensitive=case_sensitive,
                            max_results=capped_max,
                        )
                    except OSError:
                        pass

    if force_engine == "rg":
        raise RuntimeError("ripgrep binary was requested via force_engine='rg' but not found.")

    return _run_python_fallback(
        root,
        pattern,
        path_glob=path_glob,
        case_sensitive=case_sensitive,
        max_results=capped_max,
    )
