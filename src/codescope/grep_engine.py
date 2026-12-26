"""Fast grep engine: bundled bin/rg.exe -> PATH rg -> pure-Python regex fallback."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pathspec

from codescope import get_plugin_root
from codescope.config import sanitize_ignore_globs
from codescope.scanner import (
    MAX_FILE_BYTES_DEFAULT,
    _is_symlink_or_junction,
    is_ignored_dir_name,
    is_noise_or_binary_filename,
    is_secret_file,
    redact_secrets,
    scan_workspace,
)

_MAX_MATCH_LINE_CHARS = 1000
_RG_TIMEOUT_SECONDS = 30.0

_RG_EXCLUDED_DIRS: tuple[str, ...] = (
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    "target",
    "dist",
    "build",
    ".serena",
    ".aws",
    ".ssh",
    ".gnupg",
    ".kube",
    ".docker",
)

_RG_EXCLUDED_SECRET_GLOBS: tuple[str, ...] = (
    "!.env",
    "!*.env",
    "!*.pem",
    "!*.key",
    "!*.ppk",
    "!*.tfvars",
    "!terraform.tfstate*",
    "!.envrc",
    "!.dev.vars",
    "!_netrc",
    "!.pgpass",
    "!.my.cnf",
)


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


def _find_system_rg() -> str | None:
    """Locate system ripgrep safely without searching the current working directory on Windows."""
    if not _is_windows():
        return shutil.which("rg")

    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return None
    try:
        cwd_resolved = os.path.normcase(os.path.realpath(os.getcwd()))
    except OSError:
        cwd_resolved = ""

    for raw_entry in raw_path.split(os.pathsep):
        entry = raw_entry.strip().strip('"').strip()
        if not entry or entry == ".":
            continue
        dir_path = Path(entry)
        if not dir_path.is_absolute():
            continue
        try:
            entry_resolved = os.path.normcase(os.path.realpath(str(dir_path)))
        except OSError:
            continue
        if cwd_resolved and entry_resolved == cwd_resolved:
            continue
        for exe_name in ("rg.exe", "rg"):
            candidate = dir_path / exe_name
            try:
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
    return None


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

    system_rg = _find_system_rg()
    if system_rg:
        return system_rg, "system_rg"
    return None, "python_fallback"


def _truncate_line(text: str) -> str:
    if len(text) <= _MAX_MATCH_LINE_CHARS:
        return text
    return f"{text[:_MAX_MATCH_LINE_CHARS]} ... [line truncated]"


def _split_text_lines(text: str) -> list[str]:
    """Split text strictly on LF/CRLF to align 1:1 with ripgrep line numbers."""
    if not text:
        return []
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def _compile_ignore_spec(ignore_globs: Sequence[str] | None) -> tuple[list[str], pathspec.PathSpec | None]:
    if not ignore_globs:
        return [], None
    cleaned = sanitize_ignore_globs(list(ignore_globs))
    if not cleaned:
        return [], None
    return cleaned, pathspec.PathSpec.from_lines("gitignore", cleaned)


def _matches_ignore_spec(rel_posix: str, spec: pathspec.PathSpec | None) -> bool:
    if spec is None:
        return False
    if spec.match_file(rel_posix):
        return True
    parts = rel_posix.split("/")
    for idx in range(1, len(parts)):
        if spec.match_file("/".join(parts[:idx]) + "/"):
            return True
    return False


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


def _read_redacted_file_lines(
    root: Path,
    rel_posix: str,
    cache: dict[str, list[str] | None],
) -> list[str] | None:
    if rel_posix in cache:
        return cache[rel_posix]
    abs_file = root / rel_posix
    try:
        if _is_symlink_or_junction(abs_file):
            cache[rel_posix] = None
            return None
        resolved = abs_file.resolve(strict=True)
        if not resolved.is_relative_to(root):
            cache[rel_posix] = None
            return None
        if is_secret_file(resolved.relative_to(root).as_posix()):
            cache[rel_posix] = None
            return None
        stat = resolved.stat()
        if stat.st_size > MAX_FILE_BYTES_DEFAULT:
            cache[rel_posix] = None
            return None
        raw_text = resolved.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        cache[rel_posix] = None
        return None
    redacted_text, _ = redact_secrets(raw_text, preserve_line_numbers=True)
    lines = _split_text_lines(redacted_text)
    cache[rel_posix] = lines
    return lines


def _run_rg_subprocess(
    rg_bin: str,
    engine_label: str,
    root: Path,
    pattern: str,
    *,
    path_glob: str | None,
    case_sensitive: bool,
    max_results: int,
    ignore_globs: Sequence[str] | None = None,
) -> GrepResult:
    start = time.perf_counter()
    cleaned_ignore, ignore_spec = _compile_ignore_spec(ignore_globs)

    cmd = [
        rg_bin,
        "--no-config",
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

    # Place user path_glob BEFORE negative globs so later security/ignore globs always win in ripgrep
    if path_glob and path_glob.strip():
        cmd.append(f"--glob={path_glob.strip().replace(chr(92), '/')}")

    for d in _RG_EXCLUDED_DIRS:
        cmd.append(f"--glob=!{d}/**")
    for sec_glob in _RG_EXCLUDED_SECRET_GLOBS:
        cmd.append(f"--glob={sec_glob}")
    for pat in cleaned_ignore:
        rg_pat = f"{pat.rstrip('/')}/**" if pat.endswith("/") else pat
        cmd.append(f"--glob=!{rg_pat}")

    cmd.extend(["--", pattern, "."])

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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
    redacted_cache: dict[str, list[str] | None] = {}
    truncated = False
    early_stopped = False
    stderr_text = ""

    try:
        assert proc.stdout is not None
        for raw_line_bytes in proc.stdout:
            line_clean = raw_line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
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
            if _matches_ignore_spec(rel_posix, ignore_spec):
                continue
            try:
                line_no = int(line_str)
            except ValueError:
                continue

            redacted_lines = _read_redacted_file_lines(root, rel_posix, redacted_cache)
            if redacted_lines is None or not (1 <= line_no <= len(redacted_lines)):
                continue
            safe_line = _truncate_line(redacted_lines[line_no - 1])

            matches.append(GrepMatch(rel_path=rel_posix, line=line_no, text=safe_line))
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
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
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
        raise TimeoutError(f"grep_search timed out after {_RG_TIMEOUT_SECONDS:g}s")

    if not early_stopped and proc.returncode == 2:
        err = stderr_text.strip() or "ripgrep failed to compile or run pattern"
        raise ValueError(f"grep_search error: {err}")

    matches.sort(key=lambda m: (m.rel_path, m.line))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GrepResult(engine=engine_label, matches=matches, truncated=truncated, elapsed_ms=elapsed_ms)


def _run_python_fallback_in_process(
    root: Path,
    pattern: str,
    *,
    path_glob: str | None,
    case_sensitive: bool,
    max_results: int,
    ignore_globs: Sequence[str] | None = None,
) -> tuple[list[GrepMatch], bool]:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern: {exc}") from exc

    scan = scan_workspace(root, ignore_globs=ignore_globs)
    matches: list[GrepMatch] = []
    truncated = False

    for sf in scan.files:
        if not _matches_path_glob(sf.rel_path, path_glob):
            continue
        try:
            content = sf.abs_path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue
        redacted_content, _ = redact_secrets(content, preserve_line_numbers=True)
        for idx, line_text in enumerate(_split_text_lines(redacted_content), start=1):
            if regex.search(line_text):
                matches.append(GrepMatch(rel_path=sf.rel_path, line=idx, text=_truncate_line(line_text)))
                if len(matches) > max_results:
                    matches = matches[:max_results]
                    truncated = True
                    break
        if truncated:
            break

    return matches, truncated


def _run_python_fallback(
    root: Path,
    pattern: str,
    *,
    path_glob: str | None,
    case_sensitive: bool,
    max_results: int,
    ignore_globs: Sequence[str] | None = None,
) -> GrepResult:
    start = time.perf_counter()
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern: {exc}") from exc

    payload = json.dumps(
        {
            "root": str(root),
            "pattern": pattern,
            "path_glob": path_glob,
            "case_sensitive": bool(case_sensitive),
            "max_results": int(max_results),
            "ignore_globs": list(ignore_globs) if ignore_globs else [],
        },
        ensure_ascii=False,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONSAFEPATH"] = "1"
    src_dir = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    safe_pp_parts: list[str] = [src_dir]
    if existing_pp:
        for entry in existing_pp.split(os.pathsep):
            cleaned_entry = entry.strip()
            if not cleaned_entry or cleaned_entry == ".":
                continue
            if not Path(cleaned_entry).is_absolute():
                continue
            if cleaned_entry not in safe_pp_parts:
                safe_pp_parts.append(cleaned_entry)
    env["PYTHONPATH"] = os.pathsep.join(safe_pp_parts)

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [sys.executable, "-P", "-m", "codescope.grep_engine", "--python-fallback-worker"]
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            cwd=src_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_RG_TIMEOUT_SECONDS,
            env=env,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"grep_search timed out after {_RG_TIMEOUT_SECONDS:g}s") from exc

    if proc.returncode != 0:
        err = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Python grep fallback failed: {err}")

    data = json.loads(proc.stdout)
    matches = [
        GrepMatch(rel_path=str(item["rel_path"]), line=int(item["line"]), text=str(item["text"]))
        for item in data.get("matches", [])
    ]
    truncated = bool(data.get("truncated", False))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return GrepResult(engine="python_fallback", matches=matches, truncated=truncated, elapsed_ms=elapsed_ms)


def grep_search(
    workspace_path: str | Path,
    pattern: str,
    *,
    path_glob: str | None = None,
    case_sensitive: bool = True,
    max_results: int = 100,
    ignore_globs: Sequence[str] | None = None,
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
            ignore_globs=ignore_globs,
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
                ignore_globs=ignore_globs,
            )
        except OSError:
            if force_engine == "rg":
                raise
            if label == "bundled_rg":
                system_rg = _find_system_rg()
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
                            ignore_globs=ignore_globs,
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
        ignore_globs=ignore_globs,
    )


def _main_worker() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(sys.stdin.read())
    matches, truncated = _run_python_fallback_in_process(
        Path(data["root"]),
        str(data["pattern"]),
        path_glob=data.get("path_glob"),
        case_sensitive=bool(data.get("case_sensitive", True)),
        max_results=int(data.get("max_results", 100)),
        ignore_globs=data.get("ignore_globs") or None,
    )
    out = {
        "matches": [{"rel_path": m.rel_path, "line": m.line, "text": m.text} for m in matches],
        "truncated": truncated,
    }
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if "--python-fallback-worker" in sys.argv[1:]:
        raise SystemExit(_main_worker())
