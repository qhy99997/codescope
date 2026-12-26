"""Workspace file scanner with multi-language filtering, .gitignore, secret blocking, and redaction."""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pathspec

from codescope.config import sanitize_ignore_globs
from codescope.tokenizer import DEFAULT_ESTIMATOR, TokenEstimator

MAX_FILE_BYTES_DEFAULT = 2 * 1024 * 1024  # 2 MiB per source file cap

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".virtualenv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".eggs",
        "node_modules",
        ".pnpm-store",
        ".yarn",
        ".npm",
        "dist",
        "build",
        "out",
        "target",
        ".next",
        ".nuxt",
        ".svelte-kit",
        ".turbo",
        ".cache",
        ".parcel-cache",
        ".gradle",
        ".mvn",
        ".idea",
        ".vscode",
        ".vs",
        "obj",
        "Debug",
        "Release",
        "CMakeFiles",
        ".godot",
        ".import",
        "Library",
        "Temp",
        "Logs",
        "MemoryCaptures",
        "UserSettings",
        "Pods",
        "DerivedData",
        "coverage",
        ".nyc_output",
        "htmlcov",
        "vendor",
        ".terraform",
        ".codescope",
        ".serena",
    }
)

IGNORED_DIR_GLOBS: tuple[str, ...] = (
    "*.egg-info",
    "cmake-build-*",
)

IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "bun.lock",
        "cargo.lock",
        "uv.lock",
        "poetry.lock",
        "pipfile.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "flake.lock",
        "podfile.lock",
        "packages.lock.json",
        "pubspec.lock",
        "mix.lock",
        "gradle.lockfile",
        ".ds_store",
        "thumbs.db",
        "desktop.ini",
        ".codescope.json",
    }
)

IGNORED_FILE_GLOBS: tuple[str, ...] = (
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.chunk.js",
    "*.map",
    "*.uid",
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe", ".dll", ".so", ".dylib", ".a", ".lib", ".o", ".obj", ".pdb",
        ".pyc", ".pyo", ".pyd", ".class", ".jar", ".war", ".ear", ".wasm",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".icns",
        ".tif", ".tiff", ".psd", ".ai", ".svgz",
        ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus",
        ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv",
        ".ttf", ".otf", ".woff", ".woff2", ".eot",
        ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
        ".sqlite", ".sqlite3", ".db", ".db-wal", ".db-shm",
        ".bin", ".dat", ".pak", ".glb", ".fbx", ".blend", ".unitypackage",
        ".scn", ".res", ".ctex", ".stex", ".import",
        ".parquet", ".feather", ".npy", ".npz", ".pt", ".pth", ".onnx",
        ".safetensors", ".ckpt", ".h5", ".hdf5",
    }
)

ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        ".env.schema",
    }
)

SECRET_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".ovpn",
    }
)

SECRET_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
    }
)

SECRET_NAME_GLOBS: tuple[str, ...] = (
    "service-account*.json",
    "service_account*.json",
    "*-credentials.json",
    "*_credentials.json",
)

TEST_DIR_NAMES: frozenset[str] = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "spec",
        "specs",
        "e2e",
        "integration_tests",
        "unit_tests",
    }
)

TEST_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^test_.*\.(py|rs|c|cpp|h|hpp)$", re.IGNORECASE),
    re.compile(r".*_test\.(py|go|rs|rb|ts|tsx|js|jsx|cpp|cc)$", re.IGNORECASE),
    re.compile(r".*\.(test|spec)\.(ts|tsx|js|jsx|mjs|cjs|vue|svelte|rb|py)$", re.IGNORECASE),
    re.compile(r".*(Test|Tests|Spec)\.(java|kt|cs|swift|scala|php)$"),
)

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "changeme",
        "placeholder",
        "example",
        "your_api_key",
        "your-api-key",
        "your_secret_key",
        "your-secret-key",
        "your_password",
        "your-password",
        "your_token",
        "your-token",
        "dummy",
        "fake",
        "test_key",
        "test-key",
        "replace_me",
        "replace-me",
        "redacted",
        "[redacted_secret]",
    }
)

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)

_KNOWN_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
)

_BEARER_RE = re.compile(r"(\bBearer\s+)([A-Za-z0-9\-._~+/]{20,}=*)")
_URL_BASIC_AUTH_RE = re.compile(r"((?:https?|postgres(?:ql)?|mysql|redis|amqp|mongodb(?:\+srv)?)://[^:\s/@]+:)([^@\s/]+)(@)")
_KV_SECRET_RE = re.compile(
    r"""(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|client[_-]?secret|db[_-]?password|password|passwd)\b\s*[:=]\s*["'])([^"'\r\n]{8,})(["'])"""
)


@dataclass(frozen=True)
class ScannedFile:
    rel_path: str
    abs_path: Path
    size: int
    mtime_ns: int
    tokens: int
    is_test: bool


@dataclass
class ScanResult:
    workspace_root: Path
    files: list[ScannedFile] = field(default_factory=list)
    skipped_secret_files: list[str] = field(default_factory=list)
    skipped_ignored_count: int = 0
    total_tokens: int = 0


def is_ignored_dir_name(name: str) -> bool:
    if name in IGNORED_DIRS:
        return True
    for pattern in IGNORED_DIR_GLOBS:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def is_secret_file(rel_path: str) -> bool:
    """Return True if the file is a secret/credential file that must never be ingested."""
    posix = rel_path.replace("\\", "/")
    name = posix.rsplit("/", 1)[-1]
    lower = name.lower()

    if lower in ALLOWED_ENV_TEMPLATES:
        return False
    if lower == ".env" or lower.startswith(".env."):
        return True
    if lower in SECRET_EXACT_NAMES:
        return True

    suffix = Path(lower).suffix
    if suffix in SECRET_EXTENSIONS:
        return True

    for pattern in SECRET_NAME_GLOBS:
        if fnmatch.fnmatch(lower, pattern):
            return True
    return False


def is_noise_or_binary_filename(rel_path: str) -> bool:
    posix = rel_path.replace("\\", "/")
    name = posix.rsplit("/", 1)[-1]
    lower = name.lower()

    if lower in IGNORED_FILENAMES:
        return True
    for pattern in IGNORED_FILE_GLOBS:
        if fnmatch.fnmatch(lower, pattern):
            return True
    suffix = Path(lower).suffix
    if suffix in BINARY_EXTENSIONS:
        return True
    return False


def is_test_path(rel_path: str) -> bool:
    posix = rel_path.replace("\\", "/")
    parts = [p for p in posix.split("/") if p]
    if not parts:
        return False
    for dir_part in parts[:-1]:
        if dir_part.lower() in TEST_DIR_NAMES:
            return True
    filename = parts[-1]
    return any(pat.match(filename) for pat in TEST_FILE_PATTERNS)


def _is_placeholder(val: str) -> bool:
    low = val.strip().lower()
    if low in _PLACEHOLDER_VALUES:
        return True
    if low.startswith(("${", "{{", "<", "env.", "os.environ", "process.env")):
        return True
    if set(low) <= {"x", "*", "•", "0", "_"}:
        return True
    return False


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact inline credentials and private keys with [REDACTED_SECRET]."""
    if not text:
        return text, 0

    count = 0

    text, n = _PEM_BLOCK_RE.subn("[REDACTED_SECRET]", text)
    count += n

    for pat in _KNOWN_TOKEN_PATTERNS:
        text, n = pat.subn("[REDACTED_SECRET]", text)
        count += n

    def _replace_bearer(match: re.Match[str]) -> str:
        nonlocal count
        token = match.group(2)
        if _is_placeholder(token):
            return match.group(0)
        count += 1
        return f"{match.group(1)}[REDACTED_SECRET]"

    text = _BEARER_RE.sub(_replace_bearer, text)

    def _replace_url_auth(match: re.Match[str]) -> str:
        nonlocal count
        secret = match.group(2)
        if _is_placeholder(secret):
            return match.group(0)
        count += 1
        return f"{match.group(1)}[REDACTED_SECRET]{match.group(3)}"

    text = _URL_BASIC_AUTH_RE.sub(_replace_url_auth, text)

    def _replace_kv(match: re.Match[str]) -> str:
        nonlocal count
        secret = match.group(2)
        if _is_placeholder(secret):
            return match.group(0)
        count += 1
        return f"{match.group(1)}[REDACTED_SECRET]{match.group(3)}"

    text = _KV_SECRET_RE.sub(_replace_kv, text)
    return text, count


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def read_sanitized_file(abs_path: Path) -> str:
    """Read a text file as UTF-8 and redact inline secrets."""
    raw = abs_path.read_text(encoding="utf-8", errors="replace")
    redacted, _ = redact_secrets(raw)
    return redacted


def _load_gitignore_spec(gitignore_path: Path) -> pathspec.PathSpec | None:
    if not gitignore_path.is_file():
        return None
    try:
        lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines:
        return None
    return pathspec.PathSpec.from_lines("gitignore", lines)


def _matches_gitignore_stack(
    rel_posix: str,
    is_dir: bool,
    stack: list[tuple[str, pathspec.PathSpec]],
) -> bool:
    for base_rel, spec in stack:
        if not base_rel:
            sub = rel_posix
        elif rel_posix == base_rel:
            continue
        elif rel_posix.startswith(base_rel + "/"):
            sub = rel_posix[len(base_rel) + 1 :]
        else:
            continue
        if spec.match_file(sub):
            return True
        if is_dir and spec.match_file(sub + "/"):
            return True
    return False


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS directory junction."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            if isjunction(path):
                return True
        except OSError:
            pass
    return False


def _build_ignore_globs_spec(ignore_globs: Sequence[str] | None) -> pathspec.PathSpec | None:
    if not ignore_globs:
        return None
    cleaned = sanitize_ignore_globs(list(ignore_globs))
    if not cleaned:
        return None
    return pathspec.PathSpec.from_lines("gitignore", cleaned)


def scan_workspace(
    workspace_path: str | Path,
    *,
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    max_file_bytes: int = MAX_FILE_BYTES_DEFAULT,
    ignore_globs: Sequence[str] | None = None,
    known_files: dict[str, tuple[int, int, int]] | None = None,
) -> ScanResult:
    """Walk a workspace, honoring multi-language blacklists, recursive .gitignore, extra globs, and secret filters."""
    root = Path(workspace_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {root}")

    result = ScanResult(workspace_root=root)

    # Active .gitignore specs keyed by directory relative POSIX path
    dir_specs: dict[str, list[tuple[str, pathspec.PathSpec]]] = {}
    root_stack: list[tuple[str, pathspec.PathSpec]] = []

    git_exclude = root / ".git" / "info" / "exclude"
    exclude_spec = _load_gitignore_spec(git_exclude)
    if exclude_spec is not None:
        root_stack.append(("", exclude_spec))

    root_gi = _load_gitignore_spec(root / ".gitignore")
    if root_gi is not None:
        root_stack.append(("", root_gi))

    extra_spec = _build_ignore_globs_spec(ignore_globs)
    if extra_spec is not None:
        root_stack.append(("", extra_spec))
    dir_specs[""] = root_stack

    for current_dir, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_path = Path(current_dir)
        rel_dir = "" if cur_path == root else cur_path.relative_to(root).as_posix()

        # Build gitignore stack for current_dir
        if rel_dir in dir_specs:
            active_stack = dir_specs[rel_dir]
        else:
            parent_rel = "" if "/" not in rel_dir else rel_dir.rsplit("/", 1)[0]
            parent_stack = dir_specs.get(parent_rel, root_stack)
            local_gi = _load_gitignore_spec(cur_path / ".gitignore")
            if local_gi is not None:
                active_stack = [*parent_stack, (rel_dir, local_gi)]
            else:
                active_stack = parent_stack
            dir_specs[rel_dir] = active_stack

        # Filter subdirectories in place (deterministic sorted order)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            d_abs = cur_path / dname
            if is_ignored_dir_name(dname) or _is_symlink_or_junction(d_abs):
                result.skipped_ignored_count += 1
                continue
            try:
                if not d_abs.resolve().is_relative_to(root):
                    result.skipped_ignored_count += 1
                    continue
            except OSError:
                result.skipped_ignored_count += 1
                continue
            d_rel = f"{rel_dir}/{dname}" if rel_dir else dname
            if _matches_gitignore_stack(d_rel, True, active_stack):
                result.skipped_ignored_count += 1
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel_posix = f"{rel_dir}/{fname}" if rel_dir else fname
            abs_file = cur_path / fname

            if is_secret_file(rel_posix):
                result.skipped_secret_files.append(rel_posix)
                continue

            if _is_symlink_or_junction(abs_file):
                try:
                    resolved_target = abs_file.resolve(strict=True)
                    if resolved_target.is_relative_to(root):
                        target_rel = resolved_target.relative_to(root).as_posix()
                        if is_secret_file(target_rel):
                            result.skipped_secret_files.append(rel_posix)
                            continue
                except OSError:
                    pass
                result.skipped_ignored_count += 1
                continue

            if is_noise_or_binary_filename(rel_posix):
                result.skipped_ignored_count += 1
                continue

            if _matches_gitignore_stack(rel_posix, False, active_stack):
                result.skipped_ignored_count += 1
                continue

            try:
                stat = abs_file.stat()
            except OSError:
                continue

            if stat.st_size > max_file_bytes:
                result.skipped_ignored_count += 1
                continue

            cached = known_files.get(rel_posix) if known_files is not None else None
            if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
                tokens = cached[2]
            else:
                try:
                    raw_bytes = abs_file.read_bytes()
                except OSError:
                    continue
                if _is_binary_bytes(raw_bytes[:8192]):
                    result.skipped_ignored_count += 1
                    continue
                text = raw_bytes.decode("utf-8", errors="replace")
                tokens = estimator.estimate_file(
                    abs_file,
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    content=text,
                )

            result.files.append(
                ScannedFile(
                    rel_path=rel_posix,
                    abs_path=abs_file,
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    tokens=tokens,
                    is_test=is_test_path(rel_posix),
                )
            )
            result.total_tokens += tokens

    result.files.sort(key=lambda item: item.rel_path)
    result.skipped_secret_files.sort()
    return result
