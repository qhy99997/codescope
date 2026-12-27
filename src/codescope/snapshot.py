"""Frozen baseline snapshot persistence, unified Git/difflib diff overlay, and auto-rebase."""

from __future__ import annotations

import difflib
import gzip
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codescope import get_data_dir
from codescope.config import CodeScopeConfig, ContextConfig
from codescope.fs_atomic import atomic_write_bytes, read_bytes_with_retry, repo_file_lock
from codescope.scanner import ScannedFile, ScanResult, is_secret_file, read_sanitized_file, redact_secrets
from codescope.sharder import (
    ShardPlan,
    ShardSpec,
    compute_repo_hash,
    load_shard_plan,
    resolve_shard_files,
    save_shard_plan,
    select_shared_base,
)
from codescope.tokenizer import estimate_tokens

logger = logging.getLogger("codescope.snapshot")

_SNAPSHOT_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: dict[str, tuple[int, int, BaselineSnapshot]] = {}
_SNAPSHOT_CACHE_MAX = 8

_SAFE_GIT_FLAGS: tuple[str, ...] = (
    "-c", "core.fsmonitor=false",
    "-c", "core.quotepath=false",
    "-c", "diff.external=",
    "-c", "diff.noprefix=false",
    "-c", "diff.mnemonicPrefix=false",
    "--literal-pathspecs",
)

_GIT_DIFF_BATCH_MAX_PATHS = 80
_GIT_DIFF_BATCH_MAX_CHARS = 12_000
_FUNC_HEADER_MAX_LINE_LEN = 512

_FUNC_HEADER_RE = re.compile(
    r"^[ \t]*(?:"
    r"(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(|"
    r"class[ \t]+\w+|"
    r"(?:export[ \t]+)?(?:default[ \t]+)?(?:async[ \t]+)?function[ \t]+\w+|"
    r"(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:async[ \t]+)?fn[ \t]+\w+|"
    r"func[ \t]+(?:\([^)\n]*\)[ \t]*)?\w+[ \t]*\(|"
    r"(?:(?:public|private|protected|internal|static|virtual|override|async)[ \t]+)+\w[\w<>, \t\[\]]{0,80}[ \t]+\w+[ \t]*\("
    r")"
)


@dataclass
class SnapshotFileEntry:
    rel_path: str
    mtime_ns: int
    size: int
    sha256: str
    tokens: int
    content: str


@dataclass
class BaselineSnapshot:
    workspace_path: str
    repo_hash: str
    baseline_mtime_ns: int
    created_at: str
    baseline_git_commit: str
    repo_tree_text: str
    shared_base_files: list[str] = field(default_factory=list)
    module_cold_order: dict[str, list[str]] = field(default_factory=dict)
    files: dict[str, SnapshotFileEntry] = field(default_factory=dict)
    module_git_commits: dict[str, str] = field(default_factory=dict)
    version: int = 1
    _known_files_cache: dict[str, tuple[int, int, int]] | None = field(default=None, init=False, repr=False, compare=False)

    def known_files_map(self) -> dict[str, tuple[int, int, int]]:
        """Cached {rel_path: (mtime_ns, size, tokens)} map for fast incremental scan_workspace."""
        if self._known_files_cache is None:
            self._known_files_cache = {
                rel: (e.mtime_ns, e.size, e.tokens) for rel, e in self.files.items()
            }
        return self._known_files_cache

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "workspace_path": self.workspace_path,
            "repo_hash": self.repo_hash,
            "baseline_mtime_ns": self.baseline_mtime_ns,
            "created_at": self.created_at,
            "baseline_git_commit": self.baseline_git_commit,
            "repo_tree_text": self.repo_tree_text,
            "shared_base_files": list(self.shared_base_files),
            "module_cold_order": {k: list(v) for k, v in self.module_cold_order.items()},
            "files": {k: asdict(v) for k, v in self.files.items()},
            "module_git_commits": dict(self.module_git_commits),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineSnapshot:
        raw_files = data.get("files") or {}
        files: dict[str, SnapshotFileEntry] = {}
        for rel, item in raw_files.items():
            if isinstance(item, dict):
                files[str(rel)] = SnapshotFileEntry(
                    rel_path=str(item.get("rel_path", rel)),
                    mtime_ns=int(item.get("mtime_ns", 0)),
                    size=int(item.get("size", 0)),
                    sha256=str(item.get("sha256", "")),
                    tokens=int(item.get("tokens", 0)),
                    content=str(item.get("content", "")),
                )
        raw_order = data.get("module_cold_order") or {}
        order = {str(k): [str(p) for p in v] for k, v in raw_order.items() if isinstance(v, list)}
        raw_mod_commits = data.get("module_git_commits") or {}
        mod_commits = (
            {str(k): str(v) for k, v in raw_mod_commits.items()}
            if isinstance(raw_mod_commits, dict)
            else {}
        )
        return cls(
            version=int(data.get("version", 1)),
            workspace_path=str(data.get("workspace_path", "")),
            repo_hash=str(data.get("repo_hash", "")),
            baseline_mtime_ns=int(data.get("baseline_mtime_ns", 0)),
            created_at=str(data.get("created_at", "")),
            baseline_git_commit=str(data.get("baseline_git_commit", "")),
            repo_tree_text=str(data.get("repo_tree_text", "")),
            shared_base_files=[str(p) for p in (data.get("shared_base_files") or [])],
            module_cold_order=order,
            files=files,
            module_git_commits=mod_commits,
        )


@dataclass
class DiffOverlayResult:
    layer4_text: str
    layer4_tokens: int
    modified_files: list[str] = field(default_factory=list)
    added_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    file_token_breakdown: list[dict[str, Any]] = field(default_factory=list)
    diff_engine: str = "none"  # none | git | difflib | mixed
    fallback_files: list[str] = field(default_factory=list)


def get_snapshot_path(workspace_path: str | Path, data_dir: str | Path | None = None) -> Path:
    repo_hash = compute_repo_hash(workspace_path)
    return get_data_dir(data_dir) / "state" / repo_hash / "baseline_snapshot.json.gz"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def snapshot_known_files(snapshot: BaselineSnapshot | None) -> dict[str, tuple[int, int, int]] | None:
    """Return cached (mtime_ns, size, tokens) lookup map for scan_workspace, or None."""
    return snapshot.known_files_map() if snapshot is not None else None


def _build_repo_tree_text(scan: ScanResult) -> str:
    from codescope.prompt_builder import build_compact_repo_tree

    return build_compact_repo_tree(scan)


def _run_git_cmd(workspace_root: Path, args: list[str], *, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes] | None:
    if not (workspace_root / ".git").exists():
        return None
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        return subprocess.run(
            ["git", *_SAFE_GIT_FLAGS, *args],
            cwd=str(workspace_root),
            capture_output=True,
            timeout=timeout,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _detect_clean_git_commit(workspace_root: Path) -> str:
    """Return HEAD commit SHA only if workspace is a clean git repo (zero writes to .git)."""
    st = _run_git_cmd(workspace_root, ["status", "--porcelain", "-uall"], timeout=5.0)
    if st is None or st.returncode != 0 or st.stdout.strip():
        return ""
    head = _run_git_cmd(workspace_root, ["rev-parse", "HEAD"], timeout=5.0)
    if head is None or head.returncode != 0:
        return ""
    return head.stdout.decode("utf-8", errors="replace").strip()


def build_baseline_snapshot(plan: ShardPlan, scan: ScanResult) -> BaselineSnapshot:
    """Capture a sanitized, byte-frozen baseline snapshot for all files in a ShardPlan."""
    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}
    shared_files = sorted(rel for rel in plan.shared_base_files if rel in by_rel)
    shared_set = set(shared_files)

    module_cold_order: dict[str, list[str]] = {}
    for shard in plan.shards:
        mod_files = [f for f in shard_file_map.get(shard.module_id, []) if f.rel_path not in shared_set]
        mod_files.sort(key=lambda f: (f.mtime_ns, f.rel_path))
        module_cold_order[shard.module_id] = [f.rel_path for f in mod_files]

    entries: dict[str, SnapshotFileEntry] = {}
    for sf in scan.files:
        try:
            content = read_sanitized_file(sf.abs_path)
        except OSError:
            continue
        entries[sf.rel_path] = SnapshotFileEntry(
            rel_path=sf.rel_path,
            mtime_ns=sf.mtime_ns,
            size=sf.size,
            sha256=_sha256_text(content),
            tokens=sf.tokens,
            content=content,
        )

    return BaselineSnapshot(
        workspace_path=str(scan.workspace_root),
        repo_hash=plan.repo_hash,
        baseline_mtime_ns=plan.baseline_mtime_ns,
        created_at=plan.created_at,
        baseline_git_commit=_detect_clean_git_commit(scan.workspace_root),
        repo_tree_text=_build_repo_tree_text(scan),
        shared_base_files=shared_files,
        module_cold_order=module_cold_order,
        files=entries,
    )


def save_baseline_snapshot(snapshot: BaselineSnapshot, data_dir: str | Path | None = None) -> Path:
    path = get_snapshot_path(snapshot.workspace_path, data_dir=data_dir)
    lock_path = path.parent / ".state.lock"
    encoded = json.dumps(snapshot.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6) as gz:
        gz.write(encoded)
    payload = buf.getvalue()

    with repo_file_lock(lock_path):
        atomic_write_bytes(path, payload, lock_path=lock_path)
        try:
            st = path.stat()
            key = str(path)
            with _SNAPSHOT_CACHE_LOCK:
                if len(_SNAPSHOT_CACHE) >= _SNAPSHOT_CACHE_MAX and key not in _SNAPSHOT_CACHE:
                    _SNAPSHOT_CACHE.pop(next(iter(_SNAPSHOT_CACHE)))
                _SNAPSHOT_CACHE[key] = (st.st_mtime_ns, st.st_size, snapshot)
        except OSError:
            pass
    return path


def load_baseline_snapshot(
    workspace_path: str | Path,
    data_dir: str | Path | None = None,
    *,
    bypass_cache: bool = False,
) -> BaselineSnapshot | None:
    path = get_snapshot_path(workspace_path, data_dir=data_dir)
    if not path.is_file():
        return None
    try:
        st = path.stat()
    except OSError:
        return None

    key = str(path)
    if not bypass_cache:
        with _SNAPSHOT_CACHE_LOCK:
            cached = _SNAPSHOT_CACHE.get(key)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return cached[2]

    lock_path = path.parent / ".state.lock"
    try:
        with repo_file_lock(lock_path):
            raw_bytes = read_bytes_with_retry(path, lock_path=lock_path)
            st = path.stat()
        data = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
        snap = BaselineSnapshot.from_dict(data)
    except Exception as exc:
        logger.debug("Failed to load baseline snapshot %s: %s", path, exc)
        return None

    with _SNAPSHOT_CACHE_LOCK:
        if len(_SNAPSHOT_CACHE) >= _SNAPSHOT_CACHE_MAX and key not in _SNAPSHOT_CACHE:
            _SNAPSHOT_CACHE.pop(next(iter(_SNAPSHOT_CACHE)))
        _SNAPSHOT_CACHE[key] = (st.st_mtime_ns, st.st_size, snap)
    return snap


def _split_git_diff_by_file(diff_text: str) -> dict[str, str]:
    """Split a multi-file `git diff` output into {rel_path: section_text}."""
    sections: dict[str, str] = {}
    if not diff_text.strip():
        return sections
    chunks = re.split(r"(?m)^(?=diff --git )", diff_text)
    for chunk in chunks:
        c = chunk.strip()
        if not c.startswith("diff --git "):
            continue
        first_line = c.splitlines()[0]
        # Handle both unquoted `diff --git a/path b/path` and quoted paths
        m = re.match(r'^diff --git (?:"a/(.+?)"|a/(.+?)) (?:"b/(.+?)"|b/(.+?))$', first_line)
        if not m:
            continue
        rel_b = (m.group(3) or m.group(4) or "").replace("\\", "/")
        rel_a = (m.group(1) or m.group(2) or "").replace("\\", "/")
        key = rel_b or rel_a
        if key:
            sections[key] = c
    return sections


def _find_enclosing_function_bounds(lines: list[str], start_idx: int, end_idx: int) -> tuple[int, int]:
    """Heuristically expand [start_idx, end_idx) to the enclosing function/class block."""
    n = len(lines)
    if n == 0:
        return start_idx, end_idx

    func_start = start_idx
    header_indent: int | None = None
    for i in range(min(start_idx, n - 1), -1, -1):
        line = lines[i]
        if len(line) > _FUNC_HEADER_MAX_LINE_LEN:
            continue
        if _FUNC_HEADER_RE.match(line):
            func_start = i
            header_indent = len(line) - len(line.lstrip(" \t"))
            break

    if header_indent is None:
        return start_idx, end_idx

    func_end = max(end_idx, func_start + 1)
    for j in range(func_end, n):
        line = lines[j]
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        if indent <= header_indent and (
            (len(line) <= _FUNC_HEADER_MAX_LINE_LEN and _FUNC_HEADER_RE.match(line))
            or stripped.startswith("@")
            or (indent == 0 and not stripped.startswith((")", "]", "}", "else", "elif", "except", "finally", "catch")))
        ):
            break
        func_end = j + 1
    return func_start, func_end


def _python_unified_diff(rel_path: str, old_text: str, new_text: str, *, context_lines: int) -> str:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=context_lines,
        )
    )
    return "".join(diff_lines).strip()


def _map_old_index_to_new(
    opcodes: list[tuple[str, int, int, int, int]],
    old_idx: int,
    *,
    is_end: bool = False,
) -> int:
    """Map an exact line index in old_lines to its corresponding line index in new_lines."""
    if not opcodes:
        return 0
    if not is_end and old_idx <= opcodes[0][1]:
        return opcodes[0][3]

    total = len(opcodes)
    for idx, (tag, a1, a2, b1, b2) in enumerate(opcodes):
        if a1 <= old_idx <= a2:
            if tag == "equal":
                mapped = b1 + (old_idx - a1)
            elif tag == "insert":
                mapped = b2 if is_end else b1
            else:
                mapped = b1 if old_idx == a1 else b2

            if is_end and old_idx == a2:
                cur = idx + 1
                while (
                    cur < total
                    and opcodes[cur][0] == "insert"
                    and opcodes[cur][1] == old_idx
                    and opcodes[cur][2] == old_idx
                ):
                    mapped = opcodes[cur][4]
                    cur += 1
            return mapped

    if old_idx < opcodes[0][1]:
        return opcodes[0][3]
    return opcodes[-1][4]


def _python_function_context_diff(
    rel_path: str,
    old_text: str,
    new_text: str,
    *,
    fallback_context_lines: int,
    max_function_lines: int,
) -> tuple[str, bool]:
    """Generate a function-context unified diff in pure Python, falling back to -U N if oversized."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    # Copy opcodes BEFORE get_grouped_opcodes(), which mutates SequenceMatcher.opcodes in-place!
    all_opcodes = list(sm.get_opcodes())
    groups = list(sm.get_grouped_opcodes(n=fallback_context_lines))
    if not groups:
        return "", False

    # Expand and merge old_lines spans first, then map exact corresponding new_lines spans via opcodes
    old_spans: list[tuple[int, int]] = []
    old_len = len(old_lines)
    for grp in groups:
        i1, i2 = grp[0][1], grp[-1][2]
        if i1 == i2 == old_len:
            fi1, fi2 = i1, i2
        else:
            fi1, fi2 = _find_enclosing_function_bounds(old_lines, i1, i2)
        if old_spans and fi1 <= old_spans[-1][1]:
            old_spans[-1] = (old_spans[-1][0], max(old_spans[-1][1], fi2))
        else:
            old_spans.append((fi1, fi2))

    # Guarantee pure-insert hunks appended at EOF are always represented
    if all_opcodes and all_opcodes[-1][0] == "insert" and all_opcodes[-1][1] == all_opcodes[-1][2] == old_len:
        if not old_spans or old_spans[-1][1] < old_len:
            old_spans.append((old_len, old_len))

    out: list[str] = [f"--- a/{rel_path}\n", f"+++ b/{rel_path}\n"]
    for fi1, fi2 in old_spans:
        ej1 = _map_old_index_to_new(all_opcodes, fi1, is_end=False)
        ej2 = _map_old_index_to_new(all_opcodes, fi2, is_end=True)
        sub_old = old_lines[fi1:fi2]
        sub_new = new_lines[ej1:ej2]
        sub_sm = difflib.SequenceMatcher(None, sub_old, sub_new, autojunk=False)
        body: list[str] = []
        old_cnt = 0
        new_cnt = 0
        for tag, a1, a2, b1, b2 in sub_sm.get_opcodes():
            if tag == "equal":
                for ln in sub_old[a1:a2]:
                    body.append(" " + ln if ln.endswith("\n") else " " + ln + "\n")
                old_cnt += a2 - a1
                new_cnt += b2 - b1
            elif tag in ("replace", "delete"):
                for ln in sub_old[a1:a2]:
                    body.append("-" + ln if ln.endswith("\n") else "-" + ln + "\n")
                old_cnt += a2 - a1
                if tag == "replace":
                    for ln in sub_new[b1:b2]:
                        body.append("+" + ln if ln.endswith("\n") else "+" + ln + "\n")
                    new_cnt += b2 - b1
            elif tag == "insert":
                for ln in sub_new[b1:b2]:
                    body.append("+" + ln if ln.endswith("\n") else "+" + ln + "\n")
                new_cnt += b2 - b1
        old_start = fi1 if old_cnt == 0 else fi1 + 1
        new_start = ej1 if new_cnt == 0 else ej1 + 1
        out.append(f"@@ -{old_start},{old_cnt} +{new_start},{new_cnt} @@\n")
        out.extend(body)

    rendered = "".join(out).strip()
    if max_function_lines > 0 and len(rendered.splitlines()) > max_function_lines:
        return _python_unified_diff(rel_path, old_text, new_text, context_lines=fallback_context_lines), True
    return rendered, False


def _batch_rel_paths(
    rel_paths: list[str],
    *,
    max_paths: int = _GIT_DIFF_BATCH_MAX_PATHS,
    max_chars: int = _GIT_DIFF_BATCH_MAX_CHARS,
) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for rel in rel_paths:
        cost = len(rel) + 3
        if current and (len(current) >= max_paths or current_chars + cost > max_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(rel)
        current_chars += cost
    if current:
        batches.append(current)
    return batches


def _git_diff_for_files(
    workspace_root: Path,
    baseline_commit: str,
    rel_paths: list[str],
    context_cfg: ContextConfig,
) -> tuple[dict[str, str], list[str]]:
    """Run batched git diff against baseline_commit with per-file -W -> -U N safety fallback."""
    if not baseline_commit or not rel_paths:
        return {}, []

    want_func = context_cfg.diff_context_mode == "function"
    u_flag = f"-U{context_cfg.diff_unified_lines}"
    primary_flag = "-W" if want_func else u_flag

    sections: dict[str, str] = {}
    for batch in _batch_rel_paths(rel_paths):
        proc = _run_git_cmd(
            workspace_root,
            ["diff", "--no-color", "--no-ext-diff", "--no-textconv", primary_flag, baseline_commit, "--", *batch],
            timeout=15.0,
        )
        if proc is None or proc.returncode != 0:
            continue
        raw_text = proc.stdout.decode("utf-8", errors="replace")
        sections.update(_split_git_diff_by_file(raw_text))

    fallback_files: list[str] = []

    if want_func and context_cfg.diff_max_function_lines > 0:
        oversized = [
            rel
            for rel, sec in sections.items()
            if len(sec.splitlines()) > context_cfg.diff_max_function_lines
        ]
        if oversized:
            for batch in _batch_rel_paths(oversized):
                fb_proc = _run_git_cmd(
                    workspace_root,
                    ["diff", "--no-color", "--no-ext-diff", "--no-textconv", u_flag, baseline_commit, "--", *batch],
                    timeout=15.0,
                )
                if fb_proc is not None and fb_proc.returncode == 0:
                    fb_sections = _split_git_diff_by_file(fb_proc.stdout.decode("utf-8", errors="replace"))
                    for rel in batch:
                        if rel in fb_sections:
                            sections[rel] = fb_sections[rel]
                            fallback_files.append(rel)

    sanitized: dict[str, str] = {}
    for rel, sec in sections.items():
        if is_secret_file(rel):
            continue
        redacted, _ = redact_secrets(sec)
        sanitized[rel] = redacted
    return sanitized, fallback_files


def _contains_secret_marker(text: str) -> bool:
    return "[REDACTED_SECRET]" in text or "PRIVATE KEY" in text


def compute_module_diff_overlay(
    plan: ShardPlan,
    scan: ScanResult,
    snapshot: BaselineSnapshot,
    module_id: str,
    context_cfg: ContextConfig,
) -> DiffOverlayResult:
    """Compute Layer 4 diff overlay (modified diffs + new files + deleted markers) scoped to module_id."""
    shard_file_map = resolve_shard_files(plan, scan)
    by_rel: dict[str, ScannedFile] = {f.rel_path: f for f in scan.files}

    base_mod_paths = set(snapshot.module_cold_order.get(module_id, [])) | set(snapshot.shared_base_files)
    curr_mod_paths = {f.rel_path for f in shard_file_map.get(module_id, [])} | {
        rel for rel in snapshot.shared_base_files if rel in by_rel
    }

    deleted_files = sorted(rel for rel in base_mod_paths if rel not in by_rel and not is_secret_file(rel))
    added_files = sorted(
        rel
        for rel in curr_mod_paths
        if (rel not in base_mod_paths or rel not in snapshot.files)
        and rel in by_rel
        and not is_secret_file(rel)
    )

    # Detect truly modified files via fast (mtime_ns, size) check + sha256 verification
    modified_pairs: list[tuple[str, str, str]] = []  # (rel, old_content, new_content)
    for rel in sorted(base_mod_paths & set(by_rel.keys())):
        if is_secret_file(rel):
            continue
        entry = snapshot.files.get(rel)
        sf = by_rel[rel]
        if entry is None:
            added_files.append(rel)
            continue
        if sf.mtime_ns == entry.mtime_ns and sf.size == entry.size:
            continue
        try:
            new_content = read_sanitized_file(sf.abs_path)
        except OSError:
            continue
        if _sha256_text(new_content) != entry.sha256:
            modified_pairs.append((rel, entry.content, new_content))

    added_files = sorted(set(added_files))
    modified_rels = [rel for rel, _, _ in modified_pairs]

    if not modified_rels and not added_files and not deleted_files:
        empty_text = "[LAYER 4: INCREMENTAL DIFF OVERLAY]\n(no changes since baseline)"
        return DiffOverlayResult(
            layer4_text=empty_text,
            layer4_tokens=0,
            diff_engine="none",
        )

    secret_bearing_rels = {
        rel
        for rel, old_text, new_text in modified_pairs
        if _contains_secret_marker(old_text) or _contains_secret_marker(new_text)
    }
    git_candidate_rels = [rel for rel in modified_rels if rel not in secret_bearing_rels]

    shared_set = set(snapshot.shared_base_files)
    mod_commit = (
        snapshot.module_git_commits[module_id]
        if module_id in snapshot.module_git_commits
        else snapshot.baseline_git_commit
    )
    rels_by_commit: dict[str, list[str]] = {}
    for rel in git_candidate_rels:
        base_commit = snapshot.baseline_git_commit if rel in shared_set else mod_commit
        if base_commit:
            rels_by_commit.setdefault(base_commit, []).append(rel)

    git_sections: dict[str, str] = {}
    fallback_files: list[str] = []
    for base_commit, group_rels in rels_by_commit.items():
        secs, fbs = _git_diff_for_files(
            scan.workspace_root,
            base_commit,
            group_rels,
            context_cfg,
        )
        git_sections.update(secs)
        fallback_files.extend(fbs)

    used_git = False
    used_difflib = False
    diff_blocks: list[str] = []
    file_breakdown: list[dict[str, Any]] = []

    for rel, old_text, new_text in modified_pairs:
        sec = None if rel in secret_bearing_rels else git_sections.get(rel)
        if sec:
            used_git = True
            diff_text = sec
        else:
            used_difflib = True
            if context_cfg.diff_context_mode == "function":
                diff_text, fell_back = _python_function_context_diff(
                    rel,
                    old_text,
                    new_text,
                    fallback_context_lines=context_cfg.diff_unified_lines,
                    max_function_lines=context_cfg.diff_max_function_lines,
                )
                if fell_back:
                    fallback_files.append(rel)
            else:
                diff_text = _python_unified_diff(
                    rel, old_text, new_text, context_lines=context_cfg.diff_unified_lines
                )
            diff_text, _ = redact_secrets(diff_text)

        if diff_text:
            diff_blocks.append(diff_text)
            file_breakdown.append(
                {"path": rel, "status": "modified", "tokens": estimate_tokens(diff_text)}
            )

    mode_label = (
        f"function-context (-W, max {context_cfg.diff_max_function_lines} lines -> -U{context_cfg.diff_unified_lines})"
        if context_cfg.diff_context_mode == "function"
        else f"unified (-U{context_cfg.diff_unified_lines})"
    )
    sections_out: list[str] = [f"[LAYER 4: INCREMENTAL DIFF OVERLAY ({mode_label})]"]
    if diff_blocks:
        sections_out.append("\n\n".join(diff_blocks))

    if added_files:
        new_blocks = ["[NEW FILES ADDED SINCE BASELINE]"]
        for rel in added_files:
            try:
                content = read_sanitized_file(by_rel[rel].abs_path)
            except OSError:
                continue
            block = f"=== NEW FILE: {rel} ===\n{content}"
            new_blocks.append(block)
            file_breakdown.append({"path": rel, "status": "added", "tokens": estimate_tokens(block)})
        if len(new_blocks) > 1:
            sections_out.append("\n\n".join(new_blocks))

    if deleted_files:
        del_lines = ["[DELETED FILES SINCE BASELINE]"]
        for rel in deleted_files:
            del_lines.append(f"- {rel} (deleted; ignore baseline copy in Layer 2/3)")
            file_breakdown.append({"path": rel, "status": "deleted", "tokens": 12})
        sections_out.append("\n".join(del_lines))

    layer4_text = "\n\n".join(sections_out)
    layer4_tokens = estimate_tokens(layer4_text)

    if used_git and used_difflib:
        engine = "mixed"
    elif used_git:
        engine = "git"
    elif used_difflib:
        engine = "difflib"
    else:
        engine = "git" if (mod_commit or snapshot.baseline_git_commit) else "difflib"

    return DiffOverlayResult(
        layer4_text=layer4_text,
        layer4_tokens=layer4_tokens,
        modified_files=modified_rels,
        added_files=added_files,
        deleted_files=deleted_files,
        file_token_breakdown=file_breakdown,
        diff_engine=engine,
        fallback_files=sorted(set(fallback_files)),
    )


def evaluate_rebase_needed(
    cold_tokens: int,
    shared_tokens: int,
    layer4_tokens: int,
    context_cfg: ContextConfig,
) -> tuple[bool, str]:
    """Check whether Layer 4 diff overlay exceeds configured auto-rebase thresholds."""
    if context_cfg.update_mode != "diff_overlay" or not context_cfg.auto_rebase_enabled:
        return False, ""
    if layer4_tokens <= 0:
        return False, ""

    baseline_tokens = max(1, cold_tokens + shared_tokens)
    ratio = layer4_tokens / baseline_tokens

    reasons: list[str] = []
    if context_cfg.auto_rebase_max_tokens > 0 and layer4_tokens > context_cfg.auto_rebase_max_tokens:
        reasons.append(f"diff={layer4_tokens:,} tok > {context_cfg.auto_rebase_max_tokens:,}")
    if context_cfg.auto_rebase_max_ratio > 0 and ratio > context_cfg.auto_rebase_max_ratio:
        reasons.append(f"ratio={ratio * 100:.1f}% > {context_cfg.auto_rebase_max_ratio * 100:.0f}%")

    if reasons:
        return True, "; ".join(reasons)
    return False, ""


def _rebuild_plan_preserving_summaries(
    old_plan: ShardPlan,
    scan: ScanResult,
    cfg: CodeScopeConfig,
    data_dir: str | Path | None,
) -> tuple[ShardPlan, BaselineSnapshot]:
    """Rebase snapshot & refresh shard metadata WITHOUT re-bin-packing or renaming module_ids."""
    max_file_mtime = max((f.mtime_ns for f in scan.files), default=0)
    new_baseline_mtime_ns = max(time.time_ns(), max_file_mtime, old_plan.baseline_mtime_ns + 1)
    shared_base_files, shared_base_tokens = select_shared_base(scan.files, old_plan.shared_base_max_tokens)

    cloned_shards = [
        ShardSpec(
            module_id=s.module_id,
            name=s.name,
            dirs=list(s.dirs),
            globs=list(s.globs),
            is_test=s.is_test,
            is_catchall=s.is_catchall,
            summary=s.summary,
            baseline_file_count=s.baseline_file_count,
            baseline_tokens=s.baseline_tokens,
        )
        for s in old_plan.shards
    ]
    new_plan = ShardPlan(
        version=old_plan.version,
        workspace_path=old_plan.workspace_path,
        repo_hash=old_plan.repo_hash,
        baseline_mtime_ns=new_baseline_mtime_ns,
        created_at=datetime.now(timezone.utc).isoformat(),
        target_tokens=old_plan.target_tokens,
        max_tokens=old_plan.max_tokens,
        shared_base_max_tokens=old_plan.shared_base_max_tokens,
        separate_tests=old_plan.separate_tests,
        shared_base_files=shared_base_files,
        shared_base_tokens=shared_base_tokens,
        shards=cloned_shards,
    )
    shard_file_map = resolve_shard_files(new_plan, scan)
    for shard in new_plan.shards:
        mod_files = shard_file_map.get(shard.module_id, [])
        shard.baseline_file_count = len(mod_files)
        shard.baseline_tokens = sum(f.tokens for f in mod_files)

    # Persist in strict safe order: snapshot FIRST, then shards.json
    new_snapshot = build_baseline_snapshot(new_plan, scan)
    save_baseline_snapshot(new_snapshot, data_dir=data_dir)
    save_shard_plan(new_plan, data_dir=data_dir)
    return new_plan, new_snapshot


def _rebase_modules_preserving_others(
    old_plan: ShardPlan,
    old_snapshot: BaselineSnapshot,
    scan: ScanResult,
    rebase_module_ids: set[str],
    data_dir: str | Path | None,
) -> tuple[ShardPlan, BaselineSnapshot]:
    """Rebase only targeted modules' cold baselines while keeping Layer 1-3 byte-identical for other modules."""
    max_file_mtime = max((f.mtime_ns for f in scan.files), default=0)
    new_baseline_mtime_ns = max(time.time_ns(), max_file_mtime, old_plan.baseline_mtime_ns + 1)
    now_iso = datetime.now(timezone.utc).isoformat()

    cloned_shards = [
        ShardSpec(
            module_id=s.module_id,
            name=s.name,
            dirs=list(s.dirs),
            globs=list(s.globs),
            is_test=s.is_test,
            is_catchall=s.is_catchall,
            summary=s.summary,
            baseline_file_count=s.baseline_file_count,
            baseline_tokens=s.baseline_tokens,
        )
        for s in old_plan.shards
    ]
    new_plan = ShardPlan(
        version=old_plan.version,
        workspace_path=old_plan.workspace_path,
        repo_hash=old_plan.repo_hash,
        baseline_mtime_ns=new_baseline_mtime_ns,
        created_at=now_iso,
        target_tokens=old_plan.target_tokens,
        max_tokens=old_plan.max_tokens,
        shared_base_max_tokens=old_plan.shared_base_max_tokens,
        separate_tests=old_plan.separate_tests,
        shared_base_files=list(old_plan.shared_base_files),
        shared_base_tokens=old_plan.shared_base_tokens,
        shards=cloned_shards,
    )

    shared_set = set(old_snapshot.shared_base_files)
    shard_file_map = resolve_shard_files(new_plan, scan)
    new_module_cold_order = {k: list(v) for k, v in old_snapshot.module_cold_order.items()}
    new_files = dict(old_snapshot.files)
    new_module_git_commits = dict(old_snapshot.module_git_commits)
    clean_commit = _detect_clean_git_commit(scan.workspace_root)

    removed_candidates: set[str] = set()
    for shard in new_plan.shards:
        mod_id = shard.module_id
        if mod_id not in rebase_module_ids:
            continue
        removed_candidates.update(new_module_cold_order.get(mod_id, []))
        mod_all_files = shard_file_map.get(mod_id, [])
        mod_exclusive = [f for f in mod_all_files if f.rel_path not in shared_set]
        mod_exclusive.sort(key=lambda f: (f.mtime_ns, f.rel_path))

        new_order: list[str] = []
        for sf in mod_exclusive:
            try:
                content = read_sanitized_file(sf.abs_path)
            except OSError:
                continue
            new_files[sf.rel_path] = SnapshotFileEntry(
                rel_path=sf.rel_path,
                mtime_ns=sf.mtime_ns,
                size=sf.size,
                sha256=_sha256_text(content),
                tokens=sf.tokens,
                content=content,
            )
            new_order.append(sf.rel_path)

        new_module_cold_order[mod_id] = new_order
        new_module_git_commits[mod_id] = clean_commit
        shard.baseline_file_count = len(mod_all_files)
        shard.baseline_tokens = sum(f.tokens for f in mod_all_files)

    referenced_paths: set[str] = set(shared_set)
    for paths in new_module_cold_order.values():
        referenced_paths.update(paths)
    for rel in removed_candidates:
        if rel not in referenced_paths:
            new_files.pop(rel, None)

    new_snapshot = BaselineSnapshot(
        version=old_snapshot.version,
        workspace_path=old_snapshot.workspace_path,
        repo_hash=old_snapshot.repo_hash,
        baseline_mtime_ns=new_baseline_mtime_ns,
        created_at=now_iso,
        baseline_git_commit=old_snapshot.baseline_git_commit,
        repo_tree_text=old_snapshot.repo_tree_text,
        shared_base_files=list(old_snapshot.shared_base_files),
        module_cold_order=new_module_cold_order,
        files=new_files,
        module_git_commits=new_module_git_commits,
    )

    # Persist in strict safe order: snapshot FIRST, then shards.json
    save_baseline_snapshot(new_snapshot, data_dir=data_dir)
    save_shard_plan(new_plan, data_dir=data_dir)
    return new_plan, new_snapshot


def _collect_rebase_decisions(
    plan: ShardPlan,
    scan: ScanResult,
    snapshot: BaselineSnapshot,
    target_ids: list[str],
    context_cfg: ContextConfig,
) -> tuple[list[str], list[str], bool]:
    """Evaluate all target modules for auto-rebase and detect whether shared-base changes require full rebase."""
    valid_ids = {s.module_id for s in plan.shards}
    shared_set = set(snapshot.shared_base_files)
    shared_tok = estimate_tokens(snapshot.repo_tree_text) + sum(
        snapshot.files[rel].tokens for rel in snapshot.shared_base_files if rel in snapshot.files
    )

    rebase_ids: list[str] = []
    seen: set[str] = set()
    reasons: list[str] = []
    escalate_full = False

    for mod_id in target_ids:
        if mod_id not in valid_ids or mod_id in seen:
            continue
        seen.add(mod_id)
        cold_tok = sum(
            snapshot.files[rel].tokens
            for rel in snapshot.module_cold_order.get(mod_id, [])
            if rel in snapshot.files
        )
        overlay = compute_module_diff_overlay(plan, scan, snapshot, mod_id, context_cfg)
        needed, reason = evaluate_rebase_needed(cold_tok, shared_tok, overlay.layer4_tokens, context_cfg)
        if not needed:
            continue

        rebase_ids.append(mod_id)
        reasons.append(f"module={mod_id} ({reason})")

        if shared_set and overlay.file_token_breakdown:
            shared_delta_tokens = sum(
                int(item.get("tokens", 0))
                for item in overlay.file_token_breakdown
                if item.get("path") in shared_set
            )
            if shared_delta_tokens > 0:
                total_breakdown_tokens = sum(int(item.get("tokens", 0)) for item in overlay.file_token_breakdown)
                has_module_exclusive_delta = any(
                    item.get("path") not in shared_set for item in overlay.file_token_breakdown
                )
                header_overhead = max(0, overlay.layer4_tokens - total_breakdown_tokens)
                residual_shared_tokens = shared_delta_tokens + header_overhead
                residual_needed, _ = evaluate_rebase_needed(
                    cold_tok, shared_tok, residual_shared_tokens, context_cfg
                )
                if residual_needed or not has_module_exclusive_delta:
                    escalate_full = True

    return rebase_ids, reasons, escalate_full


def ensure_baseline_snapshot(
    workspace_path: str | Path,
    plan: ShardPlan,
    scan: ScanResult,
    *,
    data_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> BaselineSnapshot:
    """Load matching baseline snapshot or build & persist a fresh one for plan."""
    if not force_rebuild:
        snap = load_baseline_snapshot(workspace_path, data_dir=data_dir)
        if snap is not None and snap.baseline_mtime_ns == plan.baseline_mtime_ns:
            return snap
    snap = build_baseline_snapshot(plan, scan)
    save_baseline_snapshot(snap, data_dir=data_dir)
    return snap


def prepare_workspace_context(
    workspace_path: str | Path,
    plan: ShardPlan,
    scan: ScanResult,
    cfg: CodeScopeConfig,
    *,
    data_dir: str | Path | None = None,
    module_ids: list[str] | None = None,
    allow_auto_rebase: bool = True,
) -> tuple[ShardPlan, BaselineSnapshot | None, bool, str]:
    """Ensure snapshot exists for diff_overlay mode and run local/full auto-rebase under repo lock if exceeded."""
    if cfg.context.update_mode != "diff_overlay":
        return plan, None, False, ""

    snapshot = ensure_baseline_snapshot(workspace_path, plan, scan, data_dir=data_dir)
    if not allow_auto_rebase or not cfg.context.auto_rebase_enabled:
        return plan, snapshot, False, ""

    target_ids = module_ids if module_ids is not None else [s.module_id for s in plan.shards]
    rebase_ids, _, _ = _collect_rebase_decisions(plan, scan, snapshot, target_ids, cfg.context)
    if not rebase_ids:
        return plan, snapshot, False, ""

    lock_path = get_snapshot_path(workspace_path, data_dir=data_dir).parent / ".state.lock"
    with repo_file_lock(lock_path):
        latest_plan = load_shard_plan(workspace_path, data_dir=data_dir) or plan
        latest_snap = load_baseline_snapshot(workspace_path, data_dir=data_dir, bypass_cache=True)
        if latest_snap is None or latest_snap.baseline_mtime_ns != latest_plan.baseline_mtime_ns:
            latest_snap = ensure_baseline_snapshot(
                workspace_path, latest_plan, scan, data_dir=data_dir, force_rebuild=True
            )

        locked_target_ids = module_ids if module_ids is not None else [s.module_id for s in latest_plan.shards]
        locked_rebase_ids, locked_reasons, locked_escalate_full = _collect_rebase_decisions(
            latest_plan, scan, latest_snap, locked_target_ids, cfg.context
        )
        if not locked_rebase_ids:
            return latest_plan, latest_snap, False, ""

        reason_summary = "; ".join(locked_reasons)
        if locked_escalate_full:
            full_reason = f"full rebase: {reason_summary}"
            logger.info("Auto-rebasing full CodeScope baseline for %s: %s", workspace_path, full_reason)
            new_plan, new_snap = _rebuild_plan_preserving_summaries(latest_plan, scan, cfg, data_dir)
            return new_plan, new_snap, True, full_reason

        local_reason = f"local rebase: {reason_summary}"
        logger.info(
            "Auto-rebasing local CodeScope modules %s for %s: %s",
            locked_rebase_ids,
            workspace_path,
            local_reason,
        )
        new_plan, new_snap = _rebase_modules_preserving_others(
            latest_plan, latest_snap, scan, set(locked_rebase_ids), data_dir
        )
        return new_plan, new_snap, True, local_reason
