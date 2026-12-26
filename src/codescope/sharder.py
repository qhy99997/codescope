"""Top-down directory bin-packing sharder with shared base detection and state persistence."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codescope import get_data_dir
from codescope.config import ShardingConfig
from codescope.fs_atomic import atomic_write_text, read_text_with_retry
from codescope.scanner import ScannedFile, ScanResult, scan_workspace

_ROOT_SHARED_NAMES: frozenset[str] = frozenset(
    {
        "readme.md",
        "readme.txt",
        "architecture.md",
        "design.md",
        "agents.md",
        "claude.md",
        "pyproject.toml",
        "package.json",
        "cargo.toml",
        "go.mod",
        "tsconfig.json",
        "makefile",
        "cmakelists.txt",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "project.godot",
        "pubspec.yaml",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)

_CONTRACT_DIRS: frozenset[str] = frozenset(
    {
        "types",
        "schemas",
        "schema",
        "contracts",
        "contract",
        "proto",
        "protos",
        "interfaces",
        "interface",
        "idl",
    }
)

_SHARED_DIRS: frozenset[str] = frozenset(
    {
        "shared",
        "common",
    }
)

_CONTRACT_EXTENSIONS: tuple[str, ...] = (
    ".proto",
    ".graphql",
    ".gql",
    ".d.ts",
)

_CONTRACT_FILENAMES: frozenset[str] = frozenset(
    {
        "openapi.yaml",
        "openapi.yml",
        "openapi.json",
        "swagger.yaml",
        "swagger.yml",
        "swagger.json",
    }
)

_CONTRACT_STEMS: frozenset[str] = frozenset(
    {
        "types",
        "type",
        "schema",
        "schemas",
        "contracts",
        "contract",
        "interfaces",
        "interface",
        "constants",
        "enums",
        "api_types",
        "models",
    }
)


@dataclass
class ShardSpec:
    module_id: str
    name: str
    dirs: list[str]
    globs: list[str]
    is_test: bool = False
    is_catchall: bool = False
    summary: str = ""
    baseline_file_count: int = 0
    baseline_tokens: int = 0


@dataclass
class ShardPlan:
    workspace_path: str
    repo_hash: str
    baseline_mtime_ns: int
    created_at: str
    target_tokens: int
    max_tokens: int
    shared_base_max_tokens: int
    separate_tests: bool
    shared_base_files: list[str] = field(default_factory=list)
    shared_base_tokens: int = 0
    shards: list[ShardSpec] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardPlan:
        shards = [ShardSpec(**item) for item in data.get("shards", [])]
        return cls(
            version=int(data.get("version", 1)),
            workspace_path=str(data["workspace_path"]),
            repo_hash=str(data["repo_hash"]),
            baseline_mtime_ns=int(data["baseline_mtime_ns"]),
            created_at=str(data.get("created_at", "")),
            target_tokens=int(data.get("target_tokens", 180000)),
            max_tokens=int(data.get("max_tokens", 260000)),
            shared_base_max_tokens=int(data.get("shared_base_max_tokens", 20000)),
            separate_tests=bool(data.get("separate_tests", True)),
            shared_base_files=list(data.get("shared_base_files", [])),
            shared_base_tokens=int(data.get("shared_base_tokens", 0)),
            shards=shards,
        )


def compute_repo_hash(workspace_path: str | Path) -> str:
    resolved = str(Path(workspace_path).expanduser().resolve())
    normalized = os.path.normcase(resolved).replace("\\", "/").rstrip("/")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def get_shards_state_path(workspace_path: str | Path, data_dir: str | Path | None = None) -> Path:
    repo_hash = compute_repo_hash(workspace_path)
    return get_data_dir(data_dir) / "state" / repo_hash / "shards.json"


def _slugify(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", raw.strip().lower()).strip("-")
    return cleaned or "core"


def _shared_base_tier(sf: ScannedFile) -> int | None:
    if sf.is_test:
        return None
    posix = sf.rel_path
    parts = posix.split("/")
    filename = parts[-1]
    lower_name = filename.lower()

    if len(parts) == 1 and lower_name in _ROOT_SHARED_NAMES:
        return 0
    if lower_name in _CONTRACT_FILENAMES or any(lower_name.endswith(ext) for ext in _CONTRACT_EXTENSIONS):
        return 1
    lower_dirs = [p.lower() for p in parts[:-1]]
    if any(d in _CONTRACT_DIRS for d in lower_dirs):
        return 1
    stem = Path(lower_name).stem
    if stem in _CONTRACT_STEMS and len(parts) <= 3:
        return 2
    if any(d in _SHARED_DIRS for d in lower_dirs):
        return 3
    return None


def select_shared_base(files: list[ScannedFile], max_tokens: int) -> tuple[list[str], int]:
    if max_tokens <= 0:
        return [], 0
    candidates: list[tuple[int, str, ScannedFile]] = []
    for sf in files:
        tier = _shared_base_tier(sf)
        if tier is not None:
            candidates.append((tier, sf.rel_path, sf))
    candidates.sort(key=lambda item: (item[0], item[1]))

    selected: list[str] = []
    used_tokens = 0
    for _, rel_path, sf in candidates:
        if sf.tokens > max_tokens:
            continue
        if used_tokens + sf.tokens > max_tokens:
            continue
        selected.append(rel_path)
        used_tokens += sf.tokens

    selected.sort()
    return selected, used_tokens


@dataclass
class _DirNode:
    path: str
    direct_files: list[ScannedFile] = field(default_factory=list)
    children: dict[str, _DirNode] = field(default_factory=dict)
    total_tokens: int = 0


@dataclass
class _PackUnit:
    dir_path: str
    globs: list[str]
    files: list[ScannedFile]
    tokens: int
    part_index: int = 0


def _build_dir_tree(files: list[ScannedFile]) -> _DirNode:
    root = _DirNode(path="")
    for sf in files:
        parts = sf.rel_path.split("/")
        node = root
        for idx, part in enumerate(parts[:-1]):
            child_path = "/".join(parts[: idx + 1])
            child = node.children.get(part)
            if child is None:
                child = _DirNode(path=child_path)
                node.children[part] = child
            node = child
        node.direct_files.append(sf)

    def _accumulate(node: _DirNode) -> int:
        node.direct_files.sort(key=lambda f: f.rel_path)
        total = sum(f.tokens for f in node.direct_files)
        for child in node.children.values():
            total += _accumulate(child)
        node.total_tokens = total
        return total

    _accumulate(root)
    return root


def _chunk_direct_files(
    dir_path: str,
    files: list[ScannedFile],
    target_tokens: int,
    max_tokens: int,
) -> list[_PackUnit]:
    if not files:
        return []
    direct_glob = f"{dir_path}/*" if dir_path else "*"
    total = sum(f.tokens for f in files)
    if total <= max_tokens:
        return [_PackUnit(dir_path=dir_path or ".", globs=[direct_glob], files=list(files), tokens=total)]

    units: list[_PackUnit] = []
    chunk: list[ScannedFile] = []
    chunk_tokens = 0
    for sf in files:
        if chunk and chunk_tokens + sf.tokens > target_tokens:
            units.append(
                _PackUnit(
                    dir_path=dir_path or ".",
                    globs=[f.rel_path for f in chunk],
                    files=list(chunk),
                    tokens=chunk_tokens,
                    part_index=len(units),
                )
            )
            chunk = []
            chunk_tokens = 0
        chunk.append(sf)
        chunk_tokens += sf.tokens

    if chunk:
        globs = [f.rel_path for f in chunk]
        globs.append(direct_glob)
        units.append(
            _PackUnit(
                dir_path=dir_path or ".",
                globs=globs,
                files=list(chunk),
                tokens=chunk_tokens,
                part_index=len(units),
            )
        )
    return units


def _decompose_node(
    node: _DirNode,
    target_tokens: int,
    max_tokens: int,
    *,
    is_root: bool = False,
) -> list[_PackUnit]:
    if node.total_tokens == 0:
        return []

    if not is_root and node.total_tokens <= max_tokens:
        all_files: list[ScannedFile] = []

        def _collect(n: _DirNode) -> None:
            all_files.extend(n.direct_files)
            for c in sorted(n.children.values(), key=lambda x: x.path):
                _collect(c)

        _collect(node)
        return [
            _PackUnit(
                dir_path=node.path,
                globs=[f"{node.path}/**"],
                files=all_files,
                tokens=node.total_tokens,
            )
        ]

    # Root with total_tokens <= target_tokens stays unified unless empty
    if is_root and node.total_tokens <= target_tokens:
        units: list[_PackUnit] = []
        if node.direct_files:
            units.append(
                _PackUnit(
                    dir_path=".",
                    globs=["*"],
                    files=list(node.direct_files),
                    tokens=sum(f.tokens for f in node.direct_files),
                )
            )
        for child in sorted(node.children.values(), key=lambda x: x.path):
            units.extend(_decompose_node(child, target_tokens, max_tokens, is_root=False))
        return units

    units = []
    if node.direct_files:
        units.extend(_chunk_direct_files(node.path, node.direct_files, target_tokens, max_tokens))
    for child in sorted(node.children.values(), key=lambda x: x.path):
        units.extend(_decompose_node(child, target_tokens, max_tokens, is_root=False))
    return units


def _pack_units(
    units: list[_PackUnit],
    target_tokens: int,
    max_tokens: int,
) -> list[list[_PackUnit]]:
    if not units:
        return []
    ordered = sorted(units, key=lambda u: (u.dir_path, u.part_index))
    bins: list[list[_PackUnit]] = []
    current: list[_PackUnit] = []
    current_tokens = 0

    for unit in ordered:
        if current and current_tokens + unit.tokens > target_tokens:
            bins.append(current)
            current = [unit]
            current_tokens = unit.tokens
        else:
            current.append(unit)
            current_tokens += unit.tokens
    if current:
        bins.append(current)

    # Merge a tiny trailing bin into its neighbor if within max_tokens
    if len(bins) >= 2:
        last_tokens = sum(u.tokens for u in bins[-1])
        prev_tokens = sum(u.tokens for u in bins[-2])
        if last_tokens < target_tokens * 0.25 and prev_tokens + last_tokens <= max_tokens:
            bins[-2].extend(bins[-1])
            bins.pop()

    return bins


def _build_heuristic_summary(
    dirs: list[str],
    files: list[ScannedFile],
    is_test: bool,
    dir_tokens: dict[str, int] | None = None,
) -> str:
    if not files:
        return "兜底模块，暂未包含源码文件。"
    ext_counts: dict[str, int] = {}
    for sf in files:
        ext = Path(sf.rel_path).suffix.lower() or "text"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    top_exts = ", ".join(k for k, _ in sorted(ext_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3])
    ranked_dirs = (
        sorted(dirs, key=lambda d: (-dir_tokens.get(d, 0), d))
        if dir_tokens
        else dirs
    )
    dir_preview = ", ".join(ranked_dirs[:2]) + (f" 等{len(ranked_dirs)}目录" if len(ranked_dirs) > 2 else "")
    prefix = "测试套件" if is_test else "业务模块"
    summary = f"{prefix}({dir_preview})，含{len(files)}个文件({top_exts})"
    return summary[:60]


def _derive_module_id(
    dirs: list[str],
    is_test: bool,
    used_ids: set[str],
    idx: int,
    dir_tokens: dict[str, int] | None = None,
) -> tuple[str, str]:
    if is_test:
        base = "tests"
        display = "Tests"
    else:
        non_root = [d for d in dirs if d != "."]
        if not non_root:
            base = "root"
            display = "Root"
        elif len(non_root) == 1:
            base = _slugify(non_root[0])
            display = non_root[0]
        else:
            # Find common prefix if any, else pick the heaviest-token directory as primary label
            first_parts = non_root[0].split("/")
            common = first_parts[0]
            if all(d == common or d.startswith(common + "/") for d in non_root):
                base = _slugify(f"{common}-part-{idx + 1}") if _slugify(common) in used_ids else _slugify(common)
                display = f"{common} ({len(non_root)} dirs)"
            else:
                primary = (
                    max(non_root, key=lambda d: (dir_tokens.get(d, 0), d))
                    if dir_tokens
                    else non_root[0]
                )
                base = _slugify(primary)
                display = f"{primary} +{len(non_root) - 1}"

    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate, display


def build_shard_plan(
    scan: ScanResult,
    sharding_cfg: ShardingConfig,
    *,
    baseline_mtime_ns: int | None = None,
) -> ShardPlan:
    """Create a top-down directory bin-packed ShardPlan from a ScanResult."""
    target_tokens = sharding_cfg.target_tokens
    max_tokens = max(sharding_cfg.max_tokens, target_tokens)
    shared_base_max = sharding_cfg.shared_base_max_tokens
    separate_tests = sharding_cfg.separate_tests

    shared_base_files, shared_base_tokens = select_shared_base(scan.files, shared_base_max)

    if separate_tests:
        prod_files = [f for f in scan.files if not f.is_test]
        test_files = [f for f in scan.files if f.is_test]
    else:
        prod_files = list(scan.files)
        test_files = []

    shards: list[ShardSpec] = []
    used_ids: set[str] = set()

    # Build production shards
    if prod_files:
        tree = _build_dir_tree(prod_files)
        units = _decompose_node(tree, target_tokens, max_tokens, is_root=True)
        bins = _pack_units(units, target_tokens, max_tokens)

        for idx, bin_units in enumerate(bins):
            dirs = list(dict.fromkeys(u.dir_path for u in bin_units))
            dir_tokens: dict[str, int] = {}
            for u in bin_units:
                dir_tokens[u.dir_path] = dir_tokens.get(u.dir_path, 0) + u.tokens
            globs = list(dict.fromkeys(g for u in bin_units for g in u.globs))
            bin_files = [f for u in bin_units for f in u.files]
            tokens = sum(f.tokens for f in bin_files)
            module_id, name = _derive_module_id(dirs, False, used_ids, idx, dir_tokens=dir_tokens)
            shards.append(
                ShardSpec(
                    module_id=module_id,
                    name=name,
                    dirs=dirs,
                    globs=globs,
                    is_test=False,
                    is_catchall=False,
                    summary=_build_heuristic_summary(dirs, bin_files, False, dir_tokens=dir_tokens),
                    baseline_file_count=len(bin_files),
                    baseline_tokens=tokens,
                )
            )
    elif not test_files:
        used_ids.add("core")
        shards.append(
            ShardSpec(
                module_id="core",
                name="Core",
                dirs=["."],
                globs=["**"],
                is_test=False,
                is_catchall=True,
                summary="仓库主模块，暂未扫描到源码文件。",
                baseline_file_count=0,
                baseline_tokens=0,
            )
        )

    # Designate one non-test catch-all shard (prefer shard with root files, else smallest non-test shard)
    non_test_shards = [s for s in shards if not s.is_test]
    if non_test_shards:
        root_candidates = [s for s in non_test_shards if "." in s.dirs or "*" in s.globs]
        if root_candidates:
            root_candidates[0].is_catchall = True
        else:
            smallest = min(non_test_shards, key=lambda s: (s.baseline_tokens, s.module_id))
            smallest.is_catchall = True

    # Build separate test shard(s)
    if test_files:
        test_tree = _build_dir_tree(test_files)
        test_total = sum(f.tokens for f in test_files)
        if test_total <= max_tokens:
            test_dirs = sorted(
                dict.fromkeys(
                    f.rel_path.rsplit("/", 1)[0] if "/" in f.rel_path else "." for f in test_files
                )
            )
            test_globs = sorted(
                dict.fromkeys(
                    f"{d}/**" if d != "." else "*" for d in test_dirs
                )
            )
            module_id, name = _derive_module_id(test_dirs, True, used_ids, 0)
            shards.append(
                ShardSpec(
                    module_id=module_id,
                    name=name,
                    dirs=test_dirs,
                    globs=test_globs,
                    is_test=True,
                    is_catchall=not non_test_shards,
                    summary=_build_heuristic_summary(test_dirs, test_files, True),
                    baseline_file_count=len(test_files),
                    baseline_tokens=test_total,
                )
            )
        else:
            t_units = _decompose_node(test_tree, target_tokens, max_tokens, is_root=True)
            t_bins = _pack_units(t_units, target_tokens, max_tokens)
            for idx, bin_units in enumerate(t_bins):
                dirs = list(dict.fromkeys(u.dir_path for u in bin_units))
                globs = list(dict.fromkeys(g for u in bin_units for g in u.globs))
                bin_files = [f for u in bin_units for f in u.files]
                tokens = sum(f.tokens for f in bin_files)
                module_id, name = _derive_module_id(dirs, True, used_ids, idx)
                shards.append(
                    ShardSpec(
                        module_id=module_id,
                        name=f"Tests ({idx + 1})",
                        dirs=dirs,
                        globs=globs,
                        is_test=True,
                        is_catchall=(idx == 0 and not non_test_shards),
                        summary=_build_heuristic_summary(dirs, bin_files, True),
                        baseline_file_count=len(bin_files),
                        baseline_tokens=tokens,
                    )
                )

    max_file_mtime = max((f.mtime_ns for f in scan.files), default=0)
    resolved_baseline = baseline_mtime_ns if baseline_mtime_ns is not None else max(time.time_ns(), max_file_mtime)

    return ShardPlan(
        workspace_path=str(scan.workspace_root),
        repo_hash=compute_repo_hash(scan.workspace_root),
        baseline_mtime_ns=resolved_baseline,
        created_at=datetime.now(timezone.utc).isoformat(),
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        shared_base_max_tokens=shared_base_max,
        separate_tests=separate_tests,
        shared_base_files=shared_base_files,
        shared_base_tokens=shared_base_tokens,
        shards=shards,
    )


def _match_glob_specificity(rel_path: str, pattern: str) -> int:
    """Return specificity score (>0 if matched, 0 if not matched)."""
    pat = pattern.replace("\\", "/")
    if pat == rel_path:
        return 100_000 + len(pat)
    if pat == "**":
        return 1
    if pat == "*":
        return 50_000 if "/" not in rel_path else 0
    if pat.endswith("/**"):
        prefix = pat[:-3]
        if rel_path == prefix or rel_path.startswith(prefix + "/"):
            return 10_000 + len(prefix)
        return 0
    if pat.endswith("/*") and "*" not in pat[:-2]:
        prefix = pat[:-2]
        if "/" in rel_path and rel_path.rsplit("/", 1)[0] == prefix:
            return 50_000 + len(prefix)
        return 0
    if fnmatch.fnmatch(rel_path, pat):
        return 5_000 + len(pat)
    return 0


class _PoolGlobIndex:
    """O(1)/O(depth) indexed matcher preserving exact `_match_glob_specificity` semantics."""

    def __init__(self, pool: list[ShardSpec], fallback: ShardSpec) -> None:
        self.fallback = fallback
        self.exact: dict[str, tuple[int, ShardSpec]] = {}
        self.direct_dir: dict[str, tuple[int, ShardSpec]] = {}
        self.prefix_dir: dict[str, tuple[int, ShardSpec]] = {}
        self.wildcards: list[tuple[str, int, ShardSpec]] = []
        self.catchall_star: ShardSpec | None = None

        for shard in pool:
            for raw_pat in shard.globs:
                pat = raw_pat.replace("\\", "/")
                if pat == "**":
                    if self.catchall_star is None:
                        self.catchall_star = shard
                elif pat == "*":
                    score = 50_000
                    prev = self.direct_dir.get("")
                    if prev is None or score > prev[0]:
                        self.direct_dir[""] = (score, shard)
                elif pat.endswith("/**"):
                    prefix = pat[:-3]
                    score = 10_000 + len(prefix)
                    prev = self.prefix_dir.get(prefix)
                    if prev is None or score > prev[0]:
                        self.prefix_dir[prefix] = (score, shard)
                elif pat.endswith("/*") and "*" not in pat[:-2]:
                    prefix = pat[:-2]
                    score = 50_000 + len(prefix)
                    prev = self.direct_dir.get(prefix)
                    if prev is None or score > prev[0]:
                        self.direct_dir[prefix] = (score, shard)
                else:
                    # Always register literal exact match (score 100,000+len) so filenames
                    # containing `[`, `]`, or `?` (e.g. Next.js `app/posts/[id].tsx`) beat `dir/*`.
                    exact_score = 100_000 + len(pat)
                    prev = self.exact.get(pat)
                    if prev is None or exact_score > prev[0]:
                        self.exact[pat] = (exact_score, shard)
                    if any(ch in pat for ch in ("*", "?", "[")):
                        self.wildcards.append((pat, 5_000 + len(pat), shard))

    def match(self, rel_path: str) -> ShardSpec:
        # 1. Exact path match (score 100,000+) always dominates
        hit = self.exact.get(rel_path)
        if hit is not None:
            return hit[1]

        # 2. Direct directory match `dir/*` or root `*` (score 50,000+) dominates prefix/wildcards
        parent = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
        hit = self.direct_dir.get(parent)
        if hit is not None:
            return hit[1]

        # 3. Longest recursive prefix `dir/**` (score 10,000+len) dominates fnmatch/catchall
        if self.prefix_dir:
            cur = rel_path
            while cur:
                hit = self.prefix_dir.get(cur)
                if hit is not None:
                    return hit[1]
                if "/" not in cur:
                    break
                cur = cur.rsplit("/", 1)[0]

        # 4. Rare arbitrary fnmatch wildcards (score 5,000+len)
        if self.wildcards:
            best_shard: ShardSpec | None = None
            best_score = 0
            for pat, score, shard in self.wildcards:
                if pat == rel_path:
                    ex_score = 100_000 + len(pat)
                    if ex_score > best_score:
                        best_score = ex_score
                        best_shard = shard
                elif fnmatch.fnmatch(rel_path, pat) and score > best_score:
                    best_score = score
                    best_shard = shard
            if best_shard is not None:
                return best_shard

        if self.catchall_star is not None:
            return self.catchall_star
        return self.fallback


def resolve_shard_files(plan: ShardPlan, scan: ScanResult) -> dict[str, list[ScannedFile]]:
    """Dynamically map currently scanned files onto persisted shards using indexed glob specificity."""
    mapping: dict[str, list[ScannedFile]] = {s.module_id: [] for s in plan.shards}
    if not plan.shards:
        return mapping

    test_shards = [s for s in plan.shards if s.is_test]
    non_test_shards = [s for s in plan.shards if not s.is_test]
    catchall_shard = next((s for s in plan.shards if s.is_catchall), None) or (
        non_test_shards[-1] if non_test_shards else plan.shards[-1]
    )

    prod_pool = non_test_shards if non_test_shards else plan.shards
    prod_index = _PoolGlobIndex(prod_pool, catchall_shard)
    test_index = _PoolGlobIndex(test_shards, test_shards[0]) if (plan.separate_tests and test_shards) else None

    for sf in scan.files:
        idx = test_index if (test_index is not None and sf.is_test) else prod_index
        chosen = idx.match(sf.rel_path)
        mapping[chosen.module_id].append(sf)

    for files in mapping.values():
        files.sort(key=lambda f: f.rel_path)
    return mapping


def save_shard_plan(plan: ShardPlan, data_dir: str | Path | None = None) -> Path:
    path = get_shards_state_path(plan.workspace_path, data_dir=data_dir)
    lock_path = path.parent / ".state.lock"
    payload = json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, payload, encoding="utf-8", lock_path=lock_path)
    return path


def load_shard_plan(workspace_path: str | Path, data_dir: str | Path | None = None) -> ShardPlan | None:
    path = get_shards_state_path(workspace_path, data_dir=data_dir)
    if not path.is_file():
        return None
    lock_path = path.parent / ".state.lock"
    try:
        text = read_text_with_retry(path, encoding="utf-8", lock_path=lock_path)
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    try:
        data = json.loads(text)
        return ShardPlan.from_dict(data)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def list_persisted_shard_plans(data_dir: str | Path | None = None) -> list[ShardPlan]:
    state_root = get_data_dir(data_dir) / "state"
    if not state_root.is_dir():
        return []
    plans: list[ShardPlan] = []
    for shards_file in sorted(state_root.glob("*/shards.json")):
        try:
            text = read_text_with_retry(
                shards_file,
                encoding="utf-8",
                lock_path=shards_file.parent / ".state.lock",
            )
            data = json.loads(text)
            plans.append(ShardPlan.from_dict(data))
        except Exception:
            continue
    return plans


def ensure_shard_plan(
    workspace_path: str | Path,
    sharding_cfg: ShardingConfig,
    *,
    data_dir: str | Path | None = None,
    refresh: bool = False,
    ignore_globs: Sequence[str] | None = None,
) -> tuple[ShardPlan, ScanResult, bool]:
    """Load existing ShardPlan or build & persist a fresh one. Returns (plan, scan, rebuilt)."""
    from codescope.snapshot import (
        build_baseline_snapshot,
        load_baseline_snapshot,
        save_baseline_snapshot,
        snapshot_known_files,
    )

    existing_snap = load_baseline_snapshot(workspace_path, data_dir=data_dir)
    scan = scan_workspace(
        workspace_path,
        ignore_globs=ignore_globs,
        known_files=snapshot_known_files(existing_snap),
    )
    if not refresh:
        existing = load_shard_plan(workspace_path, data_dir=data_dir)
        if existing is not None:
            return existing, scan, False

    plan = build_shard_plan(scan, sharding_cfg)
    snapshot = build_baseline_snapshot(plan, scan)
    save_baseline_snapshot(snapshot, data_dir=data_dir)
    save_shard_plan(plan, data_dir=data_dir)
    return plan, scan, True
