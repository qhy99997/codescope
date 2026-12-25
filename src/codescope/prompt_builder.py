"""Strict 4-layer single-copy cache-stable prompt builder for module experts."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codescope.scanner import ScannedFile, ScanResult, read_sanitized_file
from codescope.sharder import ShardPlan, ShardSpec, resolve_shard_files
from codescope.tokenizer import estimate_tokens


@dataclass
class AssembledPrompt:
    module_id: str
    module_name: str
    layer1_system: str
    layer2_cold: str
    layer3_shared_base: str
    layer4_hot: str
    question: str
    messages: list[dict[str, str]]
    cold_files: list[str] = field(default_factory=list)
    shared_base_files: list[str] = field(default_factory=list)
    hot_files: list[str] = field(default_factory=list)
    system_tokens: int = 0
    cold_tokens: int = 0
    shared_base_tokens: int = 0
    hot_tokens: int = 0
    total_prompt_tokens_est: int = 0
    assemble_ms: float = 0.0
    over_budget: bool = False

    @property
    def prefix_1_2(self) -> str:
        """Byte-stable prefix covering Layer 1 (System) + Layer 2 (Cold Zone)."""
        return f"{self.layer1_system}\n\n{self.layer2_cold}"

    @property
    def prefix_1_2_3(self) -> str:
        """Byte-stable prefix covering Layer 1 + Layer 2 + Layer 3 (Shared Base)."""
        return f"{self.layer1_system}\n\n{self.layer2_cold}\n\n{self.layer3_shared_base}"


def get_git_dirty_files(workspace_root: Path) -> set[str]:
    """Return POSIX relative paths of modified, staged, or untracked git files."""
    if not (workspace_root / ".git").exists():
        return set()
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "-z", "-uall"],
            cwd=str(workspace_root),
            capture_output=True,
            timeout=5,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return set()

    if proc.returncode != 0 or not proc.stdout:
        return set()

    dirty: set[str] = set()
    entries = proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if len(entry) < 4:
            continue
        status = entry[:2].decode("utf-8", errors="replace")
        path_bytes = entry[3:]
        rel_path = path_bytes.decode("utf-8", errors="replace").replace("\\", "/").lstrip("./")
        if rel_path:
            dirty.add(rel_path)
        # Renamed/copied entries carry an extra NUL-terminated original path
        if ("R" in status or "C" in status) and idx < len(entries):
            old_rel = entries[idx].decode("utf-8", errors="replace").replace("\\", "/").lstrip("./")
            if old_rel:
                dirty.add(old_rel)
            idx += 1
    return dirty


def build_layer1_system_prompt(shard: ShardSpec) -> str:
    """Build immutable expert system prompt with zero dynamic/volatile fields."""
    globs_str = ", ".join(shard.globs)
    return (
        f"你是代码库模块专家，专职负责模块 `{shard.module_id}`（{shard.name}，覆盖规则：{globs_str}）。\n"
        "你的职责是基于上下文中提供的源码、共享契约与仓库目录树，精准回答主会话提出的业务与技术调查问题。\n\n"
        "回答纪律：\n"
        "1. 所有结论必须给出源码依据，明确标注 `相对路径` 及可直接检索的锚点（函数/类/常量、选择器/DOM ID、配置键或关键代码片段）；严禁编造未在上下文中出现的文件、行号或代码。\n"
        "2. 区分“已在本模块源码中证实的事实”与“需要其他模块进一步核实的推断”。\n"
        "3. 若工具列表提供只读 `rg_search`，仅在需要精确定位跨文件字面量或确认本模块未覆盖的调用点时调用，避免重复搜索。\n"
        "4. 回答末尾必须包含独立小节 `## 跨模块线索`，逐条列出涉及到的外部模块、路径或符号，便于主会话并发追查；若完全局限于本模块则明确说明无外部依赖线索。\n"
        "5. 保持简洁、结构化、直奔根因与调用链路。"
    )


def build_compact_repo_tree(scan: ScanResult) -> str:
    """Build a deterministic, metadata-free compact directory tree for Layer 3."""
    by_dir: dict[str, list[str]] = {}
    for sf in scan.files:
        if "/" in sf.rel_path:
            parent, name = sf.rel_path.rsplit("/", 1)
        else:
            parent, name = ".", sf.rel_path
        by_dir.setdefault(parent, []).append(name)

    lines = ["[REPOSITORY TREE]"]
    for directory in sorted(by_dir.keys()):
        names = sorted(by_dir[directory])
        lines.append(f"{directory}/: {', '.join(names)}")
    return "\n".join(lines)


def _render_file_section(header_tag: str, files: list[ScannedFile]) -> str:
    blocks = [f"[{header_tag}]"]
    if not files:
        blocks.append("(none)")
        return "\n".join(blocks)
    for sf in files:
        content = read_sanitized_file(sf.abs_path)
        blocks.append(f"=== FILE: {sf.rel_path} ===\n{content}")
    return "\n\n".join(blocks)


def _split_cold_hot(
    module_files: list[ScannedFile],
    baseline_mtime_ns: int,
    dirty_files: set[str],
) -> tuple[list[ScannedFile], list[ScannedFile]]:
    cold: list[ScannedFile] = []
    hot: list[ScannedFile] = []
    for sf in module_files:
        if sf.rel_path in dirty_files or sf.mtime_ns > baseline_mtime_ns:
            hot.append(sf)
        else:
            cold.append(sf)
    cold.sort(key=lambda f: (f.mtime_ns, f.rel_path))
    hot.sort(key=lambda f: (f.mtime_ns, f.rel_path))
    return cold, hot


def assemble_module_prompt(
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    question: str,
    *,
    dirty_files: set[str] | None = None,
    max_tokens: int | None = None,
) -> AssembledPrompt:
    """Assemble strict 4-layer single-copy cache-stable prompt for a target module."""
    start = time.perf_counter()
    shard = next((s for s in plan.shards if s.module_id == module_id), None)
    if shard is None:
        available = ", ".join(s.module_id for s in plan.shards)
        raise KeyError(f"Unknown module_id '{module_id}'. Available modules: [{available}]")

    if dirty_files is None:
        dirty_files = get_git_dirty_files(scan.workspace_root)

    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}

    # Shared Base files reside exclusively in Layer 3 so modifying shared contracts
    # never invalidates any module's Layer 2 Cold Zone, while preserving strict single-copy deduplication.
    dedup_shared: list[ScannedFile] = [
        by_rel[rel] for rel in sorted(plan.shared_base_files) if rel in by_rel
    ]
    shared_paths = {f.rel_path for f in dedup_shared}

    module_files = [
        f for f in shard_file_map.get(module_id, []) if f.rel_path not in shared_paths
    ]
    cold_files, hot_files = _split_cold_hot(module_files, plan.baseline_mtime_ns, dirty_files)

    # Layer 1: Immutable Expert System Prompt
    layer1 = build_layer1_system_prompt(shard)

    # Layer 2: Module Cold Zone (deterministic rel_path order)
    layer2 = _render_file_section("LAYER 2: MODULE COLD ZONE", cold_files)

    # Layer 3: Shared Base (compact repo tree + strictly deduplicated shared contracts)
    repo_tree = build_compact_repo_tree(scan)
    shared_files_block = _render_file_section("SHARED BASE CONTRACTS", dedup_shared)
    layer3 = f"[LAYER 3: SHARED BASE]\n{repo_tree}\n\n{shared_files_block}"

    # Layer 4: Module Hot Zone (sorted by mtime_ns ascending, then rel_path)
    layer4 = _render_file_section("LAYER 4: MODULE HOT ZONE", hot_files)

    user_content = f"{layer2}\n\n{layer3}\n\n{layer4}\n\n[QUESTION]\n{question.strip()}"
    messages = [
        {"role": "system", "content": layer1},
        {"role": "user", "content": user_content},
    ]

    sys_tokens = estimate_tokens(layer1)
    cold_tokens = estimate_tokens(layer2)
    shared_tokens = estimate_tokens(layer3)
    hot_tokens = estimate_tokens(layer4)
    q_tokens = estimate_tokens(question)
    total_est = sys_tokens + cold_tokens + shared_tokens + hot_tokens + q_tokens
    budget = max_tokens if max_tokens is not None else plan.max_tokens

    assemble_ms = (time.perf_counter() - start) * 1000.0
    return AssembledPrompt(
        module_id=shard.module_id,
        module_name=shard.name,
        layer1_system=layer1,
        layer2_cold=layer2,
        layer3_shared_base=layer3,
        layer4_hot=layer4,
        question=question,
        messages=messages,
        cold_files=[f.rel_path for f in cold_files],
        shared_base_files=[f.rel_path for f in dedup_shared],
        hot_files=[f.rel_path for f in hot_files],
        system_tokens=sys_tokens,
        cold_tokens=cold_tokens,
        shared_base_tokens=shared_tokens,
        hot_tokens=hot_tokens,
        total_prompt_tokens_est=total_est,
        assemble_ms=assemble_ms,
        over_budget=total_est > budget,
    )


def inspect_workspace_shards(
    plan: ShardPlan,
    scan: ScanResult,
    *,
    dirty_files: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute live Cold / Shared Base / Hot token breakdown per shard without reading file bodies."""
    if dirty_files is None:
        dirty_files = get_git_dirty_files(scan.workspace_root)

    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}
    tree_tokens = estimate_tokens(build_compact_repo_tree(scan))

    shared_paths = {rel for rel in plan.shared_base_files if rel in by_rel}
    shared_tokens = tree_tokens + sum(by_rel[rel].tokens for rel in shared_paths)

    rows: list[dict[str, Any]] = []
    for shard in plan.shards:
        raw_module_files = shard_file_map.get(shard.module_id, [])
        module_files = [f for f in raw_module_files if f.rel_path not in shared_paths]
        cold, hot = _split_cold_hot(module_files, plan.baseline_mtime_ns, dirty_files)
        cold_tokens = sum(f.tokens for f in cold)
        hot_tokens = sum(f.tokens for f in hot)
        total_tokens = cold_tokens + shared_tokens + hot_tokens
        rows.append(
            {
                "module_id": shard.module_id,
                "name": shard.name,
                "dirs": shard.dirs,
                "globs": shard.globs,
                "is_test": shard.is_test,
                "is_catchall": shard.is_catchall,
                "summary": shard.summary,
                "file_count": len(raw_module_files),
                "cold_file_count": len(cold),
                "hot_file_count": len(hot),
                "hot_files": [{"path": f.rel_path, "tokens": f.tokens} for f in hot],
                "cold_files_preview": [
                    {"path": f.rel_path, "tokens": f.tokens}
                    for f in sorted(cold, key=lambda x: (-x.tokens, x.rel_path))[:30]
                ],
                "cold_tokens": cold_tokens,
                "shared_base_tokens": shared_tokens,
                "hot_tokens": hot_tokens,
                "total_tokens": total_tokens,
                "target_tokens": plan.target_tokens,
                "max_tokens": plan.max_tokens,
                "over_target": total_tokens > plan.target_tokens,
                "over_budget": total_tokens > plan.max_tokens,
            }
        )
    return rows
