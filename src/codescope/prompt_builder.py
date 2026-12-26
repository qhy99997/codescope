"""Strict 4-layer single-copy cache-stable prompt builder for module experts."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codescope.config import ContextConfig
from codescope.scanner import ScannedFile, ScanResult, read_sanitized_file
from codescope.sharder import ShardPlan, ShardSpec, resolve_shard_files
from codescope.snapshot import BaselineSnapshot, compute_module_diff_overlay, evaluate_rebase_needed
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
    update_mode: str = "cold_hot"
    diff_engine: str = "cold_hot"
    modified_files: list[str] = field(default_factory=list)
    added_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    diff_fallback_files: list[str] = field(default_factory=list)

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
            [
                "git",
                "-c", "core.fsmonitor=false",
                "-c", "core.quotepath=false",
                "-c", "diff.external=",
                "-c", "diff.noprefix=false",
                "-c", "diff.mnemonicPrefix=false",
                "--literal-pathspecs",
                "status",
                "--porcelain",
                "-z",
                "-uall",
            ],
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
        rel_path = path_bytes.decode("utf-8", errors="replace").replace("\\", "/").removeprefix("./").lstrip("/")
        if rel_path:
            dirty.add(rel_path)
        # Renamed/copied entries carry an extra NUL-terminated original path
        if ("R" in status or "C" in status) and idx < len(entries):
            old_rel = entries[idx].decode("utf-8", errors="replace").replace("\\", "/").removeprefix("./").lstrip("/")
            if old_rel:
                dirty.add(old_rel)
            idx += 1
    return dirty


def build_layer1_system_prompt(
    shard: ShardSpec,
    *,
    context_cfg: ContextConfig | None = None,
) -> str:
    """Build immutable expert system prompt with zero dynamic/volatile fields."""
    globs_str = ", ".join(shard.globs)
    base = (
        f"你是代码库模块专家，专职负责模块 `{shard.module_id}`（{shard.name}，覆盖规则：{globs_str}）。\n"
        "你的职责是基于上下文中提供的源码、共享契约与仓库目录树，精准回答主会话提出的业务与技术调查问题。\n\n"
        "回答纪律：\n"
        "1. 所有结论必须给出源码依据，明确标注 `相对路径` 及可直接检索的锚点（函数/类/常量、选择器/DOM ID、配置键或关键代码片段）；严禁编造未在上下文中出现的文件、行号或代码。\n"
        "2. 区分“已在本模块源码中证实的事实”与“需要其他模块进一步核实的推断”。\n"
        "3. 若工具列表提供只读 `rg_search`，仅在需要精确定位跨文件字面量或确认本模块未覆盖的调用点时调用，避免重复搜索。\n"
        "4. 回答末尾必须包含独立小节 `## 跨模块线索`，逐条列出涉及到的外部模块、路径或符号，便于主会话并发追查；若完全局限于本模块则明确说明无外部依赖线索。\n"
        "5. 保持简洁、结构化、直奔根因与调用链路。"
    )
    if context_cfg is not None and context_cfg.update_mode == "diff_overlay":
        return (
            base
            + "\n\n上下文更新说明：\n"
            "- Layer 2 与 Layer 3 为冻结基线快照源码；Layer 4 为相对基线的增量 diff 补丁、新增文件全文及已删除文件清单。\n"
            "- 凡 Layer 4 中出现修改、删除或新增的文件，优先级严格高于 Layer 2/3 基线，必须以应用补丁后的最新代码状态作为唯一事实依据，不得沿用已被删除或修改的旧逻辑。"
        )
    return base


DEFAULT_MAX_REPO_TREE_TOKENS = 4_000


def build_compact_repo_tree(
    scan: ScanResult,
    *,
    max_tokens: int = DEFAULT_MAX_REPO_TREE_TOKENS,
) -> str:
    """Build a deterministic, token-bounded compact directory tree for Layer 3.

    Small/medium repos emit the full file listing verbatim; large repos progressively
    collapse bulky/deep directories and roll up deep subtrees so Layer 3 never blows up.
    """
    by_dir: dict[str, list[str]] = {}
    for sf in scan.files:
        if "/" in sf.rel_path:
            parent, name = sf.rel_path.rsplit("/", 1)
        else:
            parent, name = ".", sf.rel_path
        by_dir.setdefault(parent, []).append(name)

    sorted_dirs = sorted(by_dir.keys())
    for d in sorted_dirs:
        by_dir[d].sort()

    # Stage 0: full listing (exact legacy format when within budget)
    rendered: dict[str, str] = {d: f"{d}/: {', '.join(by_dir[d])}" for d in sorted_dirs}
    full_text = "\n".join(["[REPOSITORY TREE]", *(rendered[d] for d in sorted_dirs)])
    if max_tokens <= 0 or estimate_tokens(full_text) <= max_tokens:
        return full_text

    # Stage 1: progressively collapse deepest & longest directories into count + sample
    header = f"[REPOSITORY TREE (COMPACT, {len(scan.files)} files across {len(sorted_dirs)} dirs)]"
    line_tokens = {d: estimate_tokens(rendered[d]) for d in sorted_dirs}
    total_tok = estimate_tokens(header) + sum(line_tokens.values())

    def _dir_depth(d: str) -> int:
        return 0 if d == "." else d.count("/") + 1

    collapse_order = sorted(
        sorted_dirs,
        key=lambda d: (-_dir_depth(d), -line_tokens[d], d),
    )
    for d in collapse_order:
        if total_tok <= max_tokens:
            break
        names = by_dir[d]
        if len(names) <= 3:
            continue
        compact_line = f"{d}/: ({len(names)} files: {', '.join(names[:2])}, ...)"
        new_tok = estimate_tokens(compact_line)
        if new_tok < line_tokens[d]:
            total_tok -= line_tokens[d] - new_tok
            rendered[d] = compact_line
            line_tokens[d] = new_tok

    if total_tok <= max_tokens:
        return "\n".join([header, *(rendered[d] for d in sorted_dirs)])

    # Stage 2: roll up deep subtrees by stepping max_depth down 4 -> 3 -> 2 -> 1
    for max_depth in (4, 3, 2, 1):
        rolled_files: dict[str, int] = {}
        rolled_subdirs: dict[str, int] = {}
        kept_lines: dict[str, str] = {}
        for d in sorted_dirs:
            depth = _dir_depth(d)
            if depth <= max_depth:
                kept_lines[d] = rendered[d]
            else:
                parts = d.split("/")
                anc = "/".join(parts[:max_depth])
                rolled_files[anc] = rolled_files.get(anc, 0) + len(by_dir[d])
                rolled_subdirs[anc] = rolled_subdirs.get(anc, 0) + 1

        out_lines = [header]
        for key in sorted(set(kept_lines.keys()) | set(rolled_files.keys())):
            if key in kept_lines:
                out_lines.append(kept_lines[key])
            if key in rolled_files:
                out_lines.append(
                    f"{key}/**: ({rolled_files[key]} files across {rolled_subdirs[key]} subdirs)"
                )
        candidate = "\n".join(out_lines)
        if estimate_tokens(candidate) <= max_tokens:
            return candidate

    # Stage 3: hard floor for pathological repos with thousands of top-level dirs
    top_counts: dict[str, tuple[int, int]] = {}
    for d in sorted_dirs:
        top = "." if d == "." else d.split("/", 1)[0]
        fc, dc = top_counts.get(top, (0, 0))
        top_counts[top] = (fc + len(by_dir[d]), dc + 1)

    ranked_tops = sorted(top_counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
    final_lines = [header]
    used_tok = estimate_tokens(header) + 32
    omitted_dirs = 0
    omitted_files = 0
    for top, (fc, dc) in ranked_tops:
        line = f"{top}/**: ({fc} files across {dc} dirs)"
        lt = estimate_tokens(line)
        if used_tok + lt > max_tokens:
            omitted_dirs += dc
            omitted_files += fc
            continue
        final_lines.append(line)
        used_tok += lt
    if omitted_dirs > 0:
        final_lines.append(f"... ({omitted_files} more files across {omitted_dirs} dirs omitted for budget)")
    return "\n".join(final_lines)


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


def _render_snapshot_file_section(
    header_tag: str,
    rel_paths: list[str],
    snapshot: BaselineSnapshot,
) -> str:
    blocks = [f"[{header_tag}]"]
    entries = [snapshot.files[rel] for rel in rel_paths if rel in snapshot.files]
    if not entries:
        blocks.append("(none)")
        return "\n".join(blocks)
    for entry in entries:
        blocks.append(f"=== FILE: {entry.rel_path} ===\n{entry.content}")
    return "\n\n".join(blocks)


def assemble_module_prompt(
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    question: str,
    *,
    dirty_files: set[str] | None = None,
    max_tokens: int | None = None,
    context_cfg: ContextConfig | None = None,
    snapshot: BaselineSnapshot | None = None,
) -> AssembledPrompt:
    """Assemble 4-layer cache-stable prompt (frozen baseline + diff overlay, or legacy cold/hot migration)."""
    start = time.perf_counter()
    shard = next((s for s in plan.shards if s.module_id == module_id), None)
    if shard is None:
        available = ", ".join(s.module_id for s in plan.shards)
        raise KeyError(f"Unknown module_id '{module_id}'. Available modules: [{available}]")

    budget = max_tokens if max_tokens is not None else plan.max_tokens

    if context_cfg is not None and context_cfg.update_mode == "diff_overlay" and snapshot is not None:
        layer1 = build_layer1_system_prompt(shard, context_cfg=context_cfg)
        cold_paths = [rel for rel in snapshot.module_cold_order.get(module_id, []) if rel in snapshot.files]
        shared_paths = [rel for rel in snapshot.shared_base_files if rel in snapshot.files]

        layer2 = _render_snapshot_file_section("LAYER 2: MODULE COLD ZONE", cold_paths, snapshot)
        shared_files_block = _render_snapshot_file_section("SHARED BASE CONTRACTS", shared_paths, snapshot)
        layer3 = f"[LAYER 3: SHARED BASE]\n{snapshot.repo_tree_text}\n\n{shared_files_block}"

        overlay = compute_module_diff_overlay(plan, scan, snapshot, module_id, context_cfg)
        layer4 = overlay.layer4_text

        user_content = f"{layer2}\n\n{layer3}\n\n{layer4}\n\n[QUESTION]\n{question.strip()}"
        messages = [
            {"role": "system", "content": layer1},
            {"role": "user", "content": user_content},
        ]

        sys_tokens = estimate_tokens(layer1)
        cold_tokens = estimate_tokens(layer2)
        shared_tokens = estimate_tokens(layer3)
        hot_tokens = overlay.layer4_tokens
        q_tokens = estimate_tokens(question)
        total_est = sys_tokens + cold_tokens + shared_tokens + hot_tokens + q_tokens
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
            cold_files=cold_paths,
            shared_base_files=shared_paths,
            hot_files=overlay.modified_files + overlay.added_files,
            system_tokens=sys_tokens,
            cold_tokens=cold_tokens,
            shared_base_tokens=shared_tokens,
            hot_tokens=hot_tokens,
            total_prompt_tokens_est=total_est,
            assemble_ms=assemble_ms,
            over_budget=total_est > budget,
            update_mode="diff_overlay",
            diff_engine=overlay.diff_engine,
            modified_files=overlay.modified_files,
            added_files=overlay.added_files,
            deleted_files=overlay.deleted_files,
            diff_fallback_files=overlay.fallback_files,
        )

    if dirty_files is None:
        dirty_files = get_git_dirty_files(scan.workspace_root)

    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}

    # Shared Base files reside exclusively in Layer 3 so modifying shared contracts
    # never invalidates any module's Layer 2 Cold Zone, while preserving strict single-copy deduplication.
    dedup_shared: list[ScannedFile] = [
        by_rel[rel] for rel in sorted(plan.shared_base_files) if rel in by_rel
    ]
    shared_paths_set = {f.rel_path for f in dedup_shared}

    module_files = [
        f for f in shard_file_map.get(module_id, []) if f.rel_path not in shared_paths_set
    ]
    cold_files, hot_files = _split_cold_hot(module_files, plan.baseline_mtime_ns, dirty_files)

    # Layer 1: Immutable Expert System Prompt
    layer1 = build_layer1_system_prompt(shard, context_cfg=None)

    # Layer 2: Module Cold Zone (deterministic mtime_ns + rel_path order)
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
        update_mode="cold_hot",
        diff_engine="cold_hot",
    )


def inspect_workspace_shards(
    plan: ShardPlan,
    scan: ScanResult,
    *,
    dirty_files: set[str] | None = None,
    context_cfg: ContextConfig | None = None,
    snapshot: BaselineSnapshot | None = None,
) -> list[dict[str, Any]]:
    """Compute live Cold / Shared Base / Diff-or-Hot token breakdown per shard."""
    use_diff = context_cfg is not None and context_cfg.update_mode == "diff_overlay" and snapshot is not None
    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}

    if use_diff:
        assert context_cfg is not None and snapshot is not None
        shared_paths = [rel for rel in snapshot.shared_base_files if rel in snapshot.files]
        shared_tokens = estimate_tokens(snapshot.repo_tree_text) + sum(
            snapshot.files[rel].tokens for rel in shared_paths
        )
        rows: list[dict[str, Any]] = []
        for shard in plan.shards:
            cold_entries = [
                snapshot.files[rel]
                for rel in snapshot.module_cold_order.get(shard.module_id, [])
                if rel in snapshot.files
            ]
            cold_tokens = sum(e.tokens for e in cold_entries)
            overlay = compute_module_diff_overlay(plan, scan, snapshot, shard.module_id, context_cfg)
            diff_tokens = overlay.layer4_tokens
            total_tokens = cold_tokens + shared_tokens + diff_tokens
            baseline_tokens = max(1, cold_tokens + shared_tokens)
            diff_ratio = round(diff_tokens / baseline_tokens, 4) if diff_tokens > 0 else 0.0
            needs_rebase, rebase_reason = evaluate_rebase_needed(
                cold_tokens, shared_tokens, diff_tokens, context_cfg
            )
            raw_module_files = shard_file_map.get(shard.module_id, [])
            changed_count = len(overlay.modified_files) + len(overlay.added_files) + len(overlay.deleted_files)
            rows.append(
                {
                    "module_id": shard.module_id,
                    "name": shard.name,
                    "dirs": shard.dirs,
                    "globs": shard.globs,
                    "is_test": shard.is_test,
                    "is_catchall": shard.is_catchall,
                    "summary": shard.summary,
                    "update_mode": "diff_overlay",
                    "diff_engine": overlay.diff_engine,
                    "file_count": len(raw_module_files),
                    "cold_file_count": len(cold_entries),
                    "hot_file_count": changed_count,
                    "hot_files": overlay.file_token_breakdown,
                    "modified_files": overlay.modified_files,
                    "added_files": overlay.added_files,
                    "deleted_files": overlay.deleted_files,
                    "diff_fallback_files": overlay.fallback_files,
                    "cold_files_preview": [
                        {"path": e.rel_path, "tokens": e.tokens}
                        for e in sorted(cold_entries, key=lambda x: (-x.tokens, x.rel_path))[:30]
                    ],
                    "cold_tokens": cold_tokens,
                    "shared_base_tokens": shared_tokens,
                    "hot_tokens": diff_tokens,
                    "diff_tokens": diff_tokens,
                    "diff_ratio": diff_ratio,
                    "needs_rebase": needs_rebase,
                    "rebase_reason": rebase_reason,
                    "auto_rebase_max_tokens": context_cfg.auto_rebase_max_tokens,
                    "auto_rebase_max_ratio": context_cfg.auto_rebase_max_ratio,
                    "total_tokens": total_tokens,
                    "target_tokens": plan.target_tokens,
                    "max_tokens": plan.max_tokens,
                    "over_target": total_tokens > plan.target_tokens,
                    "over_budget": total_tokens > plan.max_tokens,
                }
            )
        return rows

    if dirty_files is None:
        dirty_files = get_git_dirty_files(scan.workspace_root)

    tree_tokens = estimate_tokens(build_compact_repo_tree(scan))
    shared_paths_set = {rel for rel in plan.shared_base_files if rel in by_rel}
    shared_tokens = tree_tokens + sum(by_rel[rel].tokens for rel in shared_paths_set)

    rows = []
    for shard in plan.shards:
        raw_module_files = shard_file_map.get(shard.module_id, [])
        module_files = [f for f in raw_module_files if f.rel_path not in shared_paths_set]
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
                "update_mode": "cold_hot",
                "diff_engine": "cold_hot",
                "file_count": len(raw_module_files),
                "cold_file_count": len(cold),
                "hot_file_count": len(hot),
                "hot_files": [{"path": f.rel_path, "tokens": f.tokens, "status": "hot"} for f in hot],
                "modified_files": [f.rel_path for f in hot],
                "added_files": [],
                "deleted_files": [],
                "diff_fallback_files": [],
                "cold_files_preview": [
                    {"path": f.rel_path, "tokens": f.tokens}
                    for f in sorted(cold, key=lambda x: (-x.tokens, x.rel_path))[:30]
                ],
                "cold_tokens": cold_tokens,
                "shared_base_tokens": shared_tokens,
                "hot_tokens": hot_tokens,
                "diff_tokens": 0,
                "diff_ratio": 0.0,
                "needs_rebase": False,
                "rebase_reason": "",
                "auto_rebase_max_tokens": context_cfg.auto_rebase_max_tokens if context_cfg else 20000,
                "auto_rebase_max_ratio": context_cfg.auto_rebase_max_ratio if context_cfg else 0.15,
                "total_tokens": total_tokens,
                "target_tokens": plan.target_tokens,
                "max_tokens": plan.max_tokens,
                "over_target": total_tokens > plan.target_tokens,
                "over_budget": total_tokens > plan.max_tokens,
            }
        )
    return rows
