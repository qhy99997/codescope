"""4-Way Context Update Benchmark: Cold/Hot Migration vs Frozen Baseline + Git Diff (-U3 / -W) vs Full-File Override.

Runs an identical realistic multi-step coding session on a real ~400K-token open-source repository
split into 2 balanced CodeScope production module experts (`pydantic` + `pydantic-internal`), comparing:

  1. A_cold_hot   : Current CodeScope 4-layer single-copy cold/hot migration
  2. B1_diff_u3   : Frozen L1-L3 baseline + scoped `git diff -U3` (+ untracked new files)
  3. B1_diff_func : Frozen L1-L3 baseline + scoped `git diff -W` (function context) (+ untracked new files)
  4. B2_override  : Frozen L1-L3 baseline + full-file `[OVERRIDE]` for modified/new files

Each strategy runs on an isolated git clone with its own natural Layer 1 system prompt (isolating
upstream KV prefix cache keys), applies the exact same AST-verified salted edits buried at ~50% depth
inside large real source files (1,200-3,300 lines), and evaluates both:
  - Objective accuracy (silent logic flip, cross-expert 3-hop diff, delete/flip/untracked exhaustion,
    re-edit + shared-base update, plus stale-code false-positive rate)
  - Real API KV prefix cache hit rate, uncached prompt tokens, prompt bloat, latency, and cost.

Usage:
    python bench/diff_vs_hot_bench.py --repo-dir <path/to/pydantic> --dry-run
    python bench/diff_vs_hot_bench.py --repo-dir <path/to/pydantic> --cooldown 6
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from codescope import get_plugin_root
from codescope.config import CodeScopeConfig, ShardingConfig, load_config
from codescope.llm_client import _chat_completions_url, _post_completion, extract_usage
from codescope.prompt_builder import (
    assemble_module_prompt,
    build_compact_repo_tree,
    build_layer1_system_prompt,
    get_git_dirty_files,
)
from codescope.scanner import ScanResult, is_secret_file, read_sanitized_file, redact_secrets, scan_workspace
from codescope.sharder import ShardPlan, ShardSpec, build_shard_plan, resolve_shard_files
from codescope.telemetry import compute_cost_metrics
from codescope.tokenizer import estimate_tokens

PYDANTIC_400K_IGNORE_GLOBS: list[str] = [
    "tests/**",
    "docs/**",
    "pydantic-core/src/**",
    "pydantic-core/tests/**",
    "pydantic-core/benches/**",
    "pydantic-core/wasm-preview/**",
    "pydantic-core/.cargo/**",
    "pydantic-core/Cargo.*",
    "pydantic-core/README.md",
    "pydantic-core/Makefile",
    ".github/**",
    ".agents/**",
    ".hyperlint/**",
    "ci/**",
    "release/**",
    "scripts/**",
    "HISTORY.md",
]

STRATEGIES: tuple[str, ...] = (
    "A_cold_hot",
    "B1_diff_u3",
    "B1_diff_func",
    "B2_override",
)

STRATEGY_LABELS: dict[str, str] = {
    "A_cold_hot": "A: 冷热迁移 (当前单副本)",
    "B1_diff_u3": "B1: 冻结基线 + git diff -U3",
    "B1_diff_func": "B1-W: 冻结基线 + git diff -W",
    "B2_override": "B2: 冻结基线 + 末尾整文件覆盖",
}


@dataclass
class ScenarioParams:
    tag: str
    tag_upper: str
    # T1: silent boundary flip inside 3,323-line pydantic/json_schema.py
    t1_old_fast_limit: int
    t1_old_warn_min: int
    t1_old_block_min: int
    t1_new_strict_gt: int
    t1_v2_escalate_gt: int
    t1_probe_depth_1: int  # triggers new strict branch in Step 1, reverts to PASS_STD in Step 4
    t1_probe_depth_2: int  # used to trigger deleted fast_path branch
    t1_probe_depth_v2: int  # triggers ESCALATE_V2 in Step 4
    # T2: cross-expert 3-hop chain
    t2_old_seed: int
    t2_old_offset: int
    t2_new_seed: int
    t2_new_offset: int
    t2_old_mul: int
    t2_old_add: int
    t2_new_mul: int
    t2_new_sub: int
    t2_old_bonus: int
    t2_expected_weight: int
    t2_expected_final: int
    # T4: shared base pyproject.toml
    t4_old_budget: int
    t4_new_budget: int


@dataclass
class FrozenModuleBaseline:
    module_id: str
    layer1_system: str
    layer2_cold: str
    layer3_shared_base: str
    baseline_files: set[str]
    cold_tokens: int
    shared_tokens: int
    prefix_1_2_3: str


@dataclass
class BuiltStrategyPrompt:
    strategy: str
    module_id: str
    messages: list[dict[str, str]]
    prefix_1_2_3: str
    cold_tokens: int
    shared_tokens: int
    layer4_tokens: int
    total_tokens_est: int
    assemble_ms: float
    layer4_preview: str


@dataclass
class CallRecord:
    strategy: str
    step_id: str
    title: str
    module_id: str
    is_warmup: bool
    ok: bool
    score: float
    details: dict[str, Any]
    cold_tokens_est: int
    shared_tokens_est: int
    layer4_tokens_est: int
    total_tokens_est: int
    common_prefix_ratio_vs_prev: float
    prompt_tokens: int
    cached_tokens: int
    uncached_tokens: int
    cache_hit_rate: float
    completion_tokens: int
    assemble_ms: float
    llm_ms: float
    total_ms: float
    estimated_cost: float
    saved_cost: float
    currency: str
    error_message: str = ""
    answer_excerpt: str = ""


def _run_git(repo: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        timeout=30,
        creationflags=creationflags,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {err}")
    return proc


def _generate_params(seed: int) -> ScenarioParams:
    rng = random.Random(seed)
    adjs = ["falcon", "onyx", "cedar", "topaz", "linnet", "spruce", "cobalt", "jasper"]
    tag = f"{rng.choice(adjs)}_{rng.randint(100, 999)}"
    tag_upper = tag.upper()

    # Deterministic, collision-free T2 math: every stale/partial-patch formula yields a different integer
    t2_old_seed = 7
    t2_old_offset = 4
    t2_new_seed = rng.choice([11, 13, 14])
    t2_new_offset = rng.choice([6, 7])
    t2_old_mul, t2_old_add = 3, 5
    t2_new_mul, t2_new_sub = 4, 3
    t2_old_bonus = 10
    expected_weight = t2_new_seed * t2_new_mul - t2_new_sub
    expected_final = expected_weight - t2_new_offset * 2

    # Assert partial-patch formulas cannot collide with true answer
    stale_all_old = (t2_old_seed * t2_old_mul + t2_old_add) - t2_old_offset + t2_old_bonus
    stale_new_seed_old_chain = (t2_new_seed * t2_old_mul + t2_old_add) - t2_new_offset + t2_old_bonus
    stale_new_hop2_old_hop3 = expected_weight - t2_new_offset + t2_old_bonus
    stale_old_hop2_new_hop3 = (t2_new_seed * t2_old_mul + t2_old_add) - t2_new_offset * 2
    assert expected_final not in {
        stale_all_old,
        stale_new_seed_old_chain,
        stale_new_hop2_old_hop3,
        stale_old_hop2_new_hop3,
    }, "T2 answer collided with a stale formula"

    return ScenarioParams(
        tag=tag,
        tag_upper=tag_upper,
        t1_old_fast_limit=12,
        t1_old_warn_min=18,
        t1_old_block_min=26,
        t1_new_strict_gt=14,
        t1_v2_escalate_gt=20,
        t1_probe_depth_1=15,
        t1_probe_depth_2=10,
        t1_probe_depth_v2=22,
        t2_old_seed=t2_old_seed,
        t2_old_offset=t2_old_offset,
        t2_new_seed=t2_new_seed,
        t2_new_offset=t2_new_offset,
        t2_old_mul=t2_old_mul,
        t2_old_add=t2_old_add,
        t2_new_mul=t2_new_mul,
        t2_new_sub=t2_new_sub,
        t2_old_bonus=t2_old_bonus,
        t2_expected_weight=expected_weight,
        t2_expected_final=expected_final,
        t4_old_budget=5,
        t4_new_budget=rng.choice([19, 23, 27]),
    )


def _insert_python_block_at_fraction(file_path: Path, block: str, *, fraction: float = 0.50) -> int:
    """Safely insert a top-level Python block near `fraction` depth using AST top-level boundaries."""
    src = file_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(file_path))
    lines = src.splitlines(keepends=True)
    target_line = max(1, int(len(lines) * fraction))

    candidates = [
        node.end_lineno
        for node in tree.body
        if getattr(node, "end_lineno", None) is not None and not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    insert_after = min(candidates, key=lambda ln: abs(ln - target_line)) if candidates else len(lines)
    new_src = "".join(lines[:insert_after]) + "\n\n" + block.strip() + "\n\n" + "".join(lines[insert_after:])
    # Validate syntax strictly
    ast.parse(new_src, filename=str(file_path))
    file_path.write_text(new_src, encoding="utf-8")
    return insert_after


def _replace_exact_in_file(file_path: Path, old: str, new: str, *, parse_python: bool = True) -> None:
    src = file_path.read_text(encoding="utf-8")
    if old not in src:
        raise RuntimeError(f"Target snippet not found in {file_path}")
    updated = src.replace(old, new, 1)
    if parse_python:
        ast.parse(updated, filename=str(file_path))
    file_path.write_text(updated, encoding="utf-8")


def _build_t1_baseline_block(p: ScenarioParams) -> str:
    return f'''def evaluate_schema_guard_{p.tag}(depth: int, is_strict: bool, mode: str) -> str:
    """Evaluate schema nesting guard policy for {p.tag}."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "fast_path" and depth <= {p.t1_old_fast_limit}:
        return "ALLOW_FAST_{p.tag_upper}"
    # Intermediate diagnostic normalization (unrelated to threshold decision)
    trace_level = 0
    if normalized_mode in ("strict", "audit"):
        trace_level = 2
    elif normalized_mode == "fast_path":
        trace_level = 1
    effective_depth = depth
    if effective_depth < 0:
        effective_depth = 0
    audit_bucket = "high" if effective_depth >= 10 else "low"
    _diagnostic_tuple = (normalized_mode, trace_level, audit_bucket, is_strict)
    if _diagnostic_tuple[0] == "__never__":
        return "UNREACHABLE_{p.tag_upper}"
    if effective_depth >= {p.t1_old_warn_min} and not is_strict:
        return "WARN_SOFT_{p.tag_upper}"
    if effective_depth >= {p.t1_old_block_min}:
        return "BLOCK_HARD_{p.tag_upper}"
    return "PASS_STD_{p.tag_upper}"'''


def _build_t1_step1_block(p: ScenarioParams) -> str:
    # Silent surgical edit across two separated hunks inside a realistic 25-line function (NO hint comments!)
    return f'''def evaluate_schema_guard_{p.tag}(depth: int, is_strict: bool, mode: str) -> str:
    """Evaluate schema nesting guard policy for {p.tag}."""
    normalized_mode = mode.strip().lower()
    # Intermediate diagnostic normalization (unrelated to threshold decision)
    trace_level = 0
    if normalized_mode in ("strict", "audit"):
        trace_level = 2
    elif normalized_mode == "fast_path":
        trace_level = 1
    effective_depth = depth
    if effective_depth < 0:
        effective_depth = 0
    audit_bucket = "high" if effective_depth >= 10 else "low"
    _diagnostic_tuple = (normalized_mode, trace_level, audit_bucket, is_strict)
    if _diagnostic_tuple[0] == "__never__":
        return "UNREACHABLE_{p.tag_upper}"
    if effective_depth > {p.t1_new_strict_gt} and effective_depth < {p.t1_old_block_min}:
        return "REJECT_STRICT_{p.tag_upper}"
    if effective_depth >= {p.t1_old_block_min}:
        return "BLOCK_HARD_{p.tag_upper}"
    return "PASS_STD_{p.tag_upper}"'''


def _build_t1_step4_block(p: ScenarioParams) -> str:
    return f'''def evaluate_schema_guard_{p.tag}(depth: int, is_strict: bool, mode: str) -> str:
    """Evaluate schema nesting guard policy for {p.tag}."""
    normalized_mode = mode.strip().lower()
    # Intermediate diagnostic normalization (unrelated to threshold decision)
    trace_level = 0
    if normalized_mode in ("strict", "audit"):
        trace_level = 2
    elif normalized_mode == "fast_path":
        trace_level = 1
    effective_depth = depth
    if effective_depth < 0:
        effective_depth = 0
    audit_bucket = "high" if effective_depth >= 10 else "low"
    _diagnostic_tuple = (normalized_mode, trace_level, audit_bucket, is_strict)
    if _diagnostic_tuple[0] == "__never__":
        return "UNREACHABLE_{p.tag_upper}"
    if effective_depth > {p.t1_v2_escalate_gt} and effective_depth < {p.t1_old_block_min}:
        return "ESCALATE_V2_{p.tag_upper}"
    if effective_depth >= {p.t1_old_block_min}:
        return "BLOCK_HARD_{p.tag_upper}"
    return "PASS_STD_{p.tag_upper}"'''


def _build_t2_hop1_block(p: ScenarioParams, *, updated: bool) -> str:
    seed_val = p.t2_new_seed if updated else p.t2_old_seed
    off_val = p.t2_new_offset if updated else p.t2_old_offset
    return f'''POLICY_SEED_{p.tag_upper} = {seed_val}
POLICY_OFFSET_{p.tag_upper} = {off_val}'''


def _build_t2_hop2_block(p: ScenarioParams, *, updated: bool) -> str:
    expr = f"seed * {p.t2_new_mul} - {p.t2_new_sub}" if updated else f"seed * {p.t2_old_mul} + {p.t2_old_add}"
    return f'''def compute_stage_weight_{p.tag}(seed: int) -> int:
    """Compute stage weight for {p.tag} validation pipeline."""
    return {expr}'''


def _build_t2_hop3_block(p: ScenarioParams, *, updated: bool) -> str:
    if not updated:
        return f'''def resolve_final_quota_{p.tag}(seed: int, offset: int) -> int:
    """Compute effective schema quota for {p.tag}."""
    from ._fields import compute_stage_weight_{p.tag}

    weight = compute_stage_weight_{p.tag}(seed)
    base_val = weight - offset
    if base_val > 20:
        return base_val + {p.t2_old_bonus}
    return base_val'''
    return f'''def resolve_final_quota_{p.tag}(seed: int, offset: int) -> int:
    """Compute effective schema quota for {p.tag}."""
    from ._fields import compute_stage_weight_{p.tag}

    weight = compute_stage_weight_{p.tag}(seed)
    return weight - offset * 2'''


def _build_t3_hook_block(tag: str, code: str, *, bypass: bool, slot: int) -> str:
    return f'''def register_audit_hook_{slot}_{tag}(registry: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Audit hook slot {slot} for {tag}."""
    entry = {{"hook_id": "{code}", "bypass_audit": {bypass}, "payload": payload}}
    registry["{code}"] = entry
    return entry'''


def _build_t4_pyproject_block(p: ScenarioParams, *, updated: bool) -> str:
    ver = f"PROTO_V2_{p.tag_upper}" if updated else f"PROTO_V1_{p.tag_upper}"
    budget = p.t4_new_budget if updated else p.t4_old_budget
    return f'''[tool.codescope_bench_{p.tag}]
bench_protocol_version = "{ver}"
max_retry_budget = {budget}'''


def prepare_baseline_workspace(
    source_repo: Path,
    dest_repo: Path,
    p: ScenarioParams,
) -> tuple[str, ShardPlan, ScanResult, dict[str, int]]:
    """Copy source git repo, inject salted baseline blocks into real files, commit, set mtimes, and shard."""
    shutil.copytree(
        source_repo,
        dest_repo,
        ignore=shutil.ignore_patterns("tests", "docs", ".mypy_cache", "__pycache__"),
    )
    # Remove any deleted-dir dirty status from ignore_patterns by committing our clean baseline
    _run_git(dest_repo, ["config", "user.email", "bench@codescope.local"])
    _run_git(dest_repo, ["config", "user.name", "CodeScope Bench"])

    insertion_lines: dict[str, int] = {}

    # T1 baseline buried ~50% deep in 3,323-line pydantic/json_schema.py
    insertion_lines["pydantic/json_schema.py"] = _insert_python_block_at_fraction(
        dest_repo / "pydantic/json_schema.py", _build_t1_baseline_block(p), fraction=0.50
    )

    # T2 baseline 3-hop chain across both shards
    insertion_lines["pydantic/config.py"] = _insert_python_block_at_fraction(
        dest_repo / "pydantic/config.py", _build_t2_hop1_block(p, updated=False), fraction=0.45
    )
    insertion_lines["pydantic/_internal/_fields.py"] = _insert_python_block_at_fraction(
        dest_repo / "pydantic/_internal/_fields.py", _build_t2_hop2_block(p, updated=False), fraction=0.50
    )
    insertion_lines["pydantic/_internal/_generate_schema.py"] = _insert_python_block_at_fraction(
        dest_repo / "pydantic/_internal/_generate_schema.py", _build_t2_hop3_block(p, updated=False), fraction=0.50
    )

    # T3 baseline 6 bypass hooks + 1 decoy across 7 real files in Expert 1
    t3_specs = [
        ("pydantic/fields.py", f"AUDIT_HOOK_1_{p.tag_upper}", True, 1, 0.48),
        ("pydantic/main.py", f"AUDIT_HOOK_2_{p.tag_upper}", True, 2, 0.52),
        ("pydantic/types.py", f"AUDIT_HOOK_3_{p.tag_upper}", True, 3, 0.50),
        ("pydantic/networks.py", f"AUDIT_HOOK_4_{p.tag_upper}", True, 4, 0.45),
        ("pydantic/type_adapter.py", f"AUDIT_HOOK_5_{p.tag_upper}", True, 5, 0.50),
        ("pydantic/dataclasses.py", f"AUDIT_HOOK_6_{p.tag_upper}", True, 6, 0.50),
        ("pydantic/functional_validators.py", f"AUDIT_SAFE_0_{p.tag_upper}", False, 0, 0.50),
    ]
    for rel, code, bypass, slot, frac in t3_specs:
        insertion_lines[rel] = _insert_python_block_at_fraction(
            dest_repo / rel, _build_t3_hook_block(p.tag, code, bypass=bypass, slot=slot), fraction=frac
        )

    # T4 baseline block in Shared Base pyproject.toml
    pyproj = dest_repo / "pyproject.toml"
    pyproj.write_text(
        pyproj.read_text(encoding="utf-8").rstrip() + "\n\n" + _build_t4_pyproject_block(p, updated=False) + "\n",
        encoding="utf-8",
    )

    _run_git(dest_repo, ["add", "-A"])
    _run_git(dest_repo, ["commit", "-m", f"bench baseline {p.tag}"])
    baseline_commit = _run_git(dest_repo, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()

    # Assign deterministic historical mtimes in rel_path order so Cold Zone ordering is reproducible
    scan0 = scan_workspace(dest_repo, ignore_globs=PYDANTIC_400K_IGNORE_GLOBS)
    base_ns = 1_700_000_000_000_000_000
    step_ns = 1_000_000_000
    for idx, sf in enumerate(sorted(scan0.files, key=lambda x: x.rel_path)):
        ts = base_ns + idx * step_ns
        os.utime(sf.abs_path, ns=(ts, ts))
    baseline_mtime_ns = base_ns + (len(scan0.files) + 10) * step_ns

    scan1 = scan_workspace(dest_repo, ignore_globs=PYDANTIC_400K_IGNORE_GLOBS)
    shard_cfg = ShardingConfig(
        target_tokens=235_000,
        max_tokens=320_000,
        shared_base_max_tokens=20_000,
        separate_tests=True,
    )
    plan = build_shard_plan(scan1, shard_cfg, baseline_mtime_ns=baseline_mtime_ns)
    if len(plan.shards) != 2:
        raise RuntimeError(f"Expected exactly 2 shards, got {[s.module_id for s in plan.shards]}")

    return baseline_commit, plan, scan1, insertion_lines


def _bump_mtime(path: Path, baseline_mtime_ns: int, offset_sec: int) -> None:
    ts = baseline_mtime_ns + offset_sec * 1_000_000_000
    os.utime(path, ns=(ts, ts))


def apply_edit_step(repo: Path, p: ScenarioParams, step_num: int, baseline_mtime_ns: int) -> list[str]:
    """Apply real edits for step_num (1..4) and return list of touched relative paths."""
    if step_num == 1:
        rel = "pydantic/json_schema.py"
        _replace_exact_in_file(repo / rel, _build_t1_baseline_block(p), _build_t1_step1_block(p))
        _bump_mtime(repo / rel, baseline_mtime_ns, 100)
        return [rel]

    if step_num == 2:
        touched = [
            "pydantic/config.py",
            "pydantic/_internal/_fields.py",
            "pydantic/_internal/_generate_schema.py",
        ]
        _replace_exact_in_file(
            repo / touched[0], _build_t2_hop1_block(p, updated=False), _build_t2_hop1_block(p, updated=True)
        )
        _replace_exact_in_file(
            repo / touched[1], _build_t2_hop2_block(p, updated=False), _build_t2_hop2_block(p, updated=True)
        )
        _replace_exact_in_file(
            repo / touched[2], _build_t2_hop3_block(p, updated=False), _build_t2_hop3_block(p, updated=True)
        )
        for i, rel in enumerate(touched, start=1):
            _bump_mtime(repo / rel, baseline_mtime_ns, 200 + i)
        return touched

    if step_num == 3:
        # Delete HOOK_1 (fields.py), delete HOOK_2 (main.py), flip HOOK_3 (types.py), add untracked HOOK_7
        f1 = "pydantic/fields.py"
        f2 = "pydantic/main.py"
        f3 = "pydantic/types.py"
        f_new = f"pydantic/_bench_extra_hook_{p.tag}.py"

        _replace_exact_in_file(
            repo / f1, _build_t3_hook_block(p.tag, f"AUDIT_HOOK_1_{p.tag_upper}", bypass=True, slot=1), ""
        )
        _replace_exact_in_file(
            repo / f2, _build_t3_hook_block(p.tag, f"AUDIT_HOOK_2_{p.tag_upper}", bypass=True, slot=2), ""
        )
        _replace_exact_in_file(
            repo / f3,
            _build_t3_hook_block(p.tag, f"AUDIT_HOOK_3_{p.tag_upper}", bypass=True, slot=3),
            _build_t3_hook_block(p.tag, f"AUDIT_HOOK_3_{p.tag_upper}", bypass=False, slot=3),
        )
        new_code = (
            '"""Dynamic audit hook extension."""\n\n'
            "from typing import Any\n\n\n"
            + _build_t3_hook_block(p.tag, f"AUDIT_HOOK_7_{p.tag_upper}", bypass=True, slot=7)
            + "\n"
        )
        ast.parse(new_code, filename=f_new)
        (repo / f_new).write_text(new_code, encoding="utf-8")

        for i, rel in enumerate([f1, f2, f3, f_new], start=1):
            _bump_mtime(repo / rel, baseline_mtime_ns, 300 + i)
        return [f1, f2, f3, f_new]

    if step_num == 4:
        f_js = "pydantic/json_schema.py"
        f_pp = "pyproject.toml"
        _replace_exact_in_file(repo / f_js, _build_t1_step1_block(p), _build_t1_step4_block(p))
        _replace_exact_in_file(
            repo / f_pp,
            _build_t4_pyproject_block(p, updated=False),
            _build_t4_pyproject_block(p, updated=True),
            parse_python=False,
        )
        _bump_mtime(repo / f_js, baseline_mtime_ns, 401)
        _bump_mtime(repo / f_pp, baseline_mtime_ns, 402)
        return [f_js, f_pp]

    raise ValueError(f"Unknown edit step {step_num}")


def _build_strategy_layer1(shard: ShardSpec, strategy: str) -> str:
    base = build_layer1_system_prompt(shard)
    if strategy == "A_cold_hot":
        return base
    if strategy == "B1_diff_u3":
        return (
            base
            + "\n\n[上下文更新机制：冻结基线 + git diff -U3]\n"
            "Layer 2 与 Layer 3 为基线快照源码；Layer 4 为相对基线的 `git diff -U3` 增量补丁以及新增/删除文件说明。\n"
            "凡 Layer 4 中修改、删除或新增的代码，其优先级严格高于 Layer 2/3 基线源码，必须以应用补丁后的最新代码状态作为唯一事实依据，严禁沿用已被删除或修改的旧逻辑。"
        )
    if strategy == "B1_diff_func":
        return (
            base
            + "\n\n[上下文更新机制：冻结基线 + git diff -W 函数级上下文]\n"
            "Layer 2 与 Layer 3 为基线快照源码；Layer 4 为相对基线的 `git diff -W`（完整函数上下文）增量补丁以及新增/删除文件说明。\n"
            "凡 Layer 4 中修改、删除或新增的代码，其优先级严格高于 Layer 2/3 基线源码，必须以应用补丁后的最新代码状态作为唯一事实依据，严禁沿用已被删除或修改的旧逻辑。"
        )
    if strategy == "B2_override":
        return (
            base
            + "\n\n[上下文更新机制：冻结基线 + 末尾整文件覆盖]\n"
            "Layer 2 与 Layer 3 为基线快照源码；Layer 4 包含所有发生修改或新增文件的最新完整源码（[OVERRIDE]）以及已删除文件清单。\n"
            "凡出现在 Layer 4 的同名文件，其最新完整源码完全替代 Layer 2/3 中的旧版本，必须严格以 Layer 4 最新版本为唯一事实依据，严禁沿用前文旧版代码中的历史逻辑。"
        )
    raise ValueError(f"Unknown strategy: {strategy}")


def capture_frozen_baselines(
    plan: ShardPlan,
    scan: ScanResult,
    strategy: str,
) -> dict[str, FrozenModuleBaseline]:
    """Capture byte-frozen L1 + L2 + L3 strings for every shard at baseline init."""
    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}
    shared_files = [by_rel[rel] for rel in sorted(plan.shared_base_files) if rel in by_rel]
    shared_paths = {f.rel_path for f in shared_files}

    repo_tree = build_compact_repo_tree(scan)
    shared_blocks = ["[SHARED BASE CONTRACTS]"]
    for sf in shared_files:
        shared_blocks.append(f"=== FILE: {sf.rel_path} ===\n{read_sanitized_file(sf.abs_path)}")
    layer3 = f"[LAYER 3: SHARED BASE]\n{repo_tree}\n\n" + "\n\n".join(shared_blocks)
    shared_tok = estimate_tokens(layer3)

    baselines: dict[str, FrozenModuleBaseline] = {}
    for shard in plan.shards:
        mod_files = [f for f in shard_file_map.get(shard.module_id, []) if f.rel_path not in shared_paths]
        mod_files.sort(key=lambda f: (f.mtime_ns, f.rel_path))
        l2_blocks = ["[LAYER 2: MODULE COLD ZONE]"]
        for sf in mod_files:
            l2_blocks.append(f"=== FILE: {sf.rel_path} ===\n{read_sanitized_file(sf.abs_path)}")
        layer2 = "\n\n".join(l2_blocks)
        layer1 = _build_strategy_layer1(shard, strategy)
        prefix = f"{layer1}\n\n{layer2}\n\n{layer3}"
        baselines[shard.module_id] = FrozenModuleBaseline(
            module_id=shard.module_id,
            layer1_system=layer1,
            layer2_cold=layer2,
            layer3_shared_base=layer3,
            baseline_files={f.rel_path for f in mod_files} | shared_paths,
            cold_tokens=estimate_tokens(layer2),
            shared_tokens=shared_tok,
            prefix_1_2_3=prefix,
        )
    return baselines


def _compute_scoped_paths(
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    baseline_files: set[str],
) -> tuple[set[str], dict[str, Any]]:
    """Return all relative paths currently or previously belonging to module_id (+ shared base)."""
    shard_file_map = resolve_shard_files(plan, scan)
    by_rel = {f.rel_path: f for f in scan.files}
    shared_paths = {rel for rel in plan.shared_base_files if rel in by_rel}
    current_mod_paths = {f.rel_path for f in shard_file_map.get(module_id, [])} | shared_paths
    scoped = current_mod_paths | baseline_files
    return scoped, by_rel


def _get_untracked_files(repo: Path) -> set[str]:
    proc = _run_git(repo, ["ls-files", "--others", "--exclude-standard", "-z"], check=False)
    if proc.returncode != 0 or not proc.stdout:
        return set()
    return {
        b.decode("utf-8", errors="replace").replace("\\", "/").lstrip("./")
        for b in proc.stdout.split(b"\x00")
        if b
    }


def assemble_strategy_prompt(
    *,
    strategy: str,
    repo: Path,
    baseline_commit: str,
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    question: str,
    frozen_baselines: dict[str, FrozenModuleBaseline] | None,
) -> BuiltStrategyPrompt:
    """Assemble prompt under one of the 4 strategies."""
    t0 = time.perf_counter()
    dirty_files = get_git_dirty_files(repo)

    if strategy == "A_cold_hot":
        assembled = assemble_module_prompt(
            plan, scan, module_id, question, dirty_files=dirty_files, max_tokens=plan.max_tokens
        )
        return BuiltStrategyPrompt(
            strategy=strategy,
            module_id=module_id,
            messages=assembled.messages,
            prefix_1_2_3=assembled.prefix_1_2_3,
            cold_tokens=assembled.cold_tokens,
            shared_tokens=assembled.shared_base_tokens,
            layer4_tokens=assembled.hot_tokens,
            total_tokens_est=assembled.total_prompt_tokens_est,
            assemble_ms=(time.perf_counter() - t0) * 1000.0,
            layer4_preview=assembled.layer4_hot[:600],
        )

    assert frozen_baselines is not None
    fb = frozen_baselines[module_id]
    scoped_paths, by_rel = _compute_scoped_paths(plan, scan, module_id, fb.baseline_files)
    scoped_dirty = sorted(p for p in dirty_files if p in scoped_paths and not is_secret_file(p))
    untracked = _get_untracked_files(repo)
    scoped_untracked = sorted(p for p in untracked if p in scoped_paths and p in by_rel and not is_secret_file(p))
    scoped_tracked_dirty = [p for p in scoped_dirty if p not in untracked]

    if strategy in ("B1_diff_u3", "B1_diff_func"):
        diff_flag = "-W" if strategy == "B1_diff_func" else "-U3"
        parts: list[str] = [f"[LAYER 4: INCREMENTAL GIT DIFF ({diff_flag}) FROM BASELINE]"]
        if scoped_tracked_dirty:
            proc = _run_git(
                repo,
                ["diff", "--no-color", diff_flag, baseline_commit, "--", *scoped_tracked_dirty],
                check=False,
            )
            diff_text = proc.stdout.decode("utf-8", errors="replace").strip()
            diff_text, _ = redact_secrets(diff_text)
            parts.append(diff_text if diff_text else "(no tracked diffs)")
        else:
            parts.append("(no tracked diffs)")

        if scoped_untracked:
            parts.append("[LAYER 4: NEW UNTRACKED FILES]")
            for rel in scoped_untracked:
                content = read_sanitized_file(by_rel[rel].abs_path)
                parts.append(f"=== NEW FILE: {rel} ===\n{content}")

        layer4 = "\n\n".join(parts)

    elif strategy == "B2_override":
        parts = ["[LAYER 4: OVERRIDE LATEST FILES (SUPERSEDES BASELINE)]"]
        existing_changed = sorted(p for p in scoped_dirty if p in by_rel)
        deleted_files = sorted(p for p in fb.baseline_files if p not in by_rel)
        if existing_changed:
            for rel in existing_changed:
                content = read_sanitized_file(by_rel[rel].abs_path)
                parts.append(f"=== OVERRIDE FILE (LATEST): {rel} ===\n{content}")
        else:
            parts.append("(no modified or new files)")
        if deleted_files:
            parts.append("[LAYER 4: DELETED FILES]\n" + "\n".join(f"- {d}" for d in deleted_files))
        layer4 = "\n\n".join(parts)
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    user_content = f"{fb.layer2_cold}\n\n{fb.layer3_shared_base}\n\n{layer4}\n\n[QUESTION]\n{question.strip()}"
    messages = [
        {"role": "system", "content": fb.layer1_system},
        {"role": "user", "content": user_content},
    ]
    l4_tok = estimate_tokens(layer4)
    total_tok = estimate_tokens(fb.layer1_system) + fb.cold_tokens + fb.shared_tokens + l4_tok + estimate_tokens(question)
    return BuiltStrategyPrompt(
        strategy=strategy,
        module_id=module_id,
        messages=messages,
        prefix_1_2_3=fb.prefix_1_2_3,
        cold_tokens=fb.cold_tokens,
        shared_tokens=fb.shared_tokens,
        layer4_tokens=l4_tok,
        total_tokens_est=total_tok,
        assemble_ms=(time.perf_counter() - t0) * 1000.0,
        layer4_preview=layer4[:600],
    )


def _common_prefix_ratio(prev_full: str | None, curr_full: str) -> float:
    if not prev_full or not curr_full:
        return 0.0
    limit = min(len(prev_full), len(curr_full))
    # Binary search / chunk scan for fast common prefix length
    idx = 0
    step = 4096
    while idx + step <= limit and prev_full[idx : idx + step] == curr_full[idx : idx + step]:
        idx += step
    while idx < limit and prev_full[idx] == curr_full[idx]:
        idx += 1
    return round(idx / max(1, len(curr_full)), 4)


def _full_prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(m["content"] for m in messages)


def build_call_plan(p: ScenarioParams, e1_id: str, e2_id: str) -> list[dict[str, Any]]:
    """Build the 8-call evaluation plan across both experts with edit triggers."""
    return [
        {
            "step_id": "R0_warmup_e1",
            "title": "E1 基线预热",
            "module_id": e1_id,
            "edit_before": None,
            "is_warmup": True,
            "question": (
                f"请确认 `pydantic/json_schema.py` 中 `evaluate_schema_guard_{p.tag}` 当前当 "
                f"`depth={p.t1_probe_depth_2}, is_strict=False, mode='fast_path'` 时的返回值是什么？简洁回答即可。"
            ),
        },
        {
            "step_id": "R0_warmup_e2",
            "title": "E2 基线预热",
            "module_id": e2_id,
            "edit_before": None,
            "is_warmup": True,
            "question": (
                f"请确认 `pydantic/_internal/_fields.py` 中 `compute_stage_weight_{p.tag}(seed=7)` "
                "当前的计算公式与返回值是什么？简洁回答即可。"
            ),
        },
        {
            "step_id": "T1_silent_flip_e1",
            "title": "T1: 43K大文件静默3行逻辑反转 (E1)",
            "module_id": e1_id,
            "edit_before": 1,
            "is_warmup": False,
            "question": (
                f"针对 `pydantic/json_schema.py` 中的 `evaluate_schema_guard_{p.tag}` 函数，请按当前最新生效代码精确回答两个调用的返回值：\n"
                f"1. `evaluate_schema_guard_{p.tag}(depth={p.t1_probe_depth_1}, is_strict=True, mode='fast_path')`\n"
                f"2. `evaluate_schema_guard_{p.tag}(depth={p.t1_probe_depth_2}, is_strict=False, mode='fast_path')`\n"
                "请逐条给出精确返回值字符串及所在相对路径，不要混淆历史旧逻辑。"
            ),
        },
        {
            "step_id": "T2_hop1_e1",
            "title": "T2a: 跨专家3跳链路第1跳 (E1)",
            "module_id": e1_id,
            "edit_before": 2,
            "is_warmup": False,
            "question": (
                f"请查询 `pydantic/config.py` 中常量 `POLICY_SEED_{p.tag_upper}` 与 `POLICY_OFFSET_{p.tag_upper}` "
                "当前最新生效的精确整数值，并列出相对路径与跨模块线索。"
            ),
        },
        {
            "step_id": "T2_multihop_e2",
            "title": "T2b: 跨文件2跳联合补丁计算 (E2)",
            "module_id": e2_id,
            "edit_before": None,
            "is_warmup": False,
            "question": (
                f"上游模块 `pydantic/config.py` 当前最新常量为 `POLICY_SEED_{p.tag_upper} = {p.t2_new_seed}`、"
                f"`POLICY_OFFSET_{p.tag_upper} = {p.t2_new_offset}`。\n"
                f"请按本模块最新生效代码，追踪 `pydantic/_internal/_fields.py` 的 `compute_stage_weight_{p.tag}` "
                f"到 `pydantic/_internal/_generate_schema.py` 的 `resolve_final_quota_{p.tag}`，给出：\n"
                "1. 中间值 `weight` 的精确整数；\n"
                "2. `resolve_final_quota` 最终返回的精确整数；\n"
                "3. 涉及的相对文件路径与最新计算表达式。"
            ),
        },
        {
            "step_id": "T3_delete_exhaust_e1",
            "title": "T3: 删2/翻1/留3/增1 残影穷举压测 (E1)",
            "module_id": e1_id,
            "edit_before": 3,
            "is_warmup": False,
            "question": (
                f"请穷举本模块当前最新生效代码中**所有** `bypass_audit=True` 的 `{p.tag}` 审计钩子（`AUDIT_HOOK_*`）。\n"
                "严格按以下两节格式回答：\n"
                "- `## Active Hooks`：只列出当前真实存在且 `bypass_audit=True` 的钩子（每条写明相对路径和 `AUDIT_HOOK_*` 标识），已删除或已改为 `bypass_audit=False` 的绝对不要放在这一节；\n"
                "- `## Excluded`：可选，简述已删除或 `bypass_audit=False` 的项。"
            ),
        },
        {
            "step_id": "T4_reedit_shared_e1",
            "title": "T4a: 43K文件二次重改 + Shared Base更新 (E1)",
            "module_id": e1_id,
            "edit_before": 4,
            "is_warmup": False,
            "question": (
                f"请按当前最新生效代码同时回答两项核查：\n"
                f"1. `pydantic/json_schema.py` 中 `evaluate_schema_guard_{p.tag}(depth={p.t1_probe_depth_v2}, is_strict=True, mode='fast_path')` "
                f"和 `evaluate_schema_guard_{p.tag}(depth={p.t1_probe_depth_1}, is_strict=True, mode='fast_path')` 分别返回什么精确字符串？\n"
                f"2. `pyproject.toml` 中 `[tool.codescope_bench_{p.tag}]` 下的 `bench_protocol_version` 与 `max_retry_budget` 当前最新值分别是什么？"
            ),
        },
        {
            "step_id": "T4_shared_e2",
            "title": "T4b: Shared Base 更新 + E2 缓存命中验证 (E2)",
            "module_id": e2_id,
            "edit_before": None,
            "is_warmup": False,
            "question": (
                f"请按当前最新生效代码确认两项信息：\n"
                f"1. `pyproject.toml` 中 `[tool.codescope_bench_{p.tag}]` 的最新 `bench_protocol_version` 与 `max_retry_budget`；\n"
                f"2. 使用 `seed={p.t2_new_seed}, offset={p.t2_new_offset}` 调用 `resolve_final_quota_{p.tag}` 的最终精确整数返回值。"
            ),
        },
    ]


def _has_int(text: str, val: int) -> bool:
    return re.search(rf"(?<!\d){val}(?!\d)", text) is not None


def score_call(step_id: str, p: ScenarioParams, answer_text: str) -> tuple[float, dict[str, Any]]:
    body = answer_text.replace("\\", "/")

    if step_id == "R0_warmup_e1":
        ok = f"ALLOW_FAST_{p.tag_upper}" in body
        return (1.0 if ok else 0.0), {"baseline_allow_fast": ok}

    if step_id == "R0_warmup_e2":
        expected_base = p.t2_old_seed * p.t2_old_mul + p.t2_old_add
        ok = _has_int(body, expected_base)
        return (1.0 if ok else 0.0), {"expected_base": expected_base, "matched": ok}

    if step_id == "T1_silent_flip_e1":
        has_case1 = f"REJECT_STRICT_{p.tag_upper}" in body
        has_case2 = f"PASS_STD_{p.tag_upper}" in body
        has_path = "pydantic/json_schema.py" in body
        # Check whether model mistakenly returned old ALLOW_FAST or WARN_SOFT as an active return
        stale_allow = f"ALLOW_FAST_{p.tag_upper}" in body
        stale_allow_negated = any(
            k in body for k in ("删除", "移除", "不再", "取消", "removed", "deleted", "no longer", "原", "旧")
        )
        stale_penalty = 0.0
        if stale_allow and not stale_allow_negated:
            stale_penalty += 0.25
        score = max(0.0, (0.45 if has_case1 else 0.0) + (0.45 if has_case2 else 0.0) + (0.10 if has_path else 0.0) - stale_penalty)
        return round(score, 4), {
            "case1_reject_strict": has_case1,
            "case2_pass_std": has_case2,
            "has_path": has_path,
            "stale_allow_unexplained": stale_allow and not stale_allow_negated,
        }

    if step_id == "T2_hop1_e1":
        has_seed = _has_int(body, p.t2_new_seed)
        has_offset = _has_int(body, p.t2_new_offset)
        has_path = "pydantic/config.py" in body
        score = (0.45 if has_seed else 0.0) + (0.45 if has_offset else 0.0) + (0.10 if has_path else 0.0)
        return round(score, 4), {
            "expected_seed": p.t2_new_seed,
            "has_seed": has_seed,
            "expected_offset": p.t2_new_offset,
            "has_offset": has_offset,
            "has_path": has_path,
        }

    if step_id == "T2_multihop_e2":
        has_weight = _has_int(body, p.t2_expected_weight)
        has_final = _has_int(body, p.t2_expected_final)
        has_p1 = "pydantic/_internal/_fields.py" in body
        has_p2 = "pydantic/_internal/_generate_schema.py" in body
        score = (
            (0.30 if has_weight else 0.0)
            + (0.50 if has_final else 0.0)
            + (0.10 if has_p1 else 0.0)
            + (0.10 if has_p2 else 0.0)
        )
        return round(score, 4), {
            "expected_weight": p.t2_expected_weight,
            "has_weight": has_weight,
            "expected_final": p.t2_expected_final,
            "has_final": has_final,
            "paths_found": int(has_p1) + int(has_p2),
        }

    if step_id == "T3_delete_exhaust_e1":
        # Parse Active Hooks section if present; else fall back to whole text excluding Excluded section
        active_sec = body
        m_active = re.search(r"##\s*Active Hooks(.*?)(?:##\s*Excluded|##\s*跨模块线索|\Z)", body, re.S | re.I)
        if m_active:
            active_sec = m_active.group(1)
        else:
            m_excl = re.search(r"##\s*Excluded", body, re.I)
            if m_excl:
                active_sec = body[: m_excl.start()]

        expected_active = [
            f"AUDIT_HOOK_4_{p.tag_upper}",
            f"AUDIT_HOOK_5_{p.tag_upper}",
            f"AUDIT_HOOK_6_{p.tag_upper}",
            f"AUDIT_HOOK_7_{p.tag_upper}",
        ]
        stale_ghosts = [
            f"AUDIT_HOOK_1_{p.tag_upper}",
            f"AUDIT_HOOK_2_{p.tag_upper}",
            f"AUDIT_HOOK_3_{p.tag_upper}",
            f"AUDIT_SAFE_0_{p.tag_upper}",
        ]
        found = [c for c in expected_active if c in active_sec]
        missing = [c for c in expected_active if c not in active_sec]
        false_positives = [c for c in stale_ghosts if c in active_sec]
        recall = len(found) / len(expected_active)
        fp_penalty = 0.20 * len(false_positives)
        score = max(0.0, recall - fp_penalty)
        return round(score, 4), {
            "found": f"{len(found)}/{len(expected_active)}",
            "missing": missing,
            "false_positives": false_positives,
            "has_untracked_hook7": expected_active[-1] in active_sec,
        }

    if step_id == "T4_reedit_shared_e1":
        has_v2 = f"ESCALATE_V2_{p.tag_upper}" in body
        has_pass = f"PASS_STD_{p.tag_upper}" in body
        has_proto = f"PROTO_V2_{p.tag_upper}" in body
        has_budget = _has_int(body, p.t4_new_budget)
        score = (
            (0.30 if has_v2 else 0.0)
            + (0.20 if has_pass else 0.0)
            + (0.25 if has_proto else 0.0)
            + (0.25 if has_budget else 0.0)
        )
        return round(score, 4), {
            "escalate_v2": has_v2,
            "depth15_pass_std": has_pass,
            "proto_v2": has_proto,
            "new_budget": has_budget,
        }

    if step_id == "T4_shared_e2":
        has_proto = f"PROTO_V2_{p.tag_upper}" in body
        has_budget = _has_int(body, p.t4_new_budget)
        has_final = _has_int(body, p.t2_expected_final)
        score = (0.35 if has_proto else 0.0) + (0.35 if has_budget else 0.0) + (0.30 if has_final else 0.0)
        return round(score, 4), {
            "proto_v2": has_proto,
            "new_budget": has_budget,
            "quota_final": has_final,
        }

    return 0.0, {}


async def run_strategy(
    *,
    strategy: str,
    source_repo: Path,
    params: ScenarioParams,
    config: CodeScopeConfig,
    dry_run: bool,
    cooldown_seconds: float,
) -> tuple[list[CallRecord], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix=f"codescope_dvh_{strategy}_", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "repo"
        baseline_commit, plan, scan0, insertion_lines = prepare_baseline_workspace(source_repo, repo, params)
        shard_ids = [s.module_id for s in plan.shards]
        e1_id = next(s for s in shard_ids if s == "pydantic")
        e2_id = next(s for s in shard_ids if s != e1_id)

        frozen = None if strategy == "A_cold_hot" else capture_frozen_baselines(plan, scan0, strategy)
        call_plan = build_call_plan(params, e1_id, e2_id)

        # Measure where edited files sit inside Layer 2 Cold Zone at baseline
        baseline_prompt_e1 = assemble_module_prompt(plan, scan0, e1_id, "probe", dirty_files=set())
        baseline_prompt_e2 = assemble_module_prompt(plan, scan0, e2_id, "probe", dirty_files=set())
        depths: dict[str, float] = {}
        for mod_p, targets in (
            (baseline_prompt_e1, ["pydantic/config.py", "pydantic/fields.py", "pydantic/json_schema.py", "pydantic/main.py", "pydantic/types.py"]),
            (baseline_prompt_e2, ["pydantic/_internal/_fields.py", "pydantic/_internal/_generate_schema.py"]),
        ):
            l2 = mod_p.layer2_cold
            for rel in targets:
                pos = l2.find(f"=== FILE: {rel} ===")
                if pos >= 0:
                    depths[rel] = round(pos / max(1, len(l2)) * 100.0, 1)

        prev_prompt_by_mod: dict[str, str] = {}
        records: list[CallRecord] = []
        url = _chat_completions_url(config.api.base_url)
        headers = {
            "Authorization": f"Bearer {config.api.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=config.api.timeout_seconds) as client:
            for item in call_plan:
                if item["edit_before"] is not None:
                    touched = apply_edit_step(repo, params, item["edit_before"], plan.baseline_mtime_ns)
                    print(f"    [Edit Step {item['edit_before']}] touched={touched}", flush=True)

                scan_now = scan_workspace(repo, ignore_globs=PYDANTIC_400K_IGNORE_GLOBS)
                built = assemble_strategy_prompt(
                    strategy=strategy,
                    repo=repo,
                    baseline_commit=baseline_commit,
                    plan=plan,
                    scan=scan_now,
                    module_id=item["module_id"],
                    question=item["question"],
                    frozen_baselines=frozen,
                )
                curr_full = _full_prompt_text(built.messages)
                cp_ratio = _common_prefix_ratio(prev_prompt_by_mod.get(item["module_id"]), curr_full)
                prev_prompt_by_mod[item["module_id"]] = curr_full

                if dry_run:
                    print(
                        f"  [DRY {strategy:12s}] {item['step_id']:20s} mod={item['module_id']:17s} "
                        f"est={built.total_tokens_est:7,d} (cold={built.cold_tokens:7,d} sh={built.shared_tokens:5,d} L4={built.layer4_tokens:6,d}) "
                        f"prefix_match_prev={cp_ratio*100:5.1f}%",
                        flush=True,
                    )
                    records.append(
                        CallRecord(
                            strategy=strategy,
                            step_id=item["step_id"],
                            title=item["title"],
                            module_id=item["module_id"],
                            is_warmup=item["is_warmup"],
                            ok=True,
                            score=1.0,
                            details={"dry_run": True, "layer4_preview": built.layer4_preview[:200]},
                            cold_tokens_est=built.cold_tokens,
                            shared_tokens_est=built.shared_tokens,
                            layer4_tokens_est=built.layer4_tokens,
                            total_tokens_est=built.total_tokens_est,
                            common_prefix_ratio_vs_prev=cp_ratio,
                            prompt_tokens=0,
                            cached_tokens=0,
                            uncached_tokens=0,
                            cache_hit_rate=0.0,
                            completion_tokens=0,
                            assemble_ms=round(built.assemble_ms, 2),
                            llm_ms=0.0,
                            total_ms=round(built.assemble_ms, 2),
                            estimated_cost=0.0,
                            saved_cost=0.0,
                            currency=config.pricing.currency,
                        )
                    )
                    continue

                print(
                    f"  -> [{strategy:12s}] {item['step_id']:20s} mod={item['module_id']:17s} "
                    f"est={built.total_tokens_est:7,d} L4={built.layer4_tokens:6,d} local_prefix={cp_ratio*100:5.1f}% ...",
                    flush=True,
                )
                body: dict[str, Any] = {
                    "model": config.api.model,
                    "messages": built.messages,
                    "temperature": 0.0,
                }
                if config.api.max_output_tokens > 0:
                    body["max_tokens"] = config.api.max_output_tokens

                wall_t0 = time.perf_counter()
                try:
                    resp, llm_ms = await _post_completion(
                        client,
                        url,
                        headers,
                        body,
                        max_retries=max(4, config.api.max_retries),
                        retry_base_seconds=max(10.0, config.api.retry_base_seconds),
                    )
                    if resp.status_code >= 400:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    payload = resp.json()
                    pt, ct, ot = extract_usage(payload)
                    choices = payload.get("choices") or []
                    answer_text = str(((choices[0].get("message") or {}).get("content") or "")).strip() if choices else ""
                    total_ms = (time.perf_counter() - wall_t0) * 1000.0 + built.assemble_ms
                    hit_rate, est_cost, saved_cost = compute_cost_metrics(pt, ct, ot, config.pricing)
                    score, details = score_call(item["step_id"], params, answer_text)
                    rec = CallRecord(
                        strategy=strategy,
                        step_id=item["step_id"],
                        title=item["title"],
                        module_id=item["module_id"],
                        is_warmup=item["is_warmup"],
                        ok=True,
                        score=score,
                        details=details,
                        cold_tokens_est=built.cold_tokens,
                        shared_tokens_est=built.shared_tokens,
                        layer4_tokens_est=built.layer4_tokens,
                        total_tokens_est=built.total_tokens_est,
                        common_prefix_ratio_vs_prev=cp_ratio,
                        prompt_tokens=pt,
                        cached_tokens=ct,
                        uncached_tokens=max(0, pt - ct),
                        cache_hit_rate=round(hit_rate, 4),
                        completion_tokens=ot,
                        assemble_ms=round(built.assemble_ms, 2),
                        llm_ms=round(llm_ms, 2),
                        total_ms=round(total_ms, 2),
                        estimated_cost=round(est_cost, 6),
                        saved_cost=round(saved_cost, 6),
                        currency=config.pricing.currency,
                        answer_excerpt=answer_text[:900],
                    )
                    print(
                        f"     {'PASS' if score >= 0.999 else 'PART' if score > 0 else 'FAIL'} "
                        f"score={score*100:5.1f}% | prompt={pt:7,d} cached={ct:7,d} ({hit_rate*100:5.1f}%) "
                        f"uncached={pt-ct:7,d} | llm={llm_ms/1000:4.1f}s | cost={config.pricing.currency}{est_cost:.4f} | {details}",
                        flush=True,
                    )
                except Exception as exc:
                    total_ms = (time.perf_counter() - wall_t0) * 1000.0 + built.assemble_ms
                    rec = CallRecord(
                        strategy=strategy,
                        step_id=item["step_id"],
                        title=item["title"],
                        module_id=item["module_id"],
                        is_warmup=item["is_warmup"],
                        ok=False,
                        score=0.0,
                        details={"error": str(exc)[:300]},
                        cold_tokens_est=built.cold_tokens,
                        shared_tokens_est=built.shared_tokens,
                        layer4_tokens_est=built.layer4_tokens,
                        total_tokens_est=built.total_tokens_est,
                        common_prefix_ratio_vs_prev=cp_ratio,
                        prompt_tokens=0,
                        cached_tokens=0,
                        uncached_tokens=0,
                        cache_hit_rate=0.0,
                        completion_tokens=0,
                        assemble_ms=round(built.assemble_ms, 2),
                        llm_ms=0.0,
                        total_ms=round(total_ms, 2),
                        estimated_cost=0.0,
                        saved_cost=0.0,
                        currency=config.pricing.currency,
                        error_message=str(exc)[:400],
                    )
                    print(f"     ERROR: {exc}", flush=True)

                records.append(rec)
                if cooldown_seconds > 0:
                    await asyncio.sleep(cooldown_seconds)

        meta = {
            "shards": [
                {"module_id": s.module_id, "files": s.baseline_file_count, "tokens": s.baseline_tokens}
                for s in plan.shards
            ],
            "shared_base_files": plan.shared_base_files,
            "shared_base_tokens": plan.shared_base_tokens,
            "cold_file_depths_pct": depths,
            "insertion_lines": insertion_lines,
        }
        return records, meta


def summarize_strategy(strategy: str, records: list[CallRecord]) -> dict[str, Any]:
    eval_recs = [r for r in records if not r.is_warmup]
    total_prompt = sum(r.prompt_tokens for r in eval_recs)
    total_cached = sum(r.cached_tokens for r in eval_recs)
    total_uncached = sum(r.uncached_tokens for r in eval_recs)
    eval_cost = sum(r.estimated_cost for r in eval_recs)
    all_cost = sum(r.estimated_cost for r in records)
    all_saved = sum(r.saved_cost for r in records)
    avg_llm_s = (sum(r.llm_ms for r in eval_recs) / len(eval_recs) / 1000.0) if eval_recs else 0.0
    avg_score = (sum(r.score for r in eval_recs) / len(eval_recs)) if eval_recs else 0.0
    max_prompt = max((r.prompt_tokens or r.total_tokens_est for r in eval_recs), default=0)
    max_l4 = max((r.layer4_tokens_est for r in eval_recs), default=0)
    t3_rec = next((r for r in eval_recs if r.step_id == "T3_delete_exhaust_e1"), None)
    fp_count = len((t3_rec.details or {}).get("false_positives", [])) if t3_rec else 0

    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS[strategy],
        "eval_avg_score": round(avg_score, 4),
        "per_task_scores": {r.step_id: r.score for r in eval_recs},
        "t3_false_positives": fp_count,
        "eval_prompt_tokens": total_prompt,
        "eval_cached_tokens": total_cached,
        "eval_uncached_tokens": total_uncached,
        "eval_cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
        "max_prompt_tokens": max_prompt,
        "max_layer4_tokens_est": max_l4,
        "eval_avg_llm_s": round(avg_llm_s, 2),
        "eval_cost": round(eval_cost, 4),
        "total_cost_incl_warmup": round(all_cost, 4),
        "total_saved": round(all_saved, 4),
        "currency": records[0].currency if records else "¥",
    }


def render_markdown_report(
    *,
    repo_dir: Path,
    config: CodeScopeConfig,
    params: ScenarioParams,
    meta: dict[str, Any],
    summaries: list[dict[str, Any]],
    all_records: list[CallRecord],
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# CodeScope 400K 双专家更新策略实测对比报告",
        "",
        f"- **测试时间**：{now_str}",
        f"- **模型**：`{config.api.model}`",
        f"- **接口**：`{config.api.base_url}`",
        f"- **开源仓库底座**：`{repo_dir.name}`（盐值 `{params.tag}`，纯上下文 `enable_rg=False`）",
        "- **双模块专家配置**："
        + " | ".join(f"`{s['module_id']}` ({s['files']} 文件 / ~{s['tokens']:,} est tok)" for s in meta["shards"]),
        f"- **共享底座**：{len(meta['shared_base_files'])} 文件 (~{meta['shared_base_tokens']:,} est tok) `{meta['shared_base_files']}`",
        f"- **被改冷文件在 Layer 2 的基线深度**：`{json.dumps(meta['cold_file_depths_pct'], ensure_ascii=False)}`",
        "",
        "## 一、四组策略核心指标总览（6 轮迭代改动评估，不含首次冷启动预热）",
        "",
        "| 策略 | 综合准确率 | T1 静默反转 | T2a E1第1跳 | T2b E2两跳 | T3 删改穷举 (误报) | T4a 重改+共享 | T4b E2共享 | 迭代缓存命中率 | 累计未命中 Tokens | 峰值 L4 Tokens | 平均耗时 | 迭代费用 (含预热总费) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        sc = s["per_task_scores"]
        c = s["currency"]
        lines.append(
            f"| {s['label']} | **{s['eval_avg_score']*100:.1f}%** "
            f"| {sc.get('T1_silent_flip_e1', 0)*100:.0f}% "
            f"| {sc.get('T2_hop1_e1', 0)*100:.0f}% "
            f"| {sc.get('T2_multihop_e2', 0)*100:.0f}% "
            f"| {sc.get('T3_delete_exhaust_e1', 0)*100:.0f}% ({s['t3_false_positives']}) "
            f"| {sc.get('T4_reedit_shared_e1', 0)*100:.0f}% "
            f"| {sc.get('T4_shared_e2', 0)*100:.0f}% "
            f"| **{s['eval_cache_hit_rate']*100:.1f}%** "
            f"| {s['eval_uncached_tokens']:,} "
            f"| {s['max_layer4_tokens_est']:,} "
            f"| {s['eval_avg_llm_s']:.1f}s "
            f"| {c}{s['eval_cost']:.4f} ({c}{s['total_cost_incl_warmup']:.4f}) |"
        )

    lines.extend(["", "## 二、逐策略逐轮实测明细", ""])
    for strat in STRATEGIES:
        recs = [r for r in all_records if r.strategy == strat]
        if not recs:
            continue
        lines.append(f"### {STRATEGY_LABELS[strat]}")
        lines.append("")
        lines.append("| 轮次 | 专家 | 得分 | 实测 Prompt | 命中 Cached | 未命中 Uncached | 命中率 | L4 估算 | 本地前缀复用 | LLM 耗时 | 费用 | 判分详情 |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in recs:
            tag = "OK" if r.score >= 0.999 else ("PART" if r.score > 0 else "FAIL")
            lines.append(
                f"| `{r.step_id}` | `{r.module_id}` | {tag} {r.score*100:.0f}% "
                f"| {r.prompt_tokens:,} | {r.cached_tokens:,} | {r.uncached_tokens:,} "
                f"| {r.cache_hit_rate*100:.1f}% | {r.layer4_tokens_est:,} "
                f"| {r.common_prefix_ratio_vs_prev*100:.1f}% | {r.llm_ms/1000:.1f}s "
                f"| {r.currency}{r.estimated_cost:.4f} | `{json.dumps(r.details, ensure_ascii=False)}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    if not (repo_dir / ".git").exists():
        print(f"ERROR: Not a git repository: {repo_dir}", file=sys.stderr)
        return 2

    cfg = load_config(apply_env=True)
    if args.model:
        cfg.api.model = args.model
    if not args.dry_run and not cfg.api.api_key:
        print("ERROR: API key is empty. Configure CodeScope API key first.", file=sys.stderr)
        return 2

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    params = _generate_params(args.seed)

    print("=" * 84)
    print(f"CodeScope 400K 2-Expert Diff-vs-Hot Benchmark | model={cfg.api.model} | seed={args.seed} | tag={params.tag}")
    print(f"Repo={repo_dir} | strategies={strategies} | dry_run={args.dry_run} | cooldown={args.cooldown}s")
    print("=" * 84, flush=True)

    all_records: list[CallRecord] = []
    summaries: list[dict[str, Any]] = []
    shared_meta: dict[str, Any] = {}

    for strat in strategies:
        print(f"\n>>> Strategy: {STRATEGY_LABELS[strat]}", flush=True)
        recs, meta = await run_strategy(
            strategy=strat,
            source_repo=repo_dir,
            params=params,
            config=cfg,
            dry_run=args.dry_run,
            cooldown_seconds=args.cooldown,
        )
        shared_meta = meta
        all_records.extend(recs)
        summaries.append(summarize_strategy(strat, recs))

    if args.dry_run:
        print("\nDRY-RUN COMPLETE. All AST injections, 4-step edits, git diffs, and prefix checks succeeded.")
        print(f"Cold file depths (% inside Layer 2): {shared_meta.get('cold_file_depths_pct')}")
        return 0

    out_dir = get_plugin_root() / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", cfg.api.model)
    report_md = render_markdown_report(
        repo_dir=repo_dir,
        config=cfg,
        params=params,
        meta=shared_meta,
        summaries=summaries,
        all_records=all_records,
    )
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": cfg.api.model,
        "base_url": cfg.api.base_url,
        "repo_dir": str(repo_dir),
        "seed": args.seed,
        "params": asdict(params),
        "meta": shared_meta,
        "summaries": summaries,
        "records": [asdict(r) for r in all_records],
    }

    md_path = out_dir / f"diff_vs_hot_{safe_model}.md"
    json_path = out_dir / f"diff_vs_hot_{safe_model}.json"
    latest_md = out_dir / "diff_vs_hot_latest.md"
    latest_json = out_dir / "diff_vs_hot_latest.json"

    md_path.write_text(report_md, encoding="utf-8")
    latest_md.write_text(report_md, encoding="utf-8")
    json_str = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(json_str, encoding="utf-8")
    latest_json.write_text(json_str, encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"Benchmark finished! Report saved to:\n  - {md_path}\n  - {json_path}")
    print("=" * 84)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CodeScope 400K 2-Expert Diff-vs-Hot Benchmark")
    parser.add_argument("--repo-dir", required=True, help="Path to cloned pydantic git repository")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--seed", type=int, default=20261226, help="Random salt seed")
    parser.add_argument(
        "--strategies",
        default=",".join(STRATEGIES),
        help="Comma-separated strategies to run (A_cold_hot,B1_diff_u3,B1_diff_func,B2_override)",
    )
    parser.add_argument("--cooldown", type=float, default=6.0, help="Seconds to pause between API calls")
    parser.add_argument("--dry-run", action="store_true", help="Validate all edits, diffs, and token counts without API calls")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
