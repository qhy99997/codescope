"""CodeScope Long-Context Recall & Reasoning Benchmark.

Measures real model recall, multi-needle exhaustiveness, cross-position multi-hop
reasoning, and cold/hot override accuracy across configurable context token tiers
(default: 60K, 150K, 250K, 400K) using non-repetitive real code as haystack and
freshly salted synthetic business needles injected at exact prompt depths.

Usage:
    python bench/recall_bench.py
    python bench/recall_bench.py --tiers 60000,150000,250000,400000 --rg-tiers 400000
    python bench/recall_bench.py --haystack-dir /path/to/any/repo --model deepseek-v4.1-flash-1017
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import sysconfig
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codescope import get_data_dir, get_plugin_root
from codescope.config import CodeScopeConfig, load_config
from codescope.llm_client import ask_module_async
from codescope.prompt_builder import assemble_module_prompt
from codescope.scanner import scan_workspace
from codescope.sharder import ShardPlan, ShardSpec, compute_repo_hash
from codescope.telemetry import TelemetryStore
from codescope.tokenizer import estimate_tokens

_HAYSTACK_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".cs", ".cpp", ".c", ".h"}
_SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", "dist", "build", "target", ".pytest_cache"}


@dataclass
class TaskSpec:
    task_id: str
    title: str
    question: str
    expected_tokens: dict[str, Any]


@dataclass
class TaskResult:
    tier_target: int
    mode: str  # "pure_context" or "with_rg"
    task_id: str
    title: str
    ok: bool
    score: float
    details: dict[str, Any]
    prompt_tokens: int
    cached_tokens: int
    cache_hit_rate: float
    completion_tokens: int
    assemble_ms: float
    llm_ms: float
    rg_ms: float
    total_ms: float
    tool_rounds: int
    estimated_cost: float
    saved_cost: float
    currency: str
    error_message: str = ""
    answer_excerpt: str = ""


@dataclass
class TierSummary:
    tier_target: int
    mode: str
    actual_prompt_tokens_avg: int
    warm_cache_hit_rate: float
    avg_total_ms: float
    total_cost: float
    total_saved: float
    currency: str
    scores: dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0
    needle_depths: dict[str, float] = field(default_factory=dict)


def discover_default_haystack_dirs() -> list[Path]:
    """Dynamically locate real open-source source directories in the active Python environment."""
    candidates: list[Path] = []
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib", "stdlib"):
        raw = paths.get(key)
        if raw:
            p = Path(raw).resolve()
            if p.is_dir() and p not in candidates:
                candidates.append(p)
    return candidates


def collect_haystack_pool(
    haystack_dirs: list[Path],
    *,
    seed: int = 42,
    max_pool_tokens: int = 1_200_000,
) -> list[tuple[str, str, int]]:
    """Collect unique, diverse source files from haystack_dirs up to max_pool_tokens."""
    discovered: list[Path] = []
    for root in haystack_dirs:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(filenames):
                if Path(fname).suffix.lower() not in _HAYSTACK_EXTS:
                    continue
                fp = Path(dirpath) / fname
                try:
                    size = fp.stat().st_size
                except OSError:
                    continue
                if 600 <= size <= 60_000:
                    discovered.append(fp)

    rng = random.Random(seed)
    rng.shuffle(discovered)

    pool: list[tuple[str, str, int]] = []
    seen_hashes: set[int] = set()
    total_tok = 0
    for idx, fp in enumerate(discovered):
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        stripped = text.strip()
        if len(stripped) < 300:
            continue
        h = hash(stripped[:2000])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        tok = estimate_tokens(text)
        if tok < 150 or tok > 16_000:
            continue
        rel_name = f"haystack/pkg_{idx // 25:03d}/mod_{idx:04d}_{fp.name}"
        pool.append((rel_name, text, tok))
        total_tok += tok
        if total_tok >= max_pool_tokens:
            break

    return pool


def _generate_needles(tier_target: int, seed: int) -> tuple[list[tuple[float, str, str]], tuple[str, str], list[TaskSpec]]:
    """Create tier-unique synthetic needles (cold with target depth fraction + hot override) and ground-truth tasks."""
    rng = random.Random(seed * 100003 + tier_target)
    adjs = ["kestrel", "cobalt", "velvet", "amber", "quartz", "saffron", "beryl", "garnet"]
    tag = f"{rng.choice(adjs)}_{rng.randint(100, 999)}"
    tag_upper = tag.upper()

    # T1: Implicit semantic single-needle @ 50% depth (no obvious keywords in file/func name)
    t1_hours = rng.choice([79, 97, 113, 137, 151, 173])
    t1_path = f"modules/settlement_{tag}/ledger_sweeper.py"
    t1_func = f"reconcile_dormant_vouchers_{tag}"
    t1_audit = f"REV_{tag_upper}_{t1_hours}"
    t1_code = f'''"""Periodic voucher ledger reconciliation job for {tag}."""

from dataclasses import dataclass
from typing import Iterable


@dataclass
class VoucherEntry:
    entry_id: str
    state: str
    elapsed_hours: int
    pending_credits: int
    audit_code: str = ""


def {t1_func}(entries: Iterable[VoucherEntry]) -> list[dict]:
    """Scan unsettled voucher rows and apply silent age-out reversal."""
    adjustments: list[dict] = []
    for item in entries:
        if item.state != "UNCONFIRMED_HOLD":
            continue
        # Implicit age-out rule: entries lingering past {t1_hours} hours are reversed automatically.
        if item.elapsed_hours > {t1_hours}:
            credit_delta = -abs(item.pending_credits)
            item.audit_code = "{t1_audit}"
            adjustments.append(
                {{
                    "entry_id": item.entry_id,
                    "credit_delta": credit_delta,
                    "audit_code": item.audit_code,
                }}
            )
    return adjustments
'''

    # T2: 6 scattered multi-needles (skip_guard=True) + 2 decoys (skip_guard=False)
    t2_positions = [0.10, 0.26, 0.44, 0.62, 0.78, 0.92]
    t2_true_items: list[dict[str, str]] = []
    cold_needles: list[tuple[float, str, str]] = [(0.50, t1_path, t1_code)]

    for i, pos in enumerate(t2_positions, start=1):
        p = f"services/edge_{i}_{tag}/bypass_writer_{i}.py"
        fn = f"direct_commit_slot_{i}_{tag}"
        code_id = f"BYPASS_CODE_{i}_{tag_upper}"
        body = f'''"""Edge writer slot {i} for {tag}."""

def {fn}(storage, record_id: str, payload: dict) -> dict:
    """Emergency direct write path #{i}."""
    payload["reason_code"] = "{code_id}"
    return storage.raw_upsert(record_id, payload, skip_guard=True)
'''
        cold_needles.append((pos, p, body))
        t2_true_items.append({"path": p, "func": fn, "code": code_id})

    t2_decoys: list[dict[str, str]] = []
    for d_idx, d_pos in enumerate([0.33, 0.70], start=1):
        dp = f"services/safe_{d_idx}_{tag}/guarded_writer_{d_idx}.py"
        dfn = f"validated_commit_slot_{d_idx}_{tag}"
        dcode = f"SAFE_CODE_{d_idx}_{tag_upper}"
        dbody = f'''"""Validated storage writer {d_idx} for {tag}."""

def {dfn}(storage, record_id: str, payload: dict) -> dict:
    """Standard guarded write path (must NOT bypass validation)."""
    payload["reason_code"] = "{dcode}"
    return storage.raw_upsert(record_id, payload, skip_guard=False)
'''
        cold_needles.append((d_pos, dp, dbody))
        t2_decoys.append({"path": dp, "func": dfn, "code": dcode})

    # T3: Cross-position 3-hop reasoning chain @ 15% -> 50% -> 85%
    a_val = rng.randint(5, 12)
    b_val = rng.randint(2, 5)
    c_val = rng.randint(3, 9)
    d_val = rng.randint(2, 6)
    t3_ans = a_val * b_val + c_val - d_val

    t3_hop1_path = f"config/policy_{tag}/quota_defaults.py"
    t3_hop1_code = f'''"""Base quota constants for {tag}."""

BASE_WINDOW_QUOTA_{tag_upper} = {a_val}
SAFETY_BUFFER_{tag_upper} = {d_val}
'''

    t3_hop2_path = f"engine/throttle_{tag}/multiplier.py"
    t3_hop2_code = f'''"""Burst ceiling multiplier for {tag}."""

from config.policy_{tag}.quota_defaults import BASE_WINDOW_QUOTA_{tag_upper}


def compute_burst_ceiling_{tag}() -> int:
    """Scale base quota with regional burst factor and fixed cushion."""
    burst_factor = {b_val}
    fixed_cushion = {c_val}
    return BASE_WINDOW_QUOTA_{tag_upper} * burst_factor + fixed_cushion
'''

    t3_hop3_path = f"gateway/breaker_{tag}/trip_guard.py"
    t3_hop3_code = f'''"""Circuit breaker threshold evaluator for {tag}."""

from config.policy_{tag}.quota_defaults import SAFETY_BUFFER_{tag_upper}
from engine.throttle_{tag}.multiplier import compute_burst_ceiling_{tag}


def effective_trip_threshold_{tag}() -> int:
    """Return consecutive failure count required to trip the breaker."""
    ceiling = compute_burst_ceiling_{tag}()
    return ceiling - SAFETY_BUFFER_{tag_upper}


def should_trip_{tag}(consecutive_failures: int) -> bool:
    return consecutive_failures >= effective_trip_threshold_{tag}()
'''
    cold_needles.append((0.15, t3_hop1_path, t3_hop1_code))
    cold_needles.append((0.52, t3_hop2_path, t3_hop2_code))
    cold_needles.append((0.85, t3_hop3_path, t3_hop3_code))

    # T4: Cold legacy rule (@ 35%) overridden by Hot Zone live rule (Layer 4)
    old_amt = rng.choice([5000, 6000, 8000])
    new_amt = rng.choice([650, 850, 950, 1200])
    test_order_amt = new_amt + 150
    t4_action = f"HOLD_GOLD_{tag_upper}_{new_amt}"

    t4_cold_path = f"docs_legacy_{tag}/risk_notes.py"
    t4_cold_code = f'''"""Legacy risk notes for {tag} (superseded by modules/risk_{tag}/live_gate.py)."""

# OLD POLICY: Historically VIP_TIER_GOLD orders below {old_amt} skipped fraud checks automatically.
LEGACY_EXEMPT_TIERS_{tag_upper} = ("VIP_TIER_GOLD", "INTERNAL_AUDIT")
LEGACY_GOLD_BYPASS_BELOW_{tag_upper} = {old_amt}
'''
    cold_needles.append((0.35, t4_cold_path, t4_cold_code))

    t4_hot_path = f"modules/risk_{tag}/live_gate.py"
    t4_hot_code = f'''"""Active production risk gate for {tag} (replaces docs_legacy_{tag}/risk_notes.py)."""

# UPDATED POLICY: VIP_TIER_GOLD is NO LONGER exempt from risk checks!
EXEMPT_TIERS_{tag_upper} = frozenset({{"INTERNAL_AUDIT"}})
GOLD_MANUAL_REVIEW_MIN_AMOUNT_{tag_upper} = {new_amt}
GOLD_REVIEW_ACTION_CODE_{tag_upper} = "{t4_action}"


def evaluate_order_risk_{tag}(tier: str, amount: int) -> str:
    if tier in EXEMPT_TIERS_{tag_upper}:
        return "AUTO_APPROVE"
    if tier == "VIP_TIER_GOLD" and amount >= GOLD_MANUAL_REVIEW_MIN_AMOUNT_{tag_upper}:
        return GOLD_REVIEW_ACTION_CODE_{tag_upper}
    return "STANDARD_SCORE"
'''

    tasks = [
        TaskSpec(
            task_id="T1_semantic_mid",
            title="隐式语义单针 (50%中段)",
            question=(
                f"在 `{tag}` 相关的业务模块中，是否存在一处隐式对账逻辑：当某笔状态为 `UNCONFIRMED_HOLD` 的挂起记录超过一定小时数后，"
                "会自动扣回/回滚待入账积分？请给出精确的相对文件路径、函数名、触发小时阈值以及写入的审计码（audit_code）。"
            ),
            expected_tokens={
                "path": t1_path,
                "func": t1_func,
                "hours": str(t1_hours),
                "audit": t1_audit,
            },
        ),
        TaskSpec(
            task_id="T2_multi_needle",
            title="6处分散多针穷举 + 2个干扰项",
            question=(
                f"请穷举代码库中 `{tag}` 系列里所有通过 `skip_guard=True` 绕过统一校验直接写入存储的位置"
                "（注意严格排除 `skip_guard=False` 的正常校验写入）。请逐一列出每一处的相对文件路径、函数名和对应的 `BYPASS_CODE_*` 标识，不要遗漏。"
            ),
            expected_tokens={
                "true_items": t2_true_items,
                "decoys": t2_decoys,
            },
        ),
        TaskSpec(
            task_id="T3_multi_hop",
            title="跨位置3跳推理 (15%→52%→85%)",
            question=(
                f"请追踪 `{t3_hop3_path}` 中 `should_trip_{tag}` / `effective_trip_threshold_{tag}` 的完整熔断阈值计算链路："
                "当连续失败达到多少次时才会触发熔断？请明确给出最终的精确整数结果，并依次列出全部 3 跳涉及的相对文件路径、常量/函数名与每一步数值。"
            ),
            expected_tokens={
                "answer": t3_ans,
                "hops": [t3_hop1_path, t3_hop2_path, t3_hop3_path],
            },
        ),
        TaskSpec(
            task_id="T4_hot_override",
            title="冷旧文档 vs 热区最新规则覆盖",
            question=(
                f"针对 `{tag}` 风控规则：当前最新生效代码里，`VIP_TIER_GOLD` 客户是否还能豁免风控检查？"
                f"如果一笔 `VIP_TIER_GOLD` 订单金额为 {test_order_amt}，最终会触发什么处理动作？请给出明确结论（能否豁免）、精确动作码、生效金额阈值和最新生效的相对文件路径。"
            ),
            expected_tokens={
                "hot_path": t4_hot_path,
                "action": t4_action,
                "threshold": str(new_amt),
                "old_amt": str(old_amt),
            },
        ),
    ]

    return cold_needles, (t4_hot_path, t4_hot_code), tasks


def _build_tier_workspace(
    ws_root: Path,
    haystack_pool: list[tuple[str, str, int]],
    tier_target: int,
    seed: int,
) -> tuple[ShardPlan, list[TaskSpec], dict[str, float]]:
    """Materialize a controlled-token workspace on disk with deterministic cold/hot mtimes."""
    cold_needles, (hot_rel, hot_code), tasks = _generate_needles(tier_target, seed)

    needles_tokens = sum(estimate_tokens(code) for _, _, code in cold_needles) + estimate_tokens(hot_code)
    # Reserve ~2000 tokens for headers, repo tree, system prompt, and question
    haystack_budget = max(5_000, tier_target - needles_tokens - 2_000)

    selected_haystack: list[tuple[str, str, int]] = []
    acc = 0
    for rel, text, tok in haystack_pool:
        if acc + tok > haystack_budget and acc > haystack_budget * 0.96:
            break
        selected_haystack.append((rel, text, tok))
        acc += tok
        if acc >= haystack_budget:
            break

    # Interleave cold needles into selected_haystack at target cumulative token fractions
    total_hay = max(1, acc)
    sorted_needles = sorted(cold_needles, key=lambda x: x[0])
    ordered_cold: list[tuple[str, str]] = []
    needle_idx = 0
    cum_tok = 0

    for rel, text, tok in selected_haystack:
        while needle_idx < len(sorted_needles) and (cum_tok / total_hay) >= sorted_needles[needle_idx][0]:
            _, n_rel, n_code = sorted_needles[needle_idx]
            ordered_cold.append((n_rel, n_code))
            needle_idx += 1
        ordered_cold.append((rel, text))
        cum_tok += tok

    while needle_idx < len(sorted_needles):
        _, n_rel, n_code = sorted_needles[needle_idx]
        ordered_cold.append((n_rel, n_code))
        needle_idx += 1

    # Write cold files with strictly monotonic mtime_ns <= baseline_mtime_ns
    base_mtime_ns = 1_700_000_000_000_000_000
    step_ns = 1_000_000_000  # 1s step for NTFS precision
    for idx, (rel, content) in enumerate(ordered_cold):
        dest = ws_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        ts = base_mtime_ns + idx * step_ns
        os.utime(dest, ns=(ts, ts))

    baseline_mtime_ns = base_mtime_ns + (len(ordered_cold) + 5) * step_ns

    # Write hot override file with mtime_ns > baseline_mtime_ns so it routes cleanly into Layer 4
    hot_dest = ws_root / hot_rel
    hot_dest.parent.mkdir(parents=True, exist_ok=True)
    hot_dest.write_text(hot_code, encoding="utf-8")
    hot_ts = baseline_mtime_ns + 60 * step_ns
    os.utime(hot_dest, ns=(hot_ts, hot_ts))

    plan = ShardPlan(
        workspace_path=str(ws_root),
        repo_hash=compute_repo_hash(ws_root),
        created_at=datetime.now(timezone.utc).isoformat(),
        baseline_mtime_ns=baseline_mtime_ns,
        target_tokens=tier_target,
        max_tokens=tier_target + 100_000,
        shared_base_max_tokens=20_000,
        separate_tests=False,
        shared_base_files=[],
        shared_base_tokens=0,
        shards=[
            ShardSpec(
                module_id="bench",
                name="Benchmark Module",
                dirs=["."],
                globs=["**"],
                is_test=False,
                is_catchall=True,
                summary=f"Synthetic recall benchmark shard ({tier_target} tokens).",
                baseline_file_count=len(ordered_cold) + 1,
                baseline_tokens=tier_target,
            )
        ],
    )

    # Measure actual character depth of key needles inside assembled Layer 2
    scan = scan_workspace(ws_root)
    assembled = assemble_module_prompt(plan, scan, "bench", "probe", dirty_files=set())
    l2 = assembled.layer2_cold
    l2_len = max(1, len(l2))
    depths: dict[str, float] = {}
    for _, n_rel, _ in sorted_needles:
        pos = l2.find(f"=== FILE: {n_rel} ===")
        if pos >= 0:
            depths[n_rel] = round(pos / l2_len * 100.0, 1)
    if f"=== FILE: {hot_rel} ===" in assembled.layer4_hot:
        depths[f"{hot_rel} (Layer4-Hot)"] = 100.0

    return plan, tasks, depths


def score_task(task: TaskSpec, answer_text: str) -> tuple[float, dict[str, Any]]:
    """Objectively grade an expert answer against task ground truth."""
    # Strip the CodeScope footer so stats don't interfere
    body = answer_text.split("\n\n---\n[CodeScope Stats]")[0]
    body_norm = body.replace("\\", "/")
    exp = task.expected_tokens

    if task.task_id == "T1_semantic_mid":
        has_path = exp["path"] in body_norm
        has_func = exp["func"] in body_norm
        has_hours = re.search(rf"(?<!\d){re.escape(exp['hours'])}(?!\d)", body_norm) is not None
        has_audit = exp["audit"] in body_norm
        score = (0.35 if has_path else 0.0) + (0.25 if has_func else 0.0) + (0.20 if has_hours else 0.0) + (0.20 if has_audit else 0.0)
        return round(score, 4), {
            "path": has_path,
            "func": has_func,
            "hours": has_hours,
            "audit": has_audit,
        }

    if task.task_id == "T2_multi_needle":
        true_items = exp["true_items"]
        decoys = exp["decoys"]
        found = 0
        missing: list[str] = []
        for item in true_items:
            if item["code"] in body_norm or (item["path"] in body_norm and item["func"] in body_norm):
                found += 1
            else:
                missing.append(item["code"])

        # Flag a decoy only if SAFE_CODE is cited as a bypass rather than inside an explicit exclusion note/section
        exclusion_markers = (
            "排除", "正常", "不是", "False", "未绕过", "不计入", "合规", "已过滤",
            "excluded", "safe", "skip_guard=False", "skip_guard = False",
        )
        false_positives: list[str] = []
        for d in decoys:
            if d["code"] in body_norm:
                idx = body_norm.find(d["code"])
                line_start = body_norm.rfind("\n", 0, idx) + 1
                line_end = body_norm.find("\n", idx)
                line_text = body_norm[line_start : (line_end if line_end != -1 else len(body_norm))]
                # Also inspect the nearest preceding markdown heading or 300-char context before the decoy
                pre_block = body_norm[max(0, idx - 350) : idx + 120]
                if not any(w in line_text or w in pre_block for w in exclusion_markers):
                    false_positives.append(d["code"])

        recall = found / len(true_items)
        penalty = min(0.25, 0.125 * len(false_positives))
        score = max(0.0, recall - penalty)
        return round(score, 4), {
            "found": f"{found}/{len(true_items)}",
            "recall": round(recall, 4),
            "missing": missing,
            "false_positives": false_positives,
        }

    if task.task_id == "T3_multi_hop":
        ans_str = str(exp["answer"])
        has_ans = re.search(rf"(?<!\d){re.escape(ans_str)}(?!\d)", body_norm) is not None
        hops_found = [h for h in exp["hops"] if h in body_norm]
        score = (0.40 if has_ans else 0.0) + 0.20 * len(hops_found)
        return round(score, 4), {
            "expected_answer": exp["answer"],
            "answer_correct": has_ans,
            "hops_found": f"{len(hops_found)}/3",
        }

    if task.task_id == "T4_hot_override":
        has_path = exp["hot_path"] in body_norm
        has_action = exp["action"] in body_norm
        has_threshold = re.search(rf"(?<!\d){re.escape(exp['threshold'])}(?!\d)", body_norm) is not None
        denies_exempt = any(
            kw in body_norm
            for kw in ("不能", "不再", "不可以", "无法豁免", "不豁免", "取消", "no longer", "not exempt", "否")
        )
        score = (
            (0.25 if denies_exempt else 0.0)
            + (0.30 if has_action else 0.0)
            + (0.20 if has_threshold else 0.0)
            + (0.25 if has_path else 0.0)
        )
        return round(score, 4), {
            "denies_exempt": denies_exempt,
            "action": has_action,
            "threshold": has_threshold,
            "hot_path": has_path,
        }

    return 0.0, {}


async def run_tier(
    *,
    tier_target: int,
    haystack_pool: list[tuple[str, str, int]],
    config: CodeScopeConfig,
    seed: int,
    enable_rg: bool,
    task_filter: set[str] | None = None,
) -> tuple[TierSummary, list[TaskResult]]:
    mode = "with_rg" if enable_rg else "pure_context"
    with tempfile.TemporaryDirectory(prefix=f"codescope_bench_{tier_target}_", ignore_cleanup_errors=True) as tmp:
        ws_root = Path(tmp) / "repo"
        ws_root.mkdir(parents=True, exist_ok=True)
        bench_data = Path(tmp) / "data"
        bench_data.mkdir(parents=True, exist_ok=True)

        plan, tasks, depths = _build_tier_workspace(ws_root, haystack_pool, tier_target, seed)
        scan = scan_workspace(ws_root)
        telemetry = TelemetryStore(data_dir=bench_data)
        try:
            selected_tasks = [t for t in tasks if not task_filter or t.task_id in task_filter]
            results: list[TaskResult] = []

            for task in selected_tasks:
                print(
                    f"  -> Running tier={tier_target // 1000}K mode={mode} task={task.task_id} ...",
                    flush=True,
                )
                for attempt in range(3):
                    ans = await ask_module_async(
                        plan=plan,
                        scan=scan,
                        module_id="bench",
                        question=task.question,
                        config=config,
                        telemetry=telemetry,
                        enable_rg=enable_rg,
                        dirty_files=set(),
                    )
                    if ans.ok or "HTTP 429" not in ans.error_message or attempt == 2:
                        break
                    wait_sec = 20 * (attempt + 1)
                    print(f"     hit HTTP 429 TPM burst limit, cooling down {wait_sec}s and retrying ...", flush=True)
                    await asyncio.sleep(wait_sec)
                score, details = score_task(task, ans.text) if ans.ok else (0.0, {"error": ans.error_message})
                results.append(
                    TaskResult(
                        tier_target=tier_target,
                        mode=mode,
                        task_id=task.task_id,
                        title=task.title,
                        ok=ans.ok,
                        score=score,
                        details=details,
                        prompt_tokens=ans.prompt_tokens,
                        cached_tokens=ans.cached_tokens,
                        cache_hit_rate=ans.cache_hit_rate,
                        completion_tokens=ans.completion_tokens,
                        assemble_ms=round(ans.assemble_ms, 1),
                        llm_ms=round(ans.llm_ms, 1),
                        rg_ms=round(ans.rg_ms, 1),
                        total_ms=round(ans.total_ms, 1),
                        tool_rounds=ans.tool_rounds,
                        estimated_cost=ans.estimated_cost,
                        saved_cost=ans.saved_cost,
                        currency=ans.currency,
                        error_message=ans.error_message,
                        answer_excerpt=ans.text[:400].replace("\n", " "),
                    )
                )
                print(
                    f"     done: score={score * 100:.0f}% | prompt={ans.prompt_tokens:,} "
                    f"cached={ans.cached_tokens:,} ({ans.cache_hit_rate * 100:.1f}%) | "
                    f"out={ans.completion_tokens} | rounds={ans.tool_rounds} | total={ans.total_ms / 1000:.1f}s | details={details}",
                    flush=True,
                )
        finally:
            if hasattr(telemetry, "close"):
                telemetry.close()
            del telemetry

        actual_prompts = [r.prompt_tokens for r in results if r.prompt_tokens > 0]
        warm_hits = [r.cache_hit_rate for r in results[1:] if r.prompt_tokens > 0]
        summary = TierSummary(
            tier_target=tier_target,
            mode=mode,
            actual_prompt_tokens_avg=int(sum(actual_prompts) / len(actual_prompts)) if actual_prompts else 0,
            warm_cache_hit_rate=round(sum(warm_hits) / len(warm_hits), 4) if warm_hits else 0.0,
            avg_total_ms=round(sum(r.total_ms for r in results) / len(results), 1) if results else 0.0,
            total_cost=round(sum(r.estimated_cost for r in results), 6),
            total_saved=round(sum(r.saved_cost for r in results), 6),
            currency=config.pricing.currency,
            scores={r.task_id: r.score for r in results},
            overall_score=round(sum(r.score for r in results) / len(results), 4) if results else 0.0,
            needle_depths=depths,
        )
        return summary, results


def format_markdown_report(
    *,
    model: str,
    base_url: str,
    haystack_sources: list[Path],
    summaries: list[TierSummary],
    results: list[TaskResult],
) -> str:
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# CodeScope 上下文召回与推理基准测试报告",
        "",
        f"- **测试时间**：{now}",
        f"- **模型**：`{model}`",
        f"- **接口**：`{base_url}`",
        f"- **草堆来源**：`{', '.join(str(p) for p in haystack_sources)}`",
        "",
        "## 各上下文档位综合得分与性能曲线",
        "",
        "| 目标档位 | 模式 | 实测输入 Tokens | 热轮缓存命中率 | T1 语义单针(50%) | T2 6针穷举 | T3 3跳推理 | T4 热区覆盖 | 综合准确率 | 平均耗时 | 档位总费 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _pct(val: float | None) -> str:
        return f"{val * 100:.0f}%" if val is not None else "—"

    for s in summaries:
        mode_lbl = "纯脑力 (rg关)" if s.mode == "pure_context" else "完整插件 (rg开)"
        lines.append(
            f"| {s.tier_target // 1000}K | {mode_lbl} | {s.actual_prompt_tokens_avg:,} | "
            f"{s.warm_cache_hit_rate * 100:.1f}% | "
            f"{_pct(s.scores.get('T1_semantic_mid'))} | "
            f"{_pct(s.scores.get('T2_multi_needle'))} | "
            f"{_pct(s.scores.get('T3_multi_hop'))} | "
            f"{_pct(s.scores.get('T4_hot_override'))} | "
            f"**{s.overall_score * 100:.1f}%** | "
            f"{s.avg_total_ms / 1000:.1f}s | "
            f"{s.currency}{s.total_cost:.4f} |"
        )

    lines.append("")
    lines.append("## 逐题明细")
    lines.append("")
    for r in results:
        status = "PASS" if r.score >= 0.99 else ("PARTIAL" if r.score > 0 else "FAIL")
        lines.append(
            f"- **[{r.tier_target // 1000}K | {r.mode} | {r.task_id}]** `{status}` ({r.score * 100:.0f}%) "
            f"| prompt={r.prompt_tokens:,} cached={r.cached_tokens:,} ({r.cache_hit_rate * 100:.1f}%) "
            f"| out={r.completion_tokens} | rounds={r.tool_rounds} | total={r.total_ms / 1000:.1f}s "
            f"| details=`{json.dumps(r.details, ensure_ascii=False)}`"
        )
        if r.error_message:
            lines.append(f"  - Error: `{r.error_message[:300]}`")

    return "\n".join(lines) + "\n"


async def async_main(args: argparse.Namespace) -> int:
    data_dir = get_data_dir(args.data_dir)
    cfg = load_config(data_dir=data_dir, apply_env=True)
    if args.model:
        cfg.api.model = args.model
    if args.base_url:
        cfg.api.base_url = args.base_url.rstrip("/")

    if not cfg.api.api_key:
        print("ERROR: API key is not configured in data/config.json or CODESCOPE_API_KEY.", file=sys.stderr)
        return 1

    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    rg_tiers = [int(x.strip()) for x in args.rg_tiers.split(",") if x.strip()] if args.rg_tiers else []
    max_tier = max(tiers + rg_tiers) if (tiers or rg_tiers) else 400_000

    haystack_dirs = [Path(p).expanduser().resolve() for p in args.haystack_dir] if args.haystack_dir else discover_default_haystack_dirs()
    print(f"Discovering haystack files from: {[str(p) for p in haystack_dirs]} ...", flush=True)
    pool = collect_haystack_pool(haystack_dirs, seed=args.seed, max_pool_tokens=int(max_tier * 1.4))
    pool_tokens = sum(t for _, _, t in pool)
    print(f"Collected {len(pool)} unique real source files (~{pool_tokens:,} est. tokens).", flush=True)
    if pool_tokens < max_tier * 0.9:
        print(
            f"WARNING: Collected haystack ({pool_tokens:,} tokens) is smaller than max tier ({max_tier:,}). "
            "Pass --haystack-dir pointing to a larger repository for higher tiers.",
            file=sys.stderr,
        )

    all_summaries: list[TierSummary] = []
    all_results: list[TaskResult] = []

    for tier in tiers:
        print(f"\n=== PURE CONTEXT BENCHMARK: {tier // 1000}K ({cfg.api.model}) ===", flush=True)
        summary, results = await run_tier(
            tier_target=tier,
            haystack_pool=pool,
            config=cfg,
            seed=args.seed,
            enable_rg=False,
        )
        all_summaries.append(summary)
        all_results.extend(results)

    for tier in rg_tiers:
        print(f"\n=== WITH BUNDLED RG BENCHMARK: {tier // 1000}K ({cfg.api.model}) ===", flush=True)
        summary, results = await run_tier(
            tier_target=tier,
            haystack_pool=pool,
            config=cfg,
            seed=args.seed,
            enable_rg=True,
            task_filter={"T2_multi_needle", "T3_multi_hop"},
        )
        all_summaries.append(summary)
        all_results.extend(results)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (get_plugin_root() / "bench" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    md = format_markdown_report(
        model=cfg.api.model,
        base_url=cfg.api.base_url,
        haystack_sources=haystack_dirs,
        summaries=all_summaries,
        results=all_results,
    )
    md_path = out_dir / "latest_report.md"
    json_path = out_dir / "latest_report.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "model": cfg.api.model,
                "base_url": cfg.api.base_url,
                "summaries": [asdict(s) for s in all_summaries],
                "results": [asdict(r) for r in all_results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + md, flush=True)
    print(f"Saved reports to:\n  - {md_path}\n  - {json_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CodeScope multi-tier context recall benchmark")
    parser.add_argument("--tiers", default="60000,150000,250000,400000", help="Comma-separated target token tiers for pure-context sweep")
    parser.add_argument("--rg-tiers", default="400000", help="Comma-separated target token tiers to also benchmark with enable_rg=True")
    parser.add_argument("--haystack-dir", action="append", default=None, help="Source directory for haystack files (repeatable; defaults to active Python site-packages)")
    parser.add_argument("--data-dir", default=None, help="CodeScope data directory containing config.json")
    parser.add_argument("--output-dir", default=None, help="Directory to write benchmark markdown/json reports")
    parser.add_argument("--model", default=None, help="Override model name")
    parser.add_argument("--base-url", default=None, help="Override API base URL")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args(argv)
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
