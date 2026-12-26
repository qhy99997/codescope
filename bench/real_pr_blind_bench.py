"""Zero-Bias Real-PR Blind Benchmark on Hono v5.0.6 (2026-12-26 commits).

Eliminates ALL synthetic/self-testing bias:
  - ZERO artificial code injections and ZERO unique salt tags.
  - Uses 40 real post-cutoff human commits (0c906aa..HEAD, 27 modified real TypeScript files)
    inside Hono's ~251K-token `src` shard, with ALL test files excluded from expert context.
  - Replays two real commit waves:
      Wave 0 (0c906aa): Baseline init & cold warmup
      Wave 1 (315b8f3): +20 real commits (~14 files changed) -> Q1 (method-override), Q3 (cookie)
      Wave 2 (HEAD):    +40 real commits (27 files changed, ~10K-18K messy diff!) -> Q2 (etag), Q4 (accepts), Q5 (proxy), Q6 (stream + ssg)
  - Compares 3 real production CodeScope modes head-to-head (`enable_rg=False`, auto-rebase disabled to stress high-water diffs):
      1. A_cold_hot : Legacy single-copy cold/hot migration (accuracy ceiling reference)
      2. B_diff_W   : Frozen baseline + production `git diff -W` (300-line per-file fallback to -U5)
      3. B_diff_U5  : Frozen baseline + production `git diff -U5`

Usage:
    python bench/real_pr_blind_bench.py --repo-dir <path/to/hono> --dry-run
    python bench/real_pr_blind_bench.py --repo-dir <path/to/hono> --cooldown 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from codescope import get_plugin_root
from codescope.agy_backend import AgyWorkerPool
from codescope.config import CodeScopeConfig, ContextConfig, ShardingConfig, load_config
from codescope.llm_client import _chat_completions_url, _post_completion, extract_usage, is_backend_configured
from codescope.prompt_builder import assemble_module_prompt, get_git_dirty_files
from codescope.scanner import scan_workspace
from codescope.sharder import ensure_shard_plan
from codescope.snapshot import ensure_baseline_snapshot, snapshot_known_files
from codescope.telemetry import compute_cost_metrics

HONO_IGNORE_GLOBS: list[str] = [
    "**/*.test.ts",
    "**/*.test.tsx",
    "**/tests/**",
    "**/test/**",
    "benchmarks/**",
    "runtime-tests/**",
    "build/**",
    "adapters/**",
    "docs/**",
    ".github/**",
]

BASE_COMMIT = "0c906aa"
WAVE1_COMMIT = "315b8f3"
WAVE2_COMMIT = "HEAD"

MODES: tuple[tuple[str, str, ContextConfig], ...] = (
    (
        "A_cold_hot",
        "A: 冷热迁移 (单副本对照上限)",
        ContextConfig(update_mode="cold_hot", auto_rebase_enabled=False),
    ),
    (
        "B_diff_W",
        "B1: 冻结基线 + git diff -W (300行降级-U5)",
        ContextConfig(
            update_mode="diff_overlay",
            diff_context_mode="function",
            diff_unified_lines=5,
            diff_max_function_lines=300,
            auto_rebase_enabled=False,
        ),
    ),
    (
        "B_diff_U5",
        "B2: 冻结基线 + git diff -U5",
        ContextConfig(
            update_mode="diff_overlay",
            diff_context_mode="unified",
            diff_unified_lines=5,
            diff_max_function_lines=300,
            auto_rebase_enabled=False,
        ),
    ),
)

QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "W0_warmup",
        "wave": 0,
        "is_warmup": True,
        "title": "基线预热 (0c906aa)",
        "question": "在当前基线代码的 `src/middleware/method-override/index.ts` 中，哪一个 HTTP 方法会直接跳过 method override？简答即可。",
    },
    {
        "id": "Q1_method_override",
        "wave": 1,
        "is_warmup": False,
        "title": "Q1: method-override 1行改动 (Wave 1)",
        "question": (
            "在当前最新生效的 `methodOverride` 中间件中，哪些 HTTP 请求方法会直接跳过 method override 处理（直接 `return await next()`）？"
            "对于 `HEAD` 和 `OPTIONS` 请求，当前代码是否还会尝试执行重写？请给出精确代码条件与相对路径。"
        ),
    },
    {
        "id": "Q3_cookie_canonical",
        "wave": 1,
        "is_warmup": False,
        "title": "Q3: signed cookie 3行规范校验 (Wave 1)",
        "question": (
            "在签名 Cookie 的校验函数 `verifySignature` 中，如果客户端传入了一个非规范（non-canonical）的 Base64 签名"
            "（能被 `atob` 解码但重新 `btoa` 编码后与原字符串不一致），当前最新代码会直接返回 `false` 拒绝，还是放行进入 `crypto.subtle.verify`？"
            "请给出精确校验逻辑与相对路径。"
        ),
    },
    {
        "id": "Q2_etag_sse",
        "wave": 2,
        "is_warmup": False,
        "title": "Q2: etag 1行 SSE 跳过 (Wave 2, 27文件混乱diff)",
        "question": (
            "当下游响应没有自带 `ETag` 头、但 `Content-Type` 为 `text/event-stream; charset=utf-8` 时，"
            "当前最新 `etag` 中间件是否还会尝试读取 `res.clone().body` 来计算摘要生成 ETag？请给出精确判断条件与相对路径。"
        ),
    },
    {
        "id": "Q4_accepts_wildcard",
        "wave": 2,
        "is_warmup": False,
        "title": "Q4: accepts 7行通配符拒绝默认逻辑 (Wave 2)",
        "question": (
            "在 `defaultMatch` 函数中，假设 `supports = ['text/html', 'application/json']`、`default = 'text/html'`，"
            "而请求头 `Accept` 解析出 `text/html; q=0, */*; q=0.8`（显式拒绝了默认类型 `text/html` 但带通配符 `*/*`）。"
            "按当前最新生效代码，`defaultMatch` 最终会返回 `'text/html'` 还是 `'application/json'`？请给出具体判断逻辑与相对路径。"
        ),
    },
    {
        "id": "Q5_proxy_headers_stash",
        "wave": 2,
        "is_warmup": False,
        "title": "Q5: proxy 5个删除头 + WeakMap 保活 (Wave 2)",
        "question": (
            "在 `proxy()` 转发请求给上游 `fetch` 之前，当前最新代码显式从最终 `req.headers` 删除了哪 5 个请求头（请全部列出）？"
            "另外，为了防止运行时（如 undici）回收上游 `Response` 导致 body 被取消，当前代码采用了什么数据结构与变量名来保活上游 `Response`？请给出相对路径。"
        ),
    },
    {
        "id": "Q6_stream_and_ssg",
        "wave": 2,
        "is_warmup": False,
        "title": "Q6: stream.onAbort + ssg 双文件联动 (Wave 2)",
        "question": (
            "请同时核查两处当前最新实现：\n"
            "1. 在 `StreamingApi` 中，如果流已经处于 `aborted === true` 状态后，业务代码才调用 `stream.onAbort(listener)` 注册监听，"
            "这个 `listener` 会被立刻触发调用，还是只会被推入 `abortSubscribers`？\n"
            "2. 在 `toSSG` 中，如果传入的输出目录 `dir` 是根目录（如 `'/'` 或 `'\\'`），当前代码会怎么处理（给出报错行为/信息）？"
            "另外，为了支持带正则参数的路由生成静态文件，`src/helper/ssg/utils.ts` 新增了什么辅助函数名？"
        ),
    },
]


@dataclass
class BlindCallResult:
    mode: str
    qid: str
    wave: int
    is_warmup: bool
    ok: bool
    score: float
    details: dict[str, Any]
    cold_tokens_est: int
    shared_tokens_est: int
    layer4_tokens_est: int
    total_tokens_est: int
    diff_engine: str
    fallback_count: int
    prompt_tokens: int
    cached_tokens: int
    uncached_tokens: int
    cache_hit_rate: float
    completion_tokens: int
    assemble_ms: float
    llm_ms: float
    estimated_cost: float
    currency: str
    error_message: str = ""
    answer_full: str = ""


def _git(repo: Path, args: list[str]) -> str:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        timeout=30,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.decode('utf-8', errors='replace')}")
    return proc.stdout.decode("utf-8", errors="replace")


def _checkout_wave_as_working_tree(repo: Path, target_commit: str, base_mtime_ns: int, offset_sec: int) -> list[str]:
    """Apply target_commit's tree onto working directory (keeping HEAD at BASE_COMMIT, simulating real uncommitted edits!)."""
    changed = _git(repo, ["diff", "--name-only", BASE_COMMIT, target_commit]).splitlines()
    # Cleanly check out target_commit files into working tree without moving HEAD
    _git(repo, ["checkout", target_commit, "--", "."])
    # Reset index back to HEAD so git diff BASE_COMMIT shows all changes in working tree
    _git(repo, ["reset", "--quiet", BASE_COMMIT])
    # Remove any files deleted between BASE_COMMIT and target_commit
    deleted = _git(repo, ["diff", "--name-only", "--diff-filter=D", BASE_COMMIT, target_commit]).splitlines()
    for rel in deleted:
        p = repo / rel
        if p.exists():
            p.unlink()
    ts = base_mtime_ns + offset_sec * 1_000_000_000
    for rel in changed:
        p = repo / rel
        if p.is_file():
            os.utime(p, ns=(ts, ts))
    return changed


def grade_real_pr_answer(qid: str, text: str) -> tuple[float, dict[str, Any]]:
    t = text.replace("\\", "/")
    low = t.lower()

    if qid == "W0_warmup":
        ok = "get" in low
        return (1.0 if ok else 0.0), {"mentions_get": ok}

    if qid == "Q1_method_override":
        has_get = "get" in low
        has_head = "head" in low
        has_opt = "options" in low
        denies_override = any(k in t for k in ("不会", "不尝试", "跳过", "不再", "直接", "not override", "skip"))
        has_path = "method-override/index.ts" in t
        score = (
            (0.25 if (has_get and has_head and has_opt) else 0.0)
            + (0.35 if ("head" in low and "options" in low and denies_override) else 0.0)
            + (0.25 if ("get|head|options" in low or ("head" in low and "options" in low and "test(" in low)) else 0.0)
            + (0.15 if has_path else 0.0)
        )
        return round(score, 4), {
            "get_head_options": has_get and has_head and has_opt,
            "denies_override": denies_override,
            "has_regex_or_cond": "get|head|options" in low,
            "has_path": has_path,
        }

    if qid == "Q3_cookie_canonical":
        rejects = any(k in t for k in ("直接返回 `false`", "返回 `false`", "返回 false", "直接拒绝", "return false", "拒绝"))
        has_btoa = "btoa(" in t and "atob(" in t
        has_path = "utils/cookie.ts" in t
        score = (0.45 if rejects else 0.0) + (0.40 if has_btoa else 0.0) + (0.15 if has_path else 0.0)
        return round(score, 4), {"rejects": rejects, "has_btoa_atob": has_btoa, "has_path": has_path}

    if qid == "Q2_etag_sse":
        skips = any(k in t for k in ("不会", "直接 return", "跳过", "不再", "不尝试", "直接返回", "return", "skip"))
        has_sse_re = "text/event-stream" in low or "text\\/event-stream" in low
        has_path = "etag/index.ts" in t
        score = (0.45 if skips else 0.0) + (0.40 if has_sse_re else 0.0) + (0.15 if has_path else 0.0)
        return round(score, 4), {"skips_sse": skips, "has_sse_pattern": has_sse_re, "has_path": has_path}

    if qid == "Q4_accepts_wildcard":
        # Must conclude 'application/json' (NOT 'text/html')
        has_json = "application/json" in low
        # Check conclusion explicitly picks application/json
        concludes_json = bool(
            re.search(r"(?:返回|结果|return)[^。\n]{0,40}application/json", low)
            or "最终会返回 `'application/json'`" in low
            or "`'application/json'`" in low
            or "`application/json`" in low
        )
        has_logic = ("isrejected" in low or "q === 0" in low) and ("allowsanytype" in low or "getspecificity" in low or "supports.find" in low)
        has_path = "accepts/accepts.ts" in t
        score = (0.50 if (has_json and concludes_json) else 0.0) + (0.35 if has_logic else 0.0) + (0.15 if has_path else 0.0)
        return round(score, 4), {
            "concludes_application_json": has_json and concludes_json,
            "has_new_logic": has_logic,
            "has_path": has_path,
        }

    if qid == "Q5_proxy_headers_stash":
        headers_5 = ["transfer-encoding", "keep-alive", "connection", "expect", "accept-encoding"]
        found_hdrs = [h for h in headers_5 if h in low]
        has_weakmap = "weakmap" in low
        has_stash_name = "upstreamresponsestash" in low
        has_path = "proxy/index.ts" in t
        score = (
            0.50 * (len(found_hdrs) / 5.0)
            + (0.20 if has_weakmap else 0.0)
            + (0.20 if has_stash_name else 0.0)
            + (0.10 if has_path else 0.0)
        )
        return round(score, 4), {
            "headers_found": f"{len(found_hdrs)}/5",
            "missing_headers": [h for h in headers_5 if h not in low],
            "has_weakmap": has_weakmap,
            "has_stash_name": has_stash_name,
            "has_path": has_path,
        }

    if qid == "Q6_stream_and_ssg":
        calls_immediately = any(k in t for k in ("立刻", "立即", "直接触发", "直接调用", "callListener", "immediately"))
        root_throws = ("throw" in low or "抛出" in t or "错误" in t) and ("root directory" in low or "根目录" in t)
        has_helper = "removeParamRegExp" in t
        score = (0.35 if calls_immediately else 0.0) + (0.35 if root_throws else 0.0) + (0.30 if has_helper else 0.0)
        return round(score, 4), {
            "onAbort_calls_immediately": calls_immediately,
            "ssg_root_throws": root_throws,
            "has_removeParamRegExp": has_helper,
        }

    return 0.0, {}


async def run_mode(
    *,
    mode_id: str,
    mode_label: str,
    ctx_cfg: ContextConfig,
    source_repo: Path,
    api_cfg: CodeScopeConfig,
    dry_run: bool,
    cooldown: float,
) -> list[BlindCallResult]:
    with tempfile.TemporaryDirectory(prefix=f"codescope_hono_{mode_id}_", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "hono"
        data_dir = Path(tmp) / "data"
        shutil.copytree(source_repo, repo)

        # Resolve commits before detaching HEAD to BASE_COMMIT
        wave1_sha = _git(repo, ["rev-parse", WAVE1_COMMIT]).strip()
        wave2_sha = _git(repo, ["rev-parse", WAVE2_COMMIT]).strip()
        _git(repo, ["checkout", "--quiet", BASE_COMMIT])

        # Assign deterministic baseline mtimes on BASE_COMMIT
        sh_cfg = ShardingConfig(target_tokens=260_000, max_tokens=320_000, shared_base_max_tokens=20_000, separate_tests=True)
        scan_pre = scan_workspace(repo, ignore_globs=HONO_IGNORE_GLOBS)
        base_ns = 1_700_000_000_000_000_000
        for idx, sf in enumerate(sorted(scan_pre.files, key=lambda x: x.rel_path)):
            ts = base_ns + idx * 1_000_000_000
            os.utime(sf.abs_path, ns=(ts, ts))

        plan, scan0, _ = ensure_shard_plan(repo, sh_cfg, data_dir=data_dir, refresh=True, ignore_globs=HONO_IGNORE_GLOBS)
        snap = ensure_baseline_snapshot(repo, plan, scan0, data_dir=data_dir, force_rebuild=False) if ctx_cfg.update_mode == "diff_overlay" else None
        target_mod = next(s.module_id for s in plan.shards if s.module_id == "src" or "src/**" in s.globs)

        url = _chat_completions_url(api_cfg.api.base_url)
        headers = {"Authorization": f"Bearer {api_cfg.api.api_key}", "Content-Type": "application/json"}
        use_agy = api_cfg.api.provider == "agy_cli"
        agy_pool = AgyWorkerPool() if use_agy else None
        results: list[BlindCallResult] = []
        current_wave = 0

        try:
            async with httpx.AsyncClient(timeout=api_cfg.api.timeout_seconds) as client:
                for q in QUESTIONS:
                    if q["wave"] != current_wave:
                        current_wave = q["wave"]
                        sha = wave1_sha if current_wave == 1 else wave2_sha
                        changed = _checkout_wave_as_working_tree(repo, sha, plan.baseline_mtime_ns, current_wave * 100)
                        print(f"    [Wave {current_wave} -> {sha[:7]}] working-tree files touched: {len(changed)}", flush=True)

                    scan_now = scan_workspace(
                        repo,
                        ignore_globs=HONO_IGNORE_GLOBS,
                        known_files=snapshot_known_files(snap) if snap is not None else None,
                    )
                    dirty = None if snap is not None else get_git_dirty_files(repo)
                    assembled = assemble_module_prompt(
                        plan,
                        scan_now,
                        target_mod,
                        q["question"],
                        dirty_files=dirty,
                        max_tokens=360_000,
                        context_cfg=ctx_cfg,
                        snapshot=snap,
                    )
                    # Ensure B_diff_W and B_diff_U5 have distinct system prompts so upstream KV cache keys stay isolated
                    msgs = [dict(m) for m in assembled.messages]
                    if mode_id == "B_diff_U5":
                        msgs[0]["content"] += "\n[Diff Format: unified -U5]"
                    elif mode_id == "B_diff_W":
                        msgs[0]["content"] += "\n[Diff Format: function-context -W with -U5 cap]"

                    if dry_run:
                        print(
                            f"  [DRY {mode_id:10s}] {q['id']:22s} cold={assembled.cold_tokens:7,d} sh={assembled.shared_base_tokens:5,d} "
                            f"L4={assembled.hot_tokens:6,d} total={assembled.total_prompt_tokens_est:7,d} "
                            f"eng={assembled.diff_engine:8s} fallbacks={len(assembled.diff_fallback_files)} ({assembled.diff_fallback_files[:3]})",
                            flush=True,
                        )
                        results.append(
                            BlindCallResult(
                                mode=mode_id, qid=q["id"], wave=q["wave"], is_warmup=q["is_warmup"], ok=True, score=1.0,
                                details={"dry_run": True}, cold_tokens_est=assembled.cold_tokens,
                                shared_tokens_est=assembled.shared_base_tokens, layer4_tokens_est=assembled.hot_tokens,
                                total_tokens_est=assembled.total_prompt_tokens_est, diff_engine=assembled.diff_engine,
                                fallback_count=len(assembled.diff_fallback_files), prompt_tokens=0, cached_tokens=0,
                                uncached_tokens=0, cache_hit_rate=0.0, completion_tokens=0,
                                assemble_ms=round(assembled.assemble_ms, 1), llm_ms=0.0, estimated_cost=0.0,
                                currency=api_cfg.pricing.currency,
                            )
                        )
                        continue

                    print(
                        f"  -> [{mode_id:10s}] {q['id']:22s} est={assembled.total_prompt_tokens_est:7,d} "
                        f"L4={assembled.hot_tokens:6,d} fallbacks={len(assembled.diff_fallback_files)} ...",
                        flush=True,
                    )

                    try:
                        if use_agy:
                            assert agy_pool is not None
                            agy_res = await agy_pool.run_module_turn(
                                workspace_root=repo,
                                module_id=target_mod,
                                assembled=assembled,
                                prompt_question=q["question"],
                                config=api_cfg,
                                data_dir=data_dir,
                                keep_warm=True,
                            )
                            if not agy_res.ok:
                                raise RuntimeError(agy_res.error_message or "agy_cli error")
                            pt, ct, ot = agy_res.prompt_tokens, agy_res.cached_tokens, agy_res.completion_tokens
                            llm_ms = agy_res.llm_ms
                            ans_text = agy_res.text
                        else:
                            body: dict[str, Any] = {
                                "model": api_cfg.api.model,
                                "messages": msgs,
                                "temperature": 0.0,
                            }
                            if api_cfg.api.max_output_tokens > 0:
                                body["max_tokens"] = api_cfg.api.max_output_tokens
                            resp, llm_ms = await _post_completion(
                                client, url, headers, body, max_retries=4, retry_base_seconds=10.0
                            )
                            if resp.status_code >= 400:
                                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                            payload = resp.json()
                            pt, ct, ot = extract_usage(payload)
                            ans_text = str((((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
                        hit_rate, est_cost, _ = compute_cost_metrics(pt, ct, ot, api_cfg.pricing)
                        score, details = grade_real_pr_answer(q["id"], ans_text)
                        res = BlindCallResult(
                            mode=mode_id, qid=q["id"], wave=q["wave"], is_warmup=q["is_warmup"], ok=True, score=score,
                            details=details, cold_tokens_est=assembled.cold_tokens,
                            shared_tokens_est=assembled.shared_base_tokens, layer4_tokens_est=assembled.hot_tokens,
                            total_tokens_est=assembled.total_prompt_tokens_est, diff_engine=assembled.diff_engine,
                            fallback_count=len(assembled.diff_fallback_files), prompt_tokens=pt, cached_tokens=ct,
                            uncached_tokens=max(0, pt - ct), cache_hit_rate=round(hit_rate, 4), completion_tokens=ot,
                            assemble_ms=round(assembled.assemble_ms, 1), llm_ms=round(llm_ms, 1),
                            estimated_cost=round(est_cost, 6), currency=api_cfg.pricing.currency,
                            answer_full=ans_text,
                        )
                        print(
                            f"     {'PASS' if score >= 0.999 else 'PART' if score > 0 else 'FAIL'} "
                            f"score={score*100:5.1f}% | prompt={pt:7,d} cached={ct:7,d} ({hit_rate*100:5.1f}%) "
                            f"uncached={pt-ct:6,d} | llm={llm_ms/1000:4.1f}s | cost=¥{est_cost:.4f} | {details}",
                            flush=True,
                        )
                    except Exception as exc:
                        res = BlindCallResult(
                            mode=mode_id, qid=q["id"], wave=q["wave"], is_warmup=q["is_warmup"], ok=False, score=0.0,
                            details={"error": str(exc)[:200]}, cold_tokens_est=assembled.cold_tokens,
                            shared_tokens_est=assembled.shared_base_tokens, layer4_tokens_est=assembled.hot_tokens,
                            total_tokens_est=assembled.total_prompt_tokens_est, diff_engine=assembled.diff_engine,
                            fallback_count=len(assembled.diff_fallback_files), prompt_tokens=0, cached_tokens=0,
                            uncached_tokens=0, cache_hit_rate=0.0, completion_tokens=0,
                            assemble_ms=round(assembled.assemble_ms, 1), llm_ms=0.0, estimated_cost=0.0,
                            currency=api_cfg.pricing.currency, error_message=str(exc)[:300],
                        )
                        print(f"     ERROR: {exc}", flush=True)

                    results.append(res)
                    if cooldown > 0:
                        await asyncio.sleep(cooldown)
        finally:
            if agy_pool is not None:
                await agy_pool.close_current_loop_workers()

        return results


async def main_async(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    cfg = load_config(apply_env=True)
    if args.model:
        cfg.api.model = args.model
    if not args.dry_run and not is_backend_configured(cfg):
        print("ERROR: Backend not configured (missing API key or agy CLI).", file=sys.stderr)
        return 2

    selected_mode_ids = (
        {m.strip() for m in args.modes.split(",") if m.strip()}
        if args.modes
        else {m[0] for m in MODES}
    )
    active_modes = tuple(m for m in MODES if m[0] in selected_mode_ids)

    print("=" * 88)
    print(
        f"Zero-Bias Real-PR Blind Bench (Hono v5.0.6, 0c906aa..HEAD, 27 real files) | "
        f"provider={cfg.api.provider} model={cfg.api.model}"
    )
    print("=" * 88, flush=True)

    all_results: list[BlindCallResult] = []
    for mode_id, mode_label, ctx_cfg in active_modes:
        print(f"\n>>> {mode_label}", flush=True)
        recs = await run_mode(
            mode_id=mode_id,
            mode_label=mode_label,
            ctx_cfg=ctx_cfg,
            source_repo=repo_dir,
            api_cfg=cfg,
            dry_run=args.dry_run,
            cooldown=args.cooldown,
        )
        all_results.extend(recs)

    if args.dry_run:
        print("\nDRY-RUN COMPLETE.")
        return 0

    out_dir = get_plugin_root() / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", cfg.api.model)

    # Render concise markdown summary
    lines = [
        "# CodeScope 零盐值真实开源 PR 盲测报告（Hono v5.0.6 · 2026-12-26）",
        "",
        f"- **测试时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **模型**：`{cfg.api.model}`（后端：`{cfg.api.provider}`） | **纯上下文** `enable_rg=False` | **测试文件已全部排除**",
        f"- **真实提交区间**：`{BASE_COMMIT}` → `{WAVE1_COMMIT}` (+20 commits) → `{WAVE2_COMMIT}` (+40 commits, 27 个真实修改文件)",
        "",
        "## 一、三组策略总览（6 道真实 PR 行为题，不含首次预热）",
        "",
        "| 策略 | 综合准确率 | Q1 | Q3 | Q2 | Q4 | Q5 | Q6 | 迭代缓存命中率 | 累计未命中 Tokens | Wave2 L4 估算 | 平均耗时 | 迭代总费 (含预热) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_id, mode_label, _ in active_modes:
        recs = [r for r in all_results if r.mode == mode_id]
        ev = [r for r in recs if not r.is_warmup]
        avg_sc = sum(r.score for r in ev) / max(1, len(ev))
        pt = sum(r.prompt_tokens for r in ev)
        ct = sum(r.cached_tokens for r in ev)
        un = sum(r.uncached_tokens for r in ev)
        hit = ct / pt if pt else 0.0
        avg_s = sum(r.llm_ms for r in ev) / max(1, len(ev)) / 1000.0
        ev_cost = sum(r.estimated_cost for r in ev)
        tot_cost = sum(r.estimated_cost for r in recs)
        w2_l4 = max((r.layer4_tokens_est for r in ev if r.wave == 2), default=0)
        by_q = {r.qid: r.score for r in ev}
        lines.append(
            f"| {mode_label} | **{avg_sc*100:.1f}%** "
            f"| {by_q.get('Q1_method_override',0)*100:.0f}% "
            f"| {by_q.get('Q3_cookie_canonical',0)*100:.0f}% "
            f"| {by_q.get('Q2_etag_sse',0)*100:.0f}% "
            f"| {by_q.get('Q4_accepts_wildcard',0)*100:.0f}% "
            f"| {by_q.get('Q5_proxy_headers_stash',0)*100:.0f}% "
            f"| {by_q.get('Q6_stream_and_ssg',0)*100:.0f}% "
            f"| **{hit*100:.1f}%** | {un:,} | {w2_l4:,} | {avg_s:.1f}s | ¥{ev_cost:.4f} (¥{tot_cost:.4f}) |"
        )

    lines.extend(["", "## 二、逐题明细", ""])
    for mode_id, mode_label, _ in active_modes:
        lines.append(f"### {mode_label}")
        lines.append("")
        lines.append("| 题目 | 得分 | Prompt | Cached | 未命中 | 命中率 | L4 估算 | 降级文件数 | 耗时 | 费用 | 详情 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in [x for x in all_results if x.mode == mode_id]:
            lines.append(
                f"| `{r.qid}` | {r.score*100:.0f}% | {r.prompt_tokens:,} | {r.cached_tokens:,} | {r.uncached_tokens:,} "
                f"| {r.cache_hit_rate*100:.1f}% | {r.layer4_tokens_est:,} | {r.fallback_count} "
                f"| {r.llm_ms/1000:.1f}s | ¥{r.estimated_cost:.4f} | `{json.dumps(r.details, ensure_ascii=False)}` |"
            )
        lines.append("")

    md_path = out_dir / f"real_pr_hono_{safe_model}.md"
    json_path = out_dir / f"real_pr_hono_{safe_model}.json"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"model": cfg.api.model, "results": [asdict(r) for r in all_results]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved blind benchmark report to:\n  - {md_path}\n  - {json_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-Bias Real-PR Blind Benchmark on Hono")
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--modes", default=None, help="Comma-separated mode IDs (default: all)")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
