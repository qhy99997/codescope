"""Stateless async OpenAI-compatible LLM client with internal rg tool loop and telemetry."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("codescope.llm_client")

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", re.IGNORECASE)
_MAX_RG_TOOL_OUTPUT_CHARS = 32_000
_IRRELEVANT_SENTINEL = "NOT_IN_MODULE"
_IRRELEVANT_GATE_SUFFIX = (
    "\n\n[并行门控规则]\n"
    "请先判断本模块源码与共享契约中是否包含与上述问题直接相关的实现、配置或跨模块调用线索：\n"
    "- 若明确不含相关内容，请**不要调用 `rg_search`**，直接仅输出 `NOT_IN_MODULE`（不要附带任何其他文字或标点）。\n"
    "- 若包含相关代码或直接线索，则正常按系统要求详尽作答。"
)
_FENCED_BLOCK_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")

from codescope.agy_backend import (
    AgyWorkerPool,
    get_default_agy_pool,
    list_agy_models_async,
    resolve_agy_binary,
    run_agy_oneshot_async,
)
from codescope.config import CodeScopeConfig
from codescope.grep_engine import grep_search
from codescope.prompt_builder import AssembledPrompt, assemble_module_prompt
from codescope.scanner import ScanResult
from codescope.sharder import ShardPlan, ShardSpec, resolve_shard_files
from codescope.snapshot import BaselineSnapshot
from codescope.telemetry import RequestTelemetry, TelemetryStore, compute_cost_metrics
from codescope.workspace_state import WorkspaceStateStore


def _safe_record_telemetry(telemetry: TelemetryStore | None, entry: RequestTelemetry) -> None:
    """Persist telemetry best-effort so transient SQLite errors never discard an LLM answer."""
    if telemetry is None:
        return
    try:
        telemetry.record(entry)
    except Exception as exc:
        logger.warning(
            "Failed to record telemetry for module=%s kind=%s: %s",
            entry.module_id,
            entry.kind,
            exc,
        )


def is_backend_configured(config: CodeScopeConfig) -> bool:
    """Return True if the active API provider is ready to accept LLM requests."""
    if config.api.provider == "agy_cli":
        return resolve_agy_binary(config.api.agy_bin) is not None
    return bool(config.api.api_key)

RG_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "rg_search",
        "description": "Read-only regex/text search across the workspace respecting .gitignore and secret filters.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex or literal text pattern to search for.",
                },
                "path_glob": {
                    "type": "string",
                    "description": "Optional file glob filter (e.g., '*.py' or 'src/auth/**').",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Whether the search is case-sensitive. Defaults to true.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching lines to return (1-200). Defaults to 50.",
                },
            },
            "required": ["pattern"],
        },
    },
}


@dataclass
class ExpertAnswer:
    module_id: str
    ok: bool
    text: str
    error_message: str = ""
    assemble_ms: float = 0.0
    llm_ms: float = 0.0
    rg_ms: float = 0.0
    total_ms: float = 0.0
    tool_rounds: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_rate: float = 0.0
    estimated_cost: float = 0.0
    saved_cost: float = 0.0
    currency: str = "¥"
    raw_content: str = ""
    is_irrelevant: bool = False
    probe_skipped_reason: str = ""


def append_irrelevant_gate_instruction(question: str) -> str:
    """Append concise NOT_IN_MODULE gating instruction strictly to the tail of [QUESTION] (zero Layer 1-3 drift)."""
    return f"{question.strip()}{_IRRELEVANT_GATE_SUFFIX}"


def is_not_in_module_response(raw_text: str) -> bool:
    """Return True iff the entire raw response is solely the NOT_IN_MODULE sentinel (case-insensitive)."""
    if not raw_text:
        return False
    cleaned = raw_text.strip()
    if not cleaned or len(cleaned) > 128:
        return False
    m_fence = _FENCED_BLOCK_RE.match(cleaned)
    if m_fence:
        cleaned = m_fence.group(1).strip()
    # Strip surrounding quotes/backticks/whitespace and trailing sentence punctuation iteratively
    while True:
        prev = cleaned
        cleaned = cleaned.strip(" \t\r\n`\"'“”‘’")
        cleaned = cleaned.rstrip(".。!！:：;；")
        if cleaned == prev:
            break
    return cleaned.upper() == _IRRELEVANT_SENTINEL


def extract_usage(payload: dict[str, Any]) -> tuple[int, int, int]:
    """Extract (prompt_tokens, cached_tokens, completion_tokens) across OpenAI/DeepSeek/Gemini/Anthropic gateways."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0

    has_prompt_tokens = usage.get("prompt_tokens") is not None
    raw_prompt = max(0, int(usage.get("prompt_tokens") if has_prompt_tokens else (usage.get("input_tokens") or 0)))
    completion_tokens = max(0, int(usage.get("completion_tokens") or usage.get("output_tokens") or 0))
    total_field = max(0, int(usage.get("total_tokens") or 0))

    cached_tokens = 0
    uses_separate_cache_fields = False
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        cached_tokens = max(0, int(details.get("cached_tokens") or 0))
    elif usage.get("prompt_cache_hit_tokens") is not None:
        cached_tokens = max(0, int(usage.get("prompt_cache_hit_tokens") or 0))
    elif usage.get("cached_tokens") is not None:
        cached_tokens = max(0, int(usage.get("cached_tokens") or 0))
    elif usage.get("cache_read_input_tokens") is not None:
        cached_tokens = max(0, int(usage.get("cache_read_input_tokens") or 0))
        uses_separate_cache_fields = True
    elif usage.get("cache_read_tokens") is not None:
        cached_tokens = max(0, int(usage.get("cache_read_tokens") or 0))
        uses_separate_cache_fields = True

    cache_creation = max(0, int(usage.get("cache_creation_input_tokens") or 0))
    is_anthropic_input = (not has_prompt_tokens) and ("input_tokens" in usage)

    prompt_tokens = raw_prompt
    if uses_separate_cache_fields or (is_anthropic_input and cache_creation > 0):
        if is_anthropic_input:
            prompt_tokens = raw_prompt + cached_tokens + cache_creation
        elif cached_tokens > raw_prompt:
            prompt_tokens = raw_prompt + cached_tokens + cache_creation
        elif total_field > 0 and abs(total_field - (raw_prompt + cached_tokens + cache_creation + completion_tokens)) <= 5:
            prompt_tokens = raw_prompt + cached_tokens + cache_creation
    elif cached_tokens > raw_prompt and is_anthropic_input:
        prompt_tokens = raw_prompt + cached_tokens

    cached_tokens = max(0, min(cached_tokens, prompt_tokens)) if prompt_tokens > 0 else 0
    return prompt_tokens, cached_tokens, completion_tokens


def _chat_completions_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _models_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")]
    if clean.endswith("/models"):
        return clean
    return f"{clean}/models"


async def list_models_async(config: CodeScopeConfig) -> dict[str, Any]:
    """Query available model IDs from either Antigravity CLI (`agy models`) or OpenAI-compatible GET /models."""
    if config.api.provider == "agy_cli":
        return await list_agy_models_async(config)

    if not config.api.api_key:
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": 0.0,
            "models": [],
            "error": "API key is empty. Please configure api_key first.",
        }

    url = _models_url(config.api.base_url)
    headers = {"Authorization": f"Bearer {config.api.api_key}"}
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=min(config.api.timeout_seconds, 25.0)) as client:
            resp = await client.get(url, headers=headers)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code >= 400:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "models": [],
                "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
            }
        payload = resp.json()
        raw_items = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            raw_items = []
        models: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            models.append(
                {
                    "id": str(item["id"]),
                    "status": str(item.get("status") or ""),
                    "context_length": int(item.get("context_length") or item.get("max_input_tokens") or 0),
                    "max_output_tokens": int(item.get("max_output_tokens") or 0),
                    "owned_by": str(item.get("owned_by") or ""),
                }
            )
        models.sort(key=lambda m: (0 if m["status"] in ("", "active") else 1, m["id"].lower()))
        return {
            "ok": True,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "models": models,
            "error": "",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": latency_ms,
            "models": [],
            "error": str(exc),
        }


def _format_answer_footer(
    answer: ExpertAnswer,
    model: str,
    *,
    update_mode: str = "cold_hot",
    diff_engine: str = "cold_hot",
    auto_rebase_reason: str = "",
    provider: str = "openai",
    session_turn: int = 0,
    session_mode: str = "stream_json",
) -> str:
    hit_pct = answer.cache_hit_rate * 100.0
    mode_tag = f"diff_overlay({diff_engine})" if update_mode == "diff_overlay" else "cold_hot"
    if provider == "agy_cli":
        provider_tag = (
            " | backend=agy_cli(acp_fork)"
            if session_mode == "acp_fork"
            else f" | backend=agy_cli(turn={session_turn})"
        )
    else:
        provider_tag = ""
    rebase_tag = f" | auto_rebased=({auto_rebase_reason})" if auto_rebase_reason else ""
    stats = (
        f"[CodeScope Stats] module={answer.module_id} | model={model}{provider_tag} | mode={mode_tag}{rebase_tag} | "
        f"tokens=prompt({answer.prompt_tokens})/cached({answer.cached_tokens}, {hit_pct:.1f}%)/out({answer.completion_tokens}) | "
        f"timing=assemble({answer.assemble_ms:.1f}ms)+llm({answer.llm_ms:.1f}ms)+rg({answer.rg_ms:.1f}ms)={answer.total_ms:.1f}ms | "
        f"rounds={answer.tool_rounds} | "
        f"cost={answer.currency}{answer.estimated_cost:.6f} (saved {answer.currency}{answer.saved_cost:.6f})"
    )
    hint = (
        "[核实与协同提醒] 以上内容为模块专家的调查线索；修改代码或下最终结论前请直接读取相关源码原文核实。"
        "追踪符号定义与全量引用请使用 codescope_lsp (Serena)，首次进入工作区先调用 activate_project。"
    )
    return f"\n\n---\n{stats}\n{hint}"


def format_backend_setup_hint(dashboard_url: str | None = None, *, provider: str = "openai") -> str:
    """Return concise, actionable setup instructions for configuring either OpenAI API or `agy_cli`."""
    dash_hint = f"本地管理面板 {dashboard_url} -> Settings" if dashboard_url else "本地管理面板 Settings 页面"
    if provider == "agy_cli":
        return (
            "CodeScope 当前使用 `agy_cli` 后端，但本机未找到可用的 `agy` 可执行文件。\n"
            "请通过以下任一方式完成配置后重试：\n"
            f"1. 安装并登录 Antigravity CLI（`agy`），或在 {dash_hint} 检查 `agy_bin` 路径（`agy_agent` 默认使用插件内置 `codescope-expert`）。\n"
            f"2. 在 {dash_hint} 将 `provider` 切换为 `openai` 并填写 `base_url`、`api_key` 与 `model`（或设置环境变量 `CODESCOPE_PROVIDER=openai` 与 `CODESCOPE_API_KEY`）。"
        )
    return (
        "CodeScope 尚未配置模型后端（`api_key` 为空），无法调用外部模块专家模型。\n"
        "请通过以下任一方式完成配置后重试：\n"
        f"1. 打开 {dash_hint} 填写 `base_url`、`api_key` 与 `model` 并保存（可点击 Ping API 验证连通性），或直接设置环境变量 `CODESCOPE_API_KEY`（及可选 `CODESCOPE_BASE_URL`、`CODESCOPE_MODEL`）。\n"
        f"2. 无需 API Key：若本机已安装并登录 Antigravity CLI（`agy`），可在 {dash_hint} 将 `provider` 切换为 `agy_cli`（或设置 `CODESCOPE_PROVIDER=agy_cli`），默认复用插件内置 `codescope-expert`。"
    )


def _missing_key_message(dashboard_url: str | None) -> str:
    return format_backend_setup_hint(dashboard_url, provider="openai")


def _parse_duration_header(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if val >= 0 else None
    except ValueError:
        pass
    total = 0.0
    matched = False
    for num_str, unit in _DURATION_PART_RE.findall(text):
        matched = True
        num = float(num_str)
        u = unit.lower()
        if u == "ms":
            total += num / 1000.0
        elif u == "s":
            total += num
        elif u == "m":
            total += num * 60.0
        elif u == "h":
            total += num * 3600.0
    return total if matched else None


def compute_retry_delay(
    resp: httpx.Response | None,
    attempt: int,
    base_seconds: float,
) -> float:
    """Auto-detect retry wait duration from Retry-After / rate-limit headers or TPM 429 body."""
    if resp is not None:
        for hdr in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            raw = resp.headers.get(hdr)
            if raw:
                parsed = _parse_duration_header(raw)
                if parsed is not None:
                    return min(60.0, max(0.01, parsed))

        if resp.status_code == 429:
            body_low = (resp.text or "").lower()
            is_tpm = any(k in body_low for k in ("tokens per minute", "tpm", "toomanyrequests", "rate limit"))
            backoff = base_seconds * (2 ** attempt)
            if is_tpm:
                backoff = max(backoff, 10.0)
            return min(60.0, max(0.05, backoff))

    return min(60.0, max(0.05, base_seconds * (2 ** attempt)))


async def _post_completion(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    max_retries: int = 0,
    retry_base_seconds: float = 5.0,
) -> tuple[httpx.Response, float]:
    total_ms = 0.0
    last_exc: Exception | None = None
    retries = max(0, int(max_retries))

    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=body)
            total_ms += (time.perf_counter() - t0) * 1000.0
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            total_ms += (time.perf_counter() - t0) * 1000.0
            last_exc = exc
            if attempt >= retries:
                raise
            delay = compute_retry_delay(None, attempt, retry_base_seconds)
            logger.warning("Transient HTTP error (%s); retrying in %.2fs (attempt %d/%d)", exc, delay, attempt + 1, retries)
            await asyncio.sleep(delay)
            continue

        if resp.status_code not in _RETRYABLE_STATUS_CODES or attempt >= retries:
            return resp, total_ms

        delay = compute_retry_delay(resp, attempt, retry_base_seconds)
        logger.warning(
            "Upstream returned HTTP %d; auto-backing off %.2fs (attempt %d/%d)",
            resp.status_code,
            delay,
            attempt + 1,
            retries,
        )
        await asyncio.sleep(delay)

    assert last_exc is not None
    raise last_exc


def _execute_rg_tool_call(
    workspace_root: Path,
    arguments_raw: Any,
    *,
    ignore_globs: Sequence[str] | None = None,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    try:
        args = json.loads(arguments_raw) if isinstance(arguments_raw, str) else (arguments_raw or {})
        if not isinstance(args, dict):
            return "Invalid arguments: expected JSON object.", (time.perf_counter() - t0) * 1000.0
        pattern = str(args.get("pattern") or "").strip()
        if not pattern:
            return "Invalid arguments: 'pattern' is required.", (time.perf_counter() - t0) * 1000.0
        path_glob = args.get("path_glob")
        case_sensitive = bool(args.get("case_sensitive", True))
        max_results = int(args.get("max_results", 50))
        max_results = max(1, min(max_results, 200))
        res = grep_search(
            workspace_root,
            pattern,
            path_glob=str(path_glob) if path_glob else None,
            case_sensitive=case_sensitive,
            max_results=max_results,
            ignore_globs=ignore_globs,
        )
        formatted = f"[engine={res.engine}]\n{res.format_lines()}"
        if len(formatted) > _MAX_RG_TOOL_OUTPUT_CHARS:
            formatted = (
                f"{formatted[:_MAX_RG_TOOL_OUTPUT_CHARS]}\n"
                f"... (tool output truncated at {_MAX_RG_TOOL_OUTPUT_CHARS} chars)"
            )
        return formatted, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return f"rg_search error: {exc}", (time.perf_counter() - t0) * 1000.0


async def _ask_module_via_agy_cli(
    *,
    assembled: AssembledPrompt,
    scan: ScanResult,
    module_id: str,
    question: str,
    prompt_question: str,
    config: CodeScopeConfig,
    telemetry: TelemetryStore,
    wall_start: float,
    auto_rebase_reason: str = "",
    filter_irrelevant: bool = False,
    data_dir: str | Path | None = None,
    keep_warm: bool = True,
    agy_pool: AgyWorkerPool | None = None,
    dashboard_url: str | None = None,
) -> ExpertAnswer:
    resolved_dir = Path(data_dir) if data_dir is not None else telemetry.data_dir
    if not resolve_agy_binary(config.api.agy_bin):
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        err_str = "Antigravity CLI (`agy`) not found or rejected by safety validation."
        msg = format_backend_setup_hint(dashboard_url, provider="agy_cli")
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="error",
                error_message=err_str,
                assemble_ms=assembled.assemble_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text=msg,
            error_message=err_str,
            assemble_ms=assembled.assemble_ms,
            total_ms=total_ms,
            currency=config.pricing.currency,
        )
    pool = agy_pool or get_default_agy_pool()
    try:
        res = await pool.run_module_turn(
            workspace_root=scan.workspace_root,
            module_id=module_id,
            assembled=assembled,
            prompt_question=prompt_question,
            config=config,
            data_dir=resolved_dir,
            keep_warm=keep_warm,
        )
    except Exception as exc:
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        err_str = str(exc) or exc.__class__.__name__
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="error",
                error_message=err_str[:1000],
                assemble_ms=assembled.assemble_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text=f"[Module {module_id} Error] {err_str}",
            error_message=err_str,
            assemble_ms=assembled.assemble_ms,
            total_ms=total_ms,
            currency=config.pricing.currency,
        )
    total_ms = (time.perf_counter() - wall_start) * 1000.0
    if not res.ok:
        err_str = res.error_message or "agy_cli execution failed"
        err_hit_rate, err_cost, err_saved = compute_cost_metrics(
            res.prompt_tokens,
            res.cached_tokens,
            res.completion_tokens,
            config.pricing,
        )
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="error",
                error_message=err_str[:1000],
                assemble_ms=assembled.assemble_ms,
                llm_ms=res.llm_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                cache_hit_rate=err_hit_rate,
                estimated_cost=err_cost,
                saved_cost=err_saved,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text=f"[Module {module_id} Error] {err_str}",
            error_message=err_str,
            assemble_ms=assembled.assemble_ms,
            llm_ms=res.llm_ms,
            total_ms=total_ms,
            prompt_tokens=res.prompt_tokens,
            cached_tokens=res.cached_tokens,
            completion_tokens=res.completion_tokens,
            cache_hit_rate=err_hit_rate,
            estimated_cost=err_cost,
            saved_cost=err_saved,
            currency=config.pricing.currency,
        )

    hit_rate, est_cost, saved_cost = compute_cost_metrics(
        res.prompt_tokens,
        res.cached_tokens,
        res.completion_tokens,
        config.pricing,
    )
    _safe_record_telemetry(
        telemetry,
        RequestTelemetry(
            workspace_path=str(scan.workspace_root),
            module_id=module_id,
            model=config.api.model,
            question_preview=question,
            status="ok",
            kind="ask",
            assemble_ms=assembled.assemble_ms,
            llm_ms=res.llm_ms,
            rg_ms=0.0,
            total_ms=total_ms,
            tool_rounds=0,
            cold_tokens=assembled.cold_tokens,
            shared_base_tokens=assembled.shared_base_tokens,
            hot_tokens=assembled.hot_tokens,
            prompt_tokens=res.prompt_tokens,
            cached_tokens=res.cached_tokens,
            completion_tokens=res.completion_tokens,
            cache_hit_rate=hit_rate,
            estimated_cost=est_cost,
            saved_cost=saved_cost,
            currency=config.pricing.currency,
        ),
    )
    final_content = res.text
    irrelevant = bool(filter_irrelevant and is_not_in_module_response(final_content))
    answer = ExpertAnswer(
        module_id=module_id,
        ok=True,
        text=final_content,
        assemble_ms=assembled.assemble_ms,
        llm_ms=res.llm_ms,
        rg_ms=0.0,
        total_ms=total_ms,
        tool_rounds=0,
        prompt_tokens=res.prompt_tokens,
        cached_tokens=res.cached_tokens,
        completion_tokens=res.completion_tokens,
        cache_hit_rate=hit_rate,
        estimated_cost=est_cost,
        saved_cost=saved_cost,
        currency=config.pricing.currency,
        raw_content=final_content,
        is_irrelevant=irrelevant,
    )
    answer.text = (
        f"{final_content}"
        f"{_format_answer_footer(answer, config.api.model, update_mode=assembled.update_mode, diff_engine=assembled.diff_engine, auto_rebase_reason=auto_rebase_reason, provider='agy_cli', session_turn=res.session_turn, session_mode=res.session_mode)}"
    )
    return answer


async def ask_module_async(
    *,
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    question: str,
    config: CodeScopeConfig,
    telemetry: TelemetryStore,
    enable_rg: bool = True,
    dashboard_url: str | None = None,
    dirty_files: set[str] | None = None,
    snapshot: BaselineSnapshot | None = None,
    auto_rebase_reason: str = "",
    http_client: httpx.AsyncClient | None = None,
    filter_irrelevant: bool = False,
    data_dir: str | Path | None = None,
    keep_warm: bool = True,
    agy_pool: AgyWorkerPool | None = None,
) -> ExpertAnswer:
    """Ask a single module expert with 4-layer prefix stability, optional rg loop, and telemetry."""
    wall_start = time.perf_counter()
    prompt_question = append_irrelevant_gate_instruction(question) if filter_irrelevant else question
    assembled: AssembledPrompt = assemble_module_prompt(
        plan,
        scan,
        module_id,
        prompt_question,
        dirty_files=dirty_files,
        max_tokens=config.sharding.max_tokens,
        context_cfg=config.context,
        snapshot=snapshot,
    )

    if config.api.provider == "agy_cli":
        return await _ask_module_via_agy_cli(
            assembled=assembled,
            scan=scan,
            module_id=module_id,
            question=question,
            prompt_question=prompt_question,
            config=config,
            telemetry=telemetry,
            wall_start=wall_start,
            auto_rebase_reason=auto_rebase_reason,
            filter_irrelevant=filter_irrelevant,
            data_dir=data_dir,
            keep_warm=keep_warm,
            agy_pool=agy_pool,
            dashboard_url=dashboard_url,
        )

    if not config.api.api_key:
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        msg = _missing_key_message(dashboard_url)
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="error",
                error_message="API key not configured",
                assemble_ms=assembled.assemble_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text=msg,
            error_message="API key not configured",
            assemble_ms=assembled.assemble_ms,
            total_ms=total_ms,
            currency=config.pricing.currency,
        )

    url = _chat_completions_url(config.api.base_url)
    headers = {
        "Authorization": f"Bearer {config.api.api_key}",
        "Content-Type": "application/json",
    }

    allow_tools = bool(enable_rg and config.expert.enable_internal_rg and config.expert.max_tool_rounds > 0)
    max_rounds = config.expert.max_tool_rounds if allow_tools else 0
    messages: list[dict[str, Any]] = list(assembled.messages)

    llm_ms = 0.0
    rg_ms = 0.0
    tool_rounds = 0
    total_prompt_tokens = 0
    total_cached_tokens = 0
    total_completion_tokens = 0
    round1_cost = 0.0
    round1_tokens = 0
    round_idx = 0
    tools_supported = allow_tools

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=config.api.timeout_seconds)

    try:
        final_content = ""
        while True:
            body: dict[str, Any] = {
                "model": config.api.model,
                "messages": messages,
                "temperature": config.api.temperature,
            }
            if config.api.max_output_tokens > 0:
                body["max_tokens"] = config.api.max_output_tokens
            if tools_supported:
                body["tools"] = [RG_TOOL_DEFINITION]
                # Keep `tools` present on the final round (`tool_choice="none"`) so the provider's
                # leading tool-schema prefix stays byte-identical (preserving KV prefix cache) and
                # strict OpenAI-compatible gateways accept prior tool messages in `messages`.
                body["tool_choice"] = "auto" if tool_rounds < max_rounds else "none"

            resp, call_ms = await _post_completion(
                client,
                url,
                headers,
                body,
                max_retries=config.api.max_retries,
                retry_base_seconds=config.api.retry_base_seconds,
            )
            llm_ms += call_ms

            # Graceful fallback if upstream rejects `tools` or `tool_choice="none"` with HTTP 400/422
            if resp.status_code in (400, 422) and "tools" in body and (tool_rounds == 0 or body.get("tool_choice") == "none"):
                if tool_rounds == 0:
                    tools_supported = False
                body.pop("tools", None)
                body.pop("tool_choice", None)
                resp, retry_ms = await _post_completion(
                    client,
                    url,
                    headers,
                    body,
                    max_retries=config.api.max_retries,
                    retry_base_seconds=config.api.retry_base_seconds,
                )
                llm_ms += retry_ms

            if resp.status_code >= 400:
                snippet = resp.text[:500]
                raise RuntimeError(f"Upstream API error HTTP {resp.status_code}: {snippet}")

            payload = resp.json()
            pt, ct, ot = extract_usage(payload)
            total_prompt_tokens += pt
            total_cached_tokens += ct
            total_completion_tokens += ot
            if round_idx == 0:
                _, round1_cost, _ = compute_cost_metrics(pt, ct, ot, config.pricing)
                round1_tokens = pt + ot
            round_idx += 1

            choices = payload.get("choices") or []
            if not choices:
                raise RuntimeError("Upstream API returned empty choices list.")

            assistant_msg = choices[0].get("message") or {}
            tool_calls = assistant_msg.get("tool_calls") or []

            if tool_calls and tools_supported and tool_rounds < max_rounds:
                tool_rounds += 1
                assistant_turn: dict[str, Any] = {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
                if assistant_msg.get("reasoning_content") is not None:
                    assistant_turn["reasoning_content"] = assistant_msg.get("reasoning_content")
                messages.append(assistant_turn)
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    call_id = tc.get("id") or f"call_{tool_rounds}"
                    if fn_name == "rg_search":
                        tool_out, elapsed = await asyncio.to_thread(
                            _execute_rg_tool_call,
                            scan.workspace_root,
                            fn.get("arguments"),
                            ignore_globs=config.scanner.ignore_globs,
                        )
                        rg_ms += elapsed
                    else:
                        tool_out = f"Unsupported tool '{fn_name}'. Only read-only 'rg_search' is available."
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": fn_name or "rg_search",
                            "content": tool_out,
                        }
                    )
                continue

            final_content = str(assistant_msg.get("content") or "").strip()
            finish_reason = str(choices[0].get("finish_reason") or "")
            if not final_content and assistant_msg.get("reasoning_content"):
                final_content = (
                    "[提示] 模型输出额度全部用于思考过程（reasoning_content），未能输出正文。"
                    "请在管理面板 Settings 中调大 `max_output_tokens` 后重试。"
                )
            elif not final_content and tool_calls:
                raise RuntimeError(
                    f"Model emitted tool calls after reaching max_tool_rounds={max_rounds} without a final text response."
                )
            elif finish_reason == "length":
                final_content += (
                    "\n\n[截断提示] 本次输出已达到 `max_output_tokens` 上限，内容可能未完整结束；"
                    "可在管理面板 Settings 中调大 `max_output_tokens`。"
                )
            break

        total_ms = (time.perf_counter() - wall_start) * 1000.0
        hit_rate, est_cost, saved_cost = compute_cost_metrics(
            total_prompt_tokens,
            total_cached_tokens,
            total_completion_tokens,
            config.pricing,
        )
        tool_loop_cost = max(0.0, est_cost - round1_cost) if tool_rounds > 0 else 0.0
        tool_loop_tokens = max(0, (total_prompt_tokens + total_completion_tokens) - round1_tokens) if tool_rounds > 0 else 0

        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="ok",
                kind="ask",
                assemble_ms=assembled.assemble_ms,
                llm_ms=llm_ms,
                rg_ms=rg_ms,
                total_ms=total_ms,
                tool_rounds=tool_rounds,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                prompt_tokens=total_prompt_tokens,
                cached_tokens=total_cached_tokens,
                completion_tokens=total_completion_tokens,
                cache_hit_rate=hit_rate,
                estimated_cost=est_cost,
                saved_cost=saved_cost,
                tool_loop_cost=tool_loop_cost,
                tool_loop_tokens=tool_loop_tokens,
                currency=config.pricing.currency,
            ),
        )

        irrelevant = bool(filter_irrelevant and is_not_in_module_response(final_content))
        answer = ExpertAnswer(
            module_id=module_id,
            ok=True,
            text=final_content,
            assemble_ms=assembled.assemble_ms,
            llm_ms=llm_ms,
            rg_ms=rg_ms,
            total_ms=total_ms,
            tool_rounds=tool_rounds,
            prompt_tokens=total_prompt_tokens,
            cached_tokens=total_cached_tokens,
            completion_tokens=total_completion_tokens,
            cache_hit_rate=hit_rate,
            estimated_cost=est_cost,
            saved_cost=saved_cost,
            currency=config.pricing.currency,
            raw_content=final_content,
            is_irrelevant=irrelevant,
        )
        answer.text = (
            f"{final_content}"
            f"{_format_answer_footer(answer, config.api.model, update_mode=assembled.update_mode, diff_engine=assembled.diff_engine, auto_rebase_reason=auto_rebase_reason)}"
        )
        return answer
    except Exception as exc:
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        err_str = str(exc)
        err_hit_rate, err_cost, err_saved = compute_cost_metrics(
            total_prompt_tokens,
            total_cached_tokens,
            total_completion_tokens,
            config.pricing,
        )
        err_tool_loop_cost = max(0.0, err_cost - round1_cost) if tool_rounds > 0 and round_idx > 1 else 0.0
        err_tool_loop_tokens = (
            max(0, (total_prompt_tokens + total_completion_tokens) - round1_tokens)
            if tool_rounds > 0 and round_idx > 1
            else 0
        )
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question,
                status="error",
                error_message=err_str[:1000],
                assemble_ms=assembled.assemble_ms,
                llm_ms=llm_ms,
                rg_ms=rg_ms,
                total_ms=total_ms,
                tool_rounds=tool_rounds,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                prompt_tokens=total_prompt_tokens,
                cached_tokens=total_cached_tokens,
                completion_tokens=total_completion_tokens,
                cache_hit_rate=err_hit_rate,
                estimated_cost=err_cost,
                saved_cost=err_saved,
                tool_loop_cost=err_tool_loop_cost,
                tool_loop_tokens=err_tool_loop_tokens,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text=f"[Module {module_id} Error] {err_str}",
            error_message=err_str,
            assemble_ms=assembled.assemble_ms,
            llm_ms=llm_ms,
            rg_ms=rg_ms,
            total_ms=total_ms,
            tool_rounds=tool_rounds,
            prompt_tokens=total_prompt_tokens,
            cached_tokens=total_cached_tokens,
            completion_tokens=total_completion_tokens,
            cache_hit_rate=err_hit_rate,
            estimated_cost=err_cost,
            saved_cost=err_saved,
            currency=config.pricing.currency,
        )
    finally:
        if owns_client:
            await client.aclose()


async def ask_modules_parallel_async(
    *,
    plan: ShardPlan,
    scan: ScanResult,
    queries: list[dict[str, str]],
    config: CodeScopeConfig,
    telemetry: TelemetryStore,
    enable_rg: bool = True,
    dashboard_url: str | None = None,
    dirty_files: set[str] | None = None,
    snapshot: BaselineSnapshot | None = None,
    auto_rebase_reason: str = "",
    http_client: httpx.AsyncClient | None = None,
    filter_irrelevant: bool = True,
    data_dir: str | Path | None = None,
    keep_warm: bool = True,
    agy_pool: AgyWorkerPool | None = None,
) -> list[ExpertAnswer]:
    """Run multiple stateless module expert questions with bounded concurrency."""
    sem = asyncio.Semaphore(max(1, config.sharding.max_concurrency))
    use_http = config.api.provider != "agy_cli"
    owns_client = use_http and http_client is None
    client = (http_client or httpx.AsyncClient(timeout=config.api.timeout_seconds)) if use_http else None

    async def _run_one(item: dict[str, str]) -> ExpertAnswer:
        mod_id = str(item.get("module_id") or "").strip()
        q = str(item.get("question") or "").strip()
        if not mod_id or not q:
            return ExpertAnswer(
                module_id=mod_id or "unknown",
                ok=False,
                text="[Error] Each query must include non-empty 'module_id' and 'question'.",
                error_message="Missing module_id or question",
            )
        async with sem:
            try:
                return await ask_module_async(
                    plan=plan,
                    scan=scan,
                    module_id=mod_id,
                    question=q,
                    config=config,
                    telemetry=telemetry,
                    enable_rg=enable_rg,
                    dashboard_url=dashboard_url,
                    dirty_files=dirty_files,
                    snapshot=snapshot,
                    auto_rebase_reason=auto_rebase_reason,
                    http_client=client,
                    filter_irrelevant=filter_irrelevant,
                    data_dir=data_dir,
                    keep_warm=keep_warm,
                    agy_pool=agy_pool,
                )
            except KeyError as exc:
                return ExpertAnswer(
                    module_id=mod_id,
                    ok=False,
                    text=f"[Module {mod_id} Error] {exc}",
                    error_message=str(exc),
                )
            except Exception as exc:
                return ExpertAnswer(
                    module_id=mod_id,
                    ok=False,
                    text=f"[Module {mod_id} Error] {exc}",
                    error_message=str(exc),
                )

    try:
        return list(await asyncio.gather(*(_run_one(q) for q in queries)))
    finally:
        if owns_client and client is not None:
            await client.aclose()


async def probe_module_cache_async(
    *,
    plan: ShardPlan,
    scan: ScanResult,
    module_id: str,
    config: CodeScopeConfig,
    telemetry: TelemetryStore,
    dirty_files: set[str] | None = None,
    snapshot: BaselineSnapshot | None = None,
    http_client: httpx.AsyncClient | None = None,
    data_dir: str | Path | None = None,
    agy_pool: AgyWorkerPool | None = None,
    allow_cold_init: bool = False,
    question_preview: str = "[Cache Keep-Alive Probe]",
) -> ExpertAnswer:
    """Send a minimal keep-alive probe or warmup request using the exact 4-layer prefix & tool schema."""
    wall_start = time.perf_counter()
    assembled = assemble_module_prompt(
        plan,
        scan,
        module_id,
        "Reply with OK only.",
        dirty_files=dirty_files,
        max_tokens=config.sharding.max_tokens,
        context_cfg=config.context,
        snapshot=snapshot,
    )

    if config.api.provider == "agy_cli":
        resolved_dir = Path(data_dir) if data_dir is not None else telemetry.data_dir
        pool = agy_pool or get_default_agy_pool()
        try:
            res = await pool.probe_module_cache(
                workspace_root=scan.workspace_root,
                module_id=module_id,
                assembled=assembled,
                config=config,
                data_dir=resolved_dir,
                allow_cold_init=allow_cold_init,
            )
        except Exception as exc:
            total_ms = (time.perf_counter() - wall_start) * 1000.0
            err_str = str(exc) or exc.__class__.__name__
            _safe_record_telemetry(
                telemetry,
                RequestTelemetry(
                    workspace_path=str(scan.workspace_root),
                    module_id=module_id,
                    model=config.api.model,
                    question_preview=question_preview,
                    status="error",
                    kind="keepalive",
                    error_message=err_str[:500],
                    assemble_ms=assembled.assemble_ms,
                    total_ms=total_ms,
                    currency=config.pricing.currency,
                ),
            )
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message=err_str,
                assemble_ms=assembled.assemble_ms,
                total_ms=total_ms,
            )
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        if not res.ok:
            err_hit_rate, err_cost, err_saved = compute_cost_metrics(
                res.prompt_tokens,
                res.cached_tokens,
                res.completion_tokens,
                config.pricing,
            )
            if not res.probe_skipped_reason:
                _safe_record_telemetry(
                    telemetry,
                    RequestTelemetry(
                        workspace_path=str(scan.workspace_root),
                        module_id=module_id,
                        model=config.api.model,
                        question_preview=question_preview,
                        status="error",
                        kind="keepalive",
                        error_message=(res.error_message or "agy probe failed")[:500],
                        assemble_ms=assembled.assemble_ms,
                        llm_ms=res.llm_ms,
                        total_ms=total_ms,
                        prompt_tokens=res.prompt_tokens,
                        cached_tokens=res.cached_tokens,
                        completion_tokens=res.completion_tokens,
                        cache_hit_rate=err_hit_rate,
                        estimated_cost=err_cost,
                        saved_cost=err_saved,
                        currency=config.pricing.currency,
                    ),
                )
            return ExpertAnswer(
                module_id=module_id,
                ok=False,
                text="",
                error_message=res.error_message,
                assemble_ms=assembled.assemble_ms,
                llm_ms=res.llm_ms,
                total_ms=total_ms,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                cache_hit_rate=err_hit_rate,
                estimated_cost=err_cost,
                saved_cost=err_saved,
                currency=config.pricing.currency,
                probe_skipped_reason=res.probe_skipped_reason,
            )

        hit_rate, est_cost, saved_cost = compute_cost_metrics(
            res.prompt_tokens,
            res.cached_tokens,
            res.completion_tokens,
            config.pricing,
        )
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question_preview,
                status="ok",
                kind="keepalive",
                assemble_ms=assembled.assemble_ms,
                llm_ms=res.llm_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                cache_hit_rate=hit_rate,
                estimated_cost=est_cost,
                saved_cost=saved_cost,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=True,
            text="OK",
            assemble_ms=assembled.assemble_ms,
            llm_ms=res.llm_ms,
            total_ms=total_ms,
            prompt_tokens=res.prompt_tokens,
            cached_tokens=res.cached_tokens,
            completion_tokens=res.completion_tokens,
            cache_hit_rate=hit_rate,
            estimated_cost=est_cost,
            saved_cost=saved_cost,
            currency=config.pricing.currency,
        )

    if not config.api.api_key:
        return ExpertAnswer(module_id=module_id, ok=False, text="", error_message="API key not configured")

    resolved_dir = Path(data_dir) if data_dir is not None else telemetry.data_dir
    if WorkspaceStateStore.is_stopped_if_tracked(resolved_dir, scan.workspace_root):
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text="",
            error_message="Workspace stopped; probe aborted.",
            assemble_ms=assembled.assemble_ms,
            total_ms=(time.perf_counter() - wall_start) * 1000.0,
            currency=config.pricing.currency,
            probe_skipped_reason="workspace_stopped",
        )

    url = _chat_completions_url(config.api.base_url)
    headers = {
        "Authorization": f"Bearer {config.api.api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": config.api.model,
        "messages": list(assembled.messages),
        "temperature": 0.0,
        "max_tokens": 64,
    }
    # Match ask_module's exact tool declaration so provider prefix cache key matches byte-for-byte
    if config.expert.enable_internal_rg and config.expert.max_tool_rounds > 0:
        body["tools"] = [RG_TOOL_DEFINITION]
        body["tool_choice"] = "none"

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=min(config.api.timeout_seconds, 60.0))
    pt = 0
    ct = 0
    ot = 0
    llm_ms = 0.0
    try:
        resp, llm_ms = await _post_completion(
            client,
            url,
            headers,
            body,
            max_retries=min(1, config.api.max_retries),
            retry_base_seconds=config.api.retry_base_seconds,
        )
        if resp.status_code in (400, 422) and "tools" in body:
            body.pop("tools", None)
            body.pop("tool_choice", None)
            resp, retry_ms = await _post_completion(client, url, headers, body, max_retries=0)
            llm_ms += retry_ms

        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

        payload = resp.json()
        pt, ct, ot = extract_usage(payload)
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        hit_rate, est_cost, saved_cost = compute_cost_metrics(pt, ct, ot, config.pricing)

        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question_preview,
                status="ok",
                kind="keepalive",
                assemble_ms=assembled.assemble_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
                cold_tokens=assembled.cold_tokens,
                shared_base_tokens=assembled.shared_base_tokens,
                hot_tokens=assembled.hot_tokens,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
                cache_hit_rate=hit_rate,
                estimated_cost=est_cost,
                saved_cost=saved_cost,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=True,
            text="OK",
            assemble_ms=assembled.assemble_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=pt,
            cached_tokens=ct,
            completion_tokens=ot,
            cache_hit_rate=hit_rate,
            estimated_cost=est_cost,
            saved_cost=saved_cost,
            currency=config.pricing.currency,
        )
    except Exception as exc:
        total_ms = (time.perf_counter() - wall_start) * 1000.0
        err_hit_rate, err_cost, err_saved = compute_cost_metrics(pt, ct, ot, config.pricing)
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path=str(scan.workspace_root),
                module_id=module_id,
                model=config.api.model,
                question_preview=question_preview,
                status="error",
                kind="keepalive",
                error_message=str(exc)[:500],
                assemble_ms=assembled.assemble_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
                cache_hit_rate=err_hit_rate,
                estimated_cost=err_cost,
                saved_cost=err_saved,
                currency=config.pricing.currency,
            ),
        )
        return ExpertAnswer(
            module_id=module_id,
            ok=False,
            text="",
            error_message=str(exc),
            assemble_ms=assembled.assemble_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=pt,
            cached_tokens=ct,
            completion_tokens=ot,
            cache_hit_rate=err_hit_rate,
            estimated_cost=err_cost,
            saved_cost=err_saved,
            currency=config.pricing.currency,
        )
    finally:
        if owns_client:
            await client.aclose()


async def generate_module_summaries_async(
    plan: ShardPlan,
    scan: ScanResult,
    config: CodeScopeConfig,
    *,
    telemetry: TelemetryStore | None = None,
    http_client: httpx.AsyncClient | None = None,
    data_dir: str | Path | None = None,
) -> int:
    """Optionally enrich shard summaries with short LLM descriptions when backend is configured."""
    if not is_backend_configured(config) or not plan.shards:
        return 0

    file_map = resolve_shard_files(plan, scan)
    sem = asyncio.Semaphore(max(1, config.sharding.max_concurrency))

    if config.api.provider == "agy_cli":
        resolved_dir = data_dir if data_dir is not None else (telemetry.data_dir if telemetry is not None else None)

        async def _summarize_agy(shard: ShardSpec) -> bool:
            files = file_map.get(shard.module_id, [])
            if not files:
                return False
            sample_paths = "\n".join(f.rel_path for f in files[:60])
            prompt = (
                "你是代码库架构师。请仅用一句不超过50个汉字的中文概括该代码模块的核心职责，不要输出编号或额外解释。\n\n"
                f"模块ID: {shard.module_id}\n目录: {', '.join(shard.dirs)}\n文件列表:\n{sample_paths}"
            )
            async with sem:
                try:
                    res = await run_agy_oneshot_async(
                        prompt,
                        config,
                        data_dir=resolved_dir,
                        timeout_seconds=min(float(config.api.timeout_seconds), 45.0),
                    )
                except Exception as exc:
                    _safe_record_telemetry(
                        telemetry,
                        RequestTelemetry(
                            workspace_path=str(scan.workspace_root),
                            module_id=shard.module_id,
                            model=config.api.model,
                            question_preview=f"[Module Summary] {shard.module_id}",
                            status="error",
                            kind="summary",
                            error_message=str(exc)[:200],
                            currency=config.pricing.currency,
                        ),
                    )
                    return False
                if not res.ok:
                    err_hit_rate, err_cost, err_saved = compute_cost_metrics(
                        res.prompt_tokens,
                        res.cached_tokens,
                        res.completion_tokens,
                        config.pricing,
                    )
                    _safe_record_telemetry(
                        telemetry,
                        RequestTelemetry(
                            workspace_path=str(scan.workspace_root),
                            module_id=shard.module_id,
                            model=config.api.model,
                            question_preview=f"[Module Summary] {shard.module_id}",
                            status="error",
                            kind="summary",
                            error_message=(res.error_message or "agy summary failed")[:200],
                            llm_ms=res.llm_ms,
                            total_ms=res.llm_ms,
                            prompt_tokens=res.prompt_tokens,
                            cached_tokens=res.cached_tokens,
                            completion_tokens=res.completion_tokens,
                            cache_hit_rate=err_hit_rate,
                            estimated_cost=err_cost,
                            saved_cost=err_saved,
                            currency=config.pricing.currency,
                        ),
                    )
                    return False
                hit_rate, est_cost, saved_cost = compute_cost_metrics(
                    res.prompt_tokens, res.cached_tokens, res.completion_tokens, config.pricing
                )
                _safe_record_telemetry(
                    telemetry,
                    RequestTelemetry(
                        workspace_path=str(scan.workspace_root),
                        module_id=shard.module_id,
                        model=config.api.model,
                        question_preview=f"[Module Summary] {shard.module_id}",
                        status="ok",
                        kind="summary",
                        llm_ms=res.llm_ms,
                        total_ms=res.llm_ms,
                        prompt_tokens=res.prompt_tokens,
                        cached_tokens=res.cached_tokens,
                        completion_tokens=res.completion_tokens,
                        cache_hit_rate=hit_rate,
                        estimated_cost=est_cost,
                        saved_cost=saved_cost,
                        currency=config.pricing.currency,
                    ),
                )
                text = " ".join((res.text or "").splitlines()).strip()
                if text:
                    shard.summary = text[:80]
                    return True
                return False

        results = await asyncio.gather(*(_summarize_agy(s) for s in plan.shards))
        return sum(1 for r in results if r)

    url = _chat_completions_url(config.api.base_url)
    headers = {
        "Authorization": f"Bearer {config.api.api_key}",
        "Content-Type": "application/json",
    }
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=min(config.api.timeout_seconds, 30.0))
    updated = 0

    async def _summarize(shard: ShardSpec) -> bool:
        files = file_map.get(shard.module_id, [])
        if not files:
            return False
        sample_paths = "\n".join(f.rel_path for f in files[:60])
        body = {
            "model": config.api.model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "system",
                    "content": "你是代码库架构师。请仅用一句不超过50个汉字的中文概括该代码模块的核心职责，不要输出编号或额外解释。",
                },
                {
                    "role": "user",
                    "content": f"模块ID: {shard.module_id}\n目录: {', '.join(shard.dirs)}\n文件列表:\n{sample_paths}",
                },
            ],
        }
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, headers=headers, json=body)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code >= 400:
                    _safe_record_telemetry(
                        telemetry,
                        RequestTelemetry(
                            workspace_path=str(scan.workspace_root),
                            module_id=shard.module_id,
                            model=config.api.model,
                            question_preview=f"[Module Summary] {shard.module_id}",
                            status="error",
                            kind="summary",
                            error_message=f"HTTP {resp.status_code}: {resp.text[:200]}",
                            llm_ms=elapsed_ms,
                            total_ms=elapsed_ms,
                            currency=config.pricing.currency,
                        ),
                    )
                    return False
                data = resp.json()
                pt, ct, ot = extract_usage(data)
                hit_rate, est_cost, saved_cost = compute_cost_metrics(pt, ct, ot, config.pricing)
                _safe_record_telemetry(
                    telemetry,
                    RequestTelemetry(
                        workspace_path=str(scan.workspace_root),
                        module_id=shard.module_id,
                        model=str(data.get("model") or config.api.model),
                        question_preview=f"[Module Summary] {shard.module_id}",
                        status="ok",
                        kind="summary",
                        llm_ms=elapsed_ms,
                        total_ms=elapsed_ms,
                        prompt_tokens=pt,
                        cached_tokens=ct,
                        completion_tokens=ot,
                        cache_hit_rate=hit_rate,
                        estimated_cost=est_cost,
                        saved_cost=saved_cost,
                        currency=config.pricing.currency,
                    ),
                )
                text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                text = " ".join(text.splitlines()).strip()
                if text:
                    shard.summary = text[:80]
                    return True
            except Exception:
                return False
        return False

    try:
        results = await asyncio.gather(*(_summarize(s) for s in plan.shards))
        updated = sum(1 for r in results if r)
        return updated
    finally:
        if owns_client:
            await client.aclose()


async def ping_api_async(
    config: CodeScopeConfig,
    *,
    telemetry: TelemetryStore | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Send a minimal probe completion request to verify endpoint connectivity."""
    if config.api.provider == "agy_cli":
        resolved_dir = data_dir if data_dir is not None else (telemetry.data_dir if telemetry is not None else None)
        start = time.perf_counter()
        try:
            res = await run_agy_oneshot_async(
                "Reply with OK only.",
                config,
                data_dir=resolved_dir,
                timeout_seconds=min(float(config.api.timeout_seconds), 45.0),
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            err_msg = str(exc) or exc.__class__.__name__
            _safe_record_telemetry(
                telemetry,
                RequestTelemetry(
                    workspace_path="",
                    module_id="_ping",
                    model=config.api.model,
                    question_preview="[API Ping · agy_cli]",
                    status="error",
                    kind="ping",
                    error_message=err_msg[:300],
                    llm_ms=latency_ms,
                    total_ms=latency_ms,
                    currency=config.pricing.currency,
                ),
            )
            return {
                "ok": False,
                "status_code": 0,
                "latency_ms": latency_ms,
                "model": config.api.model,
                "reply": "",
                "error": err_msg,
            }
        latency_ms = round(res.llm_ms, 2)
        if not res.ok:
            err_hit_rate, err_cost, err_saved = compute_cost_metrics(
                res.prompt_tokens, res.cached_tokens, res.completion_tokens, config.pricing
            )
            _safe_record_telemetry(
                telemetry,
                RequestTelemetry(
                    workspace_path="",
                    module_id="_ping",
                    model=config.api.model,
                    question_preview="[API Ping · agy_cli]",
                    status="error",
                    kind="ping",
                    error_message=(res.error_message or "agy ping failed")[:300],
                    llm_ms=latency_ms,
                    total_ms=latency_ms,
                    prompt_tokens=res.prompt_tokens,
                    cached_tokens=res.cached_tokens,
                    completion_tokens=res.completion_tokens,
                    cache_hit_rate=err_hit_rate,
                    estimated_cost=err_cost,
                    saved_cost=err_saved,
                    currency=config.pricing.currency,
                ),
            )
            return {
                "ok": False,
                "status_code": 0,
                "latency_ms": latency_ms,
                "model": config.api.model,
                "reply": "",
                "error": res.error_message,
            }
        hit_rate, est_cost, saved_cost = compute_cost_metrics(
            res.prompt_tokens, res.cached_tokens, res.completion_tokens, config.pricing
        )
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path="",
                module_id="_ping",
                model=config.api.model,
                question_preview="[API Ping · agy_cli]",
                status="ok",
                kind="ping",
                llm_ms=latency_ms,
                total_ms=latency_ms,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                cache_hit_rate=hit_rate,
                estimated_cost=est_cost,
                saved_cost=saved_cost,
                currency=config.pricing.currency,
            ),
        )
        return {
            "ok": True,
            "status_code": 200,
            "latency_ms": latency_ms,
            "model": config.api.model,
            "reply": res.text[:120],
            "estimated_cost": round(est_cost, 6),
            "currency": config.pricing.currency,
            "error": "",
        }

    if not config.api.api_key:
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": 0.0,
            "model": config.api.model,
            "reply": "",
            "error": "API key is empty. Please configure api_key first.",
        }

    url = _chat_completions_url(config.api.base_url)
    headers = {
        "Authorization": f"Bearer {config.api.api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": config.api.model,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=min(config.api.timeout_seconds, 30.0)) as client:
            resp = await client.post(url, headers=headers, json=body)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code >= 400:
            err_msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
            _safe_record_telemetry(
                telemetry,
                RequestTelemetry(
                    workspace_path="",
                    module_id="_ping",
                    model=config.api.model,
                    question_preview="[API Ping]",
                    status="error",
                    kind="ping",
                    error_message=err_msg,
                    llm_ms=latency_ms,
                    total_ms=latency_ms,
                    currency=config.pricing.currency,
                ),
            )
            return {
                "ok": False,
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "model": config.api.model,
                "reply": "",
                "error": err_msg,
            }
        data = resp.json()
        pt, ct, ot = extract_usage(data)
        hit_rate, est_cost, saved_cost = compute_cost_metrics(pt, ct, ot, config.pricing)
        model_used = str(data.get("model") or config.api.model)
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path="",
                module_id="_ping",
                model=model_used,
                question_preview="[API Ping]",
                status="ok",
                kind="ping",
                llm_ms=latency_ms,
                total_ms=latency_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
                cache_hit_rate=hit_rate,
                estimated_cost=est_cost,
                saved_cost=saved_cost,
                currency=config.pricing.currency,
            ),
        )
        reply = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return {
            "ok": True,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "model": model_used,
            "reply": reply[:120],
            "estimated_cost": round(est_cost, 6),
            "currency": config.pricing.currency,
            "error": "",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        _safe_record_telemetry(
            telemetry,
            RequestTelemetry(
                workspace_path="",
                module_id="_ping",
                model=config.api.model,
                question_preview="[API Ping]",
                status="error",
                kind="ping",
                error_message=str(exc)[:300],
                llm_ms=latency_ms,
                total_ms=latency_ms,
                currency=config.pricing.currency,
            ),
        )
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": latency_ms,
            "model": config.api.model,
            "reply": "",
            "error": str(exc),
        }
