"""Agent Client Protocol (ACP) JSON-RPC 2.0 multiplexed client and fork cleaner for `agy acp --stdio`."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codescope import __version__
from codescope.config import validate_agy_identifier
from codescope.prompt_builder import AssembledPrompt
from codescope.workspace_state import normalize_workspace_key

logger = logging.getLogger("codescope.acp_client")

_ACP_STREAM_LINE_LIMIT = 16 * 1024 * 1024  # 16 MiB per NDJSON JSON-RPC line
_AGY_MAX_USER_MESSAGE_BYTES = 160_000  # Stay safely under agy's ~192KB per-message truncation cap
_AGY_CHUNK_TARGET_BYTES = 152_000
_ACP_PROTOCOL_VERSION = 1
_CLEANER_MAX_ARGS_PER_CALL = 32

_UNSUPPORTED_STDERR_MARKERS: tuple[str, ...] = (
    "unknown command",
    "unknown subcommand",
    "unrecognized subcommand",
    "invalid subcommand",
    "invalid choice",
    "unexpected argument",
    "no such subcommand",
    "not a valid command",
    "usage:",
)


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _default_exec_prefix(agy_bin: str) -> list[str]:
    return [agy_bin]


class AcpError(RuntimeError):
    """Base error for ACP JSON-RPC client failures."""

    def __init__(self, message: str, *, orphan_session_id: str = "") -> None:
        super().__init__(message)
        self.orphan_session_id = orphan_session_id


class AcpUnsupportedError(AcpError):
    """Raised when the local `agy` binary does not support ACP or `session/fork`."""


class AcpRpcError(AcpError):
    """Raised when the ACP server returns a JSON-RPC error object."""

    def __init__(
        self,
        message: str,
        *,
        code: int = -32000,
        data: Any = None,
        orphan_session_id: str = "",
    ) -> None:
        super().__init__(message, orphan_session_id=orphan_session_id)
        self.code = code
        self.data = data


class AcpTransportError(AcpError):
    """Raised on pipe EOF, timeout, or process I/O failure during an ACP call."""

    def __init__(self, message: str, *, is_timeout: bool = False, orphan_session_id: str = "") -> None:
        super().__init__(message, orphan_session_id=orphan_session_id)
        self.is_timeout = is_timeout


def split_utf8_chunks(text: str, max_bytes: int = _AGY_CHUNK_TARGET_BYTES) -> list[str]:
    """Split text cleanly along line (or UTF-8 codepoint) boundaries so every chunk is <= max_bytes UTF-8 bytes."""
    if max_bytes <= 0:
        return [text]
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    chunks: list[str] = []
    cur: list[str] = []
    cur_bytes = 0

    for line in text.splitlines(keepends=True):
        lb = len(line.encode("utf-8"))
        if lb > max_bytes:
            if cur:
                chunks.append("".join(cur))
                cur = []
                cur_bytes = 0
            raw_b = line.encode("utf-8")
            pos = 0
            total_b = len(raw_b)
            while pos < total_b:
                end = min(total_b, pos + max_bytes)
                if end < total_b:
                    while end > pos and (raw_b[end] & 0xC0) == 0x80:
                        end -= 1
                if end == pos:
                    end = pos + 1
                    while end < total_b and (raw_b[end] & 0xC0) == 0x80:
                        end += 1
                chunks.append(raw_b[pos:end].decode("utf-8"))
                pos = end
            continue

        if cur and cur_bytes + lb > max_bytes:
            chunks.append("".join(cur))
            cur = [line]
            cur_bytes = lb
        else:
            cur.append(line)
            cur_bytes += lb

    if cur:
        chunks.append("".join(cur))
    return chunks or [text]


def _compute_chunk_limit(max_message_bytes: int) -> int:
    """Compute payload chunk limit preserving headroom for framing headers (152KB at default 160KB)."""
    overhead = min(8_000, max(512, max_message_bytes // 10))
    return max(256, max_message_bytes - overhead)


def build_acp_anchor_messages(
    assembled: AssembledPrompt,
    *,
    max_message_bytes: int = _AGY_MAX_USER_MESSAGE_BYTES,
) -> list[str]:
    """Build 1 or more UTF-8-bounded messages carrying ONLY Layer 1-3 for a clean ACP anchor session."""
    base_context = assembled.prefix_1_2_3
    single = (
        f"{base_context}\n\n"
        "[ANCHOR CONTEXT READY]\n"
        "以上为本模块的冻结源码基线（Layer 1–3），请完整记住但先不要分析。仅回复 `READY`。"
    )
    if len(single.encode("utf-8")) <= max_message_bytes:
        return [single]

    chunk_limit = _compute_chunk_limit(max_message_bytes)
    chunks = split_utf8_chunks(base_context, max_bytes=chunk_limit)
    total_parts = len(chunks)
    messages: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        if idx < total_parts:
            messages.append(
                f"[ANCHOR CONTEXT PART {idx}/{total_parts}]\n"
                "以下为模块冻结源码基线分段加载（Layer 1–3），请完整记住但先不要分析。仅回复 `ACK`。\n\n"
                f"{chunk}"
            )
        else:
            messages.append(
                f"[ANCHOR CONTEXT PART {idx}/{total_parts} — FINAL]\n"
                f"{chunk}\n\n"
                "[ANCHOR CONTEXT READY]\n"
                "以上模块冻结源码基线（Layer 1–3）已加载完毕，请完整记住但先不要分析。仅回复 `READY`。"
            )
    return messages


def build_acp_fork_messages(
    assembled: AssembledPrompt,
    prompt_question: str,
    *,
    max_message_bytes: int = _AGY_MAX_USER_MESSAGE_BYTES,
) -> list[str]:
    """Build 1 or more UTF-8-bounded messages for a forked session: Layer 4 Diff first, then [QUESTION]."""
    q_block = f"[QUESTION]\n{prompt_question.strip()}"
    l4 = (assembled.layer4_hot or "").strip()
    single = f"{l4}\n\n{q_block}" if l4 else q_block
    if len(single.encode("utf-8")) <= max_message_bytes:
        return [single]

    chunk_limit = _compute_chunk_limit(max_message_bytes)
    messages: list[str] = []

    if l4:
        chunks = split_utf8_chunks(l4, max_bytes=chunk_limit)
        q_bytes = len(q_block.encode("utf-8"))
        tail_with_q_too_big = (len(chunks[-1].encode("utf-8")) + q_bytes + 512) > max_message_bytes
        total_parts = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            is_last = idx == total_parts
            if not is_last or tail_with_q_too_big:
                messages.append(
                    f"[LAYER 4 OVERLAY PART {idx}/{total_parts}]\n"
                    "以下为最新增量变更分段，请完整记住并仅回复 `ACK`。\n\n"
                    f"{chunk}"
                )
            else:
                messages.append(
                    f"[LAYER 4 OVERLAY PART {idx}/{total_parts} — FINAL]\n"
                    f"{chunk}\n\n"
                    "以上增量变更已发送完毕，请结合锚点中的冻结基线（Layer 1–3）与上述增量变更回答下方问题：\n\n"
                    f"{q_block}"
                )
        if not tail_with_q_too_big:
            return messages

    # Either l4 was empty or question must be sent after l4 chunks
    final_q_msg = (
        f"以上增量变更已全部发送完毕，请结合锚点中的冻结基线与增量变更回答下方问题：\n\n{q_block}"
        if l4
        else q_block
    )
    if len(final_q_msg.encode("utf-8")) <= max_message_bytes:
        messages.append(final_q_msg)
        return messages

    q_chunks = split_utf8_chunks(prompt_question.strip(), max_bytes=chunk_limit)
    q_total = len(q_chunks)
    for idx, q_chunk in enumerate(q_chunks, start=1):
        if idx < q_total:
            messages.append(
                f"[QUESTION PART {idx}/{q_total}]\n"
                "以下为问题内容分段，请记住并仅回复 `ACK`。\n\n"
                f"{q_chunk}"
            )
        else:
            messages.append(
                f"[QUESTION PART {idx}/{q_total} — FINAL]\n"
                f"{q_chunk}\n\n"
                "问题已全部发送完毕，请结合完整上下文作答。"
            )
    return messages


def _has_usage_fields(u: Any) -> bool:
    if not isinstance(u, dict) or not u:
        return False
    for key in (
        "inputTokens",
        "cachedReadTokens",
        "cacheReadTokens",
        "outputTokens",
        "thoughtTokens",
        "totalTokens",
        "input_tokens",
        "cache_read_tokens",
        "output_tokens",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
    ):
        if u.get(key) is not None:
            return True
    return False


def _normalize_single_acp_usage(u: dict[str, Any]) -> tuple[int, int, int]:
    """Normalize a single ACP usage dict into (prompt_tokens, cached_tokens, completion_tokens).

    ACP reports `inputTokens` (uncached input) and `cachedReadTokens` (cached input) separately
    (`totalTokens = inputTokens + cachedReadTokens + outputTokens`), so
    `prompt_tokens = inputTokens + cachedReadTokens`, `cached_tokens = cachedReadTokens`,
    and `completion_tokens = outputTokens`.
    """
    if not isinstance(u, dict):
        return 0, 0, 0

    uses_separate_schema = (
        "inputTokens" in u
        or "cachedReadTokens" in u
        or "cacheReadTokens" in u
        or "cache_read_tokens" in u
        or ("input_tokens" in u and "prompt_tokens" not in u)
    )

    if u.get("inputTokens") is not None:
        raw_in = int(u["inputTokens"])
    elif u.get("input_tokens") is not None:
        raw_in = int(u["input_tokens"])
    else:
        raw_in = int(u.get("prompt_tokens") or 0)

    if u.get("cachedReadTokens") is not None:
        cached = int(u["cachedReadTokens"])
    elif u.get("cacheReadTokens") is not None:
        cached = int(u["cacheReadTokens"])
    elif u.get("cache_read_tokens") is not None:
        cached = int(u["cache_read_tokens"])
    else:
        cached = int(u.get("cached_tokens") or 0)

    if u.get("outputTokens") is not None:
        out = int(u["outputTokens"])
    elif u.get("output_tokens") is not None:
        out = int(u["output_tokens"])
    else:
        out = int(u.get("completion_tokens") or 0)

    raw_in = max(0, raw_in)
    cached = max(0, cached)
    out = max(0, out)

    if cached <= 0:
        return raw_in, 0, out

    if uses_separate_schema or cached > raw_in:
        prompt = raw_in + cached
    else:
        prompt = max(raw_in, cached)

    cached = max(0, min(cached, prompt)) if prompt > 0 else 0
    return prompt, cached, out


def extract_acp_usage(
    result_usage: dict[str, Any] | None,
    update_usages: list[dict[str, Any]] | None = None,
) -> tuple[int, int, int]:
    """Extract normalized (prompt_tokens, cached_tokens, completion_tokens) for one ACP prompt without double counting.

    Prefers the final `session/prompt` result `usage` when present; otherwise falls back to the
    latest non-empty `usage_update` snapshot emitted during the prompt.
    """
    if _has_usage_fields(result_usage):
        assert isinstance(result_usage, dict)
        return _normalize_single_acp_usage(result_usage)

    if update_usages:
        for candidate in reversed(update_usages):
            if _has_usage_fields(candidate):
                return _normalize_single_acp_usage(candidate)

    return 0, 0, 0


def _supports_fork_capability(init_result: dict[str, Any]) -> bool:
    """Check whether ACP `initialize` result advertises `sessionCapabilities.fork` (an empty dict `{}` means supported)."""
    if not isinstance(init_result, dict):
        return False
    for container_key in ("agentCapabilities", "capabilities"):
        caps = init_result.get(container_key)
        if isinstance(caps, dict):
            sess_caps = caps.get("sessionCapabilities")
            if isinstance(sess_caps, dict) and "fork" in sess_caps:
                fork_val = sess_caps["fork"]
                return fork_val is not None and fork_val is not False
    sess_caps = init_result.get("sessionCapabilities")
    if isinstance(sess_caps, dict) and "fork" in sess_caps:
        fork_val = sess_caps["fork"]
        return fork_val is not None and fork_val is not False
    return False


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if content.get("type") in (None, "text") and isinstance(content.get("text"), str):
            return content["text"]
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            chunk = _extract_text_from_content(item)
            if chunk:
                parts.append(chunk)
        return "".join(parts)
    return ""


@dataclass
class AcpPromptResult:
    text: str
    stop_reason: str = ""
    llm_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class _SessionPromptCollector:
    text_chunks: list[str] = field(default_factory=list)
    update_usages: list[dict[str, Any]] = field(default_factory=list)


class AcpForkCleaner:
    """Debounced background batch cleaner executing `agy conversations clean --yes <id...>` without a shell."""

    def __init__(
        self,
        *,
        flush_delay_seconds: float = 2.0,
        batch_size: int = 8,
        exec_prefix_fn: Callable[[str], list[str]] | None = None,
    ) -> None:
        self._flush_delay = max(0.05, float(flush_delay_seconds))
        self._batch_size = max(1, int(batch_size))
        self._exec_prefix_fn = exec_prefix_fn or _default_exec_prefix
        self._lock = threading.Lock()
        # (agy_bin, cwd_str) -> ordered unique session IDs
        self._pending: dict[tuple[str, str], list[str]] = {}
        self._seen: dict[tuple[str, str], set[str]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._drain_lock: asyncio.Lock | None = None
        self._drain_lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_drain_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        if self._drain_lock is None or self._drain_lock_loop is not loop:
            self._drain_lock = asyncio.Lock()
            self._drain_lock_loop = loop
        return self._drain_lock

    def enqueue(
        self,
        agy_bin: str,
        session_ids: Iterable[str],
        *,
        cwd: Path | str | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> int:
        """Validate and enqueue session IDs for asynchronous batch cleanup."""
        bin_clean = (agy_bin or "").strip()
        if not bin_clean:
            return 0
        cwd_str = str(cwd) if cwd is not None else ""
        key = (bin_clean, cwd_str)

        valid_ids: list[str] = []
        for raw_sid in session_ids:
            try:
                sid = validate_agy_identifier(raw_sid, field_name="conversation_id", allow_empty=False)
            except ValueError:
                logger.debug("Skipping invalid conversation_id in AcpForkCleaner: %r", raw_sid)
                continue
            valid_ids.append(sid)

        if not valid_ids:
            return 0

        added = 0
        immediate = False
        target_loop: asyncio.AbstractEventLoop | None = loop
        with self._lock:
            bucket = self._pending.setdefault(key, [])
            seen = self._seen.setdefault(key, set())
            for sid in valid_ids:
                if sid not in seen:
                    seen.add(sid)
                    bucket.append(sid)
                    added += 1
            total_queued = sum(len(v) for v in self._pending.values())
            immediate = total_queued >= self._batch_size
            if target_loop is None:
                try:
                    target_loop = asyncio.get_running_loop()
                except RuntimeError:
                    target_loop = self._loop
            if target_loop is not None and not target_loop.is_closed():
                self._loop = target_loop

        if added > 0 and target_loop is not None and not target_loop.is_closed():
            try:
                target_loop.call_soon_threadsafe(self._schedule_on_loop, target_loop, immediate)
            except RuntimeError:
                pass
        return added

    def _schedule_on_loop(self, loop: asyncio.AbstractEventLoop, immediate: bool) -> None:
        if loop.is_closed():
            return
        if self._flush_task is not None and not self._flush_task.done():
            if immediate:
                self._flush_task.cancel()
            else:
                return
        delay = 0.0 if immediate else self._flush_delay
        self._flush_task = loop.create_task(self._delayed_flush(delay))

    async def _delayed_flush(self, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            await self.flush()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("AcpForkCleaner background flush error: %s", exc)

    def _pop_all_batches(self) -> list[tuple[str, str, list[str]]]:
        with self._lock:
            items = list(self._pending.items())
            self._pending.clear()
            self._seen.clear()
        batches: list[tuple[str, str, list[str]]] = []
        for (agy_bin, cwd_str), ids in items:
            for start in range(0, len(ids), _CLEANER_MAX_ARGS_PER_CALL):
                chunk = ids[start : start + _CLEANER_MAX_ARGS_PER_CALL]
                if chunk:
                    batches.append((agy_bin, cwd_str, chunk))
        return batches

    def pending_count(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._pending.values())

    async def _run_clean_batch_async(
        self,
        agy_bin: str,
        cwd_str: str,
        ids: list[str],
        *,
        timeout_seconds: float,
    ) -> int:
        validated: list[str] = []
        for sid in ids:
            try:
                validated.append(validate_agy_identifier(sid, field_name="conversation_id", allow_empty=False))
            except ValueError:
                continue
        if not validated:
            return 0
        cmd = [*self._exec_prefix_fn(agy_bin), "conversations", "clean", "--yes", *validated]
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd_str if cwd_str and Path(cwd_str).is_dir() else None,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                creationflags=_creationflags(),
            )
            _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=max(1.0, float(timeout_seconds)))
            if proc.returncode != 0:
                err_txt = (stderr_b or b"").decode("utf-8", errors="replace").strip()[:300]
                logger.debug("agy conversations clean exited rc=%s: %s", proc.returncode, err_txt)
            return len(validated)
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except BaseException:
                    pass
            raise
        except Exception as exc:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except BaseException:
                    pass
            logger.debug("agy conversations clean failed: %s", exc)
            return 0

    async def flush(self, *, timeout_seconds: float = 15.0) -> int:
        """Immediately flush all queued session IDs asynchronously."""
        loop = asyncio.get_running_loop()
        drain_lock = self._get_drain_lock(loop)
        cleaned = 0
        async with drain_lock:
            while True:
                batches = self._pop_all_batches()
                if not batches:
                    break
                for agy_bin, cwd_str, ids in batches:
                    cleaned += await self._run_clean_batch_async(
                        agy_bin, cwd_str, ids, timeout_seconds=timeout_seconds
                    )
        return cleaned

    def flush_sync(self, *, timeout_seconds: float = 5.0) -> int:
        """Best-effort synchronous flush for process exit / shutdown hooks."""
        batches = self._pop_all_batches()
        if not batches:
            return 0
        cleaned = 0
        for agy_bin, cwd_str, ids in batches:
            validated: list[str] = []
            for sid in ids:
                try:
                    validated.append(validate_agy_identifier(sid, field_name="conversation_id", allow_empty=False))
                except ValueError:
                    continue
            if not validated:
                continue
            cmd = [*self._exec_prefix_fn(agy_bin), "conversations", "clean", "--yes", *validated]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=cwd_str if cwd_str and Path(cwd_str).is_dir() else None,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=max(1.0, float(timeout_seconds)),
                    creationflags=_creationflags(),
                    check=False,
                )
                if res.returncode != 0:
                    err_txt = (res.stderr or b"").decode("utf-8", errors="replace").strip()[:300]
                    logger.debug("agy conversations clean (sync) rc=%s: %s", res.returncode, err_txt)
                cleaned += len(validated)
            except Exception as exc:
                logger.debug("agy conversations clean (sync) failed: %s", exc)
        return cleaned


class _AgyAcpClient:
    """Single workspace-scoped multiplexed `agy acp --stdio --agent <agent>` JSON-RPC 2.0 client."""

    def __init__(
        self,
        *,
        agy_bin: str,
        cwd: Path,
        agent: str,
        workspace_key: str = "",
        data_dir: Path | None = None,
        data_dir_key: str = "",
        exec_prefix_fn: Callable[[str], list[str]] | None = None,
        on_register: Callable[[_AgyAcpClient], None] | None = None,
        on_unregister: Callable[[_AgyAcpClient], None] | None = None,
    ) -> None:
        self.agy_bin = agy_bin
        self.cwd = cwd
        self.agent = validate_agy_identifier(agent, field_name="agy_agent", allow_empty=False)
        self.workspace_key = workspace_key
        self.data_dir = data_dir
        self.data_dir_key = data_dir_key or (normalize_workspace_key(data_dir) if data_dir is not None else "")
        self._exec_prefix_fn = exec_prefix_fn or _default_exec_prefix
        self._on_register = on_register
        self._on_unregister = on_unregister

        self.last_used_at = time.monotonic()
        self.proc: asyncio.subprocess.Process | None = None
        self._closed: bool = False
        self._initialized: bool = False
        self._supports_fork: bool | None = None
        self._init_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._next_id: int = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._collectors: dict[str, _SessionPromptCollector] = {}
        self._in_flight_ops: int = 0
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._stderr_chunks: list[str] = []
        self._saw_non_jsonrpc_init: bool = False

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    @property
    def has_in_flight(self) -> bool:
        return self._in_flight_ops > 0 or bool(self._pending) or self._init_lock.locked()

    def stderr_tail(self) -> str:
        return "".join(self._stderr_chunks).strip()[-600:]

    async def _spawn(self) -> None:
        if self._closed:
            raise asyncio.CancelledError("ACP client closed before spawn")
        if self.alive:
            return

        cmd = [
            *self._exec_prefix_fn(self.agy_bin),
            "acp",
            "--stdio",
            "--agent",
            self.agent,
        ]
        self._stderr_chunks = []
        self._saw_non_jsonrpc_init = False
        if self._on_register is not None:
            self._on_register(self)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_ACP_STREAM_LINE_LIMIT,
                creationflags=_creationflags(),
            )
        except BaseException:
            if self._on_unregister is not None:
                self._on_unregister(self)
            raise

        if self._closed:
            await self._terminate_proc(proc, force=True)
            if self._on_unregister is not None:
                self._on_unregister(self)
            raise asyncio.CancelledError("ACP client closed during spawn")

        self.proc = proc
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        self._reader_task = asyncio.create_task(self._read_stdout_loop())

    async def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        try:
            while True:
                chunk = await self.proc.stderr.read(4096)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                self._stderr_chunks.append(text)
                if len(self._stderr_chunks) > 16:
                    self._stderr_chunks = self._stderr_chunks[-16:]
        except Exception:
            pass

    def _fail_all_pending(self, exc: Exception) -> None:
        pending_items = list(self._pending.items())
        self._pending.clear()
        for _, fut in pending_items:
            if not fut.done():
                fut.set_exception(exc)

    def _spawn_bg_reply(self, payload: dict[str, Any]) -> None:
        task = asyncio.create_task(self._send_json_safe(payload))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _send_json_safe(self, payload: dict[str, Any]) -> None:
        try:
            await self._write_json(payload)
        except Exception as exc:
            logger.debug("Failed to reply to server-to-client ACP request: %s", exc)

    async def _write_json(self, payload: dict[str, Any]) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            if self.proc is None or self.proc.stdin is None or self.proc.returncode is not None:
                raise AcpTransportError("agy ACP stdin is closed")
            try:
                self.proc.stdin.write(raw)
                await self.proc.stdin.drain()
            except (OSError, ConnectionError, RuntimeError) as exc:
                raise AcpTransportError(f"agy ACP I/O error: {exc}") from exc

    def _handle_server_request(self, msg: dict[str, Any]) -> None:
        """Defensively reject/cancel any server-to-client RPC request so stdout never deadlocks."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        logger.debug("Auto-rejecting server-to-client ACP request method=%s id=%r", method, req_id)
        if method == "session/request_permission":
            reply: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"outcome": {"outcome": "cancelled"}},
            }
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Method {method!r} is disabled in CodeScope read-only ACP client.",
                },
            }
        self._spawn_bg_reply(reply)

    def _handle_session_update(self, params: Any) -> None:
        if not isinstance(params, dict):
            return
        sid = str(params.get("sessionId") or "").strip()
        if not sid:
            return
        collector = self._collectors.get(sid)
        if collector is None:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = str(update.get("sessionUpdate") or "").strip()
        if kind == "agent_message_chunk":
            text = _extract_text_from_content(update.get("content"))
            if text:
                collector.text_chunks.append(text)
        elif kind == "usage_update":
            meta = update.get("_meta") if isinstance(update.get("_meta"), dict) else {}
            ag_meta = meta.get("antigravity") if isinstance(meta.get("antigravity"), dict) else {}
            turn_usage = ag_meta.get("turnUsage") if isinstance(ag_meta.get("turnUsage"), dict) else None
            usage_obj = (
                turn_usage
                if _has_usage_fields(turn_usage)
                else (update.get("usage") if isinstance(update.get("usage"), dict) else update)
            )
            if _has_usage_fields(usage_obj):
                collector.update_usages.append(dict(usage_obj))

    async def _read_stdout_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                # Detect legacy stream-json output on an ACP invocation before initialization completes
                if not self._initialized and "jsonrpc" not in msg and msg.get("event") in ("init", "result", "step_update"):
                    self._saw_non_jsonrpc_init = True
                    self._fail_all_pending(
                        AcpUnsupportedError("agy CLI emitted non-JSON-RPC stream-json output on `agy acp --stdio`.")
                    )
                    break

                has_id = "id" in msg and msg["id"] is not None
                has_method = isinstance(msg.get("method"), str)

                if has_id and not has_method:
                    req_id = msg["id"]
                    try:
                        int_id = int(req_id)
                    except (TypeError, ValueError):
                        continue
                    fut = self._pending.pop(int_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif has_id and has_method:
                    self._handle_server_request(msg)
                elif has_method:
                    if msg.get("method") == "session/update":
                        self._handle_session_update(msg.get("params"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_all_pending(AcpTransportError(f"agy ACP stdout read error: {exc}"))
            return

        # EOF reached: give stderr drain a brief moment to capture exit diagnostics
        rc: int | None = proc.returncode
        if rc is None:
            try:
                rc = await asyncio.wait_for(proc.wait(), timeout=0.5)
            except BaseException:
                rc = proc.returncode
        if self._stderr_task is not None and not self._stderr_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=0.2)
            except BaseException:
                pass
        err_tail = self.stderr_tail()
        detail = err_tail or f"process exited prematurely (rc={rc})"
        if not self._initialized and (
            self._saw_non_jsonrpc_init
            or rc == 2
            or any(m in detail.lower() for m in _UNSUPPORTED_STDERR_MARKERS)
        ):
            self._fail_all_pending(
                AcpUnsupportedError(f"agy CLI does not support `agy acp --stdio`: {detail}")
            )
        else:
            self._fail_all_pending(AcpTransportError(f"agy ACP stream closed: {detail}"))

    async def _rpc_call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        self._next_id += 1
        req_id = self._next_id
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        try:
            await self._write_json(payload)
            response = await asyncio.wait_for(fut, timeout=max(1.0, float(timeout_seconds)))
        except asyncio.TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise AcpTransportError(
                f"agy ACP {method} timed out after {timeout_seconds:.0f}s", is_timeout=True
            ) from exc
        except BaseException:
            self._pending.pop(req_id, None)
            raise

        self.last_used_at = time.monotonic()
        if "error" in response and response["error"] is not None:
            err_obj = response["error"]
            if isinstance(err_obj, dict):
                code = int(err_obj.get("code") or -32000)
                message = str(err_obj.get("message") or f"ACP RPC error ({code})")
                data = err_obj.get("data")
                if data is not None and str(data) not in message:
                    message = f"{message}: {data}"
                raise AcpRpcError(message, code=code, data=data)
            raise AcpRpcError(str(err_obj))

        result = response.get("result")
        return result if isinstance(result, dict) else {}

    async def ensure_initialized(self, *, timeout_seconds: float = 20.0) -> bool:
        """Ensure the ACP subprocess is running, initialized, and advertises `sessionCapabilities.fork`."""
        if self._initialized and self.alive:
            if self._supports_fork:
                return True
            raise AcpUnsupportedError("agy ACP server does not advertise sessionCapabilities.fork.")

        async with self._init_lock:
            if self._initialized and self.alive:
                if self._supports_fork:
                    return True
                raise AcpUnsupportedError("agy ACP server does not advertise sessionCapabilities.fork.")

            if self.proc is not None and not self.alive:
                await self._reset_dead_proc()

            await self._spawn()
            try:
                init_res = await self._rpc_call(
                    "initialize",
                    {
                        "protocolVersion": _ACP_PROTOCOL_VERSION,
                        "clientCapabilities": {},
                        "clientInfo": {"name": "codescope", "version": __version__},
                    },
                    timeout_seconds=min(float(timeout_seconds), 20.0),
                )
            except AcpRpcError as exc:
                low = str(exc).lower()
                if exc.code == -32601 or any(m in low for m in _UNSUPPORTED_STDERR_MARKERS):
                    await self.close(force=True)
                    raise AcpUnsupportedError(f"agy ACP initialize unsupported: {exc}") from exc
                await self.close(force=True)
                raise
            except AcpUnsupportedError:
                await self.close(force=True)
                raise
            except BaseException:
                await self.close(force=True)
                raise

            self._initialized = True
            self._supports_fork = _supports_fork_capability(init_res)
            self.last_used_at = time.monotonic()
            if not self._supports_fork:
                await self.close(force=True)
                raise AcpUnsupportedError("agy ACP server does not advertise sessionCapabilities.fork.")
            return True

    async def set_model(
        self,
        session_id: str,
        model_id: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        sid = validate_agy_identifier(session_id, field_name="conversation_id", allow_empty=False)
        mid = validate_agy_identifier(model_id, field_name="model", allow_empty=False)
        self._in_flight_ops += 1
        try:
            await self._rpc_call(
                "session/set_model",
                {"sessionId": sid, "modelId": mid},
                timeout_seconds=timeout_seconds,
            )
        finally:
            self._in_flight_ops = max(0, self._in_flight_ops - 1)

    async def create_session(
        self,
        model_id: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> str:
        """Create a fresh isolated ACP session (`cwd=clean_cwd`, `mcpServers=[]`) and bind `model_id`."""
        mid = validate_agy_identifier(model_id, field_name="model", allow_empty=False)
        await self.ensure_initialized(timeout_seconds=timeout_seconds)
        self._in_flight_ops += 1
        created_id = ""
        try:
            res = await self._rpc_call(
                "session/new",
                {"cwd": str(self.cwd), "mcpServers": []},
                timeout_seconds=timeout_seconds,
            )
            raw_sid = str(res.get("sessionId") or "").strip()
            created_id = validate_agy_identifier(raw_sid, field_name="conversation_id", allow_empty=False)
            await self._rpc_call(
                "session/set_model",
                {"sessionId": created_id, "modelId": mid},
                timeout_seconds=timeout_seconds,
            )
            return created_id
        except BaseException as exc:
            if created_id:
                try:
                    await asyncio.shield(self.close_session(created_id))
                except BaseException:
                    pass
                if isinstance(exc, AcpError) and not exc.orphan_session_id:
                    exc.orphan_session_id = created_id
            raise
        finally:
            self._in_flight_ops = max(0, self._in_flight_ops - 1)

    async def fork_session(
        self,
        anchor_id: str,
        model_id: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> str:
        """Fork an isolated branch from `anchor_id` and immediately restore `model_id` via `session/set_model`."""
        aid = validate_agy_identifier(anchor_id, field_name="conversation_id", allow_empty=False)
        mid = validate_agy_identifier(model_id, field_name="model", allow_empty=False)
        await self.ensure_initialized(timeout_seconds=timeout_seconds)
        self._in_flight_ops += 1
        fork_id = ""
        try:
            res = await self._rpc_call(
                "session/fork",
                {"sessionId": aid, "cwd": str(self.cwd), "mcpServers": []},
                timeout_seconds=timeout_seconds,
            )
            raw_fid = str(res.get("sessionId") or "").strip()
            fork_id = validate_agy_identifier(raw_fid, field_name="conversation_id", allow_empty=False)
            # `session/fork` resets the forked session model to CLI default; always re-apply target model.
            await self._rpc_call(
                "session/set_model",
                {"sessionId": fork_id, "modelId": mid},
                timeout_seconds=timeout_seconds,
            )
            return fork_id
        except BaseException as exc:
            if fork_id:
                try:
                    await asyncio.shield(self.close_session(fork_id))
                except BaseException:
                    pass
                if isinstance(exc, AcpError) and not exc.orphan_session_id:
                    exc.orphan_session_id = fork_id
            raise
        finally:
            self._in_flight_ops = max(0, self._in_flight_ops - 1)

    async def prompt(
        self,
        session_id: str,
        text: str,
        *,
        timeout_seconds: float = 180.0,
    ) -> AcpPromptResult:
        """Send one prompt message to `session_id` and collect streamed text and normalized token usage."""
        sid = validate_agy_identifier(session_id, field_name="conversation_id", allow_empty=False)
        collector = _SessionPromptCollector()
        self._collectors[sid] = collector
        self._in_flight_ops += 1
        t0 = time.perf_counter()
        try:
            res = await self._rpc_call(
                "session/prompt",
                {
                    "sessionId": sid,
                    "prompt": [{"type": "text", "text": text}],
                },
                timeout_seconds=timeout_seconds,
            )
            llm_ms = (time.perf_counter() - t0) * 1000.0
            joined = "".join(collector.text_chunks).strip()
            if not joined:
                fallback_text = res.get("response") or res.get("text") or ""
                joined = str(fallback_text).strip()
            res_usage = res.get("usage") if isinstance(res.get("usage"), dict) else None
            pt, ct, ot = extract_acp_usage(res_usage, collector.update_usages)
            return AcpPromptResult(
                text=joined,
                stop_reason=str(res.get("stopReason") or ""),
                llm_ms=llm_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
            )
        finally:
            self._collectors.pop(sid, None)
            self._in_flight_ops = max(0, self._in_flight_ops - 1)

    async def close_session(self, session_id: str, *, timeout_seconds: float = 5.0) -> None:
        """Release server-side in-memory session handle via `session/close` (best-effort)."""
        if not self.alive:
            return
        try:
            sid = validate_agy_identifier(session_id, field_name="conversation_id", allow_empty=False)
        except ValueError:
            return
        try:
            await self._rpc_call(
                "session/close",
                {"sessionId": sid},
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            logger.debug("Best-effort session/close(%s) failed: %s", sid, exc)

    async def _terminate_proc(self, proc: asyncio.subprocess.Process, *, force: bool) -> None:
        if not force and proc.returncode is None and proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
        else:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.returncode is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass

    async def _reset_dead_proc(self) -> None:
        proc = self.proc
        self.proc = None
        self._initialized = False
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=1.0)
                except BaseException:
                    pass
        self._reader_task = None
        self._stderr_task = None
        if proc is not None:
            await self._terminate_proc(proc, force=True)

    async def close(self, *, force: bool = False) -> None:
        self._closed = True
        self._initialized = False
        proc = self.proc
        self.proc = None
        self._fail_all_pending(AcpTransportError("agy ACP client closed"))

        for bg in list(self._bg_tasks):
            bg.cancel()
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
        self._bg_tasks.clear()

        try:
            if proc is not None:
                await self._terminate_proc(proc, force=force)
        except Exception:
            pass
        finally:
            if self._on_unregister is not None:
                self._on_unregister(self)

        for task in (self._reader_task, self._stderr_task):
            if task is not None:
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=1.0)
                except BaseException:
                    pass
        self._reader_task = None
        self._stderr_task = None
        self._collectors.clear()

    def kill_sync(self) -> None:
        self._closed = True
        self._initialized = False
        proc = self.proc
        self.proc = None
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass
        if self._on_unregister is not None:
            self._on_unregister(self)
