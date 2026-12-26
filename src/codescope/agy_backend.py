"""Antigravity CLI (`agy`) pure-context stream-json backend with per-module session reuse."""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codescope import get_data_dir
from codescope.config import (
    CodeScopeConfig,
    validate_agy_bin_path,
    validate_agy_identifier,
)
from codescope.prompt_builder import AssembledPrompt
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore, normalize_workspace_key

logger = logging.getLogger("codescope.agy_backend")

_STREAM_LINE_LIMIT = 16 * 1024 * 1024  # 16 MiB per NDJSON event line
_AGY_MAX_USER_MESSAGE_BYTES = 160_000  # Stay safely under agy's ~190-200KB per-user-message truncation cap
_AGY_CHUNK_TARGET_BYTES = 152_000
_MODEL_LINE_RE = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9._:-]*)\s+(.+?)\s*$")
_GEMINI_512K_PREFIXES = ("gemini-4-", "gemini-helium", "gemini-pro-orchestrator")
_ALLOWED_AGY_BASENAMES: frozenset[str] = frozenset({"agy", "agy.exe"})
_FORBIDDEN_SCRIPT_EXTS: frozenset[str] = frozenset({".cmd", ".bat", ".ps1", ".vbs", ".js", ".jse", ".msc", ".hta", ".sh"})

_SESSION_INVALID_MARKERS: tuple[str, ...] = (
    "session not found",
    "conversation not found",
    "conversation expired",
    "invalid conversation",
    "no such conversation",
    "failed to resume",
)
_TERMINAL_ERROR_MARKERS: tuple[str, ...] = (
    "not logged in",
    "unauthorized",
    "unauthenticated",
    "login",
    "quota",
    "credit",
    "limit exceeded",
    "exhausted",
    "invalid model",
    "model not found",
    "unknown model",
    "unknown agent",
    "context length",
    "too long",
    "token limit",
    "timed out",
    "timeout",
    "workspace stopped",
)
_TERMINAL_HTTP_RE = re.compile(r"\b(?:401|403|429)\b")
_RETRYABLE_ERROR_MARKERS: tuple[str, ...] = (
    "stream closed",
    "i/o error",
    "exited prematurely",
    "connection reset",
    "temporarily unavailable",
    "broken pipe",
)
_RETRYABLE_HTTP_RE = re.compile(r"\b(?:500|502|503|504)\b")

_SESSION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agy_sessions (
    session_key TEXT PRIMARY KEY,
    workspace_path TEXT NOT NULL,
    module_id TEXT NOT NULL,
    model TEXT NOT NULL,
    agent TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    prefix_hash TEXT NOT NULL,
    layer4_hash TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    mutation_seq INTEGER NOT NULL DEFAULT 0,
    last_used_at REAL NOT NULL DEFAULT 0.0
);
"""


_norm_ws = normalize_workspace_key


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _is_session_invalid_error(error_message: str) -> bool:
    """Return True when `error_message` indicates a deleted/expired/unresumable agy conversation."""
    low = (error_message or "").lower()
    return any(marker in low for marker in _SESSION_INVALID_MARKERS)


def _is_terminal_agy_error(error_message: str) -> bool:
    """Return True for non-retryable terminal errors (auth, quota, invalid model/agent, context limit, timeout, stopped)."""
    low = (error_message or "").lower()
    if any(marker in low for marker in _TERMINAL_ERROR_MARKERS):
        return True
    if _TERMINAL_HTTP_RE.search(low):
        return True
    return False


def _is_retryable_agy_error(error_message: str) -> bool:
    """Return True only for transient pipe/I/O/stream EOF or temporary 5xx errors (never for terminal errors)."""
    low = (error_message or "").lower()
    if not low or _is_terminal_agy_error(low):
        return False
    if any(marker in low for marker in _RETRYABLE_ERROR_MARKERS):
        return True
    if _RETRYABLE_HTTP_RE.search(low):
        return True
    return False


def _is_unc_or_device_path(raw: str) -> bool:
    """Return True for UNC/network/device paths regardless of slash direction (e.g., \\\\, //, \\/, /\\)."""
    return raw.replace("/", "\\").startswith("\\\\")


def _is_allowed_agy_binary(path: Path) -> bool:
    """Return True iff `path` is a safe local `agy` native executable (not UNC/device, not script shim)."""
    raw = str(path)
    if _is_unc_or_device_path(raw):
        return False
    name_low = path.name.lower()
    if name_low not in _ALLOWED_AGY_BASENAMES:
        return False
    if path.suffix.lower() in _FORBIDDEN_SCRIPT_EXTS:
        return False
    if not path.is_file():
        return False
    if os.name != "nt" and not os.access(path, os.X_OK):
        return False
    return True


def _known_official_agy_paths() -> list[Path]:
    """Return platform-standard local install locations for the native `agy` binary."""
    candidates: list[Path] = []
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(Path(local_app_data) / "agy" / "bin" / "agy.exe")
        candidates.append(Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe")
    else:
        candidates.append(Path.home() / ".local" / "bin" / "agy")
        candidates.append(Path("/usr/local/bin/agy"))
    return candidates


def _find_agy_in_safe_path(exe_name: str = "agy") -> str | None:
    """Search explicit absolute PATH entries for `agy`, never consulting CWD, relative entries, or UNC paths."""
    cleaned_name = (exe_name or "agy").strip()
    if cleaned_name.lower() not in _ALLOWED_AGY_BASENAMES:
        return None
    if os.name == "nt":
        names = ["agy.exe"] if cleaned_name.lower() == "agy.exe" else ["agy.exe", "agy"]
    else:
        names = [cleaned_name]

    try:
        cwd_norm = os.path.normcase(os.path.realpath(os.getcwd()))
    except OSError:
        cwd_norm = ""

    raw_path = os.environ.get("PATH", "")
    for raw_entry in raw_path.split(os.pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry or entry in {".", "./", ".\\"}:
            continue
        if _is_unc_or_device_path(entry):
            continue
        entry_path = Path(entry)
        if not entry_path.is_absolute():
            continue
        try:
            entry_resolved = entry_path.resolve()
        except OSError:
            continue
        if _is_unc_or_device_path(str(entry_resolved)):
            continue
        if cwd_norm and os.path.normcase(str(entry_resolved)) == cwd_norm:
            continue
        for fname in names:
            cand_path = entry_resolved / fname
            if _is_unc_or_device_path(str(cand_path)):
                continue
            if _is_allowed_agy_binary(cand_path):
                try:
                    resolved = cand_path.resolve()
                except OSError:
                    continue
                if _is_allowed_agy_binary(resolved):
                    return str(resolved)
    return None


def _build_agy_exec_prefix(agy_bin: str) -> list[str]:
    """Return argv prefix to invoke the resolved agy binary (test seam for deterministic unit tests)."""
    return [agy_bin]


def _resolve_from_official_paths() -> str | None:
    for path in _known_official_agy_paths():
        if _is_unc_or_device_path(str(path)):
            continue
        if _is_allowed_agy_binary(path):
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if _is_allowed_agy_binary(resolved):
                return str(resolved)
    return None


def resolve_agy_binary(configured: str = "") -> str | None:
    """Resolve and strictly validate the local Antigravity CLI (`agy`) native executable path."""
    cand = (configured or "").strip()
    if cand:
        try:
            validated = validate_agy_bin_path(cand)
        except ValueError:
            return None
        if not validated or _is_unc_or_device_path(validated):
            return None
        expanded = Path(validated).expanduser()
        if _is_unc_or_device_path(str(expanded)):
            return None
        if expanded.is_absolute():
            try:
                resolved = expanded.resolve()
            except OSError:
                return None
            return str(resolved) if _is_allowed_agy_binary(resolved) else None
        # Only allow bare `agy` / `agy.exe` lookups via safe PATH entries and known official paths
        if expanded.name.lower() not in _ALLOWED_AGY_BASENAMES or len(expanded.parts) != 1:
            return None
        found = _find_agy_in_safe_path(expanded.name)
        if found:
            return found
        return _resolve_from_official_paths()

    if os.name == "nt":
        official = _resolve_from_official_paths()
        if official:
            return official
        return _find_agy_in_safe_path("agy")

    in_path = _find_agy_in_safe_path("agy")
    if in_path:
        return in_path
    return _resolve_from_official_paths()


def _ensure_clean_agy_cwd(data_dir: Path) -> Path:
    """Return an isolated empty directory so `agy` never inherits target-repo AGENTS.md/rules."""
    clean_dir = data_dir / "agy_cwd"
    clean_dir.mkdir(parents=True, exist_ok=True)
    return clean_dir


def _normalize_single_usage(u: dict[str, Any]) -> tuple[int, int, int]:
    """Normalize a single agy usage dict into (total_prompt_tokens, cached_tokens, completion_tokens).

    Antigravity CLI `stream-json` emits `input_tokens` (uncached) + `cache_read_tokens` (cached)
    separately (`total_tokens == input_tokens + output_tokens`), while OpenAI-style schemas report
    `prompt_tokens` inclusively with `cached_tokens`.
    """
    if not isinstance(u, dict):
        return 0, 0, 0
    uses_agy_schema = "cache_read_tokens" in u or ("input_tokens" in u and "prompt_tokens" not in u)
    raw_in = int(u.get("input_tokens") if u.get("input_tokens") is not None else (u.get("prompt_tokens") or 0))
    cached = int(u.get("cache_read_tokens") if u.get("cache_read_tokens") is not None else (u.get("cached_tokens") or 0))
    out = int(u.get("output_tokens") if u.get("output_tokens") is not None else (u.get("completion_tokens") or 0))
    thinking = int(u.get("thinking_tokens") or 0)
    total_field = int(u.get("total_tokens") or 0)

    if cached <= 0:
        return max(0, raw_in), 0, max(0, out)

    if cached > raw_in:
        prompt = raw_in + cached
    elif total_field > 0 and (
        abs(total_field - (raw_in + cached + out)) <= 5
        or (thinking > 0 and abs(total_field - (raw_in + cached + out + thinking)) <= 5)
    ):
        prompt = raw_in + cached
    elif uses_agy_schema:
        prompt = raw_in + cached
    else:
        prompt = max(raw_in, cached)

    cached = max(0, min(cached, prompt)) if prompt > 0 else 0
    return max(0, prompt), cached, max(0, out)


def extract_agy_turn_usage(
    step_usages: list[dict[str, Any]],
    result_usage: dict[str, Any] | None = None,
) -> tuple[int, int, int]:
    """Extract current-turn (prompt_tokens, cached_tokens, completion_tokens) without multi-turn double counting."""
    if step_usages:
        pt_sum = 0
        ct_sum = 0
        ot_sum = 0
        for u in step_usages:
            pt, ct, ot = _normalize_single_usage(u)
            pt_sum += pt
            ct_sum += ct
            ot_sum += ot
        return pt_sum, ct_sum, ot_sum
    if isinstance(result_usage, dict):
        return _normalize_single_usage(result_usage)
    return 0, 0, 0


def build_agy_turn1_prompt(assembled: AssembledPrompt, prompt_question: str) -> str:
    """Build the initial turn prompt carrying all 4 layers (system + cold baseline + shared base + diff + question)."""
    return (
        f"{assembled.layer1_system}\n\n"
        f"{assembled.layer2_cold}\n\n"
        f"{assembled.layer3_shared_base}\n\n"
        f"{assembled.layer4_hot}\n\n"
        f"[QUESTION]\n{prompt_question.strip()}"
    )


def build_agy_followup_prompt(
    assembled: AssembledPrompt,
    prompt_question: str,
    *,
    layer4_changed: bool,
) -> str:
    """Build a follow-up turn prompt that preserves the frozen Turn-1 KV prefix and only appends delta + question."""
    if layer4_changed:
        return (
            "[UPDATED LAYER 4 OVERLAY]\n"
            "以下增量变更严格覆盖本会话此前所有旧版 Layer 4 补丁，请结合本会话已提供的 Layer 2 冻结基线与 Layer 3 共享底座作答：\n\n"
            f"{assembled.layer4_hot}\n\n"
            f"[QUESTION]\n{prompt_question.strip()}"
        )
    return (
        "[CONTEXT STATUS]\n"
        "模块冻结基线与增量变更均未发生变化，请继续基于本会话既有源码上下文作答。\n\n"
        f"[QUESTION]\n{prompt_question.strip()}"
    )


def split_utf8_chunks(text: str, max_bytes: int = _AGY_CHUNK_TARGET_BYTES) -> list[str]:
    """Split text cleanly along line (or UTF-8 char) boundaries so every chunk is <= max_bytes UTF-8 bytes."""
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
            # Hard-split an oversized single line cleanly on UTF-8 codepoint boundaries
            raw_b = line.encode("utf-8")
            pos = 0
            total_b = len(raw_b)
            while pos < total_b:
                end = min(total_b, pos + max_bytes)
                if end < total_b:
                    while end > pos and (raw_b[end] & 0xC0) == 0x80:
                        end -= 1
                if end == pos:
                    # Single UTF-8 codepoint exceeds max_bytes (e.g. max_bytes < 4): advance past full codepoint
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


def build_agy_turn1_messages(
    assembled: AssembledPrompt,
    prompt_question: str,
    *,
    max_message_bytes: int = _AGY_MAX_USER_MESSAGE_BYTES,
) -> list[str]:
    """Build 1 or more UTF-8-bounded Turn-1 messages so agy never truncates large 180K+ module baselines."""
    single = build_agy_turn1_prompt(assembled, prompt_question)
    if len(single.encode("utf-8")) <= max_message_bytes:
        return [single]

    full_context = (
        f"{assembled.layer1_system}\n\n"
        f"{assembled.layer2_cold}\n\n"
        f"{assembled.layer3_shared_base}\n\n"
        f"{assembled.layer4_hot}"
    )
    chunk_limit = max(1024, max_message_bytes - 8_000)
    chunks = split_utf8_chunks(full_context, max_bytes=chunk_limit)
    q_block = f"[QUESTION]\n{prompt_question.strip()}"
    q_bytes = len(q_block.encode("utf-8"))

    # If the final context chunk + question would exceed max_message_bytes, send question in its own final turn
    tail_with_q_too_big = (len(chunks[-1].encode("utf-8")) + q_bytes + 512) > max_message_bytes
    total_parts = len(chunks)
    messages: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        is_last_chunk = idx == total_parts
        if not is_last_chunk or tail_with_q_too_big:
            messages.append(
                f"[CODEBASE CONTEXT PART {idx}/{total_parts}]\n"
                "以下为模块源码上下文分段加载，请完整记住但先不要分析。仅回复 `ACK` 三个字母。\n\n"
                f"{chunk}"
            )
        else:
            messages.append(
                f"[CODEBASE CONTEXT PART {idx}/{total_parts} — FINAL]\n"
                f"{chunk}\n\n"
                "以上全部上下文已发送完毕，请直接结合完整上下文回答下方问题：\n\n"
                f"{q_block}"
            )

    if tail_with_q_too_big:
        messages.append(
            "以上全部上下文分段已发送完毕，请直接结合完整上下文回答下方问题：\n\n"
            f"{q_block}"
        )
    return messages


def build_agy_followup_messages(
    assembled: AssembledPrompt,
    prompt_question: str,
    *,
    layer4_changed: bool,
    max_message_bytes: int = _AGY_MAX_USER_MESSAGE_BYTES,
) -> list[str]:
    """Build 1 or more UTF-8-bounded follow-up messages (auto-chunking oversized Layer 4 diffs if needed)."""
    single = build_agy_followup_prompt(assembled, prompt_question, layer4_changed=layer4_changed)
    if not layer4_changed or len(single.encode("utf-8")) <= max_message_bytes:
        return [single]

    chunk_limit = max(1024, max_message_bytes - 8_000)
    chunks = split_utf8_chunks(assembled.layer4_hot, max_bytes=chunk_limit)
    q_block = f"[QUESTION]\n{prompt_question.strip()}"
    q_bytes = len(q_block.encode("utf-8"))
    tail_with_q_too_big = (len(chunks[-1].encode("utf-8")) + q_bytes + 512) > max_message_bytes
    total_parts = len(chunks)
    messages: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        is_last = idx == total_parts
        if not is_last or tail_with_q_too_big:
            messages.append(
                f"[UPDATED LAYER 4 OVERLAY PART {idx}/{total_parts}]\n"
                "以下为最新增量变更分段（严格覆盖此前旧版 Layer 4 补丁），请完整记住并仅回复 `ACK` 三个字母。\n\n"
                f"{chunk}"
            )
        else:
            messages.append(
                f"[UPDATED LAYER 4 OVERLAY PART {idx}/{total_parts} — FINAL]\n"
                f"{chunk}\n\n"
                "以上最新增量补丁已全部发送完毕，请结合冻结基线与最新补丁回答下方问题：\n\n"
                f"{q_block}"
            )
    if tail_with_q_too_big:
        messages.append(
            "以上最新增量补丁已全部发送完毕，请结合冻结基线与最新补丁回答下方问题：\n\n"
            f"{q_block}"
        )
    return messages


async def _send_message_sequence(
    worker: _AgyStreamWorker,
    messages: list[str],
    *,
    timeout_seconds: float,
) -> AgyTurnResult:
    """Send 1 or more sequential messages over `worker` under a single shared wall-clock timeout budget."""
    deadline = time.monotonic() + max(5.0, float(timeout_seconds))
    total_llm_ms = 0.0
    total_pt = 0
    total_ct = 0
    total_ot = 0
    last_res: AgyTurnResult | None = None

    for idx, msg in enumerate(messages):
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            await worker.close(force=True)
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id="",
                error_message=f"agy CLI timed out during chunk {idx + 1}/{len(messages)} ({timeout_seconds:.0f}s budget)",
                llm_ms=total_llm_ms,
                prompt_tokens=total_pt,
                cached_tokens=total_ct,
                completion_tokens=total_ot,
            )
        res = await worker.send_turn(msg, timeout_seconds=remaining)
        total_llm_ms += res.llm_ms
        total_pt += res.prompt_tokens
        total_ct += res.cached_tokens
        total_ot += res.completion_tokens
        last_res = res
        if not res.ok:
            res.llm_ms = total_llm_ms
            res.prompt_tokens = total_pt
            res.cached_tokens = total_ct
            res.completion_tokens = total_ot
            return res

    assert last_res is not None
    last_res.llm_ms = total_llm_ms
    last_res.prompt_tokens = total_pt
    last_res.cached_tokens = total_ct
    last_res.completion_tokens = total_ot
    return last_res


@dataclass
class AgySessionRecord:
    session_key: str
    workspace_path: str
    module_id: str
    model: str
    agent: str
    conversation_id: str
    prefix_hash: str
    layer4_hash: str
    turn_count: int = 0
    mutation_seq: int = 0
    last_used_at: float = 0.0


@dataclass
class AgyTurnResult:
    ok: bool
    text: str
    conversation_id: str = ""
    error_message: str = ""
    llm_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    resumed_session: bool = False
    session_turn: int = 1


_SESSION_DB_INIT_LOCK = threading.Lock()
_SESSION_DB_INITIALIZED: set[str] = set()


class AgySessionStore:
    """Cross-process ACID SQLite WAL registry mapping module sessions to agy conversation IDs."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = get_data_dir(data_dir)
        self.db_path = self.data_dir / "agy_sessions.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @staticmethod
    def make_key(workspace_path: str | Path, module_id: str, model: str, agent: str) -> str:
        return f"{_norm_ws(workspace_path)}::{module_id.strip()}::{model.strip()}::{agent.strip()}"

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=10000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        db_key = os.path.normcase(str(self.db_path.resolve()))
        if db_key in _SESSION_DB_INITIALIZED and self.db_path.is_file():
            return
        with _SESSION_DB_INIT_LOCK:
            if db_key in _SESSION_DB_INITIALIZED and self.db_path.is_file():
                return
            for attempt in range(6):
                try:
                    with self._session() as conn:
                        conn.execute("PRAGMA journal_mode=WAL;")
                        conn.execute("PRAGMA synchronous=NORMAL;")
                        conn.executescript(_SESSION_SCHEMA_SQL)
                    _SESSION_DB_INITIALIZED.add(db_key)
                    return
                except sqlite3.OperationalError as exc:
                    if attempt >= 5 or ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()):
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def get(self, session_key: str) -> AgySessionRecord | None:
        try:
            with self._session() as conn:
                row = conn.execute(
                    "SELECT * FROM agy_sessions WHERE session_key = ?",
                    (session_key,),
                ).fetchone()
        except sqlite3.Error as exc:
            logger.debug("Failed to query agy_sessions.db: %s", exc)
            return None
        if row is None:
            return None
        cid = str(row["conversation_id"] or "").strip()
        try:
            cid = validate_agy_identifier(cid, field_name="conversation_id", allow_empty=False)
        except ValueError:
            return None
        return AgySessionRecord(
            session_key=str(row["session_key"]),
            workspace_path=str(row["workspace_path"]),
            module_id=str(row["module_id"]),
            model=str(row["model"]),
            agent=str(row["agent"]),
            conversation_id=cid,
            prefix_hash=str(row["prefix_hash"]),
            layer4_hash=str(row["layer4_hash"]),
            turn_count=int(row["turn_count"]),
            mutation_seq=int(row["mutation_seq"]),
            last_used_at=float(row["last_used_at"]),
        )

    def upsert(self, record: AgySessionRecord) -> AgySessionRecord:
        cid = validate_agy_identifier(record.conversation_id, field_name="conversation_id", allow_empty=False)
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO agy_sessions (
                    session_key, workspace_path, module_id, model, agent,
                    conversation_id, prefix_hash, layer4_hash,
                    turn_count, mutation_seq, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    workspace_path = excluded.workspace_path,
                    module_id = excluded.module_id,
                    model = excluded.model,
                    agent = excluded.agent,
                    conversation_id = excluded.conversation_id,
                    prefix_hash = excluded.prefix_hash,
                    layer4_hash = excluded.layer4_hash,
                    turn_count = excluded.turn_count,
                    mutation_seq = excluded.mutation_seq,
                    last_used_at = excluded.last_used_at
                """,
                (
                    record.session_key,
                    record.workspace_path,
                    record.module_id,
                    record.model,
                    record.agent,
                    cid,
                    record.prefix_hash,
                    record.layer4_hash,
                    int(record.turn_count),
                    int(record.mutation_seq),
                    float(record.last_used_at),
                ),
            )
        return record

    def delete(self, session_key: str) -> None:
        try:
            with self._session() as conn:
                conn.execute("DELETE FROM agy_sessions WHERE session_key = ?", (session_key,))
        except sqlite3.Error as exc:
            logger.debug("Failed to delete from agy_sessions.db: %s", exc)

    def delete_workspace(self, workspace_path: str | Path) -> int:
        """Delete all persisted agy session rows belonging to `workspace_path`."""
        ws_prefix = f"{_norm_ws(workspace_path)}::"
        try:
            with self._session() as conn:
                cur = conn.execute(
                    "DELETE FROM agy_sessions WHERE substr(session_key, 1, ?) = ?",
                    (len(ws_prefix), ws_prefix),
                )
                return int(cur.rowcount or 0)
        except sqlite3.Error as exc:
            logger.debug("Failed to delete workspace rows from agy_sessions.db: %s", exc)
            return 0


class _AgyStreamWorker:
    """Single long-lived `agy --input-format stream-json --output-format stream-json` subprocess."""

    def __init__(
        self,
        *,
        agy_bin: str,
        cwd: Path,
        model: str,
        agent: str,
        conversation_id: str | None = None,
        mutation_seq: int = 0,
        workspace_key: str = "",
        data_dir: Path | None = None,
        data_dir_key: str = "",
        on_register: Any = None,
        on_unregister: Any = None,
    ) -> None:
        self.agy_bin = agy_bin
        self.cwd = cwd
        self.model = validate_agy_identifier(model, field_name="model", allow_empty=False)
        self.agent = validate_agy_identifier(agent, field_name="agy_agent", allow_empty=False)
        self.conversation_id = validate_agy_identifier(
            conversation_id or "", field_name="conversation_id", allow_empty=True
        )
        self.mutation_seq = mutation_seq
        self.workspace_key = workspace_key
        self.data_dir = data_dir
        self.data_dir_key = data_dir_key or (_norm_ws(data_dir) if data_dir is not None else "")
        self.last_used_at = time.monotonic()
        self.proc: asyncio.subprocess.Process | None = None
        self._closed: bool = False
        self._stderr_chunks: list[str] = []
        self._stderr_task: asyncio.Task[None] | None = None
        self._on_register = on_register
        self._on_unregister = on_unregister

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self) -> None:
        if self._closed:
            raise asyncio.CancelledError("Worker closed before spawn")
        if self.alive:
            return
        cmd = [
            *_build_agy_exec_prefix(self.agy_bin),
            "--model",
            self.model,
            "--agent",
            self.agent,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
        ]
        if self.conversation_id:
            cmd.extend(["--conversation", self.conversation_id])

        self._stderr_chunks = []
        if self._on_register is not None:
            self._on_register(self)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_STREAM_LINE_LIMIT,
                creationflags=_creationflags(),
            )
        except BaseException:
            if self._on_unregister is not None:
                self._on_unregister(self)
            raise
        if self._closed:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                if proc.returncode is None:
                    proc.kill()
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except BaseException:
                pass
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
            if self._on_unregister is not None:
                self._on_unregister(self)
            raise asyncio.CancelledError("Worker closed during spawn")
        self.proc = proc
        self._stderr_task = asyncio.create_task(self._drain_stderr())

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

    def stderr_tail(self) -> str:
        return "".join(self._stderr_chunks).strip()[-600:]

    async def send_turn(self, content: str, *, timeout_seconds: float) -> AgyTurnResult:
        t0 = time.perf_counter()
        payload_bytes = (
            json.dumps({"event": "user", "message": {"content": content}}, ensure_ascii=False) + "\n"
        ).encode("utf-8")

        step_usages: list[dict[str, Any]] = []
        result_obj: dict[str, Any] | None = None
        seen_cid = self.conversation_id

        async def _exchange() -> None:
            nonlocal result_obj, seen_cid
            if not self.alive:
                await self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(payload_bytes)
            await self.proc.stdin.drain()

            while True:
                raw_line = await self.proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                etype = ev.get("event")
                if etype == "init":
                    cid = str(ev.get("conversation_id") or "").strip()
                    if cid:
                        seen_cid = cid
                elif etype == "step_update":
                    su = ev.get("step_update")
                    if isinstance(su, dict):
                        cid = str(su.get("conversation_id") or "").strip()
                        if cid:
                            seen_cid = cid
                        if su.get("state") == "DONE" and isinstance(su.get("usage"), dict):
                            step_usages.append(su["usage"])
                elif etype == "result":
                    res = ev.get("result")
                    if isinstance(res, dict):
                        cid = str(res.get("conversation_id") or "").strip()
                        if cid:
                            seen_cid = cid
                        result_obj = res
                    break

        try:
            await asyncio.wait_for(_exchange(), timeout=max(5.0, float(timeout_seconds)))
        except asyncio.CancelledError:
            self.signal_kill()
            try:
                await asyncio.shield(self.close(force=True))
            except BaseException:
                pass
            raise
        except asyncio.TimeoutError:
            llm_ms = (time.perf_counter() - t0) * 1000.0
            await self.close(force=True)
            pt, ct, ot = extract_agy_turn_usage(step_usages, None)
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id="",
                error_message=f"agy CLI timed out after {timeout_seconds:.0f}s",
                llm_ms=llm_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
            )
        except (OSError, ValueError) as exc:
            llm_ms = (time.perf_counter() - t0) * 1000.0
            err_tail = self.stderr_tail()
            await self.close(force=True)
            detail = f"{exc} ({err_tail})" if err_tail else str(exc)
            pt, ct, ot = extract_agy_turn_usage(step_usages, None)
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id="",
                error_message=f"agy CLI I/O error: {detail}",
                llm_ms=llm_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
            )

        llm_ms = (time.perf_counter() - t0) * 1000.0
        self.last_used_at = time.monotonic()

        if result_obj is None:
            err_tail = self.stderr_tail()
            rc = self.proc.returncode if self.proc is not None else None
            await self.close(force=True)
            detail = err_tail or f"process exited prematurely (rc={rc})"
            pt, ct, ot = extract_agy_turn_usage(step_usages, None)
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id="",
                error_message=f"agy CLI stream closed without result: {detail}",
                llm_ms=llm_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
            )

        if seen_cid:
            try:
                self.conversation_id = validate_agy_identifier(
                    seen_cid, field_name="conversation_id", allow_empty=False
                )
            except ValueError:
                logger.warning("Ignoring invalid conversation_id emitted by agy stdout.")

        status = str(result_obj.get("status") or "").upper()
        if status != "SUCCESS":
            err_msg = str(result_obj.get("error") or f"agy status={status or 'UNKNOWN'}").strip()
            stderr_extra = self.stderr_tail()
            if stderr_extra and stderr_extra not in err_msg:
                err_msg = f"{err_msg} ({stderr_extra})"
            pt, ct, ot = extract_agy_turn_usage(step_usages, result_obj.get("usage"))
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id=self.conversation_id,
                error_message=err_msg,
                llm_ms=llm_ms,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=ot,
            )

        response_text = str(result_obj.get("response") or "").strip()
        pt, ct, ot = extract_agy_turn_usage(step_usages, result_obj.get("usage"))
        return AgyTurnResult(
            ok=True,
            text=response_text,
            conversation_id=self.conversation_id,
            llm_ms=llm_ms,
            prompt_tokens=pt,
            cached_tokens=ct,
            completion_tokens=ot,
        )

    async def close(self, *, force: bool = False) -> None:
        self._closed = True
        proc = self.proc
        self.proc = None
        try:
            if proc is not None:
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
        except Exception:
            pass
        finally:
            if self._on_unregister is not None:
                self._on_unregister(self)

        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await asyncio.wait_for(self._stderr_task, timeout=1.0)
            except BaseException:
                pass
            self._stderr_task = None

        if proc is not None:
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass

    def signal_kill(self) -> None:
        """Send immediate kill signal while preserving `self.proc` so async `close()` can reap & clean up."""
        self._closed = True
        proc = self.proc
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass

    def kill_sync(self) -> None:
        self._closed = True
        proc = self.proc
        self.proc = None
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass
        if self._on_unregister is not None:
            self._on_unregister(self)


@dataclass
class _PoolEntry:
    worker: _AgyStreamWorker | None
    lock: asyncio.Lock
    refs: int = 0


class AgyWorkerPool:
    """Manages warm stream-json workers on a dedicated daemon event loop for cross-thread reuse."""

    def __init__(self, *, reaper_interval_seconds: float = 30.0) -> None:
        self._guard = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._reaper_interval = max(1.0, float(reaper_interval_seconds))
        self._idle_close_seconds: float = 2400.0
        # Lock-guarded registry of ALL spawned workers (including in-flight Turn-1/resume/probe workers)
        self._active_workers: set[_AgyStreamWorker] = set()
        # Accessed strictly on self._loop: pool_key -> _PoolEntry
        self._entries: dict[str, _PoolEntry] = {}
        self._reaper_task: asyncio.Task[None] | None = None

    def _register_worker(self, worker: _AgyStreamWorker) -> None:
        with self._guard:
            self._active_workers.add(worker)

    def _unregister_worker(self, worker: _AgyStreamWorker) -> None:
        with self._guard:
            self._active_workers.discard(worker)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._guard:
            if self._loop is not None and not self._loop.is_closed() and self._thread is not None and self._thread.is_alive():
                return self._loop
            ready = threading.Event()
            created: list[asyncio.AbstractEventLoop] = []

            def _runner() -> None:
                lp = asyncio.new_event_loop()
                asyncio.set_event_loop(lp)
                created.append(lp)
                self._reaper_task = lp.create_task(self._reaper_loop())
                ready.set()
                try:
                    lp.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(lp)
                        for task in pending:
                            task.cancel()
                        if pending:
                            lp.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    except Exception:
                        pass
                    lp.close()

            th = threading.Thread(target=_runner, name="codescope-agy-pool", daemon=True)
            th.start()
            ready.wait(timeout=5.0)
            if not created:
                raise RuntimeError("Failed to initialize CodeScope agy worker event loop.")
            self._loop = created[0]
            self._thread = th
            return self._loop

    async def _reaper_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reaper_interval)
            try:
                await self._reap_idle_on_loop(self._idle_close_seconds)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("agy_cli idle reaper error: %s", exc)

    async def _submit(self, coro: Any) -> Any:
        pool_loop = self._ensure_loop()
        if asyncio.get_running_loop() is pool_loop:
            return await coro
        cfut = asyncio.run_coroutine_threadsafe(coro, pool_loop)
        return await asyncio.wrap_future(cfut)

    @staticmethod
    def _make_pool_key(data_dir: Path, session_key: str) -> str:
        return f"{_norm_ws(data_dir)}::{session_key}"

    @asynccontextmanager
    async def _acquire_entry_on_loop(self, pool_key: str) -> AsyncIterator[_PoolEntry]:
        entry = self._entries.get(pool_key)
        if entry is None:
            entry = _PoolEntry(worker=None, lock=asyncio.Lock(), refs=0)
            self._entries[pool_key] = entry
        entry.refs += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield entry
        finally:
            if acquired:
                entry.lock.release()
            entry.refs -= 1
            if (
                entry.refs == 0
                and entry.worker is None
                and not entry.lock.locked()
                and self._entries.get(pool_key) is entry
            ):
                self._entries.pop(pool_key, None)

    async def _reap_idle_on_loop(self, idle_seconds: float) -> int:
        now = time.monotonic()
        running_cache: dict[str, set[str] | None] = {}
        to_close: list[_AgyStreamWorker] = []
        for key, entry in list(self._entries.items()):
            if entry.refs > 0 or entry.lock.locked():
                continue
            worker = entry.worker
            if worker is None:
                self._entries.pop(key, None)
                continue
            ws_inactive = False
            if worker.data_dir is not None:
                cache_k = worker.data_dir_key
                if cache_k not in running_cache:
                    running_cache[cache_k] = WorkspaceStateStore.list_status_keys_if_exists(
                        worker.data_dir, STATUS_RUNNING
                    )
                running_keys = running_cache[cache_k]
                if running_keys is not None:
                    ws_inactive = worker.workspace_key not in running_keys
            is_idle_expired = idle_seconds > 0 and (now - worker.last_used_at) >= idle_seconds
            if not worker.alive or ws_inactive or is_idle_expired:
                entry.worker = None
                self._entries.pop(key, None)
                to_close.append(worker)
        if to_close:
            await asyncio.gather(*(w.close() for w in to_close), return_exceptions=True)
        return len(to_close)

    async def reap_idle(self, idle_seconds: float) -> int:
        with self._guard:
            if self._loop is None or self._loop.is_closed():
                return 0
        return int(await self._submit(self._reap_idle_on_loop(idle_seconds)))

    def count_workspace_workers(
        self,
        workspace_path: str | Path,
        *,
        data_dir: Path | None = None,
    ) -> int:
        """Thread-safe live count of active warm workers belonging to `workspace_path`."""
        ws_norm = _norm_ws(workspace_path)
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        with self._guard:
            return sum(
                1
                for w in self._active_workers
                if w.alive
                and w.workspace_key == ws_norm
                and (dd_norm is None or w.data_dir_key == dd_norm)
            )

    async def _close_workspace_workers_on_loop(self, ws_norm: str, dd_norm: str | None) -> int:
        to_close: list[_AgyStreamWorker] = []
        for key, entry in list(self._entries.items()):
            worker = entry.worker
            if worker is not None:
                matched = worker.workspace_key == ws_norm and (dd_norm is None or worker.data_dir_key == dd_norm)
            else:
                matched = (
                    key.startswith(f"{dd_norm}::{ws_norm}::")
                    if dd_norm is not None
                    else f"::{ws_norm}::" in key
                )
            if not matched:
                continue
            entry.worker = None
            if entry.refs == 0 and not entry.lock.locked():
                self._entries.pop(key, None)
            if worker is not None:
                to_close.append(worker)
        with self._guard:
            for w in list(self._active_workers):
                if (
                    w.workspace_key == ws_norm
                    and (dd_norm is None or w.data_dir_key == dd_norm)
                    and w not in to_close
                ):
                    to_close.append(w)
        live_count = sum(1 for w in to_close if w.alive)
        if to_close:
            await asyncio.gather(*(w.close(force=True) for w in to_close), return_exceptions=True)
        return live_count

    async def close_workspace_workers(
        self,
        workspace_path: str | Path,
        *,
        data_dir: Path | None = None,
    ) -> int:
        """Immediately close all live warm workers belonging to `workspace_path` without stopping the pool loop."""
        with self._guard:
            if self._loop is None or self._loop.is_closed():
                return 0
        ws_norm = _norm_ws(workspace_path)
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        return int(await self._submit(self._close_workspace_workers_on_loop(ws_norm, dd_norm)))

    async def close_all_workers(self, *, data_dir: Path | None = None) -> int:
        """Immediately close all live warm workers (optionally scoped to `data_dir`) while keeping the pool loop ready."""
        with self._guard:
            if self._loop is None or self._loop.is_closed():
                return 0
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        return int(await self._submit(self._close_all_on_loop(dd_norm=dd_norm)))

    async def _close_all_on_loop(self, *, dd_norm: str | None = None) -> int:
        to_close: list[_AgyStreamWorker] = []
        for key, entry in list(self._entries.items()):
            worker = entry.worker
            if dd_norm is not None:
                matched = (
                    worker.data_dir_key == dd_norm
                    if worker is not None
                    else key.startswith(f"{dd_norm}::")
                )
                if not matched:
                    continue
            entry.worker = None
            if entry.refs == 0 and not entry.lock.locked():
                self._entries.pop(key, None)
            if worker is not None:
                to_close.append(worker)
        with self._guard:
            for w in list(self._active_workers):
                if (dd_norm is None or w.data_dir_key == dd_norm) and w not in to_close:
                    to_close.append(w)
        live_count = sum(1 for w in to_close if w.alive)
        if to_close:
            await asyncio.gather(*(w.close(force=True) for w in to_close), return_exceptions=True)
        return live_count

    async def close_current_loop_workers(self) -> None:
        with self._guard:
            loop = self._loop
            thread = self._thread
            if loop is None or loop.is_closed():
                return
        await self._submit(self._close_all_on_loop())
        with self._guard:
            if self._loop is loop and not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
                self._loop = None
                self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def kill_all_sync(self) -> None:
        with self._guard:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            workers = list(self._active_workers)
            self._active_workers.clear()
        for worker in workers:
            worker.kill_sync()
        if loop is not None and not loop.is_closed():
            def _stop_on_loop() -> None:
                self._entries.clear()
                loop.stop()

            try:
                loop.call_soon_threadsafe(_stop_on_loop)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    async def run_module_turn(
        self,
        *,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        prompt_question: str,
        config: CodeScopeConfig,
        data_dir: Path,
        keep_warm: bool = True,
    ) -> AgyTurnResult:
        return await self._submit(
            self._run_module_turn_on_loop(
                workspace_root=workspace_root,
                module_id=module_id,
                assembled=assembled,
                prompt_question=prompt_question,
                config=config,
                data_dir=data_dir,
                keep_warm=keep_warm,
            )
        )

    async def _run_module_turn_on_loop(
        self,
        *,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        prompt_question: str,
        config: CodeScopeConfig,
        data_dir: Path,
        keep_warm: bool = True,
    ) -> AgyTurnResult:
        agy_bin = resolve_agy_binary(config.api.agy_bin)
        if not agy_bin:
            return AgyTurnResult(
                ok=False,
                text="",
                error_message="Antigravity CLI (`agy`) not found or rejected by safety validation. Install `agy` or check `api.agy_bin`.",
            )

        try:
            agent_name = validate_agy_identifier(
                config.api.agy_agent.strip() or "codescope-expert", field_name="agy_agent", allow_empty=False
            )
            model_name = validate_agy_identifier(
                config.api.model.strip() or "gemini-helium-medium", field_name="model", allow_empty=False
            )
        except ValueError as exc:
            return AgyTurnResult(ok=False, text="", error_message=str(exc))

        self._idle_close_seconds = float(config.api.agy_idle_close_seconds)

        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name)
        pool_key = self._make_pool_key(data_dir, skey)
        ws_norm = _norm_ws(workspace_root)
        dd_norm = _norm_ws(data_dir)
        prefix_hash = _sha256_text(assembled.prefix_1_2_3)
        layer4_hash = _sha256_text(assembled.layer4_hot)
        clean_cwd = _ensure_clean_agy_cwd(data_dir)
        max_turns = max(1, int(config.api.agy_max_session_turns))

        async with self._acquire_entry_on_loop(pool_key) as entry:
            warm_worker = entry.worker
            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                if warm_worker is not None:
                    await warm_worker.close(force=True)
                    entry.worker = None
                return AgyTurnResult(ok=False, text="", error_message="Workspace stopped; request aborted.")
            saved = store.get(skey)

            can_resume = (
                saved is not None
                and saved.prefix_hash == prefix_hash
                and saved.turn_count < max_turns
                and bool(saved.conversation_id)
            )

            total_llm_ms = 0.0
            total_prompt_tokens = 0
            total_cached_tokens = 0
            total_completion_tokens = 0

            # Attempt 1: reuse warm or persisted conversation if prefix is unchanged and turn budget allows
            if can_resume:
                assert saved is not None
                layer4_changed = saved.layer4_hash != layer4_hash
                followup_messages = build_agy_followup_messages(
                    assembled, prompt_question, layer4_changed=layer4_changed
                )
                worker: _AgyStreamWorker | None = None
                reused_live = False

                if (
                    warm_worker is not None
                    and warm_worker.alive
                    and warm_worker.conversation_id == saved.conversation_id
                    and warm_worker.mutation_seq == saved.mutation_seq
                    and warm_worker.model == model_name
                    and warm_worker.agent == agent_name
                    and warm_worker.agy_bin == agy_bin
                    and warm_worker.cwd == clean_cwd
                ):
                    worker = warm_worker
                    reused_live = True
                else:
                    if warm_worker is not None:
                        await warm_worker.close()
                        entry.worker = None
                    worker = _AgyStreamWorker(
                        agy_bin=agy_bin,
                        cwd=clean_cwd,
                        model=model_name,
                        agent=agent_name,
                        conversation_id=saved.conversation_id,
                        mutation_seq=saved.mutation_seq,
                        workspace_key=ws_norm,
                        data_dir=data_dir,
                        data_dir_key=dd_norm,
                        on_register=self._register_worker,
                        on_unregister=self._unregister_worker,
                    )

                try:
                    res = await _send_message_sequence(
                        worker, followup_messages, timeout_seconds=config.api.timeout_seconds
                    )
                    total_llm_ms += res.llm_ms
                    total_prompt_tokens += res.prompt_tokens
                    total_cached_tokens += res.cached_tokens
                    total_completion_tokens += res.completion_tokens

                    if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                        await worker.close(force=True)
                        entry.worker = None
                        return AgyTurnResult(
                            ok=False,
                            text="",
                            conversation_id=saved.conversation_id,
                            error_message="Workspace stopped during request.",
                            llm_ms=total_llm_ms,
                            prompt_tokens=total_prompt_tokens,
                            cached_tokens=total_cached_tokens,
                            completion_tokens=total_completion_tokens,
                        )
                    if res.ok:
                        new_seq = saved.mutation_seq + 1
                        new_turn = saved.turn_count + 1
                        worker.mutation_seq = new_seq
                        store.upsert(
                            AgySessionRecord(
                                session_key=skey,
                                workspace_path=str(workspace_root),
                                module_id=module_id,
                                model=model_name,
                                agent=agent_name,
                                conversation_id=res.conversation_id or saved.conversation_id,
                                prefix_hash=prefix_hash,
                                layer4_hash=layer4_hash,
                                turn_count=new_turn,
                                mutation_seq=new_seq,
                                last_used_at=time.time(),
                            )
                        )
                        if keep_warm and new_turn < max_turns:
                            entry.worker = worker
                        else:
                            await worker.close()
                            entry.worker = None
                        res.llm_ms = total_llm_ms
                        res.prompt_tokens = total_prompt_tokens
                        res.cached_tokens = total_cached_tokens
                        res.completion_tokens = total_completion_tokens
                        res.resumed_session = True
                        res.session_turn = new_turn
                        return res
                except BaseException:
                    entry.worker = None
                    worker.signal_kill()
                    try:
                        await asyncio.shield(worker.close(force=True))
                    except BaseException:
                        pass
                    raise

                await worker.close(force=True)
                entry.worker = None

                # Only delete saved session & rotate to fresh Turn 1 for invalid/missing session
                # or transient pipe/5xx errors; preserve session on terminal errors (auth/quota/timeout/context-limit).
                can_rotate = _is_session_invalid_error(res.error_message) or _is_retryable_agy_error(
                    res.error_message
                )
                if not can_rotate:
                    logger.warning(
                        "agy_cli resume failed for %s (reused_live=%s): %s; preserving saved session",
                        module_id,
                        reused_live,
                        res.error_message,
                    )
                    res.llm_ms = total_llm_ms
                    res.prompt_tokens = total_prompt_tokens
                    res.cached_tokens = total_cached_tokens
                    res.completion_tokens = total_completion_tokens
                    return res

                logger.warning(
                    "agy_cli resume failed for %s (reused_live=%s): %s; rotating to fresh session",
                    module_id,
                    reused_live,
                    res.error_message,
                )
                store.delete(skey)
            else:
                if warm_worker is not None:
                    await warm_worker.close()
                    entry.worker = None

            # Fresh Turn 1 with full 4-layer prompt (auto-chunked when > 160KB to prevent agy truncation)
            turn1_messages = build_agy_turn1_messages(assembled, prompt_question)
            retries = max(0, int(config.api.max_retries))
            last_res: AgyTurnResult | None = None
            for attempt in range(retries + 1):
                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    entry.worker = None
                    return AgyTurnResult(
                        ok=False,
                        text="",
                        error_message="Workspace stopped; request aborted.",
                        llm_ms=total_llm_ms,
                        prompt_tokens=total_prompt_tokens,
                        cached_tokens=total_cached_tokens,
                        completion_tokens=total_completion_tokens,
                    )
                fresh_worker = _AgyStreamWorker(
                    agy_bin=agy_bin,
                    cwd=clean_cwd,
                    model=model_name,
                    agent=agent_name,
                    workspace_key=ws_norm,
                    data_dir=data_dir,
                    data_dir_key=dd_norm,
                    on_register=self._register_worker,
                    on_unregister=self._unregister_worker,
                )
                try:
                    res = await _send_message_sequence(
                        fresh_worker, turn1_messages, timeout_seconds=config.api.timeout_seconds
                    )
                    total_llm_ms += res.llm_ms
                    total_prompt_tokens += res.prompt_tokens
                    total_cached_tokens += res.cached_tokens
                    total_completion_tokens += res.completion_tokens
                    last_res = res

                    if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                        await fresh_worker.close(force=True)
                        entry.worker = None
                        return AgyTurnResult(
                            ok=False,
                            text="",
                            error_message="Workspace stopped during request.",
                            llm_ms=total_llm_ms,
                            prompt_tokens=total_prompt_tokens,
                            cached_tokens=total_cached_tokens,
                            completion_tokens=total_completion_tokens,
                        )
                    if res.ok:
                        fresh_worker.mutation_seq = 1
                        if res.conversation_id:
                            store.upsert(
                                AgySessionRecord(
                                    session_key=skey,
                                    workspace_path=str(workspace_root),
                                    module_id=module_id,
                                    model=model_name,
                                    agent=agent_name,
                                    conversation_id=res.conversation_id,
                                    prefix_hash=prefix_hash,
                                    layer4_hash=layer4_hash,
                                    turn_count=1,
                                    mutation_seq=1,
                                    last_used_at=time.time(),
                                )
                            )
                        if keep_warm and res.conversation_id and 1 < max_turns:
                            entry.worker = fresh_worker
                        else:
                            await fresh_worker.close()
                            entry.worker = None
                        res.llm_ms = total_llm_ms
                        res.prompt_tokens = total_prompt_tokens
                        res.cached_tokens = total_cached_tokens
                        res.completion_tokens = total_completion_tokens
                        res.resumed_session = False
                        res.session_turn = 1
                        return res
                except BaseException:
                    entry.worker = None
                    fresh_worker.signal_kill()
                    try:
                        await asyncio.shield(fresh_worker.close(force=True))
                    except BaseException:
                        pass
                    raise

                await fresh_worker.close(force=True)
                if attempt < retries and _is_retryable_agy_error(res.error_message):
                    delay = min(30.0, max(0.05, float(config.api.retry_base_seconds) * (2**attempt)))
                    await asyncio.sleep(delay)
                else:
                    break

            assert last_res is not None
            last_res.llm_ms = total_llm_ms
            last_res.prompt_tokens = total_prompt_tokens
            last_res.cached_tokens = total_cached_tokens
            last_res.completion_tokens = total_completion_tokens
            return last_res

    async def probe_module_cache(
        self,
        *,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        config: CodeScopeConfig,
        data_dir: Path,
    ) -> AgyTurnResult:
        return await self._submit(
            self._probe_module_cache_on_loop(
                workspace_root=workspace_root,
                module_id=module_id,
                assembled=assembled,
                config=config,
                data_dir=data_dir,
            )
        )

    async def _probe_module_cache_on_loop(
        self,
        *,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        config: CodeScopeConfig,
        data_dir: Path,
    ) -> AgyTurnResult:
        """Send a minimal keep-alive probe reusing the live warm worker when available, else `--conversation`."""
        agy_bin = resolve_agy_binary(config.api.agy_bin)
        if not agy_bin:
            return AgyTurnResult(ok=False, text="", error_message="Antigravity CLI (`agy`) not found.")

        try:
            agent_name = validate_agy_identifier(
                config.api.agy_agent.strip() or "codescope-expert", field_name="agy_agent", allow_empty=False
            )
            model_name = validate_agy_identifier(
                config.api.model.strip() or "gemini-helium-medium", field_name="model", allow_empty=False
            )
        except ValueError as exc:
            return AgyTurnResult(ok=False, text="", error_message=str(exc))

        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name)
        pool_key = self._make_pool_key(data_dir, skey)
        ws_norm = _norm_ws(workspace_root)
        dd_norm = _norm_ws(data_dir)
        prefix_hash = _sha256_text(assembled.prefix_1_2_3)
        clean_cwd = _ensure_clean_agy_cwd(data_dir)
        max_turns = max(1, int(config.api.agy_max_session_turns))

        async with self._acquire_entry_on_loop(pool_key) as entry:
            warm_worker = entry.worker
            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                if warm_worker is not None:
                    await warm_worker.close(force=True)
                    entry.worker = None
                return AgyTurnResult(ok=False, text="", error_message="Workspace stopped; probe aborted.")
            saved = store.get(skey)
            if saved is None or not saved.conversation_id or saved.prefix_hash != prefix_hash:
                return AgyTurnResult(
                    ok=False,
                    text="",
                    error_message="No matching warm agy conversation for keep-alive probe (baseline changed or not yet queried).",
                )
            if saved.turn_count >= max_turns:
                if warm_worker is not None:
                    await warm_worker.close()
                    entry.worker = None
                return AgyTurnResult(
                    ok=False,
                    text="",
                    error_message="Session reached max_session_turns; pending rotation.",
                )

            reused_live = (
                warm_worker is not None
                and warm_worker.alive
                and warm_worker.conversation_id == saved.conversation_id
                and warm_worker.mutation_seq == saved.mutation_seq
                and warm_worker.model == model_name
                and warm_worker.agent == agent_name
                and warm_worker.agy_bin == agy_bin
                and warm_worker.cwd == clean_cwd
            )
            if reused_live:
                assert warm_worker is not None
                probe_worker = warm_worker
            else:
                probe_worker = _AgyStreamWorker(
                    agy_bin=agy_bin,
                    cwd=clean_cwd,
                    model=model_name,
                    agent=agent_name,
                    conversation_id=saved.conversation_id,
                    mutation_seq=saved.mutation_seq,
                    workspace_key=ws_norm,
                    data_dir=data_dir,
                    data_dir_key=dd_norm,
                    on_register=self._register_worker,
                    on_unregister=self._unregister_worker,
                )

            try:
                res = await probe_worker.send_turn(
                    "Reply with OK only.",
                    timeout_seconds=min(float(config.api.timeout_seconds), 60.0),
                )
                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    await probe_worker.close(force=True)
                    entry.worker = None
                    return AgyTurnResult(
                        ok=False,
                        text="",
                        conversation_id=saved.conversation_id,
                        error_message="Workspace stopped during probe.",
                        llm_ms=res.llm_ms,
                        prompt_tokens=res.prompt_tokens,
                        cached_tokens=res.cached_tokens,
                        completion_tokens=res.completion_tokens,
                    )
                if res.ok:
                    new_seq = saved.mutation_seq + 1
                    probe_worker.mutation_seq = new_seq
                    store.upsert(
                        AgySessionRecord(
                            session_key=skey,
                            workspace_path=saved.workspace_path,
                            module_id=saved.module_id,
                            model=saved.model,
                            agent=saved.agent,
                            conversation_id=res.conversation_id or saved.conversation_id,
                            prefix_hash=saved.prefix_hash,
                            layer4_hash=saved.layer4_hash,
                            turn_count=saved.turn_count,
                            mutation_seq=new_seq,
                            last_used_at=time.time(),
                        )
                    )
                    res.resumed_session = True
                    res.session_turn = saved.turn_count
                elif reused_live:
                    await probe_worker.close(force=True)
                    entry.worker = None
                return res
            except BaseException:
                if reused_live:
                    entry.worker = None
                probe_worker.signal_kill()
                try:
                    await asyncio.shield(probe_worker.close(force=True))
                except BaseException:
                    pass
                raise
            finally:
                if not reused_live and (probe_worker.proc is not None or probe_worker._stderr_task is not None):
                    await probe_worker.close()


_DEFAULT_POOL = AgyWorkerPool()
atexit.register(_DEFAULT_POOL.kill_all_sync)


def get_default_agy_pool() -> AgyWorkerPool:
    return _DEFAULT_POOL


async def run_agy_oneshot_async(
    prompt: str,
    config: CodeScopeConfig,
    *,
    data_dir: str | Path | None = None,
    timeout_seconds: float | None = None,
) -> AgyTurnResult:
    """Run a single isolated ephemeral turn via agy stream-json (for ping or short summaries)."""
    agy_bin = resolve_agy_binary(config.api.agy_bin)
    if not agy_bin:
        return AgyTurnResult(
            ok=False,
            text="",
            error_message="Antigravity CLI (`agy`) not found or rejected by safety validation. Install `agy` or check `api.agy_bin`.",
        )
    try:
        model_name = validate_agy_identifier(
            config.api.model.strip() or "gemini-helium-medium", field_name="model", allow_empty=False
        )
        agent_name = validate_agy_identifier(
            config.api.agy_agent.strip() or "codescope-expert", field_name="agy_agent", allow_empty=False
        )
    except ValueError as exc:
        return AgyTurnResult(ok=False, text="", error_message=str(exc))

    resolved_dir = get_data_dir(data_dir)
    clean_cwd = _ensure_clean_agy_cwd(resolved_dir)
    worker = _AgyStreamWorker(
        agy_bin=agy_bin,
        cwd=clean_cwd,
        model=model_name,
        agent=agent_name,
    )
    completed_cleanly = False
    try:
        res = await worker.send_turn(
            prompt,
            timeout_seconds=timeout_seconds if timeout_seconds is not None else min(float(config.api.timeout_seconds), 45.0),
        )
        completed_cleanly = True
        return res
    except asyncio.CancelledError:
        worker.signal_kill()
        try:
            await asyncio.shield(worker.close(force=True))
        except BaseException:
            pass
        raise
    finally:
        if completed_cleanly:
            await worker.close(force=False)
        else:
            try:
                await asyncio.shield(worker.close(force=True))
            except BaseException:
                pass


def parse_agy_models_output(raw_stdout: str) -> list[dict[str, Any]]:
    """Parse `agy models` stdout lines into dashboard-compatible model descriptor dicts."""
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_line in (raw_stdout or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("fetching ") or line.lower().startswith("available "):
            continue
        m = _MODEL_LINE_RE.match(line)
        if not m:
            continue
        slug = m.group(1).strip()
        display_name = m.group(2).strip()
        if not slug or slug in seen or slug.lower() in {"model", "slug", "id"}:
            continue
        seen.add(slug)
        ctx_len = 512_000 if slug.lower().startswith(_GEMINI_512K_PREFIXES) else 0
        models.append(
            {
                "id": slug,
                "name": display_name,
                "status": "active",
                "context_length": ctx_len,
                "max_output_tokens": 0,
                "owned_by": "antigravity",
            }
        )
    return models


async def list_agy_models_async(config: CodeScopeConfig) -> dict[str, Any]:
    """Query `agy models` to list built-in models available to the signed-in Antigravity account."""
    agy_bin = resolve_agy_binary(config.api.agy_bin)
    if not agy_bin:
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": 0.0,
            "models": [],
            "error": "未检测到合法的 Antigravity CLI (`agy`)，请先安装或填写本地 `agy`/`agy.exe` 路径。",
        }

    start = time.perf_counter()
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *_build_agy_exec_prefix(agy_bin),
            "models",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=_creationflags(),
        )
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=min(float(config.api.timeout_seconds), 30.0)
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        stdout_text = stdout_b.decode("utf-8", errors="replace")
        stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            return {
                "ok": False,
                "status_code": proc.returncode or 1,
                "latency_ms": latency_ms,
                "models": [],
                "error": stderr_text or stdout_text[:300] or f"agy models exited with code {proc.returncode}",
            }
        models = parse_agy_models_output(stdout_text)
        return {
            "ok": True,
            "status_code": 200,
            "latency_ms": latency_ms,
            "models": models,
            "error": "",
        }
    except asyncio.CancelledError:
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except BaseException:
                pass
        raise
    except asyncio.TimeoutError:
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except BaseException:
                pass
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": latency_ms,
            "models": [],
            "error": "agy models timed out.",
        }
    except Exception as exc:
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except BaseException:
                pass
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": latency_ms,
            "models": [],
            "error": str(exc),
        }
