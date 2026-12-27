"""Antigravity CLI (`agy`) pure-context backend supporting ACP Anchor+Fork and stream-json session modes."""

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
from codescope.acp_client import (
    _AGY_CHUNK_TARGET_BYTES,
    _AGY_MAX_USER_MESSAGE_BYTES,
    AcpError,
    AcpForkCleaner,
    AcpRpcError,
    AcpTransportError,
    AcpUnsupportedError,
    _AgyAcpClient,
    build_acp_anchor_messages,
    build_acp_fork_messages,
    extract_acp_usage,
    split_utf8_chunks,
)
from codescope.config import (
    CodeScopeConfig,
    validate_agy_bin_path,
    validate_agy_identifier,
)
from codescope.prompt_builder import AssembledPrompt
from codescope.workspace_state import STATUS_RUNNING, WorkspaceStateStore, normalize_workspace_key

logger = logging.getLogger("codescope.agy_backend")

_STREAM_LINE_LIMIT = 16 * 1024 * 1024  # 16 MiB per NDJSON event line
_MODEL_LINE_RE = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9._:-]*)\s+(.+?)\s*$")
_GEMINI_512K_PREFIXES = ("gemini-4-", "gemini-helium", "gemini-pro-orchestrator")
_ALLOWED_AGY_BASENAMES: frozenset[str] = frozenset({"agy", "agy.exe"})
_FORBIDDEN_SCRIPT_EXTS: frozenset[str] = frozenset({".cmd", ".bat", ".ps1", ".vbs", ".js", ".jse", ".msc", ".hta", ".sh"})

_SESSION_INVALID_MARKERS: tuple[str, ...] = (
    "session not found",
    "unknown session",
    "invalid session",
    "session does not exist",
    "session expired",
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
    "stdin is closed",
    "stdout read error",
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
    session_mode: str = "stream_json"
    probe_skipped_reason: str = ""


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
    def make_key(
        workspace_path: str | Path,
        module_id: str,
        model: str,
        agent: str,
        *,
        mode: str = "stream_json",
    ) -> str:
        mode_clean = (mode or "stream_json").strip().lower()
        base = f"{_norm_ws(workspace_path)}::{module_id.strip()}::{model.strip()}::{agent.strip()}"
        if mode_clean == "acp_fork":
            return f"acp_fork::{base}"
        return base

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

    def delete_if_matches(self, session_key: str, conversation_id: str) -> None:
        try:
            with self._session() as conn:
                conn.execute(
                    "DELETE FROM agy_sessions WHERE session_key = ? AND conversation_id = ?",
                    (session_key, conversation_id),
                )
        except sqlite3.Error as exc:
            logger.debug("Failed to conditionally delete from agy_sessions.db: %s", exc)

    def touch_anchor(self, session_key: str, conversation_id: str, last_used_at: float) -> None:
        try:
            with self._session() as conn:
                conn.execute(
                    "UPDATE agy_sessions SET last_used_at = ? WHERE session_key = ? AND conversation_id = ?",
                    (float(last_used_at), session_key, conversation_id),
                )
        except sqlite3.Error as exc:
            logger.debug("Failed to touch anchor in agy_sessions.db: %s", exc)

    def list_workspace_conversation_ids(
        self,
        workspace_path: str | Path,
        *,
        mode: str | None = None,
    ) -> list[str]:
        """Return validated persisted conversation IDs for `workspace_path` (all modes or filtered by `mode`)."""
        ws_norm = _norm_ws(workspace_path)
        legacy_prefix = f"{ws_norm}::"
        acp_prefix = f"acp_fork::{ws_norm}::"
        mode_clean = (mode or "").strip().lower()
        try:
            with self._session() as conn:
                if mode_clean == "acp_fork":
                    rows = conn.execute(
                        "SELECT conversation_id FROM agy_sessions WHERE substr(session_key, 1, ?) = ?",
                        (len(acp_prefix), acp_prefix),
                    ).fetchall()
                elif mode_clean == "stream_json":
                    rows = conn.execute(
                        "SELECT conversation_id FROM agy_sessions WHERE substr(session_key, 1, ?) = ?",
                        (len(legacy_prefix), legacy_prefix),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT conversation_id FROM agy_sessions WHERE substr(session_key, 1, ?) = ? OR substr(session_key, 1, ?) = ?",
                        (len(legacy_prefix), legacy_prefix, len(acp_prefix), acp_prefix),
                    ).fetchall()
        except sqlite3.Error as exc:
            logger.debug("Failed to list workspace conversation IDs from agy_sessions.db: %s", exc)
            return []

        ids: list[str] = []
        seen: set[str] = set()
        for row in rows:
            raw_cid = str(row["conversation_id"] or "").strip()
            if not raw_cid or raw_cid in seen:
                continue
            try:
                cid = validate_agy_identifier(raw_cid, field_name="conversation_id", allow_empty=False)
            except ValueError:
                continue
            seen.add(cid)
            ids.append(cid)
        return ids

    def delete_workspace(self, workspace_path: str | Path) -> int:
        """Delete all persisted agy session rows (both stream_json and acp_fork) belonging to `workspace_path`."""
        ws_norm = _norm_ws(workspace_path)
        legacy_prefix = f"{ws_norm}::"
        acp_prefix = f"acp_fork::{ws_norm}::"
        try:
            with self._session() as conn:
                cur = conn.execute(
                    "DELETE FROM agy_sessions WHERE substr(session_key, 1, ?) = ? OR substr(session_key, 1, ?) = ?",
                    (len(legacy_prefix), legacy_prefix, len(acp_prefix), acp_prefix),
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


@dataclass
class _AnchorLockEntry:
    lock: asyncio.Lock
    refs: int = 0


class _WorkspaceStoppedError(RuntimeError):
    """Internal control-flow signal when a workspace transitions to stopped mid-operation."""


class AgyWorkerPool:
    """Manages workspace-scoped ACP clients and warm stream-json workers on a dedicated daemon event loop."""

    def __init__(
        self,
        *,
        reaper_interval_seconds: float = 30.0,
        active_stop_check_interval_seconds: float = 2.0,
        fork_cleanup_delay_seconds: float = 2.0,
        fork_cleanup_batch_size: int = 8,
    ) -> None:
        self._guard = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._reaper_interval = max(1.0, float(reaper_interval_seconds))
        self._active_stop_check_interval = max(0.05, float(active_stop_check_interval_seconds))
        self._idle_close_seconds: float = 2400.0
        self._reaper_wakeup: asyncio.Event | None = None
        # Lock-guarded registries of ALL spawned workers & ACP clients
        self._active_workers: set[_AgyStreamWorker] = set()
        self._active_acp_clients: set[_AgyAcpClient] = set()
        # Accessed strictly on self._loop:
        # stream_json: pool_key -> _PoolEntry
        self._entries: dict[str, _PoolEntry] = {}
        # acp_fork: (data_dir_key, workspace_key, agy_bin, agent_name) -> _AgyAcpClient
        self._acp_clients: dict[tuple[str, str, str, str], _AgyAcpClient] = {}
        # acp_fork singleflight anchor creation/validation locks: (data_dir_key::session_key) -> _AnchorLockEntry
        self._anchor_locks: dict[str, _AnchorLockEntry] = {}
        # Binaries confirmed unsupported for ACP fork (auto-fallback to stream_json without re-probing every call)
        self._acp_unsupported_bins: set[str] = set()
        self._fork_cleaner = AcpForkCleaner(
            flush_delay_seconds=fork_cleanup_delay_seconds,
            batch_size=fork_cleanup_batch_size,
            exec_prefix_fn=lambda b: _build_agy_exec_prefix(b),
        )
        self._reaper_task: asyncio.Task[None] | None = None

    def _notify_reaper_wakeup(self) -> None:
        with self._guard:
            lp = self._loop
            ev = self._reaper_wakeup
        if lp is not None and ev is not None and not lp.is_closed():
            try:
                lp.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def _register_worker(self, worker: _AgyStreamWorker) -> None:
        with self._guard:
            self._active_workers.add(worker)
        self._notify_reaper_wakeup()

    def _unregister_worker(self, worker: _AgyStreamWorker) -> None:
        with self._guard:
            self._active_workers.discard(worker)

    def _register_acp_client(self, client: _AgyAcpClient) -> None:
        with self._guard:
            self._active_acp_clients.add(client)
        self._notify_reaper_wakeup()

    def _unregister_acp_client(self, client: _AgyAcpClient) -> None:
        with self._guard:
            self._active_acp_clients.discard(client)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._guard:
            if self._loop is not None and not self._loop.is_closed() and self._thread is not None and self._thread.is_alive():
                return self._loop
            ready = threading.Event()
            created: list[asyncio.AbstractEventLoop] = []

            def _runner() -> None:
                lp = asyncio.new_event_loop()
                asyncio.set_event_loop(lp)
                wakeup = asyncio.Event()
                self._reaper_wakeup = wakeup
                created.append(lp)
                self._reaper_task = lp.create_task(self._reaper_loop(wakeup))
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

    @staticmethod
    def _runtime_db_fingerprint(data_dir: Path) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        def _stat_pair(path: Path) -> tuple[int, int] | None:
            try:
                st = path.stat()
                return (st.st_mtime_ns, st.st_size)
            except OSError:
                return None

        return (
            _stat_pair(data_dir / "workspace_runtime.db"),
            _stat_pair(data_dir / "workspace_runtime.db-wal"),
        )

    def _has_active_subprocesses_on_loop(self) -> bool:
        if any(e.worker is not None for e in self._entries.values()):
            return True
        if self._acp_clients:
            return True
        with self._guard:
            return bool(self._active_workers) or bool(self._active_acp_clients)

    def _collect_active_data_dirs_on_loop(self) -> dict[str, Path]:
        dirs: dict[str, Path] = {}
        for entry in self._entries.values():
            w = entry.worker
            if w is not None and w.data_dir is not None:
                dirs[w.data_dir_key] = w.data_dir
        for client in self._acp_clients.values():
            if client.data_dir is not None:
                dirs[client.data_dir_key] = client.data_dir
        with self._guard:
            for w in self._active_workers:
                if w.data_dir is not None:
                    dirs[w.data_dir_key] = w.data_dir
            for c in self._active_acp_clients:
                if c.data_dir is not None:
                    dirs[c.data_dir_key] = c.data_dir
        return dirs

    async def _reaper_loop(self, wakeup: asyncio.Event | None = None) -> None:
        if wakeup is None:
            wakeup = asyncio.Event()
            with self._guard:
                self._reaper_wakeup = wakeup
        last_full_reap = time.monotonic()
        last_fingerprints: dict[str, tuple[tuple[int, int] | None, tuple[int, int] | None]] = {}

        while True:
            if not self._has_active_subprocesses_on_loop():
                last_fingerprints.clear()
                wakeup.clear()
                if self._has_active_subprocesses_on_loop():
                    continue
                try:
                    await asyncio.wait_for(wakeup.wait(), timeout=self._reaper_interval)
                    continue
                except asyncio.TimeoutError:
                    pass
                try:
                    await self._reap_idle_on_loop(self._idle_close_seconds)
                    last_full_reap = time.monotonic()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("agy_cli idle reaper error: %s", exc)
                continue

            sleep_sec = min(self._reaper_interval, self._active_stop_check_interval)
            await asyncio.sleep(sleep_sec)

            now = time.monotonic()
            active_dirs = self._collect_active_data_dirs_on_loop()
            current_fingerprints = {
                dd_key: self._runtime_db_fingerprint(dd_path)
                for dd_key, dd_path in active_dirs.items()
            }
            db_changed = any(
                last_fingerprints.get(dd_key) != fp
                for dd_key, fp in current_fingerprints.items()
            )
            last_fingerprints = current_fingerprints

            if db_changed or (now - last_full_reap) >= self._reaper_interval:
                try:
                    await self._reap_idle_on_loop(self._idle_close_seconds)
                    last_full_reap = now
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

    @asynccontextmanager
    async def _acquire_anchor_lock_on_loop(self, lock_key: str) -> AsyncIterator[None]:
        entry = self._anchor_locks.get(lock_key)
        if entry is None:
            entry = _AnchorLockEntry(lock=asyncio.Lock(), refs=0)
            self._anchor_locks[lock_key] = entry
        entry.refs += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            entry.refs -= 1
            if (
                entry.refs == 0
                and not entry.lock.locked()
                and self._anchor_locks.get(lock_key) is entry
            ):
                self._anchor_locks.pop(lock_key, None)

    def _enqueue_cleanup_on_loop(
        self,
        agy_bin: str,
        session_ids: list[str],
        *,
        cwd: Path | None = None,
    ) -> int:
        if not session_ids or not agy_bin:
            return 0
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._loop
        return self._fork_cleaner.enqueue(agy_bin, session_ids, cwd=cwd, loop=loop)

    def enqueue_cleanup(
        self,
        agy_bin: str,
        session_ids: list[str],
        *,
        data_dir: Path | None = None,
    ) -> int:
        """Thread-safe submission of ephemeral fork or retired anchor IDs to the async batch cleaner."""
        if not session_ids or not agy_bin:
            return 0
        clean_cwd = _ensure_clean_agy_cwd(data_dir) if data_dir is not None else None
        pool_loop = self._ensure_loop()
        return self._fork_cleaner.enqueue(agy_bin, session_ids, cwd=clean_cwd, loop=pool_loop)

    async def flush_fork_cleaner(self, *, timeout_seconds: float = 15.0) -> int:
        """Immediately flush any queued ACP fork/anchor session cleanups."""
        with self._guard:
            has_loop = self._loop is not None and not self._loop.is_closed()
        if has_loop:
            return int(await self._submit(self._fork_cleaner.flush(timeout_seconds=timeout_seconds)))
        return await self._fork_cleaner.flush(timeout_seconds=timeout_seconds)

    async def _reap_idle_on_loop(self, idle_seconds: float) -> int:
        now = time.monotonic()
        running_cache: dict[str, set[str] | None] = {}
        to_close: list[Any] = []

        def _is_ws_inactive(data_dir: Path | None, data_dir_key: str, workspace_key: str) -> bool:
            if data_dir is None:
                return False
            if data_dir_key not in running_cache:
                running_cache[data_dir_key] = WorkspaceStateStore.list_status_keys_if_exists(
                    data_dir, STATUS_RUNNING
                )
            running_keys = running_cache[data_dir_key]
            return running_keys is not None and workspace_key not in running_keys

        for key, entry in list(self._entries.items()):
            if entry.refs > 0 or entry.lock.locked():
                continue
            worker = entry.worker
            if worker is None:
                self._entries.pop(key, None)
                continue
            ws_inactive = _is_ws_inactive(worker.data_dir, worker.data_dir_key, worker.workspace_key)
            is_idle_expired = idle_seconds > 0 and (now - worker.last_used_at) >= idle_seconds
            if not worker.alive or ws_inactive or is_idle_expired:
                entry.worker = None
                self._entries.pop(key, None)
                to_close.append(worker)

        for ckey, client in list(self._acp_clients.items()):
            if client.has_in_flight:
                continue
            ws_inactive = _is_ws_inactive(client.data_dir, client.data_dir_key, client.workspace_key)
            is_idle_expired = idle_seconds > 0 and (now - client.last_used_at) >= idle_seconds
            if not client.alive or ws_inactive or is_idle_expired:
                self._acp_clients.pop(ckey, None)
                to_close.append(client)

        if to_close:
            await asyncio.gather(*(obj.close() for obj in to_close), return_exceptions=True)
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
        """Thread-safe live count of active warm workers & ACP clients belonging to `workspace_path`."""
        ws_norm = _norm_ws(workspace_path)
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        with self._guard:
            stream_count = sum(
                1
                for w in self._active_workers
                if w.alive
                and w.workspace_key == ws_norm
                and (dd_norm is None or w.data_dir_key == dd_norm)
            )
            acp_count = sum(
                1
                for c in self._active_acp_clients
                if c.alive
                and c.workspace_key == ws_norm
                and (dd_norm is None or c.data_dir_key == dd_norm)
            )
            return stream_count + acp_count

    async def _close_workspace_workers_on_loop(self, ws_norm: str, dd_norm: str | None) -> int:
        to_close: list[Any] = []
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

        for ckey, client in list(self._acp_clients.items()):
            c_dd, c_ws, _, _ = ckey
            if c_ws == ws_norm and (dd_norm is None or c_dd == dd_norm):
                self._acp_clients.pop(ckey, None)
                to_close.append(client)

        with self._guard:
            for w in list(self._active_workers):
                if (
                    w.workspace_key == ws_norm
                    and (dd_norm is None or w.data_dir_key == dd_norm)
                    and w not in to_close
                ):
                    to_close.append(w)
            for c in list(self._active_acp_clients):
                if (
                    c.workspace_key == ws_norm
                    and (dd_norm is None or c.data_dir_key == dd_norm)
                    and c not in to_close
                ):
                    to_close.append(c)

        live_count = sum(1 for obj in to_close if obj.alive)
        if to_close:
            await asyncio.gather(*(obj.close(force=True) for obj in to_close), return_exceptions=True)
        return live_count

    async def close_workspace_workers(
        self,
        workspace_path: str | Path,
        *,
        data_dir: Path | None = None,
    ) -> int:
        """Immediately close all live warm workers & ACP clients belonging to `workspace_path`."""
        with self._guard:
            if self._loop is None or self._loop.is_closed():
                return 0
        ws_norm = _norm_ws(workspace_path)
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        return int(await self._submit(self._close_workspace_workers_on_loop(ws_norm, dd_norm)))

    async def close_all_workers(self, *, data_dir: Path | None = None) -> int:
        """Immediately close all live warm workers & ACP clients while keeping the pool loop ready."""
        with self._guard:
            if self._loop is None or self._loop.is_closed():
                return 0
        dd_norm = _norm_ws(data_dir) if data_dir is not None else None
        return int(await self._submit(self._close_all_on_loop(dd_norm=dd_norm)))

    async def _close_all_on_loop(self, *, dd_norm: str | None = None) -> int:
        to_close: list[Any] = []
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

        for ckey, client in list(self._acp_clients.items()):
            c_dd = ckey[0]
            if dd_norm is not None and c_dd != dd_norm:
                continue
            self._acp_clients.pop(ckey, None)
            to_close.append(client)

        with self._guard:
            for w in list(self._active_workers):
                if (dd_norm is None or w.data_dir_key == dd_norm) and w not in to_close:
                    to_close.append(w)
            for c in list(self._active_acp_clients):
                if (dd_norm is None or c.data_dir_key == dd_norm) and c not in to_close:
                    to_close.append(c)

        live_count = sum(1 for obj in to_close if obj.alive)
        if to_close:
            await asyncio.gather(*(obj.close(force=True) for obj in to_close), return_exceptions=True)
        if dd_norm is None:
            try:
                await self._fork_cleaner.flush(timeout_seconds=5.0)
            except Exception as exc:
                logger.debug("Best-effort fork cleaner flush on close_all failed: %s", exc)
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
            acp_clients = list(self._active_acp_clients)
            self._active_acp_clients.clear()
        for worker in workers:
            worker.kill_sync()
        for client in acp_clients:
            client.kill_sync()
        try:
            self._fork_cleaner.flush_sync(timeout_seconds=3.0)
        except Exception:
            pass
        if loop is not None and not loop.is_closed():
            def _stop_on_loop() -> None:
                self._entries.clear()
                self._acp_clients.clear()
                self._anchor_locks.clear()
                loop.stop()

            try:
                loop.call_soon_threadsafe(_stop_on_loop)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    async def _get_acp_client_on_loop(
        self,
        *,
        data_dir: Path,
        dd_norm: str,
        ws_norm: str,
        agy_bin: str,
        agent_name: str,
        clean_cwd: Path,
        timeout_seconds: float,
    ) -> _AgyAcpClient:
        client_key = (dd_norm, ws_norm, agy_bin, agent_name)
        client = self._acp_clients.get(client_key)
        if client is not None and client._closed:
            self._acp_clients.pop(client_key, None)
            client = None
        if client is None:
            client = _AgyAcpClient(
                agy_bin=agy_bin,
                cwd=clean_cwd,
                agent=agent_name,
                workspace_key=ws_norm,
                data_dir=data_dir,
                data_dir_key=dd_norm,
                exec_prefix_fn=lambda b: _build_agy_exec_prefix(b),
                on_register=self._register_acp_client,
                on_unregister=self._unregister_acp_client,
            )
            self._acp_clients[client_key] = client
        try:
            await client.ensure_initialized(timeout_seconds=min(float(timeout_seconds), 30.0))
        except BaseException:
            if self._acp_clients.get(client_key) is client:
                self._acp_clients.pop(client_key, None)
            raise
        return client

    async def _discard_acp_client_on_loop(
        self,
        client_key: tuple[str, str, str, str],
        client: _AgyAcpClient,
    ) -> None:
        if self._acp_clients.get(client_key) is client:
            self._acp_clients.pop(client_key, None)
        try:
            await client.close(force=True)
        except Exception:
            pass

    async def _ensure_anchor_on_loop(
        self,
        *,
        client: _AgyAcpClient,
        store: AgySessionStore,
        skey: str,
        lock_key: str,
        workspace_root: Path,
        module_id: str,
        model_name: str,
        agent_name: str,
        assembled: AssembledPrompt,
        prefix_hash: str,
        config: CodeScopeConfig,
        data_dir: Path,
        agy_bin: str,
        clean_cwd: Path,
        force_recreate: bool = False,
        invalid_anchor_id: str = "",
    ) -> tuple[str, bool, float, int, int, int]:
        """Singleflight anchor creation/validation carrying ONLY Layer 1-3; releases lock before forking."""
        async with self._acquire_anchor_lock_on_loop(lock_key):
            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                raise _WorkspaceStoppedError("Workspace stopped; request aborted.")

            saved = store.get(skey)
            if (
                saved is not None
                and saved.prefix_hash == prefix_hash
                and bool(saved.conversation_id)
                and not (force_recreate and saved.conversation_id == invalid_anchor_id)
            ):
                return saved.conversation_id, False, 0.0, 0, 0, 0

            old_anchor_id = saved.conversation_id if saved is not None else ""
            anchor_messages = build_acp_anchor_messages(assembled)
            anchor_id = await client.create_session(
                model_name,
                timeout_seconds=min(float(config.api.timeout_seconds), 60.0),
            )
            seed_llm_ms = 0.0
            seed_pt = 0
            seed_ct = 0
            seed_ot = 0
            seed_ok = False
            try:
                deadline = time.monotonic() + max(5.0, float(config.api.timeout_seconds))
                for idx, msg in enumerate(anchor_messages):
                    if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                        raise _WorkspaceStoppedError("Workspace stopped during anchor seeding.")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        raise AcpTransportError(
                            f"agy ACP timed out seeding anchor chunk {idx + 1}/{len(anchor_messages)} ({config.api.timeout_seconds:.0f}s budget)",
                            is_timeout=True,
                        )
                    pr = await client.prompt(anchor_id, msg, timeout_seconds=remaining)
                    seed_llm_ms += pr.llm_ms
                    seed_pt += pr.prompt_tokens
                    seed_ct += pr.cached_tokens
                    seed_ot += pr.completion_tokens

                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    raise _WorkspaceStoppedError("Workspace stopped during anchor seeding.")

                store.upsert(
                    AgySessionRecord(
                        session_key=skey,
                        workspace_path=str(workspace_root),
                        module_id=module_id,
                        model=model_name,
                        agent=agent_name,
                        conversation_id=anchor_id,
                        prefix_hash=prefix_hash,
                        layer4_hash="",
                        turn_count=0,
                        mutation_seq=(saved.mutation_seq + 1) if saved is not None else 1,
                        last_used_at=time.time(),
                    )
                )
                seed_ok = True
            finally:
                if not seed_ok:
                    try:
                        await asyncio.shield(client.close_session(anchor_id))
                    except BaseException:
                        pass
                    if config.api.agy_cleanup_forks:
                        self._enqueue_cleanup_on_loop(agy_bin, [anchor_id], cwd=clean_cwd)

            if old_anchor_id and old_anchor_id != anchor_id:
                try:
                    await asyncio.shield(client.close_session(old_anchor_id))
                except BaseException:
                    pass
                if config.api.agy_cleanup_forks:
                    self._enqueue_cleanup_on_loop(agy_bin, [old_anchor_id], cwd=clean_cwd)

            return anchor_id, True, seed_llm_ms, seed_pt, seed_ct, seed_ot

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

        if (
            config.api.agy_session_mode == "acp_fork"
            and agy_bin not in self._acp_unsupported_bins
        ):
            try:
                return await self._run_acp_fork_turn_on_loop(
                    agy_bin=agy_bin,
                    agent_name=agent_name,
                    model_name=model_name,
                    workspace_root=workspace_root,
                    module_id=module_id,
                    assembled=assembled,
                    prompt_question=prompt_question,
                    config=config,
                    data_dir=data_dir,
                )
            except AcpUnsupportedError as exc:
                logger.warning(
                    "agy_cli ACP fork unsupported for %s (%s); falling back to stream_json.",
                    agy_bin,
                    exc,
                )
                self._acp_unsupported_bins.add(agy_bin)

        return await self._run_stream_json_turn_on_loop(
            agy_bin=agy_bin,
            agent_name=agent_name,
            model_name=model_name,
            workspace_root=workspace_root,
            module_id=module_id,
            assembled=assembled,
            prompt_question=prompt_question,
            config=config,
            data_dir=data_dir,
            keep_warm=keep_warm,
        )

    async def _run_acp_fork_turn_on_loop(
        self,
        *,
        agy_bin: str,
        agent_name: str,
        model_name: str,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        prompt_question: str,
        config: CodeScopeConfig,
        data_dir: Path,
    ) -> AgyTurnResult:
        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name, mode="acp_fork")
        ws_norm = _norm_ws(workspace_root)
        dd_norm = _norm_ws(data_dir)
        lock_key = self._make_pool_key(data_dir, skey)
        client_key = (dd_norm, ws_norm, agy_bin, agent_name)
        prefix_hash = _sha256_text(assembled.prefix_1_2_3)
        clean_cwd = _ensure_clean_agy_cwd(data_dir)
        fork_messages = build_acp_fork_messages(assembled, prompt_question)

        if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
            existing_client = self._acp_clients.get(client_key)
            if existing_client is not None:
                await self._discard_acp_client_on_loop(client_key, existing_client)
            return AgyTurnResult(
                ok=False,
                text="",
                error_message="Workspace stopped; request aborted.",
                session_mode="acp_fork",
            )

        total_llm_ms = 0.0
        total_pt = 0
        total_ct = 0
        total_ot = 0
        retries = max(0, int(config.api.max_retries))
        retry_attempt = 0
        anchor_rebuilt_once = False
        invalid_anchor_id = ""
        last_anchor_id = ""

        while True:
            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                return AgyTurnResult(
                    ok=False,
                    text="",
                    conversation_id=last_anchor_id,
                    error_message="Workspace stopped; request aborted.",
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    session_mode="acp_fork",
                )

            client: _AgyAcpClient | None = None
            fork_id = ""
            anchor_id = ""
            seeded_now = False
            try:
                client = await self._get_acp_client_on_loop(
                    data_dir=data_dir,
                    dd_norm=dd_norm,
                    ws_norm=ws_norm,
                    agy_bin=agy_bin,
                    agent_name=agent_name,
                    clean_cwd=clean_cwd,
                    timeout_seconds=config.api.timeout_seconds,
                )

                anchor_id, seeded_now, seed_ms, seed_pt, seed_ct, seed_ot = await self._ensure_anchor_on_loop(
                    client=client,
                    store=store,
                    skey=skey,
                    lock_key=lock_key,
                    workspace_root=workspace_root,
                    module_id=module_id,
                    model_name=model_name,
                    agent_name=agent_name,
                    assembled=assembled,
                    prefix_hash=prefix_hash,
                    config=config,
                    data_dir=data_dir,
                    agy_bin=agy_bin,
                    clean_cwd=clean_cwd,
                    force_recreate=bool(invalid_anchor_id),
                    invalid_anchor_id=invalid_anchor_id,
                )
                last_anchor_id = anchor_id
                invalid_anchor_id = ""
                total_llm_ms += seed_ms
                total_pt += seed_pt
                total_ct += seed_ct
                total_ot += seed_ot

                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    return AgyTurnResult(
                        ok=False,
                        text="",
                        conversation_id=anchor_id,
                        error_message="Workspace stopped; request aborted.",
                        llm_ms=total_llm_ms,
                        prompt_tokens=total_pt,
                        cached_tokens=total_ct,
                        completion_tokens=total_ot,
                        session_mode="acp_fork",
                    )

                # Lock-free concurrent fork + prompt execution
                try:
                    fork_id = await client.fork_session(
                        anchor_id,
                        model_name,
                        timeout_seconds=min(float(config.api.timeout_seconds), 60.0),
                    )
                    deadline = time.monotonic() + max(5.0, float(config.api.timeout_seconds))
                    last_text = ""
                    for idx, msg in enumerate(fork_messages):
                        if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                            return AgyTurnResult(
                                ok=False,
                                text="",
                                conversation_id=anchor_id,
                                error_message="Workspace stopped during request.",
                                llm_ms=total_llm_ms,
                                prompt_tokens=total_pt,
                                cached_tokens=total_ct,
                                completion_tokens=total_ot,
                                session_mode="acp_fork",
                            )
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.5:
                            raise AcpTransportError(
                                f"agy ACP timed out during fork chunk {idx + 1}/{len(fork_messages)} ({config.api.timeout_seconds:.0f}s budget)",
                                is_timeout=True,
                            )
                        pr = await client.prompt(fork_id, msg, timeout_seconds=remaining)
                        total_llm_ms += pr.llm_ms
                        total_pt += pr.prompt_tokens
                        total_ct += pr.cached_tokens
                        total_ot += pr.completion_tokens
                        last_text = pr.text
                finally:
                    if fork_id:
                        try:
                            await asyncio.shield(client.close_session(fork_id))
                        except BaseException:
                            pass
                        if config.api.agy_cleanup_forks:
                            self._enqueue_cleanup_on_loop(agy_bin, [fork_id], cwd=clean_cwd)

                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    return AgyTurnResult(
                        ok=False,
                        text="",
                        conversation_id=anchor_id,
                        error_message="Workspace stopped during request.",
                        llm_ms=total_llm_ms,
                        prompt_tokens=total_pt,
                        cached_tokens=total_ct,
                        completion_tokens=total_ot,
                        session_mode="acp_fork",
                    )

                store.touch_anchor(skey, anchor_id, time.time())
                return AgyTurnResult(
                    ok=True,
                    text=last_text,
                    conversation_id=anchor_id,
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    resumed_session=not seeded_now,
                    session_turn=0,
                    session_mode="acp_fork",
                )
            except _WorkspaceStoppedError as exc:
                return AgyTurnResult(
                    ok=False,
                    text="",
                    conversation_id=last_anchor_id,
                    error_message=str(exc),
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    session_mode="acp_fork",
                )
            except AcpUnsupportedError:
                raise
            except AcpError as exc:
                if exc.orphan_session_id and config.api.agy_cleanup_forks:
                    self._enqueue_cleanup_on_loop(agy_bin, [exc.orphan_session_id], cwd=clean_cwd)

                if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                    return AgyTurnResult(
                        ok=False,
                        text="",
                        conversation_id=last_anchor_id,
                        error_message="Workspace stopped during request.",
                        llm_ms=total_llm_ms,
                        prompt_tokens=total_pt,
                        cached_tokens=total_ct,
                        completion_tokens=total_ot,
                        session_mode="acp_fork",
                    )

                err_msg = str(exc) or exc.__class__.__name__
                if isinstance(exc, AcpRpcError) and exc.code == -32601 and not fork_id:
                    raise AcpUnsupportedError(f"agy ACP fork method unsupported: {err_msg}") from exc

                is_anchor_missing = (
                    bool(anchor_id)
                    and not fork_id
                    and not anchor_rebuilt_once
                    and (
                        _is_session_invalid_error(err_msg)
                        or (isinstance(exc, AcpRpcError) and "not found" in err_msg.lower())
                    )
                )
                if is_anchor_missing:
                    logger.warning(
                        "agy_cli ACP anchor %s invalid for %s (%s); rebuilding anchor and retrying once.",
                        anchor_id,
                        module_id,
                        err_msg,
                    )
                    anchor_rebuilt_once = True
                    invalid_anchor_id = anchor_id
                    continue

                is_transport_broken = (
                    client is not None
                    and (
                        not client.alive
                        or (isinstance(exc, AcpTransportError) and not exc.is_timeout)
                    )
                )
                if is_transport_broken and client is not None:
                    await self._discard_acp_client_on_loop(client_key, client)

                if retry_attempt < retries and _is_retryable_agy_error(err_msg):
                    delay = min(30.0, max(0.05, float(config.api.retry_base_seconds) * (2**retry_attempt)))
                    retry_attempt += 1
                    logger.warning(
                        "agy_cli ACP transient error for %s (%s); retrying in %.2fs (attempt %d/%d)",
                        module_id,
                        err_msg,
                        delay,
                        retry_attempt,
                        retries,
                    )
                    await asyncio.sleep(delay)
                    continue

                return AgyTurnResult(
                    ok=False,
                    text="",
                    conversation_id=last_anchor_id,
                    error_message=err_msg,
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    session_mode="acp_fork",
                )

    async def _run_stream_json_turn_on_loop(
        self,
        *,
        agy_bin: str,
        agent_name: str,
        model_name: str,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        prompt_question: str,
        config: CodeScopeConfig,
        data_dir: Path,
        keep_warm: bool = True,
    ) -> AgyTurnResult:
        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name, mode="stream_json")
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
        allow_cold_init: bool = False,
    ) -> AgyTurnResult:
        return await self._submit(
            self._probe_module_cache_on_loop(
                workspace_root=workspace_root,
                module_id=module_id,
                assembled=assembled,
                config=config,
                data_dir=data_dir,
                allow_cold_init=allow_cold_init,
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
        allow_cold_init: bool = False,
    ) -> AgyTurnResult:
        """Probe or warm a module's prefix cache using ACP Anchor+Fork or stream-json."""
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

        self._idle_close_seconds = float(config.api.agy_idle_close_seconds)

        if (
            config.api.agy_session_mode == "acp_fork"
            and agy_bin not in self._acp_unsupported_bins
        ):
            try:
                return await self._probe_acp_fork_cache_on_loop(
                    agy_bin=agy_bin,
                    agent_name=agent_name,
                    model_name=model_name,
                    workspace_root=workspace_root,
                    module_id=module_id,
                    assembled=assembled,
                    config=config,
                    data_dir=data_dir,
                    allow_cold_init=allow_cold_init,
                )
            except AcpUnsupportedError as exc:
                logger.warning(
                    "agy_cli ACP fork unsupported for %s during probe (%s); falling back to stream_json.",
                    agy_bin,
                    exc,
                )
                self._acp_unsupported_bins.add(agy_bin)

        if allow_cold_init:
            return await self._run_stream_json_turn_on_loop(
                agy_bin=agy_bin,
                agent_name=agent_name,
                model_name=model_name,
                workspace_root=workspace_root,
                module_id=module_id,
                assembled=assembled,
                prompt_question="Reply with OK only.",
                config=config,
                data_dir=data_dir,
                keep_warm=True,
            )

        return await self._probe_stream_json_cache_on_loop(
            agy_bin=agy_bin,
            agent_name=agent_name,
            model_name=model_name,
            workspace_root=workspace_root,
            module_id=module_id,
            assembled=assembled,
            config=config,
            data_dir=data_dir,
        )

    async def _probe_acp_fork_cache_on_loop(
        self,
        *,
        agy_bin: str,
        agent_name: str,
        model_name: str,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        config: CodeScopeConfig,
        data_dir: Path,
        allow_cold_init: bool = False,
    ) -> AgyTurnResult:
        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name, mode="acp_fork")
        ws_norm = _norm_ws(workspace_root)
        dd_norm = _norm_ws(data_dir)
        lock_key = self._make_pool_key(data_dir, skey)
        client_key = (dd_norm, ws_norm, agy_bin, agent_name)
        prefix_hash = _sha256_text(assembled.prefix_1_2_3)
        clean_cwd = _ensure_clean_agy_cwd(data_dir)

        if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
            existing_client = self._acp_clients.get(client_key)
            if existing_client is not None:
                await self._discard_acp_client_on_loop(client_key, existing_client)
            return AgyTurnResult(
                ok=False,
                text="",
                error_message="Workspace stopped; probe aborted.",
                session_mode="acp_fork",
                probe_skipped_reason="workspace_stopped",
            )

        saved = store.get(skey)
        has_matching_anchor = (
            saved is not None and bool(saved.conversation_id) and saved.prefix_hash == prefix_hash
        )
        if not has_matching_anchor and not allow_cold_init:
            return AgyTurnResult(
                ok=False,
                text="",
                error_message="No matching warm agy anchor for keep-alive probe (baseline changed or not yet queried).",
                session_mode="acp_fork",
                probe_skipped_reason="no_matching_anchor",
            )

        client: _AgyAcpClient | None = None
        fork_id = ""
        anchor_id = saved.conversation_id if has_matching_anchor and saved is not None else ""
        total_llm_ms = 0.0
        total_pt = 0
        total_ct = 0
        total_ot = 0

        try:
            client = await self._get_acp_client_on_loop(
                data_dir=data_dir,
                dd_norm=dd_norm,
                ws_norm=ws_norm,
                agy_bin=agy_bin,
                agent_name=agent_name,
                clean_cwd=clean_cwd,
                timeout_seconds=min(float(config.api.timeout_seconds), 60.0),
            )

            # Explicit warmup on a cold module: seed ONLY the clean Layer 1-3 anchor (no extra fork)
            if not has_matching_anchor and allow_cold_init:
                anchor_id, seeded_now, seed_ms, seed_pt, seed_ct, seed_ot = await self._ensure_anchor_on_loop(
                    client=client,
                    store=store,
                    skey=skey,
                    lock_key=lock_key,
                    workspace_root=workspace_root,
                    module_id=module_id,
                    model_name=model_name,
                    agent_name=agent_name,
                    assembled=assembled,
                    prefix_hash=prefix_hash,
                    config=config,
                    data_dir=data_dir,
                    agy_bin=agy_bin,
                    clean_cwd=clean_cwd,
                )
                return AgyTurnResult(
                    ok=True,
                    text="READY",
                    conversation_id=anchor_id,
                    llm_ms=seed_ms,
                    prompt_tokens=seed_pt,
                    cached_tokens=seed_ct,
                    completion_tokens=seed_ot,
                    resumed_session=not seeded_now,
                    session_turn=0,
                    session_mode="acp_fork",
                )

            # Existing matching anchor: fork -> send [Layer 4 + "Reply with OK only."] -> close & clean fork
            probe_messages = build_acp_fork_messages(assembled, "Reply with OK only.")
            probe_timeout = min(float(config.api.timeout_seconds), 60.0)
            try:
                fork_id = await client.fork_session(
                    anchor_id,
                    model_name,
                    timeout_seconds=probe_timeout,
                )
                deadline = time.monotonic() + max(5.0, probe_timeout)
                last_text = ""
                for idx, msg in enumerate(probe_messages):
                    if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                        return AgyTurnResult(
                            ok=False,
                            text="",
                            conversation_id=anchor_id,
                            error_message="Workspace stopped during probe.",
                            llm_ms=total_llm_ms,
                            prompt_tokens=total_pt,
                            cached_tokens=total_ct,
                            completion_tokens=total_ot,
                            session_mode="acp_fork",
                            probe_skipped_reason="workspace_stopped",
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        raise AcpTransportError(
                            f"agy ACP probe timed out on chunk {idx + 1}/{len(probe_messages)}",
                            is_timeout=True,
                        )
                    pr = await client.prompt(fork_id, msg, timeout_seconds=remaining)
                    total_llm_ms += pr.llm_ms
                    total_pt += pr.prompt_tokens
                    total_ct += pr.cached_tokens
                    total_ot += pr.completion_tokens
                    last_text = pr.text
            finally:
                if fork_id:
                    try:
                        await asyncio.shield(client.close_session(fork_id))
                    except BaseException:
                        pass
                    if config.api.agy_cleanup_forks:
                        self._enqueue_cleanup_on_loop(agy_bin, [fork_id], cwd=clean_cwd)

            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                return AgyTurnResult(
                    ok=False,
                    text="",
                    conversation_id=anchor_id,
                    error_message="Workspace stopped during probe.",
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    session_mode="acp_fork",
                    probe_skipped_reason="workspace_stopped",
                )

            store.touch_anchor(skey, anchor_id, time.time())
            return AgyTurnResult(
                ok=True,
                text=last_text or "OK",
                conversation_id=anchor_id,
                llm_ms=total_llm_ms,
                prompt_tokens=total_pt,
                cached_tokens=total_ct,
                completion_tokens=total_ot,
                resumed_session=True,
                session_turn=0,
                session_mode="acp_fork",
            )
        except _WorkspaceStoppedError as exc:
            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id=anchor_id,
                error_message=str(exc),
                llm_ms=total_llm_ms,
                prompt_tokens=total_pt,
                cached_tokens=total_ct,
                completion_tokens=total_ot,
                session_mode="acp_fork",
                probe_skipped_reason="workspace_stopped",
            )
        except AcpUnsupportedError:
            raise
        except AcpError as exc:
            if exc.orphan_session_id and config.api.agy_cleanup_forks:
                self._enqueue_cleanup_on_loop(agy_bin, [exc.orphan_session_id], cwd=clean_cwd)

            if WorkspaceStateStore.is_stopped_if_tracked(data_dir, workspace_root):
                return AgyTurnResult(
                    ok=False,
                    text="",
                    conversation_id=anchor_id,
                    error_message="Workspace stopped during probe.",
                    llm_ms=total_llm_ms,
                    prompt_tokens=total_pt,
                    cached_tokens=total_ct,
                    completion_tokens=total_ot,
                    session_mode="acp_fork",
                    probe_skipped_reason="workspace_stopped",
                )

            err_msg = str(exc) or exc.__class__.__name__
            if isinstance(exc, AcpRpcError) and exc.code == -32601 and not fork_id:
                raise AcpUnsupportedError(f"agy ACP fork method unsupported during probe: {err_msg}") from exc

            is_anchor_missing = (
                bool(anchor_id)
                and not fork_id
                and (
                    _is_session_invalid_error(err_msg)
                    or (isinstance(exc, AcpRpcError) and "not found" in err_msg.lower())
                )
            )
            if is_anchor_missing:
                if allow_cold_init and client is not None and client.alive:
                    try:
                        new_aid, seeded_now, seed_ms, seed_pt, seed_ct, seed_ot = await self._ensure_anchor_on_loop(
                            client=client,
                            store=store,
                            skey=skey,
                            lock_key=lock_key,
                            workspace_root=workspace_root,
                            module_id=module_id,
                            model_name=model_name,
                            agent_name=agent_name,
                            assembled=assembled,
                            prefix_hash=prefix_hash,
                            config=config,
                            data_dir=data_dir,
                            agy_bin=agy_bin,
                            clean_cwd=clean_cwd,
                            force_recreate=True,
                            invalid_anchor_id=anchor_id,
                        )
                        return AgyTurnResult(
                            ok=True,
                            text="READY",
                            conversation_id=new_aid,
                            llm_ms=total_llm_ms + seed_ms,
                            prompt_tokens=total_pt + seed_pt,
                            cached_tokens=total_ct + seed_ct,
                            completion_tokens=total_ot + seed_ot,
                            resumed_session=not seeded_now,
                            session_turn=0,
                            session_mode="acp_fork",
                        )
                    except (_WorkspaceStoppedError, AcpError) as rebuild_exc:
                        err_msg = str(rebuild_exc) or rebuild_exc.__class__.__name__
                else:
                    store.delete_if_matches(skey, anchor_id)

            if client is not None and (
                not client.alive or (isinstance(exc, AcpTransportError) and not exc.is_timeout)
            ):
                await self._discard_acp_client_on_loop(client_key, client)

            return AgyTurnResult(
                ok=False,
                text="",
                conversation_id=anchor_id,
                error_message=err_msg,
                llm_ms=total_llm_ms,
                prompt_tokens=total_pt,
                cached_tokens=total_ct,
                completion_tokens=total_ot,
                session_mode="acp_fork",
            )

    async def _probe_stream_json_cache_on_loop(
        self,
        *,
        agy_bin: str,
        agent_name: str,
        model_name: str,
        workspace_root: Path,
        module_id: str,
        assembled: AssembledPrompt,
        config: CodeScopeConfig,
        data_dir: Path,
    ) -> AgyTurnResult:
        """Send a minimal keep-alive probe reusing the live warm stream-json worker when available."""
        store = AgySessionStore(data_dir=data_dir)
        skey = store.make_key(workspace_root, module_id, model_name, agent_name, mode="stream_json")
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
                return AgyTurnResult(
                    ok=False,
                    text="",
                    error_message="Workspace stopped; probe aborted.",
                    probe_skipped_reason="workspace_stopped",
                )
            saved = store.get(skey)
            if saved is None or not saved.conversation_id or saved.prefix_hash != prefix_hash:
                return AgyTurnResult(
                    ok=False,
                    text="",
                    error_message="No matching warm agy conversation for keep-alive probe (baseline changed or not yet queried).",
                    probe_skipped_reason="no_matching_session",
                )
            if saved.turn_count >= max_turns:
                if warm_worker is not None:
                    await warm_worker.close()
                    entry.worker = None
                return AgyTurnResult(
                    ok=False,
                    text="",
                    error_message="Session reached max_session_turns; pending rotation.",
                    probe_skipped_reason="session_rotation_pending",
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
                        probe_skipped_reason="workspace_stopped",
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
