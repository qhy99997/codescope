"""Fast offline CJK + code-calibrated token estimator with (size, mtime_ns) caching."""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path

_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]+")
_PUNCT_RE = re.compile(r"[{}()\[\].,;:+\-*/=<>!&|^~@#?\\`\"']+")
_MAX_CACHE_ENTRIES = 50_000


def estimate_tokens(text: str) -> int:
    """Estimate token count for mixed CJK and source code without external tokenizers."""
    if not text:
        return 0
    total_len = len(text)
    without_cjk = _CJK_RE.sub("", text)
    cjk_chars = total_len - len(without_cjk)
    without_punct = _PUNCT_RE.sub("", without_cjk)
    punct_chars = len(without_cjk) - len(without_punct)
    other_chars = len(without_punct)

    # Calibration:
    # - CJK characters average ~1.35 tokens in BPE vocabularies (OpenAI/DeepSeek).
    # - Code punctuation/operators frequently split into dedicated tokens (~0.65/char).
    # - Identifiers/words/whitespace average ~3.8 chars per token.
    estimated = cjk_chars * 1.35 + punct_chars * 0.65 + other_chars / 3.8
    return max(1, math.ceil(estimated))


class TokenEstimator:
    """Thread-safe file token estimator cached by (path, size, mtime_ns)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int, int], int] = {}

    def estimate_text(self, text: str) -> int:
        return estimate_tokens(text)

    def estimate_file(
        self,
        path: Path,
        *,
        size: int | None = None,
        mtime_ns: int | None = None,
        content: str | None = None,
    ) -> int:
        resolved = str(path)
        if size is None or mtime_ns is None:
            stat = path.stat()
            size = stat.st_size
            mtime_ns = stat.st_mtime_ns

        key = (resolved, size, mtime_ns)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        if content is None:
            content = path.read_text(encoding="utf-8", errors="replace")
        tokens = estimate_tokens(content)

        with self._lock:
            if len(self._cache) >= _MAX_CACHE_ENTRIES:
                self._cache.clear()
            self._cache[key] = tokens
        return tokens

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


DEFAULT_ESTIMATOR = TokenEstimator()
