"""Zero-dependency local BM25F module router with file-level incremental index synchronization."""

from __future__ import annotations

import gzip
import io
import json
import logging
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codescope import get_data_dir
from codescope.fs_atomic import atomic_write_bytes, read_bytes_with_retry, repo_file_lock
from codescope.scanner import ScannedFile, ScanResult, is_secret_file, read_sanitized_file
from codescope.sharder import ShardPlan, ShardSpec, compute_repo_hash, resolve_shard_files
from codescope.snapshot import BaselineSnapshot

logger = logging.getLogger("codescope.router")

INDEX_VERSION = 1
_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: OrderedDict[str, tuple[int, int, RepoSearchIndex]] = OrderedDict()
_INDEX_CACHE_MAX = 8
_SYNC_LOCKS_GUARD = threading.Lock()
_SYNC_LOCKS: dict[str, threading.RLock] = {}


def _get_repo_sync_lock(repo_hash: str) -> threading.RLock:
    with _SYNC_LOCKS_GUARD:
        lock = _SYNC_LOCKS.get(repo_hash)
        if lock is None:
            lock = threading.RLock()
            _SYNC_LOCKS[repo_hash] = lock
        return lock

_MAX_ANALYZE_CHARS = 200_000
_MAX_PATH_TERMS = 24
_MAX_SYMBOL_NAMES = 40
_MAX_SYMBOL_TERMS = 160
_MAX_COMMENT_TERMS = 120
_MAX_BODY_TERMS = 100

# BM25F field weights & length normalization
_W_PATH = 4.0
_W_SYMBOL = 3.5
_W_COMMENT = 2.0
_W_BODY = 1.0
_EXACT_SYMBOL_BONUS = 2.5

_B_PATH = 0.4
_B_SYMBOL = 0.5
_B_COMMENT = 0.4
_B_BODY = 0.6
_K1 = 1.5

_TEST_INTENT_ASCII: frozenset[str] = frozenset(
    {
        "test",
        "tests",
        "testing",
        "spec",
        "specs",
        "mock",
        "mocks",
        "pytest",
        "unittest",
        "jest",
        "vitest",
        "mocha",
        "e2e",
        "fixture",
        "fixtures",
    }
)
_TEST_INTENT_CJK: tuple[str, ...] = ("单测", "测试", "测试用例", "单元测试")

# Cross-language high-frequency programming stopwords
_ASCII_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "not", "in", "is", "are", "was", "were", "be", "been",
        "to", "of", "for", "on", "at", "by", "as", "it", "its", "of", "do", "does", "did",
        "if", "else", "elif", "then", "endif", "switch", "case", "default", "break", "continue",
        "for", "while", "loop", "until", "try", "catch", "except", "finally", "throw", "throws",
        "raise", "return", "yield", "await", "async", "pass", "with", "from", "import", "export",
        "require", "include", "using", "namespace", "package", "module", "crate", "extern",
        "def", "fn", "func", "function", "class", "struct", "enum", "trait", "interface", "impl",
        "type", "typedef", "record", "protocol", "extends", "implements", "super", "this", "self",
        "cls", "new", "delete", "typeof", "sizeof", "instanceof", "in", "of", "as", "is",
        "var", "let", "const", "mut", "static", "final", "readonly", "public", "private",
        "protected", "internal", "virtual", "override", "abstract", "sealed", "inline", "volatile",
        "true", "false", "null", "none", "nil", "undefined", "void", "any", "unknown", "never",
        "int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16", "uint32", "uint64",
        "usize", "isize", "float", "float32", "float64", "double", "bool", "boolean", "char",
        "byte", "bytes", "str", "string", "object", "list", "dict", "set", "tuple", "vec", "map",
        "array", "option", "result", "ok", "err", "some", "auto", "val", "fun", "pub", "ref",
        "get", "set", "add", "put", "run", "end", "out", "tmp", "val", "arg", "args", "kwargs",
        "param", "params", "item", "items", "obj", "idx", "len", "num", "cnt", "res", "ret",
        "src", "lib", "app", "pkg", "cmd", "bin", "etc", "com", "org", "io",
        "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "rs", "go", "java", "cs", "cpp", "cc",
        "hpp", "gd", "rb", "php", "kt", "swift", "md", "txt", "json", "yaml", "yml", "toml",
        "todo", "fixme", "note", "www", "utf", "encoding",
        "how", "what", "where", "when", "why", "which", "who", "can", "could", "should", "would",
        "will", "may", "might", "must", "need", "needs", "have", "has", "had", "does", "about",
        "into", "onto", "over", "under", "between", "through", "after", "before", "during",
        "redacted", "secret",
    }
)

_CJK_FUNCTION_SPLIT_RE = re.compile(
    r"[的了在是和与或及等把被将中为从到由以对给让向但而且也都就并又只还很更最已再才去来这那个各每某其之所于则吧吗呢啊哦呀]+"
)

_CJK_STOPWORDS: frozenset[str] = frozenset(
    {
        "如何", "怎么", "怎样", "什么", "哪些", "哪个", "哪里", "为什么", "是否", "能否", "可以",
        "需要", "应该", "实现", "逻辑", "代码", "文件", "模块", "相关", "处理", "支持", "使用",
        "进行", "通过", "方式", "方法", "函数", "功能", "流程", "机制", "问题", "排查", "查看",
        "检查", "分析", "定位", "找到", "寻找", "负责", "包含", "业务", "系统", "当前", "项目",
        "仓库", "目录", "主要", "核心", "具体", "以及", "或者", "如果", "时候", "地方",
    }
)

_NOISY_SYMBOL_NAMES: frozenset[str] = frozenset(
    {
        "__init__", "__new__", "__str__", "__repr__", "__eq__", "__hash__", "__len__",
        "__iter__", "__next__", "__enter__", "__exit__", "__call__", "__getitem__", "__setitem__",
        "constructor", "tostring", "equals", "hashcode", "valueof", "clone", "dispose",
        "if", "for", "while", "switch", "catch", "return", "new", "else", "try", "sizeof",
        "typeof", "match", "when", "elif", "except", "finally", "main", "setup", "teardown",
    }
)

# Identifier & text tokenization regexes
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ASCII_IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_TRAILING_DIGITS_RE = re.compile(r"^([a-z]{3,})[0-9]+$")

# Multi-language symbol extraction patterns
_PY_SYM_RE = re.compile(
    r"^[ \t]*(?:(?:async[ \t]+)?def[ \t]+([A-Za-z_]\w*)[ \t]*\(|class[ \t]+([A-Za-z_]\w*)\b)",
    re.MULTILINE,
)
_PY_CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})[ \t]*(?::[^=\n]+)?=", re.MULTILINE)

_TS_DECL_RE = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(?:default[ \t]+)?(?:declare[ \t]+)?(?:abstract[ \t]+)?"
    r"(?:(?:class|interface|type|enum)[ \t]+([A-Za-z_$][\w$]*)"
    r"|(?:async[ \t]+)?function\*?[ \t]+([A-Za-z_$][\w$]*)"
    r"|(?:const|let|var)[ \t]+([A-Za-z_$][\w$]*)[ \t]*(?::[^=\n]+)?=[ \t]*(?:async[ \t]+)?(?:\([^)\n]*\)|[A-Za-z_$][\w$]*)[ \t]*=>"
    r"|(?:const|let|var)[ \t]+([A-Za-z_$][\w$]*)[ \t]*=[ \t]*(?:async[ \t]+)?function\b)",
    re.MULTILINE,
)
_TS_METHOD_RE = re.compile(
    r"^[ \t]+(?:(?:public|private|protected|static|readonly|override|async|get|set)[ \t]+)*"
    r"([A-Za-z_$][\w$]*)[ \t]*(?:<[^>{}()\n]+>)?[ \t]*\([^;{}\n]*\)[ \t]*(?::[^{;\n]+)?\{",
    re.MULTILINE,
)

_RUST_SYM_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:unsafe[ \t]+)?(?:async[ \t]+)?(?:const[ \t]+)?"
    r"(?:extern[ \t]+\"[^\"]+\"[ \t]+)?"
    r"(?:(?:fn|struct|enum|trait|type|mod)[ \t]+([A-Za-z_]\w*)"
    r"|macro_rules![ \t]+([A-Za-z_]\w*))",
    re.MULTILINE,
)
_RUST_IMPL_RE = re.compile(
    r"^[ \t]*(?:unsafe[ \t]+)?impl(?:<[^>\n]*>)?[ \t]+(?:[A-Za-z0-9_:<>]+[ \t]+for[ \t]+)?([A-Za-z_]\w*)",
    re.MULTILINE,
)

_GO_SYM_RE = re.compile(
    r"^[ \t]*(?:func[ \t]+(?:\([^)\n]*\)[ \t]*)?([A-Za-z_]\w*)[ \t]*(?:\[[^\]\n]*\])?\("
    r"|type[ \t]+([A-Za-z_]\w*)\b)",
    re.MULTILINE,
)

_JVM_CS_TYPE_RE = re.compile(
    r"^[ \t]*(?:(?:public|private|protected|internal|static|final|abstract|sealed|partial|readonly|open|data|override|virtual|async|export)[ \t]+)*"
    r"(?:class|struct|interface|enum|record|protocol|actor|trait|object)[ \t]+([A-Za-z_]\w*)",
    re.MULTILINE,
)
_JVM_CS_METHOD_RE = re.compile(
    r"^[ \t]*(?:(?:public|private|protected|internal|static|final|abstract|virtual|override|async|synchronized|extern|unsafe|new|partial|suspend|open|mutating)[ \t]+)+"
    r"(?:(?:function|fun|func)[ \t]+([A-Za-z_]\w*)"
    r"|(?:[A-Za-z_][\w<>\[\]?., \t]{0,60})[ \t]+([A-Za-z_]\w*)[ \t]*(?:<[^>\n]+>)?[ \t]*\()",
    re.MULTILINE,
)
_KT_SWIFT_PHP_FN_RE = re.compile(
    r"^[ \t]*(?:(?:public|private|protected|internal|static|final|abstract|override|suspend|open|async|mutating)[ \t]+)*"
    r"(?:function|fun|func)[ \t]+([A-Za-z_]\w*)",
    re.MULTILINE,
)

_CPP_TYPE_RE = re.compile(
    r"^[ \t]*(?:template[ \t]*<[^>\n]*>[ \t]*)?(?:class|struct|enum(?:[ \t]+class)?|namespace|union)[ \t]+"
    r"(?:[A-Z_][A-Z0-9_]*[ \t]+)?([A-Za-z_]\w*)",
    re.MULTILINE,
)
_CPP_FUNC_RE = re.compile(
    r"^[ \t]*(?:(?:inline|static|virtual|extern|constexpr|consteval|explicit|friend|unsigned|signed|const|struct|class|typename)[ \t]+)*"
    r"[A-Za-z_][\w:~<>]*[ \t*&]+([A-Za-z_][\w:~]*)[ \t]*\([^;\n]*\)[ \t]*(?:const[ \t]*)?(?:noexcept[ \t]*)?(?:override[ \t]*)?(?:final[ \t]*)?\{",
    re.MULTILINE,
)

_GD_SYM_RE = re.compile(
    r"^[ \t]*(?:class_name[ \t]+([A-Za-z_]\w*)"
    r"|class[ \t]+([A-Za-z_]\w*)"
    r"|(?:static[ \t]+)?func[ \t]+([A-Za-z_]\w*)[ \t]*\("
    r"|signal[ \t]+([A-Za-z_]\w*)"
    r"|enum[ \t]+([A-Za-z_]\w*))",
    re.MULTILINE,
)

_RUBY_SYM_RE = re.compile(
    r"^[ \t]*(?:(?:class|module)[ \t]+([A-Za-z_][\w:]*)"
    r"|def[ \t]+(?:self\.)?([A-Za-z_]\w*[?!=]?))",
    re.MULTILINE,
)

_IDL_SYM_RE = re.compile(
    r"^[ \t]*(?:(?:message|service|rpc|enum|type|input|interface)[ \t]+([A-Za-z_]\w*)"
    r"|CREATE[ \t]+(?:OR[ \t]+REPLACE[ \t]+)?(?:TABLE|VIEW|FUNCTION|PROCEDURE|INDEX)[ \t]+(?:IF[ \t]+NOT[ \t]+EXISTS[ \t]+)?([A-Za-z_][\w.]*))",
    re.MULTILINE | re.IGNORECASE,
)

_MD_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+([^\n]+)$", re.MULTILINE)

# Comment extractors
_HASH_COMMENT_RE = re.compile(r"(?:^|[ \t])#([^\n]+)", re.MULTILINE)
_PY_DOCSTRING_RE = re.compile(r'(?:"""([\s\S]{1,1200}?)"""|\'\'\'([\s\S]{1,1200}?)\'\'\')')
_SLASH_COMMENT_RE = re.compile(r"//([^\n]+)")
_BLOCK_COMMENT_RE = re.compile(r"/\*([\s\S]{1,1200}?)\*/")

_HASH_COMMENT_EXTS = frozenset({".py", ".pyi", ".rb", ".sh", ".bash", ".zsh", ".ps1", ".yaml", ".yml", ".toml", ".gd", ".r", ".pl"})
_SLASH_COMMENT_EXTS = frozenset({
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".vue", ".svelte",
    ".rs", ".go", ".java", ".cs", ".kt", ".kts", ".swift", ".scala", ".php", ".dart",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".proto", ".groovy", ".gradle",
})
_MARKDOWN_EXTS = frozenset({".md", ".mdx", ".rst", ".txt"})


@dataclass
class FileFeatureEntry:
    rel_path: str
    mtime_ns: int
    size: int
    path_terms: list[str] = field(default_factory=list)
    symbol_terms: list[str] = field(default_factory=list)
    symbol_names: list[str] = field(default_factory=list)
    comment_terms: list[str] = field(default_factory=list)
    body_terms: list[str] = field(default_factory=list)
    term_counts: dict[str, int] = field(default_factory=dict)
    _scoring_cache: tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, str], str, int] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def scoring_view(self) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, str], str, int]:
        """Lazily cached per-field frequency maps and body length for fast hot BM25F scoring."""
        cached = self._scoring_cache
        if cached is not None:
            return cached
        path_counts = dict(Counter(self.path_terms))
        sym_counts = dict(Counter(self.symbol_terms))
        comment_counts = dict(Counter(self.comment_terms))
        exact_syms = {s.lower(): s for s in self.symbol_names}
        fname = self.rel_path.rsplit("/", 1)[-1]
        dot = fname.rfind(".")
        stem_low = (fname[:dot] if dot > 0 else fname).lower()
        dl_body = sum(self.term_counts.get(t, 1) for t in self.body_terms)
        cached = (path_counts, sym_counts, comment_counts, exact_syms, stem_low, dl_body)
        self._scoring_cache = cached
        return cached

    def all_unique_terms(self) -> set[str]:
        terms: set[str] = set(self.path_terms)
        terms.update(self.symbol_terms)
        terms.update(self.comment_terms)
        terms.update(self.body_terms)
        return terms

    def to_dict(self) -> dict[str, Any]:
        # Omit body counts == 1 on disk to keep compressed index compact; reconstructed on load.
        compact_counts = {k: v for k, v in self.term_counts.items() if v > 1}
        return {
            "p": self.rel_path,
            "m": self.mtime_ns,
            "s": self.size,
            "pt": self.path_terms,
            "st": self.symbol_terms,
            "sn": self.symbol_names,
            "ct": self.comment_terms,
            "bt": self.body_terms,
            "tc": compact_counts,
        }

    @classmethod
    def from_dict(cls, rel_path: str, data: dict[str, Any]) -> FileFeatureEntry:
        body_terms = [str(t) for t in (data.get("bt") or data.get("body_terms") or [])]
        raw_tc = data.get("tc") or data.get("term_counts") or {}
        term_counts: dict[str, int] = {t: 1 for t in body_terms}
        if isinstance(raw_tc, dict):
            for k, v in raw_tc.items():
                try:
                    term_counts[str(k)] = max(1, int(v))
                except (TypeError, ValueError):
                    continue
        return cls(
            rel_path=str(data.get("p") or data.get("rel_path") or rel_path),
            mtime_ns=int(data.get("m") if "m" in data else data.get("mtime_ns", 0)),
            size=int(data.get("s") if "s" in data else data.get("size", 0)),
            path_terms=[str(t) for t in (data.get("pt") or data.get("path_terms") or [])],
            symbol_terms=[str(t) for t in (data.get("st") or data.get("symbol_terms") or [])],
            symbol_names=[str(t) for t in (data.get("sn") or data.get("symbol_names") or [])],
            comment_terms=[str(t) for t in (data.get("ct") or data.get("comment_terms") or [])],
            body_terms=body_terms,
            term_counts=term_counts,
        )


@dataclass
class RepoSearchIndex:
    workspace_path: str
    repo_hash: str
    updated_at: str
    files: dict[str, FileFeatureEntry] = field(default_factory=dict)
    version: int = INDEX_VERSION
    _inverted: dict[str, set[str]] | None = field(default=None, init=False, repr=False, compare=False)
    _len_totals: list[int] | None = field(default=None, init=False, repr=False, compare=False)
    _mem_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def _ensure_memory_structures(self) -> None:
        if self._inverted is not None and self._len_totals is not None:
            return
        with self._mem_lock:
            if self._inverted is not None and self._len_totals is not None:
                return
            inv: dict[str, set[str]] = {}
            totals = [0, 0, 0, 0]  # path, symbol, comment, body
            for rel, entry in self.files.items():
                totals[0] += len(entry.path_terms)
                totals[1] += len(entry.symbol_terms)
                totals[2] += len(entry.comment_terms)
                totals[3] += sum(entry.term_counts.get(t, 1) for t in entry.body_terms)
                for term in entry.all_unique_terms():
                    bucket = inv.get(term)
                    if bucket is None:
                        inv[term] = {rel}
                    else:
                        bucket.add(rel)
            self._len_totals = totals
            self._inverted = inv

    def _remove_from_memory(self, rel: str, old_entry: FileFeatureEntry) -> None:
        if self._inverted is None or self._len_totals is None:
            return
        self._len_totals[0] -= len(old_entry.path_terms)
        self._len_totals[1] -= len(old_entry.symbol_terms)
        self._len_totals[2] -= len(old_entry.comment_terms)
        self._len_totals[3] -= sum(old_entry.term_counts.get(t, 1) for t in old_entry.body_terms)
        for term in old_entry.all_unique_terms():
            bucket = self._inverted.get(term)
            if bucket is not None:
                bucket.discard(rel)
                if not bucket:
                    del self._inverted[term]

    def _add_to_memory(self, rel: str, entry: FileFeatureEntry) -> None:
        if self._inverted is None or self._len_totals is None:
            return
        self._len_totals[0] += len(entry.path_terms)
        self._len_totals[1] += len(entry.symbol_terms)
        self._len_totals[2] += len(entry.comment_terms)
        self._len_totals[3] += sum(entry.term_counts.get(t, 1) for t in entry.body_terms)
        for term in entry.all_unique_terms():
            bucket = self._inverted.get(term)
            if bucket is None:
                self._inverted[term] = {rel}
            else:
                bucket.add(rel)

    def put_entry(self, entry: FileFeatureEntry) -> None:
        with self._mem_lock:
            old = self.files.get(entry.rel_path)
            if old is not None:
                self._remove_from_memory(entry.rel_path, old)
            self.files[entry.rel_path] = entry
            self._add_to_memory(entry.rel_path, entry)

    def remove_entry(self, rel_path: str) -> None:
        with self._mem_lock:
            old = self.files.pop(rel_path, None)
            if old is not None:
                self._remove_from_memory(rel_path, old)

    def avg_field_lengths(self) -> tuple[float, float, float, float]:
        self._ensure_memory_structures()
        assert self._len_totals is not None
        n = max(1, len(self.files))
        return (
            max(1.0, self._len_totals[0] / n),
            max(1.0, self._len_totals[1] / n),
            max(1.0, self._len_totals[2] / n),
            max(1.0, self._len_totals[3] / n),
        )

    def postings_for(self, term: str) -> set[str]:
        self._ensure_memory_structures()
        assert self._inverted is not None
        return self._inverted.get(term, set())

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "workspace_path": self.workspace_path,
            "repo_hash": self.repo_hash,
            "updated_at": self.updated_at,
            "files": {rel: entry.to_dict() for rel, entry in sorted(self.files.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepoSearchIndex:
        raw_files = data.get("files") or {}
        files: dict[str, FileFeatureEntry] = {}
        if isinstance(raw_files, dict):
            for rel, item in raw_files.items():
                if isinstance(item, dict):
                    files[str(rel)] = FileFeatureEntry.from_dict(str(rel), item)
        return cls(
            version=int(data.get("version", INDEX_VERSION)),
            workspace_path=str(data.get("workspace_path", "")),
            repo_hash=str(data.get("repo_hash", "")),
            updated_at=str(data.get("updated_at", "")),
            files=files,
        )


@dataclass
class IndexSyncStats:
    total_files: int = 0
    reused: int = 0
    updated: int = 0
    removed: int = 0
    from_snapshot: int = 0
    from_disk: int = 0
    saved: bool = False
    elapsed_ms: float = 0.0


@dataclass
class FileMatch:
    rel_path: str
    score: float
    matched_terms: list[str] = field(default_factory=list)
    matched_symbols: list[str] = field(default_factory=list)
    module_id: str = ""


@dataclass
class ModuleRouteCandidate:
    module_id: str
    name: str
    score: float
    confidence: str
    is_test: bool
    summary: str
    dirs: list[str]
    matched_terms: list[str] = field(default_factory=list)
    top_files: list[FileMatch] = field(default_factory=list)
    file_count: int = 0
    total_tokens: int = 0


@dataclass
class RouteResult:
    query: str
    query_terms: list[str]
    candidates: list[ModuleRouteCandidate]
    low_confidence: bool
    low_confidence_reason: str
    include_tests: bool
    skipped_test_modules: int
    total_modules: int
    indexed_files: int
    sync_stats: IndexSyncStats | None = None
    route_ms: float = 0.0


def get_router_index_path(workspace_path: str | Path, data_dir: str | Path | None = None) -> Path:
    repo_hash = compute_repo_hash(workspace_path)
    return get_data_dir(data_dir) / "state" / repo_hash / "module_index.json.gz"


def clear_index_cache() -> None:
    """Clear the process-local LRU index cache (useful in tests)."""
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE.clear()


def split_identifier(identifier: str, *, include_whole: bool = True, filter_stopwords: bool = True) -> list[str]:
    """Split camelCase / PascalCase / ACRONYMWord / snake_case / kebab-case identifiers into lowercase sub-terms."""
    raw = identifier.strip()
    if not raw:
        return []

    tokens: list[str] = []
    lower_whole = raw.lower()
    if include_whole and 2 <= len(lower_whole) <= 64 and not lower_whole.isdigit():
        if not filter_stopwords or lower_whole not in _ASCII_STOPWORDS:
            tokens.append(lower_whole)

    for chunk in re.split(r"[^A-Za-z0-9]+", raw):
        if not chunk:
            continue
        expanded = _CAMEL_ACRONYM_RE.sub(r"\1 \2", chunk)
        expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", expanded)
        for piece in expanded.split():
            low = piece.lower()
            if len(low) < 2 or low.isdigit():
                continue
            if not filter_stopwords or low not in _ASCII_STOPWORDS:
                tokens.append(low)
            m_num = _TRAILING_DIGITS_RE.match(low)
            if m_num:
                stem = m_num.group(1)
                if not filter_stopwords or stem not in _ASCII_STOPWORDS:
                    tokens.append(stem)

    # Deduplicate while preserving order
    return list(dict.fromkeys(tokens))


def extract_cjk_terms(text: str, *, filter_stopwords: bool = True) -> list[str]:
    """Extract CJK phrases and 2-grams for zero-dependency Chinese/mixed-language matching."""
    terms: list[str] = []
    for run in _CJK_SEQ_RE.findall(text):
        for seg in _CJK_FUNCTION_SPLIT_RE.split(run):
            n = len(seg)
            if n < 2:
                continue
            if n <= 4:
                if not filter_stopwords or seg not in _CJK_STOPWORDS:
                    terms.append(seg)
            if n >= 3:
                for i in range(n - 1):
                    bg = seg[i : i + 2]
                    if not filter_stopwords or bg not in _CJK_STOPWORDS:
                        terms.append(bg)
    return terms


def tokenize_text(text: str, *, filter_stopwords: bool = True, include_whole_ident: bool = True) -> list[str]:
    """Mixed Chinese + English code tokenizer supporting camelCase, snake_case, and CJK 2-grams."""
    if not text:
        return []
    out: list[str] = []
    for ident in _ASCII_IDENT_RE.findall(text):
        out.extend(split_identifier(ident, include_whole=include_whole_ident, filter_stopwords=filter_stopwords))
    out.extend(extract_cjk_terms(text, filter_stopwords=filter_stopwords))
    return out


def query_has_test_intent(query: str) -> bool:
    """Detect whether the user query explicitly asks about tests/mocks/specs."""
    if not query:
        return False
    for kw in _TEST_INTENT_CJK:
        if kw in query:
            return True
    for ident in _ASCII_IDENT_RE.findall(query):
        parts = split_identifier(ident, include_whole=True, filter_stopwords=False)
        if any(p in _TEST_INTENT_ASCII for p in parts):
            return True
    return False


@dataclass(frozen=True)
class _QueryTerm:
    term: str
    weight: float
    group_id: int
    is_exact_ident: bool = False


def parse_query_terms(query: str) -> list[_QueryTerm]:
    """Parse a natural-language / code-identifier query into weighted terms grouped by source concept."""
    if not query or not query.strip():
        return []

    parsed: dict[str, _QueryTerm] = {}
    group_id = 0

    def _add(term: str, weight: float, gid: int, is_exact: bool = False) -> None:
        prev = parsed.get(term)
        if prev is None or weight > prev.weight or (is_exact and not prev.is_exact_ident):
            parsed[term] = _QueryTerm(
                term=term,
                weight=max(weight, prev.weight) if prev else weight,
                group_id=prev.group_id if prev else gid,
                is_exact_ident=is_exact or (prev.is_exact_ident if prev else False),
            )

    for ident in _ASCII_IDENT_RE.findall(query):
        raw_low = ident.lower()
        parts = split_identifier(ident, include_whole=True, filter_stopwords=True)
        if not parts:
            continue
        gid = group_id
        group_id += 1
        is_compound = ("_" in ident) or any(ch.isupper() for ch in ident[1:])
        for p in parts:
            is_exact = (p == raw_low) and (is_compound or len(p) >= 3)
            w = 1.15 if (p == raw_low and is_compound) else 1.0
            _add(p, w, gid, is_exact=is_exact)

    for run in _CJK_SEQ_RE.findall(query):
        for seg in _CJK_FUNCTION_SPLIT_RE.split(run):
            n = len(seg)
            if n < 2:
                continue
            if seg in _CJK_STOPWORDS:
                continue
            gid = group_id
            group_id += 1
            if n <= 4:
                _add(seg, 1.0, gid, is_exact=False)
            if n >= 3:
                for i in range(n - 1):
                    bg = seg[i : i + 2]
                    if bg not in _CJK_STOPWORDS:
                        # Slightly down-weight sliding bigrams so a long Chinese phrase doesn't drown ASCII identifiers
                        _add(bg, 0.7 if n <= 4 else 0.85, gid, is_exact=False)

    # Fallback if everything was filtered as stopword (e.g. query like "get set")
    if not parsed:
        for ident in _ASCII_IDENT_RE.findall(query):
            for p in split_identifier(ident, include_whole=True, filter_stopwords=False):
                _add(p, 0.5, group_id, is_exact=False)
                group_id += 1

    return list(parsed.values())


def extract_symbols(text: str, ext: str) -> list[str]:
    """Regex-based multi-language symbol extractor (zero external parser dependencies)."""
    if not text:
        return []
    sample = text[:_MAX_ANALYZE_CHARS]
    low_ext = ext.lower()
    found: list[str] = []
    seen_lower: set[str] = set()

    def _record(name: str | None) -> None:
        if not name:
            return
        cleaned = name.strip()
        if "::" in cleaned:
            cleaned = cleaned.rsplit("::", 1)[-1]
        if "." in cleaned:
            cleaned = cleaned.rsplit(".", 1)[-1]
        low = cleaned.lower()
        if len(cleaned) < 2 or low in _NOISY_SYMBOL_NAMES or low in seen_lower:
            return
        seen_lower.add(low)
        found.append(cleaned)

    def _collect_regex(pattern: re.Pattern[str]) -> None:
        for m in pattern.finditer(sample):
            for grp in m.groups():
                if grp:
                    _record(grp)
                    break
            if len(found) >= _MAX_SYMBOL_NAMES:
                return

    if low_ext in {".py", ".pyi"}:
        _collect_regex(_PY_SYM_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_PY_CONST_RE)
    elif low_ext in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".vue", ".svelte"}:
        _collect_regex(_TS_DECL_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_TS_METHOD_RE)
    elif low_ext == ".rs":
        _collect_regex(_RUST_SYM_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_RUST_IMPL_RE)
    elif low_ext == ".go":
        _collect_regex(_GO_SYM_RE)
    elif low_ext in {".java", ".cs", ".kt", ".kts", ".swift", ".scala", ".php", ".dart"}:
        _collect_regex(_JVM_CS_TYPE_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_KT_SWIFT_PHP_FN_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_JVM_CS_METHOD_RE)
    elif low_ext in {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}:
        _collect_regex(_CPP_TYPE_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_CPP_FUNC_RE)
    elif low_ext == ".gd":
        _collect_regex(_GD_SYM_RE)
    elif low_ext == ".rb":
        _collect_regex(_RUBY_SYM_RE)
    elif low_ext in {".proto", ".graphql", ".gql", ".sql"}:
        _collect_regex(_IDL_SYM_RE)
    elif low_ext in _MARKDOWN_EXTS:
        # Capture code-like identifiers mentioned in headings
        for m in _MD_HEADING_RE.finditer(sample):
            heading = m.group(1).rstrip(" \t\r#").strip()
            for ident in _ASCII_IDENT_RE.findall(heading):
                if "_" in ident or any(ch.isupper() for ch in ident[1:]):
                    _record(ident)
                    if len(found) >= _MAX_SYMBOL_NAMES:
                        break
            if len(found) >= _MAX_SYMBOL_NAMES:
                break
    else:
        # Generic fallback for other languages (Lua, Elixir, Zig, etc.)
        _collect_regex(_PY_SYM_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_TS_DECL_RE)
        if len(found) < _MAX_SYMBOL_NAMES:
            _collect_regex(_RUST_SYM_RE)

    return found[:_MAX_SYMBOL_NAMES]


def _extract_comment_text(text: str, ext: str) -> str:
    sample = text[:_MAX_ANALYZE_CHARS]
    low_ext = ext.lower()
    parts: list[str] = []

    if low_ext in _MARKDOWN_EXTS:
        for m in _MD_HEADING_RE.finditer(sample):
            heading = m.group(1).rstrip(" \t\r#").strip()
            if heading:
                parts.append(heading)
        return "\n".join(parts)

    if low_ext in _HASH_COMMENT_EXTS:
        for m in _HASH_COMMENT_RE.finditer(sample):
            parts.append(m.group(1))
        if low_ext in {".py", ".pyi"}:
            for m in _PY_DOCSTRING_RE.finditer(sample):
                parts.append(m.group(1) or m.group(2) or "")
    elif low_ext in _SLASH_COMMENT_EXTS:
        for m in _SLASH_COMMENT_RE.finditer(sample):
            parts.append(m.group(1))
        for m in _BLOCK_COMMENT_RE.finditer(sample):
            parts.append(m.group(1))
    else:
        # Fallback: check both comment styles
        for m in _HASH_COMMENT_RE.finditer(sample):
            parts.append(m.group(1))
        for m in _SLASH_COMMENT_RE.finditer(sample):
            parts.append(m.group(1))

    return "\n".join(parts)


def extract_file_features(rel_path: str, mtime_ns: int, size: int, content: str) -> FileFeatureEntry:
    """Extract 4-field lexical & symbol features from a single sanitized file."""
    posix = rel_path.replace("\\", "/")
    path_obj = Path(posix)
    ext = path_obj.suffix.lower()

    # 1. Path & filename terms (keep directory hierarchy + stem + sub-words)
    path_terms: list[str] = []
    parts = posix.split("/")
    for seg in parts[:-1]:
        path_terms.extend(tokenize_text(seg, filter_stopwords=True, include_whole_ident=True))
    stem = path_obj.stem
    if stem:
        # Keep stem whole (even if short) plus sub-words
        path_terms.extend(tokenize_text(stem, filter_stopwords=True, include_whole_ident=True))
    path_terms = path_terms[:_MAX_PATH_TERMS]

    # 2. Multi-language symbol names & split symbol terms
    symbol_names = extract_symbols(content, ext)
    symbol_terms: list[str] = []
    for sym in symbol_names:
        symbol_terms.extend(split_identifier(sym, include_whole=True, filter_stopwords=True))
        if len(symbol_terms) >= _MAX_SYMBOL_TERMS:
            symbol_terms = symbol_terms[:_MAX_SYMBOL_TERMS]
            break

    # 3. Comments, docstrings & Markdown headings
    comment_raw = _extract_comment_text(content, ext)
    comment_tokens = tokenize_text(comment_raw, filter_stopwords=True, include_whole_ident=False)
    # Keep up to 2 occurrences per term to stay compact while preserving emphasis
    c_seen: dict[str, int] = {}
    comment_terms: list[str] = []
    for tok in comment_tokens:
        cnt = c_seen.get(tok, 0)
        if cnt < 2:
            c_seen[tok] = cnt + 1
            comment_terms.append(tok)
            if len(comment_terms) >= _MAX_COMMENT_TERMS:
                break

    # 4. High-signal body terms (top-N discriminative tokens + counts)
    sample = content[:_MAX_ANALYZE_CHARS]
    body_counter: Counter[str] = Counter()
    for ident in _ASCII_IDENT_RE.findall(sample):
        # Avoid indexing huge hex/base64 blobs
        if len(ident) > 64:
            continue
        for tok in split_identifier(ident, include_whole=False, filter_stopwords=True):
            body_counter[tok] += 1
        low_full = ident.lower()
        if ("_" in ident or any(c.isupper() for c in ident[1:])) and 3 <= len(low_full) <= 48 and low_full not in _ASCII_STOPWORDS:
            body_counter[low_full] += 1
    for cjk_tok in extract_cjk_terms(sample, filter_stopwords=True):
        body_counter[cjk_tok] += 1

    # Rank body terms favoring informative tokens (freq * gentle length/CJK preference)
    ranked_body = sorted(
        body_counter.items(),
        key=lambda kv: (-kv[1] * (1.2 if (len(kv[0]) >= 4 or ord(kv[0][0]) > 127) else 0.9), kv[0]),
    )[:_MAX_BODY_TERMS]
    body_terms = [t for t, _ in ranked_body]
    term_counts = {t: min(c, 50) for t, c in ranked_body}

    return FileFeatureEntry(
        rel_path=posix,
        mtime_ns=mtime_ns,
        size=size,
        path_terms=path_terms,
        symbol_terms=symbol_terms,
        symbol_names=symbol_names,
        comment_terms=comment_terms,
        body_terms=body_terms,
        term_counts=term_counts,
    )


def save_repo_index(index: RepoSearchIndex, data_dir: str | Path | None = None) -> Path:
    path = get_router_index_path(index.workspace_path, data_dir=data_dir)
    lock_path = path.parent / ".state.lock"
    encoded = json.dumps(index.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(encoded)
    payload = buf.getvalue()

    with repo_file_lock(lock_path):
        atomic_write_bytes(path, payload, lock_path=lock_path)
        try:
            st = path.stat()
            key = str(path)
            with _INDEX_CACHE_LOCK:
                _INDEX_CACHE[key] = (st.st_mtime_ns, st.st_size, index)
                _INDEX_CACHE.move_to_end(key)
                while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
                    _INDEX_CACHE.popitem(last=False)
        except OSError:
            pass
    return path


def load_repo_index(workspace_path: str | Path, data_dir: str | Path | None = None) -> RepoSearchIndex | None:
    path = get_router_index_path(workspace_path, data_dir=data_dir)
    if not path.is_file():
        return None
    try:
        st = path.stat()
    except OSError:
        return None

    key = str(path)
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            _INDEX_CACHE.move_to_end(key)
            return cached[2]

    lock_path = path.parent / ".state.lock"
    try:
        with repo_file_lock(lock_path):
            raw_bytes = read_bytes_with_retry(path, lock_path=lock_path)
            st = path.stat()
        data = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
        if not isinstance(data, dict) or int(data.get("version", 0)) != INDEX_VERSION:
            return None
        idx = RepoSearchIndex.from_dict(data)
    except Exception as exc:
        logger.debug("Failed to load router index %s: %s", path, exc)
        return None

    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[key] = (st.st_mtime_ns, st.st_size, idx)
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
            _INDEX_CACHE.popitem(last=False)
    return idx


def sync_repo_index(
    workspace_path: str | Path,
    scan: ScanResult,
    *,
    data_dir: str | Path | None = None,
    snapshot: BaselineSnapshot | None = None,
    force_rebuild: bool = False,
) -> tuple[RepoSearchIndex, IndexSyncStats]:
    """Incrementally reconcile file-level search index against live ScanResult (add/modify/delete/move/ignore)."""
    t0 = time.perf_counter()
    ws_root = Path(workspace_path).expanduser().resolve()
    repo_hash = compute_repo_hash(ws_root)
    idx_path = get_router_index_path(ws_root, data_dir=data_dir)

    live_by_rel: dict[str, ScannedFile] = {
        sf.rel_path: sf for sf in scan.files if not is_secret_file(sf.rel_path)
    }

    with _get_repo_sync_lock(repo_hash):
        base_index: RepoSearchIndex | None = None
        if not force_rebuild:
            base_index = load_repo_index(ws_root, data_dir=data_dir)

        base_files = base_index.files if base_index is not None else {}
        stats = IndexSyncStats(total_files=len(live_by_rel))

        # 1. Identify deleted or newly ignored files without mutating cached base_index
        stale_paths = [rel for rel in base_files if rel not in live_by_rel]
        stats.removed = len(stale_paths)

        # 2. Reuse unchanged entries; extract only added / modified / moved files
        updated_entries: dict[str, FileFeatureEntry] = {}
        snap_files = snapshot.files if snapshot is not None else {}
        for rel, sf in live_by_rel.items():
            existing = base_files.get(rel)
            if existing is not None and existing.mtime_ns == sf.mtime_ns and existing.size == sf.size:
                stats.reused += 1
                continue

            snap_entry = snap_files.get(rel)
            if snap_entry is not None and snap_entry.mtime_ns == sf.mtime_ns and snap_entry.size == sf.size:
                content = snap_entry.content
                stats.from_snapshot += 1
            else:
                try:
                    content = read_sanitized_file(sf.abs_path)
                except OSError:
                    continue
                stats.from_disk += 1

            updated_entries[rel] = extract_file_features(rel, sf.mtime_ns, sf.size, content)
            stats.updated += 1

        dirty = (
            force_rebuild
            or base_index is None
            or (not idx_path.is_file())
            or bool(stale_paths)
            or bool(updated_entries)
        )

        if not dirty and base_index is not None:
            stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return base_index, stats

        # Copy-on-write: build a fresh immutable-to-readers RepoSearchIndex before publishing
        new_files = dict(base_files)
        for rel in stale_paths:
            new_files.pop(rel, None)
        new_files.update(updated_entries)

        new_index = RepoSearchIndex(
            workspace_path=str(ws_root),
            repo_hash=repo_hash,
            updated_at=datetime.now(timezone.utc).isoformat(),
            files=new_files,
        )
        new_index._ensure_memory_structures()
        save_repo_index(new_index, data_dir=data_dir)
        stats.saved = True
        stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return new_index, stats


def _compute_idf(n_docs: int, df: int) -> float:
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def rank_files(
    index: RepoSearchIndex,
    query: str,
    *,
    allowed_paths: set[str] | None = None,
    top_n: int | None = None,
) -> tuple[list[FileMatch], list[_QueryTerm], float]:
    """Score indexed files with 4-field BM25F. Returns (matches, parsed_query_terms, max_possible_idf)."""
    q_terms = parse_query_terms(query)
    n_docs = len(index.files)
    if not q_terms or n_docs == 0:
        return [], q_terms, 1.0

    avg_path, avg_sym, avg_comment, avg_body = index.avg_field_lengths()
    max_idf = _compute_idf(n_docs, 1)

    # Collect candidate files from inverted index postings
    candidate_paths: set[str] = set()
    term_idf: dict[str, float] = {}
    for qt in q_terms:
        postings = index.postings_for(qt.term)
        if not postings:
            continue
        term_idf[qt.term] = _compute_idf(n_docs, len(postings))
        if allowed_paths is not None:
            candidate_paths.update(postings & allowed_paths)
        else:
            candidate_paths.update(postings)

    if not candidate_paths:
        return [], q_terms, max_idf

    matches: list[FileMatch] = []
    for rel in candidate_paths:
        entry = index.files.get(rel)
        if entry is None:
            continue

        path_counts, sym_counts, comment_counts, exact_syms, stem_low, dl_body = entry.scoring_view()

        dl_path = len(entry.path_terms)
        dl_sym = len(entry.symbol_terms)
        dl_comment = len(entry.comment_terms)

        norm_path = 1.0 - _B_PATH + _B_PATH * (dl_path / avg_path)
        norm_sym = 1.0 - _B_SYMBOL + _B_SYMBOL * (dl_sym / avg_sym)
        norm_comment = 1.0 - _B_COMMENT + _B_COMMENT * (dl_comment / avg_comment)
        norm_body = 1.0 - _B_BODY + _B_BODY * (dl_body / avg_body)

        score = 0.0
        matched_terms: list[str] = []
        matched_groups: set[int] = set()
        matched_symbol_hits: list[str] = []

        for qt in q_terms:
            idf = term_idf.get(qt.term)
            if idf is None:
                continue

            tf_p = path_counts.get(qt.term, 0)
            tf_s = sym_counts.get(qt.term, 0)
            tf_c = comment_counts.get(qt.term, 0)
            tf_b = entry.term_counts.get(qt.term, 0) if qt.term in entry.term_counts else 0

            if not (tf_p or tf_s or tf_c or tf_b):
                continue

            pseudo_tf = 0.0
            if tf_p:
                pseudo_tf += _W_PATH * (tf_p / norm_path)
            if tf_s:
                pseudo_tf += _W_SYMBOL * (tf_s / norm_sym)
            if tf_c:
                pseudo_tf += _W_COMMENT * (tf_c / norm_comment)
            if tf_b:
                pseudo_tf += _W_BODY * (tf_b / norm_body)

            if qt.term in exact_syms:
                pseudo_tf += _EXACT_SYMBOL_BONUS
                matched_symbol_hits.append(exact_syms[qt.term])
            elif qt.is_exact_ident and qt.term == stem_low:
                pseudo_tf += _EXACT_SYMBOL_BONUS * 0.8

            bm25 = idf * (pseudo_tf * (_K1 + 1.0)) / (pseudo_tf + _K1)
            score += qt.weight * bm25
            matched_terms.append(qt.term)
            matched_groups.add(qt.group_id)

        if score <= 0.0:
            continue

        # Multi-concept co-occurrence boost: files matching more distinct query concepts win decisively
        if len(matched_groups) > 1:
            boost = min(1.6, 1.0 + 0.15 * (len(matched_groups) - 1))
            score *= boost

        # Pick relevant symbol anchors for display (exact/partial matched symbols first, fallback to top symbols)
        display_symbols: list[str] = list(dict.fromkeys(matched_symbol_hits))
        if len(display_symbols) < 3 and entry.symbol_names:
            matched_term_set = set(matched_terms)
            for sym in entry.symbol_names:
                if sym in display_symbols:
                    continue
                sym_parts = split_identifier(sym, include_whole=True, filter_stopwords=True)
                if any(p in matched_term_set for p in sym_parts):
                    display_symbols.append(sym)
                    if len(display_symbols) >= 3:
                        break
        if not display_symbols and entry.symbol_names:
            display_symbols = entry.symbol_names[:2]

        matches.append(
            FileMatch(
                rel_path=rel,
                score=score,
                matched_terms=list(dict.fromkeys(matched_terms)),
                matched_symbols=display_symbols[:3],
            )
        )

    matches.sort(key=lambda m: (-m.score, m.rel_path))
    if top_n is not None and top_n > 0:
        matches = matches[:top_n]
    return matches, q_terms, max_idf


def _compute_shard_meta_bonus(
    shard: ShardSpec,
    q_terms: list[_QueryTerm],
    index: RepoSearchIndex,
    max_idf: float,
) -> tuple[float, list[str], set[int]]:
    """Score live shard metadata (module_id, dirs, real-time summary) against query terms."""
    id_dir_tokens = set(
        tokenize_text(
            f"{shard.module_id} {shard.name} {' '.join(shard.dirs)}",
            filter_stopwords=True,
            include_whole_ident=True,
        )
    )
    summary_tokens = set(tokenize_text(shard.summary or "", filter_stopwords=True, include_whole_ident=True))

    n_docs = max(1, len(index.files))
    id_bonus = 0.0
    summary_bonus = 0.0
    hits: list[str] = []
    hit_groups: set[int] = set()
    id_groups_scored: set[int] = set()
    sum_groups_scored: set[int] = set()

    for qt in q_terms:
        postings = index.postings_for(qt.term)
        idf = _compute_idf(n_docs, len(postings)) if postings else max_idf
        idf_norm = min(1.0, idf / max(1.0, max_idf))
        scaled_idf = max(0.35, idf_norm) * max(1.0, max_idf * 0.5)

        if qt.term in id_dir_tokens:
            hits.append(qt.term)
            hit_groups.add(qt.group_id)
            if qt.group_id not in id_groups_scored:
                id_groups_scored.add(qt.group_id)
                id_bonus += 1.2 * qt.weight * scaled_idf
        if qt.term in summary_tokens:
            hits.append(qt.term)
            hit_groups.add(qt.group_id)
            if qt.group_id not in sum_groups_scored:
                sum_groups_scored.add(qt.group_id)
                summary_bonus += 1.5 * qt.weight * scaled_idf

    total_bonus = min(id_bonus, 4.0 * max(1.0, max_idf * 0.4)) + min(summary_bonus, 5.0 * max(1.0, max_idf * 0.4))
    return total_bonus, list(dict.fromkeys(hits)), hit_groups


def route_workspace_modules(
    plan: ShardPlan,
    scan: ScanResult,
    index: RepoSearchIndex,
    query: str,
    *,
    top_k: int = 5,
    include_tests: bool | None = None,
    sync_stats: IndexSyncStats | None = None,
) -> RouteResult:
    """Rank module experts using file-level BM25F + top-files module aggregation."""
    t0 = time.perf_counter()
    top_k = max(1, min(int(top_k), 25))
    effective_include_tests = query_has_test_intent(query) if include_tests is None else bool(include_tests)

    shard_file_map = resolve_shard_files(plan, scan)
    skipped_test_modules = 0
    eligible_shards: list[ShardSpec] = []
    for shard in plan.shards:
        if shard.is_test and not effective_include_tests:
            skipped_test_modules += 1
            continue
        eligible_shards.append(shard)

    # Edge case: repository only has test shards
    if not eligible_shards and plan.shards:
        eligible_shards = list(plan.shards)
        skipped_test_modules = 0

    path_to_module: dict[str, str] = {}
    allowed_paths: set[str] = set()
    shard_stats: dict[str, tuple[int, int]] = {}
    for shard in eligible_shards:
        files = shard_file_map.get(shard.module_id, [])
        shard_stats[shard.module_id] = (len(files), sum(f.tokens for f in files))
        for sf in files:
            path_to_module[sf.rel_path] = shard.module_id
            allowed_paths.add(sf.rel_path)

    file_matches, q_terms, max_idf = rank_files(index, query, allowed_paths=allowed_paths)
    by_module: dict[str, list[FileMatch]] = {s.module_id: [] for s in eligible_shards}
    for fm in file_matches:
        mod_id = path_to_module.get(fm.rel_path)
        if mod_id is not None:
            fm.module_id = mod_id
            by_module[mod_id].append(fm)

    n_docs = max(1, len(index.files))
    total_distinct_groups = len({qt.group_id for qt in q_terms})
    term_to_group = {qt.term: qt.group_id for qt in q_terms}

    scored_rows: list[tuple[float, ShardSpec, list[FileMatch], list[str], set[int], float]] = []
    for shard in eligible_shards:
        mod_files = by_module.get(shard.module_id, [])
        # Top-files ("尖子生") aggregation: f1 + 0.5*f2 + 0.25*f3 + 0.1*sum(f4..f6)
        file_agg = 0.0
        if len(mod_files) >= 1:
            file_agg += mod_files[0].score
        if len(mod_files) >= 2:
            file_agg += 0.5 * mod_files[1].score
        if len(mod_files) >= 3:
            file_agg += 0.25 * mod_files[2].score
        if len(mod_files) >= 4:
            file_agg += 0.1 * sum(m.score for m in mod_files[3:6])

        meta_bonus, meta_terms, meta_groups = _compute_shard_meta_bonus(shard, q_terms, index, max_idf)
        total_score = file_agg + meta_bonus
        if total_score <= 0.0:
            continue

        merged_terms: list[str] = []
        matched_groups: set[int] = set(meta_groups)
        for fm in mod_files[:6]:
            for t in fm.matched_terms:
                merged_terms.append(t)
                gid = term_to_group.get(t)
                if gid is not None:
                    matched_groups.add(gid)
        merged_terms.extend(meta_terms)
        unique_terms = list(dict.fromkeys(merged_terms))

        best_file_score = mod_files[0].score if mod_files else 0.0
        scored_rows.append((total_score, shard, mod_files, unique_terms, matched_groups, best_file_score))

    scored_rows.sort(key=lambda row: (-row[0], row[1].module_id))
    top_rows = scored_rows[:top_k]

    # Weak-match / low-confidence protection
    low_confidence = False
    low_confidence_reason = ""
    if not top_rows:
        low_confidence = True
        low_confidence_reason = "未在已索引模块中匹配到任何查询词"
    else:
        top_score, _, _, top_terms, top_groups, top_best_file = top_rows[0]
        norm_top = top_score / max(1.0, max_idf)
        max_hit_idf_ratio = max(
            (
                (_compute_idf(n_docs, len(index.postings_for(t))) / max(1.0, max_idf))
                if index.postings_for(t)
                else 0.8
                for t in top_terms
            ),
            default=0.0,
        )
        if norm_top < 0.45:
            low_confidence = True
            low_confidence_reason = f"最高分过低（仅零星命中高频通用词，归一化分 {norm_top:.2f}）"
        elif (
            total_distinct_groups >= 2
            and len(top_groups) <= 1
            and max_hit_idf_ratio < 0.45
            and (top_best_file / max(1.0, max_idf)) < 0.75
        ):
            low_confidence = True
            low_confidence_reason = f"仅命中 1/{total_distinct_groups} 个查询概念且词项区分度较低"

    top_ref_score = top_rows[0][0] if top_rows else 1.0
    candidates: list[ModuleRouteCandidate] = []
    for total_score, shard, mod_files, unique_terms, _, _ in top_rows:
        rel_ratio = total_score / max(1e-9, top_ref_score)
        if low_confidence:
            conf = "低"
        elif rel_ratio >= 0.65:
            conf = "高"
        elif rel_ratio >= 0.30:
            conf = "中"
        else:
            conf = "低"
        fc, tok = shard_stats.get(shard.module_id, (shard.baseline_file_count, shard.baseline_tokens))
        candidates.append(
            ModuleRouteCandidate(
                module_id=shard.module_id,
                name=shard.name,
                score=round(total_score, 3),
                confidence=conf,
                is_test=shard.is_test,
                summary=shard.summary,
                dirs=list(shard.dirs),
                matched_terms=unique_terms[:10],
                top_files=mod_files[:3],
                file_count=fc,
                total_tokens=tok,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RouteResult(
        query=query,
        query_terms=[qt.term for qt in q_terms],
        candidates=candidates,
        low_confidence=low_confidence,
        low_confidence_reason=low_confidence_reason,
        include_tests=effective_include_tests,
        skipped_test_modules=skipped_test_modules,
        total_modules=len(plan.shards),
        indexed_files=len(index.files),
        sync_stats=sync_stats,
        route_ms=elapsed_ms,
    )
