"""Process-safe atomic file I/O and cross-platform repository state locking (stdlib only)."""

from __future__ import annotations

import contextlib
import errno
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_LOCK_MAP_GUARD = threading.Lock()
_LOCK_MAP: dict[str, threading.RLock] = {}
_THREAD_LOCAL = threading.local()


def _normalize_lock_key(lock_path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(lock_path)))


def _get_thread_lock(lock_path: Path) -> tuple[str, threading.RLock]:
    key = _normalize_lock_key(lock_path)
    with _LOCK_MAP_GUARD:
        lock = _LOCK_MAP.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCK_MAP[key] = lock
        return key, lock


def _get_reentry_depths() -> dict[str, int]:
    depths: dict[str, int] | None = getattr(_THREAD_LOCAL, "lock_depths", None)
    if depths is None:
        depths = {}
        _THREAD_LOCAL.lock_depths = depths
    return depths


def _open_lock_fd(lock_path: Path, *, deadline: float) -> int:
    delay = 0.005
    while True:
        try:
            return os.open(os.fspath(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out opening lock file {lock_path}") from exc
            time.sleep(delay)
            delay = min(0.05, delay * 1.5)


def _acquire_os_lock(fd: int, lock_path: Path, *, deadline: float) -> None:
    delay = 0.005
    if os.name == "nt":
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring file lock {lock_path}") from exc
                time.sleep(delay)
                delay = min(0.05, delay * 1.5)
    else:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring file lock {lock_path}") from exc
                time.sleep(delay)
                delay = min(0.05, delay * 1.5)


def _release_os_lock(fd: int) -> None:
    try:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextlib.contextmanager
def repo_file_lock(lock_path: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Acquire an in-process RLock + cross-process OS lock on ``lock_path``.

    Re-entrant within the same thread: nested calls on the same normalized lock
    path reuse the already-held OS lock without deadlocking on Windows.
    """
    resolved = Path(lock_path)
    key, thread_lock = _get_thread_lock(resolved)
    with thread_lock:
        depths = _get_reentry_depths()
        depth = depths.get(key, 0)
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return

        resolved.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.05, float(timeout))
        fd = _open_lock_fd(resolved, deadline=deadline)
        locked = False
        try:
            _acquire_os_lock(fd, resolved, deadline=deadline)
            locked = True
            if os.fstat(fd).st_size == 0:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, b"\x00")
                os.lseek(fd, 0, os.SEEK_SET)
            depths[key] = 1
            yield
        finally:
            if locked:
                depths.pop(key, None)
                _release_os_lock(fd)
            try:
                os.close(fd)
            except OSError:
                pass


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    lock_path: Path | None = None,
    retries: int = 8,
) -> None:
    """Atomically write ``data`` to ``path`` via sibling temp file + ``os.replace`` with retry."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ctx = repo_file_lock(lock_path) if lock_path is not None else contextlib.nullcontext()
    attempts = max(1, int(retries))

    with ctx:
        prefix = f".{target.name[:32]}."
        fd, tmp_name = tempfile.mkstemp(dir=os.fspath(target.parent), prefix=prefix, suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
            for attempt in range(attempts):
                try:
                    os.replace(tmp_path, target)
                    break
                except PermissionError:
                    if attempt + 1 >= attempts:
                        raise
                    time.sleep(min(0.25, 0.005 * (2**attempt)))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    lock_path: Path | None = None,
    retries: int = 8,
) -> None:
    """Atomically write UTF-8 (or custom-encoded) text to ``path``."""
    atomic_write_bytes(
        path,
        text.encode(encoding),
        lock_path=lock_path,
        retries=retries,
    )


def read_bytes_with_retry(
    path: Path,
    *,
    lock_path: Path | None = None,
    retries: int = 6,
) -> bytes:
    """Read raw bytes from ``path``, retrying transient Windows ``PermissionError``."""
    target = Path(path)
    ctx = repo_file_lock(lock_path) if lock_path is not None else contextlib.nullcontext()
    attempts = max(1, int(retries))

    with ctx:
        for attempt in range(attempts):
            try:
                return target.read_bytes()
            except FileNotFoundError:
                raise
            except PermissionError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(min(0.2, 0.005 * (2**attempt)))
    raise PermissionError(f"Failed to read {target} after {attempts} attempts")


def read_text_with_retry(
    path: Path,
    *,
    encoding: str = "utf-8",
    lock_path: Path | None = None,
    retries: int = 6,
) -> str:
    """Read decoded text from ``path``, retrying transient Windows ``PermissionError``."""
    return read_bytes_with_retry(path, lock_path=lock_path, retries=retries).decode(encoding)
