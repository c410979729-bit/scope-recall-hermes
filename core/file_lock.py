"""Portable advisory file locking shared by persistent plugin resources."""

from __future__ import annotations

import errno
import math
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .retained_artifacts import extended_path

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, tuple[threading.RLock, int]] = {}
_THREAD_STATE = threading.local()


def _busy_lock_error(exc: BaseException) -> bool:
    code = getattr(exc, "errno", None)
    winerror = getattr(exc, "winerror", None)
    return code in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK} or winerror in {33, 36}


def _wait_for_busy_lock(exc: OSError, deadline: float | None, *, retry_unbounded: bool = False) -> None:
    """After a lock attempt that failed: raise again unless the lock is only busy and time is left, else pause."""
    if not _busy_lock_error(exc):
        raise exc
    if deadline is None:
        if not retry_unbounded:
            raise exc
        time.sleep(0.01)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("advisory file lock timeout") from exc
    time.sleep(min(0.01, remaining))


def _acquire_path_lock(key: str) -> threading.RLock:
    with _PATH_LOCKS_GUARD:
        entry = _PATH_LOCKS.get(key)
        thread_lock, refs = (threading.RLock(), 1) if entry is None else (entry[0], entry[1] + 1)
        _PATH_LOCKS[key] = (thread_lock, refs)
        return thread_lock


def _release_path_lock(key: str, thread_lock: threading.RLock) -> None:
    with _PATH_LOCKS_GUARD:
        current = _PATH_LOCKS.get(key)
        if current is not None and current[0] is thread_lock:
            if current[1] <= 1:
                _PATH_LOCKS.pop(key, None)
            else:
                _PATH_LOCKS[key] = (thread_lock, current[1] - 1)


def _acquire_os_lock(handle, deadline: float | None) -> bool:
    """Acquire the platform advisory file lock and return True when using POSIX flock."""
    posix_locking = getattr(_fcntl, "flock", None) if _fcntl is not None else None
    lock_ex = getattr(_fcntl, "LOCK_EX", None) if _fcntl is not None else None
    lock_nb = int(getattr(_fcntl, "LOCK_NB", 0)) if _fcntl is not None else 0
    if callable(posix_locking) and lock_ex is not None:
        flags = int(lock_ex) | (lock_nb if deadline is not None else 0)
        while True:
            try:
                posix_locking(handle.fileno(), flags)
                return True
            except OSError as exc:
                _wait_for_busy_lock(exc, deadline)
    windows_locking = getattr(_msvcrt, "locking", None) if _msvcrt is not None else None
    if callable(windows_locking):
        # Always poll with LK_NBLCK on Windows: msvcrt.LK_LOCK stops after ~10s with EDEADLK instead of waiting.
        while True:
            try:
                handle.seek(0, 2)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                windows_locking(handle.fileno(), int(getattr(_msvcrt, "LK_NBLCK")), 1)
                return False
            except OSError as exc:
                _wait_for_busy_lock(exc, deadline, retry_unbounded=True)
    return False


def _release_os_lock(handle, using_posix_lock: bool) -> None:
    posix_locking = getattr(_fcntl, "flock", None) if _fcntl is not None else None
    lock_un = getattr(_fcntl, "LOCK_UN", None) if _fcntl is not None else None
    if using_posix_lock and lock_un is not None and callable(posix_locking):
        posix_locking(handle.fileno(), int(lock_un))
        return
    windows_locking = getattr(_msvcrt, "locking", None) if _msvcrt is not None else None
    if callable(windows_locking):
        handle.seek(0)
        windows_locking(handle.fileno(), int(getattr(_msvcrt, "LK_UNLCK")), 1)


@contextmanager
def advisory_file_lock(lock_path: Path, *, timeout_seconds: float | None = None) -> Iterator[None]:
    """Serialize one physical resource with an optional cumulative deadline."""
    if timeout_seconds is not None and (
        type(timeout_seconds) not in (int, float) or not math.isfinite(float(timeout_seconds)) or timeout_seconds < 0
    ):
        raise ValueError("timeout_seconds must be non-negative and finite")
    deadline = None if timeout_seconds is None else time.monotonic() + float(timeout_seconds)
    resolved_path = Path(lock_path).expanduser().resolve(strict=False)
    key = os.path.normcase(str(resolved_path))
    thread_lock = _acquire_path_lock(key)
    acquired = False
    try:
        acquired = (
            thread_lock.acquire()
            if deadline is None
            else thread_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
        )
        if not acquired:
            raise TimeoutError("advisory file lock timeout")
        depths = getattr(_THREAD_STATE, "depths", None)
        if depths is None:
            depths = {}
            _THREAD_STATE.depths = depths
        current_depth = int(depths.get(key, 0))
        if current_depth:
            depths[key] = current_depth + 1
            try:
                yield
            finally:
                depths[key] -= 1
            return
        io_path = (
            extended_path(resolved_path) if os.name == "nt" and len(os.fspath(resolved_path)) >= 240 else resolved_path
        )
        io_path.parent.mkdir(parents=True, exist_ok=True)
        with io_path.open("a+b") as handle:
            using_posix_lock = _acquire_os_lock(handle, deadline)
            depths[key] = 1
            try:
                yield
            finally:
                depths.pop(key, None)
                _release_os_lock(handle, using_posix_lock)
    finally:
        if acquired:
            thread_lock.release()
        _release_path_lock(key, thread_lock)


__all__ = ["advisory_file_lock"]
