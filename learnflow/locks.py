"""会话级并发锁：进程内线程锁 + 跨进程操作系统文件锁（仅使用标准库）。"""
from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_guard = threading.Lock()
_thread_locks: dict[tuple[str, str], threading.Lock] = {}


def _get_thread_lock(db_path: Path, session_id: str) -> threading.Lock:
    key = (str(db_path.resolve()), session_id)
    with _guard:
        lock = _thread_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _thread_locks[key] = lock
        return lock


def _lock_file_path(db_path: Path, session_id: str) -> Path:
    resolved = db_path.resolve()
    lock_dir = resolved.parent / f".{resolved.name}.locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return lock_dir / f"{digest}.lock"


def _acquire_file_lock(fd: int) -> None:
    if sys.platform == "win32":
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.005)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX)


def _release_file_lock(fd: int) -> None:
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def session_lock(db_path: Path, session_id: str) -> Iterator[None]:
    """对指定 (db_path, session_id) 获取跨线程且跨进程的排他锁。

    不同 session_id 对应不同的内存锁和不同的锁文件，因此完全并行、互不阻塞。
    """
    tlock = _get_thread_lock(db_path, session_id)
    with tlock:
        lock_file = _lock_file_path(db_path, session_id)
        fd = os.open(lock_file, os.O_CREAT | os.O_RDWR)
        locked = False
        try:
            _acquire_file_lock(fd)
            locked = True
            yield
        finally:
            try:
                if locked:
                    _release_file_lock(fd)
            finally:
                os.close(fd)
