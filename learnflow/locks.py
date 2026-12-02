"""会话级并发锁：进程内线程锁 + 跨进程操作系统文件锁（零第三方依赖）。

设计目标：
1. 同一会话（同 db_path + 同 session_id）在多线程和多进程并发访问时严格串行；
2. 不同会话对应不同的线程锁对象和不同的锁文件，完全并行、互不等待；
3. 不将耗时 3–10 秒的 LLM 调用包在 SQLite 写事务中，避免阻塞其他会话的数据库读写。

为什么需要“两层锁”叠加？
- 仅文件锁不够：同一进程内多线程共用进程表，部分平台文件锁对同进程多线程不互斥；
- 仅线程锁不够：不同操作系统进程内存隔离，threading.Lock 跨进程完全无效。

调用示例::

    from pathlib import Path
    from learnflow.locks import session_lock

    with session_lock(Path("learnflow.db"), "session-123"):
        # 此代码块内对 session-123 享有跨线程 + 跨进程独占权
        # 其他 session_id（如 session-456）不受阻塞，可同时并发执行
        ...
"""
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

# 保护 _thread_locks 字典自身初始化竞态的全局小锁（极短持有）
_guard = threading.Lock()
# 进程内会话锁表：key = (规范化后的 db 绝对路径, session_id)
_thread_locks: dict[tuple[str, str], threading.Lock] = {}


def _get_thread_lock(db_path: Path, session_id: str) -> threading.Lock:
    """获取或创建指定 (db_path, session_id) 对应的进程内线程锁。

    使用 db_path.resolve() 确保相对路径（如 "a.db" 与 "./a.db"）映射到同一把锁。
    """
    key = (str(db_path.resolve()), session_id)
    with _guard:
        lock = _thread_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _thread_locks[key] = lock
        return lock


def _lock_file_path(db_path: Path, session_id: str) -> Path:
    """为每个会话生成独立的锁文件路径：<db_dir>/.<db_name>.locks/<sha256>.lock。

    对 session_id 做 SHA-256 哈希，既避免特殊字符/路径穿越，也防止不同平台文件名长度限制。
    """
    resolved = db_path.resolve()
    lock_dir = resolved.parent / f".{resolved.name}.locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return lock_dir / f"{digest}.lock"


def _acquire_file_lock(fd: int) -> None:
    """获取操作系统内核级排他文件锁（进程异常崩溃时由 OS 自动回收，不会死锁）。

    Windows 关键细节：
    - msvcrt.LK_LOCK 默认只重试约 10 秒，超时后直接抛 OSError，无法支撑慢 LLM 排队；
    - 因此改用 msvcrt.LK_NBLCK 非阻塞加锁 + 5ms 短休眠轮询；
    - 且不预写文件内容（Windows 字节锁为强制锁，并发进程在未拿锁时写入字节会报 PermissionError），
      直接锁定偏移 0 的 1 字节范围即可在 0 字节文件上稳定互斥。
    """
    if sys.platform == "win32":
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.005)
    else:
        # Linux / macOS：阻塞式独占文件锁
        fcntl.flock(fd, fcntl.LOCK_EX)


def _release_file_lock(fd: int) -> None:
    """释放操作系统文件锁。"""
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def session_lock(db_path: Path, session_id: str) -> Iterator[None]:
    """对指定 (db_path, session_id) 获取跨线程且跨进程的排他锁。

    锁顺序严格固定为“先线程锁 → 后文件锁”，释放顺序相反，避免死锁。
    注意：解锁后刻意不删除 .lock 文件，避免 unlink 正在被其他进程打开的 inode 引发竞态。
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
