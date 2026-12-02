"""SQLite (WAL 模式) 持久化存储层：会话状态、对话历史与幂等缓存。

设计要点：
1. 开启 WAL（Write-Ahead Logging）+ 30s busy_timeout，实现读写不互相阻塞；
2. 每次数据库读写使用短生命周期连接 + 显式短事务（毫秒级），绝不在事务内调用 LLM，
   既天然线程安全（不会跨线程共享 sqlite3.Connection），也不会阻塞其他会话；
3. 每轮结束通过 commit_turn() 在单个 BEGIN IMMEDIATE 事务中原子落盘：
   会话新状态 + 学生/助手成对历史消息 + client_msg_id 幂等结果。

调用示例::

    from datetime import datetime, timezone
    from learnflow.models import Message, Reply, SessionState
    from learnflow.storage import Storage

    store = Storage("learnflow.db")
    st = SessionState(
        session_id="sid-1", student_id="s1", lesson_id="cells", mode="course",
        step="explain", done=False, correct_count=0, wrong_count=0,
        pending_question=None, asked=(),
    )
    store.create_session(st)

    # 原子提交一轮对话结果
    now = datetime.now(timezone.utc)
    store.commit_turn(
        state=st,
        student_msg=Message("student", "开始", now),
        assistant_msg=Message("assistant", "好的", now),
        client_msg_id="msg-001",
        reply=Reply(text="好的", step="explain", done=False),
    )
    assert store.get_cached_reply("sid-1", "msg-001").text == "好的"
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .models import Message, Reply, SessionState

# 三张核心表：会话最新状态、严格自增有序历史消息、按 (session_id, client_msg_id) 索引的幂等缓存
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    lesson_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    step TEXT NOT NULL,
    done INTEGER NOT NULL,
    correct_count INTEGER NOT NULL,
    wrong_count INTEGER NOT NULL,
    pending_question TEXT,
    asked_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS idempotency (
    session_id TEXT NOT NULL,
    client_msg_id TEXT NOT NULL,
    reply_json TEXT NOT NULL,
    PRIMARY KEY (session_id, client_msg_id)
);
"""


def _serialize_reply(reply: Reply) -> str:
    """将 Reply 序列化为 JSON 字符串，供 idempotency 表持久化保存。"""
    return json.dumps(
        {
            "text": reply.text,
            "step": reply.step,
            "done": reply.done,
            "executed_tools": list(reply.executed_tools),
            "rejected_tools": list(reply.rejected_tools),
        },
        ensure_ascii=False,
    )


def _deserialize_reply(raw: str) -> Reply:
    """从 JSON 字符串完整还原 Reply 对象（含 executed_tools 与 rejected_tools）。"""
    data = json.loads(raw)
    return Reply(
        text=data["text"],
        step=data["step"],
        done=bool(data["done"]),
        executed_tools=tuple(data["executed_tools"]),
        rejected_tools=tuple(data["rejected_tools"]),
    )


class Storage:
    """基于 SQLite WAL 的短事务存储，支持多进程/多线程安全并发访问。"""

    def __init__(self, db_path: str | Path, timeout: float = 30.0):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """创建短连接并关闭自动隐式事务，确保事务边界完全由代码显式掌控。"""
        conn = sqlite3.connect(
            self.db_path,
            timeout=self.timeout,
            isolation_level=None,  # 手动 BEGIN IMMEDIATE / COMMIT / ROLLBACK
        )
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """初始化 WAL 模式与表结构。

        多进程在同一毫秒首次打开全新的空数据库文件时，PRAGMA journal_mode=WAL
        可能短暂触发 database is locked，因此这里加轻量重试保证启动零偶发失败。
        """
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                with self._connect() as conn:
                    conn.execute("PRAGMA journal_mode = WAL")
                    conn.execute("PRAGMA synchronous = NORMAL")
                    conn.executescript(_SCHEMA_SQL)
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e).lower() or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def close(self) -> None:
        """短连接模式无需释放长期句柄，保留幂等关闭接口以配合 Engine.close()。"""

    def create_session(self, state: SessionState) -> None:
        """插入一条新会话记录。"""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, student_id, lesson_id, mode, step, done,
                        correct_count, wrong_count, pending_question, asked_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        state.session_id,
                        state.student_id,
                        state.lesson_id,
                        state.mode,
                        state.step,
                        1 if state.done else 0,
                        state.correct_count,
                        state.wrong_count,
                        state.pending_question,
                        json.dumps(list(state.asked), ensure_ascii=False),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_session(self, session_id: str) -> SessionState:
        """读取会话最新已提交状态；会话不存在时抛 KeyError。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT session_id, student_id, lesson_id, mode, step, done,
                       correct_count, wrong_count, pending_question, asked_json
                FROM sessions WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(session_id)
        return SessionState(
            session_id=row[0],
            student_id=row[1],
            lesson_id=row[2],
            mode=row[3],
            step=row[4],
            done=bool(row[5]),
            correct_count=row[6],
            wrong_count=row[7],
            pending_question=row[8],
            asked=tuple(json.loads(row[9])),
        )

    def get_history(self, session_id: str) -> list[Message]:
        """按写入顺序（自增 id ASC）读取完整对话历史；会话不存在时抛 KeyError。"""
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(session_id)
            rows = conn.execute(
                "SELECT role, text, at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [
            Message(role=row[0], text=row[1], at=datetime.fromisoformat(row[2]))
            for row in rows
        ]

    def get_recent_history(self, session_id: str, limit: int) -> list[Message]:
        """取最近 limit 条历史消息，并按时间正序（id ASC）返回，供拼接模型上下文。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, text, at FROM (
                    SELECT id, role, text, at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        return [
            Message(role=row[0], text=row[1], at=datetime.fromisoformat(row[2]))
            for row in rows
        ]

    def get_cached_reply(self, session_id: str, client_msg_id: str) -> Reply | None:
        """按 (session_id, client_msg_id) 查询幂等缓存；未命中返回 None。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT reply_json FROM idempotency WHERE session_id = ? AND client_msg_id = ?",
                (session_id, client_msg_id),
            ).fetchone()
        if row is None:
            return None
        return _deserialize_reply(row[0])

    def commit_turn(
        self,
        state: SessionState,
        student_msg: Message,
        assistant_msg: Message,
        client_msg_id: str | None,
        reply: Reply,
    ) -> None:
        """在单个原子事务中提交一轮对话的全部结果。

        包含：更新 sessions 表 + 连续插入 student/assistant 两条历史 + 可选写入幂等记录。
        因两条消息在同一个事务内连续插入且受会话锁保护，历史中必然严格成对紧跟。
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE sessions
                    SET step = ?, done = ?, correct_count = ?, wrong_count = ?,
                        pending_question = ?, asked_json = ?
                    WHERE session_id = ?
                    """,
                    (
                        state.step,
                        1 if state.done else 0,
                        state.correct_count,
                        state.wrong_count,
                        state.pending_question,
                        json.dumps(list(state.asked), ensure_ascii=False),
                        state.session_id,
                    ),
                )
                # 先写学生消息，再紧接着写助手回复，保证历史严格成对交替
                conn.execute(
                    "INSERT INTO messages (session_id, role, text, at) VALUES (?, ?, ?, ?)",
                    (state.session_id, student_msg.role, student_msg.text, student_msg.at.isoformat()),
                )
                conn.execute(
                    "INSERT INTO messages (session_id, role, text, at) VALUES (?, ?, ?, ?)",
                    (state.session_id, assistant_msg.role, assistant_msg.text, assistant_msg.at.isoformat()),
                )
                if client_msg_id is not None:
                    conn.execute(
                        "INSERT INTO idempotency (session_id, client_msg_id, reply_json) VALUES (?, ?, ?)",
                        (state.session_id, client_msg_id, _serialize_reply(reply)),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
