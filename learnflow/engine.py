"""学习方式引擎：会话、步骤、工具、存储、并发。待实现。"""
from __future__ import annotations

from pathlib import Path

from .clock import Clock
from .llm import LLMClient
from .models import Course, Message, Reply, SessionState
from .modes import Mode


class TurnFailed(Exception):
    """模型调用失败，这句话的所有效果都没有保存。"""


class Engine:
    def __init__(self, db_path: str | Path, course: Course, modes: dict[str, Mode],
                 llm: LLMClient, clock: Clock, max_tool_rounds: int = 4):
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def start_session(self, student_id: str, lesson_id: str, mode_name: str) -> str:
        raise NotImplementedError

    def state(self, session_id: str) -> SessionState:
        raise NotImplementedError

    def history(self, session_id: str) -> list[Message]:
        raise NotImplementedError

    def handle_message(self, session_id: str, text: str, client_msg_id: str | None = None) -> Reply:
        raise NotImplementedError
