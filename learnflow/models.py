"""数据类。已提供 —— 不要修改字段名和类型。我们的测试会直接构造和检查这些对象。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    options: tuple[str, str, str, str]
    answer: str                      # 正确选项字母，"A"–"D"


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    content: str
    questions: tuple[Question, ...]


@dataclass(frozen=True)
class Course:
    id: str
    title: str
    lessons: tuple[Lesson, ...]

    def lesson(self, lesson_id: str) -> Lesson:
        """按 ID 取课；不存在时抛 KeyError。"""
        for les in self.lessons:
            if les.id == lesson_id:
                return les
        raise KeyError(lesson_id)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Course":
        return Course(
            id=d["id"], title=d["title"],
            lessons=tuple(
                Lesson(
                    id=l["id"], title=l["title"], content=l["content"],
                    questions=tuple(
                        Question(q["id"], q["prompt"], tuple(q["options"]), q["answer"])  # type: ignore[arg-type]
                        for q in l["questions"]
                    ),
                )
                for l in d["lessons"]
            ),
        )

    @staticmethod
    def load(path: str | Path) -> "Course":
        return Course.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ToolCall:
    id: str                          # 模型给的调用 ID，工具结果要用它对应回去
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class Message:
    role: Literal["student", "assistant"]
    text: str
    at: datetime                     # 来自注入的 Clock


@dataclass(frozen=True)
class Reply:
    text: str
    step: str                        # 这句话处理完之后所在的步骤
    done: bool
    executed_tools: tuple[str, ...] = ()
    rejected_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class SessionState:
    session_id: str
    student_id: str
    lesson_id: str
    mode: str
    step: str
    done: bool
    correct_count: int               # 当前步骤内累计
    wrong_count: int                 # 当前步骤内累计
    pending_question: str | None     # 待答题的 Question.id
    asked: tuple[str, ...]           # 本会话按顺序出过的题（Question.id，可重复）
