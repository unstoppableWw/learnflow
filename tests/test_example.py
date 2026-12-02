"""示例：展示测试怎么搭。请替换或扩展成你自己的测试。运行：pytest"""
from datetime import datetime, timezone

from learnflow.engine import Engine
from learnflow.llm import ScriptedLLM
from learnflow.models import Course, LLMResponse, ToolCall
from learnflow.modes import load_mode


class FixedClock:
    def now(self):
        return datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_explain_moves_to_practice(tmp_path):
    course = Course.load("samples/cell_biology.json")
    modes = {"course": load_mode("samples/modes/course.json")}
    llm = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("c1", "explain", {}),)),
        LLMResponse(text="讲完了，我们来做题。"),
    ])
    engine = Engine(tmp_path / "db.sqlite", course, modes, llm, FixedClock())
    sid = engine.start_session("s1", "cells", "course")
    reply = engine.handle_message(sid, "开始")
    assert reply.step == "practice"
    assert reply.executed_tools == ("explain",)
