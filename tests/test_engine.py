"""Engine 核心逻辑单元测试：状态机、工具、权限、上限、回滚、幂等与持久化。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from learnflow.engine import Engine, TurnFailed
from learnflow.llm import DemoLLM, LLMError, ScriptedLLM
from learnflow.models import Course, LLMResponse, Lesson, Question, ToolCall
from learnflow.modes import load_mode


class SteppingClock:
    def __init__(self) -> None:
        self._base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        self._step = 0

    def now(self) -> datetime:
        ts = self._base + timedelta(seconds=self._step)
        self._step += 1
        return ts


def _load_fixtures():
    course = Course.load("samples/cell_biology.json")
    modes = {
        "course": load_mode("samples/modes/course.json"),
        "pretest": load_mode("samples/modes/pretest.json"),
    }
    return course, modes


@pytest.mark.parametrize("bad_rounds", [0, -1, -5, False, True])
def test_invalid_max_tool_rounds_raises(tmp_path, bad_rounds):
    course, modes = _load_fixtures()
    with pytest.raises(ValueError):
        Engine(tmp_path / "db.sqlite", course, modes, DemoLLM(), SteppingClock(), max_tool_rounds=bad_rounds)


def test_unknown_lesson_mode_or_session_raises_key_error(tmp_path):
    course, modes = _load_fixtures()
    engine = Engine(tmp_path / "db.sqlite", course, modes, DemoLLM(), SteppingClock())

    with pytest.raises(KeyError):
        engine.start_session("s1", "nonexistent_lesson", "course")
    with pytest.raises(KeyError):
        engine.start_session("s1", "cells", "nonexistent_mode")
    with pytest.raises(KeyError):
        engine.state("missing_sid")
    with pytest.raises(KeyError):
        engine.history("missing_sid")
    with pytest.raises(KeyError):
        engine.handle_message("missing_sid", "hello")


def test_terminal_start_step_still_accepts_messages(tmp_path):
    course, _ = _load_fixtures()
    free_mode = load_mode({
        "name": "free",
        "start": "done",
        "steps": {"done": {"tools": [], "next": []}},
    })
    llm = ScriptedLLM([LLMResponse(text="随便问吧")])
    engine = Engine(tmp_path / "db.sqlite", course, {"free": free_mode}, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "free")
    assert engine.state(sid).done is True

    reply = engine.handle_message(sid, "什么是ATP？")
    assert reply.done is True
    assert reply.step == "done"
    assert reply.text == "随便问吧"
    assert llm.calls[0][1] == []


def test_tools_order_matches_mode_config(tmp_path):
    course, _ = _load_fixtures()
    custom_mode = load_mode({
        "name": "ordered",
        "start": "s1",
        "steps": {
            "s1": {
                "tools": ["grade_answer", "ask_question", "explain"],
                "next": [{"when": {"after_tool": "explain"}, "to": "end"}],
            },
            "end": {"tools": [], "next": []},
        },
    })
    llm = ScriptedLLM([LLMResponse(text="ok")])
    engine = Engine(tmp_path / "db.sqlite", course, {"ordered": custom_mode}, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "ordered")
    engine.handle_message(sid, "hi")

    sent_tool_names = [t["name"] for t in llm.calls[0][1]]
    assert sent_tool_names == ["grade_answer", "ask_question", "explain"]


def test_multi_tool_calls_in_single_response_respect_step_transition(tmp_path):
    course, modes = _load_fixtures()
    # explain 之后立刻切到 practice：同一次返回里的第二个 explain 必须被拒绝，而第三个 ask_question 应该允许
    llm = ScriptedLLM([
        LLMResponse(
            tool_calls=(
                ToolCall("c1", "explain", {}),
                ToolCall("c2", "explain", {}),
                ToolCall("c3", "ask_question", {}),
            )
        ),
        LLMResponse(text="讲完了，请做第一题"),
    ])
    engine = Engine(tmp_path / "db.sqlite", course, modes, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "course")
    reply = engine.handle_message(sid, "开始")

    assert reply.step == "practice"
    assert reply.executed_tools == ("explain", "ask_question")
    assert reply.rejected_tools == ("explain",)
    assert engine.state(sid).pending_question == "cells-q1"

    # 第二次调用模型时，所有 3 个 tool_call（含被拒绝的 c2）都必须有对应的 role="tool" 消息
    second_call_messages = llm.calls[1][0]
    tool_msgs = [m for m in second_call_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3"]
    # 第二次调用传入的 tools 必须是新步骤 practice 的工具
    assert [t["name"] for t in llm.calls[1][1]] == ["ask_question", "grade_answer"]


def test_max_tool_rounds_executes_last_round_tools_without_extra_llm_call(tmp_path):
    course, modes = _load_fixtures()
    llm = ScriptedLLM([
        LLMResponse(text="", tool_calls=(ToolCall("c1", "explain", {}),)),
    ])
    engine = Engine(tmp_path / "db.sqlite", course, modes, llm, SteppingClock(), max_tool_rounds=1)
    sid = engine.start_session("s1", "cells", "course")

    reply = engine.handle_message(sid, "开始")
    assert len(llm.calls) == 1
    assert reply.step == "practice"
    assert reply.executed_tools == ("explain",)
    assert reply.text == ""
    assert engine.state(sid).step == "practice"


def test_ask_question_wraps_around_and_does_not_leak_answer(tmp_path):
    custom_course = Course(
        id="c1",
        title="测试课",
        lessons=(
            Lesson(
                id="l1",
                title="第一课",
                content="讲解正文内容",
                questions=(
                    Question("q1", "问题一", ("甲", "乙", "丙", "丁"), "D"),
                    Question("q2", "问题二", ("一", "二", "三", "四"), "A"),
                ),
            ),
        ),
    )
    quiz_mode = load_mode({
        "name": "quiz",
        "start": "q",
        "steps": {
            "q": {
                "tools": ["ask_question", "grade_answer"],
                "next": [{"when": {"correct_count": 5}, "to": "done"}],
            },
            "done": {"tools": [], "next": []},
        },
    })
    llm = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("c1", "ask_question", {}),)),
        LLMResponse(text="第一题"),
        LLMResponse(tool_calls=(ToolCall("c2", "ask_question", {}),)),
        LLMResponse(text="第二题"),
        LLMResponse(tool_calls=(ToolCall("c3", "ask_question", {}),)),
        LLMResponse(text="第三题回到q1"),
    ])
    engine = Engine(tmp_path / "db.sqlite", custom_course, {"quiz": quiz_mode}, llm, SteppingClock())
    sid = engine.start_session("s1", "l1", "quiz")

    engine.handle_message(sid, "出题1")
    # 检查发回模型的 tool 结果包含题干和选项，且不含正确答案提示
    tool_content_1 = [m for m in llm.calls[1][0] if m["role"] == "tool"][0]["content"]
    assert "问题一" in tool_content_1
    for opt in ("甲", "乙", "丙", "丁"):
        assert opt in tool_content_1
    assert "正确答案" not in tool_content_1
    assert engine.state(sid).pending_question == "q1"

    # 未答题再出题会替换待答题
    engine.handle_message(sid, "换一题")
    assert engine.state(sid).pending_question == "q2"

    # 出完所有题后从第一题重新开始
    engine.handle_message(sid, "再出题")
    st = engine.state(sid)
    assert st.pending_question == "q1"
    assert st.asked == ("q1", "q2", "q1")


def test_grade_answer_edge_cases_and_pretest_branching(tmp_path):
    course, modes = _load_fixtures()
    llm = ScriptedLLM([
        # 1. 没有待答题时判分：无效果但计入 executed_tools
        LLMResponse(tool_calls=(ToolCall("g0", "grade_answer", {"choice": "B"}),)),
        LLMResponse(text="没出题"),
        # 2. 出第一题 (cells-q1 答案 B)
        LLMResponse(tool_calls=(ToolCall("a1", "ask_question", {}),)),
        LLMResponse(text="请作答q1"),
        # 3. 缺 choice / 非字符串 / 非法字母：无效果，待答题保留
        LLMResponse(tool_calls=(
            ToolCall("g1", "grade_answer", {}),
            ToolCall("g2", "grade_answer", {"choice": 123}),
            ToolCall("g3", "grade_answer", {"choice": "E"}),
        )),
        LLMResponse(text="选项无效"),
        # 4. 小写带空白的正确答案 "  b  " -> 答对 +1，待答题清空
        LLMResponse(tool_calls=(ToolCall("g4", "grade_answer", {"choice": "  b  "}),)),
        LLMResponse(text="答对了"),
        # 5. 出第二题 (cells-q2 答案 C)，故意答错 "a" -> wrong_count=1 触发跳到 explain，计数清零
        LLMResponse(tool_calls=(ToolCall("a2", "ask_question", {}),)),
        LLMResponse(text="请作答q2"),
        LLMResponse(tool_calls=(ToolCall("g5", "grade_answer", {"choice": "a"}),)),
        LLMResponse(text="答错了去讲解"),
    ])
    engine = Engine(tmp_path / "db.sqlite", course, modes, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "pretest")

    r1 = engine.handle_message(sid, "选B")
    assert r1.executed_tools == ("grade_answer",)
    assert engine.state(sid).correct_count == 0
    assert engine.state(sid).wrong_count == 0

    engine.handle_message(sid, "出题")
    assert engine.state(sid).pending_question == "cells-q1"

    r3 = engine.handle_message(sid, "乱选")
    assert r3.executed_tools == ("grade_answer", "grade_answer", "grade_answer")
    assert engine.state(sid).pending_question == "cells-q1"
    assert engine.state(sid).correct_count == 0
    assert engine.state(sid).wrong_count == 0

    engine.handle_message(sid, "b")
    st4 = engine.state(sid)
    assert st4.correct_count == 1
    assert st4.wrong_count == 0
    assert st4.pending_question is None
    assert st4.step == "pretest"

    engine.handle_message(sid, "下一题")
    r6 = engine.handle_message(sid, "a")
    assert r6.step == "explain"
    st6 = engine.state(sid)
    assert st6.step == "explain"
    assert st6.correct_count == 0
    assert st6.wrong_count == 0
    assert st6.pending_question is None
    assert st6.asked == ("cells-q1", "cells-q2")


def test_history_timestamps_and_recent_context_window(tmp_path):
    course, _ = _load_fixtures()
    chat_mode = load_mode({
        "name": "chat",
        "start": "s",
        "steps": {"s": {"tools": [], "next": []}},
    })
    clock = SteppingClock()
    llm = ScriptedLLM([LLMResponse(text=f"reply-{i}") for i in range(7)])
    engine = Engine(tmp_path / "db.sqlite", course, {"chat": chat_mode}, llm, clock)
    sid = engine.start_session("s1", "cells", "chat")

    for i in range(7):
        engine.handle_message(sid, f"msg-{i}")

    hist = engine.history(sid)
    assert len(hist) == 14
    # 每轮 student 时间严格早于 assistant 时间
    for i in range(7):
        s_msg = hist[2 * i]
        a_msg = hist[2 * i + 1]
        assert s_msg.role == "student" and s_msg.text == f"msg-{i}"
        assert a_msg.role == "assistant" and a_msg.text == f"reply-{i}"
        assert s_msg.at < a_msg.at

    # 第 7 轮调用模型时，至少包含之前最近 5 轮对话 + 当前学生消息
    last_call_msgs = llm.calls[6][0]
    non_system = [m for m in last_call_msgs if m["role"] != "system"]
    contents = [m["content"] for m in non_system]
    for i in range(1, 6):
        assert f"msg-{i}" in contents
        assert f"reply-{i}" in contents
    assert contents[-1] == "msg-6"


def test_failure_rolls_back_state_tools_history_and_idempotency(tmp_path):
    course, modes = _load_fixtures()
    llm = ScriptedLLM([
        # 第一轮：先执行了 explain（若不回滚状态会跳到 practice），但二次调模型失败
        LLMResponse(tool_calls=(ToolCall("c1", "explain", {}),)),
        LLMError("network timeout"),
        # 用同一个 client_msg_id 重试，这次成功
        LLMResponse(tool_calls=(ToolCall("c2", "explain", {}),)),
        LLMResponse(text="重试成功"),
    ])
    engine = Engine(tmp_path / "db.sqlite", course, modes, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "course")

    with pytest.raises(TurnFailed):
        engine.handle_message(sid, "开始", client_msg_id="m-1")

    # 失败后状态和历史必须完全保持原样
    st_after_fail = engine.state(sid)
    assert st_after_fail.step == "explain"
    assert st_after_fail.done is False
    assert engine.history(sid) == []

    # 相同 client_msg_id 重试必须能正常处理
    reply = engine.handle_message(sid, "开始", client_msg_id="m-1")
    assert reply.text == "重试成功"
    assert reply.step == "practice"
    assert len(engine.history(sid)) == 2


def test_idempotency_per_session_and_persistence_across_restart(tmp_path):
    course, modes = _load_fixtures()
    db_file = tmp_path / "learnflow.db"

    llm1 = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("c1", "explain", {}),)),
        LLMResponse(text="讲解完成"),
        # 第二个会话用相同 client_msg_id 应该重新调用模型
        LLMResponse(tool_calls=(ToolCall("c2", "explain", {}),)),
        LLMResponse(text="会话2讲解完成"),
    ])
    eng1 = Engine(db_file, course, modes, llm1, SteppingClock())
    sid1 = eng1.start_session("s1", "cells", "course")
    sid2 = eng1.start_session("s2", "cells", "course")

    r1 = eng1.handle_message(sid1, "开始", client_msg_id="dup-1")
    r1_dup = eng1.handle_message(sid1, "开始", client_msg_id="dup-1")
    assert r1 == r1_dup
    assert len(llm1.calls) == 2
    assert len(eng1.history(sid1)) == 2

    # 另一个会话使用相同 client_msg_id 独立生效
    r2 = eng1.handle_message(sid2, "开始", client_msg_id="dup-1")
    assert r2.text == "会话2讲解完成"
    eng1.close()

    # 用同一路径重建新 Engine，状态、历史与 client_msg_id 幂等记录都必须保留
    llm2 = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("c3", "ask_question", {}),)),
        LLMResponse(text="恢复后出题"),
    ])
    eng2 = Engine(db_file, course, modes, llm2, SteppingClock())
    assert eng2.state(sid1).step == "practice"
    assert len(eng2.history(sid1)) == 2

    # 重启后重发旧 client_msg_id 仍直接返回缓存 Reply，不调模型
    r1_after_restart = eng2.handle_message(sid1, "开始", client_msg_id="dup-1")
    assert r1_after_restart == r1
    assert len(llm2.calls) == 0

    # 继续正常推进
    r_next = eng2.handle_message(sid1, "出题")
    assert r_next.text == "恢复后出题"
    assert eng2.state(sid1).pending_question == "cells-q1"
    eng2.close()


def test_end_to_end_course_flow_with_demo_llm(tmp_path):
    course, modes = _load_fixtures()
    engine = Engine(tmp_path / "demo.db", course, modes, DemoLLM(), SteppingClock())
    sid = engine.start_session("s1", "cells", "course")

    # 1. 开始 -> DemoLLM 先 explain（切到 practice）再 ask_question (cells-q1: B)
    r1 = engine.handle_message(sid, "开始学习")
    assert r1.step == "practice"
    assert r1.executed_tools == ("explain", "ask_question")
    assert engine.state(sid).pending_question == "cells-q1"

    # 2. 答对 q1 (B) -> DemoLLM 判分后再出 q2 (C)
    r2 = engine.handle_message(sid, "B")
    assert r2.step == "practice"
    assert engine.state(sid).correct_count == 1
    assert engine.state(sid).pending_question == "cells-q2"

    # 3. 答对 q2 (C) -> correct_count=2 切到 review，再出 q3 (A)
    r3 = engine.handle_message(sid, "c")
    assert r3.step == "review"
    assert engine.state(sid).correct_count == 0
    assert engine.state(sid).pending_question == "cells-q3"

    # 4. 答对 q3 (A) -> review correct_count=1 切到 done
    r4 = engine.handle_message(sid, "A")
    assert r4.step == "done"
    assert r4.done is True
    assert engine.state(sid).done is True
    # asked 跨步骤累计：practice 出了 q1, q2，review 出了 q3
    assert engine.state(sid).asked == ("cells-q1", "cells-q2", "cells-q3")


def test_done_session_continues_and_rejects_any_tool(tmp_path):
    course, _ = _load_fixtures()
    free_done = load_mode({
        "name": "short",
        "start": "s1",
        "steps": {
            "s1": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "done"}]},
            "done": {"tools": [], "next": []},
        },
    })
    llm = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("c1", "explain", {}),)),
        LLMResponse(text="进入终点"),
        # 终点后学生继续提问，模型执意调用 explain -> 必须被拒绝
        LLMResponse(tool_calls=(ToolCall("c2", "explain", {}),)),
        LLMResponse(text="终点照常回复"),
    ])
    engine = Engine(tmp_path / "done_chat.db", course, {"short": free_done}, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "short")

    r1 = engine.handle_message(sid, "开始")
    assert r1.done is True and r1.step == "done"

    r2 = engine.handle_message(sid, "还能再聊吗？")
    assert r2.done is True
    assert r2.step == "done"
    assert r2.text == "终点照常回复"
    assert r2.executed_tools == ()
    assert r2.rejected_tools == ("explain",)
    assert len(engine.history(sid)) == 4


def test_first_matching_next_rule_wins(tmp_path):
    course, _ = _load_fixtures()
    priority_mode = load_mode({
        "name": "prio",
        "start": "s1",
        "steps": {
            "s1": {
                "tools": ["ask_question", "grade_answer"],
                "next": [
                    {"when": {"after_tool": "grade_answer"}, "to": "first_target"},
                    {"when": {"correct_count": 1}, "to": "second_target"},
                ],
            },
            "first_target": {"tools": [], "next": []},
            "second_target": {"tools": [], "next": []},
        },
    })
    llm = ScriptedLLM([
        LLMResponse(tool_calls=(ToolCall("a1", "ask_question", {}),)),
        LLMResponse(text="出题"),
        LLMResponse(tool_calls=(ToolCall("g1", "grade_answer", {"choice": "B"}),)),
        LLMResponse(text="判分"),
    ])
    engine = Engine(tmp_path / "prio.db", course, {"prio": priority_mode}, llm, SteppingClock())
    sid = engine.start_session("s1", "cells", "prio")
    engine.handle_message(sid, "出题")
    r = engine.handle_message(sid, "B")
    assert r.step == "first_target"

