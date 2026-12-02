"""学习方式引擎：会话、步骤、工具、存储、并发。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .clock import Clock
from .llm import LLMClient, TOOL_SPECS
from .locks import session_lock
from .models import Course, Lesson, Message, Question, Reply, SessionState
from .modes import Mode, Step
from .storage import Storage

_HISTORY_WINDOW_MESSAGES = 20  # 最近 10 轮对话（20 条消息），满足至少最近 5 轮的要求
_VALID_CHOICES = frozenset({"A", "B", "C", "D"})


class TurnFailed(Exception):
    """模型调用失败，这句话的所有效果都没有保存。"""


@dataclass
class _WorkingState:
    step: str
    correct_count: int
    wrong_count: int
    pending_question: str | None
    asked: list[str]


def _format_question(question: Question) -> str:
    labels = ("A", "B", "C", "D")
    option_lines = [f"{label}. {opt}" for label, opt in zip(labels, question.options)]
    return f"题目：{question.prompt}\n" + "\n".join(option_lines)


def _find_question(lesson: Lesson, question_id: str) -> Question | None:
    for q in lesson.questions:
        if q.id == question_id:
            return q
    return None


def _build_system_prompt(course: Course, lesson: Lesson, mode: Mode, work: _WorkingState) -> str:
    step = mode.steps[work.step]
    tools_desc = "、".join(step.tools) if step.tools else "无（当前步骤无可用工具）"
    pending_desc = work.pending_question or "无"
    status_desc = "已完成（终点步骤）" if step.is_terminal else "进行中"
    return (
        f"你是一位耐心的 AI 学习伙伴，正在辅导学生学习课程《{course.title}》的《{lesson.title}》。\n"
        f"当前学习方式：{mode.name}；当前步骤：{work.step}（{status_desc}）；"
        f"本步已答对：{work.correct_count}，已答错：{work.wrong_count}；待答题：{pending_desc}。\n"
        f"当前可用工具：{tools_desc}。\n"
        "请严格使用可用工具完成讲解、出题与判分，不要自行编造题目或绕过 grade_answer 判分。"
    )


def _check_transition(step: Step, tool_name: str, work: _WorkingState) -> str | None:
    for rule in step.next:
        if rule.condition == "after_tool" and tool_name == rule.value:
            return rule.to
        if rule.condition == "correct_count" and work.correct_count >= rule.value:
            return rule.to
        if rule.condition == "wrong_count" and work.wrong_count >= rule.value:
            return rule.to
    return None


class Engine:
    def __init__(
        self,
        db_path: str | Path,
        course: Course,
        modes: dict[str, Mode],
        llm: LLMClient,
        clock: Clock,
        max_tool_rounds: int = 4,
    ):
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 1:
            raise ValueError(f"max_tool_rounds 必须是 >= 1 的整数，实际为 {max_tool_rounds!r}")
        self._db_path = Path(db_path)
        self._course = course
        self._modes = dict(modes)
        self._llm = llm
        self._clock = clock
        self._max_tool_rounds = max_tool_rounds
        self._storage = Storage(self._db_path)

    def close(self) -> None:
        self._storage.close()

    def start_session(self, student_id: str, lesson_id: str, mode_name: str) -> str:
        # 校验课程节与学习方式是否存在，不存在时抛 KeyError
        self._course.lesson(lesson_id)
        if mode_name not in self._modes:
            raise KeyError(mode_name)
        mode = self._modes[mode_name]
        start_step = mode.steps[mode.start]

        session_id = uuid.uuid4().hex
        initial_state = SessionState(
            session_id=session_id,
            student_id=student_id,
            lesson_id=lesson_id,
            mode=mode_name,
            step=mode.start,
            done=start_step.is_terminal,
            correct_count=0,
            wrong_count=0,
            pending_question=None,
            asked=(),
        )
        self._storage.create_session(initial_state)
        return session_id

    def state(self, session_id: str) -> SessionState:
        return self._storage.get_session(session_id)

    def history(self, session_id: str) -> list[Message]:
        return self._storage.get_history(session_id)

    def _execute_tool(self, name: str, args: dict[str, Any], lesson: Lesson, work: _WorkingState) -> str:
        if name == "explain":
            return lesson.content

        if name == "ask_question":
            if not lesson.questions:
                return "本节课暂无可用练习题。"
            question = lesson.questions[len(work.asked) % len(lesson.questions)]
            work.pending_question = question.id
            work.asked.append(question.id)
            return _format_question(question)

        if name == "grade_answer":
            if work.pending_question is None:
                return "当前没有待回答的题目，无法判分。"
            raw_choice = args.get("choice") if isinstance(args, dict) else None
            if not isinstance(raw_choice, str):
                return "选项无效，请提供字母 A、B、C 或 D。"
            choice = raw_choice.strip().upper()
            if choice not in _VALID_CHOICES:
                return f"选项 {raw_choice!r} 无效，请提供字母 A、B、C 或 D。"
            question = _find_question(lesson, work.pending_question)
            if question is None:
                work.pending_question = None
                return "待答题不存在。"
            work.pending_question = None
            correct_answer = question.answer.strip().upper()
            if choice == correct_answer:
                work.correct_count += 1
                return f"回答正确！你选择了 {choice}。"
            work.wrong_count += 1
            return f"回答错误。你选择了 {choice}，正确答案是 {correct_answer}。"

        return f"未知工具: {name}"

    def handle_message(self, session_id: str, text: str, client_msg_id: str | None = None) -> Reply:
        with session_lock(self._db_path, session_id):
            current = self._storage.get_session(session_id)

            if client_msg_id is not None:
                cached = self._storage.get_cached_reply(session_id, client_msg_id)
                if cached is not None:
                    return cached

            student_at = self._clock.now()
            lesson = self._course.lesson(current.lesson_id)
            mode = self._modes[current.mode]
            recent = self._storage.get_recent_history(session_id, _HISTORY_WINDOW_MESSAGES)

            work = _WorkingState(
                step=current.step,
                correct_count=current.correct_count,
                wrong_count=current.wrong_count,
                pending_question=current.pending_question,
                asked=list(current.asked),
            )

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": _build_system_prompt(self._course, lesson, mode, work)},
            ]
            for msg in recent:
                messages.append({
                    "role": "user" if msg.role == "student" else "assistant",
                    "content": msg.text,
                })
            messages.append({"role": "user", "content": text})

            executed_tools: list[str] = []
            rejected_tools: list[str] = []
            reply_text = ""

            for _ in range(self._max_tool_rounds):
                current_step = mode.steps[work.step]
                tools = [TOOL_SPECS[tool_name] for tool_name in current_step.tools]
                messages[0] = {
                    "role": "system",
                    "content": _build_system_prompt(self._course, lesson, mode, work),
                }

                try:
                    response = self._llm.complete(messages, tools)
                except Exception as e:
                    raise TurnFailed(f"模型调用失败: {e}") from e

                reply_text = response.text
                if not response.tool_calls:
                    break

                messages.append({
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "args": dict(tc.args)}
                        for tc in response.tool_calls
                    ],
                })

                for tc in response.tool_calls:
                    active_step = mode.steps[work.step]
                    if tc.name not in active_step.tools:
                        rejected_tools.append(tc.name)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": f"工具 {tc.name!r} 在当前步骤 {work.step!r} 不可用。",
                        })
                        continue

                    executed_tools.append(tc.name)
                    result_text = self._execute_tool(tc.name, tc.args, lesson, work)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_text,
                    })

                    next_step = _check_transition(active_step, tc.name, work)
                    if next_step is not None:
                        work.step = next_step
                        work.correct_count = 0
                        work.wrong_count = 0
                        work.pending_question = None

            done = mode.steps[work.step].is_terminal
            final_state = SessionState(
                session_id=session_id,
                student_id=current.student_id,
                lesson_id=current.lesson_id,
                mode=current.mode,
                step=work.step,
                done=done,
                correct_count=work.correct_count,
                wrong_count=work.wrong_count,
                pending_question=work.pending_question,
                asked=tuple(work.asked),
            )
            reply = Reply(
                text=reply_text,
                step=work.step,
                done=done,
                executed_tools=tuple(executed_tools),
                rejected_tools=tuple(rejected_tools),
            )
            assistant_at = self._clock.now()
            student_msg = Message(role="student", text=text, at=student_at)
            assistant_msg = Message(role="assistant", text=reply_text, at=assistant_at)

            self._storage.commit_turn(final_state, student_msg, assistant_msg, client_msg_id, reply)
            return reply
