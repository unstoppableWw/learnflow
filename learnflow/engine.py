"""学习方式引擎：会话管理、状态机推进、工具执行、原子持久化与会话级并发。

核心执行流程（handle_message）：
1. 获取会话级锁（session_lock），保证同会话串行、不同会话并行；
2. 校验会话存在 & 检查 client_msg_id 幂等缓存（命中则直接返回上次 Reply）；
3. 读取已提交状态到内存工作副本 _WorkingState，加载最近 10 轮历史拼装 messages；
4. 最多执行 max_tool_rounds 轮“调模型 → 逐个校验并执行工具 → 按序检查流转规则”；
   - 同一次返回多个 tool_calls 时，按执行当下所在步骤动态判定权限；
   - 被拒绝的工具不执行，但仍返回对应 tool_call_id 的 role="tool" 消息；
   - 任意一次模型调用抛异常时，直接抛 TurnFailed，数据库零改动（天然全回滚）；
5. 全部成功后，在单事务中原子提交新状态 + 两条对话历史 + 幂等缓存。

调用示例::

    from learnflow.clock import SystemClock
    from learnflow.engine import Engine, TurnFailed
    from learnflow.llm import DemoLLM
    from learnflow.models import Course
    from learnflow.modes import load_mode

    course = Course.load("samples/cell_biology.json")
    modes = {
        "course": load_mode("samples/modes/course.json"),
        "pretest": load_mode("samples/modes/pretest.json"),
    }
    engine = Engine("learnflow.db", course, modes, DemoLLM(), SystemClock())
    try:
        sid = engine.start_session("student-1", "cells", "course")
        # 携带 client_msg_id 可安全重放，不会重复扣步或重复记历史
        reply = engine.handle_message(sid, "开始学习", client_msg_id="req-001")
        print(reply.step, reply.executed_tools, reply.text)
        print(engine.state(sid))
        print(engine.history(sid))
    except TurnFailed as exc:
        print("本轮失败，状态已保持原样，可重试:", exc)
    finally:
        engine.close()
"""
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

# 每次调用模型时携带的历史消息窗口上限：20 条 = 最近 10 轮对话（稳定满足“至少最近 5 轮”要求）
_HISTORY_WINDOW_MESSAGES = 20
# grade_answer 接受的合法选项集合
_VALID_CHOICES = frozenset({"A", "B", "C", "D"})


class TurnFailed(Exception):
    """模型调用失败，这句话的所有效果都没有保存。"""


@dataclass
class _WorkingState:
    """单轮 handle_message 期间的内存可变工作副本。

    所有工具副作用与步骤切换都先作用在这个副本上，直到整轮成功才写入 SQLite；
    若中途 LLM 抛异常，直接丢弃该副本即可实现 100% 原子回滚。
    """

    step: str
    correct_count: int
    wrong_count: int
    pending_question: str | None
    asked: list[str]


def _format_question(question: Question) -> str:
    """格式化出题文本：包含题干与 A–D 四个选项，严禁包含正确答案 question.answer。"""
    labels = ("A", "B", "C", "D")
    option_lines = [f"{label}. {opt}" for label, opt in zip(labels, question.options)]
    return f"题目：{question.prompt}\n" + "\n".join(option_lines)


def _find_question(lesson: Lesson, question_id: str) -> Question | None:
    """在当前课节中按 ID 查找题目对象。"""
    for q in lesson.questions:
        if q.id == question_id:
            return q
    return None


def _build_system_prompt(course: Course, lesson: Lesson, mode: Mode, work: _WorkingState) -> str:
    """由代码根据当前结构化状态实时拼接系统提示词（零额外模型调用）。"""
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
    """按配置顺序检查当前步骤的 next 规则，返回第一条命中规则的目标步骤名；无命中返回 None。"""
    for rule in step.next:
        if rule.condition == "after_tool" and tool_name == rule.value:
            return rule.to
        if rule.condition == "correct_count" and work.correct_count >= rule.value:
            return rule.to
        if rule.condition == "wrong_count" and work.wrong_count >= rule.value:
            return rule.to
    return None


class Engine:
    """配置驱动的学习方式状态机引擎。"""

    def __init__(
        self,
        db_path: str | Path,
        course: Course,
        modes: dict[str, Mode],
        llm: LLMClient,
        clock: Clock,
        max_tool_rounds: int = 4,
    ):
        """初始化引擎并准备底层持久化存储。

        Args:
            db_path: SQLite 数据库文件路径，同一路径重建 Engine 可无缝恢复状态与幂等记录。
            course: 已加载的课程对象。
            modes: 学习方式名到 Mode 对象的映射。
            llm: 满足 LLMClient 协议的模型客户端（如 DemoLLM / ScriptedLLM / QwenLLM）。
            clock: 注入的时钟，用于生成历史消息时间戳。
            max_tool_rounds: 单条学生消息最多调用模型的次数（必须为 >= 1 的整数）。

        Raises:
            ValueError: max_tool_rounds 不是 >= 1 的整数（显式排除 bool）。
        """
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
        """释放存储资源（幂等，可重复调用）。"""
        self._storage.close()

    def start_session(self, student_id: str, lesson_id: str, mode_name: str) -> str:
        """新建学习会话并返回唯一 session_id。

        Raises:
            KeyError: lesson_id 不在课程中，或 mode_name 不在 modes 映射中。
        """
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
            done=start_step.is_terminal,  # 支持“起点本身就是终点”的配置
            correct_count=0,
            wrong_count=0,
            pending_question=None,
            asked=(),
        )
        self._storage.create_session(initial_state)
        return session_id

    def state(self, session_id: str) -> SessionState:
        """读取会话当前已提交的状态；会话不存在时抛 KeyError。"""
        return self._storage.get_session(session_id)

    def history(self, session_id: str) -> list[Message]:
        """读取会话按顺序排列的完整对话历史；会话不存在时抛 KeyError。"""
        return self._storage.get_history(session_id)

    def _execute_tool(self, name: str, args: dict[str, Any], lesson: Lesson, work: _WorkingState) -> str:
        """在内存工作副本上执行单个工具，返回交回给模型的工具结果文本。"""
        if name == "explain":
            return lesson.content

        if name == "ask_question":
            if not lesson.questions:
                return "本节课暂无可用练习题。"
            # 按课程顺序轮流出题，全部出完后从第一题重新循环，计数跨步骤累计
            question = lesson.questions[len(work.asked) % len(lesson.questions)]
            work.pending_question = question.id  # 替换掉此前尚未作答的题
            work.asked.append(question.id)
            return _format_question(question)

        if name == "grade_answer":
            # 无待答题：没有任何状态副作用
            if work.pending_question is None:
                return "当前没有待回答的题目，无法判分。"
            raw_choice = args.get("choice") if isinstance(args, dict) else None
            # 缺少 choice / 非字符串 / 非 A–D：无副作用且保留当前待答题
            if not isinstance(raw_choice, str):
                return "选项无效，请提供字母 A、B、C 或 D。"
            choice = raw_choice.strip().upper()
            if choice not in _VALID_CHOICES:
                return f"选项 {raw_choice!r} 无效，请提供字母 A、B、C 或 D。"
            question = _find_question(lesson, work.pending_question)
            if question is None:
                work.pending_question = None
                return "待答题不存在。"
            # 有效判分：由代码严格比对答案并清空待答题
            work.pending_question = None
            correct_answer = question.answer.strip().upper()
            if choice == correct_answer:
                work.correct_count += 1
                return f"回答正确！你选择了 {choice}。"
            work.wrong_count += 1
            return f"回答错误。你选择了 {choice}，正确答案是 {correct_answer}。"

        return f"未知工具: {name}"

    def handle_message(self, session_id: str, text: str, client_msg_id: str | None = None) -> Reply:
        """处理学生发来的一句话，返回 Reply 并持久化状态与对话历史。

        Args:
            session_id: 目标会话 ID。
            text: 学生输入文本。
            client_msg_id: 可选幂等 ID；同一会话内重复发送直接返回上次缓存的 Reply。

        Returns:
            包含模型最终文本、处理后步骤、done 标记及已执行/被拒绝工具记录的 Reply。

        Raises:
            KeyError: session_id 不存在。
            TurnFailed: 模型调用抛异常，本轮一切状态与历史均不保存。
        """
        with session_lock(self._db_path, session_id):
            # 1. 加载当前已提交状态（不存在立即抛 KeyError）
            current = self._storage.get_session(session_id)

            # 2. 会话内幂等检查（在会话锁内检查，确保并发重复请求也只执行一次）
            if client_msg_id is not None:
                cached = self._storage.get_cached_reply(session_id, client_msg_id)
                if cached is not None:
                    return cached

            # 学生消息时间戳取自开始处理这一刻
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

            # 3. 组织发给模型的 messages：system + 最近历史 + 当前学生发言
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

            # 4. 工具调用循环：最多调用 max_tool_rounds 次模型
            for _ in range(self._max_tool_rounds):
                current_step = mode.steps[work.step]
                # 只传当前步骤允许的工具，且严格保持配置中的顺序
                tools = [TOOL_SPECS[tool_name] for tool_name in current_step.tools]
                # 若上一轮发生跳步，刷新 system prompt 同步最新步骤上下文
                messages[0] = {
                    "role": "system",
                    "content": _build_system_prompt(self._course, lesson, mode, work),
                }

                try:
                    response = self._llm.complete(messages, tools)
                except Exception as e:
                    # 直接抛出 TurnFailed，不落盘任何修改，实现天然回滚
                    raise TurnFailed(f"模型调用失败: {e}") from e

                reply_text = response.text
                if not response.tool_calls:
                    break

                # 按 llm.py 协议记录本轮 assistant 工具调用请求
                messages.append({
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "args": dict(tc.args)}
                        for tc in response.tool_calls
                    ],
                })

                # 逐个处理 tool_calls：前面工具引起跳步后，后面的调用按新步骤权限判定
                for tc in response.tool_calls:
                    active_step = mode.steps[work.step]
                    if tc.name not in active_step.tools:
                        rejected_tools.append(tc.name)
                        # 即使拒绝也必须补齐对应 tool_call_id 的 tool 消息，否则真实模型会报错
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

                    # 每执行完一个工具立即评估流转规则，进入新步骤时清零计数与待答题
                    next_step = _check_transition(active_step, tc.name, work)
                    if next_step is not None:
                        work.step = next_step
                        work.correct_count = 0
                        work.wrong_count = 0
                        work.pending_question = None
                # 若已达 max_tool_rounds 上限：最后一轮的工具已照常执行完毕，循环自然结束不再调模型

            # 5. 整轮成功：采集回复时间并一次性原子提交状态、历史和幂等缓存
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
