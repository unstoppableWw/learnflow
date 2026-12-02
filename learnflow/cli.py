"""LearnFlow Lite 命令行入口。

命令格式::

    python -m learnflow [--db PATH] [--course FILE] [--modes DIR] [--llm demo|qwen] <命令>

常用调用示例::

    # 1. 新建会话（stdout 仅输出一行 session_id，方便脚本捕获）
    python -m learnflow start s1 cells course

    # 2. 发送学生消息（输出模型回复及当前步骤）
    python -m learnflow say <SESSION_ID> "开始学习"
    python -m learnflow say <SESSION_ID> "B"

    # 3. 查看会话状态与对话历史
    python -m learnflow state <SESSION_ID>
    python -m learnflow history <SESSION_ID>

    # 4. 切换通义千问模型（需先配置环境变量 DASHSCOPE_API_KEY）
    python -m learnflow --llm qwen say <SESSION_ID> "帮我讲讲细胞膜"

    # 5. 在 Python 代码或单元测试中直接调用
    from learnflow.cli import main
    exit_code = main(["--db", "test.db", "start", "s1", "cells", "course"])
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .clock import SystemClock
from .engine import Engine, TurnFailed
from .llm import DemoLLM, LLMClient, LLMError, QwenLLM
from .models import Course
from .modes import Mode, ModeConfigError, load_mode


class CLIError(Exception):
    """可预期的命令行业务错误：由 main() 统一转为友好的 stderr 提示和非零退出码，不打印 traceback。"""


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器，支持全局选项与 4 个子命令。"""
    parser = argparse.ArgumentParser(
        prog="python -m learnflow",
        description="LearnFlow Lite 学习方式引擎命令行工具",
    )
    parser.add_argument("--db", default="learnflow.db", help="数据库文件路径（默认: learnflow.db）")
    parser.add_argument(
        "--course",
        default="samples/cell_biology.json",
        help="课程 JSON 文件路径（默认: samples/cell_biology.json）",
    )
    parser.add_argument(
        "--modes",
        default="samples/modes",
        help="学习方式配置目录（默认: samples/modes）",
    )
    parser.add_argument(
        "--llm",
        choices=("demo", "qwen"),
        default="demo",
        help="使用的模型后端（默认: demo）",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="新建一个学习会话")
    p_start.add_argument("student", help="学生 ID")
    p_start.add_argument("lesson_id", help="课程节 ID")
    p_start.add_argument("mode", help="学习方式名称")

    p_say = sub.add_parser("say", help="向会话发送一条学生消息")
    p_say.add_argument("session_id", help="会话 ID")
    p_say.add_argument("text", help="学生说的话")

    p_state = sub.add_parser("state", help="查看会话当前状态")
    p_state.add_argument("session_id", help="会话 ID")

    p_history = sub.add_parser("history", help="查看会话对话历史")
    p_history.add_argument("session_id", help="会话 ID")

    return parser


def _load_course(path_str: str) -> Course:
    """加载课程 JSON 文件，将文件缺失或格式损坏转为清晰 CLIError。"""
    path = Path(path_str)
    if not path.is_file():
        raise CLIError(f"课程文件不存在: {path}")
    try:
        return Course.load(path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as e:
        raise CLIError(f"课程文件加载失败 ({path}): {e}") from e


def _load_modes_dir(dir_str: str) -> dict[str, Mode]:
    """扫描并校验 --modes 目录下所有 *.json 学习方式配置，禁止重名。"""
    modes_dir = Path(dir_str)
    if not modes_dir.is_dir():
        raise CLIError(f"学习方式目录不存在: {modes_dir}")
    json_files = sorted(modes_dir.glob("*.json"))
    if not json_files:
        raise CLIError(f"学习方式目录中没有找到 *.json 配置文件: {modes_dir}")
    modes: dict[str, Mode] = {}
    for file_path in json_files:
        try:
            mode = load_mode(file_path)
        except ModeConfigError as e:
            raise CLIError(f"学习方式配置不合法 ({file_path}): {e}") from e
        if mode.name in modes:
            raise CLIError(f"存在重名的学习方式配置: {mode.name!r} ({file_path})")
        modes[mode.name] = mode
    return modes


def _build_llm(kind: str) -> LLMClient:
    """按 --llm 参数构造模型客户端；qwen 缺少 DASHSCOPE_API_KEY 时立即给出友好提示。"""
    if kind == "demo":
        return DemoLLM()
    if kind == "qwen":
        try:
            return QwenLLM()
        except LLMError as e:
            raise CLIError(f"无法初始化 QwenLLM: {e}") from e
    raise CLIError(f"不支持的模型类型: {kind!r}")


def _run_command(args: argparse.Namespace) -> int:
    """执行已解析的单个子命令并返回进程退出码（0 表示成功）。"""
    course = _load_course(args.course)
    modes = _load_modes_dir(args.modes)
    llm = _build_llm(args.llm)

    engine = Engine(args.db, course, modes, llm, SystemClock())
    try:
        if args.command == "start":
            # 分别校验课节与学习方式，方便向用户精确指出哪一个不存在
            try:
                course.lesson(args.lesson_id)
            except KeyError as e:
                raise CLIError(f"课程节不存在: {args.lesson_id!r}") from e
            if args.mode not in modes:
                raise CLIError(f"学习方式不存在: {args.mode!r}（可用: {', '.join(sorted(modes))}）")
            session_id = engine.start_session(args.student, args.lesson_id, args.mode)
            # 约定仅输出单独一行 session_id，便于 shell 变量捕获
            print(session_id)
            return 0

        if args.command == "say":
            try:
                reply = engine.handle_message(args.session_id, args.text)
            except KeyError as e:
                raise CLIError(f"会话不存在: {args.session_id!r}") from e
            except TurnFailed as e:
                raise CLIError(f"处理消息失败: {e}") from e
            if reply.text:
                print(reply.text)
            status = f"[step: {reply.step}{' | done' if reply.done else ''}]"
            print(status)
            return 0

        if args.command == "state":
            try:
                st = engine.state(args.session_id)
            except KeyError as e:
                raise CLIError(f"会话不存在: {args.session_id!r}") from e
            print(f"session_id: {st.session_id}")
            print(f"student_id: {st.student_id}")
            print(f"lesson_id: {st.lesson_id}")
            print(f"mode: {st.mode}")
            print(f"step: {st.step}")
            print(f"done: {st.done}")
            print(f"correct_count: {st.correct_count}")
            print(f"wrong_count: {st.wrong_count}")
            print(f"pending_question: {st.pending_question or '-'}")
            print(f"asked: {', '.join(st.asked) if st.asked else '-'}")
            return 0

        if args.command == "history":
            try:
                msgs = engine.history(args.session_id)
            except KeyError as e:
                raise CLIError(f"会话不存在: {args.session_id!r}") from e
            if not msgs:
                print("(暂无对话记录)")
                return 0
            for m in msgs:
                print(f"[{m.at.isoformat()}] {m.role}: {m.text}")
            return 0

        raise CLIError(f"未知命令: {args.command!r}")
    finally:
        engine.close()


def main(argv: list[str] | None = None) -> int:
    """命令行主入口。

    Args:
        argv: 可选参数列表；为 None 时默认读取 sys.argv[1:]。

    Returns:
        整数退出码（0 表示成功，非零表示失败）。捕获 argparse 的 SystemExit 以方便单测直接调用。
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1

    try:
        return _run_command(args)
    except CLIError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, ValueError, KeyError, LLMError, TurnFailed, ModeConfigError) as e:
        # 兜底捕获所有可预期运行时异常，确保不向终端打印 traceback
        print(f"错误: {e}", file=sys.stderr)
        return 1
