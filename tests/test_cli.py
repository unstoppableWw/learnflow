"""CLI 命令行单元测试：覆盖正常流程与各类错误场景（无 traceback）。"""
from __future__ import annotations

import os
import subprocess
import sys

from learnflow.cli import main


def test_cli_full_flow_start_say_state_history(tmp_path, capsys):
    db = str(tmp_path / "cli.db")

    # 1. start -> stdout 只有一行 session_id
    rc = main(["--db", db, "start", "s1", "cells", "course"])
    assert rc == 0
    out = capsys.readouterr()
    assert out.err == ""
    lines = out.out.strip().splitlines()
    assert len(lines) == 1
    sid = lines[0].strip()
    assert sid

    # 2. say -> 输出回复和当前步骤名 (practice)
    rc = main(["--db", db, "say", sid, "开始学习"])
    assert rc == 0
    out = capsys.readouterr()
    assert out.err == ""
    assert "practice" in out.out
    assert "细胞是生命的基本单位" in out.out

    # 3. state -> 显示当前状态
    rc = main(["--db", db, "state", sid])
    assert rc == 0
    out = capsys.readouterr()
    assert f"session_id: {sid}" in out.out
    assert "step: practice" in out.out
    assert "pending_question: cells-q1" in out.out

    # 4. history -> 显示学生与助手消息
    rc = main(["--db", db, "history", sid])
    assert rc == 0
    out = capsys.readouterr()
    assert "student: 开始学习" in out.out
    assert "assistant:" in out.out


def test_cli_error_cases_no_traceback(tmp_path, capsys, monkeypatch):
    db = str(tmp_path / "err.db")

    # 课程文件不存在
    rc = main(["--db", db, "--course", str(tmp_path / "no.json"), "start", "s1", "cells", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err

    # 学习方式目录不存在
    rc = main(["--db", db, "--modes", str(tmp_path / "no_dir"), "start", "s1", "cells", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err

    # 课程节不存在
    rc = main(["--db", db, "start", "s1", "bad_lesson", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "bad_lesson" in err and "Traceback" not in err

    # 学习方式不存在
    rc = main(["--db", db, "start", "s1", "cells", "bad_mode"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "bad_mode" in err and "Traceback" not in err

    # 会话不存在 (say / state / history)
    for cmd in (["say", "ghost", "hi"], ["state", "ghost"], ["history", "ghost"]):
        rc = main(["--db", db, *cmd])
        assert rc != 0
        err = capsys.readouterr().err
        assert "ghost" in err and "Traceback" not in err

    # --llm qwen 缺少 DASHSCOPE_API_KEY
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    rc = main(["--db", db, "--llm", "qwen", "start", "s1", "cells", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "DASHSCOPE_API_KEY" in err and "Traceback" not in err

    # 空学习方式目录
    empty_modes = tmp_path / "empty_modes"
    empty_modes.mkdir()
    rc = main(["--db", db, "--modes", str(empty_modes), "start", "s1", "cells", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err

    # 损坏的课程 JSON 文件
    bad_course = tmp_path / "bad_course.json"
    bad_course.write_text("{bad", encoding="utf-8")
    rc = main(["--db", db, "--course", str(bad_course), "start", "s1", "cells", "course"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err


def test_cli_handles_llm_turn_failure_without_traceback(tmp_path, capsys, monkeypatch):
    from learnflow import cli as cli_mod
    from learnflow.llm import DemoLLM

    db = str(tmp_path / "fail.db")
    assert main(["--db", db, "start", "s1", "cells", "course"]) == 0
    sid = capsys.readouterr().out.strip()

    monkeypatch.setattr(cli_mod, "_build_llm", lambda _kind: DemoLLM(fail_every=1))
    rc = main(["--db", db, "say", sid, "你好"])
    assert rc != 0
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err


def test_cli_subprocess_entrypoint(tmp_path):
    db = str(tmp_path / "sub.db")
    env = dict(os.environ)
    env.pop("DASHSCOPE_API_KEY", None)

    proc = subprocess.run(
        [sys.executable, "-m", "learnflow", "--db", db, "start", "s1", "cells", "course"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    sid = proc.stdout.strip()
    assert sid and "\n" not in sid

    # 测试无 key 调 qwen 的真实子进程退出码与无 traceback
    proc_err = subprocess.run(
        [sys.executable, "-m", "learnflow", "--db", db, "--llm", "qwen", "say", sid, "hi"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_err.returncode != 0
    assert "Traceback" not in proc_err.stderr
    assert "DASHSCOPE_API_KEY" in proc_err.stderr
