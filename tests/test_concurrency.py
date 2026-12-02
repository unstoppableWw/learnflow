"""并发与多进程测试：同会话串行、历史严格配对、并发幂等、跨会话不互等。"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from learnflow.clock import SystemClock
from learnflow.engine import Engine
from learnflow.models import Course, LLMResponse, ToolCall
from learnflow.modes import load_mode


class SlowEchoQuizLLM:
    """在每次请求时休眠一小段时间并回显学生文本，可选调用 ask_question 以验证进度不丢。"""

    def __init__(self, delay: float, ask_question: bool = False, counter_cb=None):
        self.delay = delay
        self.ask_question = ask_question
        self.counter_cb = counter_cb

    def complete(self, messages, tools):
        if self.counter_cb is not None:
            self.counter_cb()
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user_text = messages[last_user]["content"]
        has_tool_result = any(m["role"] == "tool" for m in messages[last_user + 1:])
        time.sleep(self.delay)
        if self.ask_question and not has_tool_result and any(t["name"] == "ask_question" for t in tools):
            return LLMResponse(tool_calls=(ToolCall("tc-1", "ask_question", {}),))
        return LLMResponse(text=f"echo:{user_text}")


def _quiz_mode():
    return load_mode({
        "name": "quiz",
        "start": "practice",
        "steps": {
            "practice": {
                "tools": ["ask_question", "grade_answer"],
                "next": [{"when": {"correct_count": 99}, "to": "done"}],
            },
            "done": {"tools": [], "next": []},
        },
    })


def test_multithreaded_same_session_preserves_progress_and_pairing(tmp_path):
    db_path = tmp_path / "mt.db"
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    setup_engine = Engine(db_path, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid = setup_engine.start_session("s1", "cells", "quiz")
    setup_engine.close()

    n_threads = 6
    barrier = threading.Barrier(n_threads)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        eng = Engine(db_path, course, modes, SlowEchoQuizLLM(0.03, ask_question=True), SystemClock())
        try:
            barrier.wait()
            eng.handle_message(sid, f"msg-{idx}")
        except Exception as e:
            errors.append(e)
        finally:
            eng.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []

    check = Engine(db_path, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    state = check.state(sid)
    hist = check.history(sid)
    check.close()

    # 每条消息都出了一道题，进度不能丢
    assert len(state.asked) == n_threads
    assert len(hist) == 2 * n_threads

    # 每句学生的话后面紧跟它自己的回复
    seen_msgs = set()
    for i in range(n_threads):
        s_msg = hist[2 * i]
        a_msg = hist[2 * i + 1]
        assert s_msg.role == "student"
        assert a_msg.role == "assistant"
        assert a_msg.text == f"echo:{s_msg.text}"
        seen_msgs.add(s_msg.text)
    assert seen_msgs == {f"msg-{i}" for i in range(n_threads)}


def test_multithreaded_concurrent_idempotency_runs_once(tmp_path):
    db_path = tmp_path / "mt_idem.db"
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    setup_engine = Engine(db_path, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid = setup_engine.start_session("s1", "cells", "quiz")
    setup_engine.close()

    call_lock = threading.Lock()
    call_count = 0

    def inc():
        nonlocal call_count
        with call_lock:
            call_count += 1

    n_threads = 4
    barrier = threading.Barrier(n_threads)
    replies = []

    def worker() -> None:
        eng = Engine(db_path, course, modes, SlowEchoQuizLLM(0.08, counter_cb=inc), SystemClock())
        try:
            barrier.wait()
            replies.append(eng.handle_message(sid, "hello", client_msg_id="same-id"))
        finally:
            eng.close()

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert call_count == 1
    assert len(replies) == n_threads
    assert all(r == replies[0] for r in replies)

    check = Engine(db_path, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    assert len(check.history(sid)) == 2
    check.close()


def test_different_sessions_do_not_block_each_other_threads(tmp_path):
    db_path = tmp_path / "parallel.db"
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    setup_engine = Engine(db_path, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid_a = setup_engine.start_session("s1", "cells", "quiz")
    sid_b = setup_engine.start_session("s2", "cells", "quiz")
    setup_engine.close()

    a_entered = threading.Event()
    b_elapsed: list[float] = []

    class SignalingSlowLLM:
        def complete(self, messages, tools):
            a_entered.set()
            time.sleep(0.45)
            return LLMResponse(text="slow-a")

    def run_a():
        eng = Engine(db_path, course, modes, SignalingSlowLLM(), SystemClock())
        try:
            eng.handle_message(sid_a, "from-a")
        finally:
            eng.close()

    def run_b():
        assert a_entered.wait(timeout=3.0)
        eng = Engine(db_path, course, modes, SlowEchoQuizLLM(0.01), SystemClock())
        try:
            t0 = time.monotonic()
            r = eng.handle_message(sid_b, "from-b")
            b_elapsed.append(time.monotonic() - t0)
            assert r.text == "echo:from-b"
        finally:
            eng.close()

    ta = threading.Thread(target=run_a)
    tb = threading.Thread(target=run_b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()

    assert len(b_elapsed) == 1
    # 会话 B 不应等待会话 A 的 0.45s LLM 调用
    assert b_elapsed[0] < 0.25


# --- 多进程 worker（顶层函数以兼容 Windows spawn） ---

def _mp_worker_same_session(db_path_str: str, sid: str, msg: str, ready_q, go_ev) -> None:
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}
    eng = Engine(Path(db_path_str), course, modes, SlowEchoQuizLLM(0.1, ask_question=True), SystemClock())
    ready_q.put(msg)
    go_ev.wait(timeout=5.0)
    try:
        eng.handle_message(sid, msg)
    finally:
        eng.close()


def _mp_worker_idempotency(db_path_str: str, sid: str, client_msg_id: str, counter, ready_q, go_ev, out_q) -> None:
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    def inc():
        with counter.get_lock():
            counter.value += 1

    eng = Engine(Path(db_path_str), course, modes, SlowEchoQuizLLM(0.12, counter_cb=inc), SystemClock())
    ready_q.put("ok")
    go_ev.wait(timeout=5.0)
    try:
        reply = eng.handle_message(sid, "same-text", client_msg_id=client_msg_id)
        out_q.put(reply.text)
    finally:
        eng.close()


def _mp_worker_slow_session(db_path_str: str, sid: str, started_ev) -> None:
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    class SlowProcLLM:
        def complete(self, messages, tools):
            started_ev.set()
            time.sleep(0.5)
            return LLMResponse(text="slow-proc")

    eng = Engine(Path(db_path_str), course, modes, SlowProcLLM(), SystemClock())
    try:
        eng.handle_message(sid, "a")
    finally:
        eng.close()


def _mp_worker_fast_session(db_path_str: str, sid: str, started_ev, out_q) -> None:
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}
    started_ev.wait(timeout=5.0)
    eng = Engine(Path(db_path_str), course, modes, SlowEchoQuizLLM(0.01), SystemClock())
    try:
        t0 = time.monotonic()
        r = eng.handle_message(sid, "b")
        out_q.put((time.monotonic() - t0, r.text))
    finally:
        eng.close()


def test_multiprocess_same_session_and_idempotency_and_parallelism(tmp_path):
    ctx = mp.get_context("spawn")
    course = Course.load("samples/cell_biology.json")
    modes = {"quiz": _quiz_mode()}

    # 1. 多进程同会话并发发不同消息
    db1 = tmp_path / "mp_same.db"
    eng = Engine(db1, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid = eng.start_session("s1", "cells", "quiz")
    eng.close()

    ready_q = ctx.Queue()
    go_ev = ctx.Event()
    p1 = ctx.Process(target=_mp_worker_same_session, args=(str(db1), sid, "proc-1", ready_q, go_ev))
    p2 = ctx.Process(target=_mp_worker_same_session, args=(str(db1), sid, "proc-2", ready_q, go_ev))
    p1.start()
    p2.start()
    ready_q.get(timeout=10.0)
    ready_q.get(timeout=10.0)
    go_ev.set()
    p1.join(timeout=15.0)
    p2.join(timeout=15.0)
    assert p1.exitcode == 0 and p2.exitcode == 0

    check = Engine(db1, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    st = check.state(sid)
    hist = check.history(sid)
    check.close()
    assert len(st.asked) == 2
    assert len(hist) == 4
    assert hist[0].role == "student" and hist[1].role == "assistant" and hist[1].text == f"echo:{hist[0].text}"
    assert hist[2].role == "student" and hist[3].role == "assistant" and hist[3].text == f"echo:{hist[2].text}"
    assert {hist[0].text, hist[2].text} == {"proc-1", "proc-2"}

    # 2. 多进程同会话并发相同 client_msg_id 只执行一次
    db2 = tmp_path / "mp_idem.db"
    eng2 = Engine(db2, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid2 = eng2.start_session("s1", "cells", "quiz")
    eng2.close()

    counter = ctx.Value("i", 0)
    ready_q2 = ctx.Queue()
    go_ev2 = ctx.Event()
    out_q2 = ctx.Queue()
    q1 = ctx.Process(target=_mp_worker_idempotency, args=(str(db2), sid2, "cid-99", counter, ready_q2, go_ev2, out_q2))
    q2 = ctx.Process(target=_mp_worker_idempotency, args=(str(db2), sid2, "cid-99", counter, ready_q2, go_ev2, out_q2))
    q1.start()
    q2.start()
    ready_q2.get(timeout=10.0)
    ready_q2.get(timeout=10.0)
    go_ev2.set()
    q1.join(timeout=15.0)
    q2.join(timeout=15.0)
    assert q1.exitcode == 0 and q2.exitcode == 0
    assert counter.value == 1
    assert out_q2.get(timeout=5.0) == "echo:same-text"
    assert out_q2.get(timeout=5.0) == "echo:same-text"

    check2 = Engine(db2, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    assert len(check2.history(sid2)) == 2
    check2.close()

    # 3. 多进程不同会话互不等待
    db3 = tmp_path / "mp_parallel.db"
    eng3 = Engine(db3, course, modes, SlowEchoQuizLLM(0.0), SystemClock())
    sid_a = eng3.start_session("s1", "cells", "quiz")
    sid_b = eng3.start_session("s2", "cells", "quiz")
    eng3.close()

    started_ev = ctx.Event()
    out_q3 = ctx.Queue()
    pa = ctx.Process(target=_mp_worker_slow_session, args=(str(db3), sid_a, started_ev))
    pb = ctx.Process(target=_mp_worker_fast_session, args=(str(db3), sid_b, started_ev, out_q3))
    pa.start()
    pb.start()
    elapsed_b, reply_b = out_q3.get(timeout=10.0)
    pa.join(timeout=15.0)
    pb.join(timeout=15.0)
    assert pa.exitcode == 0 and pb.exitcode == 0
    assert reply_b == "echo:b"
    assert elapsed_b < 0.3
