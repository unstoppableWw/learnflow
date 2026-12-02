"""modes.load_mode 单元测试：覆盖所有合法场景与非法配置边界。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from learnflow.modes import ModeConfigError, Rule, load_mode


def test_load_sample_modes():
    course = load_mode("samples/modes/course.json")
    assert course.name == "course"
    assert course.start == "explain"
    assert course.steps["explain"].tools == ("explain",)
    assert course.steps["explain"].next == (Rule("after_tool", "explain", "practice"),)
    assert course.steps["done"].is_terminal is True
    assert course.steps["practice"].is_terminal is False

    pretest = load_mode(Path("samples/modes/pretest.json"))
    assert pretest.name == "pretest"
    assert pretest.start == "pretest"
    assert len(pretest.steps["pretest"].next) == 2
    assert pretest.steps["done"].is_terminal is True


def test_start_can_be_terminal():
    mode = load_mode({
        "name": "free",
        "start": "chat",
        "steps": {
            "chat": {"tools": [], "next": []},
        },
    })
    assert mode.start == "chat"
    assert mode.steps["chat"].is_terminal is True


def test_cycle_with_exit_is_allowed_and_extra_fields_ignored():
    mode = load_mode({
        "name": "loop_mode",
        "version": 1,
        "start": "quiz",
        "steps": {
            "quiz": {
                "description": "extra ignored",
                "tools": ["ask_question", "grade_answer"],
                "next": [
                    {"when": {"wrong_count": 1}, "to": "review", "note": "ignored"},
                    {"when": {"correct_count": 2}, "to": "done"},
                ],
            },
            "review": {
                "tools": ["explain"],
                "next": [
                    {"when": {"after_tool": "explain"}, "to": "quiz"},
                ],
            },
            "done": {"tools": [], "next": []},
        },
    })
    assert set(mode.steps.keys()) == {"quiz", "review", "done"}


def test_file_errors_and_invalid_json(tmp_path):
    with pytest.raises(ModeConfigError):
        load_mode(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ModeConfigError):
        load_mode(bad_json)

    not_obj = tmp_path / "list.json"
    not_obj.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ModeConfigError):
        load_mode(not_obj)

    with pytest.raises(ModeConfigError):
        load_mode(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("cfg", [
    {},
    {"name": "", "start": "a", "steps": {"a": {"tools": [], "next": []}}},
    {"name": "   ", "start": "a", "steps": {"a": {"tools": [], "next": []}}},
    {"name": 123, "start": "a", "steps": {"a": {"tools": [], "next": []}}},
    {"name": "m", "start": 1, "steps": {"a": {"tools": [], "next": []}}},
    {"name": "m", "start": "a", "steps": {}},
    {"name": "m", "start": "a", "steps": []},
    {"name": "m", "start": "missing", "steps": {"a": {"tools": [], "next": []}}},
    {"name": "m", "start": "a", "steps": {"a": "not_dict"}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": "explain", "next": []}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": [123], "next": []}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": [], "next": {}}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": ["explain"], "next": ["bad"]}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": ["explain"], "next": [{"to": "a"}]}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}}]}}},
    {"name": "m", "start": "a", "steps": {"a": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": 1}]}}},
])
def test_invalid_structure_raises(cfg):
    with pytest.raises(ModeConfigError):
        load_mode(cfg)


def test_unknown_tool_and_duplicate_tool():
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {"a": {"tools": ["unknown_tool"], "next": []}},
        })

    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {"a": {"tools": ["explain", "explain"], "next": []}},
        })


def test_rule_condition_validation():
    # target step does not exist
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {"a": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "ghost"}]}},
        })

    # empty when
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["explain"], "next": [{"when": {}, "to": "b"}]},
                "b": {"tools": [], "next": []},
            },
        })

    # multiple conditions in when
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {
                    "tools": ["explain", "grade_answer"],
                    "next": [{"when": {"after_tool": "explain", "correct_count": 1}, "to": "b"}],
                },
                "b": {"tools": [], "next": []},
            },
        })

    # unknown condition
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["explain"], "next": [{"when": {"time_spent": 10}, "to": "b"}]},
                "b": {"tools": [], "next": []},
            },
        })

    # after_tool not in step's tools
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["ask_question"], "next": [{"when": {"after_tool": "explain"}, "to": "b"}]},
                "b": {"tools": [], "next": []},
            },
        })


@pytest.mark.parametrize("cond", ["correct_count", "wrong_count"])
@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5, "1", None])
def test_count_condition_requires_positive_int_not_bool(cond, bad_val):
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["grade_answer"], "next": [{"when": {cond: bad_val}, "to": "b"}]},
                "b": {"tools": [], "next": []},
            },
        })


@pytest.mark.parametrize("cond", ["correct_count", "wrong_count"])
def test_count_condition_requires_grade_answer_tool(cond):
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["ask_question"], "next": [{"when": {cond: 1}, "to": "b"}]},
                "b": {"tools": [], "next": []},
            },
        })


def test_unreachable_step_and_dead_cycle():
    # unreachable island step
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": [], "next": []},
                "island": {"tools": [], "next": []},
            },
        })

    # no terminal step at all
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "b"}]},
                "b": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "a"}]},
            },
        })

    # has terminal, but a branch traps into a cycle that cannot reach terminal
    with pytest.raises(ModeConfigError):
        load_mode({
            "name": "m",
            "start": "a",
            "steps": {
                "a": {
                    "tools": ["grade_answer"],
                    "next": [
                        {"when": {"correct_count": 1}, "to": "done"},
                        {"when": {"wrong_count": 1}, "to": "trap1"},
                    ],
                },
                "trap1": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "trap2"}]},
                "trap2": {"tools": ["explain"], "next": [{"when": {"after_tool": "explain"}, "to": "trap1"}]},
                "done": {"tools": [], "next": []},
            },
        })
