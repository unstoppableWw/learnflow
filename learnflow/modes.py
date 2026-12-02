"""学习方式配置的加载和检查。

Mode / Step / Rule 的字段可以换成你自己的设计；我们的测试只通过 load_mode 和 Engine 使用它们。
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import TOOL_SPECS

VALID_TOOLS: frozenset[str] = frozenset(TOOL_SPECS.keys())
COUNT_CONDITIONS: frozenset[str] = frozenset({"correct_count", "wrong_count"})
VALID_CONDITIONS: frozenset[str] = frozenset({"after_tool", "correct_count", "wrong_count"})


class ModeConfigError(ValueError):
    """学习方式配置不合法。"""


@dataclass(frozen=True)
class Rule:
    condition: str           # "after_tool" | "correct_count" | "wrong_count"
    value: Any
    to: str


@dataclass(frozen=True)
class Step:
    name: str
    tools: tuple[str, ...]
    next: tuple[Rule, ...]

    @property
    def is_terminal(self) -> bool:
        return len(self.next) == 0


@dataclass(frozen=True)
class Mode:
    name: str
    start: str
    steps: dict[str, Step]


def _load_raw_config(source: dict | str | Path) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise ModeConfigError(f"无法读取学习方式配置文件 {path}: {e}") from e
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ModeConfigError(f"学习方式配置 JSON 解析失败 {path}: {e}") from e
        if not isinstance(data, dict):
            raise ModeConfigError("学习方式配置顶层必须是 JSON 对象")
        return data
    raise ModeConfigError(f"不支持的配置来源类型: {type(source).__name__}")


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _parse_step(step_name: str, raw_step: Any, all_step_names: set[str]) -> Step:
    if not isinstance(raw_step, dict):
        raise ModeConfigError(f"步骤 {step_name!r} 必须是对象")

    if "tools" not in raw_step or not isinstance(raw_step["tools"], list):
        raise ModeConfigError(f"步骤 {step_name!r} 的 tools 必须是字符串列表")

    tools_list: list[str] = []
    seen_tools: set[str] = set()
    for tool in raw_step["tools"]:
        if not isinstance(tool, str):
            raise ModeConfigError(f"步骤 {step_name!r} 的 tools 元素必须是字符串")
        if tool not in VALID_TOOLS:
            raise ModeConfigError(f"步骤 {step_name!r} 包含未知工具: {tool!r}")
        if tool in seen_tools:
            raise ModeConfigError(f"步骤 {step_name!r} 包含重复工具: {tool!r}")
        seen_tools.add(tool)
        tools_list.append(tool)

    if "next" not in raw_step or not isinstance(raw_step["next"], list):
        raise ModeConfigError(f"步骤 {step_name!r} 的 next 必须是列表")

    rules: list[Rule] = []
    for idx, raw_rule in enumerate(raw_step["next"]):
        if not isinstance(raw_rule, dict):
            raise ModeConfigError(f"步骤 {step_name!r} 的第 {idx} 条规则必须是对象")
        when = raw_rule.get("when")
        to = raw_rule.get("to")
        if not isinstance(when, dict):
            raise ModeConfigError(f"步骤 {step_name!r} 的第 {idx} 条规则缺少 when 对象")
        if not isinstance(to, str):
            raise ModeConfigError(f"步骤 {step_name!r} 的第 {idx} 条规则缺少字符串字段 to")
        if to not in all_step_names:
            raise ModeConfigError(f"步骤 {step_name!r} 的目标步骤不存在: {to!r}")
        if len(when) != 1:
            raise ModeConfigError(f"步骤 {step_name!r} 的第 {idx} 条规则 when 必须恰好包含一个条件")

        cond, val = next(iter(when.items()))
        if cond not in VALID_CONDITIONS:
            raise ModeConfigError(f"步骤 {step_name!r} 包含未知条件: {cond!r}")

        if cond == "after_tool":
            if not isinstance(val, str) or val not in seen_tools:
                raise ModeConfigError(
                    f"步骤 {step_name!r} 的 after_tool 条件工具 {val!r} 不在本步骤的 tools 中"
                )
        elif cond in COUNT_CONDITIONS:
            if not _is_positive_int(val):
                raise ModeConfigError(
                    f"步骤 {step_name!r} 的 {cond} 条件必须是正整数，实际为 {val!r}"
                )
            if "grade_answer" not in seen_tools:
                raise ModeConfigError(
                    f"步骤 {step_name!r} 使用了 {cond} 条件，但 tools 中缺少 'grade_answer'"
                )

        rules.append(Rule(condition=cond, value=val, to=to))

    return Step(name=step_name, tools=tuple(tools_list), next=tuple(rules))


def _validate_graph(start: str, steps: dict[str, Step]) -> None:
    # 1. 正向可达性：从起点出发必须能到达所有步骤
    reachable: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        cur = queue.popleft()
        for rule in steps[cur].next:
            if rule.to not in reachable:
                reachable.add(rule.to)
                queue.append(rule.to)

    unreachable = set(steps.keys()) - reachable
    if unreachable:
        raise ModeConfigError(f"存在从起点 {start!r} 不可达的步骤: {sorted(unreachable)}")

    # 2. 反向可达性：所有步骤必须都能走到至少一个终点
    terminals = {name for name, step in steps.items() if step.is_terminal}
    if not terminals:
        raise ModeConfigError("配置中没有终点步骤（next 为空的步骤）")

    reverse_edges: dict[str, list[str]] = {name: [] for name in steps}
    for name, step in steps.items():
        for rule in step.next:
            reverse_edges[rule.to].append(name)

    can_finish: set[str] = set(terminals)
    rev_queue: deque[str] = deque(terminals)
    while rev_queue:
        cur = rev_queue.popleft()
        for prev in reverse_edges[cur]:
            if prev not in can_finish:
                can_finish.add(prev)
                rev_queue.append(prev)

    dead_ends = set(steps.keys()) - can_finish
    if dead_ends:
        raise ModeConfigError(f"存在无法到达任何终点的步骤: {sorted(dead_ends)}")


def load_mode(source: dict | str | Path) -> Mode:
    """source 是 dict 或 JSON 文件路径。配置不合法时抛 ModeConfigError。"""
    raw = _load_raw_config(source)

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ModeConfigError("配置字段 name 必须是非空字符串")

    start = raw.get("start")
    if not isinstance(start, str):
        raise ModeConfigError("配置字段 start 必须是字符串")

    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, dict) or len(raw_steps) == 0:
        raise ModeConfigError("配置字段 steps 必须是非空对象")

    for step_name in raw_steps:
        if not isinstance(step_name, str) or not step_name:
            raise ModeConfigError(f"步骤名必须是非空字符串: {step_name!r}")

    all_step_names = set(raw_steps.keys())
    if start not in all_step_names:
        raise ModeConfigError(f"起始步骤不存在: {start!r}")

    steps: dict[str, Step] = {}
    for step_name, raw_step in raw_steps.items():
        steps[step_name] = _parse_step(step_name, raw_step, all_step_names)

    _validate_graph(start, steps)
    return Mode(name=name, start=start, steps=steps)
