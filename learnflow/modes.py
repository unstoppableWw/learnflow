"""学习方式配置的加载和静态校验。

本模块负责将 JSON 文件或 dict 格式的学习方式配置解析为强类型对象 `Mode`，
并在运行前拦截一切非法配置（结构错误、工具越权、孤岛步骤、无出口死循环等）。

调用示例::

    from learnflow.modes import load_mode, ModeConfigError

    # 1. 从 JSON 文件加载
    mode = load_mode("samples/modes/course.json")
    print(mode.name, mode.start, mode.steps["explain"].tools)

    # 2. 从字典动态加载（可用于自定义学习方式校验）
    custom = load_mode({
        "name": "quick_quiz",
        "start": "quiz",
        "steps": {
            "quiz": {
                "tools": ["ask_question", "grade_answer"],
                "next": [{"when": {"correct_count": 1}, "to": "done"}],
            },
            "done": {"tools": [], "next": []},
        },
    })

    # 3. 非法配置会抛出 ModeConfigError（继承自 ValueError）
    try:
        load_mode({"name": "", "start": "a", "steps": {}})
    except ModeConfigError as exc:
        print("配置不合法:", exc)
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import TOOL_SPECS

# 引擎支持的合法工具白名单，与 llm.TOOL_SPECS 保持单一事实来源
VALID_TOOLS: frozenset[str] = frozenset(TOOL_SPECS.keys())
# 依赖判分结果计数的条件类型（要求所在步骤必须拥有 grade_answer 工具）
COUNT_CONDITIONS: frozenset[str] = frozenset({"correct_count", "wrong_count"})
# 规则 when 字段允许的全部条件类型
VALID_CONDITIONS: frozenset[str] = frozenset({"after_tool", "correct_count", "wrong_count"})


class ModeConfigError(ValueError):
    """学习方式配置不合法。"""


@dataclass(frozen=True)
class Rule:
    """单条步骤流转规则：当 condition 满足 value 时，跳转到目标步骤 to。"""

    condition: str           # "after_tool" | "correct_count" | "wrong_count"
    value: Any
    to: str


@dataclass(frozen=True)
class Step:
    """学习方式中的一个步骤节点。"""

    name: str
    tools: tuple[str, ...]   # 本步骤允许模型调用的工具（严格保留配置顺序）
    next: tuple[Rule, ...]   # 按顺序求值的流转规则；为空表示终点步骤

    @property
    def is_terminal(self) -> bool:
        """next 为空的步骤即为终点（允许起点本身就是终点）。"""
        return len(self.next) == 0


@dataclass(frozen=True)
class Mode:
    """已通过静态校验的学习方式状态机定义。"""

    name: str
    start: str
    steps: dict[str, Step]


def _load_raw_config(source: dict | str | Path) -> dict[str, Any]:
    """统一读取 dict 或 JSON 文件路径，将 I/O 与 JSON 解析错误转为 ModeConfigError。"""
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
    """判断是否为正整数。

    关键注意点：Python 中 bool 是 int 的子类（isinstance(True, int) == True），
    必须显式排除 bool，防止 JSON 中的 true 被误当成整数 1。
    """
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _parse_step(step_name: str, raw_step: Any, all_step_names: set[str]) -> Step:
    """校验并解析单个步骤的工具白名单与流转规则（未列出的多余字段静默忽略）。"""
    if not isinstance(raw_step, dict):
        raise ModeConfigError(f"步骤 {step_name!r} 必须是对象")

    # 1. 校验 tools：必须是无重复的合法工具名字符串列表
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

    # 2. 校验 next：每条规则必须包含恰好一个合法条件的 when 和指向已有步骤的 to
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
            # 只有当前步骤允许调用该工具，after_tool 条件才可能被触发
            if not isinstance(val, str) or val not in seen_tools:
                raise ModeConfigError(
                    f"步骤 {step_name!r} 的 after_tool 条件工具 {val!r} 不在本步骤的 tools 中"
                )
        elif cond in COUNT_CONDITIONS:
            # 只有包含 grade_answer 工具，correct_count / wrong_count 才会增长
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
    """对步骤状态图执行两次 BFS 校验，确保流程既无孤岛也无死循环。

    - 正向 BFS（从 start 出发）：保证每个已定义步骤都可到达；
    - 反向 BFS（从所有终点出发沿逆向边）：保证每个步骤都存在通向至少一个终点的路径。
      注意：允许图中有环（如错题回流讲解再练），只要环上有出口通向终点即可通过。
    """
    # 1. 正向可达性检查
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

    # 2. 反向可达性检查（终止性保证）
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
    """加载并校验学习方式配置。

    Args:
        source: 原始配置 dict，或指向 JSON 文件的路径（str / Path）。

    Returns:
        校验通过的不可变 Mode 对象。

    Raises:
        ModeConfigError: 文件读取失败、JSON 语法错误、结构/条件非法或图不可达/不可终止。
    """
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
