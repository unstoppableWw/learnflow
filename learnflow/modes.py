"""学习方式配置的加载和检查。待实现。

Mode / Step / Rule 的字段可以换成你自己的设计；我们的测试只通过 load_mode 和 Engine 使用它们。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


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


@dataclass(frozen=True)
class Mode:
    name: str
    start: str
    steps: dict[str, Step]


def load_mode(source: dict | str | Path) -> Mode:
    """source 是 dict 或 JSON 文件路径。配置不合法时抛 ModeConfigError。"""
    raise NotImplementedError
