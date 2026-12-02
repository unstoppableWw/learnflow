"""时钟接口。已提供。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime:
        """返回带时区的当前时间。"""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)
