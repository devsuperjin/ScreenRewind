"""Time helpers. Storage is always UTC epoch milliseconds; UI renders local time."""

from __future__ import annotations

import time
from datetime import datetime, timedelta


def now_ms() -> int:
    return int(time.time() * 1000)


def monotonic() -> float:
    return time.monotonic()


def to_datetime_local(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0)


def format_local(ms: int) -> str:
    return to_datetime_local(ms).strftime("%Y-%m-%d %H:%M:%S")


def day_bounds_ms(day: datetime) -> tuple[int, int]:
    """Return [start, end) of the local calendar day containing ``day``."""
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def current_day_bounds_ms() -> tuple[int, int]:
    return day_bounds_ms(datetime.now())
