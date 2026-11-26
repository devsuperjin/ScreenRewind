"""Monotonic capture scheduling and a bounded, drop-oldest frame queue."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ScheduleStats:
    ticks: int = 0
    missed_ticks: int = 0
    last_tick_monotonic: float | None = None


class CaptureScheduler:
    """Yields ticks on a fixed monotonic schedule without unbounded backlog."""

    def __init__(self, interval_seconds: float, *, clock=time.monotonic) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.interval = float(interval_seconds)
        self.clock = clock
        self.stats = ScheduleStats()

    async def ticks(self, stop: asyncio.Event):
        next_deadline = self.clock()
        while not stop.is_set():
            now = self.clock()
            if now < next_deadline:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=next_deadline - now)
                    return
                except asyncio.TimeoutError:
                    pass
            else:
                # Do not accumulate a backlog: skip missed slots.
                behind = int((now - next_deadline) // self.interval)
                if behind > 0:
                    self.stats.missed_ticks += behind
                    next_deadline += behind * self.interval
            if stop.is_set():
                return
            self.stats.ticks += 1
            self.stats.last_tick_monotonic = self.clock()
            next_deadline += self.interval
            yield


class BoundedFrameQueue:
    """Bounded queue that drops the oldest *normal* frame when saturated."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._items: deque = deque()
        self._condition = asyncio.Condition()
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._items)

    async def put(self, item) -> bool:
        """Enqueue; returns False when an older item was dropped."""
        async with self._condition:
            dropped = False
            while len(self._items) >= self.max_size:
                self._items.popleft()
                self.dropped += 1
                dropped = True
            self._items.append(item)
            self._condition.notify()
            return not dropped

    async def get(self):
        async with self._condition:
            while not self._items:
                await self._condition.wait()
            return self._items.popleft()

    def wake_all(self) -> None:
        async def _notify() -> None:
            async with self._condition:
                self._condition.notify_all()

        asyncio.create_task(_notify())

    def qsize(self) -> int:
        return len(self._items)
