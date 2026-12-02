"""In-process async event bus used to push live updates to WebSocket clients."""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Any

_counter = itertools.count(1)


@dataclass(frozen=True)
class Event:
    type: str
    payload: dict[str, Any]
    seq: int = field(default_factory=lambda: next(_counter))
    at: float = field(default_factory=time.time)

    def envelope(self) -> dict[str, Any]:
        return {"type": self.type, "seq": self.seq, "at": self.at, "payload": self.payload}


class EventBus:
    """Fan-out pub/sub with bounded per-subscriber queues.

    Slow subscribers drop their oldest events rather than blocking the pipeline.
    """

    def __init__(self, queue_size: int = 500) -> None:
        self._subscribers: set[asyncio.Queue[Event]] = set()
        self._queue_size = queue_size

    def subscribe(self) -> asyncio.Queue[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        self._subscribers.discard(queue)

    def publish(self, event_type: str, **payload: Any) -> Event:
        event = Event(type=event_type, payload=payload)
        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:  # pragma: no cover - race guard
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # pragma: no cover - race guard
                pass
        return event
