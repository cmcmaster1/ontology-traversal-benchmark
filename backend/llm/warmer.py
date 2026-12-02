"""Prefix-cache warming.

The local runtime caches the KV blocks of a prompt prefix (automatic prefix
caching). Pre-filling the stable part of a prompt therefore makes the next real
request's prefill nearly free — measured at ~3.2 s to ~0.3 s on a ~2k-token
prompt on this machine.

This class decides *when* to warm:

* only after the state has changed, never on every token;
* debounced, so a burst of state updates produces one warmup;
* coalesced, so only the most recent prefix is warmed;
* skipped entirely while a real request is in flight, so warming can never delay
  an answer.

Nothing here blocks the clinical path: a warmup is opportunistic work that runs
between real requests.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from backend.llm.client import ChatMessage, LocalLLM
from backend.obs.metrics import Metrics

logger = logging.getLogger(__name__)


@dataclass
class WarmRequest:
    key: str
    messages: list[ChatMessage] = field(default_factory=list)


class PrefixWarmer:
    """Background prefix-cache warmer."""

    def __init__(
        self,
        llm: LocalLLM,
        *,
        debounce_seconds: float = 0.8,
        enabled: bool = True,
        metrics: Metrics | None = None,
    ) -> None:
        self._llm = llm
        self._debounce = max(0.0, debounce_seconds)
        self._enabled = enabled
        self._metrics = metrics
        self._pending: WarmRequest | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._warmed = 0
        self._coalesced = 0
        self._skipped = 0
        self._failures = 0
        self._last_warmed_key: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled and not getattr(self._llm, "simulated", False)

    def start(self) -> None:
        if not self.enabled or self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._worker(), name="prefix-warmer")

    def schedule(self, key: str, messages: list[ChatMessage]) -> None:
        """Request a warmup of this prefix. The most recent request wins."""

        if not self.enabled:
            return
        if self._pending is not None and self._pending.key != key:
            self._coalesced += 1
        self._pending = WarmRequest(key=key, messages=messages)
        if not self._running:
            self.start()

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # pragma: no cover - teardown
                pass
            self._task = None

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "warmed": self._warmed,
            "coalesced": self._coalesced,
            "skipped": self._skipped,
            "failures": self._failures,
            "last_warmed_key": self._last_warmed_key,
            "client": self._llm.warm_stats,
        }

    async def _worker(self) -> None:
        while self._running:
            try:
                if self._pending is None:
                    await asyncio.sleep(0.25)
                    continue
                request = self._pending
                if self._debounce:
                    await asyncio.sleep(self._debounce)
                # Re-read: a newer state may have superseded this one while we slept.
                request = self._pending
                if request is None:
                    continue

                # Real work is in flight, so a warmup would compete for the GPU
                # and delay an answer. Keep the request pending and retry, rather
                # than dropping it: the point of warming is to use idle time.
                if self._llm.inflight > 0:
                    self._skipped += 1
                    await asyncio.sleep(0.3)
                    continue

                if request.key == self._last_warmed_key:
                    self._pending = None
                    continue

                warmed = await self._llm.warm_prefix(request.messages)
                if warmed:
                    self._warmed += 1
                    self._last_warmed_key = request.key
                else:
                    self._skipped += 1
                self._pending = None
            except asyncio.CancelledError:  # pragma: no cover - shutdown
                return
            except Exception as error:  # pragma: no cover - defensive
                self._failures += 1
                logger.debug("prefix warmup failed: %s", error)
                self._pending = None
                await asyncio.sleep(0.5)
