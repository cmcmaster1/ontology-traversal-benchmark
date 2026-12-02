"""Local generative model adapter.

The rest of the application talks to ``LocalLLM`` and never to MLX, torch, or a
specific server. The default implementation speaks the OpenAI chat-completions
protocol, which is what the recommended local runtime exposes.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from backend.config import Settings
from backend.obs.metrics import STAGE_QWEN_DONE, STAGE_QWEN_START, STAGE_QWEN_WARM, Metrics


class LLMUnavailable(RuntimeError):
    """The local generative model could not be reached."""


@dataclass
class LLMResult:
    text: str = ""
    model: str = "unknown"
    provider: str = "local"
    simulated: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    time_to_first_token_ms: float | None = None
    total_ms: float = 0.0
    error: str | None = None
    # Prefix-cache instrumentation. `cached_tokens` is how many prompt tokens the
    # server served from its KV cache rather than recomputing.
    cached_tokens: int | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    tokens_per_second: float | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text)


@dataclass
class ChatMessage:
    role: str
    content: str


@runtime_checkable
class LocalLLM(Protocol):
    name: str
    simulated: bool

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResult: ...

    async def warm_prefix(self, messages: list[ChatMessage], *, timeout: float | None = None) -> bool:
        """Populate the server's KV cache for this prompt prefix.

        Returns True if a warmup was actually performed. Implementations may
        decline (for example when real work is in flight) and must never block
        real requests.
        """
        ...

    async def aclose(self) -> None: ...

    @property
    def available(self) -> bool: ...

    @property
    def last_error(self) -> str | None: ...

    @property
    def inflight(self) -> int:
        """Number of real (non-warmup) requests currently in flight."""
        ...


class OpenAICompatLLM:
    """Talks to any OpenAI-compatible local server (e.g. the bundled Qwen service)."""

    name = "qwen-local"
    simulated = False

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "local",
        timeout_s: float = 120.0,
        max_concurrency: int = 1,
        metrics: Metrics | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._metrics = metrics
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        # Warmups get their own single slot and yield to real work.
        self._warm_semaphore = asyncio.Semaphore(1)
        self._inflight = 0
        self._warmed = 0
        self._warm_skipped = 0
        self._last_cached_tokens = 0
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={"Authorization": f"Bearer {api_key}"},
        )
        self._available = True
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def warm_stats(self) -> dict[str, int]:
        return {
            "warmed": self._warmed,
            "skipped": self._warm_skipped,
            "inflight": self._inflight,
            "last_cached_tokens": self._last_cached_tokens,
        }

    async def warm_prefix(self, messages: list[ChatMessage], *, timeout: float | None = None) -> bool:
        """Pre-fill the KV cache for a prompt prefix.

        The prompt is submitted with a one-token budget so the server performs
        the expensive prefill and caches the resulting blocks; the single
        generated token is discarded. A warmup is skipped whenever real work is
        in flight, so it can never delay an answer.
        """

        if self.simulated:
            return False
        if self._inflight > 0:
            self._warm_skipped += 1
            return False
        if self._warm_semaphore.locked():
            self._warm_skipped += 1
            return False

        payload = {
            "model": self._model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "temperature": 0.0,
            "max_tokens": 1,
            "stream": False,
            "enable_thinking": False,
        }

        try:
            async with self._warm_semaphore:
                if self._inflight > 0:
                    self._warm_skipped += 1
                    return False
                response = await self._client.post(
                    "/chat/completions",
                    json=payload,
                    timeout=timeout or self._timeout_s,
                )
        except httpx.HTTPError as error:
            self._last_error = f"warmup failed: {error}"
            return False

        if response.status_code >= 400:
            self._last_error = f"warmup http {response.status_code}"
            return False

        body = response.json()
        timings = body.get("timings") or {}
        cached = timings.get("cache_n")
        if cached is not None:
            self._last_cached_tokens = int(cached)
        self._warmed += 1
        if self._metrics is not None:
            self._metrics.record(
                STAGE_QWEN_WARM,
                duration_ms=timings.get("prompt_ms"),
                prompt_tokens=(body.get("usage") or {}).get("prompt_tokens"),
                cached_tokens=cached,
            )
        return True

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get("/models", timeout=5.0)
            self._available = response.status_code < 500
        except httpx.HTTPError as error:
            self._available = False
            self._last_error = str(error)
        return self._available

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResult:
        raw_messages = [{"role": message.role, "content": message.content} for message in messages]
        return await self.complete_raw(
            raw_messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode, timeout=timeout
        )

    async def complete_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResult:
        """Send arbitrary chat content, including image parts for the vision path."""

        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            # Thinking is pinned off: this application never wants reasoning
            # tokens, and a warmup must not spend generation on them either.
            "enable_thinking": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        if self._metrics is not None:
            self._metrics.record(
                STAGE_QWEN_START,
                duration_ms=None,
                model=self._model,
                json_mode=json_mode,
                prompt_chars=sum(len(str(message.get("content", ""))) for message in messages),
            )

        try:
            async with self._semaphore:
                self._inflight += 1
                try:
                    response = await self._client.post(
                        "/chat/completions",
                        json=payload,
                        timeout=timeout or self._timeout_s,
                    )
                finally:
                    self._inflight -= 1
        except httpx.HTTPError as error:
            self._last_error = f"connection problem: {error}"
            total_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record(STAGE_QWEN_DONE, duration_ms=total_ms, error=self._last_error)
            raise LLMUnavailable(self._last_error) from error

        total_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            self._last_error = f"http {response.status_code}: {response.text[:200]}"
            if self._metrics is not None:
                self._metrics.record(STAGE_QWEN_DONE, duration_ms=total_ms, error=self._last_error)
            raise LLMUnavailable(self._last_error)

        body = response.json()
        usage = body.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        timings = body.get("timings") or {}
        choices = body.get("choices") or []
        text = ""
        if choices:
            message = choices[0].get("message") or {}
            text = message.get("content") or ""

        cached_tokens = timings.get("cache_n")
        if cached_tokens is None:
            cached_tokens = details.get("cached_tokens")
        if cached_tokens is not None:
            self._last_cached_tokens = int(cached_tokens)

        if self._metrics is not None:
            self._metrics.record(
                STAGE_QWEN_DONE,
                duration_ms=total_ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cached_tokens=cached_tokens,
                prefill_ms=timings.get("prompt_ms"),
                decode_ms=timings.get("predicted_ms"),
                tokens_per_second=timings.get("predicted_per_second"),
            )

        return LLMResult(
            text=text,
            model=body.get("model", self._model),
            provider="qwen-local",
            simulated=False,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_ms=total_ms,
            cached_tokens=int(cached_tokens) if cached_tokens is not None else None,
            prefill_ms=timings.get("prompt_ms"),
            decode_ms=timings.get("predicted_ms"),
            tokens_per_second=timings.get("predicted_per_second"),
        )


class SimulatedLLM:
    """Explicit, clearly-labelled stand-in. Only used when QWEN_MODE=simulated.

    It emits no clinical prose of its own. For rendering it returns an empty
    result so the deterministic template renderer is used instead, keeping the
    distinction between "a model said this" and "code assembled this" honest.
    """

    name = "simulated-local"
    simulated = True

    def __init__(self, *, metrics: Metrics | None = None) -> None:
        self._metrics = metrics
        self._available = True
        self._last_error: str | None = None
        self.calls: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def inflight(self) -> int:
        return 0

    @property
    def warm_stats(self) -> dict[str, int]:
        return {"warmed": 0, "skipped": 0, "inflight": 0, "last_cached_tokens": 0}

    async def warm_prefix(self, messages: list[ChatMessage], *, timeout: float | None = None) -> bool:
        del messages, timeout
        return False

    async def aclose(self) -> None:
        return None

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResult:
        started = time.perf_counter()
        self.calls.append({"messages": [m.__dict__ for m in messages], "json_mode": json_mode})
        text = self._scripted_json(messages)
        return LLMResult(
            text=text,
            model="simulated-local",
            provider="simulated",
            simulated=True,
            total_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def complete_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> LLMResult:
        self.calls.append({"messages": messages, "json_mode": json_mode})
        text = '{"facts": []}' if json_mode else ""
        return LLMResult(
            text=text,
            model="simulated-local",
            provider="simulated",
            simulated=True,
            total_ms=0.0,
        )

    @staticmethod
    def _scripted_json(messages: list[ChatMessage]) -> str:
        """Return the empty-but-valid shape for the prompt that was sent.

        The simulated adapter never invents clinical content; it only avoids
        producing malformed JSON so the surrounding validation paths are still
        exercised.
        """

        joined = " ".join(message.content for message in messages).lower()
        if '"facts"' in joined or "extract evidence" in joined:
            return '{"facts": []}'
        if '"candidates"' in joined:
            return '{"candidates": []}'
        if '"operations"' in joined:
            return '{"operations": [], "notes": "simulated reducer produced no operations"}'
        return "{}"


def build_llm(settings: Settings, *, metrics: Metrics | None = None) -> LocalLLM:
    if settings.qwen_mode == "simulated":
        return SimulatedLLM(metrics=metrics)
    return OpenAICompatLLM(
        settings.qwen_base_url,
        settings.qwen_model,
        api_key=settings.qwen_api_key,
        timeout_s=settings.qwen_timeout_s,
        max_concurrency=settings.qwen_max_concurrency,
        metrics=metrics,
    )
