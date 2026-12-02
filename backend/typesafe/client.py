"""TypeSafe Jev engine adapters.

Two engines implement one protocol:

* ``TypeSafeJevEngine``  - the real remote System One service.
* ``SimulatedJevEngine`` - a deterministic local stand-in used only when no API
  key is configured, or when ``JEV_MODE=simulated``. Every answer it produces is
  labelled ``simulated`` end to end so it can never be mistaken for Jev output.

A failure of the live engine raises ``JevUnavailable``. Callers must surface
"decision support temporarily unavailable" and must not substitute the local
generative model for it.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from backend.obs.metrics import STAGE_JEV_DONE, STAGE_JEV_START, Metrics


class JevUnavailable(RuntimeError):
    """The live TypeSafe service could not be reached or refused the request."""


class JevValidationError(RuntimeError):
    """The request was rejected by TypeSafe with a validation error (HTTP 422)."""


class JevAnswer(BaseModel):
    question_id: str
    type: str
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    noul: float | None = None
    score: float | None = None
    legend: dict[str, str] | None = None
    probability_method: str = "direct"

    def probability_of(self, option: str) -> float:
        if not self.probabilities:
            return 0.0
        return float(self.probabilities.get(option, 0.0))

    def ranked(self, limit: int | None = None) -> list[tuple[str, float]]:
        if not self.probabilities:
            return []
        ranked = sorted(self.probabilities.items(), key=lambda item: item[1], reverse=True)
        return ranked[:limit] if limit else ranked


class JevOutcome(BaseModel):
    answers: dict[str, JevAnswer] = Field(default_factory=dict)
    model: str = "unknown"
    provider: str = "typesafe"
    simulated: bool = False
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    def answer(self, question_id: str) -> JevAnswer | None:
        return self.answers.get(question_id)

    def choice(self, question_id: str) -> str | None:
        answer = self.answers.get(question_id)
        return answer.choice if answer else None

    def noul(self, question_id: str, default: float = 0.0) -> float:
        answer = self.answers.get(question_id)
        if answer is None or answer.noul is None:
            return default
        return answer.noul

    def confidence(self, question_id: str, default: float = 0.0) -> float:
        answer = self.answers.get(question_id)
        if answer is None or answer.confidence is None:
            return default
        return answer.confidence

    def score(self, question_id: str, default: float = 0.0) -> float:
        answer = self.answers.get(question_id)
        if answer is None or answer.score is None:
            return default
        return answer.score


@runtime_checkable
class JevEngine(Protocol):
    name: str
    simulated: bool

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome: ...

    async def aclose(self) -> None: ...

    @property
    def available(self) -> bool: ...

    @property
    def last_error(self) -> str | None: ...


def _answer_kind(answer: Any) -> str | None:
    """Determine an answer's kind.

    The SDK's tagged structs encode ``type`` on the wire but do not expose it as
    an attribute, so the class name is the reliable discriminator. Plain
    dictionaries are also accepted for forward compatibility.
    """

    if isinstance(answer, Mapping):
        value = answer.get("type")
        return str(value) if value else None
    name = type(answer).__name__.lower()
    if name.endswith("answer"):
        name = name[: -len("answer")]
    return name or None


def _normalise_answers(raw: Mapping[str, Any]) -> dict[str, JevAnswer]:
    answers: dict[str, JevAnswer] = {}
    for question_id, answer in raw.items():
        kind = _answer_kind(answer)
        if kind == "choice":
            answers[question_id] = JevAnswer(
                question_id=question_id,
                type="choice",
                choice=getattr(answer, "choice", None),
                probabilities={
                    k: float(v) for k, v in (getattr(answer, "probabilities", None) or {}).items()
                },
                confidence=getattr(answer, "confidence", None),
            )
        elif kind == "score":
            raw_legend = getattr(answer, "legend", None) or {}
            legend = {str(k): str(v) for k, v in raw_legend.items()}
            answers[question_id] = JevAnswer(
                question_id=question_id,
                type="score",
                score=getattr(answer, "score", None),
                probabilities={
                    str(k): float(v) for k, v in (getattr(answer, "probabilities", None) or {}).items()
                },
                confidence=getattr(answer, "confidence", None),
                legend=legend,
            )
        elif kind == "noul":
            answers[question_id] = JevAnswer(
                question_id=question_id,
                type="noul",
                noul=getattr(answer, "noul", None),
            )
    return answers


class TypeSafeJevEngine:
    """Live adapter around the official TypeSafe Python SDK."""

    name = "typesafe"
    simulated = False

    def __init__(
        self,
        api_key: str,
        *,
        default_model: str = "jev-latest",
        metrics: Metrics | None = None,
        max_retries: int = 3,
        retry_timeout_s: float = 20.0,
        request_timeout_s: float = 30.0,
        base_url: str | None = None,
        transport: Any | None = None,
    ) -> None:
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

        self.default_model = default_model
        self._metrics = metrics
        self._client = AsyncTypeSafeClient(
            api_key=api_key,
            model=default_model,
            timeout=request_timeout_s,
            base_url=base_url,
            transport=transport,
            retry=RetryPolicy(
                max_retries=max_retries,
                backoff_initial=0.4,
                backoff_max=4.0,
                timeout=retry_timeout_s,
            ),
        )
        self._available = True
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome:
        from typesafe_sdk import (
            TypeSafeAPIConnectionError,
            TypeSafeAPIError,
            TypeSafeAPITimeoutError,
            TypeSafeAuthenticationError,
            TypeSafeError,
            TypeSafePermissionDeniedError,
            TypeSafeRateLimitError,
            TypeSafeUnprocessableEntityError,
        )

        if not questions:
            raise JevValidationError("no questions supplied")
        if not self._available:
            raise JevUnavailable(self._last_error or "TypeSafe engine unavailable")

        started = time.perf_counter()
        if self._metrics is not None:
            self._metrics.record(
                STAGE_JEV_START,
                duration_ms=None,
                question_count=len(questions),
                model=model or self.default_model,
            )
        try:
            response = await self._client.system_one(
                state=state,
                questions=dict(questions),
                model=model,
            )
        except TypeSafeAuthenticationError as error:
            self._available = False
            self._last_error = f"authentication failed: {error}"
            raise JevUnavailable(self._last_error) from error
        except TypeSafePermissionDeniedError as error:
            self._available = False
            self._last_error = f"permission denied: {error}"
            raise JevUnavailable(self._last_error) from error
        except TypeSafeUnprocessableEntityError as error:
            self._last_error = f"validation error: {error}"
            raise JevValidationError(self._last_error) from error
        except TypeSafeRateLimitError as error:
            self._last_error = f"rate limited after retries: {error}"
            raise JevUnavailable(self._last_error) from error
        except (TypeSafeAPIConnectionError, TypeSafeAPITimeoutError) as error:
            self._last_error = f"connection problem: {error}"
            raise JevUnavailable(self._last_error) from error
        except TypeSafeAPIError as error:
            self._last_error = f"api error {getattr(error, 'status', '?')}: {error}"
            raise JevUnavailable(self._last_error) from error
        except TypeSafeError as error:
            self._last_error = f"typeSafe error: {error}"
            raise JevUnavailable(self._last_error) from error
        finally:
            if self._metrics is not None:
                self._metrics.record(
                    STAGE_JEV_DONE,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    question_count=len(questions),
                )

        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        return JevOutcome(
            answers=_normalise_answers(response.answers),
            model=getattr(response, "model", model or self.default_model),
            provider="typesafe",
            simulated=False,
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "input_tokens", None) if usage else None,
            output_tokens=getattr(usage, "output_tokens", None) if usage else None,
        )

    async def list_models(self) -> list[dict[str, str]]:
        """List models available to the account, with their metadata."""

        response = await self._client.models.list()
        return [
            {
                "name": entry.name,
                "description": entry.description,
                "release_date": entry.release_date,
            }
            for entry in response.models
        ]

    async def aclose(self) -> None:
        await self._client.aclose()
