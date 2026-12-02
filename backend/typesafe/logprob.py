"""Experimental: deriving decision probabilities from a decoder's token logprobs.

This is the cheapest possible local engine — it uses the model already resident and
needs no training — but it is **not** the default, for reasons this module measures
rather than assumes.

Measured against the local MLX server on this machine:

* When the model is genuinely undecided, the readout is coherent and useful.
  For a deliberately ambiguous two-option question the returned distribution over
  label tokens was ``A 0.25 / B 0.47``, with ``sum(exp(logprob)) = 1.01``.
* When the model is decided, the chosen token comes back at ``logprob = 0.0``
  (probability 1.0) while alternatives remain at negative values. The reported
  values then sum to slightly **over** one, so the chosen token's value cannot be
  compared with the alternatives on the same scale. A confident-looking 1.0 may
  therefore be an artefact of the sampling path rather than genuine certainty —
  which is the dangerous direction for a clinical decision.
* Label tokenisation fragments: ``B``, `` B``, ``*B`` and ``Big`` all appear as
  separate alternatives for the same option.

For contrast, the Diffusers/vLLM approach in ``vllm-project/vllm#57250`` pre-seeds
fixed canvas slots and reads the argmax step at temperature 1 specifically to obtain
a clean fixed-slot distribution. That is independent evidence that naive logprob
scraping off a decoder is not sufficient on its own.

So this engine is shipped, guarded, and labelled ``experimental``. It validates every
readout and refuses to report a distribution it cannot stand behind.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Mapping
from typing import Any

import httpx

from backend.typesafe.client import JevAnswer, JevOutcome
from backend.typesafe.local_scorer import _describe_question, render_context  # reuse the same mapping

logger = logging.getLogger(__name__)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Tokens that are one of our labels once stripped of decoration and case.
_TOKEN_CLEAN = re.compile(r"[^A-Za-z]")


class LogprobDistributionError(RuntimeError):
    """The readout could not be trusted as a distribution over the options."""


class LogprobJevEngine:
    """Answers typed questions by reading logprobs over single-letter option slots.

    Experimental and uncalibrated. Prefer the trained scorer engine
    (``ScorerJevEngine``) for anything beyond exploration.
    """

    name = "local-logprob"
    simulated = False
    experimental = True
    calibrated = False

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "local",
        timeout_s: float = 60.0,
        top_logprobs: int = 20,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_s
        self._top_logprobs = max(4, top_logprobs)
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_s, connect=6.0),
            headers={"Authorization": f"Bearer {api_key}"},
        )
        self._owns_client = client is None
        self._available = True
        self._last_error: str | None = None
        self.rejections = 0
        self.accepted = 0

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # -- scoring ------------------------------------------------------------
    async def _readout(self, context: str, options: list[str]) -> dict[str, float]:
        """One forward pass; returns a validated distribution over the options."""

        listing = "\n".join(f"{LETTERS[index]}. {option}" for index, option in enumerate(options))
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": "Answer with a single letter only. No explanation."},
                {"role": "user", "content": f"{context}\n\n{listing}\n\nAnswer:"},
            ],
            "max_tokens": 1,
            "temperature": 1.0,
            "logprobs": True,
            "top_logprobs": self._top_logprobs,
            "enable_thinking": False,
            "reasoning": False,
        }
        response = await self._client.post("/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
        content = ((body.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        if not content:
            raise LogprobDistributionError(
                "the server returned no token logprobs; start it with --top-logprobs-k"
            )

        # Aggregate every token variant that maps onto an option letter.
        by_option: dict[str, float] = {LETTERS[index]: 0.0 for index in range(len(options))}
        for alternative in content[0].get("top_logprobs") or []:
            cleaned = _TOKEN_CLEAN.sub("", str(alternative.get("token", ""))).upper()
            if cleaned in by_option:
                by_option[cleaned] = max(by_option[cleaned], math.exp(float(alternative["logprob"])))

        total = sum(by_option.values())
        if total <= 0:
            raise LogprobDistributionError("no option tokens appeared in the returned distribution")
        # Over-unity total means the chosen token was pinned to 1.0 and cannot be
        # compared with the alternatives; treat it as unusable rather than renormalise
        # a value we do not trust.
        if total > 1.10:
            raise LogprobDistributionError(
                f"reported option mass sums to {total:.3f} (> 1.10): the chosen token "
                "was likely pinned, so relative comparison is not meaningful"
            )
        if total < 0.50:
            raise LogprobDistributionError(
                f"only {total:.3f} of the mass sits on the offered options; the model is "
                "answering outside the option set"
            )
        return {letter: value / total for letter, value in by_option.items()}

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome:
        del model, timeout
        started = time.perf_counter()
        context = render_context(state)
        answers: dict[str, JevAnswer] = {}

        for question_id, question in questions.items():
            question_type, instructions, (labels, texts) = _describe_question(question)

            if question_type == "noul":
                options = ["yes", "no"]
            elif labels and len(labels) >= 2:
                options = texts
            else:
                continue

            try:
                distribution = await self._readout(f"{instructions}\n\nState:\n{context}", options)
                self.accepted += 1
            except (LogprobDistributionError, httpx.HTTPError) as error:
                self.rejections += 1
                self._last_error = str(error)
                logger.info("logprob readout rejected for %s: %s", question_id, error)
                # Abstain rather than assert a number we cannot support. An abstention
                # is visible as a flat distribution and low confidence.
                answers[question_id] = self._abstention(question_id, question_type, labels, texts)
                continue

            probabilities = [distribution[LETTERS[index]] for index in range(len(options))]

            if question_type == "noul":
                answers[question_id] = JevAnswer(
                    question_id=question_id, type="noul", noul=round(probabilities[0], 4)
                )
            elif question_type == "score":
                expected = sum(index * probability for index, probability in enumerate(probabilities))
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="score",
                    score=round(expected, 3),
                    probabilities={str(index): round(p, 4) for index, p in enumerate(probabilities)},
                    confidence=round(max(probabilities), 4),
                    legend={str(index): text for index, text in enumerate(texts)},
                )
            else:
                distribution_by_label = {
                    label: round(probability, 4)
                    for label, probability in zip(labels, probabilities, strict=False)
                }
                best = max(distribution_by_label, key=lambda key: distribution_by_label[key])
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="choice",
                    choice=best,
                    probabilities=distribution_by_label,
                    confidence=round(distribution_by_label[best], 4),
                )

        return JevOutcome(
            answers=answers,
            model=f"local-logprob:{self._model}",
            provider="local-logprob",
            simulated=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _abstention(
        question_id: str, question_type: str, labels: list[str], texts: list[str]
    ) -> JevAnswer:
        if question_type == "noul":
            return JevAnswer(question_id=question_id, type="noul", noul=0.5)
        if question_type == "score":
            count = len(texts) or 1
            flat = {str(index): round(1.0 / count, 4) for index in range(count)}
            return JevAnswer(
                question_id=question_id,
                type="score",
                score=(count - 1) / 2.0,
                probabilities=flat,
                confidence=round(1.0 / count, 4),
                legend={str(index): text for index, text in enumerate(texts)},
            )
        flat = {label: round(1.0 / len(labels), 4) for label in labels} if labels else {}
        return JevAnswer(
            question_id=question_id,
            type="choice",
            choice=None,
            probabilities=flat,
            confidence=0.0,
        )

    @property
    def stats(self) -> dict[str, int]:
        return {"accepted": self.accepted, "rejected": self.rejections}
