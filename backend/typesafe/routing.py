"""Intent routing.

Classifies the clinician's request into a task, keeps the full probability
distribution (not just the top label), and flags ambiguity instead of pretending
a low-confidence classification is certain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from backend.typesafe.client import JevEngine
from backend.typesafe.questions import INTENT_QUESTION_ID, intent_question
from backend.typesafe.thresholds import Thresholds


@dataclass
class IntentResult:
    intent: str
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    ambiguous: bool = False
    branches: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False
    error: str | None = None

    def summary(self) -> str:
        top = ", ".join(f"{name} {probability:.2f}" for name, probability in sorted(
            self.probabilities.items(), key=lambda item: item[1], reverse=True
        )[:3])
        return top


async def route_intent(
    engine: JevEngine,
    state: dict,
    request: str,
    thresholds: Thresholds,
) -> IntentResult:
    started = time.perf_counter()
    outcome = await engine.ask(state, {INTENT_QUESTION_ID: intent_question()})
    latency_ms = (time.perf_counter() - started) * 1000.0

    answer = outcome.answer(INTENT_QUESTION_ID)
    if answer is None or not answer.probabilities:
        return IntentResult(
            intent="other",
            ambiguous=True,
            latency_ms=latency_ms,
            jev_latency_ms=outcome.latency_ms,
            simulated=outcome.simulated,
            error="no intent answer returned",
        )

    ranked = answer.ranked()
    top_intent, top_probability = ranked[0]
    ambiguous = top_probability < thresholds.intent_ambiguous_below
    branches = [
        label
        for label, probability in ranked
        if probability >= thresholds.family_min_probability and probability > 0.05
    ][:2]

    return IntentResult(
        intent=top_intent,
        probabilities=answer.probabilities,
        confidence=answer.confidence or 0.0,
        ambiguous=ambiguous,
        branches=branches,
        latency_ms=latency_ms,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
    )
