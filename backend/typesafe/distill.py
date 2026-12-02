"""Decision log and training-data export.

Every decision this application makes is already a labelled example: this state,
this question, these options, this chosen option. That is exactly the JSONL format
the local one-pass scorers train on::

    {"context": "...", "options": ["..."], "label": 0}

``jevlike`` and ``jevbetter`` share that format, so one export serves both. This
closes the deployment loop:

1. run consultations with TypeSafe Jev present (Jev's answers are the labels);
2. export the decision log;
3. train a local scorer on it;
4. deploy with ``JEV_MODE=local`` and no patient context leaving the machine.

That is distillation of the *interface*, not of Jev's weights: it teaches a small
local model to answer the same typed questions the same way. Clinician corrections
are the better label where they exist, and override the model's choice.

Only Choice and Noul questions are exported. A Score is not a classification — its
"label" would be a rubric position, and rounding an expectation into a class would
invent a target that was never judged.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.typesafe.client import JevAnswer, JevEngine, JevOutcome

logger = logging.getLogger(__name__)


@dataclass
class DecisionRecord:
    question_id: str
    context: str
    options: list[str]
    option_texts: list[str]
    label: int
    chosen: str
    confidence: float
    probabilities: dict[str, float]
    provider: str
    label_source: str = "model"
    """``model`` for the engine's own choice, ``clinician`` for a human correction."""
    probability_method: str = "direct"
    state_version: int | None = None
    at: float = field(default_factory=time.time)

    def to_jsonl(self) -> dict[str, Any]:
        """The shared jevlike/jevbetter training shape.

        ``question_id`` is carried as an extra field. jevlike and jevbetter read the three
        required keys and ignore the rest, so the file stays trainable by either, while
        this application can break accuracy down by question family instead of reporting
        one aggregate number that hides where the failures are.
        """

        return {
            "context": self.context,
            "options": self.option_texts,
            "label": self.label,
            "question_id": self.question_id,
            "probability_method": self.probability_method,
        }

    def key(self) -> tuple[str, tuple[str, ...]]:
        return (self.context, tuple(self.option_texts))


class DecisionLog:
    """In-memory, deduplicated decision log with optional JSONL export."""

    def __init__(self, capacity: int = 20000) -> None:
        self._records: dict[tuple[str, tuple[str, ...]], DecisionRecord] = {}
        self._capacity = capacity
        self._overrides = 0

    def record(self, record: DecisionRecord) -> DecisionRecord:
        if len(self._records) >= self._capacity:
            oldest = min(self._records, key=lambda key: self._records[key].at)
            self._records.pop(oldest, None)
        existing = self._records.get(record.key())
        # A clinician correction must always win over a model choice for the same input.
        if existing is not None and (existing.label_source == "clinician" or record.label_source == "model"):
            return existing
        self._records[record.key()] = record
        return record

    def override(self, key: tuple[str, tuple[str, ...]], label: int) -> DecisionRecord | None:
        """Record a clinician correction for a decision."""

        existing = self._records.get(key)
        if existing is None:
            return None
        if not 0 <= label < len(existing.options):
            raise ValueError(f"label {label} is outside 0..{len(existing.options) - 1}")
        corrected = DecisionRecord(
            **{
                **asdict(existing),
                "label": label,
                "chosen": existing.options[label],
                "label_source": "clinician",
                "at": time.time(),
            }
        )
        self._records[key] = corrected
        self._overrides += 1
        return corrected

    def records(self, *, label_source: str | None = None, min_confidence: float = 0.0) -> list[DecisionRecord]:
        values = list(self._records.values())
        if label_source:
            values = [record for record in values if record.label_source == label_source]
        if min_confidence > 0:
            values = [record for record in values if record.confidence >= min_confidence]
        return sorted(values, key=lambda record: record.at)

    def stats(self) -> dict[str, Any]:
        records = list(self._records.values())
        by_source: dict[str, int] = {}
        by_provider: dict[str, int] = {}
        for record in records:
            by_source[record.label_source] = by_source.get(record.label_source, 0) + 1
            by_provider[record.provider] = by_provider.get(record.provider, 0) + 1
        confidences = [record.confidence for record in records]
        return {
            "decisions": len(records),
            "by_label_source": by_source,
            "by_provider": by_provider,
            "clinician_overrides": self._overrides,
            "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        }

    def to_jsonl(self, path: Path, *, label_source: str | None = None, min_confidence: float = 0.0) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.records(label_source=label_source, min_confidence=min_confidence)
        with path.open("w", encoding="utf-8") as handle:
            for record in rows:
                handle.write(json.dumps(record.to_jsonl(), ensure_ascii=False) + "\n")
        return len(rows)

    def clear(self) -> None:
        self._records.clear()


def choice_options(question: Any) -> tuple[list[str], list[str]]:
    """(labels, option texts) for a Choice question, or ([], []) otherwise."""

    criteria = question.get("criteria") if isinstance(question, Mapping) else getattr(question, "criteria", None)
    if not isinstance(criteria, Mapping):
        return [], []
    labels = list(criteria.keys())
    texts = [
        f"{label.replace('_', ' ')}: {criteria[label]}" if criteria[label] else label.replace("_", " ")
        for label in labels
    ]
    return labels, texts


class RecordingJevEngine:
    """Wraps any engine and records each decision as a potential training example.

    A wrapper rather than instrumentation inside each engine, so every engine —
    TypeSafe, the local scorer, the simulator — is recorded identically and no
    engine has to know that distillation exists.
    """

    def __init__(self, inner: JevEngine, log: DecisionLog, *, context_renderer: Any | None = None) -> None:
        self._inner = inner
        self._log = log
        self._render = context_renderer
        self._context_builder: Any | None = None
        self.name = inner.name
        self.simulated = inner.simulated

    @property
    def available(self) -> bool:
        return self._inner.available

    @property
    def last_error(self) -> str | None:
        return self._inner.last_error

    @property
    def log(self) -> DecisionLog:
        return self._log

    def __getattr__(self, name: str) -> Any:
        """Forward engine-specific attributes (backend_name, calibrated, stats, ...).

        The wrapper must be transparent: callers and the UI should not have to know
        whether a decision log is present.
        """

        return getattr(self._inner, name)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome:
        outcome = await self._inner.ask(state, questions, model=model, timeout=timeout)
        if self._render is None:
            return outcome
        rendered_state = self._render(state)
        for question_id, answer in outcome.answers.items():
            question = questions.get(question_id)
            if question is None:
                continue
            # The context recorded must match what the scorer would be given at
            # inference: the question's instructions followed by the state. Recording
            # the state alone made Noul rows unlearnable, because the subject of the
            # question appears nowhere else.
            context = self._build_context(rendered_state, question)
            record = self._to_record(question_id, question, answer, context, outcome)
            if record is not None:
                self._log.record(record)
        return outcome

    @staticmethod
    def _build_context(rendered_state: str, question: Any) -> str:
        try:
            from backend.typesafe.local_scorer import build_question_context

            instructions = (
                question.get("instructions") if isinstance(question, Mapping) else getattr(question, "instructions", None)
            )
            return build_question_context(rendered_state, instructions)
        except Exception:  # pragma: no cover - defensive
            return rendered_state

    def _to_record(
        self,
        question_id: str,
        question: Any,
        answer: JevAnswer,
        context: str,
        outcome: JevOutcome,
    ) -> DecisionRecord | None:
        question_type = (
            str(question.get("type", "")) if isinstance(question, Mapping) else type(question).__name__.lower()
        )

        if question_type == "choice" or answer.type == "choice":
            labels, texts = choice_options(question)
            if not labels or answer.choice is None or answer.choice not in labels:
                return None
            return DecisionRecord(
                question_id=question_id,
                context=context,
                options=labels,
                option_texts=texts,
                label=labels.index(answer.choice),
                chosen=answer.choice,
                confidence=float(answer.confidence or 0.0),
                probabilities=dict(answer.probabilities or {}),
                provider=outcome.provider,
                probability_method=answer.probability_method,
            )

        if question_type == "noul" or answer.type == "noul":
            if answer.noul is None:
                return None
            # A Noul is a two-option decision, so it trains as one.
            label = 0 if answer.noul >= 0.5 else 1
            probability = answer.noul if label == 0 else 1.0 - answer.noul
            return DecisionRecord(
                question_id=question_id,
                context=context,
                options=["true", "false"],
                option_texts=["true", "false"],
                label=label,
                chosen="true" if label == 0 else "false",
                confidence=float(probability),
                probabilities={"true": round(answer.noul, 4), "false": round(1.0 - answer.noul, 4)},
                provider=outcome.provider,
                probability_method=answer.probability_method,
            )

        # Score questions are deliberately not exported: see the module docstring.
        return None
