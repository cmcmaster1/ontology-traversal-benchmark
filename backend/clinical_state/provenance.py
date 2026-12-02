"""Decision provenance.

Every surfaced suggestion keeps a record of which question was asked, what the
engine returned, which patient-state facts and transcript segments it rested on,
the ontology path taken, and how long each stage took.

This is an *application decision trace*: it records what the application did.
It is not, and does not claim to be, model chain-of-thought.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, Field

TraceKind = Literal[
    "intent",
    "mode",
    "fan_out",
    "allocation",
    "ontology",
    "candidate",
    "discriminator",
    "watcher",
    "disposition",
    "management",
    "evidence",
    "distillation",
    "answer",
    "retrieval",
    "reduction",
    "error",
]


class TraceRecord(BaseModel):
    id: str = Field(default_factory=lambda: f"trace_{uuid.uuid4().hex[:10]}")
    ts: float = Field(default_factory=time.time)
    kind: TraceKind
    label: str | None = None
    state_version: int | None = None

    request: str | None = None
    question_id: str | None = None
    question_type: str | None = None

    answer: str | float | bool | None = None
    noul: float | None = None
    score: float | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None

    source_fact_ids: list[str] = Field(default_factory=list)
    source_segment_ids: list[str] = Field(default_factory=list)

    ontology_path: list[str] = Field(default_factory=list)
    edge_probabilities: list[float] = Field(default_factory=list)
    beam_score: float | None = None
    candidate: str | None = None

    latency_ms: float | None = None
    jev_latency_ms: float | None = None
    total_latency_ms: float | None = None
    qwen_latency_ms: float | None = None

    provider: str | None = None
    simulated: bool = False
    error: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class TraceStore:
    """Bounded in-memory trace store plus per-session lookup."""

    def __init__(self, capacity: int = 4000) -> None:
        self._records: deque[TraceRecord] = deque(maxlen=capacity)

    def add(self, record: TraceRecord) -> TraceRecord:
        self._records.append(record)
        return record

    def recent(self, limit: int = 200) -> list[TraceRecord]:
        return list(self._records)[-limit:]

    def for_fact(self, fact_id: str) -> list[TraceRecord]:
        return [r for r in self._records if fact_id in r.source_fact_ids]

    def clear(self) -> None:
        self._records.clear()
