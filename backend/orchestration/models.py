"""Shared orchestration data models."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.clinical_state.models import ClinicalFact, TranscriptSegment


class ComponentStatus(BaseModel):
    name: str
    kind: Literal["local", "external"]
    available: bool
    detail: str | None = None
    mode: str | None = None


class DispositionAssessment(BaseModel):
    level: str = "insufficient_information"
    proposed_level: str | None = None
    label: str = "Insufficient information to assess urgency"
    probability: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)
    missing_information: str | None = None
    evidence: list[str] = Field(default_factory=list)
    source_fact_ids: list[str] = Field(default_factory=list)
    source_segment_ids: list[str] = Field(default_factory=list)
    confirmation_probability: float | None = None
    reason: str = ""
    state_version: int | None = None
    trace_id: str | None = None
    simulated: bool = False
    fired: bool = False


class Insight(BaseModel):
    id: str = Field(default_factory=lambda: f"insight_{uuid.uuid4().hex[:8]}")
    watcher_id: str
    title: str
    severity: Literal["info", "low", "moderate", "high", "critical"]
    summary: str
    jev_probability: float
    threshold: float
    confirmation_probability: float | None = None
    state_version: int | None = None
    source_fact_ids: list[str] = Field(default_factory=list)
    source_segment_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    status: Literal["new", "reviewed", "dismissed"] = "new"
    simulated: bool = False
    latency_ms: float | None = None
    created_at: float = Field(default_factory=time.time)


class CandidateView(BaseModel):
    disease_id: str
    name: str
    probability: float
    family: str | None = None
    summary: str = ""
    supporting: list[str] = Field(default_factory=list)
    against: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    beam_score: float | None = None
    ontology_path: list[str] = Field(default_factory=list)


class DiscriminatorView(BaseModel):
    feature: str
    label: str
    probability: float | None = None
    status: Literal["present", "absent", "uncertain", "unknown"] = "unknown"
    citations: list[str] = Field(default_factory=list)
    question_id: str | None = None


class Answer(BaseModel):
    id: str = Field(default_factory=lambda: f"answer_{uuid.uuid4().hex[:8]}")
    request: str
    intent: str
    intent_probabilities: dict[str, float] = Field(default_factory=dict)
    intent_ambiguous: bool = False
    rendered_text: str = ""
    rendered_by: Literal["qwen", "template", "none"] = "none"
    candidates: list[CandidateView] = Field(default_factory=list)
    discriminators: list[DiscriminatorView] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    strategy: str = "allocation"
    management: list[dict[str, Any]] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    specialty_allocation: list[dict[str, Any]] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    trace_ids: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    state_version: int | None = None
    intent_latency_ms: float | None = None
    jev_latency_ms: float | None = None
    qwen_latency_ms: float | None = None
    total_latency_ms: float = 0.0
    rounds: int = 0
    questions_asked: int = 0
    simulated: bool = False
    expanding: bool = False
    error: str | None = None
    created_at: float = Field(default_factory=time.time)


class ConsultationSnapshot(BaseModel):
    consultation_id: str
    version: int
    title: str
    started_at: float
    patients_note: str
    demographics: dict[str, Any]
    presenting_problem: str | None
    facts: dict[str, list[ClinicalFact]]
    transcript: list[TranscriptSegment]
    partial_transcript: str
    insights: list[Insight]
    disposition: DispositionAssessment | None = None
    answers: list[Answer]
    components: list[ComponentStatus]
    privacy: dict[str, Any]
    metrics_summary: dict[str, dict[str, float]]
    watchers: list[dict[str, Any]]
    case_mode: dict[str, Any] = Field(default_factory=dict)
    mode_history: list[dict[str, Any]] = Field(default_factory=list)
    mode_clinician_override: bool = False
