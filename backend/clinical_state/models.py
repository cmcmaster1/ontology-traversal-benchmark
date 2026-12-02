"""Clinical state domain models.

Design rules encoded here:

* A fact is either reported, objectively documented, or inferred. Inferred facts
  are a separate, rare origin and are labelled in the UI.
* ``absent`` is only ever recorded when someone explicitly said or documented
  that a feature is absent. Omission from the transcript is represented by the
  fact simply not existing, never by ``status="absent"``.
* Every fact keeps the transcript segment ids and source type it came from.
"""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

FactStatus = Literal["present", "absent", "uncertain", "historical", "resolved"]
FactOrigin = Literal["statement", "objective", "inferred"]
SourceType = Literal[
    "patient_report",
    "clinician_statement",
    "clinical_exam",
    "pathology",
    "imaging",
    "medication_list",
    "prior_record",
    "document_image",
    "inferred",
]
Speaker = Literal["clinician", "patient", "unknown"]


class FactSection(StrEnum):
    symptoms = "symptoms"
    examination = "examination"
    diagnoses = "diagnoses"
    medications = "medications"
    allergies = "allergies"
    pathology = "pathology"
    imaging = "imaging"
    relevant_history = "relevant_history"
    current_assessment = "current_assessment"
    unresolved_questions = "unresolved_questions"


# A kind prefix routes a fact to a default section. The reducer may override it.
DEFAULT_SECTION_BY_PREFIX: tuple[tuple[str, FactSection], ...] = (
    ("medication", FactSection.medications),
    ("allergy", FactSection.allergies),
    ("pathology", FactSection.pathology),
    ("lab", FactSection.pathology),
    ("imaging", FactSection.imaging),
    ("exam", FactSection.examination),
    ("diagnosis", FactSection.diagnoses),
    ("history", FactSection.relevant_history),
    ("assessment", FactSection.current_assessment),
    ("question", FactSection.unresolved_questions),
)

OBJECTIVE_SOURCE_TYPES: frozenset[str] = frozenset(
    {"clinical_exam", "pathology", "imaging", "medication_list", "prior_record"}
)


# When a kind carries no recognised namespace, the source type is the reliable
# signal for where the fact belongs. A VLM that returns "c_reactive_protein" rather
# than "pathology.crp" is still reporting pathology, and filing it under symptoms
# would misrepresent it in the clinician's view.
SECTION_BY_SOURCE_TYPE: dict[str, FactSection] = {
    "pathology": FactSection.pathology,
    "imaging": FactSection.imaging,
    "medication_list": FactSection.medications,
    "clinical_exam": FactSection.examination,
    "prior_record": FactSection.relevant_history,
}


def default_section_for_kind(kind: str, source_type: str | None = None) -> FactSection:
    for prefix, section in DEFAULT_SECTION_BY_PREFIX:
        if kind.startswith(prefix):
            return section
    if source_type and source_type in SECTION_BY_SOURCE_TYPE:
        return SECTION_BY_SOURCE_TYPE[source_type]
    return FactSection.symptoms


def default_origin_for_source(source_type: str) -> FactOrigin:
    if source_type in OBJECTIVE_SOURCE_TYPES:
        return "objective"
    if source_type == "inferred":
        return "inferred"
    return "statement"


class TranscriptSegment(BaseModel):
    """One finalised or in-progress piece of speech."""

    id: str
    start_s: float
    end_s: float
    text: str
    final: bool
    speaker: Speaker = "unknown"
    source: Literal["asr", "edited"] = "asr"
    original_text: str | None = None
    created_at: float = Field(default_factory=time.time)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


class ClinicalFact(BaseModel):
    """A single piece of clinical state with full provenance."""

    id: str = Field(default_factory=lambda: f"fact_{uuid.uuid4().hex[:10]}")
    kind: str
    label: str | None = None
    value: Any = None
    unit: str | None = None
    status: FactStatus = "present"
    temporality: str | None = None
    source_type: SourceType
    source_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    origin: FactOrigin = "statement"
    section: FactSection | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return min(1.0, max(0.0, float(value)))

    @model_validator(mode="after")
    def _fill_derived_fields(self) -> ClinicalFact:
        if self.section is None:
            self.section = default_section_for_kind(self.kind, self.source_type)
        if self.label is None:
            self.label = self.kind.replace("_", " ")
        return self

    def display_value(self) -> str:
        if self.value is None:
            return self.status
        if isinstance(self.value, dict):
            parts = [f"{k.replace('_', ' ')} {v}" for k, v in self.value.items() if v not in (None, "", [])]
            return ", ".join(parts) if parts else str(self.status)
        if isinstance(self.value, bool):
            return "yes" if self.value else "no"
        return f"{self.value}{' ' + self.unit if self.unit else ''}"


class Demographics(BaseModel):
    age: int | None = None
    sex: str | None = None
    age_band: str | None = None

    def summary(self) -> str:
        if self.age is not None and self.sex:
            return f"{self.age}-year-old {self.sex}"
        if self.age is not None:
            return f"age {self.age}"
        if self.age_band and self.sex:
            return f"{self.age_band} {self.sex}"
        return "unknown demographics"


class PatientState(BaseModel):
    """The compact structured state used by every decision engine."""

    version: int = 1
    demographics: Demographics = Field(default_factory=Demographics)
    presenting_problem: str | None = None
    symptoms: list[ClinicalFact] = Field(default_factory=list)
    examination: list[ClinicalFact] = Field(default_factory=list)
    diagnoses: list[ClinicalFact] = Field(default_factory=list)
    medications: list[ClinicalFact] = Field(default_factory=list)
    allergies: list[ClinicalFact] = Field(default_factory=list)
    pathology: list[ClinicalFact] = Field(default_factory=list)
    imaging: list[ClinicalFact] = Field(default_factory=list)
    relevant_history: list[ClinicalFact] = Field(default_factory=list)
    current_assessment: list[ClinicalFact] = Field(default_factory=list)
    unresolved_questions: list[ClinicalFact] = Field(default_factory=list)
    recent_transcript: list[TranscriptSegment] = Field(default_factory=list)

    # -- section access -----------------------------------------------------
    def section_list(self, section: FactSection) -> list[ClinicalFact]:
        return getattr(self, section.value)

    def all_facts(self) -> list[ClinicalFact]:
        facts: list[ClinicalFact] = []
        for section in FactSection:
            facts.extend(self.section_list(section))
        return facts

    def get_fact(self, fact_id: str) -> ClinicalFact | None:
        for fact in self.all_facts():
            if fact.id == fact_id:
                return fact
        return None

    def find_by_kind(self, kind: str) -> list[ClinicalFact]:
        return [fact for fact in self.all_facts() if fact.kind == kind]

    # -- derived views ------------------------------------------------------
    def present_facts(self) -> list[ClinicalFact]:
        return [f for f in self.all_facts() if f.status == "present"]

    def explicitly_absent_facts(self) -> list[ClinicalFact]:
        return [f for f in self.all_facts() if f.status == "absent"]

    def uncertain_facts(self) -> list[ClinicalFact]:
        return [f for f in self.all_facts() if f.status == "uncertain"]

    def unresolved_question_labels(self) -> list[str]:
        return [f.label or f.kind for f in self.unresolved_questions]

    def recent_segments(self, *, final_only: bool = True, limit: int = 12) -> list[TranscriptSegment]:
        segments = [s for s in self.recent_transcript if s.final or not final_only]
        return segments[-limit:]

    def bump_version(self) -> int:
        self.version += 1
        return self.version

    def to_jev_state(self, *, transcript_turns: int = 16) -> dict[str, Any]:
        """Compact JSON state for TypeSafe. Contains facts and context only."""

        def fact_view(fact: ClinicalFact) -> dict[str, Any]:
            view: dict[str, Any] = {
                "id": fact.id,
                "kind": fact.kind,
                "status": fact.status,
            }
            if fact.value is not None:
                view["value"] = fact.value
                if fact.unit:
                    view["unit"] = fact.unit
            if fact.temporality:
                view["temporality"] = fact.temporality
            view["source_type"] = fact.source_type
            if fact.confidence is not None:
                view["confidence"] = round(fact.confidence, 3)
            return view

        def section_view(section: FactSection) -> list[dict[str, Any]]:
            return [fact_view(f) for f in self.section_list(section)]

        transcript = [
            {"segment_id": s.id, "speaker": s.speaker, "text": s.text}
            for s in self.recent_segments(limit=transcript_turns)
        ]

        return {
            "patient": {
                "demographics": self.demographics.model_dump(exclude_none=True),
                "presenting_problem": self.presenting_problem,
                "symptoms": section_view(FactSection.symptoms),
                "examination": section_view(FactSection.examination),
                "diagnoses": section_view(FactSection.diagnoses),
                "medications": section_view(FactSection.medications),
                "allergies": section_view(FactSection.allergies),
                "pathology": section_view(FactSection.pathology),
                "imaging": section_view(FactSection.imaging),
                "relevant_history": section_view(FactSection.relevant_history),
                "current_assessment": section_view(FactSection.current_assessment),
                "unresolved_questions": section_view(FactSection.unresolved_questions),
            },
            "recent_conversation": transcript,
        }

    def clinical_summary_lines(self) -> list[str]:
        """Short human-readable lines used by watchers and debug views."""

        lines: list[str] = []
        if self.presenting_problem:
            lines.append(f"Presenting problem: {self.presenting_problem}")
        for fact in self.present_facts():
            if fact.kind == "presenting_problem":
                continue
            lines.append(f"{fact.kind}: {fact.display_value()} ({fact.source_type})")
        for fact in self.explicitly_absent_facts():
            lines.append(f"{fact.kind}: explicitly absent ({fact.source_type})")
        return lines


class StateOperation(BaseModel):
    """One structured mutation proposed by the local reducer."""

    op: Literal["ADD", "UPDATE", "RESOLVE", "NO_CHANGE"]
    section: FactSection | None = None
    fact_id: str | None = None
    kind: str | None = None
    label: str | None = None
    value: Any = None
    unit: str | None = None
    status: FactStatus | None = None
    temporality: str | None = None
    source_type: SourceType | None = None
    source_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    origin: FactOrigin | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> StateOperation:
        if self.op == "ADD":
            if not self.kind:
                raise ValueError("ADD requires 'kind'")
            if not self.source_ids:
                raise ValueError("ADD requires at least one source_id for provenance")
            if self.kind == "presenting_problem" and self.value is None:
                raise ValueError("presenting_problem requires a value")
        if self.op in {"UPDATE", "RESOLVE"} and not self.fact_id:
            raise ValueError(f"{self.op} requires 'fact_id'")
        return self


class ReductionResult(BaseModel):
    operations: list[StateOperation] = Field(default_factory=list)
    notes: str | None = None
    reducer: str = "deterministic"
    rejected: list[str] = Field(default_factory=list)
