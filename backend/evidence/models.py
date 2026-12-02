"""Evidence models.

Retrieved evidence is *external public material*, never patient data and never a
recommendation. Every citation is built from the metadata the retrieval service
actually returned: if a field is missing it is omitted, and if retrieval fails the
application says so rather than inventing a reference.
"""

from __future__ import annotations

import hashlib
import re
import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SourceKind(StrEnum):
    guideline = "guideline"
    systematic_review = "systematic_review"
    trial = "trial"
    review = "review"
    drug_label = "drug_label"
    local_protocol = "local_protocol"
    none = "none"


KIND_LABELS: dict[str, str] = {
    "guideline": "clinical guideline",
    "systematic_review": "systematic review or meta-analysis",
    "trial": "clinical trial",
    "review": "narrative review",
    "drug_label": "approved product information",
    "local_protocol": "local protocol",
    "none": "no external source needed",
}


class EvidenceRecord(BaseModel):
    """One retrieved document. Metadata is copied verbatim from the source."""

    id: str
    source: str
    kind: SourceKind
    title: str
    abstract: str | None = None
    authors: str | None = None
    journal: str | None = None
    year: int | None = None
    pmid: str | None = None
    doi: str | None = None
    url: str | None = None
    document_url: str | None = None
    """Where the authoritative document itself lives, when the source provides it."""
    priority_boost: float = 0.0
    """Ranking prior for a source the deployment declares authoritative for a kind.
    Recorded on the assessment so the ordering is never unexplained."""
    query: str = ""
    retrieved_at: float = Field(default_factory=time.time)

    @property
    def citation(self) -> str:
        """A citation assembled only from fields the source actually returned."""

        parts: list[str] = []
        if self.authors:
            first_author = self.authors.split(",")[0].strip()
            parts.append(f"{first_author} et al." if "," in self.authors else first_author)
        if self.journal:
            parts.append(self.journal)
        if self.year:
            parts.append(str(self.year))
        if self.pmid:
            parts.append(f"PMID {self.pmid}")
        elif self.doi:
            parts.append(f"doi:{self.doi}")
        return " · ".join(parts) if parts else self.title

    def excerpt(self, limit: int = 1400) -> str:
        text = self.abstract or self.title
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


class EvidenceAssessment(BaseModel):
    """Jev's judgment about one retrieved record."""

    record_id: str
    relevance: float
    applicability: float | None = None
    key_point: str = ""
    citation: str = ""
    title: str = ""
    url: str | None = None
    source: str = ""
    kind: str = ""
    journal: str | None = None
    year: int | None = None
    pmid: str | None = None
    doi: str | None = None
    excerpt: str = ""
    document_url: str | None = None
    priority_boost: float = 0.0


class EvidenceBundle(BaseModel):
    requested: bool = False
    source_kind: SourceKind | None = None
    kind_source: str = "jev"
    query: str | None = None
    records_retrieved: int = 0
    assessments: list[EvidenceAssessment] = Field(default_factory=list)
    available_sources: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    simulated: bool = False
    notes: list[str] = Field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return [assessment.citation for assessment in self.assessments if assessment.citation]


def record_key(kind: str, query: str) -> str:
    """Cache key. Normalised so trivial query differences share an entry."""

    normalized = " ".join(sorted(query.lower().split()))
    return hashlib.sha256(f"{kind}::{normalized}".encode()).hexdigest()[:24]


def clean_name(name: str) -> str:
    """Strip parentheticals and punctuation from a condition or drug name."""

    without = re.sub(r"\([^)]*\)", " ", name)
    without = re.sub(r"[^A-Za-z0-9\s\-]", " ", without)
    return " ".join(without.split()).strip()


# The task in front of the clinician maps onto the word a guideline title is most
# likely to use. Querying with the question's own words ("what does guidance
# recommend...") retrieves poorly because the meta-language dilutes the clinical
# terms; the condition plus a task word retrieves far better.
INTENT_SEARCH_MODIFIER: dict[str, str] = {
    "treatment": "treatment",
    "management": "management",
    "monitoring": "monitoring",
    "medication_safety": "adverse effects",
    "prognosis": "prognosis",
    "diagnostic_reasoning": "diagnosis",
    "criteria_or_definition": "classification criteria",
    "investigation": "diagnosis",
    "missing_information": "diagnosis",
}


def build_query(
    kind: str,
    *,
    diagnoses: list[str] | None = None,
    medications: list[str] | None = None,
    intent: str | None = None,
) -> str:
    """Construct a focused retrieval query from clinical terms only.

    No patient identifiers and no free-text question: the query is the condition
    (or drug, for product information) plus the task. This is both a retrieval
    quality decision and a privacy one.
    """

    diagnosis_terms = [clean_name(name) for name in (diagnoses or []) if name][:2]
    medication_terms = [clean_name(name) for name in (medications or []) if name][:2]

    # Product-information and medication-safety questions are about the drug, so the
    # drug name is the subject regardless of which source kind was chosen.
    if kind == "drug_label" or intent == "medication_safety":
        terms = medication_terms or diagnosis_terms[:1]
        return " ".join(term for term in terms if term)

    if intent == "monitoring":
        # Both matter: the condition selects the guideline, the drug selects the section
        # within it. Dropping the diagnosis lost the authoritative guideline entirely.
        terms = [*diagnosis_terms[:1], *medication_terms[:1], "monitoring"]
        return " ".join(term for term in terms if term)

    terms = diagnosis_terms
    modifier = INTENT_SEARCH_MODIFIER.get(intent or "", "")
    if modifier:
        terms = [*terms, modifier]
    return " ".join(term for term in terms if term)


def key_point(record: EvidenceRecord, query: str, limit: int = 220) -> str:
    """Pick a sentence from the abstract that mentions a query term.

    This is extraction, not generation: the sentence is copied from the retrieved
    abstract so it cannot be fabricated.
    """

    text = record.abstract or ""
    if not text:
        return record.title[:limit]
    terms = {token for token in query.lower().split() if len(token) > 3}
    sentences = [
        sentence.strip()
        for sentence in text.replace("\n", " ").replace(". ", ".|").split("|")
        if sentence.strip()
    ]
    for sentence in sentences:
        lowered = sentence.lower()
        if any(term in lowered for term in terms):
            return sentence[:limit] + ("…" if len(sentence) > limit else "")
    return (sentences[0] if sentences else record.title)[:limit]


def to_dict(bundle: EvidenceBundle) -> dict[str, Any]:
    return bundle.model_dump(mode="json")
