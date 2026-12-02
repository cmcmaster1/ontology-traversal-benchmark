"""Management reasoning over a declarative tree.

Uses the same mechanism as the diagnostic ontology and the watchers: atomic,
independently-evaluated judgments asked in a single batched request, combined in
code. The difference is what the judgments are about — confirmation, treatment
considerations, contraindications, monitoring, referral, safety netting, follow-up.

Safety is structural, not just documentary:

* the tree contains no doses, no orders, and no administration instructions;
* a judgment only ever produces a *consideration for review*;
* nothing is transmitted, ordered, or actioned anywhere in the application;
* every suggestion carries its provenance so the clinician can see why it appeared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from backend.typesafe.client import JevEngine
from backend.typesafe.questions import watcher_question
from backend.typesafe.thresholds import Thresholds

DEFAULT_MANAGEMENT_PATH = Path(__file__).resolve().parents[1] / "ontology" / "management.yaml"

ManagementSeverity = Literal["info", "low", "moderate", "high", "critical"]

SEVERITY_ORDER: dict[str, int] = {"info": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}


class ManagementDomain(BaseModel):
    id: str
    name: str
    description: str = ""


class ManagementQuestion(BaseModel):
    id: str
    domain: str
    severity: ManagementSeverity = "moderate"
    instructions: str | dict[str, Any]
    true: str
    false: str
    suggestion: str
    features: list[str] = Field(default_factory=list)

    @property
    def question_id(self) -> str:
        return f"management.{self.id}"


class ManagementTree(BaseModel):
    version: str = "1.0.0"
    domains: list[ManagementDomain] = Field(default_factory=list)
    questions: list[ManagementQuestion] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> ManagementTree:
        payload = yaml.safe_load((path or DEFAULT_MANAGEMENT_PATH).read_text()) or {}
        # YAML 1.1 parses bare true/false keys as booleans; normalise before validation.
        for question in payload.get("questions", []):
            _stringify_keys(question)
        return cls.model_validate(payload)

    def domain(self, domain_id: str) -> ManagementDomain | None:
        return next((domain for domain in self.domains if domain.id == domain_id), None)

    def by_id(self, question_id: str) -> ManagementQuestion | None:
        return next((question for question in self.questions if question.id == question_id), None)

    def ordered_domains(self) -> list[ManagementDomain]:
        order = {domain.id: index for index, domain in enumerate(self.domains)}
        return sorted(self.domains, key=lambda domain: order.get(domain.id, 99))


def _stringify_keys(value: Any) -> None:
    """Normalise boolean YAML keys to strings in place (see watchers.py)."""

    if isinstance(value, dict):
        for key in [key for key in value if not isinstance(key, str)]:
            value[str(key)] = value.pop(key)
        if isinstance(value.get("instructions"), dict):
            _stringify_keys(value["instructions"])
        if isinstance(value.get("true"), dict):
            _stringify_keys(value["true"])
        if isinstance(value.get("false"), dict):
            _stringify_keys(value["false"])


class ManagementFinding(BaseModel):
    question_id: str
    domain: str
    domain_name: str
    severity: ManagementSeverity
    probability: float
    threshold: float
    suggestion: str
    citations: list[str] = Field(default_factory=list)


class ManagementResult(BaseModel):
    findings: list[ManagementFinding] = Field(default_factory=list)
    evaluated: int = 0
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False
    note: str = (
        "Considerations for clinician review. The system does not prescribe, order, or act."
    )


async def assess_management(
    engine: JevEngine,
    state: dict,
    tree: ManagementTree,
    thresholds: Thresholds,
    *,
    citations_for_question: Any | None = None,
) -> ManagementResult:
    """Ask every management judgment in one batched request and keep the true ones."""

    if not tree.questions:
        return ManagementResult()

    questions = {
        question.question_id: watcher_question(
            question.question_id, question.instructions, question.true, question.false
        )
        for question in tree.questions
    }

    import time

    started = time.perf_counter()
    outcome = await engine.ask(state, questions)
    latency_ms = (time.perf_counter() - started) * 1000.0

    findings: list[ManagementFinding] = []
    for question in tree.questions:
        probability = outcome.noul(question.question_id, 0.0)
        threshold = thresholds.management_thresholds.get(question.severity, thresholds.management_default_threshold)
        if probability < threshold:
            continue
        domain = tree.domain(question.domain)
        findings.append(
            ManagementFinding(
                question_id=question.question_id,
                domain=question.domain,
                domain_name=domain.name if domain else question.domain,
                severity=question.severity,
                probability=probability,
                threshold=threshold,
                suggestion=question.suggestion,
                citations=citations_for_question(question.id) if citations_for_question else [],
            )
        )

    findings.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.probability), reverse=True)
    return ManagementResult(
        findings=findings,
        evaluated=len(tree.questions),
        latency_ms=latency_ms,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
    )


def group_by_domain(tree: ManagementTree, result: ManagementResult) -> list[dict[str, Any]]:
    """Group findings for display, preserving the tree's domain order."""

    grouped: list[dict[str, Any]] = []
    for domain in tree.ordered_domains():
        findings = [item for item in result.findings if item.domain == domain.id]
        if findings:
            grouped.append(
                {
                    "domain_id": domain.id,
                    "name": domain.name,
                    "description": domain.description,
                    "findings": [item.model_dump() for item in findings],
                }
            )
    return grouped


def leading_diagnoses(answer: Any) -> list[str]:
    """Names of the leading considerations from a differential answer."""

    return [candidate.name for candidate in (answer.candidates or [])[:3]]


__all__ = [
    "DEFAULT_MANAGEMENT_PATH",
    "ManagementDomain",
    "ManagementFinding",
    "ManagementQuestion",
    "ManagementResult",
    "ManagementTree",
    "assess_management",
    "group_by_domain",
    "leading_diagnoses",
]
