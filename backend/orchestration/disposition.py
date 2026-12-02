"""Whole-consultation level-of-care assessment using typed model questions."""

from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING, Any

from backend.orchestration.models import DispositionAssessment, Insight
from backend.typesafe.questions import DISPOSITION_LABELS, disposition_questions
from backend.typesafe.watchers import WatcherState

if TYPE_CHECKING:
    from backend.orchestration.consultation import Consultation
    from backend.typesafe.client import JevOutcome

RANK = {"close_outpatient": 1, "planned_hospital": 2, "emergency_now": 3}
MISSING = {
    "physiology": "Clarify current vital signs and physiological stability.",
    "trajectory": "Clarify onset, severity, and progression.",
    "examination": "Obtain relevant focused examination findings.",
    "investigations": "Clarify relevant investigation results.",
    "medications": "Clarify medication exposure, allergies, and treatment risks.",
    "support": "Clarify access to care, monitoring, and reliable follow-up.",
    "other": "Clarify other material gaps or contradictory information.",
}


def build_disposition_questions(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict]]:
    # Use only the redacted payload already supplied to the engine. Bound the menu
    # to 25 options for existing local readers; the level assessment sees all state.
    facts = [
        f
        for value in state.get("patient", {}).values()
        if isinstance(value, list)
        for f in value
        if isinstance(f, dict) and f.get("id")
    ]
    passages = [
        {"key": f"fact_{i}", "text": json.dumps(f, ensure_ascii=False), "fact_id": f["id"]}
        for i, f in enumerate(facts[-8:])
    ]
    passages += [
        {"key": f"segment_{i}", "text": str(s.get("text", "")), "segment_id": s.get("segment_id")}
        for i, s in enumerate(state.get("recent_conversation", [])[-16:])
        if s.get("text")
    ]
    sources = {p["key"]: p for p in passages[:24]}
    return disposition_questions({key: p["text"] for key, p in sources.items()}), sources


def assess_disposition(
    consultation: Consultation, outcome: JevOutcome, sources: dict[str, dict], *, state_version: int
) -> Insight | None:
    thresholds = consultation.engines.thresholds
    proposed = outcome.choice("disposition.level")
    answer = outcome.answer("disposition.level")
    probabilities = answer.probabilities or {} if answer else {}
    probability = float(probabilities.get(proposed, 0.0))
    accepted = (
        proposed in DISPOSITION_LABELS
        and math.isfinite(probability)
        and probability >= thresholds.disposition_min_probability
    )
    assessment = DispositionAssessment(
        level=proposed if accepted else "insufficient_information",
        proposed_level=proposed if proposed in DISPOSITION_LABELS else None,
        probability=probability if math.isfinite(probability) else 0.0,
        probabilities={k: v for k, v in probabilities.items() if math.isfinite(v)},
        state_version=state_version,
        simulated=outcome.simulated,
        missing_information=MISSING.get(outcome.choice("disposition.missing") or ""),
        confirmation_probability=outcome.noul("disposition.confirm_emergency"),
        reason="assessment accepted"
        if accepted
        else "Missing or uncertain disposition answer; clinician assessment required",
    )
    source = sources.get(outcome.choice("disposition.evidence") or "")
    if source:
        assessment.evidence = [source["text"]]
        assessment.source_fact_ids = [source["fact_id"]] if source.get("fact_id") else []
        assessment.source_segment_ids = [source["segment_id"]] if source.get("segment_id") else []
    if assessment.level in RANK and not source:
        assessment.level = "insufficient_information"
        assessment.reason = "Proposed escalation lacks a supporting source; clinician assessment required"
    if assessment.level == "emergency_now" and (
        not math.isfinite(assessment.confirmation_probability or 0.0)
        or (assessment.confirmation_probability or 0.0) < thresholds.watcher_confirmation_min
    ):
        assessment.level = "insufficient_information"
        assessment.reason = (
            "Emergency proposal did not pass the independent confirmation; clinician assessment required"
        )
    if not sources:
        assessment.level = "insufficient_information"
        assessment.reason = "No clinical source information supplied; clinician assessment required"
    assessment.label = DISPOSITION_LABELS[assessment.level]
    now = time.time()
    insight = None
    if assessment.level in RANK:
        identifier = f"disposition.{assessment.level}"
        runtime = consultation.watcher_states.setdefault(identifier, WatcherState(watcher_id=identifier))
        previous = next((i for i in reversed(consultation.insights) if i.watcher_id.startswith("disposition.")), None)
        escalation = previous is not None and RANK[assessment.level] > RANK.get(previous.watcher_id.split(".", 1)[1], 0)
        same_evidence = (
            previous is not None and previous.evidence == assessment.evidence and previous.watcher_id == identifier
        )
        if runtime.is_dismissed(now):
            assessment.reason = "Dismissed by clinician"
        elif same_evidence:
            assessment.reason = "Unchanged assessment and supporting evidence"
        elif runtime.is_cooling_down(now, thresholds.disposition_cooldown_seconds) and not escalation:
            assessment.reason = "Repeat assessment within cooldown"
        elif previous is not None and RANK[assessment.level] < RANK.get(previous.watcher_id.split(".", 1)[1], 0):
            assessment.reason = "Lower urgency recorded; no additional interruption"
        else:
            assessment.fired = True
            assessment.reason = "Escalation for clinician review"
            runtime.mark_triggered(now)
            insight = Insight(
                watcher_id=identifier,
                title=assessment.label,
                severity={"close_outpatient": "moderate", "planned_hospital": "high", "emergency_now": "critical"}[
                    assessment.level
                ],
                summary=f"Consider {assessment.label.lower()}. Review the supporting source and the full consultation before deciding care.",
                jev_probability=assessment.probability,
                threshold=thresholds.disposition_min_probability,
                confirmation_probability=assessment.confirmation_probability
                if assessment.level == "emergency_now"
                else None,
                evidence=assessment.evidence,
                source_fact_ids=assessment.source_fact_ids,
                source_segment_ids=assessment.source_segment_ids,
                state_version=assessment.state_version,
                simulated=assessment.simulated,
                latency_ms=outcome.latency_ms,
            )
    trace = consultation.record_trace(
        kind="disposition",
        label="Level of care",
        question_id="disposition.level",
        question_type="choice",
        answer=assessment.level,
        probabilities=assessment.probabilities,
        source_fact_ids=assessment.source_fact_ids,
        source_segment_ids=assessment.source_segment_ids,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
        detail=assessment.model_dump(mode="json"),
    )
    assessment.trace_id = trace.id
    if insight:
        insight.trace_id = trace.id
        consultation.emit("insight", insight=insight.model_dump(mode="json"))
    consultation.disposition = assessment
    consultation.emit("disposition_assessed", disposition=assessment.model_dump(mode="json"))
    return insight
