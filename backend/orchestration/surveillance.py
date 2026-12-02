"""Background clinical surveillance.

Every watcher is asked in ONE request (speculative fan-out), because adding
questions to a TypeSafe call barely changes its latency. Firing is then decided
in code with explicit alert-fatigue controls:

* the score must cross the watcher threshold,
* and it must not have been already above threshold with no new evidence,
* and the watcher must not be cooling down or dismissed,
* and, where defined, a second judgment must confirm there is enough evidence to
  interrupt the clinician now.

No alert triggers any clinical action.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from backend.orchestration.disposition import assess_disposition, build_disposition_questions
from backend.orchestration.evidence import (
    citations_for_feature,
    citations_for_segments,
    feature_evidence_text,
    feature_status,
)
from backend.orchestration.models import Insight
from backend.typesafe.client import JevOutcome, JevUnavailable, JevValidationError
from backend.typesafe.questions import watcher_question
from backend.typesafe.watchers import SEVERITY_ORDER, WatcherSpec, WatcherState

if TYPE_CHECKING:
    from backend.orchestration.consultation import Consultation


@dataclass
class WatcherEvaluation:
    watcher: WatcherSpec
    probability: float
    confirmation: float | None = None
    fired: bool = False
    reason: str = ""
    source_fact_ids: list[str] = field(default_factory=list)
    source_segment_ids: list[str] = field(default_factory=list)


def _humanise(watcher_id: str) -> str:
    return watcher_id.replace("_", " ").strip().capitalize()


def _format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    remainder = int(seconds % 60)
    return f"{minutes:02d}:{remainder:02d}"


def _evidence_lines(consultation: Consultation, watcher: WatcherSpec) -> tuple[list[str], list[str], list[str]]:
    state = consultation.state
    lines: list[str] = []
    fact_ids: list[str] = []
    segment_ids: list[str] = []

    for feature in watcher.features:
        if feature_status(state, feature) != "present":
            continue
        text = feature_evidence_text(state, feature)
        if text:
            lines.append(f"{feature.replace('_', ' ')}: {text}")
        for citation in citations_for_feature(state, feature):
            fact_ids.append(citation.split(":", 1)[1])
        for segment_id in citations_for_segments(state, feature):
            if segment_id not in segment_ids:
                segment_ids.append(segment_id)
                segment = next((item for item in state.recent_transcript if item.id == segment_id), None)
                if segment is not None:
                    lines.append(f"transcript {_format_timestamp(segment.start_s)}: \"{segment.text}\"")

    return lines, list(dict.fromkeys(fact_ids)), segment_ids


async def evaluate_watchers(consultation: Consultation) -> list[Insight]:
    pack = consultation.engines.watcher_pack
    thresholds = consultation.engines.thresholds
    # Background surveillance follows the case classification: a management
    # consultation is not flooded with differential red flags and vice versa.
    specs = pack.for_mode(
        diagnostic=consultation.mode.allows("diagnostic"),
        management=consultation.mode.allows("management"),
    )

    state = consultation.state
    state_version = state.version
    jev_state = consultation.jev_state()

    questions, disposition_sources = build_disposition_questions(jev_state)
    for spec in specs:
        questions[spec.question_id] = watcher_question(
            spec.question_id, spec.instructions, spec.true, spec.false
        )
        if spec.confirmation is not None:
            questions[spec.confirmation_question_id] = watcher_question(
                spec.confirmation_question_id,
                spec.confirmation.instructions,
                spec.confirmation.true,
                spec.confirmation.false,
            )

    started = time.perf_counter()
    try:
        outcome = await consultation.engines.jev.ask(jev_state, questions)
    except (JevUnavailable, JevValidationError):
        # Clear a previous reassuring assessment when the current engine cannot
        # assess the state; existing callers still receive the service failure.
        assess_disposition(
            consultation, JevOutcome(simulated=consultation.engines.jev.simulated),
            disposition_sources, state_version=state_version,
        )
        raise
    latency_ms = (time.perf_counter() - started) * 1000.0

    now = time.time()
    evaluations: list[WatcherEvaluation] = []
    for spec in specs:
        probability = outcome.noul(spec.question_id, 0.0)
        confirmation = (
            outcome.noul(spec.confirmation_question_id) if spec.confirmation is not None else None
        )
        watcher_state = consultation.watcher_states.setdefault(spec.id, WatcherState(watcher_id=spec.id))
        watcher_state.evaluated_count += 1
        previous = watcher_state.previous_probability
        watcher_state.previous_probability = probability
        watcher_state.highest_probability = max(watcher_state.highest_probability, probability)
        watcher_state.last_state_version = state.version

        _, fact_ids, segment_ids = _evidence_lines(consultation, spec)
        new_evidence = [sid for sid in segment_ids if sid not in watcher_state.last_evidence_segment_ids]

        crossed = probability >= spec.threshold
        previously_below = previous is None or previous < spec.threshold
        confirmed = confirmation is None or confirmation >= thresholds.watcher_confirmation_min
        cooling = watcher_state.is_cooling_down(now, spec.cooldown_seconds)
        dismissed = watcher_state.is_dismissed(now)

        # Material new evidence means a cited segment we have not seen before for
        # this watcher. Genuine escalation may interrupt during a cooldown; a
        # repeat of the same evidence may not.
        material_new_evidence = bool(new_evidence)

        reasons: list[str] = []
        fired = False
        if not crossed:
            reasons.append("below threshold")
        else:
            if not (previously_below or material_new_evidence):
                reasons.append("unchanged since last alert")
            if not confirmed:
                reasons.append(f"confirmation {confirmation:.2f} below {thresholds.watcher_confirmation_min:.2f}")
            if cooling and not material_new_evidence:
                reasons.append("cooling down")
            if dismissed:
                reasons.append("dismissed by clinician")
            if not reasons:
                fired = True
                watcher_state.mark_triggered(now)
                watcher_state.last_evidence_segment_ids = segment_ids

        evaluations.append(
            WatcherEvaluation(
                watcher=spec,
                probability=probability,
                confirmation=confirmation,
                fired=fired,
                reason="; ".join(reasons) or "fired",
                source_fact_ids=fact_ids,
                source_segment_ids=segment_ids,
            )
        )

        consultation.record_trace(
            kind="watcher",
            label=f"Watcher: {_humanise(spec.id)}",
            question_id=spec.question_id,
            question_type="noul",
            noul=probability,
            state_version=state.version,
            source_fact_ids=fact_ids,
            source_segment_ids=segment_ids,
            latency_ms=latency_ms,
            jev_latency_ms=outcome.latency_ms,
            simulated=outcome.simulated,
            detail={
                "severity": spec.severity,
                "threshold": spec.threshold,
                "confirmation": confirmation,
                "fired": fired,
                "reason": "fired" if fired else "; ".join(reasons),
                "cooldown_seconds": spec.cooldown_seconds,
                "trigger_count": watcher_state.trigger_count,
                "new_evidence": new_evidence,
            },
        )

    fired = [evaluation for evaluation in evaluations if evaluation.fired]
    fired.sort(key=lambda item: (SEVERITY_ORDER[item.watcher.severity], item.probability), reverse=True)
    disposition_insight = assess_disposition(consultation, outcome, disposition_sources, state_version=state_version)
    fired = fired[: max(0, thresholds.watcher_max_per_cycle - int(disposition_insight is not None))]

    insights: list[Insight] = [disposition_insight] if disposition_insight is not None else []
    for evaluation in fired:
        spec = evaluation.watcher
        evidence, fact_ids, segment_ids = _evidence_lines(consultation, spec)
        insights.append(
            Insight(
                watcher_id=spec.id,
                title=_humanise(spec.id),
                severity=spec.severity,
                summary=_summarise(spec, evaluation, segment_ids),
                jev_probability=evaluation.probability,
                threshold=spec.threshold,
                confirmation_probability=evaluation.confirmation,
                state_version=state.version,
                source_fact_ids=evidence and fact_ids or fact_ids,
                source_segment_ids=segment_ids,
                evidence=evidence,
                simulated=outcome.simulated,
                latency_ms=latency_ms,
            )
        )
        consultation.emit("insight", insight=insights[-1].model_dump(mode="json"))

    consultation.emit(
        "watchers_evaluated",
        evaluated=len(evaluations),
        case_mode=consultation.mode.mode.label,
        watcher_scope=[spec.id for spec in specs],
        fired=len(fired),
        latency_ms=latency_ms,
        simulated=outcome.simulated,
        detail=[
            {
                "watcher_id": evaluation.watcher.id,
                "probability": round(evaluation.probability, 4),
                "threshold": evaluation.watcher.threshold,
                "fired": evaluation.fired,
                "reason": evaluation.reason,
            }
            for evaluation in evaluations
        ],
    )
    return insights


def _summarise(spec: WatcherSpec, evaluation: WatcherEvaluation, segment_ids: list[str]) -> str:
    probability = evaluation.probability
    if segment_ids:
        first = segment_ids[0]
        prefix = "New evidence in this consultation"
    else:
        first = ""
        prefix = "The current clinical state"
    confirmation = (
        f" Confirmation judgment {evaluation.confirmation:.2f}."
        if evaluation.confirmation is not None
        else ""
    )
    source = f" Ref: {first}." if first else ""
    return (
        f"{prefix} raises {_humanise(spec.id).lower()}. "
        f"Jev probability {probability:.2f} (threshold {spec.threshold:.2f})."
        f"{confirmation}{source}"
    )
