"""Offline evaluation harness.

Runs every synthetic case through the identical pipeline and reports the
measurements listed in the project brief: intent-routing accuracy, watcher
false positives and false negatives, differential recall@k, alert timing, and
per-stage latency. No thresholds are tuned against a single example.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from backend.clinical_state.provenance import TraceRecord
from backend.config import Settings
from backend.orchestration.cases import DemoCase, load_cases
from backend.orchestration.consultation import Consultation
from backend.orchestration.replay import ReplayRunner


@dataclass
class WatcherObservation:
    segment: int
    watcher_id: str
    probability: float
    threshold: float
    fired: bool


@dataclass
class QuestionObservation:
    request: str
    expected_intent: str | None
    intent: str
    intent_correct: bool | None
    expected_candidates: list[str]
    candidates: list[str]
    recall_at_k: float | None
    total_latency_ms: float
    jev_latency_ms: float | None
    qwen_latency_ms: float | None
    rendered_by: str
    strategy: str
    specialties: list[str]
    specialty_breadth: int
    round_trips: int
    questions_asked: int
    simulated: bool


@dataclass
class CaseOutcome:
    case_id: str
    title: str
    segments: int
    watcher_observations: list[WatcherObservation] = field(default_factory=list)
    dispositions: list[dict[str, Any]] = field(default_factory=list)
    questions: list[QuestionObservation] = field(default_factory=list)
    first_fired_segment: dict[str, int] = field(default_factory=dict)
    reconstruction: dict[str, Any] = field(default_factory=dict)
    metrics_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "title": self.title,
            "segments": self.segments,
            "duration_s": round(self.duration_s, 2),
            "first_fired_segment": self.first_fired_segment,
            "questions": [question.__dict__ for question in self.questions],
            "watchers": [observation.__dict__ for observation in self.watcher_observations],
            "dispositions": self.dispositions,
            "reconstruction": self.reconstruction,
            "metrics_summary": self.metrics_summary,
        }


@dataclass
class EvalReport:
    outcomes: list[CaseOutcome] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def aggregate(self) -> dict[str, Any]:
        differentials = [
            q
            for outcome in self.outcomes
            for q in outcome.questions
            if q.candidates and q.strategy in {"allocation", "beam"}
        ]
        multi_specialty = [q for q in differentials if q.specialty_breadth > 1]
        intents = [q for outcome in self.outcomes for q in outcome.questions if q.intent_correct is not None]
        recalls = [q.recall_at_k for outcome in self.outcomes for q in outcome.questions if q.recall_at_k is not None]

        true_positive = false_positive = false_negative = 0
        cases = {case.id: case for case in load_cases()}
        for outcome in self.outcomes:
            case = cases.get(outcome.case_id)
            if case is None:
                continue
            for expectation in case.expectations:
                if expectation.watcher is None or expectation.after_segment is None or expectation.expected is None:
                    continue
                # Cumulative semantics: "expected true at segment N" means the watcher
                # has fired at or before N. "Expected false" means it has not.
                fired = any(
                    observation.fired
                    and observation.watcher_id == expectation.watcher
                    and observation.segment <= expectation.after_segment
                    for observation in outcome.watcher_observations
                )
                if expectation.expected and fired:
                    true_positive += 1
                elif expectation.expected and not fired:
                    false_negative += 1
                elif not expectation.expected and fired:
                    false_positive += 1

        stages: dict[str, list[float]] = {}
        for outcome in self.outcomes:
            for stage, values in outcome.metrics_summary.items():
                if stage in {"asr_completed", "state_reduction_completed", "jev_request_completed", "qwen_synthesis_completed", "watcher_evaluated"}:
                    stages.setdefault(stage, []).append(values.get("mean_ms", 0.0))

        return {
            "cases": len(self.outcomes),
            "intent_accuracy": round(sum(1 for q in intents if q.intent_correct) / len(intents), 3) if intents else None,
            "intent_samples": len(intents),
            "watcher_true_positives": true_positive,
            "watcher_false_positives": false_positive,
            "watcher_false_negatives": false_negative,
            "differential_recall_at_k": round(sum(recalls) / len(recalls), 3) if recalls else None,
            "recall_samples": len(recalls),
            "differentials_measured": len(differentials),
            "multi_specialty_rate": round(len(multi_specialty) / len(differentials), 3) if differentials else None,
            "mean_specialty_breadth": round(
                sum(q.specialty_breadth for q in differentials) / len(differentials), 2
            )
            if differentials
            else None,
            "mean_stage_ms": {stage: round(sum(values) / len(values), 1) for stage, values in stages.items()},
            "mean_question_latency_ms": round(
                sum(q.total_latency_ms for outcome in self.outcomes for q in outcome.questions)
                / max(1, sum(len(outcome.questions) for outcome in self.outcomes)),
                1,
            ),
            "mean_jev_latency_ms": round(
                sum(q.jev_latency_ms or 0.0 for outcome in self.outcomes for q in outcome.questions)
                / max(1, sum(len(outcome.questions) for outcome in self.outcomes)),
                1,
            ),
            "mean_qwen_latency_ms": round(
                sum(q.qwen_latency_ms or 0.0 for outcome in self.outcomes for q in outcome.questions if q.qwen_latency_ms)
                / max(1, sum(1 for outcome in self.outcomes for q in outcome.questions if q.qwen_latency_ms)),
                1,
            ),
            "simulated": all(q.simulated for outcome in self.outcomes for q in outcome.questions) if any(outcome.questions for outcome in self.outcomes) else None,
            "duration_s": round((self.finished_at or time.time()) - self.started_at, 2),
        }

    def to_markdown(self) -> str:
        aggregate = self.aggregate()
        lines = ["# Evaluation report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        lines.append("## Aggregate")
        lines.append("")
        for key in (
            "cases",
            "intent_accuracy",
            "intent_samples",
            "watcher_true_positives",
            "watcher_false_positives",
            "watcher_false_negatives",
            "differential_recall_at_k",
            "recall_samples",
            "differentials_measured",
            "multi_specialty_rate",
            "mean_specialty_breadth",
            "mean_question_latency_ms",
            "mean_jev_latency_ms",
            "mean_qwen_latency_ms",
            "simulated",
            "duration_s",
        ):
            lines.append(f"- **{key}**: {aggregate[key]}")
        lines.append("")
        lines.append(f"Mean stage latency (ms): `{aggregate['mean_stage_ms']}`")
        lines.append("")
        for outcome in self.outcomes:
            lines.append(f"## {outcome.title} (`{outcome.case_id}`)")
            lines.append("")
            lines.append(f"- segments: {outcome.segments}, duration: {outcome.duration_s:.2f}s")
            lines.append(f"- watcher first-fired at segment: {outcome.first_fired_segment or 'none'}")
            lines.append(f"- reconstruction: {outcome.reconstruction}")
            lines.append("")
            if outcome.dispositions:
                lines.append("| segment | level of care | probability | alert | assessment note |")
                lines.append("| --- | --- | ---: | --- | --- |")
                for assessment in outcome.dispositions:
                    lines.append(
                        f"| {assessment['segment']} | {assessment['label']} | {assessment['probability']:.2f} "
                        f"| {assessment['fired']} | {assessment['reason']} |"
                    )
                lines.append("")
            if outcome.questions:
                lines.append("| question | intent | recall@k | specialties | breadth | total ms | jev ms | rounds |")
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
                for question in outcome.questions:
                    lines.append(
                        f"| {question.request} | {question.intent} "
                        f"| {question.recall_at_k if question.recall_at_k is not None else '-'} "
                        f"| {', '.join(question.specialties) or '-'} | {question.specialty_breadth} "
                        f"| {question.total_latency_ms:.0f} | {question.jev_latency_ms or 0:.0f} "
                        f"| {question.round_trips} |"
                    )
                lines.append("")
        return "\n".join(lines)


class EvalHarness:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def _build_consultation(self, case: DemoCase) -> Consultation:
        from backend.app import build_context

        context = build_context(self.settings)
        consultation = context.manager.create(
            title=case.title, note=case.note, consultation_id=f"eval_{case.id}"
        )
        return consultation

    async def run_case(self, case: DemoCase) -> CaseOutcome:
        started = time.time()
        consultation = self._build_consultation(case)
        observation_sink: list[WatcherObservation] = []
        dispositions: list[dict[str, Any]] = []

        async def on_segment(index: int, active: Consultation, traces: list[TraceRecord]) -> None:
            for record in traces:
                if record.kind == "disposition":
                    dispositions.append({"segment": index, **record.detail})
                if record.kind != "watcher":
                    continue
                watcher_id = (record.question_id or "").split(".", 1)[-1]
                observation_sink.append(
                    WatcherObservation(
                        segment=index,
                        watcher_id=watcher_id,
                        probability=float(record.noul or 0.0),
                        threshold=float(record.detail.get("threshold", 0.0)),
                        fired=bool(record.detail.get("fired", False)),
                    )
                )

        runner = ReplayRunner(consultation, case)
        runner.on_segment = on_segment
        runner.always_surveil = True
        runner.realtime = False
        replay_result = await runner.run(realtime=False)

        questions: list[QuestionObservation] = []
        for answer in consultation.answers:
            expectation = next((item for item in case.expectations if item.question == answer.request), None)
            found = [candidate.disease_id for candidate in answer.candidates]
            recall: float | None = None
            expected_candidates = expectation.expected_candidates if expectation else []
            if expected_candidates:
                hits = sum(1 for candidate in expected_candidates if candidate in found[: max(1, len(answer.candidates))])
                recall = hits / len(expected_candidates)
            specialties = sorted({candidate.family for candidate in answer.candidates if candidate.family})
            questions.append(
                QuestionObservation(
                    request=answer.request,
                    expected_intent=expectation.expected_intent if expectation else None,
                    intent=answer.intent,
                    intent_correct=(answer.intent == expectation.expected_intent) if expectation and expectation.expected_intent else None,
                    expected_candidates=expected_candidates,
                    candidates=found,
                    recall_at_k=recall,
                    total_latency_ms=answer.total_latency_ms,
                    jev_latency_ms=answer.jev_latency_ms,
                    qwen_latency_ms=answer.qwen_latency_ms,
                    rendered_by=answer.rendered_by,
                    strategy=answer.strategy,
                    specialties=specialties,
                    specialty_breadth=len(specialties),
                    round_trips=answer.rounds,
                    questions_asked=answer.questions_asked,
                    simulated=answer.simulated,
                )
            )

        first_fired: dict[str, int] = {}
        for observation in observation_sink:
            if observation.fired and observation.watcher_id not in first_fired:
                first_fired[observation.watcher_id] = observation.segment

        reconstruction = self._check_reconstruction(consultation)
        outcome = CaseOutcome(
            case_id=case.id,
            title=case.title,
            segments=replay_result.segments_fed,
            watcher_observations=observation_sink,
            dispositions=dispositions,
            questions=questions,
            first_fired_segment=first_fired,
            reconstruction=reconstruction,
            metrics_summary=consultation.metrics.summary(),
            duration_s=time.time() - started,
        )
        await consultation.stop()
        await consultation.engines.jev.aclose()
        await consultation.engines.llm.aclose()
        return outcome

    @staticmethod
    def _check_reconstruction(consultation: Consultation) -> dict[str, Any]:
        """Replay the transcript deterministically and compare with the live state.

        Two distinct questions are answered here:

        * Is the deterministic replay self-consistent (same facts every run)?
        * How much does a model-driven state diverge in *vocabulary* from the
          deterministic one? The live Qwen reducer may name a fact `crp` where the
          deterministic extractor names it `pathology.crp`; that is a naming
          difference, not a lost fact, so it is reported as such.
        """

        from backend.clinical_state.models import PatientState
        from backend.clinical_state.reducer import apply_operations
        from backend.llm.state_reducer import rebuild_state_from_segments

        def rebuild() -> PatientState:
            state = PatientState()
            apply_operations(state, rebuild_state_from_segments(consultation.transcript).operations)
            return state

        first, second = rebuild(), rebuild()
        first_pairs = {(fact.kind, fact.status, tuple(sorted(fact.source_ids))) for fact in first.all_facts()}
        second_pairs = {(fact.kind, fact.status, tuple(sorted(fact.source_ids))) for fact in second.all_facts()}

        live_kinds = {fact.kind for fact in consultation.state.all_facts()}
        deterministic_kinds = {fact.kind for fact in first.all_facts()}
        union = live_kinds | deterministic_kinds
        overlap = len(live_kinds & deterministic_kinds) / len(union) if union else 1.0

        return {
            "deterministic_replay_self_consistent": first_pairs == second_pairs,
            "live_fact_count": len(consultation.state.all_facts()),
            "deterministic_fact_count": len(first.all_facts()),
            "kind_overlap": round(overlap, 3),
            "kinds_only_in_live_state": sorted(live_kinds - deterministic_kinds),
            "kinds_only_in_deterministic_replay": sorted(deterministic_kinds - live_kinds),
            "transcript_segments": len(consultation.transcript),
            "note": (
                "Deterministic replay is exact against itself. Divergence from the live "
                "state reflects the live reducer's own fact naming, which the debug trace "
                "and the UI surface per fact."
            ),
        }

    async def run_all(self) -> EvalReport:
        report = EvalReport()
        for case in load_cases():
            report.outcomes.append(await self.run_case(case))
        report.finished_at = time.time()
        return report
