"""Consultation session: transcript, clinical state, reduction, surveillance."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from backend.clinical_state.models import ClinicalFact, PatientState, TranscriptSegment
from backend.clinical_state.provenance import TraceRecord, TraceStore
from backend.clinical_state.reducer import apply_operations
from backend.config import Settings
from backend.events import EventBus
from backend.llm.client import LocalLLM
from backend.llm.extract import EvidenceExtractor
from backend.llm.renderer import AnswerRenderer
from backend.llm.state_reducer import StateReducer
from backend.obs.metrics import STAGE_REDUCE_DONE, Metrics
from backend.ontology import OntologyRegistry
from backend.orchestration.mode import ModeController
from backend.orchestration.models import Answer, ComponentStatus, ConsultationSnapshot, DispositionAssessment, Insight
from backend.orchestration.question_engine import answer_question
from backend.orchestration.surveillance import evaluate_watchers
from backend.privacy import PrivacyReport, Redactor
from backend.typesafe.client import JevEngine
from backend.typesafe.thresholds import Thresholds
from backend.typesafe.watchers import WatcherPack, WatcherState

REDUCE_DEBOUNCE_SECONDS = 0.6


@dataclass
class Engines:
    jev: JevEngine
    llm: LocalLLM
    reducer: StateReducer
    renderer: AnswerRenderer
    extractor: EvidenceExtractor
    ontology: OntologyRegistry
    watcher_pack: WatcherPack
    thresholds: Thresholds
    asr: Any | None = None
    speaker: Any | None = None
    warmer: Any | None = None
    management: Any | None = None
    evidence: Any | None = None


class Consultation:
    def __init__(
        self,
        consultation_id: str,
        *,
        settings: Settings,
        engines: Engines,
        metrics: Metrics,
        bus: EventBus,
        title: str = "Consultation",
        note: str = "",
    ) -> None:
        self.id = consultation_id
        self.settings = settings
        self.engines = engines
        self.metrics = metrics
        self.bus = bus
        self.title = title
        self.note = note
        self.started_at = time.time()

        self.state = PatientState()
        self.traces = TraceStore()
        self.insights: list[Insight] = []
        self.disposition: DispositionAssessment | None = None
        self.answers: list[Answer] = []
        self.watcher_states: dict[str, WatcherState] = {}
        self.mode = ModeController(
            confidence_threshold=engines.thresholds.mode_confidence,
            min_stable_evaluations=engines.thresholds.mode_min_stable_evaluations,
            reevaluate_after_versions=engines.thresholds.mode_reevaluate_after_versions,
        )
        self.privacy: PrivacyReport = PrivacyReport(enabled=settings.redact_before_typesafe)
        self.evidence_extractions: list[dict[str, Any]] = []

        self._redactor = Redactor(settings.redact_before_typesafe)
        self._asr_available = False
        self._asr_detail = "not started"
        self._partial_text = ""
        self._partial_start = 0.0
        self._partial_end = 0.0
        self._pending_segment_ids: list[str] = []
        self._reduce_trigger = asyncio.Event()
        self._surveillance_trigger = asyncio.Event()
        self._running = False
        self._tasks: list[asyncio.Task[None]] = []
        self._background: list[asyncio.Task[None]] = []
        self._partial_segment_id: str | None = None
        self._ingest_stop = asyncio.Event()

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._tasks = [
            asyncio.create_task(self._reduce_worker(), name=f"reduce-{self.id}"),
            asyncio.create_task(self._surveillance_worker(), name=f"surveillance-{self.id}"),
        ]

    async def stop(self) -> None:
        self._running = False
        self._ingest_stop.set()
        self._reduce_trigger.set()
        self._surveillance_trigger.set()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks + self._background:
            task.cancel()
        for task in self._tasks + self._background:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        self._background = []

    # -- events and traces --------------------------------------------------
    def emit(self, event_type: str, **payload: Any) -> None:
        self.bus.publish(event_type, consultation_id=self.id, **payload)

    def record_trace(self, **kwargs: Any) -> TraceRecord:
        kwargs.setdefault("state_version", self.state.version)
        kwargs.setdefault("simulated", bool(getattr(self.engines.jev, "simulated", False)))
        record = TraceRecord(**kwargs)
        self.traces.add(record)
        self.emit("trace", trace=record.model_dump(mode="json"))
        return record

    # -- transcript ---------------------------------------------------------
    @property
    def transcript(self) -> list[TranscriptSegment]:
        return self.state.recent_transcript

    @property
    def partial_text(self) -> str:
        return self._partial_text

    def set_partial(self, text: str, start_s: float, end_s: float) -> None:
        if text == self._partial_text:
            return
        self._partial_text = text
        self._partial_start = start_s
        self._partial_end = end_s
        if not text:
            self._partial_segment_id = None
        elif self._partial_segment_id is None:
            self._partial_segment_id = f"partial_{uuid.uuid4().hex[:8]}"
        self.emit(
            "transcript_partial",
            segment_id=self._partial_segment_id,
            text=text,
            start_s=start_s,
            end_s=end_s,
        )

    def add_segment(
        self,
        text: str,
        start_s: float,
        end_s: float,
        *,
        speaker: str = "unknown",
        source: str = "asr",
        segment_id: str | None = None,
        final: bool = True,
    ) -> TranscriptSegment | None:
        if not text.strip():
            return None
        segment = TranscriptSegment(
            id=segment_id or f"seg_{len(self.state.recent_transcript) + 1:03d}",
            start_s=start_s,
            end_s=end_s,
            text=text.strip(),
            final=final,
            speaker=speaker,  # type: ignore[arg-type]
            source=source,  # type: ignore[arg-type]
        )
        self.state.recent_transcript.append(segment)
        self.emit("transcript_segment", segment=segment.model_dump(mode="json"))
        self._pending_segment_ids.append(segment.id)
        self._reduce_trigger.set()
        return segment

    def edit_segment(self, segment_id: str, text: str) -> TranscriptSegment | None:
        for segment in self.state.recent_transcript:
            if segment.id != segment_id:
                continue
            if segment.original_text is None:
                segment.original_text = segment.text
            segment.text = text.strip()
            segment.source = "edited"
            self.emit("transcript_segment", segment=segment.model_dump(mode="json"), edited=True)
            self._pending_segment_ids.append(segment.id)
            self._reduce_trigger.set()
            self.record_trace(
                kind="reduction",
                label="Clinician transcript edit",
                source_segment_ids=[segment_id],
                detail={"edited": True},
            )
            return segment
        return None

    async def attach_audio_segments(
        self,
        frames: AsyncIterator[Any],
        *,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Consume microphone frames and turn them into transcript segments.

        The transcriber emits partial text for the in-progress utterance and a
        single final segment per utterance; partials replace rather than append.
        """

        from backend.audio.pipeline import RollingTranscriber, TranscriptEvent

        if self.engines.asr is None:
            raise RuntimeError("no ASR backend is configured for this consultation")

        transcriber = RollingTranscriber(
            self.engines.asr,
            sample_rate=self.settings.audio_sample_rate,
            chunk_seconds=self.settings.audio_chunk_seconds,
            context_seconds=self.settings.audio_context_seconds,
            overlap_seconds=self.settings.audio_overlap_seconds,
            metrics=self.metrics,
        )
        self._transcriber = transcriber
        speaker_attributor = self.engines.speaker
        last_speaker = "unknown"

        async def emit(event: TranscriptEvent) -> None:
            nonlocal last_speaker
            if event.kind == "partial":
                self.set_partial(event.text, event.start_s, event.end_s)
            elif event.kind == "final":
                speaker = "unknown"
                if speaker_attributor is not None:
                    speaker = speaker_attributor.attribute(event.text, last_speaker)
                    last_speaker = speaker
                self.set_partial("", event.end_s, event.end_s)
                self.add_segment(
                    event.text, event.start_s, event.end_s, speaker=speaker, source="asr"
                )
            elif event.kind == "error":
                self.record_trace(kind="error", label="ASR error", error=event.error)

        try:
            await transcriber.run(frames, emit)
        finally:
            transcriber.stop()

    # -- reduction ----------------------------------------------------------
    async def _reduce_worker(self) -> None:
        while self._running:
            try:
                await self._reduce_trigger.wait()
                self._reduce_trigger.clear()
                await asyncio.sleep(REDUCE_DEBOUNCE_SECONDS)
                pending = self._pending_segment_ids[:]
                self._pending_segment_ids.clear()
                if not pending:
                    continue
                await self.reduce_segments(pending)
            except asyncio.CancelledError:  # pragma: no cover - shutdown
                return
            except Exception as error:  # pragma: no cover - defensive
                self.record_trace(kind="error", label="State reduction failed", error=str(error))

    async def reduce_segments(self, segment_ids: list[str]) -> None:
        segments = [segment for segment in self.state.recent_transcript if segment.id in segment_ids]
        if not segments:
            return
        before_version = self.state.version
        reduce_started = time.perf_counter()
        result = await self.engines.reducer.reduce(
            self.state,
            segments,
            force_deterministic=self.settings.reducer_mode == "deterministic",
        )
        self.metrics.record(
            STAGE_REDUCE_DONE,
            duration_ms=(time.perf_counter() - reduce_started) * 1000.0,
            reducer=result.reducer,
            operations=len(result.operations),
            rejected=len(result.rejected),
            segments=len(segments),
        )
        if not result.operations:
            self.emit("state_unchanged", reason=result.notes, reducer=result.reducer)
            return

        outcome = apply_operations(self.state, result.operations, metrics=self.metrics)
        if not outcome.applied:
            self.emit(
                "state_unchanged",
                reason="all operations rejected",
                rejected=outcome.rejected or result.rejected,
            )
            return

        changed_fact_ids = outcome.touched_fact_ids()
        self.emit(
            "state_updated",
            version=self.state.version,
            reducer=result.reducer,
            operations=[
                {
                    "op": applied.op.op,
                    "action": applied.action,
                    "fact_id": applied.fact_id,
                    "kind": applied.op.kind,
                    "detail": applied.detail,
                    "source_ids": applied.op.source_ids,
                }
                for applied in outcome.applied
            ],
            rejected=outcome.rejected + result.rejected,
            note=result.notes,
            partial=(self.state.version == before_version),
        )
        self.record_trace(
            kind="reduction",
            label=f"State reduced by {result.reducer}",
            source_segment_ids=segment_ids,
            source_fact_ids=changed_fact_ids,
            latency_ms=None,
            detail={
                "added": sum(1 for applied in outcome.applied if applied.action == "added"),
                "updated": sum(1 for applied in outcome.applied if applied.action in {"updated", "resolved", "merged"}),
                "rejected": outcome.rejected + result.rejected,
            },
        )
        if self.engines.warmer is not None:
            # The next reduce call will send this state plus new segments, so
            # pre-filling it now makes that call's prefill nearly free.
            from backend.llm.state_reducer import build_reducer_messages

            self.engines.warmer.schedule(
                key=f"reduce:{self.state.version}",
                messages=build_reducer_messages(self.state, []),
            )
        if self.settings.surveillance_enabled and changed_fact_ids:
            self._surveillance_trigger.set()

    # -- surveillance -------------------------------------------------------
    async def _surveillance_worker(self) -> None:
        while self._running:
            try:
                await self._surveillance_trigger.wait()
                self._surveillance_trigger.clear()
                await asyncio.sleep(self.settings.surveillance_debounce_seconds)
                await self.run_surveillance()
            except asyncio.CancelledError:  # pragma: no cover - shutdown
                return
            except Exception as error:  # pragma: no cover - defensive
                self.record_trace(kind="error", label="Surveillance failed", error=str(error))

    async def evaluate_mode(self, *, force: bool = False) -> bool:
        """Ask Jev to classify the case as diagnostic and/or management.

        Only runs periodically, and never when the clinician has set the mode.
        Returns True when the mode changed.
        """

        from backend.typesafe.questions import case_mode_questions

        controller = self.mode
        if not force and not controller.should_evaluate(self.state.version):
            return False
        if controller.clinician_override and not force:
            return False

        controller.mark_evaluated(self.state.version)
        state = self.jev_state()
        outcome = await self.engines.jev.ask(state, case_mode_questions())
        changed = controller.apply_jev_result(outcome)

        self.record_trace(
            kind="mode",
            label=f"Case mode: {controller.mode.label}",
            question_id="case_mode.diagnostic,case_mode.management",
            question_type="noul",
            noul=controller.mode.confidence,
            latency_ms=outcome.latency_ms,
            jev_latency_ms=outcome.latency_ms,
            simulated=outcome.simulated,
            detail={
                "mode": controller.mode.label,
                "diagnostic": controller.mode.diagnostic,
                "management": controller.mode.management,
                "source": controller.mode.source,
                "probabilities": controller.mode.probabilities,
                "changed": changed,
                "rationale": controller.mode.rationale,
            },
        )
        if changed:
            self.emit("mode_changed", mode=controller.mode.to_dict(), history=controller.history[-3:])
        return changed

    def set_mode(self, *, diagnostic: bool, management: bool) -> dict[str, Any]:
        mode = self.mode.set_by_clinician(diagnostic, management)
        self.record_trace(
            kind="mode",
            label=f"Case mode set by clinician: {mode.label}",
            question_type="clinician",
            detail={"mode": mode.label, "source": "clinician"},
        )
        self.emit("mode_changed", mode=mode.to_dict(), history=self.mode.history[-3:])
        return mode.to_dict()

    def hand_mode_to_jev(self) -> dict[str, Any]:
        mode = self.mode.hand_to_jev()
        self.record_trace(
            kind="mode",
            label="Case mode handed back to Jev",
            question_type="clinician",
            detail={"mode": mode.label, "source": "clinician"},
        )
        self.emit("mode_changed", mode=mode.to_dict(), history=self.mode.history[-3:])
        return mode.to_dict()

    async def run_surveillance(self) -> list[Insight]:
        if not self.mode.clinician_override:
            await self.evaluate_mode()
        insights = await evaluate_watchers(self)
        self.insights.extend(insights)
        if insights:
            self.metrics.record("alert_surfaced", duration_ms=None, count=len(insights))
        return insights

    def dismiss_insight(self, insight_id: str) -> Insight | None:
        for insight in self.insights:
            if insight.id == insight_id:
                insight.status = "dismissed"
                state = self.watcher_states.get(insight.watcher_id)
                if state is not None:
                    state.dismiss(self.settings.surveillance_debounce_seconds * 0 + 1800.0)
                self.emit("insight_updated", insight=insight.model_dump(mode="json"))
                return insight
        return None

    def review_insight(self, insight_id: str) -> Insight | None:
        for insight in self.insights:
            if insight.id == insight_id:
                insight.status = "reviewed"
                self.emit("insight_updated", insight=insight.model_dump(mode="json"))
                return insight
        return None

    # -- questions ----------------------------------------------------------
    async def ask(self, request: str) -> Answer:
        return await answer_question(self, request)

    def schedule_evidence(self, answer: Answer, jev_state: dict) -> None:
        """Retrieve external evidence off the critical path.

        Retrieval is a network call to a public service taking seconds, while the
        structured answer is ready in about a second. The clinician gets the answer
        immediately and the evidence arrives as a separate event when it is ready.
        """


        if self.engines.evidence is None or not self.engines.evidence.enabled:
            return
        task = asyncio.create_task(
            self._run_evidence(answer, jev_state),
            name=f"evidence-{answer.id}",
        )
        self._background.append(task)

    async def _run_evidence(self, answer: Answer, jev_state: dict) -> None:
        from backend.orchestration.question_engine import _attach_evidence

        try:
            await _attach_evidence(self, answer, jev_state)
        except Exception as error:  # pragma: no cover - defensive
            self.record_trace(kind="error", label="Evidence retrieval failed", error=str(error))

    # -- state export -------------------------------------------------------
    def jev_state(self, *, user_request: str | None = None) -> dict[str, Any]:
        payload = self.state.to_jev_state(transcript_turns=16)
        if user_request:
            payload["user_request"] = user_request
        redacted, report = self._redactor.redact_state(payload)
        if report.total_removed:
            self.privacy = report
        return redacted

    def add_document_text(
        self,
        content: str,
        *,
        source_type: str = "pathology",
        description: str = "supplied document",
    ) -> None:
        self.record_trace(
            kind="retrieval",
            label=f"Document received: {description}",
            detail={"source_type": source_type, "chars": len(content)},
        )
        self.emit("document_received", description=description, source_type=source_type)

    # -- snapshot -----------------------------------------------------------
    def components(self) -> list[ComponentStatus]:
        jev = self.engines.jev
        llm = self.engines.llm
        return [
            ComponentStatus(
                name="Omi Med STT (remote)" if self.settings.asr_mode == "remote" else "Omi Med STT v1 (MLX q8)",
                kind="external" if self.settings.asr_mode == "remote" else "local",
                available=getattr(self, "_asr_available", False),
                detail=getattr(self, "_asr_detail", "not started"),
                mode=self.settings.asr_mode,
            ),
            ComponentStatus(
                name="Qwen (remote)" if self.settings.qwen_is_remote else "Local Qwen (MLX)",
                kind="external" if self.settings.qwen_is_remote else "local",
                available=llm.available and not llm.simulated,
                detail=llm.last_error or (f"{self.settings.qwen_model}"),
                mode=self.settings.qwen_mode,
            ),
            ComponentStatus(
                name=jev.name,
                kind="external" if self.settings.resolved_jev_mode() in {"live", "gateway"} else "local",
                available=jev.available,
                detail=(
                    "simulated decision engine (demo only)" if jev.simulated else jev.last_error or self.settings.typesafe_model
                ),
                mode=self.settings.resolved_jev_mode(),
            ),
            ComponentStatus(
                name="Disease ontology",
                kind="local",
                available=True,
                detail=(
                    f"{len(self.engines.ontology.diseases.diseases)} conditions, "
                    f"MeSH {self.engines.ontology.diseases.mesh_release}"
                ),
            ),
        ]

    def snapshot(self) -> ConsultationSnapshot:
        from backend.clinical_state.models import FactSection

        facts = {section.value: self.state.section_list(section) for section in FactSection}
        return ConsultationSnapshot(
            consultation_id=self.id,
            version=self.state.version,
            title=self.title,
            started_at=self.started_at,
            patients_note=self.note,
            demographics=self.state.demographics.model_dump(),
            presenting_problem=self.state.presenting_problem,
            facts=facts,
            transcript=self.transcript,
            partial_transcript=self._partial_text,
            insights=self.insights,
            disposition=self.disposition,
            answers=self.answers,
            components=self.components(),
            privacy={
                "enabled": self.privacy.enabled,
                "summary": self.privacy.summary(),
                "counts": self.privacy.counts,
                "keys_removed": sorted(set(self.privacy.keys_removed)),
                "target": "TypeSafe Jev (external)",
            },
            metrics_summary=self.metrics.summary(),
            case_mode=self.mode.mode.to_dict(),
            mode_history=self.mode.history[-10:],
            mode_clinician_override=self.mode.clinician_override,
            watchers=[
                {
                    "watcher_id": watcher.watcher_id,
                    "previous_probability": watcher.previous_probability,
                    "highest_probability": watcher.highest_probability,
                    "trigger_count": watcher.trigger_count,
                    "evaluated_count": watcher.evaluated_count,
                    "last_triggered_at": watcher.last_triggered_at,
                    "dismissed_until": watcher.dismissed_until,
                    "last_state_version": watcher.last_state_version,
                }
                for watcher in self.watcher_states.values()
            ],
        )

    def facts_for_citation(self, citation: str) -> ClinicalFact | None:
        if not citation.startswith("fact:"):
            return None
        return self.state.get_fact(citation.split(":", 1)[1])


class ConsultationManager:
    """Owns engines and the set of live consultations."""

    def __init__(
        self,
        settings: Settings,
        engines: Engines,
        metrics: Metrics,
        bus: EventBus,
    ) -> None:
        self.settings = settings
        self.engines = engines
        self.metrics = metrics
        self.bus = bus
        self._consultations: dict[str, Consultation] = {}

    def create(
        self,
        *,
        title: str = "Consultation",
        note: str = "",
        consultation_id: str | None = None,
        asr_available: bool | None = None,
        asr_detail: str | None = None,
    ) -> Consultation:
        consultation_id = consultation_id or f"consult_{uuid.uuid4().hex[:8]}"
        consultation = Consultation(
            consultation_id,
            settings=self.settings,
            engines=self.engines,
            metrics=self.metrics,
            bus=self.bus,
            title=title,
            note=note,
        )
        if asr_available is not None:
            consultation._asr_available = asr_available
        if asr_detail is not None:
            consultation._asr_detail = asr_detail
        self._consultations[consultation_id] = consultation
        return consultation

    def get(self, consultation_id: str) -> Consultation | None:
        return self._consultations.get(consultation_id)

    def list_ids(self) -> list[str]:
        return list(self._consultations)

    async def close(self, consultation_id: str) -> None:
        consultation = self._consultations.pop(consultation_id, None)
        if consultation is not None:
            await consultation.stop()
