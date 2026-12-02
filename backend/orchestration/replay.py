"""Replay a synthetic consultation into a live session.

Used for demonstration and for the offline evaluation harness. It goes through
exactly the same pipeline as the microphone path: transcript -> reduction ->
state -> background surveillance -> questions. Nothing is faked or short-cut.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from backend.clinical_state.models import StateOperation
from backend.orchestration.cases import DemoCase
from backend.orchestration.consultation import REDUCE_DEBOUNCE_SECONDS, Consultation


@dataclass
class ExpectationResult:
    expectation: dict[str, Any]
    passed: bool
    detail: str


@dataclass
class ReplayResult:
    case_id: str
    segments_fed: int = 0
    insights_raised: list[str] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)
    expectation_results: list[ExpectationResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def summary(self) -> dict[str, Any]:
        passed = sum(1 for item in self.expectation_results if item.passed)
        return {
            "case_id": self.case_id,
            "segments_fed": self.segments_fed,
            "insights": self.insights_raised,
            "questions_asked": [answer["request"] for answer in self.answers],
            "expectations_passed": passed,
            "expectations_total": len(self.expectation_results),
            "duration_s": (self.finished_at or time.time()) - self.started_at,
        }


class ReplayRunner:
    def __init__(self, consultation: Consultation, case: DemoCase) -> None:
        self.consultation = consultation
        self.case = case
        self.result = ReplayResult(case_id=case.id)
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self.on_segment: Callable[[int, Consultation, list[Any]], Awaitable[None]] | None = None
        self.always_surveil = False
        self.realtime = True

    # -- setup --------------------------------------------------------------
    def apply_demographics(self) -> None:
        age = self.case.demographics.get("age")
        sex = self.case.demographics.get("sex")
        if age is not None:
            self.consultation.state.demographics.age = int(age)
        if sex:
            self.consultation.state.demographics.sex = str(sex)
        self.consultation.note = self.case.note
        self.consultation.title = self.case.title

    def _result_operations(self, after_segment: int) -> list[StateOperation]:
        operations: list[StateOperation] = []
        for result in self.case.external_results:
            if result.after_segment != after_segment:
                continue
            segment_id = self._segment_id_for(after_segment)
            operations.append(
                StateOperation(
                    op="ADD",
                    kind=result.kind,
                    label=result.label or result.kind.replace("_", " "),
                    value=result.value,
                    unit=result.unit,
                    status=result.status,  # type: ignore[arg-type]
                    source_type=result.source_type,  # type: ignore[arg-type]
                    source_ids=[segment_id],
                    origin="objective",
                    reason="synthetic external result",
                )
            )
        return operations

    def _segment_id_for(self, index: int) -> str:
        segments = self.consultation.transcript
        if 1 <= index <= len(segments):
            return segments[index - 1].id
        return f"seg_{index:03d}"

    # -- running ------------------------------------------------------------
    async def run(self, *, speed: float | None = None, realtime: bool | None = None) -> ReplayResult:
        if realtime is not None:
            self.realtime = realtime
        speed = speed or self.case.speed_factor or 1.0
        base_delay = 3.5 / max(0.1, speed)
        self.apply_demographics()

        for index, line in enumerate(self.case.script, start=1):
            if self._stop.is_set():
                break
            start_s = (index - 1) * 4.0
            end_s = index * 4.0
            segment = self.consultation.add_segment(
                line.text, start_s, end_s, speaker=line.speaker, source="asr"
            )
            self.result.segments_fed = index

            operations = self._result_operations(index)
            if operations:
                await self._apply_external_results(index, operations)

            if self.realtime:
                await self._settle()
            elif segment is not None:
                # Deterministic, sleep-free reduction for the evaluation harness.
                self.consultation._pending_segment_ids.clear()
                await self.consultation.reduce_segments([segment.id])

            trace_before = len(self.consultation.traces.recent(limit=10_000))
            if self.always_surveil or any(item.after_segment == index for item in self.case.expectations):
                await self.consultation.run_surveillance()
            new_traces = self.consultation.traces.recent(limit=10_000)[trace_before:]

            if self.on_segment is not None:
                await self.on_segment(index, self.consultation, new_traces)

            await self._run_expectations(index)
            if self.realtime and index < len(self.case.script):
                await asyncio.sleep(base_delay)

        await self._run_final_questions()
        self.result.finished_at = time.time()
        self.consultation.emit("replay_finished", result=self.result.summary())
        return self.result

    async def start(self, *, speed: float | None = None) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self.run(speed=speed), name=f"replay-{self.case.id}")

    def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _apply_external_results(self, index: int, operations: list[StateOperation]) -> None:
        from backend.clinical_state.reducer import apply_operations

        outcome = apply_operations(self.consultation.state, operations, metrics=self.consultation.metrics)
        self.consultation.emit(
            "state_updated",
            version=self.consultation.state.version,
            reducer="external-result",
            operations=[
                {"op": applied.op.op, "action": applied.action, "kind": applied.op.kind, "fact_id": applied.fact_id}
                for applied in outcome.applied
            ],
            rejected=outcome.rejected,
            note=f"external result after segment {index}",
            partial=False,
        )
        if outcome.applied:
            self.consultation._surveillance_trigger.set()

    async def _settle(self) -> None:
        await asyncio.sleep(REDUCE_DEBOUNCE_SECONDS + 0.35)

    async def _run_expectations(self, segment_index: int) -> None:
        triggered = [item for item in self.case.expectations if item.after_segment == segment_index]
        if not triggered:
            return
        if any(item.watcher for item in triggered):
            await self.consultation.run_surveillance()
            raised = {insight.watcher_id for insight in self.consultation.insights}
            for item in triggered:
                if not item.watcher:
                    continue
                fired = item.watcher in raised
                expected = bool(item.expected)
                self.result.expectation_results.append(
                    ExpectationResult(
                        expectation=item.model_dump(),
                        passed=fired == expected,
                        detail=f"watcher {item.watcher} fired={fired}, expected={expected}",
                    )
                )
        for item in triggered:
            if not item.question:
                continue
            await self._ask(item)

    async def _run_final_questions(self) -> None:
        asked = {entry["request"] for entry in self.result.answers}
        for item in self.case.expectations:
            if item.question and item.question not in asked:
                await self._ask(item)

    async def _ask(self, item: Any) -> None:
        answer = await self.consultation.ask(item.question)
        self.result.answers.append(
            {
                "request": answer.request,
                "intent": answer.intent,
                "candidates": [candidate.disease_id for candidate in answer.candidates],
                "total_latency_ms": answer.total_latency_ms,
                "rendered_by": answer.rendered_by,
            }
        )
        passed = True
        details: list[str] = []
        if item.expected_intent:
            intent_ok = answer.intent == item.expected_intent
            passed = passed and intent_ok
            details.append(f"intent {answer.intent} (expected {item.expected_intent}) ok={intent_ok}")
        if item.expected_candidates:
            found = [candidate.disease_id for candidate in answer.candidates]
            missing = [candidate for candidate in item.expected_candidates if candidate not in found]
            passed = passed and not missing
            details.append(f"candidates {found} missing={missing}")
        self.result.expectation_results.append(
            ExpectationResult(
                expectation=item.model_dump(),
                passed=passed,
                detail="; ".join(details) or "no specific expectation",
            )
        )
