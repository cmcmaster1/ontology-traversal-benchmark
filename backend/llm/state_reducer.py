"""Incremental structured-state reduction.

Qwen receives the previous structured state plus only the *new* finalised
segments, and returns JSON operations. Every operation is validated with
Pydantic and against the segment ids it claims to cite. A malformed or
unsupported response never destroys state: the reducer falls back to the
deterministic extractor, and rejected operations are reported.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from pydantic import ValidationError

from backend.clinical_state.extract import extract_operations
from backend.clinical_state.models import (
    ClinicalFact,
    FactSection,
    PatientState,
    ReductionResult,
    StateOperation,
    TranscriptSegment,
)
from backend.llm.client import ChatMessage, LLMUnavailable, LocalLLM
from backend.llm.prompts import (
    STATE_REDUCER_USER,
    render_state_reducer_system,
    segments_payload,
)
from backend.obs.metrics import STAGE_REDUCE_DONE, STAGE_REDUCE_START, Metrics, StageTimer

_REDUCER_SYSTEM = render_state_reducer_system()

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

ALLOWED_SECTIONS = {section.value for section in FactSection}


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    fenced = _JSON_FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    candidate = candidate.strip()
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def parse_operations(payload: Any, *, valid_segment_ids: set[str] | None = None) -> tuple[list[StateOperation], list[str]]:
    """Validate a reducer payload into operations, rejecting anything unsafe."""

    operations: list[StateOperation] = []
    rejected: list[str] = []
    raw_operations = payload.get("operations") if isinstance(payload, dict) else payload
    if not isinstance(raw_operations, list):
        return [], ["payload did not contain an operations list"]

    for index, raw in enumerate(raw_operations):
        if not isinstance(raw, dict):
            rejected.append(f"operation {index}: not an object")
            continue
        try:
            operation = StateOperation.model_validate(raw)
        except ValidationError as error:
            rejected.append(f"operation {index}: {error.errors()[0].get('msg', 'invalid')}")
            continue

        if operation.op == "NO_CHANGE":
            operations.append(operation)
            continue

        if operation.section is not None and operation.section.value not in ALLOWED_SECTIONS:
            rejected.append(f"operation {index}: unknown section {operation.section}")
            continue

        if valid_segment_ids is not None:
            unknown = [source for source in operation.source_ids if source not in valid_segment_ids]
            if unknown:
                rejected.append(f"operation {index}: cites unknown segment ids {unknown}")
                continue
            if operation.op in {"ADD", "UPDATE", "RESOLVE"} and not operation.source_ids:
                rejected.append(f"operation {index}: {operation.op} without source_ids")
                continue

        operations.append(operation)
    return operations, rejected


def build_reducer_messages(state: PatientState, new_segments: list[TranscriptSegment]) -> list[ChatMessage]:
    """Build the exact reducer prompt.

    Warming calls this with an empty segment list, so the system instructions and
    the structured state are byte-identical to the next real call and the server
    can reuse their cached KV blocks.
    """

    state_json = json.dumps(state.to_jev_state(transcript_turns=6), separators=(",", ":"), default=str)
    segments = [
        {"segment_id": segment.id, "speaker": segment.speaker, "text": segment.text}
        for segment in new_segments
    ]
    return [
        ChatMessage(role="system", content=_REDUCER_SYSTEM),
        ChatMessage(
            role="user",
            content=STATE_REDUCER_USER.format(
                state_json=state_json,
                segments_json=segments_payload(segments),
            ),
        ),
    ]


class StateReducer:
    def __init__(self, llm: LocalLLM, *, metrics: Metrics | None = None) -> None:
        self._llm = llm
        self._metrics = metrics

    async def reduce(
        self,
        state: PatientState,
        new_segments: list[TranscriptSegment],
        *,
        force_deterministic: bool = False,
    ) -> ReductionResult:
        if not new_segments:
            return ReductionResult(operations=[], reducer="noop", notes="no new segments")

        if force_deterministic or self._llm.simulated:
            operations = self._deterministic(new_segments)
            return ReductionResult(
                operations=operations,
                reducer="deterministic",
                notes=f"{len(operations)} operations from deterministic extractor",
            )

        with StageTimer(self._metrics, STAGE_REDUCE_START, segment_count=len(new_segments)) as timer:
            del timer
            try:
                result = await self._reduce_with_llm(state, new_segments)
            except LLMUnavailable as error:
                if self._metrics is not None:
                    self._metrics.record(
                        STAGE_REDUCE_DONE,
                        duration_ms=None,
                        error=f"llm unavailable: {error}",
                        fallback="deterministic",
                    )
                operations = self._deterministic(new_segments)
                return ReductionResult(
                    operations=operations,
                    reducer="deterministic-fallback",
                    notes=f"local model unavailable ({error}); used deterministic extractor",
                )

        if not result.operations:
            # Nothing usable came back (malformed JSON, empty payload, or rejected
            # operations). Fall back to the deterministic extractor rather than
            # losing the segment, and keep the reason visible in the trace.
            operations = self._deterministic(new_segments)
            if operations:
                reason = "; ".join(result.rejected[:2]) or "model returned no operations"
                result.operations = operations
                result.reducer = "deterministic-fallback"
                result.notes = f"{reason}; used deterministic extractor"
        return result

    async def _reduce_with_llm(self, state: PatientState, new_segments: list[TranscriptSegment]) -> ReductionResult:
        messages = build_reducer_messages(state, new_segments)
        started = time.perf_counter()
        result = await self._llm.complete(messages, temperature=0.0, max_tokens=1600, json_mode=True)
        latency_ms = (time.perf_counter() - started) * 1000.0

        payload = _extract_json(result.text)
        if payload is None:
            if self._metrics is not None:
                self._metrics.record(
                    STAGE_REDUCE_DONE,
                    duration_ms=latency_ms,
                    error="unparseable reducer response",
                    fallback="deterministic",
                )
            return ReductionResult(
                operations=[],
                reducer="qwen",
                rejected=["reducer response was not valid JSON"],
                notes="malformed model response ignored; state preserved",
            )

        valid_ids = {segment.id for segment in new_segments}
        operations, rejected = parse_operations(payload, valid_segment_ids=valid_ids)
        if self._metrics is not None:
            self._metrics.record(
                STAGE_REDUCE_DONE,
                duration_ms=latency_ms,
                operations=len(operations),
                rejected=len(rejected),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
        return ReductionResult(
            operations=operations,
            reducer="qwen",
            rejected=rejected,
            notes=payload.get("notes") if isinstance(payload.get("notes"), str) else None,
        )

    @staticmethod
    def _deterministic(new_segments: list[TranscriptSegment]) -> list[StateOperation]:
        operations: list[StateOperation] = []
        for segment in new_segments:
            source_type = "clinician_statement" if segment.speaker == "clinician" else "patient_report"
            operations.extend(
                extract_operations(
                    segment.text,
                    segment.id,
                    source_type=source_type,  # type: ignore[arg-type]
                )
            )
        return operations


def fact_source_ids(state: PatientState) -> set[str]:
    ids: set[str] = set()
    for fact in state.all_facts():
        ids.update(fact.source_ids)
    return ids


def facts_for_segment(state: PatientState, segment_id: str) -> list[ClinicalFact]:
    return [fact for fact in state.all_facts() if segment_id in fact.source_ids]


def rebuild_state_from_segments(segments: list[TranscriptSegment]) -> ReductionResult:
    """Replay helper: rebuild operations deterministically from all segments."""

    return ReductionResult(
        operations=StateReducer._deterministic(segments),
        reducer="deterministic-replay",
        notes=f"replayed {len(segments)} segments",
    )
