"""Stage-level instrumentation.

Every component records its own metrics here. The developer trace panel reads
the same records, so the numbers shown to the clinician are the numbers the
system measured, never estimates.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

# Canonical stage names used across the pipeline.
STAGE_AUDIO_CHUNK = "audio_chunk_ready"
STAGE_ASR_START = "asr_started"
STAGE_ASR_DONE = "asr_completed"
STAGE_TRANSCRIPT_FINAL = "transcript_finalised"
STAGE_REDUCE_START = "state_reduction_started"
STAGE_REDUCE_DONE = "state_reduction_completed"
STAGE_JEV_START = "jev_request_started"
STAGE_JEV_DONE = "jev_request_completed"
STAGE_WATCHER = "watcher_evaluated"
STAGE_ALERT = "alert_surfaced"
STAGE_QWEN_START = "qwen_synthesis_started"
STAGE_QWEN_DONE = "qwen_synthesis_completed"
STAGE_QWEN_WARM = "qwen_prefix_warmed"
STAGE_EVIDENCE = "evidence_retrieved"
STAGE_ANSWER = "answer_rendered"

STAGES = (
    STAGE_AUDIO_CHUNK,
    STAGE_ASR_START,
    STAGE_ASR_DONE,
    STAGE_TRANSCRIPT_FINAL,
    STAGE_REDUCE_START,
    STAGE_REDUCE_DONE,
    STAGE_JEV_START,
    STAGE_JEV_DONE,
    STAGE_WATCHER,
    STAGE_ALERT,
    STAGE_QWEN_START,
    STAGE_QWEN_DONE,
    STAGE_QWEN_WARM,
    STAGE_EVIDENCE,
    STAGE_ANSWER,
)


@dataclass(frozen=True)
class StageRecord:
    stage: str
    at: float
    duration_ms: float | None
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class StageTimer:
    """Context manager that records a stage record on exit."""

    def __init__(self, metrics: Metrics | None, stage: str, **detail: Any) -> None:
        self._metrics = metrics
        self._stage = stage
        self._detail = detail
        self._start = 0.0

    def __enter__(self) -> StageTimer:
        self._start = time.perf_counter()
        if self._metrics is not None:
            self._metrics.record(self._stage, duration_ms=None, phase="start", **self._detail)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        duration_ms = (time.perf_counter() - self._start) * 1000.0
        if self._metrics is not None:
            self._metrics.record(
                self._stage,
                duration_ms=duration_ms,
                error=str(exc) if exc is not None else None,
                **self._detail,
            )
        return None


class Metrics:
    """Bounded in-memory metric store with a per-stage latency summary."""

    def __init__(self, capacity: int = 2000) -> None:
        self._records: deque[StageRecord] = deque(maxlen=capacity)
        self._by_stage: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=500))

    def record(
        self,
        stage: str,
        *,
        duration_ms: float | None,
        phase: str = "complete",
        error: str | None = None,
        **detail: Any,
    ) -> StageRecord:
        payload = {"phase": phase, **detail}
        record = StageRecord(
            stage=stage,
            at=time.time(),
            duration_ms=duration_ms,
            detail=payload,
            error=error,
        )
        self._records.append(record)
        if duration_ms is not None and error is None:
            self._by_stage[stage].append(duration_ms)
        return record

    def recent(self, limit: int = 200) -> list[StageRecord]:
        return list(self._records)[-limit:]

    def summary(self) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for stage, samples in self._by_stage.items():
            if not samples:
                continue
            values = sorted(samples)
            count = len(values)
            summary[stage] = {
                "count": float(count),
                "min_ms": round(values[0], 2),
                "p50_ms": round(values[count // 2], 2),
                "p95_ms": round(values[min(count - 1, int(count * 0.95))], 2),
                "max_ms": round(values[-1], 2),
                "mean_ms": round(sum(values) / count, 2),
            }
        return summary
