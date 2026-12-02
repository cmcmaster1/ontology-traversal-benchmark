"""Rolling near-live transcription.

The model is *not* streaming, so the strategy is:

1. keep a time-indexed ring buffer of microphone audio;
2. use VAD to decide whether the current window contains speech;
3. re-transcribe an overlapping rolling window and reconcile it with the text
   already accumulated for the current utterance;
4. emit **partial** text for the in-progress utterance (replacing, never
   appending fragments) and a single **final** segment when speech stops.

The reconciliation uses the Omi runtime's own ``merge_overlap`` so no transcript
fragment is repeated.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from backend.audio.chunker import AudioRingBuffer, EnergyVAD
from backend.audio.omi_asr import ASRBackend
from backend.obs.metrics import STAGE_ASR_DONE, STAGE_ASR_START, STAGE_AUDIO_CHUNK, STAGE_TRANSCRIPT_FINAL, Metrics

logger = logging.getLogger(__name__)


@dataclass
class TranscriptEvent:
    kind: Literal["partial", "final", "error", "ready"]
    text: str
    start_s: float
    end_s: float
    error: str | None = None


def _merge_overlap(existing: str, addition: str) -> str:
    try:
        from omi_stt.merge import merge_overlap

        return merge_overlap(existing, addition)
    except Exception:  # pragma: no cover - fallback when the runtime is absent
        existing = " ".join(existing.split())
        addition = " ".join(addition.split())
        if not existing:
            return addition
        if not addition:
            return existing
        a, b = existing.split(), addition.split()
        for n in range(min(80, len(a), len(b)), 0, -1):
            if [w.lower() for w in a[-n:]] == [w.lower() for w in b[:n]]:
                return " ".join(a + b[n:])
        return f"{existing} {addition}".strip()


class RollingTranscriber:
    def __init__(
        self,
        backend: ASRBackend,
        *,
        sample_rate: int = 16000,
        chunk_seconds: float = 2.5,
        context_seconds: float = 12.0,
        overlap_seconds: float = 1.5,
        min_utterance_seconds: float = 0.8,
        metrics: Metrics | None = None,
    ) -> None:
        self.backend = backend
        self.sample_rate = sample_rate
        self.chunk_seconds = max(0.5, chunk_seconds)
        self.context_seconds = max(self.chunk_seconds, context_seconds)
        self.overlap_seconds = overlap_seconds
        self.min_utterance_seconds = min_utterance_seconds
        self._metrics = metrics
        self._vad = EnergyVAD(sample_rate=sample_rate)
        self._buffer = AudioRingBuffer(sample_rate)
        self._stop = False
        self._finalised_upto_s = 0.0
        self._segment_start_s = 0.0
        self._pending = ""
        self._speech_active = False
        self._last_speech_at = 0.0
        self._accumulated = 0.0
        self._speech_started_at: float | None = None

    def stop(self) -> None:
        self._stop = True

    async def run(
        self,
        frames: AsyncIterator[np.ndarray],
        emit: Callable[[TranscriptEvent], Awaitable[None]],
    ) -> None:
        async for frame in frames:
            if self._stop:
                break
            self._buffer.append(frame)
            self._accumulated += len(frame) / self.sample_rate
            if self._metrics is not None:
                self._metrics.record(STAGE_AUDIO_CHUNK, duration_ms=None, seconds=len(frame) / self.sample_rate)
            if self._accumulated >= self.chunk_seconds:
                self._accumulated = 0.0
                await self._pass(emit)
        await self._flush(emit)

    async def _pass(self, emit: Callable[[TranscriptEvent], Awaitable[None]]) -> None:
        now = self._buffer.total_seconds
        if now <= 0:
            return
        window_start = max(self._finalised_upto_s - 0.15, now - self.context_seconds)
        audio = self._buffer.read(window_start, now)
        decision = self._vad.decide(audio)

        if not decision.has_speech:
            if self._speech_active and (now - self._last_speech_at) >= max(1.0, self.overlap_seconds):
                await self._finalise(now, emit)
            return

        self._last_speech_at = now
        if not self._speech_active:
            self._speech_active = True
            self._segment_start_s = max(self._finalised_upto_s, window_start)
            self._speech_started_at = time.time()

        if (now - self._segment_start_s) < self.min_utterance_seconds:
            return

        if self._metrics is not None:
            self._metrics.record(STAGE_ASR_START, duration_ms=None, window_seconds=now - window_start, final=False)
        started = time.perf_counter()
        hypothesis = await self.backend.transcribe_window(
            audio, self.sample_rate, window_start_s=window_start, window_end_s=now, final=False
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if self._metrics is not None:
            self._metrics.record(
                STAGE_ASR_DONE,
                duration_ms=elapsed_ms,
                final=False,
                chars=len(hypothesis.text),
                error=hypothesis.error,
            )

        if hypothesis.error:
            await emit(
                TranscriptEvent(
                    kind="error",
                    text="",
                    start_s=self._segment_start_s,
                    end_s=now,
                    error=hypothesis.error,
                )
            )
            return
        if not hypothesis.text:
            return

        merged = _merge_overlap(self._pending, hypothesis.text)
        if merged == self._pending:
            return
        self._pending = merged
        await emit(
            TranscriptEvent(kind="partial", text=self._pending, start_s=self._segment_start_s, end_s=now)
        )

    async def _finalise(self, now: float, emit: Callable[[TranscriptEvent], Awaitable[None]]) -> None:
        segment_start = self._segment_start_s
        audio = self._buffer.read(segment_start, now)
        text = self._pending
        if audio.size > 0:
            started = time.perf_counter()
            hypothesis = await self.backend.transcribe_window(
                audio, self.sample_rate, window_start_s=segment_start, window_end_s=now, final=True
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if self._metrics is not None:
                self._metrics.record(
                    STAGE_ASR_DONE,
                    duration_ms=elapsed_ms,
                    final=True,
                    chars=len(hypothesis.text),
                    error=hypothesis.error,
                )
            if hypothesis.text:
                text = _merge_overlap(text, hypothesis.text)

        if text.strip():
            if self._metrics is not None:
                self._metrics.record(
                    STAGE_TRANSCRIPT_FINAL,
                    duration_ms=None,
                    chars=len(text),
                    utterance_s=now - segment_start,
                    asr_to_final_ms=(time.time() - self._speech_started_at) * 1000.0 if self._speech_started_at else None,
                )
            await emit(TranscriptEvent(kind="final", text=text.strip(), start_s=segment_start, end_s=now))

        self._finalised_upto_s = now
        self._segment_start_s = now
        self._pending = ""
        self._speech_active = False
        self._speech_started_at = None

    async def _flush(self, emit: Callable[[TranscriptEvent], Awaitable[None]]) -> None:
        now = self._buffer.total_seconds
        if self._speech_active or self._pending:
            await self._finalise(now, emit)
