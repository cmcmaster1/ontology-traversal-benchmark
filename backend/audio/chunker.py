"""Audio buffering and voice activity detection.

Pure numpy so the demo has no hard dependency on a VAD library. The energy VAD
uses an adaptive noise floor, which is adequate for a quiet consulting room and
is replaceable: ``ASRBackend`` and the transcriber do not care which VAD ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class AudioRingBuffer:
    """A time-indexed rolling buffer of mono float32 audio at a fixed rate."""

    def __init__(self, sample_rate: int, max_seconds: float = 900.0) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self._samples = np.zeros(0, dtype=np.float32)
        self._start_sample = 0

    @property
    def total_seconds(self) -> float:
        return (self._start_sample + len(self._samples)) / self.sample_rate

    def append(self, frame: np.ndarray) -> None:
        if frame.dtype != np.float32:
            frame = frame.astype(np.float32)
        self._samples = np.concatenate([self._samples, frame])
        if len(self._samples) > self.max_samples:
            drop = len(self._samples) - self.max_samples
            self._samples = self._samples[drop:]
            self._start_sample += drop

    def read(self, start_s: float, end_s: float) -> np.ndarray:
        start_index = int(round(start_s * self.sample_rate))
        end_index = int(round(end_s * self.sample_rate))
        offset = start_index - self._start_sample
        length = max(0, end_index - start_index)
        if length == 0:
            return np.zeros(0, dtype=np.float32)
        if offset < 0:
            pad = -offset
            offset = 0
            length = max(0, length - pad)
            return np.concatenate([np.zeros(min(pad, length), dtype=np.float32), self._slice(offset, length)])
        return self._slice(offset, length)

    def _slice(self, offset: int, length: int) -> np.ndarray:
        end = min(len(self._samples), offset + length)
        if offset >= len(self._samples):
            return np.zeros(length, dtype=np.float32)
        chunk = self._samples[offset:end]
        if len(chunk) < length:
            chunk = np.concatenate([chunk, np.zeros(length - len(chunk), dtype=np.float32)])
        return chunk

    def clear(self) -> None:
        self._samples = np.zeros(0, dtype=np.float32)


@dataclass
class VADDecision:
    has_speech: bool
    speech_ratio: float
    rms: float
    noise_floor: float


@dataclass
class EnergyVAD:
    sample_rate: int
    frame_ms: int = 30
    speech_margin_db: float = 8.0
    min_speech_ratio: float = 0.08
    noise_floor: float = 0.0025
    adaptation: float = 0.03
    threshold: float = 0.006
    _calibrated: bool = False
    _history: list[float] = field(default_factory=list)

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    def decide(self, audio: np.ndarray) -> VADDecision:
        if audio.size == 0:
            return VADDecision(False, 0.0, 0.0, self.noise_floor)

        frame = self.frame_samples or 1
        usable = audio[: (audio.size // frame) * frame] if audio.size >= frame else audio
        if usable.size == 0:
            return VADDecision(False, 0.0, 0.0, self.noise_floor)

        frames = usable.reshape(-1, frame)
        rms_values = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        overall_rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))

        if not self._calibrated and rms_values.size:
            quiet = float(np.percentile(rms_values, 20))
            self.noise_floor = max(1e-4, quiet)
            self.threshold = max(self.noise_floor * (10 ** (self.speech_margin_db / 20)), 1e-4)
            self._calibrated = True
        else:
            quiet = float(np.percentile(rms_values, 20))
            if quiet < self.noise_floor * 1.5:
                self.noise_floor = (1 - self.adaptation) * self.noise_floor + self.adaptation * max(1e-4, quiet)
                self.threshold = max(self.noise_floor * (10 ** (self.speech_margin_db / 20)), 1e-4)

        speech_frames = int(np.sum(rms_values > self.threshold))
        ratio = speech_frames / max(1, rms_values.size)
        return VADDecision(ratio >= self.min_speech_ratio, ratio, overall_rms, self.noise_floor)

    def has_speech(self, audio: np.ndarray) -> bool:
        return self.decide(audio).has_speech
