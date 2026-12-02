"""Speech-to-text backends.

``OmiMLXASRBackend`` uses the official Omi runtime *in process*: it calls
``omi_stt.mlx_runtime.transcribe_mlx``, which loads the MLX checkpoint once
(``lru_cache``) and keeps it resident, so no fresh process is spawned and no
model is reloaded per chunk. Chunk overlap is reconciled with the runtime's own
``omi_stt.merge.merge_overlap``.

``SimulatedASRBackend`` produces nothing: replay mode supplies transcripts
directly, and manual entry is always available.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ASRHypothesis:
    text: str
    start_s: float
    end_s: float
    final: bool
    confidence: float | None = None
    error: str | None = None


@runtime_checkable
class ASRBackend(Protocol):
    name: str
    simulated: bool

    async def transcribe_window(
        self, audio: np.ndarray, sample_rate: int, *, window_start_s: float, window_end_s: float, final: bool
    ) -> ASRHypothesis: ...

    async def aclose(self) -> None: ...

    @property
    def available(self) -> bool: ...

    @property
    def last_error(self) -> str | None: ...


def write_wav_int16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


class OmiMLXASRBackend:
    """In-process Omi Med STT v1 (MLX q8). The model stays loaded."""

    name = "omi-med-stt-v1-mlx-q8"
    simulated = False

    def __init__(self, model_repo: str = "omi-health/omi-med-stt-v1-mlx-q8") -> None:
        self._model_repo = model_repo
        self._available = False
        self._last_error: str | None = None
        self._lock = asyncio.Lock()
        self._warm = False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def warm(self) -> bool:
        """Load the model once, off the event loop."""

        def _load() -> None:
            from omi_stt.mlx_runtime import _load_model

            _load_model(self._model_repo)

        try:
            await asyncio.to_thread(_load)
        except Exception as error:  # pragma: no cover - depends on local runtime
            self._available = False
            self._last_error = str(error)
            logger.warning("Omi MLX runtime unavailable: %s", error)
            return False
        self._available = True
        self._warm = True
        self._last_error = None
        return True

    async def transcribe_window(
        self, audio: np.ndarray, sample_rate: int, *, window_start_s: float, window_end_s: float, final: bool
    ) -> ASRHypothesis:
        if audio.size == 0:
            return ASRHypothesis(text="", start_s=window_start_s, end_s=window_end_s, final=final)

        def _run() -> str:
            from omi_stt.mlx_runtime import transcribe_mlx

            temp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                    temp_path = Path(handle.name)
                write_wav_int16(temp_path, audio, sample_rate)
                texts = transcribe_mlx([temp_path], self._model_repo)
                return texts[0] if texts else ""
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

        async with self._lock:
            try:
                text = await asyncio.to_thread(_run)
            except Exception as error:  # pragma: no cover - depends on local runtime
                self._last_error = str(error)
                return ASRHypothesis(
                    text="",
                    start_s=window_start_s,
                    end_s=window_end_s,
                    final=final,
                    error=str(error),
                )

        self._last_error = None
        return ASRHypothesis(text=text.strip(), start_s=window_start_s, end_s=window_end_s, final=final)

    async def aclose(self) -> None:
        return None


class SimulatedASRBackend:
    """No-op backend for replay mode and for when no local runtime is present."""

    name = "simulated"
    simulated = True

    def __init__(self, reason: str = "simulated ASR") -> None:
        self._reason = reason

    @property
    def available(self) -> bool:
        return False

    @property
    def last_error(self) -> str | None:
        return self._reason

    async def transcribe_window(
        self, audio: np.ndarray, sample_rate: int, *, window_start_s: float, window_end_s: float, final: bool
    ) -> ASRHypothesis:
        del audio, sample_rate
        return ASRHypothesis(text="", start_s=window_start_s, end_s=window_end_s, final=final)

    async def aclose(self) -> None:
        return None


def build_asr_backend(mode: str, model_repo: str) -> ASRBackend:
    """Choose an ASR backend. Never silently pretends a model ran."""

    if mode == "simulated":
        return SimulatedASRBackend("ASR_MODE=simulated")
    backend = OmiMLXASRBackend(model_repo)
    if mode == "omi":
        return backend
    # auto: probe the runtime without committing, and fall back with a reason.
    try:
        import omi_stt.mlx_runtime  # noqa: F401
    except Exception as error:  # pragma: no cover - depends on local runtime
        return SimulatedASRBackend(f"omi-med-stt unavailable: {error}")
    return backend
