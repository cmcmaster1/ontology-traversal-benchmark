"""Microphone capture.

``sounddevice`` is an optional dependency: if it or the OS audio device is
unavailable, the capture reports that honestly and replay mode remains usable.
"""

from __future__ import annotations

import asyncio
import logging
import queue
from collections.abc import AsyncIterator

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BLOCKSIZE_MS = 100


class MicrophoneCapture:
    def __init__(self, sample_rate: int = 16000, device: int | str | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self.blocksize = int(sample_rate * DEFAULT_BLOCKSIZE_MS / 1000)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream = None
        self._available = False
        self._last_error: str | None = None
        self._running = False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> bool:
        try:
            import sounddevice as sd
        except Exception as error:  # pragma: no cover - optional dependency
            self._last_error = f"sounddevice unavailable: {error}"
            return False

        def _callback(indata, _frames, _time, status) -> None:  # pragma: no cover - audio thread
            if status:
                logger.debug("audio callback status: %s", status)
            mono = np.asarray(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.float32).copy()
            try:
                self._queue.put_nowait(mono)
            except queue.Full:
                pass

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=1,
                dtype="float32",
                device=self.device,
                callback=_callback,
            )
            self._stream.start()
        except Exception as error:  # pragma: no cover - depends on host audio
            self._last_error = f"could not open microphone: {error}"
            self._stream = None
            return False

        self._available = True
        self._running = True
        self._last_error = None
        return True

    async def frames(self) -> AsyncIterator[np.ndarray]:
        if not self._available:
            return
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                frame = await loop.run_in_executor(None, self._queue.get, True, 0.5)
            except queue.Empty:
                continue
            if frame is None:
                break
            yield frame

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # pragma: no cover - teardown
                pass
            self._stream = None
        self._available = False
