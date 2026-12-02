"""Omi file transcription of the app's overlapping PCM windows over Tailscale."""

from __future__ import annotations

import io
import wave

import httpx
import numpy as np

from backend.audio.omi_asr import ASRHypothesis


class RemoteASRBackend:
    name = "Omi Med STT (remote)"
    simulated = False

    def __init__(self, url: str):
        self._client = httpx.AsyncClient(base_url=url.rstrip("/"), timeout=300)
        self._available = False
        self._last_error = None

    @property
    def available(self):
        return self._available

    @property
    def last_error(self):
        return self._last_error

    async def warm(self):
        try:
            response = await self._client.get("/status", timeout=10)
            response.raise_for_status()
            self._available = True
        except httpx.HTTPError as error:
            self._last_error = str(error)
            self._available = False
        return self._available

    async def aclose(self):
        await self._client.aclose()

    async def transcribe_window(self, audio, sample_rate, *, window_start_s, window_end_s, final):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        try:
            response = await self._client.post(
                "/transcribe-file", files={"file": ("window.wav", buffer.getvalue(), "audio/wav")}
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload.get("text"), str):
                raise ValueError("ASR omitted transcript text")
            self._available = True
            self._last_error = None
            return ASRHypothesis(text=payload["text"], start_s=window_start_s, end_s=window_end_s, final=final)
        except (httpx.HTTPError, ValueError) as error:
            self._available = False
            self._last_error = str(error)
            return ASRHypothesis(text="", start_s=window_start_s, end_s=window_end_s, final=final, error=str(error))
