"""Audio capture, VAD, chunking, and speech-to-text."""

from backend.audio.capture import MicrophoneCapture
from backend.audio.chunker import AudioRingBuffer, EnergyVAD, VADDecision
from backend.audio.omi_asr import (
    ASRBackend,
    ASRHypothesis,
    OmiMLXASRBackend,
    SimulatedASRBackend,
    build_asr_backend,
    write_wav_int16,
)
from backend.audio.pipeline import RollingTranscriber, TranscriptEvent

__all__ = [
    "ASRBackend",
    "ASRHypothesis",
    "AudioRingBuffer",
    "EnergyVAD",
    "MicrophoneCapture",
    "OmiMLXASRBackend",
    "RollingTranscriber",
    "SimulatedASRBackend",
    "TranscriptEvent",
    "VADDecision",
    "build_asr_backend",
    "write_wav_int16",
]
