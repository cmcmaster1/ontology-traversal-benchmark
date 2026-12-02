"""Speaker attribution abstraction.

Diarisation is explicitly not a blocker for this demo. The default attributor
returns ``unknown``. A lightweight heuristic attributor is provided, and it is
always correctable: the clinician can re-label any segment, and edited segments
supersede the ASR text in subsequent reasoning.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

CLINICIAN_CUES = (
    "i'll examine",
    "i will examine",
    "on examination",
    "let me examine",
    "i'm going to",
    "i am going to",
    "we'll start",
    "i'd like to",
    "i would like to",
    "any questions",
    "i think",
    "my impression",
    "i'll order",
    "i'll check",
    "let's check",
    "have you had",
    "do you have",
    "how long",
    "does it hurt",
    "can you tell me",
    "your bloods",
    "your results",
)

PATIENT_CUES = (
    "i've been",
    "i have been",
    "it hurts",
    "my shoulder",
    "my hip",
    "my hands",
    "i feel",
    "i can't",
    "i cannot",
    "i get",
    "i've noticed",
    "the pain",
    "doctor",
)


@runtime_checkable
class SpeakerAttributor(Protocol):
    name: str

    def attribute(self, text: str, previous: str) -> str: ...


class UnknownSpeakerAttributor:
    name = "unknown"

    def attribute(self, text: str, previous: str) -> str:
        del text
        return previous or "unknown"


class HeuristicSpeakerAttributor:
    """Question-shaped utterances and examination language -> clinician."""

    name = "heuristic"

    def attribute(self, text: str, previous: str) -> str:
        lowered = text.lower().strip()
        if not lowered:
            return previous or "unknown"
        if lowered.endswith("?") or any(cue in lowered for cue in CLINICIAN_CUES):
            return "clinician"
        if any(cue in lowered for cue in PATIENT_CUES):
            return "patient"
        return previous or "unknown"


def build_speaker_attributor(mode: str) -> SpeakerAttributor:
    if mode == "heuristic":
        return HeuristicSpeakerAttributor()
    return UnknownSpeakerAttributor()
