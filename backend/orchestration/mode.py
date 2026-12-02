"""Case-mode classification.

A consultation is doing one or both of two jobs: working out what is going on
(diagnostic), and managing something already established (management). That is a
property of the *case*, not of the next question, so it is tracked separately from
per-question intent routing.

Control model:

* the clinician can set the mode explicitly and it is then authoritative;
* either or both boxes can be ticked, because a case can genuinely be both;
* unticking both hands control to Jev, which re-classifies periodically;
* a clinician setting is never overridden by Jev, but can always be handed back.

Jev re-classification is deliberately damped. A case that flips mode every few
segments would be worse than useless, so a change requires confidence above a
threshold and the same answer on consecutive evaluations, and every transition is
recorded with its reason.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from backend.typesafe.client import JevOutcome

ModeSource = Literal["clinician", "jev", "default"]


@dataclass
class CaseMode:
    diagnostic: bool = True
    management: bool = False
    source: ModeSource = "default"
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    rationale: str | None = None
    updated_at: float = field(default_factory=time.time)

    @property
    def label(self) -> str:
        if self.diagnostic and self.management:
            return "diagnostic and management"
        if self.diagnostic:
            return "diagnostic"
        if self.management:
            return "management"
        return "scribe only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnostic": self.diagnostic,
            "management": self.management,
            "source": self.source,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "rationale": self.rationale,
            "updated_at": self.updated_at,
            "label": self.label,
        }


class ModeController:
    """Holds the effective case mode and decides when to re-classify."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.7,
        min_stable_evaluations: int = 2,
        reevaluate_after_versions: int = 4,
    ) -> None:
        self._confidence_threshold = confidence_threshold
        self._min_stable = max(1, min_stable_evaluations)
        self._reevaluate_after_versions = max(1, reevaluate_after_versions)
        self._mode = CaseMode()
        self._clinician_override = False
        self.history: list[dict[str, Any]] = []
        self._candidate: tuple[bool, bool] | None = None
        self._candidate_count = 0
        self._last_evaluated_version = -1

    @property
    def mode(self) -> CaseMode:
        return self._mode

    @property
    def clinician_override(self) -> bool:
        return self._clinician_override

    def set_by_clinician(self, diagnostic: bool, management: bool) -> CaseMode:
        self._clinician_override = True
        self._candidate = None
        self._candidate_count = 0
        self._apply(diagnostic, management, source="clinician", confidence=None, rationale="set by clinician")
        return self._mode

    def hand_to_jev(self) -> CaseMode:
        """Untick both boxes: hand classification back to Jev."""

        self._clinician_override = False
        self._candidate = None
        self._candidate_count = 0
        self.history.append(
            {
                "at": time.time(),
                "from": self._mode.label,
                "to": "jev-controlled",
                "source": "clinician",
                "reason": "control handed back to Jev",
            }
        )
        return self._mode

    def apply_jev_result(self, outcome: JevOutcome) -> bool:
        """Apply a Jev classification. Returns True when the mode actually changed."""

        diagnostic_probability = outcome.noul("case_mode.diagnostic", 0.0)
        management_probability = outcome.noul("case_mode.management", 0.0)

        confidence = max(diagnostic_probability, management_probability)
        diagnostic = diagnostic_probability >= 0.5
        management = management_probability >= 0.5
        if not diagnostic and not management:
            # A case that is neither diagnostic nor management is still a scribe
            # case; keep diagnostic on rather than silently disabling support.
            diagnostic = diagnostic_probability >= management_probability

        # Damping: require the same answer twice in a row, at confidence, before
        # changing anything.
        if confidence < self._confidence_threshold:
            self._candidate = None
            self._candidate_count = 0
            self._mode.probabilities = {
                "diagnostic": diagnostic_probability,
                "management": management_probability,
            }
            return False

        if self._candidate == (diagnostic, management):
            self._candidate_count += 1
        else:
            self._candidate = (diagnostic, management)
            self._candidate_count = 1

        if self._candidate_count < self._min_stable:
            return False
        if (diagnostic, management) == (self._mode.diagnostic, self._mode.management):
            return False

        self._apply(
            diagnostic,
            management,
            source="jev",
            confidence=confidence,
            rationale=f"Jev confidence {confidence:.2f} across {self._candidate_count} evaluations",
            probabilities={"diagnostic": diagnostic_probability, "management": management_probability},
        )
        return True

    def should_evaluate(self, state_version: int) -> bool:
        """Only re-classify periodically, and never when the clinician has set it."""

        if self._clinician_override:
            return False
        if state_version - self._last_evaluated_version < self._reevaluate_after_versions:
            return False
        return True

    def mark_evaluated(self, state_version: int) -> None:
        self._last_evaluated_version = state_version

    def _apply(
        self,
        diagnostic: bool,
        management: bool,
        *,
        source: ModeSource,
        confidence: float | None,
        rationale: str | None,
        probabilities: dict[str, float] | None = None,
    ) -> None:
        previous = self._mode
        changed = (previous.diagnostic, previous.management) != (diagnostic, management)
        self._mode = CaseMode(
            diagnostic=diagnostic,
            management=management,
            source=source,
            confidence=confidence,
            probabilities=probabilities or previous.probabilities,
            rationale=rationale,
        )
        if changed:
            self.history.append(
                {
                    "at": self._mode.updated_at,
                    "from": previous.label,
                    "to": self._mode.label,
                    "source": source,
                    "reason": rationale,
                }
            )

    def allows(self, dimension: str) -> bool:
        """Whether a dimension of work is active. Unknown dimensions are allowed."""

        if dimension == "diagnostic":
            return self._mode.diagnostic
        if dimension == "management":
            return self._mode.management
        return True
