"""Central thresholds and tunables.

These values are engineering defaults. The comments record what each controls so
they can be tuned against observed behaviour rather than guessed at. The demo's
evaluation harness reports watcher precision/recall so they can be revisited.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Thresholds(BaseModel):
    # -- intent routing -----------------------------------------------------
    intent_min_probability: float = 0.30
    """Below this top-option probability the intent is treated as ambiguous."""
    intent_ambiguous_below: float = 0.55
    """Between min and this, keep the top few branches / fall back to open interpretation."""

    # -- ontology beam search ----------------------------------------------
    beam_width: int = 4
    """Number of ontology paths retained per round (greedy is 1)."""
    max_ontology_depth: int = 6
    """Maximum traversal depth over the disease ontology."""
    family_min_probability: float = 0.15
    """Families below this are not explored."""

    # -- multi-specialty differential allocation ----------------------------
    differential_strategy: str = "allocation"
    """allocation | beam. Allocation spans specialties; beam follows the strongest branch."""
    specialty_min_relevance: float = 0.45
    """Below this a specialty does not contribute to the differential."""
    specialty_strong_relevance: float = 0.55
    """A specialty this strongly indicated may surface its best condition even when
    the engine cannot place any of its conditions above the plausibility floor."""
    differential_budget: int = 5
    """Total number of candidates in the differential (breadth across specialties)."""
    max_candidates_per_specialty: int = 4
    """Cap on how many conditions one specialty may contribute."""

    # -- candidate plausibility --------------------------------------------
    candidate_min_noul: float = 0.30
    """Below this a candidate is dropped from the differential."""
    candidate_strong_noul: float = 0.65
    """At or above this a candidate is treated as strong."""
    max_candidates: int = 6
    """Maximum candidates carried into discrimination and synthesis."""

    # -- external evidence ---------------------------------------------------
    evidence_needed_threshold: float = 0.5
    """Jev must reach this to trigger retrieval at all."""
    evidence_relevance_threshold: float = 0.5
    """A retrieved record must reach this to be shown to the clinician."""
    evidence_max_records: int = 4
    """Maximum records retrieved and assessed per question, in one batched request."""

    # -- case mode -----------------------------------------------------------
    mode_confidence: float = 0.7
    """A Jev re-classification needs at least this confidence to take effect."""
    mode_min_stable_evaluations: int = 2
    """Consecutive agreeing evaluations required before the mode changes."""
    mode_reevaluate_after_versions: int = 4
    """Re-classify at most once per this many state versions."""

    # -- management reasoning ----------------------------------------------
    # Critical management considerations are gated more sensitively than routine
    # ones: missing "consider urgent referral" is worse than an extra prompt.
    management_default_threshold: float = 0.75
    management_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "info": 0.8,
            "low": 0.8,
            "moderate": 0.75,
            "high": 0.7,
            "critical": 0.6,
        }
    )

    # -- watchers / alert fatigue ------------------------------------------
    disposition_min_probability: float = 0.65
    disposition_cooldown_seconds: float = 600.0
    # Provisional engineering thresholds; evaluate against labelled dispositions.
    watcher_default_threshold: float = 0.85
    watcher_confirmation_min: float = 0.60
    """A confirmation judgment must reach this to interrupt the clinician."""
    watcher_dismiss_seconds: float = 1800.0
    watcher_max_per_cycle: int = 3
    """At most this many watchers are reported per evaluation cycle."""

    # -- latency / UX -------------------------------------------------------
    progressive_render_ms: int = 900
    """Above this the UI shows structured findings and marks the prose as expanding."""

    @classmethod
    def load(cls, path: Path | None = None) -> Thresholds:
        if path is None or not path.exists():
            return cls()
        return cls.model_validate(yaml.safe_load(path.read_text()) or {})
