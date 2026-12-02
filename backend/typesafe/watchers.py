"""Watcher definitions and watcher runtime state."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

Severity = Literal["info", "low", "moderate", "high", "critical"]

DEFAULT_WATCHER_PACK_PATH = Path(__file__).resolve().parent / "watchers.yaml"
DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parents[1] / "ontology" / "thresholds.yaml"

SEVERITY_ORDER: dict[str, int] = {
    "info": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "critical": 4,
}


def _stringify_keys(value: Any) -> Any:
    """YAML 1.1 parses bare `true`/`false` object keys as booleans.

    Question payloads are encoded as JSON, so any non-string key must be
    normalised or the whole request fails to serialise.
    """

    if isinstance(value, dict):
        return {str(key): _stringify_keys(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stringify_keys(item) for item in value]
    return value


class WatcherConfirmation(BaseModel):
    instructions: str
    true: str
    false: str


class WatcherSpec(BaseModel):
    id: str
    severity: Severity = "moderate"
    instructions: str | dict[str, Any]
    true: str
    false: str
    threshold: float = 0.85
    cooldown_seconds: int = 300
    features: list[str] = Field(default_factory=list)
    modes: list[str] = Field(default_factory=lambda: ["diagnostic", "management"])
    """Which case modes this watcher belongs to. Background surveillance follows the
    case classification so a management consultation is not flooded with differential
    red flags and vice versa."""
    confirmation: WatcherConfirmation | None = None
    enabled: bool = True
    min_new_evidence: int = 1

    @property
    def question_id(self) -> str:
        return f"watcher.{self.id}"

    @property
    def confirmation_question_id(self) -> str:
        return f"confirm.{self.id}"


class WatcherDefaults(BaseModel):
    threshold: float = 0.85
    cooldown_seconds: int = 300
    severity: Severity = "moderate"


class WatcherPack(BaseModel):
    version: str = "1.0.0"
    defaults: WatcherDefaults = Field(default_factory=WatcherDefaults)
    watchers: list[WatcherSpec] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> WatcherPack:
        payload = yaml.safe_load(path.read_text()) or {}
        defaults = WatcherDefaults.model_validate(payload.get("defaults", {}))
        watchers: list[WatcherSpec] = []
        for raw in payload.get("watchers", []):
            merged = _stringify_keys({
                "threshold": defaults.threshold,
                "cooldown_seconds": defaults.cooldown_seconds,
                "severity": defaults.severity,
                **raw,
            })
            if "confirmation" in merged and merged["confirmation"] is not None:
                merged["confirmation"] = WatcherConfirmation.model_validate(merged["confirmation"])
            watchers.append(WatcherSpec.model_validate(merged))
        return cls(version=payload.get("version", "1.0.0"), defaults=defaults, watchers=watchers)

    def by_id(self, watcher_id: str) -> WatcherSpec | None:
        return next((watcher for watcher in self.watchers if watcher.id == watcher_id), None)

    def enabled(self) -> list[WatcherSpec]:
        return [watcher for watcher in self.watchers if watcher.enabled]

    def for_mode(self, *, diagnostic: bool, management: bool) -> list[WatcherSpec]:
        """Watchers relevant to the active case mode(s)."""

        active: set[str] = set()
        if diagnostic:
            active.add("diagnostic")
        if management:
            active.add("management")
        if not active:
            # Scribe-only mode (both boxes unticked and Jev not asked): keep the
            # watchers that apply to any consultation at all, because safety
            # surveillance should not vanish just because no reasoning was requested.
            # Those are exactly the watchers tagged for both modes.
            return [watcher for watcher in self.enabled() if set(watcher.modes) == {"diagnostic", "management"}]
        return [watcher for watcher in self.enabled() if active.intersection(watcher.modes)]


class WatcherState(BaseModel):
    """Per-watcher runtime state, as required for alert-fatigue control."""

    watcher_id: str
    previous_probability: float | None = None
    highest_probability: float = 0.0
    last_triggered_at: float | None = None
    dismissed_until: float | None = None
    last_state_version: int | None = None
    last_evidence_segment_ids: list[str] = Field(default_factory=list)
    trigger_count: int = 0
    evaluated_count: int = 0

    def is_cooling_down(self, now: float, cooldown_seconds: int) -> bool:
        if self.last_triggered_at is None:
            return False
        return (now - self.last_triggered_at) < cooldown_seconds

    def is_dismissed(self, now: float) -> bool:
        return self.dismissed_until is not None and now < self.dismissed_until

    def mark_triggered(self, now: float) -> None:
        self.last_triggered_at = now
        self.trigger_count += 1

    def dismiss(self, seconds: float = 1800.0) -> None:
        self.dismissed_until = time.time() + seconds
