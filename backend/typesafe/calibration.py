"""Readout calibration: one positive temperature per question family.

Borrowed from how `DoccyHealth/Solomon` serves its readout. Two things there are worth
copying exactly:

* **One scalar per answer type, not a fitted vector.** Solomon ships boolean 1.9476,
  ordered 1.5063, multilabel 1.6895, entity 2.1834 -- and deliberately leaves single-choice
  at 1.0 because at its accuracy there is nothing to calibrate. A single scalar per family
  is small enough to fit on a few hundred rows and cannot overfit the way a per-option
  recalibration would.
* **Yes/no as a binary log-odds.** ``z = log P(yes)/P(no)``, ``p = sigmoid(z / T)``. For two
  options that is identical to ``softmax(logits / T)``, so we implement the general form and
  get the binary case for free.

We fit the temperature on held-out rows by minimising negative log-likelihood, the standard
temperature-scaling objective (Guo et al., 2017). NLL rather than ECE because it is smooth
and proper; ECE is reported afterwards as the human-readable result.

A family with too few rows is deliberately *not* fitted -- it inherits the global
temperature. Fitting a scalar on a handful of rows is noise, and serving noise as a
calibration is worse than serving 1.0.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Below this many rows a family keeps the global temperature.
MIN_ROWS_PER_FAMILY = 60
TEMPERATURE_GRID = tuple(round(0.25 + 0.05 * step, 2) for step in range(76))


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exps = np.exp(shifted)
    return exps / exps.sum()


def apply_temperature(probabilities: list[float], temperature: float) -> list[float]:
    """Rescale a distribution by temperature.

    Works from the distribution itself: ``log p`` recovers the logits up to an additive
    constant, which softmax discards, so a temperature can be applied to probabilities
    without access to the model's raw logits.
    """

    if temperature == 1.0 or not probabilities:
        return list(probabilities)
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, None)
    return [float(value) for value in _softmax(np.log(clipped) / temperature)]


def expected_calibration_error(pairs: list[tuple[float, bool]], bins: int = 10) -> float:
    """Sample-weighted gap between stated confidence and observed accuracy."""

    if not pairs:
        return 0.0
    counts = [0] * bins
    confidence = [0.0] * bins
    correct = [0] * bins
    for probability, ok in pairs:
        index = min(int(probability * bins), bins - 1)
        counts[index] += 1
        confidence[index] += probability
        correct[index] += int(ok)
    total = len(pairs)
    error = 0.0
    for index in range(bins):
        if not counts[index]:
            continue
        mean_confidence = confidence[index] / counts[index]
        accuracy = correct[index] / counts[index]
        error += (counts[index] / total) * abs(mean_confidence - accuracy)
    return error


def _nll(probabilities: np.ndarray, correct: np.ndarray, temperature: float) -> float:
    scaled = np.log(np.clip(probabilities, 1e-12, None)) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(correct)), correct].mean())


def fit_temperature(probabilities: np.ndarray, correct: np.ndarray) -> float:
    """The grid temperature minimising negative log-likelihood."""

    return min(TEMPERATURE_GRID, key=lambda value: _nll(probabilities, correct, value))


@dataclass
class CalibrationFit:
    temperatures: dict[str, float]
    global_temperature: float
    rows: dict[str, int]
    ece_before: float
    ece_after: float

    def to_dict(self) -> dict[str, object]:
        return {
            "temperatures": self.temperatures,
            "global_temperature": self.global_temperature,
            "rows": self.rows,
            "ece_before": round(self.ece_before, 4),
            "ece_after": round(self.ece_after, 4),
        }


def fit_from_rows(rows: list[dict]) -> CalibrationFit:
    """Fit one temperature per family from recorded readouts.

    Each row needs ``probabilities`` (per option), ``label`` (the index of the correct
    option) and ``family``.
    """

    by_family: dict[str, list[dict]] = {}
    for row in rows:
        by_family.setdefault(str(row.get("family", "all")), []).append(row)

    def matrices(subset: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        probs = np.asarray([r["probabilities"] for r in subset], dtype=np.float64)
        probs = np.clip(probs, 1e-12, None)
        probs = probs / probs.sum(axis=1, keepdims=True)
        labels = np.asarray([int(r["label"]) for r in subset], dtype=np.int64)
        return probs, labels

    all_probs, all_labels = matrices(rows)
    global_temperature = fit_temperature(all_probs, all_labels)

    temperatures: dict[str, float] = {}
    rows_count: dict[str, int] = {}
    for family, subset in sorted(by_family.items()):
        rows_count[family] = len(subset)
        if family == "all" or len(subset) < MIN_ROWS_PER_FAMILY:
            continue
        probs, labels = matrices(subset)
        temperatures[family] = fit_temperature(probs, labels)

    def ece(temperature_of: dict[str, float], fallback: float) -> float:
        pairs: list[tuple[float, bool]] = []
        for family, subset in by_family.items():
            temperature = temperature_of.get(family, fallback)
            for row in subset:
                scaled = apply_temperature(list(row["probabilities"]), temperature)
                top = max(range(len(scaled)), key=lambda i: scaled[i])
                pairs.append((scaled[top], top == int(row["label"])))
        return expected_calibration_error(pairs)

    return CalibrationFit(
        temperatures=temperatures,
        global_temperature=global_temperature,
        rows=rows_count,
        ece_before=ece({}, 1.0),
        ece_after=ece(temperatures, global_temperature),
    )


def load_temperatures(path: str | Path) -> tuple[dict[str, float], float]:
    """Read a fitted temperature map, tolerating its absence.

    Absence means temperature 1.0, which is always safe: uncalibrated but never wrong by
    construction. Solomon permits serving at 1.0 on any model for exactly that reason.
    """

    location = Path(path)
    if not location.exists():
        return {}, 1.0
    payload = json.loads(location.read_text())
    temperatures = {str(k): float(v) for k, v in payload.get("temperatures", {}).items()}
    return temperatures, float(payload.get("global_temperature", 1.0))


def temperature_for(family: str, temperatures: dict[str, float], fallback: float) -> float:
    return temperatures.get(family, fallback)


def log_odds_temperature(probabilities: list[float], temperature: float) -> list[float]:
    """The binary case spelled out, matching Solomon's ``sigmoid(z / T)`` form.

    Kept explicit and tested because it is the shape our Nouls use, and because it makes
    the equivalence with ``softmax(logits / T)`` checkable rather than assumed.
    """

    if len(probabilities) != 2:
        return apply_temperature(probabilities, temperature)
    positive = min(max(probabilities[0], 1e-12), 1 - 1e-12)
    z = math.log(positive / (1.0 - positive))
    scaled = 1.0 / (1.0 + math.exp(-z / temperature))
    return [scaled, 1.0 - scaled]
