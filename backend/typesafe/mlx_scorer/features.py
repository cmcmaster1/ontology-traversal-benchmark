"""Hashed n-gram featurisation.

Deterministic and identical at training and inference time, which is the property
that matters most: a scorer trained with one featurisation and served with another
silently degrades. Hashing uses ``zlib.crc32`` rather than Python's ``hash()``,
which is salted per process and would make checkpoints unusable across runs.

Featurisation is pure Python/numpy so it adds no dependency to the inference path
and can be reused by any backend, including a non-MLX one.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np

DEFAULT_NGRAM_SIZES: tuple[int, ...] = (3, 4)
DEFAULT_HASH_BUCKETS = 1 << 18  # 262144

_TOKEN = re.compile(r"[a-z0-9]+")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class FeaturiserConfig:
    ngram_sizes: tuple[int, ...] = DEFAULT_NGRAM_SIZES
    hash_buckets: int = DEFAULT_HASH_BUCKETS
    max_context_tokens: int = 512
    max_option_tokens: int = 48


def normalise(text: str) -> str:
    return _WS.sub(" ", str(text).lower()).strip()


def _hash(token: str, buckets: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % buckets


def token_features(text: str, config: FeaturiserConfig) -> list[int]:
    """Word unigrams plus character n-grams, hashed into the feature space."""

    words = _TOKEN.findall(normalise(text))
    features: list[int] = []
    for word in words:
        features.append(_hash("w:" + word, config.hash_buckets))
        padded = f"<{word}>"
        for size in config.ngram_sizes:
            if len(padded) < size:
                continue
            for start in range(len(padded) - size + 1):
                features.append(_hash(f"c{size}:" + padded[start : start + size], config.hash_buckets))
    return features[: config.max_context_tokens]


def option_features(text: str, config: FeaturiserConfig) -> list[int]:
    return token_features(text, config)[: config.max_option_tokens]


@dataclass
class FeaturisedBatch:
    context_ids: np.ndarray  # (B, Lc)
    context_mask: np.ndarray  # (B, Lc) float
    option_ids: np.ndarray  # (B, N, Lo)
    option_mask: np.ndarray  # (B, N, Lo) float
    option_present: np.ndarray  # (B, N) float
    label: np.ndarray  # (B,)
    options: list[list[str]] = field(default_factory=list)


def _pad(rows: list[list[int]], width: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.zeros((len(rows), width), dtype=np.int32)
    mask = np.zeros((len(rows), width), dtype=np.float32)
    for index, row in enumerate(rows):
        trimmed = row[:width]
        if trimmed:
            ids[index, : len(trimmed)] = trimmed
            mask[index, : len(trimmed)] = 1.0
    return ids, mask


def featurise(
    contexts: list[str],
    options: list[list[str]],
    labels: list[int],
    config: FeaturiserConfig,
) -> FeaturisedBatch:
    """Pad a batch to its own maxima so short menus are not padded to the global max."""

    context_rows = [token_features(context, config) for context in contexts]
    context_width = max((len(row) for row in context_rows), default=1) or 1
    context_ids, context_mask = _pad(context_rows, context_width)

    option_rows: list[list[list[int]]] = []
    option_counts: list[int] = []
    for menu in options:
        rows = [option_features(option, config) for option in menu]
        option_rows.append(rows)
        option_counts.append(len(rows))
    max_options = max(option_counts, default=1) or 1
    option_width = max((len(row) for menu in option_rows for row in menu), default=1) or 1

    option_ids = np.zeros((len(option_rows), max_options, option_width), dtype=np.int32)
    option_mask = np.zeros((len(option_rows), max_options, option_width), dtype=np.float32)
    option_present = np.zeros((len(option_rows), max_options), dtype=np.float32)
    for batch_index, menu in enumerate(option_rows):
        for option_index, row in enumerate(menu):
            trimmed = row[:option_width]
            if trimmed:
                option_ids[batch_index, option_index, : len(trimmed)] = trimmed
                option_mask[batch_index, option_index, : len(trimmed)] = 1.0
            option_present[batch_index, option_index] = 1.0

    return FeaturisedBatch(
        context_ids=context_ids,
        context_mask=context_mask,
        option_ids=option_ids,
        option_mask=option_mask,
        option_present=option_present,
        label=np.asarray(labels, dtype=np.int32),
        options=options,
    )


def question_group(question_id: str) -> str:
    """Coarse family for a question id, used to report accuracy per decision type.

    An aggregate accuracy hides where a model fails: plausibility judgments for
    candidate conditions are the differential, and they are a different task from a
    watcher's yes/no.
    """

    value = str(question_id or "").strip()
    if not value:
        return "unknown"
    head = value.split(".", 1)[0]
    if head == "candidate":
        return "candidate"
    if head in {"specialty", "allocation"}:
        return "specialty"
    if head in {"watcher", "confirm"}:
        return "watcher"
    if head == "syndrome":
        return "syndrome"
    if head in {"discriminator", "missing"}:
        return "discriminator"
    if head == "med_safety":
        return "medication"
    if head == "evidence":
        return "evidence"
    if head == "case_mode":
        return "case_mode"
    return head or "unknown"


def read_jsonl(path: str) -> tuple[list[str], list[list[str]], list[int]]:
    """Read the jevlike/jevbetter JSONL shape: context, options, label."""

    import json
    from pathlib import Path

    contexts: list[str] = []
    options: list[list[str]] = []
    labels: list[int] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        menu = [str(option) for option in row["options"]]
        label = int(row["label"])
        if len(menu) < 2 or not 0 <= label < len(menu):
            continue
        contexts.append(str(row["context"]))
        options.append(menu)
        labels.append(label)
    return contexts, options, labels


def read_jsonl_with_groups(path: str) -> tuple[list[str], list[list[str]], list[int], list[str]]:
    """As ``read_jsonl`` but also returns the question group per row."""

    import json
    from pathlib import Path

    contexts: list[str] = []
    options: list[list[str]] = []
    labels: list[int] = []
    groups: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        menu = [str(option) for option in row["options"]]
        label = int(row["label"])
        if len(menu) < 2 or not 0 <= label < len(menu):
            continue
        contexts.append(str(row["context"]))
        options.append(menu)
        labels.append(label)
        groups.append(question_group(row.get("question_id", "")))
    return contexts, options, labels, groups
