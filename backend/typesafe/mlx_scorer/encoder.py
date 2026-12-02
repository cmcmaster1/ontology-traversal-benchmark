"""Frozen pretrained encoder in MLX.

The hashed n-gram encoder cannot generalise across surface forms, which is the
limiting factor identified in §5.1: "bilateral shoulder and hip girdle pain" and
"both shoulders and both hips are painful" share almost no hashed features. A
pretrained encoder does understand that they are near-synonymous.

This uses ``mlx-lm`` to run a small causal language model as a frozen encoder: tokenise,
take the final hidden states, mean-pool over the attention-relevant tokens, and
L2-normalise. No torch, no MPS, and the model is loaded once and kept resident.

Embeddings are cached on disk keyed by text, because option texts repeat heavily across
decisions — the same eighty-odd criteria labels appear in thousands of rows.

Nothing here is trained. It is a feature extractor; the trainable part is the head.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_ENCODER_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


class EncoderCache:
    """Text -> vector cache, persisted so repeated runs do not re-encode."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._vectors: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as data:
                self._vectors = {key: data[key] for key in data.files}
            logger.info("encoder cache: %d vectors from %s", len(self._vectors), path)

    @staticmethod
    def key(text: str) -> str:
        return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()

    def get(self, text: str) -> np.ndarray | None:
        vector = self._vectors.get(self.key(text))
        if vector is None:
            self.misses += 1
        else:
            self.hits += 1
        return vector

    def put(self, text: str, vector: np.ndarray) -> None:
        self._vectors[self.key(text)] = vector.astype(np.float32)

    def save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._path, **self._vectors)

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def stats(self) -> dict[str, int]:
        return {"cached": len(self._vectors), "hits": self.hits, "misses": self.misses}


class MlxPretrainedEncoder:
    """A frozen causal LM used as a sentence encoder."""

    def __init__(
        self,
        model_id: str = DEFAULT_ENCODER_MODEL,
        *,
        cache: EncoderCache | None = None,
        batch_size: int = 16,
        max_tokens: int = 512,
        normalise: bool = True,
    ) -> None:
        self.model_id = model_id
        self.dim = 0
        # `truth(cache)` would be False for an empty cache because __len__ is
        # defined, so an explicitly supplied cache must be checked for identity.
        self._cache = cache if cache is not None else EncoderCache()
        self._batch_size = max(1, batch_size)
        self._max_tokens = max_tokens
        self._normalise = normalise
        self._model: object | None = None
        self._tokenizer: object | None = None
        self._available = False
        self._last_error: str | None = None
        self.encoded_texts = 0
        self.seconds = 0.0

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def cache(self) -> EncoderCache:
        return self._cache

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_lm import load

            model, tokenizer = load(self.model_id)
        except Exception as error:  # pragma: no cover - depends on local model cache
            self._last_error = f"could not load encoder {self.model_id}: {error}"
            raise RuntimeError(self._last_error) from error
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        # Hidden size comes from the model rather than a hard-coded value, so changing
        # the encoder does not silently break the head's input shape.
        self.dim = int(getattr(model.args, "hidden_size", 0)) or self._probe_dim()
        self._available = True
        logger.info("encoder ready: %s (dim %d)", self.model_id, self.dim)

    def _probe_dim(self) -> int:
        vector = self._encode_uncached(["probe"])
        return int(vector.shape[1])

    # -- encoding -----------------------------------------------------------
    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Encode texts, using the cache and only running the model on cache misses."""

        items = list(texts)
        if not items:
            return np.zeros((0, self.dim or 1), dtype=np.float32)

        result: dict[str, np.ndarray] = {}
        missing: list[str] = []
        for text in items:
            cached = self._cache.get(text)
            if cached is None:
                missing.append(text)
            else:
                result[text] = cached

        # Deduplicate before encoding: identical texts should cost one forward pass.
        unique_missing = list(dict.fromkeys(missing))
        if unique_missing:
            self.load()
            encoded = self._encode_uncached(unique_missing)
            for text, vector in zip(unique_missing, encoded, strict=True):
                self._cache.put(text, vector)
                result[text] = vector

        return np.stack([result[text] for text in items]).astype(np.float32)

    def _encode_uncached(self, texts: list[str]) -> np.ndarray:
        import mlx.core as mx

        assert self._model is not None and self._tokenizer is not None
        inner = getattr(self._model, "model", None)
        if inner is None:  # pragma: no cover - unexpected architecture
            raise RuntimeError("the encoder model does not expose an inner transformer")

        started = time.perf_counter()
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            token_ids = [
                self._tokenizer.encode(text)[: self._max_tokens] or [0] for text in chunk
            ]
            width = max(len(ids) for ids in token_ids)
            padded = np.zeros((len(token_ids), width), dtype=np.int32)
            lengths = np.zeros((len(token_ids),), dtype=np.int32)
            for index, ids in enumerate(token_ids):
                padded[index, : len(ids)] = ids
                lengths[index] = len(ids)

            hidden = inner(mx.array(padded))
            # Mean-pool over real tokens only, so padding does not dilute the vector.
            mask = (np.arange(width)[None, :] < lengths[:, None]).astype(np.float32)
            pooled = np.asarray(
                (np.asarray(hidden, dtype=np.float32) * mask[:, :, None]).sum(axis=1)
                / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
            )
            batches.append(pooled)

        vectors = np.concatenate(batches, axis=0).astype(np.float32)
        if self._normalise:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-6)
        self.encoded_texts += len(texts)
        self.seconds += time.perf_counter() - started
        return vectors

    @property
    def stats(self) -> dict[str, object]:
        return {
            "model": self.model_id,
            "dim": self.dim,
            "encoded_texts": self.encoded_texts,
            "seconds": round(self.seconds, 2),
            **self._cache.stats,
        }
