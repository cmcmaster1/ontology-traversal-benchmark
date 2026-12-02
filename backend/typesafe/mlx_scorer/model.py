"""A one-pass option scorer in MLX.

The architecture follows the shape the Jev-like projects converged on, implemented
natively in MLX so no torch is involved at training or inference time:

1. **Hashed n-gram embeddings** shared between context and options.
2. **Masked mean pooling** to a context vector and one vector per option.
3. **Rival interaction** — each option is contrasted with the mean of the others, so
   near-miss rivals sharpen the call rather than each option being scored alone.
4. **Gated head** on the context/option interaction producing one logit per option.
5. **Softmax across the options**, which is what makes the output a distribution over
   a variable-length option list rather than over a fixed vocabulary.
6. A scalar **temperature** fitted on validation after training, because raw logits
   are not calibrated probabilities.

It answers the three TypeSafe primitives (Choice, Score, Noul) because all three are
a distribution over a list of options.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from backend.typesafe.mlx_scorer.features import (
    DEFAULT_HASH_BUCKETS,
    DEFAULT_NGRAM_SIZES,
    FeaturiserConfig,
)

NEGATIVE_LARGE = -1e9


@dataclass(frozen=True)
class ScorerConfig:
    hash_buckets: int = DEFAULT_HASH_BUCKETS
    ngram_sizes: tuple[int, ...] = DEFAULT_NGRAM_SIZES
    dim: int = 128
    hidden: int = 256
    context_tokens: int = 512
    option_tokens: int = 48
    temperature: float = 1.0

    def featuriser(self) -> FeaturiserConfig:
        return FeaturiserConfig(
            ngram_sizes=tuple(self.ngram_sizes),
            hash_buckets=self.hash_buckets,
            max_context_tokens=self.context_tokens,
            max_option_tokens=self.option_tokens,
        )


def _masked_mean(embeddings: mx.array, mask: mx.array) -> mx.array:
    """Mean pooling that ignores padding. ``mask`` broadcasts over the last axis."""

    expanded = mask[..., None]
    total = (embeddings * expanded).sum(axis=-2)
    count = mx.maximum(expanded.sum(axis=-2), 1.0)
    return total / count


class OptionScorer(nn.Module):
    def __init__(self, config: ScorerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.hash_buckets, config.dim)
        self.context_norm = nn.LayerNorm(config.dim)
        self.option_norm = nn.LayerNorm(config.dim)
        self.rival = nn.Linear(2 * config.dim, config.dim)
        self.gate = nn.Linear(3 * config.dim, config.hidden)
        self.out = nn.Linear(config.hidden, 1)

    def __call__(
        self,
        context_ids: mx.array,
        context_mask: mx.array,
        option_ids: mx.array,
        option_mask: mx.array,
        option_present: mx.array,
    ) -> mx.array:
        context = _masked_mean(self.embed(context_ids), context_mask)
        context = self.context_norm(context)

        options = _masked_mean(self.embed(option_ids), option_mask)
        options = self.option_norm(options)

        # Rival interaction: contrast each option with the mean of the others. Padded
        # options are excluded from the rival mean and from the output.
        present = option_present[..., None]
        count = mx.maximum(present.sum(axis=1, keepdims=True), 1.0)
        rival_mean = (options * present).sum(axis=1, keepdims=True) / count
        others = (rival_mean - options * present / count) * count / mx.maximum(count - 1.0, 1.0)
        options = options + self.rival(mx.concatenate([options, options - others], axis=-1))

        context_broadcast = mx.broadcast_to(context[:, None, :], options.shape)
        interaction = mx.concatenate(
            [context_broadcast, options, context_broadcast * options], axis=-1
        )
        hidden = nn.gelu(self.gate(interaction))
        logits = self.out(hidden).squeeze(-1)

        # Mask padded option slots so they cannot receive probability mass.
        present_1d = option_present
        return mx.where(present_1d > 0.5, logits, NEGATIVE_LARGE)


def option_log_probs(
    model: OptionScorer,
    context_ids: mx.array,
    context_mask: mx.array,
    option_ids: mx.array,
    option_mask: mx.array,
    option_present: mx.array,
) -> mx.array:
    logits = model(context_ids, context_mask, option_ids, option_mask, option_present)
    return nn.log_softmax(logits, axis=-1)


def save_checkpoint(path: Path, model: OptionScorer, config: ScorerConfig) -> None:
    """Save MLX arrays plus a JSON sidecar carrying the featuriser and temperature."""

    path.parent.mkdir(parents=True, exist_ok=True)
    weights = dict(nn.utils.tree_flatten(model.parameters()))
    mx.savez(str(path), **{key.replace(".", "__"): value for key, value in weights.items()})
    sidecar = path.with_suffix(".json")
    payload = asdict(config)
    payload["ngram_sizes"] = list(config.ngram_sizes)
    sidecar.write_text(json.dumps(payload, indent=2) + "\n")


def load_checkpoint(path: Path) -> tuple[OptionScorer, ScorerConfig]:
    sidecar = path.with_suffix(".json")
    payload = json.loads(sidecar.read_text())
    payload["ngram_sizes"] = tuple(payload.get("ngram_sizes", DEFAULT_NGRAM_SIZES))
    config = ScorerConfig(**{key: value for key, value in payload.items() if key in ScorerConfig.__dataclass_fields__})
    model = OptionScorer(config)
    raw = mx.load(str(path))
    weights = {key.replace("__", "."): value for key, value in raw.items()}
    model.load_weights(list(weights.items()))
    model.eval()
    return model, config
