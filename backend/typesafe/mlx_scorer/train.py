"""Train the MLX option scorer on decision log data.

No torch anywhere: MLX autograd, MLX optimisers, MLX safetensors.

Usage::

    uv run clinical-demo train-scorer \\
        --data var/distill/train.jsonl \\
        --validation var/distill/validation.jsonl \\
        --out var/models/clinical_scorer.npz

After training a scalar temperature is fitted on the validation logits. Raw logits
are not probabilities; temperature scaling is what makes the output usable as one,
and it is measured (expected calibration error) rather than assumed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from backend.typesafe.mlx_scorer.features import featurise, read_jsonl
from backend.typesafe.mlx_scorer.model import (
    OptionScorer,
    ScorerConfig,
    load_checkpoint,
    option_log_probs,
    save_checkpoint,
)


@dataclass
class TrainReport:
    epochs: int = 0
    best_validation_top1: float = 0.0
    train_rows: int = 0
    validation_rows: int = 0
    temperature: float = 1.0
    validation_top1: float = 0.0
    validation_top3: float = 0.0
    expected_calibration_error: float = 0.0
    shuffled_control_top1: float = 0.0
    seconds: float = 0.0
    trainable_params: int = 0
    frozen_encoder: bool = False
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


def _batches(features, batch_size: int, *, shuffle: bool, seed: int = 0):
    total = len(features.label)
    order = np.random.default_rng(seed).permutation(total) if shuffle else np.arange(total)
    for start in range(0, total, batch_size):
        index = order[start : start + batch_size]
        yield index


def _to_mlx(features, index: np.ndarray) -> dict[str, mx.array]:
    return {
        "context_ids": mx.array(features.context_ids[index]),
        "context_mask": mx.array(features.context_mask[index]),
        "option_ids": mx.array(features.option_ids[index]),
        "option_mask": mx.array(features.option_mask[index]),
        "option_present": mx.array(features.option_present[index]),
        "label": mx.array(features.label[index]),
    }


def _loss(model: OptionScorer, batch: dict[str, mx.array]) -> mx.array:
    log_probs = option_log_probs(
        model,
        batch["context_ids"],
        batch["context_mask"],
        batch["option_ids"],
        batch["option_mask"],
        batch["option_present"],
    )
    rows = mx.arange(batch["label"].shape[0])
    picked = log_probs[rows, batch["label"]]
    return -picked.mean()


def _rank_metrics(model: OptionScorer, features, batch_size: int = 8) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Top-1, top-3, and the per-row confidence and correctness for calibration."""

    confidences: list[float] = []
    correct: list[int] = []
    top1_hits = 0
    top3_hits = 0
    total = len(features.label)
    for index in _batches(features, batch_size, shuffle=False):
        batch = _to_mlx(features, index)
        log_probs = option_log_probs(
            model,
            batch["context_ids"],
            batch["context_mask"],
            batch["option_ids"],
            batch["option_mask"],
            batch["option_present"],
        )
        # Padded slots are already at -1e9, so argmax never selects them.
        order = mx.argsort(log_probs, axis=-1)
        top3 = np.asarray(order[:, -3:].tolist())
        top1 = np.asarray(order[:, -1].tolist())
        probabilities = np.asarray(mx.exp(log_probs).tolist())
        for row_index, global_index in enumerate(index):
            label = int(features.label[global_index])
            top1_hits += int(top1[row_index] == label)
            top3_hits += int(label in top3[row_index].tolist())
            confidences.append(float(probabilities[row_index, top1[row_index]]))
            correct.append(int(top1[row_index] == label))
    if total == 0:
        return 0.0, 0.0, np.zeros(0), np.zeros(0)
    return top1_hits / total, top3_hits / total, np.asarray(confidences), np.asarray(correct)


def _fit_temperature(model: OptionScorer, features, batch_size: int = 8) -> float:
    """Grid-search a scalar temperature minimising validation negative log-likelihood."""

    collected: list[tuple[np.ndarray, int]] = []
    for index in _batches(features, batch_size, shuffle=False):
        batch = _to_mlx(features, index)
        logits = np.asarray(
            model(
                batch["context_ids"],
                batch["context_mask"],
                batch["option_ids"],
                batch["option_mask"],
                batch["option_present"],
            ).tolist()
        )
        for row_index, global_index in enumerate(index):
            collected.append((logits[row_index], int(features.label[global_index])))
    if not collected:
        return 1.0

    def nll(temperature: float) -> float:
        total = 0.0
        for logits, label in collected:
            scaled = logits / temperature
            top = float(np.max(scaled))
            log_sum = top + math.log(float(np.sum(np.exp(scaled - top))))
            total += log_sum - float(scaled[label])
        return total / len(collected)

    candidates = [round(0.25 + 0.05 * step, 2) for step in range(1, 71)]
    return min(candidates, key=nll)


def _expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, bins: int = 8) -> float:
    if confidences.size == 0:
        return 0.0
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        mask = (confidences > low) & (confidences <= high)
        if not mask.any():
            continue
        error += (mask.sum() / confidences.size) * abs(
            float(confidences[mask].mean()) - float(correct[mask].mean())
        )
    return error


def train(
    data_path: Path,
    *,
    validation_path: Path | None = None,
    out_path: Path = Path("var/models/clinical_scorer.npz"),
    config: ScorerConfig | None = None,
    epochs: int = 60,
    batch_size: int = 8,
    learning_rate: float = 3e-3,
    weight_decay: float = 1e-2,
    patience: int = 12,
    seed: int = 0,
    log: Any = print,
    init_from: Path | None = None,
    freeze_encoder: bool = False,
) -> TrainReport:
    config = config or ScorerConfig()
    featuriser = config.featuriser()

    contexts, options, labels = read_jsonl(str(data_path))
    if len(contexts) < 4:
        raise ValueError(f"need at least 4 training rows, found {len(contexts)}")
    train_features = featurise(contexts, options, labels, featuriser)

    if validation_path is not None and Path(validation_path).exists():
        v_contexts, v_options, v_labels = read_jsonl(str(validation_path))
    else:
        cut = max(1, int(len(contexts) * 0.2))
        v_contexts, v_options, v_labels = contexts[:cut], options[:cut], labels[:cut]
    validation_features = featurise(v_contexts, v_options, v_labels, featuriser)

    report = TrainReport(train_rows=len(contexts), validation_rows=len(v_contexts))
    # Seed MLX as well as numpy. Without this the weight initialisation differs on every
    # run, which made tests that assert on a trained model flaky rather than failing.
    mx.random.seed(seed)
    model = OptionScorer(config)
    if init_from is not None:
        # Fine-tuning: start from an existing encoder rather than from scratch.
        loaded, loaded_config = load_checkpoint(Path(init_from))
        if loaded_config.dim != config.dim or loaded_config.hash_buckets != config.hash_buckets:
            raise ValueError(
                "the initialising checkpoint has a different shape "
                f"(dim {loaded_config.dim} vs {config.dim}, buckets "
                f"{loaded_config.hash_buckets} vs {config.hash_buckets})"
            )
        model.load_weights(list(nn.utils.tree_flatten(loaded.parameters())))
    mx.eval(model.parameters())

    if freeze_encoder:
        # Freeze the encoder and fine-tune only the decision head. The embedding table
        # is ~33M of ~33.7M parameters, so this is the difference between training a
        # large model and training a head of well under a million.
        model.embed.freeze()
        model.context_norm.freeze()
        model.option_norm.freeze()
    report.trainable_params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    report.frozen_encoder = freeze_encoder
    if log is not None:
        log(f"  trainable parameters: {report.trainable_params:,}"
            + (" (encoder frozen: head only)" if freeze_encoder else ""))
    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    loss_and_grad = nn.value_and_grad(model, _loss)

    started = time.perf_counter()
    best = -1.0
    best_weights = model.parameters()
    stale = 0
    for epoch in range(1, epochs + 1):
        # Linear warmup then cosine decay, which matters on small clinical datasets.
        if epoch <= 3:
            lr = learning_rate * epoch / 3
        else:
            progress = (epoch - 3) / max(1, epochs - 3)
            lr = learning_rate * 0.5 * (1 + math.cos(math.pi * progress))
        optimizer.learning_rate = lr

        epoch_loss = 0.0
        batches = 0
        for index in _batches(train_features, batch_size, shuffle=True, seed=seed + epoch):
            batch = _to_mlx(train_features, index)
            loss, grads = loss_and_grad(model, batch)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            epoch_loss += float(loss)
            batches += 1

        top1, _, _, _ = _rank_metrics(model, validation_features)
        report.history.append({"epoch": epoch, "loss": epoch_loss / max(1, batches), "val_top1": top1})
        if top1 > best:
            best = top1
            best_weights = model.parameters()
            stale = 0
        else:
            stale += 1
        if log is not None and (epoch == 1 or epoch % 5 == 0 or stale == 0):
            log(f"  epoch {epoch:3d}  loss {epoch_loss / max(1, batches):.4f}  val_top1 {top1:.3f}")
        if stale >= patience:
            if log is not None:
                log(f"  early stop at epoch {epoch} (no improvement for {patience})")
            break

    model.load_weights(list(nn.utils.tree_flatten(best_weights)))
    mx.eval(model.parameters())
    report.epochs = len(report.history)
    report.best_validation_top1 = best

    report.temperature = _fit_temperature(model, validation_features)
    config = ScorerConfig(
        hash_buckets=config.hash_buckets,
        ngram_sizes=config.ngram_sizes,
        dim=config.dim,
        hidden=config.hidden,
        context_tokens=config.context_tokens,
        option_tokens=config.option_tokens,
        temperature=report.temperature,
    )
    save_checkpoint(out_path, model, config)

    top1, top3, confidences, correct = _rank_metrics(model, validation_features)
    report.validation_top1 = top1
    report.validation_top3 = top3
    report.expected_calibration_error = _expected_calibration_error(confidences, correct)

    # Shuffled-context control: pair each menu with another row's context. A model
    # that reads the context must beat this; one that memorises menus will not.
    shuffled = featurise(
        list(reversed(v_contexts)), v_options, v_labels, featuriser
    ) if len(v_contexts) > 1 else None
    if shuffled is not None:
        control_top1, _, _, _ = _rank_metrics(model, shuffled)
        report.shuffled_control_top1 = control_top1

    report.seconds = time.perf_counter() - started
    return report


def evaluate(checkpoint: Path, data_path: Path, *, batch_size: int = 8) -> dict[str, float]:
    model, config = load_checkpoint(checkpoint)
    contexts, options, labels = read_jsonl(str(data_path))
    features = featurise(contexts, options, labels, config.featuriser())
    top1, top3, confidences, correct = _rank_metrics(model, features, batch_size=batch_size)
    return {
        "rows": float(len(labels)),
        "top1": round(top1, 4),
        "top3": round(top3, 4),
        "expected_calibration_error": round(_expected_calibration_error(confidences, correct), 4),
        "temperature": config.temperature,
    }
