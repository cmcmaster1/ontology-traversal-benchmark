"""A decision head trained on frozen encoder embeddings.

The encoder is pretrained and frozen; only this head is trained. That is the whole
point: the head is small (well under a million parameters), so it trains on modest
amounts of labelled data and generalises across surface forms because the encoder
already understands that similar phrasings mean similar things.

Input per option is the concatenation of ``[context, option, context * option]`` plus a
rival contrast against the mean of the other options — the same interaction structure as
the hashed model, operating on pretrained vectors instead of hashed n-grams.

Embeddings are precomputed once per unique text and cached, so training is pure MLX
matrix work and takes seconds, and encoding cost is paid once rather than per epoch.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from backend.typesafe.mlx_scorer.encoder import DEFAULT_ENCODER_MODEL, MlxPretrainedEncoder
from backend.typesafe.mlx_scorer.features import read_jsonl_with_groups

logger = logging.getLogger(__name__)

NEGATIVE_LARGE = -1e9


@dataclass(frozen=True)
class HeadConfig:
    encoder_model: str = DEFAULT_ENCODER_MODEL
    encoder_dim: int = 896
    hidden: int = 512
    temperature: float = 1.0


@dataclass
class EmbeddingSet:
    """Padded embeddings for a decision set."""

    context: np.ndarray  # (B, D)
    options: np.ndarray  # (B, N, D)
    present: np.ndarray  # (B, N)
    label: np.ndarray  # (B,)
    group: np.ndarray | None = None  # (B,) question family, for reporting only
    weight: np.ndarray | None = None  # (B,) per-row loss weight

    def __len__(self) -> int:
        return int(self.label.shape[0])

    def take(self, index: np.ndarray) -> EmbeddingSet:
        return EmbeddingSet(
            context=self.context[index],
            options=self.options[index],
            present=self.present[index],
            label=self.label[index],
            group=None if self.group is None else self.group[index],
            weight=None if self.weight is None else self.weight[index],
        )

    def with_weights_from_groups(self) -> EmbeddingSet:
        """Balance the loss across question family and label.

        Without this the head learns the base rate: most candidate conditions are not
        plausible, so it drifts towards answering "false" and then cannot discriminate on
        the cases where the answer is yes. Weighting each row by the inverse frequency of
        its (group, label) cell removes that shortcut.
        """

        if self.group is None:
            return self
        cells: dict[tuple[str, int], int] = {}
        for group, label in zip(self.group.tolist(), self.label.tolist(), strict=True):
            cells[(group, int(label))] = cells.get((group, int(label)), 0) + 1
        weights = np.asarray(
            [
                1.0 / cells[(group, int(label))]
                for group, label in zip(self.group.tolist(), self.label.tolist(), strict=True)
            ],
            dtype=np.float32,
        )
        # Normalise so the mean weight is 1 and the learning rate keeps its meaning.
        weights = weights / max(float(weights.mean()), 1e-9)
        return EmbeddingSet(
            context=self.context,
            options=self.options,
            present=self.present,
            label=self.label,
            group=self.group,
            weight=weights,
        )


def build_embeddings(
    data_path: Path,
    encoder: MlxPretrainedEncoder,
    *,
    log: object | None = None,
) -> EmbeddingSet:
    """Encode every unique context and option once, then pad into arrays."""

    contexts, options, labels, groups = read_jsonl_with_groups(str(data_path))
    if not contexts:
        raise ValueError(f"no usable rows in {data_path}")
    if log is not None:
        log(f"  encoding {len(contexts)} contexts and {sum(len(m) for m in options)} options")

    context_vectors = encoder.encode(contexts)
    flat_options = [option for menu in options for option in menu]
    option_vectors = encoder.encode(flat_options)

    max_options = max(len(menu) for menu in options)
    dim = int(encoder.dim or context_vectors.shape[1])
    padded = np.zeros((len(options), max_options, dim), dtype=np.float32)
    present = np.zeros((len(options), max_options), dtype=np.float32)
    cursor = 0
    for index, menu in enumerate(options):
        count = len(menu)
        padded[index, :count] = option_vectors[cursor : cursor + count]
        present[index, :count] = 1.0
        cursor += count

    if log is not None:
        log(f"  encoder: {encoder.stats}")

    return EmbeddingSet(
        context=context_vectors.astype(np.float32),
        options=padded,
        present=present,
        label=np.asarray(labels, dtype=np.int32),
        group=np.asarray(groups),
    )


def save_embeddings(path: Path, dataset: EmbeddingSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        context=dataset.context,
        options=dataset.options,
        present=dataset.present,
        label=dataset.label,
        group=dataset.group if dataset.group is not None else np.asarray([""] * len(dataset)),
    )


def load_embeddings(path: Path) -> EmbeddingSet:
    with np.load(path, allow_pickle=False) as data:
        group = data["group"] if "group" in data.files else None
        return EmbeddingSet(
            context=data["context"],
            options=data["options"],
            present=data["present"],
            label=data["label"],
            group=group,
        )


class EmbeddingHead(nn.Module):
    """Small gated head over frozen encoder vectors."""

    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.encoder_dim
        self.context_norm = nn.LayerNorm(dim)
        self.option_norm = nn.LayerNorm(dim)
        self.rival = nn.Linear(2 * dim, dim)
        self.gate = nn.Linear(3 * dim, config.hidden)
        self.out = nn.Linear(config.hidden, 1)

    def __call__(self, context: mx.array, options: mx.array, present: mx.array) -> mx.array:
        context = self.context_norm(context)
        options = self.option_norm(options)

        mask = present[..., None]
        count = mx.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        rival_mean = (options * mask).sum(axis=1, keepdims=True) / count
        others = (rival_mean - options * mask / count) * count / mx.maximum(count - 1.0, 1.0)
        options = options + self.rival(mx.concatenate([options, options - others], axis=-1))

        context_broadcast = mx.broadcast_to(context[:, None, :], options.shape)
        interaction = mx.concatenate(
            [context_broadcast, options, context_broadcast * options], axis=-1
        )
        logits = self.out(nn.gelu(self.gate(interaction))).squeeze(-1)
        return mx.where(present > 0.5, logits, NEGATIVE_LARGE)


def save_head(path: Path, model: EmbeddingHead, config: HeadConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = dict(nn.utils.tree_flatten(model.parameters()))
    mx.savez(str(path), **{key.replace(".", "__"): value for key, value in weights.items()})
    path.with_suffix(".json").write_text(json.dumps(asdict(config), indent=2) + "\n")


def load_head(path: Path) -> tuple[EmbeddingHead, HeadConfig]:
    payload = json.loads(path.with_suffix(".json").read_text())
    config = HeadConfig(**{k: v for k, v in payload.items() if k in HeadConfig.__dataclass_fields__})
    model = EmbeddingHead(config)
    raw = mx.load(str(path))
    model.load_weights(list({key.replace("__", "."): value for key, value in raw.items()}.items()))
    model.eval()
    return model, config


@dataclass
class HeadReport:
    trainable_params: int = 0
    train_rows: int = 0
    validation_rows: int = 0
    epochs: int = 0
    validation_top1: float = 0.0
    validation_top3: float = 0.0
    majority_baseline: float = 0.0
    shuffled_control_top1: float = 0.0
    expected_calibration_error: float = 0.0
    temperature: float = 1.0
    seconds: float = 0.0
    encoder_stats: dict[str, object] = field(default_factory=dict)
    group_accuracy: dict[str, dict[str, float]] = field(default_factory=dict)
    balanced: bool = False
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return self.__dict__


def _batches(total: int, batch_size: int, *, shuffle: bool, seed: int = 0):
    order = np.random.default_rng(seed).permutation(total) if shuffle else np.arange(total)
    for start in range(0, total, batch_size):
        yield order[start : start + batch_size]


def _forward(model: EmbeddingHead, dataset: EmbeddingSet, index: np.ndarray) -> mx.array:
    return model(
        mx.array(dataset.context[index]),
        mx.array(dataset.options[index]),
        mx.array(dataset.present[index]),
    )


def _loss(model: EmbeddingHead, dataset: EmbeddingSet, index: np.ndarray) -> mx.array:
    log_probs = nn.log_softmax(_forward(model, dataset, index), axis=-1)
    picked = -log_probs[mx.arange(len(index)), mx.array(dataset.label[index])]
    if dataset.weight is not None:
        return (picked * mx.array(dataset.weight[index])).mean()
    return picked.mean()


def _group_accuracy(
    model: EmbeddingHead, dataset: EmbeddingSet, batch_size: int
) -> dict[str, dict[str, float]]:
    """Accuracy per question family, so one aggregate number cannot hide a failure."""

    if dataset.group is None:
        return {}
    totals: dict[str, list[int]] = {}
    for index in _batches(len(dataset), batch_size, shuffle=False):
        top1 = np.asarray(_forward(model, dataset, index).argmax(axis=-1).tolist())
        for row, global_index in enumerate(index):
            group = str(dataset.group[global_index])
            hit = int(top1[row] == int(dataset.label[global_index]))
            correct, count = totals.get(group, [0, 0])
            totals[group] = [correct + hit, count + 1]
    return {
        group: {
            "accuracy": round(correct / count, 4),
            "rows": float(count),
        }
        for group, (correct, count) in sorted(totals.items(), key=lambda item: -item[1][1])
        if count
    }


def _metrics(
    model: EmbeddingHead, dataset: EmbeddingSet, batch_size: int
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    hits = top3_hits = 0
    confidences: list[float] = []
    correct: list[int] = []
    labels = dataset.label
    total = len(dataset)
    for index in _batches(total, batch_size, shuffle=False):
        log_probs = _forward(model, dataset, index)
        probabilities = np.asarray(mx.exp(log_probs).tolist())
        top1 = np.asarray(log_probs.argmax(axis=-1).tolist())
        order = np.asarray(mx.argsort(log_probs, axis=-1).tolist())
        for row, global_index in enumerate(index):
            label = int(labels[global_index])
            hits += int(top1[row] == label)
            top3_hits += int(label in order[row, -3:].tolist())
            confidences.append(float(probabilities[row, top1[row]]))
            correct.append(int(top1[row] == label))
    if total == 0:
        return 0.0, 0.0, np.zeros(0), np.zeros(0), 0.0
    counts = np.bincount(labels, minlength=int(labels.max()) + 1)
    majority = float(counts.max() / counts.sum())
    return hits / total, top3_hits / total, np.asarray(confidences), np.asarray(correct), majority


def _fit_temperature(model: EmbeddingHead, dataset: EmbeddingSet, batch_size: int) -> float:
    collected: list[tuple[np.ndarray, int]] = []
    for index in _batches(len(dataset), batch_size, shuffle=False):
        logits = np.asarray(_forward(model, dataset, index).tolist())
        for row, global_index in enumerate(index):
            collected.append((logits[row], int(dataset.label[global_index])))
    if not collected:
        return 1.0

    def nll(temperature: float) -> float:
        total = 0.0
        for logits, label in collected:
            scaled = logits / temperature
            top = float(np.max(scaled))
            total += (top + math.log(float(np.sum(np.exp(scaled - top))))) - float(scaled[label])
        return total / len(collected)

    # Log-spaced and wider than before: the previous 0.25-3.75 grid bound the fit and a
    # poorly fitted temperature showed up as a large calibration error.
    candidates = [round(0.2 * (1.15**step), 3) for step in range(0, 32)]
    return min(candidates, key=nll)


def _ece(confidences: np.ndarray, correct: np.ndarray, bins: int = 8) -> float:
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


def train_head(
    train_data: EmbeddingSet,
    validation_data: EmbeddingSet,
    *,
    out_path: Path,
    config: HeadConfig,
    epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 3e-3,
    weight_decay: float = 1e-2,
    patience: int = 15,
    seed: int = 0,
    encoder_stats: dict[str, object] | None = None,
    balance_classes: bool = True,
    log: object | None = print,
) -> HeadReport:
    if balance_classes:
        train_data = train_data.with_weights_from_groups()
    report = HeadReport(
        train_rows=len(train_data),
        validation_rows=len(validation_data),
        encoder_stats=encoder_stats or {},
        balanced=balance_classes,
    )
    model = EmbeddingHead(config)
    mx.eval(model.parameters())
    report.trainable_params = sum(
        value.size for _, value in nn.utils.tree_flatten(model.trainable_parameters())
    )
    if log is not None:
        log(f"  trainable head parameters: {report.trainable_params:,}")

    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    loss_and_grad = nn.value_and_grad(model, lambda m, idx: _loss(m, train_data, idx))

    started = time.perf_counter()
    best = -1.0
    best_weights = model.parameters()
    stale = 0
    for epoch in range(1, epochs + 1):
        if epoch <= 3:
            lr = learning_rate * epoch / 3
        else:
            progress = (epoch - 3) / max(1, epochs - 3)
            lr = learning_rate * 0.5 * (1 + math.cos(math.pi * progress))
        optimizer.learning_rate = lr

        epoch_loss = 0.0
        batches = 0
        for index in _batches(len(train_data), batch_size, shuffle=True, seed=seed + epoch):
            loss, grads = loss_and_grad(model, index)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            epoch_loss += float(loss)
            batches += 1

        top1, _, _, _, _ = _metrics(model, validation_data, batch_size)
        report.history.append({"epoch": epoch, "loss": epoch_loss / max(1, batches), "val_top1": top1})
        if top1 > best:
            best, best_weights, stale = top1, model.parameters(), 0
        else:
            stale += 1
        if log is not None and (epoch == 1 or epoch % 10 == 0 or stale == 0):
            log(f"  epoch {epoch:3d}  loss {epoch_loss / max(1, batches):.4f}  val_top1 {top1:.3f}")
        if stale >= patience:
            if log is not None:
                log(f"  early stop at epoch {epoch}")
            break

    model.load_weights(list(nn.utils.tree_flatten(best_weights)))
    mx.eval(model.parameters())
    report.epochs = len(report.history)

    report.temperature = _fit_temperature(model, validation_data, batch_size)
    final_config = HeadConfig(
        encoder_model=config.encoder_model,
        encoder_dim=config.encoder_dim,
        hidden=config.hidden,
        temperature=report.temperature,
    )
    save_head(out_path, model, final_config)

    top1, top3, confidences, correct, majority = _metrics(model, validation_data, batch_size)
    report.validation_top1 = top1
    report.validation_top3 = top3
    report.majority_baseline = majority
    report.expected_calibration_error = _ece(confidences, correct)
    report.group_accuracy = _group_accuracy(model, validation_data, batch_size)

    # Shuffled-context control: the same menus and labels paired with rotated contexts.
    if len(validation_data) > 1:
        shuffled = EmbeddingSet(
            context=np.roll(validation_data.context, 1, axis=0),
            options=validation_data.options,
            present=validation_data.present,
            label=validation_data.label,
        )
        control, _, _, _, _ = _metrics(model, shuffled, batch_size)
        report.shuffled_control_top1 = control

    report.seconds = time.perf_counter() - started
    return report


class EmbeddingHeadBackend:
    """Serves a pretrained encoder plus a trained head."""

    name = "mlx-pretrained"

    def __init__(self, checkpoint: Path, *, encoder: MlxPretrainedEncoder | None = None) -> None:
        self._checkpoint = Path(checkpoint)
        self._encoder = encoder
        self._model: EmbeddingHead | None = None
        self._config: HeadConfig | None = None
        self._available = False
        self._last_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._last_error is not None:
            return
        if not self._checkpoint.exists():
            self._last_error = f"head checkpoint not found: {self._checkpoint}"
            raise RuntimeError(self._last_error)
        self._model, self._config = load_head(self._checkpoint)
        if self._encoder is None:
            self._encoder = MlxPretrainedEncoder(self._config.encoder_model)
        self._encoder.load()
        if int(self._encoder.dim) != int(self._config.encoder_dim):
            self._last_error = (
                f"encoder dim {self._encoder.dim} does not match the head's {self._config.encoder_dim}"
            )
            raise RuntimeError(self._last_error)
        self._available = True

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def temperature(self) -> float:
        return float(self._config.temperature) if self._config else 1.0

    @property
    def encoder(self) -> MlxPretrainedEncoder | None:
        return self._encoder

    async def aclose(self) -> None:
        self._model = None

    def score(self, context: str, options: list[str]) -> list[float]:
        self._ensure_loaded()
        assert self._encoder is not None and self._model is not None and self._config is not None
        context_vector = self._encoder.encode([context])
        option_vectors = self._encoder.encode(options)
        logits = self._model(
            mx.array(context_vector),
            mx.array(option_vectors[None, :, :]),
            mx.array(np.ones((1, len(options)), dtype=np.float32)),
        ) / max(1e-6, self.temperature)
        probabilities = np.asarray(mx.exp(nn.log_softmax(logits, axis=-1)).tolist())[0, : len(options)]
        total = float(probabilities.sum())
        return [float(value) / total for value in probabilities] if total > 0 else [1.0 / len(options)] * len(options)


def build_embedding_head_backend(settings: object) -> EmbeddingHeadBackend | None:
    """Construct the pretrained-encoder backend when a head checkpoint is configured."""

    checkpoint = str(getattr(settings, "jev_scorer_checkpoint", "") or "")
    if not checkpoint:
        return None
    path = Path(checkpoint)
    if not path.with_suffix(".json").exists():
        return None
    try:
        payload = json.loads(path.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return None
    if "encoder_model" not in payload:
        # A hashed-ngram checkpoint, not an embedding head.
        return None
    model_id = str(payload["encoder_model"])
    return EmbeddingHeadBackend(path, encoder=MlxPretrainedEncoder(model_id))
