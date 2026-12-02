"""Typed Decider inference from the original checkpoint using mlx-lm.

The prompt and readout follow Mapika/decider's state-first System One format:
each question is scored independently at the token immediately after
``Answer: (``, over the offered option-letter tokens only. No text is generated.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import re
import string
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from backend.typesafe.client import JevAnswer, JevOutcome, JevUnavailable


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _spec(question: Any) -> dict[str, Any]:
    if isinstance(question, Mapping):
        return dict(question)
    return {
        "type": type(question).__name__.lower(),
        "instructions": getattr(question, "instructions", None),
        "criteria": getattr(question, "criteria", None),
    }


def _render_question(question: Any) -> tuple[str, str, list[str], list[str], list[str]]:
    """Return type, instructions, output names, rendered options, score legend."""
    spec = _spec(question)
    kind = str(spec.get("type", "choice"))
    criteria = spec.get("criteria", spec.get("options"))
    raw = spec.get("instructions", spec.get("question", ""))
    instructions = _text(raw) if raw not in (None, "") else "Which answer fits the context?"

    if kind == "choice":
        if isinstance(criteria, (list, tuple)):
            criteria = {str(item): None for item in criteria}
        if not isinstance(criteria, Mapping) or not 2 <= len(criteria) <= 255:
            raise ValueError("Decider Choice needs 2 to 255 options")
        names = [str(name) for name in criteria]
        options = [
            name if criteria[name] in (None, "") else f"{name}: {_text(criteria[name])}"
            for name in criteria
        ]
        return kind, instructions, names, options, []

    if kind == "noul":
        if criteria is not None and not isinstance(criteria, Mapping):
            raise ValueError("Decider Noul criteria must be a map")
        criteria = criteria or {}
        false = criteria.get("false", criteria.get(False))
        true = criteria.get("true", criteria.get(True))
        options = [
            "no" if false in (None, "") else f"no: {_text(false)}",
            "yes" if true in (None, "") else f"yes: {_text(true)}",
        ]
        return kind, instructions, ["false", "true"], options, []

    if kind == "score":
        if isinstance(criteria, Mapping):
            criteria = [criteria[key] for key in sorted(criteria, key=float)]
        if not isinstance(criteria, (list, tuple)) or not 2 <= len(criteria) <= 10:
            raise ValueError("Decider Score needs 2 to 10 described levels")
        legend = [_text(level) for level in criteria]
        options = [f"{index}: {level}" for index, level in enumerate(legend)]
        return kind, instructions, [str(i) for i in range(len(options))], options, legend

    raise ValueError(f"Unsupported Decider question type: {kind}")


def _render_state(state: Any) -> str:
    # Mirror Decider's annotate_indices: paths into arrays of at least eight
    # entries are explicit, so the model does not have to count JSON elements.
    def annotate(value: Any) -> Any:
        if isinstance(value, list):
            if len(value) >= 8:
                return [
                    {"_index": index, **annotate(item)} if isinstance(item, dict)
                    else {"_index": index, "value": annotate(item)}
                    for index, item in enumerate(value)
                ]
            return [annotate(item) for item in value]
        if isinstance(value, dict):
            return {key: annotate(item) for key, item in value.items()}
        return value

    return state if isinstance(state, str) else json.dumps(annotate(state), ensure_ascii=False)


def _confidence(probabilities: list[float]) -> float:
    size = len(probabilities)
    return max(0.0, min(1.0, (size * max(probabilities) - 1) / (size - 1)))


class DeciderMlxEngine:
    """Local, opt-in JevEngine backed by an original Mapika Decider checkpoint."""

    name = "decider-mlx"
    simulated = False
    experimental = True
    calibrated = False  # upstream temperature is not calibrated on clinical cases

    def __init__(self, model_path: str | Path) -> None:
        if importlib.util.find_spec("mlx_lm") is None:
            raise JevUnavailable("Install the decider extra: uv sync --extra decider")
        self.model_path = Path(model_path)
        if not (self.model_path / "model.safetensors").is_file():
            raise JevUnavailable(f"Decider checkpoint missing at {self.model_path}")
        config_path = self.model_path / "decider_config.json"
        if not config_path.is_file():
            raise JevUnavailable(f"Decider calibration config missing at {config_path}")
        config = json.loads(config_path.read_text())
        version = config.get("version")
        model_names = {
            "0.8b-v1": "Mapika/decider-0.8b",
            "2b-v11": "Mapika/decider-2b",
            "4b-v2.1": "Mapika/decider-4b",
        }
        if version not in model_names or config.get("schema_first") is not False:
            raise JevUnavailable("Decider checkpoint has an untested prompt or calibration configuration")
        self.model_name = model_names[version]
        self.temperature = float(config["temperature"])
        self.temperature_by_type = {
            kind: float(value) for kind, value in config.get("temperature_by_type", {}).items()
        }
        self.max_state_tokens = int(config.get("max_state_tokens", 32768))
        self.isolated_levels = bool(config.get("isolated_levels", False))
        self._model: Any = None
        self._tokenizer: Any = None
        self._label_ids: list[int] = []
        self._labels: list[str] = []
        self._lock = threading.Lock()
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._last_error is None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise JevUnavailable("Install the decider extra: uv sync --extra decider") from exc
        # Hugging Face calls this architecture qwen3_5_text; mlx-lm names the
        # identical text-only architecture qwen3_5.
        self._model, self._tokenizer = load(
            str(self.model_path), model_config={"model_type": "qwen3_5"}
        )
        labels: list[str] = []
        ids: list[int] = []
        for name in list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]:
            tokens = self._tokenizer.encode(name, add_special_tokens=False)
            if len(tokens) == 1:
                labels.append(name)
                ids.append(tokens[0])
            if len(ids) == 255:
                break
        if len(ids) != 255 or len(set(ids)) != 255:
            raise JevUnavailable("Decider tokenizer cannot provide 255 distinct option tokens")
        self._labels, self._label_ids = labels, ids

    def _prompt(self, context: str, instructions: str, options: list[str]) -> tuple[list[int], int]:
        tokenizer = self._tokenizer
        ids = tokenizer.encode("Context:\n" + context, add_special_tokens=False)[: self.max_state_tokens]
        ids += tokenizer.encode(f"\n\nQuestion: {instructions}\nOptions:", add_special_tokens=False)
        if len(options) <= 10:
            for index, option in enumerate(options):
                ids += tokenizer.encode(f"\n({self._labels[index]}) {option}", add_special_tokens=False)
        else:
            opening = tokenizer.encode("\n(", add_special_tokens=False)
            for index, option in enumerate(options):
                ids += opening + [self._label_ids[index]]
                ids += tokenizer.encode(f") {option}", add_special_tokens=False)
        ids += tokenizer.encode("\nAnswer: (", add_special_tokens=False)
        return ids, len(ids) - 1

    def _score(
        self, context: str, instructions: str, options: list[str], kind: str,
        prefix_ids: list[int], prefix_cache: Any,
    ) -> tuple[list[float], int]:
        import mlx.core as mx

        ids, slot = self._prompt(context, instructions, options)
        # Compute only the label logits. Calling the public LM forward would
        # materialise [tokens, 248320] logits for every prompt position.
        language_model = self._model.language_model
        if ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError("Decider question prompt does not share the cached state prefix")
        hidden = language_model.model(
            mx.array(ids[len(prefix_ids) :])[None, :], cache=copy.deepcopy(prefix_cache)
        )[0, -1]
        label_ids = mx.array(self._label_ids[: len(options)])
        if language_model.args.tie_word_embeddings:
            weights = language_model.model.embed_tokens.weight[label_ids]
        else:
            weights = language_model.lm_head.weight[label_ids]
        logits = hidden @ weights.T
        temperature = self.temperature_by_type.get(kind, self.temperature)
        probabilities = mx.softmax(logits.astype(mx.float32) / temperature).tolist()
        return [float(value) for value in probabilities], len(ids)

    def _answer(self, question_id: str, kind: str, names: list[str], legend: list[str], p: list[float]) -> JevAnswer:
        if kind == "noul":
            return JevAnswer(question_id=question_id, type="noul", noul=p[1])
        if kind == "choice":
            distribution = dict(zip(names, p, strict=True))
            choice = names[max(range(len(p)), key=p.__getitem__)]
            return JevAnswer(
                question_id=question_id, type="choice", choice=choice,
                probabilities=distribution, confidence=_confidence(p),
            )
        level = max(range(len(p)), key=p.__getitem__)
        spread = sum(prob * abs(index - level) for index, prob in enumerate(p))
        middle = (len(p) - 1) / 2
        uniform_distance = sum(abs(index - middle) for index in range(len(p))) / len(p)
        confidence = max(0.0, 1.0 - spread / uniform_distance)
        return JevAnswer(
            question_id=question_id, type="score", score=sum(i * prob for i, prob in enumerate(p)),
            probabilities={str(i): prob for i, prob in enumerate(p)},
            confidence=confidence, legend={str(i): value for i, value in enumerate(legend)},
        )

    def _ask_sync(self, state: Any, questions: Mapping[str, Any]) -> JevOutcome:
        with self._lock:
            start = time.perf_counter()
            self._load()
            context = _render_state(state)
            import mlx.core as mx

            prefix_ids = self._tokenizer.encode("Context:\n" + context, add_special_tokens=False)[
                : self.max_state_tokens
            ]
            prefix_cache = self._model.language_model.make_cache()
            prefix_output = self._model.language_model.model(
                mx.array(prefix_ids)[None, :], cache=prefix_cache
            )
            mx.eval(prefix_output, *[array for layer in prefix_cache for array in layer.state if array is not None])
            answers: dict[str, JevAnswer] = {}
            input_tokens = len(prefix_ids)
            for question_id, question in questions.items():
                kind, instructions, names, options, legend = _render_question(question)
                if kind == "score" and self.isolated_levels:
                    fits = []
                    for level in legend:
                        clean_level = re.sub(r"^\s*-?\d+\s*:\s*", "", level)
                        prompt = f"{instructions}\nProposed answer: {clean_level}\nDoes the proposed answer fit?"
                        probabilities, tokens = self._score(
                            context, prompt, ["no", "yes"], "score", prefix_ids, prefix_cache
                        )
                        input_tokens += tokens - len(prefix_ids)
                        fits.append(probabilities[1])
                    total = sum(fits) or 1e-9
                    probabilities = [value / total for value in fits]
                else:
                    probabilities, tokens = self._score(
                        context, instructions, options, kind, prefix_ids, prefix_cache
                    )
                    input_tokens += tokens - len(prefix_ids)
                answers[question_id] = self._answer(question_id, kind, names, legend, probabilities)
            return JevOutcome(
                answers=answers, model=self.model_name, provider=self.name,
                simulated=False, latency_ms=(time.perf_counter() - start) * 1000,
                input_tokens=input_tokens, output_tokens=0,
            )

    async def ask(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None, timeout: float | None = None
    ) -> JevOutcome:
        del model
        try:
            task = asyncio.to_thread(self._ask_sync, state, questions)
            return await asyncio.wait_for(task, timeout) if timeout else await task
        except Exception as exc:
            self._last_error = str(exc)
            if isinstance(exc, JevUnavailable):
                raise
            raise JevUnavailable(f"Decider MLX inference failed: {exc}") from exc
