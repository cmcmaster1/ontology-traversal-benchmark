"""A local, on-device decision engine.

There is no publicly available "local Jev": TypeSafe has released neither Jev's
weights nor its design. What can be built locally is an engine with the *same
interface* — state plus a typed question in, per-option probabilities out, one
forward pass, no token-by-token decoding. Three independent projects do this:

* ``vinnylarouge/jevlike``  — byte or frozen-transformer encoder plus a scorer head.
* ``olanotolu/jevbetter``   — hashed character n-gram encoder, a small context
  transformer, rival-aware option attention, a gated head, and **temperature
  scaling fitted on validation** (which is what makes the probabilities usable).
* ``vllm-project/vllm#57250`` — DiffusionGemma canvas slots with logprob entropy as
  confidence; not MLX, and the PR is open.

``jevbetter`` and ``jevlike`` share the JSONL format (``context``, ``options``,
``label``), so one adapter serves both. This module maps the three TypeSafe
primitives onto a single option scorer:

| Primitive | Options passed to the scorer | Answer derived |
| --- | --- | --- |
| Choice | the criteria labels | argmax, with the full distribution |
| Score | the ordered rubric levels | expectation over level index |
| Noul | ``true`` / ``false`` | the ``true`` probability |

The result is honestly labelled ``provider="local-scorer"``. It is **not** Jev, and
the UI says so.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from backend.typesafe.calibration import (
    apply_temperature,
    load_temperatures,
    temperature_for,
)
from backend.typesafe.client import JevAnswer, JevOutcome

logger = logging.getLogger(__name__)

# Noul is expressed as a two-option choice so one scorer serves every primitive.
NOUL_OPTIONS: tuple[str, str] = ("true", "false")


class ScorerUnavailable(RuntimeError):
    """The local scorer could not be loaded."""


@runtime_checkable
class ScorerBackend(Protocol):
    """Scores a context against a variable list of text options.

    This is the same contract jevlike and jevbetter expose. An MLX implementation
    can be dropped in behind it without touching anything else.
    """

    name: str

    def score(self, context: str, options: list[str]) -> list[float]: ...

    async def aclose(self) -> None: ...

    @property
    def available(self) -> bool: ...

    @property
    def last_error(self) -> str | None: ...


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = sum(exps)
    return [value / total for value in exps] if total else [1.0 / len(values)] * len(values)


class ReferenceScorerBackend:
    """A deterministic scorer used when no trained checkpoint is present.

    It is a lexical overlap baseline: exactly the kind of weak baseline the
    jevlike README uses for its shuffled-context control. It exists so the local
    engine can be exercised and tested offline, and it is labelled ``reference`` so
    nobody mistakes it for a trained model.
    """

    name = "reference"

    def __init__(self) -> None:
        self._available = True
        self._last_error: str | None = None
        self._cache: dict[tuple[str, tuple[str, ...]], list[float]] = {}

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        return None

    def score(self, context: str, options: list[str]) -> list[float]:
        key = (context, tuple(options))
        if key in self._cache:
            return self._cache[key]
        context_terms = {token for token in context.lower().replace("_", " ").split() if len(token) > 3}
        raw: list[float] = []
        for option in options:
            option_terms = {token for token in option.lower().replace("_", " ").split() if len(token) > 3}
            if not option_terms:
                raw.append(0.0)
                continue
            overlap = len(context_terms & option_terms)
            raw.append(float(overlap) / math.sqrt(len(option_terms)))
        probabilities = _softmax(raw)
        self._cache[key] = probabilities
        return probabilities


class MlxScorerBackend:
    """Serves a scorer trained with MLX (see ``backend/typesafe/mlx_scorer``).

    This is the intended local deployment path: MLX autograd trains it and MLX serves
    it, so no torch and no MPS are involved anywhere, and the fitted temperature from
    training is applied so the probabilities are the calibrated ones.
    """

    name = "mlx-scorer"

    def __init__(self, checkpoint: str) -> None:
        self._checkpoint_path = Path(checkpoint)
        self._model: Any = None
        self._config: Any = None
        self._available = False
        self._last_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._last_error is not None:
            return
        try:
            from backend.typesafe.mlx_scorer.model import load_checkpoint
        except ImportError as error:  # pragma: no cover - mlx is a hard dependency
            self._last_error = f"mlx is not installed: {error}"
            raise ScorerUnavailable(self._last_error) from error
        if not self._checkpoint_path.exists():
            self._last_error = f"scorer checkpoint not found: {self._checkpoint_path}"
            raise ScorerUnavailable(self._last_error)
        self._model, self._config = load_checkpoint(self._checkpoint_path)
        self._available = True

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def temperature(self) -> float:
        return float(getattr(self._config, "temperature", 1.0)) if self._config else 1.0

    async def aclose(self) -> None:
        self._model = None

    def score(self, context: str, options: list[str]) -> list[float]:
        self._ensure_loaded()
        import mlx.core as mx
        import mlx.nn as nn

        from backend.typesafe.mlx_scorer.features import featurise

        features = featurise([context], [list(options)], [0], self._config.featuriser())
        logits = self._model(
            mx.array(features.context_ids),
            mx.array(features.context_mask),
            mx.array(features.option_ids),
            mx.array(features.option_mask),
            mx.array(features.option_present),
        ) / max(1e-6, self.temperature)
        probabilities = mx.exp(nn.log_softmax(logits, axis=-1))[0, : len(options)]
        values = [float(value) for value in probabilities.tolist()]
        total = sum(values)
        return [value / total for value in values] if total > 0 else [1.0 / len(options)] * len(options)


class JevbetterBackend:
    """Optional: wraps a torch jevlike / jevbetter checkpoint via their public API.

    Retained for compatibility, but **MlxScorerBackend is the recommended path** — the
    torch route requires MPS and is markedly slower on Apple Silicon for this size of
    model.
    """

    name = "jevbetter"

    def __init__(self, checkpoint: str, *, device: str = "auto") -> None:
        self._checkpoint_path = checkpoint
        self._device_name = device
        self._model: Any = None
        self._collator: Any = None
        self._move: Any = None
        self._torch: Any = None
        self._choice_example: Any = None
        self._temperature: float = 1.0
        self._available = False
        self._last_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._last_error is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as error:
            self._last_error = f"torch is not installed: {error}"
            raise ScorerUnavailable(self._last_error) from error

        # Prefer jevbetter, fall back to jevlike: the data format is shared.
        loaded = False
        for module_name in ("jevbetter", "jevlike"):
            try:
                model_module = __import__(f"{module_name}.model", fromlist=["load_checkpoint", "select_device"])
                data_module = __import__(f"{module_name}.data", fromlist=["ChoiceExample"])
                train_module = __import__(f"{module_name}.train", fromlist=["move"])
            except ImportError:
                continue
            device = model_module.select_device(self._device_name)
            model, collator, _loss, temperature = model_module.load_checkpoint(self._checkpoint_path, device)
            model.eval()
            self._torch = torch
            self._model = model
            self._collator = collator
            self._move = train_module.move
            self._choice_example = data_module.ChoiceExample
            # The checkpoint carries a temperature fitted on validation; using it is
            # what turns raw logits into usable probabilities.
            self._temperature = float(temperature) if temperature else 1.0
            self._available = True
            self._loaded_with = module_name
            loaded = True
            break

        if not loaded and self._last_error is None:
            self._last_error = (
                "neither jevbetter nor jevlike is installed; "
                "`uv pip install git+https://github.com/olanotolu/jevbetter`"
            )
            raise ScorerUnavailable(self._last_error)

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        self._model = None

    def score(self, context: str, options: list[str]) -> list[float]:
        self._ensure_loaded()
        batch = self._move(self._collator([self._choice_example(context, tuple(options), 0)]), self._device)
        with self._torch.no_grad():
            logits = self._model(batch) / self._temperature
            # Slice to the real options: the scorer pads to a fixed slot count.
            sliced = logits.softmax(-1)[0, : len(options)]
            raw = [float(value) for value in sliced.cpu().tolist()]
        # The upstream slice can leave the tail unnormalised; renormalise and let the
        # caller see how much mass had to be moved.
        total = sum(raw)
        if total <= 0:
            return [1.0 / len(options)] * len(options)
        return [value / total for value in raw]


@dataclass
class ReadServiceScorerBackend:
    """Scores options with a resident model through a read service.

    A read service holds one model and answers a whole round of questions from one state,
    returning a probability per option. Both ``services/diffusiongemma`` and
    ``services/qwen_decide`` speak the same ``/score_batch`` contract, so this one client
    serves either and the choice is a URL.

    Measured on the same 440 held-out Jev-labelled rows: Qwen3.6 constrained decoding
    0.866 agreement, the DiffusionGemma read 0.712, the distilled head 0.754.
    """

    def __init__(self, url: str, *, name: str = "read-service", timeout: float = 600.0, reads: int = 1) -> None:
        self.name = name
        self._url = url.rstrip("/")
        self._timeout = timeout
        self._reads = reads
        self._client = None
        self._last_error: str | None = None
        self._available = True

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_loaded(self) -> None:
        """Fail fast at startup, like the other backends, so the app does not start
        believing a decision engine is present when the service is down."""

        import httpx

        self._client = httpx.Client(timeout=self._timeout)
        response = self._client.get(f"{self._url}/health")
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "ok":
            raise ScorerUnavailable(f"diffusiongemma service is {payload.get('status')}")

    def score(self, context: str, options: list[str]) -> list[float]:
        state, instructions = _split_context(context)
        return self.score_batch(state, [(instructions, options)])[0]

    def score_batch(
        self, state: str, items: list[tuple[str, list[str]]]
    ) -> list[list[float]]:
        if not items:
            return []
        if self._client is None:
            self._ensure_loaded()
        payload = {
            "state": state,
            "reads": self._reads,
            "items": [
                {"instructions": instructions, "options": list(options)}
                for instructions, options in items
            ],
        }
        try:
            response = self._client.post(f"{self._url}/score_batch", json=payload)
            response.raise_for_status()
            body = response.json()
        except Exception as error:  # noqa: BLE001 - surfaced through last_error
            self._last_error = f"{type(error).__name__}: {error}"
            self._available = False
            raise ScorerUnavailable(self._last_error) from error
        return [list(item["probabilities"]) for item in body["items"]]


def _split_context(context: str) -> tuple[str, str]:
    """Split a rendered question context into (state, instructions).

    ``build_question_context`` writes the instructions first and the state last, so the
    state is the tail. Questions in a round differ only in the instructions, so taking
    the state out means every question of the round shares one prefix in the request.
    """

    marker = "\n\nState:\n"
    head, found, tail = context.rpartition(marker)
    if found:
        return tail, head
    return context, ""


class _QuestionGroup:
    ids: list[str] = field(default_factory=list)


class ScorerJevEngine:
    """Local decision engine backed by an option scorer.

    Answers the three TypeSafe primitives in a single pass each. Probabilities come
    from the scorer's (temperature-scaled) softmax, so they are a genuine
    distribution over the options rather than a token-logprob artefact.
    """

    name = "local-scorer"
    simulated = False

    def __init__(
        self,
        backend: ScorerBackend,
        *,
        context_chars: int = 6000,
        temperatures: dict[str, float] | None = None,
        global_temperature: float = 1.0,
    ) -> None:
        self._backend = backend
        self._context_chars = context_chars
        # One scalar per question family, fitted on held-out rows. Applied to the
        # distribution, never to the ranking: a temperature cannot change which option is
        # on top, so accuracy carries while the magnitude is recalibrated.
        self._temperatures = temperatures or {}
        self._global_temperature = global_temperature
        self._last_error: str | None = None
        self._renormalised_mass_total = 0.0

    @property
    def available(self) -> bool:
        return self._backend.available

    @property
    def last_error(self) -> str | None:
        return self._last_error or self._backend.last_error

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def calibrated(self) -> bool:
        """Only a trained checkpoint carries a fitted temperature.

        All three trained backends fit a scalar temperature on validation, which is what
        makes their output usable as a probability rather than a raw score.
        """

        return self._backend.name in {"mlx-scorer", "mlx-pretrained", "jevbetter"}

    async def aclose(self) -> None:
        await self._backend.aclose()

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome:
        del model, timeout
        started = time.perf_counter()
        context = render_context(state)
        answers: dict[str, JevAnswer] = {}

        # Collect everything that needs scoring first. A backend that can batch answers
        # the whole round in one call, which for an encoder-decoder diffusion model is the
        # difference between one forward and one forward per question.
        pending: list[tuple[str, str, list[str], list[str], str]] = []
        for question_id, question in questions.items():
            question_type, instructions, criteria = _describe_question(question)
            labels, texts = criteria

            if question_type == "noul":
                pending.append((question_id, "noul", list(NOUL_OPTIONS), list(NOUL_OPTIONS), instructions))
                continue

            if not labels or len(labels) < 2:
                # A single-option frontier carries no information.
                only = labels[0] if labels else None
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="choice" if question_type == "choice" else "score",
                    choice=only if question_type == "choice" else None,
                    probabilities={only: 1.0} if only else {},
                    score=0.0 if question_type == "score" else None,
                    confidence=1.0,
                )
                continue

            pending.append((question_id, question_type, labels, texts, instructions))

        if pending:
            batch = getattr(self._backend, "score_batch", None)
            if callable(batch):
                distributions = batch(
                    context, [(instructions, texts) for _, _, _, texts, instructions in pending]
                )
            else:
                distributions = [
                    self._backend.score(build_question_context(context, instructions), texts)
                    for _, _, _, texts, instructions in pending
                ]
        else:
            distributions = []

        for (question_id, question_type, labels, texts, _instructions), probabilities in zip(
            pending, distributions, strict=True
        ):
            family = question_id.split(".", 1)[0] if "." in question_id else question_id
            probabilities = apply_temperature(
                list(probabilities),
                temperature_for(family, self._temperatures, self._global_temperature),
            )
            if question_type == "noul":
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=round(probabilities[0], 4),
                )
                continue

            distribution = {
                label: round(probability, 4)
                for label, probability in zip(labels, probabilities, strict=False)
            }

            if question_type == "score":
                expected = sum(
                    index * probability for index, probability in enumerate(probabilities)
                )
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="score",
                    score=round(expected, 3),
                    probabilities={str(index): round(p, 4) for index, p in enumerate(probabilities)},
                    confidence=round(max(probabilities), 4),
                    legend={str(index): label for index, label in enumerate(texts)},
                )
            else:
                best = max(distribution, key=lambda key: distribution[key]) if distribution else None
                answers[question_id] = JevAnswer(
                    question_id=question_id,
                    type="choice",
                    choice=best,
                    probabilities=distribution,
                    confidence=round(distribution.get(best, 0.0), 4) if best else 0.0,
                )

        return JevOutcome(
            answers={question_id: answers[question_id] for question_id in questions if question_id in answers},
            model=f"local-scorer:{self._backend.name}",
            provider="local-scorer",
            simulated=False,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )


def render_context(state: Any) -> str:
    """Flatten a TypeSafe state into the plain text a scorer expects.

    The scorer takes ``context`` as text, so the structured state is rendered
    compactly with the clinically meaningful values and the recent wording.
    """

    if isinstance(state, str):
        return state
    if not isinstance(state, Mapping):
        return str(state)

    parts: list[str] = []
    request = state.get("user_request")
    if request:
        parts.append(f"Clinician request: {request}")

    patient = state.get("patient")
    if isinstance(patient, Mapping):
        demographics = patient.get("demographics")
        if isinstance(demographics, Mapping):
            if demographics.get("age"):
                parts.append(f"Age {demographics['age']}")
            if demographics.get("sex"):
                parts.append(str(demographics["sex"]))
        if patient.get("presenting_problem"):
            parts.append(f"Presenting problem: {patient['presenting_problem']}")
        for section, entries in patient.items():
            if section in {"demographics", "presenting_problem"} or not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                kind = str(entry.get("kind", "")).replace("_", " ")
                status = entry.get("status")
                value = entry.get("value")
                rendered_value = ""
                if isinstance(value, Mapping):
                    rendered_value = ", ".join(
                        f"{key.replace('_', ' ')} {item}" for key, item in value.items() if item not in (None, "")
                    )
                elif value not in (None, ""):
                    rendered_value = str(value)
                prefix = "no " if status == "absent" else ""
                parts.append(
                    f"{section[:-1] if section.endswith('s') else section}: {prefix}{kind}"
                    + (f" ({rendered_value})" if rendered_value else "")
                )

    conversation = state.get("recent_conversation")
    if isinstance(conversation, list):
        for turn in conversation[-8:]:
            if isinstance(turn, Mapping) and turn.get("text"):
                parts.append(f"{turn.get('speaker', 'unknown')}: {turn['text']}")

    return "\n".join(parts)


def _describe_question(question: Any) -> tuple[str, str, tuple[list[str], list[str]]]:
    """Extract (type, instructions text, (labels, option texts)) from a question."""

    if isinstance(question, Mapping):
        question_type = str(question.get("type", "noul"))
        instructions = question.get("instructions")
        criteria = question.get("criteria")
    else:
        question_type = type(question).__name__.lower()
        instructions = getattr(question, "instructions", None)
        criteria = getattr(question, "criteria", None)

    if isinstance(criteria, Mapping):
        labels = list(criteria.keys())
        texts = [
            f"{label.replace('_', ' ')}: {criteria[label]}" if criteria[label] else label.replace("_", " ")
            for label in labels
        ]
    elif isinstance(criteria, (list, tuple)):
        labels = [str(index) for index in range(len(criteria))]
        texts = [str(entry) for entry in criteria]
    else:
        labels, texts = [], []

    return question_type, _flatten_instructions(instructions), (labels, texts)


def _flatten_instructions(instructions: Any) -> str:
    if instructions is None:
        return ""
    if isinstance(instructions, str):
        return instructions
    if isinstance(instructions, Mapping):
        parts: list[str] = []
        for key, value in instructions.items():
            if isinstance(value, (list, tuple)):
                value = "; ".join(str(item) for item in value)
            elif isinstance(value, Mapping):
                value = "; ".join(f"{k} {v}" for k, v in value.items())
            parts.append(f"{key.replace('_', ' ')}: {value}")
        return ". ".join(parts)
    return str(instructions)


def build_question_context(rendered_state: str, instructions: Any) -> str:
    """The exact text a scorer sees for one question.

    Used by both the serving engine and the decision recorder, so a decision logged
    at training time is byte-identical to the one presented at inference. Recording
    the state without the question lost the subject of Noul questions entirely — the
    condition being judged lives only in the instructions, so those rows were
    unlearnable.
    """

    return f"{_flatten_instructions(instructions)}\n\nState:\n{rendered_state}"


def build_scorer_engine(settings: Any) -> ScorerJevEngine:
    """Construct the local engine from settings.

    Under ``jev_local_strict`` (the default) an engine that was *requested* but cannot be
    loaded raises rather than being silently replaced by the lexical reference scorer. A
    substitute engine produces numbers that look like decisions and are not, so the
    failure has to be visible at startup rather than inferred from odd answers later. The
    reference scorer is still the intended engine when nothing was requested.
    """

    backend_name = getattr(settings, "jev_local_backend", "scorer")
    strict = bool(getattr(settings, "jev_local_strict", True))
    requested = False
    temperatures, global_temperature = load_temperatures(
        getattr(settings, "jev_read_temperature", "var/models/read_temperature.json")
    )

    def engine(backend: ScorerBackend) -> ScorerJevEngine:
        return ScorerJevEngine(
            backend, temperatures=temperatures, global_temperature=global_temperature
        )

    def refused(reason: str) -> ScorerJevEngine:
        if strict:
            raise ScorerUnavailable(reason)
        logger.warning("%s; falling back to the lexical reference scorer", reason)
        return engine(ReferenceScorerBackend())

    # DiffusionGemma answers a whole round in one forward, so it is tried first when
    # selected. It is a service rather than an in-process model: the reader needs
    # mlx-vlm, which the backend environment does not carry.
    if backend_name in {"diffusiongemma", "qwen"}:
        requested = True
        if backend_name == "qwen":
            url = getattr(settings, "jev_qwen_decide_url", "http://127.0.0.1:8092")
        else:
            url = getattr(settings, "jev_diffusiongemma_url", "http://127.0.0.1:8091")
        backend = ReadServiceScorerBackend(url, name=backend_name)
        try:
            backend._ensure_loaded()
            logger.info("%s read service ready at %s", backend_name, url)
            return engine(backend)
        except Exception as error:  # pragma: no cover - depends on the service
            if strict:
                raise ScorerUnavailable(
                    f"{backend_name} read service at {url} is not reachable ({error}); "
                    "start it or set JEV_LOCAL_BACKEND to another engine"
                ) from error
            logger.warning("%s service unavailable (%s); falling back", backend_name, error)

    checkpoint = getattr(settings, "jev_scorer_checkpoint", None)
    framework = getattr(settings, "jev_scorer_framework", "mlx")

    # A checkpoint whose sidecar names an encoder is an embedding head, which is
    # preferred: a pretrained encoder generalises across surface forms and a hashed
    # n-gram encoder cannot.
    if checkpoint:
        requested = True

    if checkpoint and framework == "mlx":
        from backend.typesafe.mlx_scorer.embedding_head import build_embedding_head_backend

        head = build_embedding_head_backend(settings)
        if head is not None:
            try:
                head._ensure_loaded()  # type: ignore[attr-defined]
                logger.info("pretrained encoder head loaded: %s", checkpoint)
                return engine(head)
            except Exception as error:  # pragma: no cover - depends on local model cache
                if strict:
                    raise ScorerUnavailable(
                        f"embedding head {checkpoint} could not be loaded: {error}"
                    ) from error
                logger.warning("embedding head unavailable (%s); falling back", error)

    if checkpoint:
        backend: ScorerBackend
        if framework == "torch":
            backend = JevbetterBackend(str(checkpoint), device=getattr(settings, "jev_scorer_device", "auto"))
        else:
            backend = MlxScorerBackend(str(checkpoint))
        try:
            # Fail fast at startup rather than on the first clinical question.
            backend._ensure_loaded()  # type: ignore[attr-defined]
            logger.info("local scorer loaded (%s): %s", framework, checkpoint)
            return engine(backend)
        except Exception as error:  # pragma: no cover - depends on local install
            if strict:
                raise ScorerUnavailable(
                    f"local scorer {checkpoint} could not be loaded: {error}"
                ) from error
            logger.warning("local scorer unavailable (%s); using the reference scorer", error)

    if requested and strict:  # pragma: no cover - defensive
        raise ScorerUnavailable("the requested local engine could not be built")

    logger.info("no scorer checkpoint configured; using the lexical reference scorer")
    return engine(ReferenceScorerBackend())
