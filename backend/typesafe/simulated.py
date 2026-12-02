"""Simulated Jev engine.

This is a clearly-labelled offline stand-in, used only when no TypeSafe API key
is configured or ``JEV_MODE=simulated``. It exists so the whole pipeline can be
exercised without the remote service.

It is *not* Jev, it is *not* a language model, and it never claims to be. It
scores the same questions using the deterministic feature lexicon and the same
pinned ontology that the live questions are built from. Every result it returns
carries ``provider="simulated"`` and ``simulated=True``, which the API, the
debug trace, and the UI all surface.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from typing import Any

from backend.clinical_state.features import FeatureExtraction, extract_features
from backend.obs.metrics import Metrics
from backend.ontology import OntologyRegistry
from backend.ontology.models import DiseaseNode
from backend.typesafe.client import JevAnswer, JevOutcome
from backend.typesafe.questions import (
    FEATURE_QUESTIONS,
    MEDICATION_SAFETY_FEATURE_BY_TOPIC,
)
from backend.typesafe.watchers import WatcherPack


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _jitter(question_id: str, scale: float = 0.03) -> float:
    """Deterministic, reproducible micro-variation so probabilities are not all identical."""

    raw = int.from_bytes(hashlib.sha256(question_id.encode()).digest()[:8], "big") % 1000
    return ((raw / 1000.0) - 0.5) * 2.0 * scale


INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "diagnostic_reasoning": (
        "differential", "differentials", "diagnos", "could this be", "distinguish",
        "what is going on", "likely", "explain the", "possibilit", "consider",
    ),
    "investigation": (
        "investigat", "test", "which test", "scan", "bloods", "workup", "work up",
        "what should i order", "next step",
    ),
    "treatment": ("treat", "management", "manage", "therapy", "what should i do", "steroid dose"),
    "medication_safety": (
        "unsafe", "safe", "contraindicat", "interact", "jak inhibitor", "nsaid",
        "side effect", "toxicity", "can i use",
    ),
    "monitoring": ("monitor", "repeat", "how often", "surveillance", "follow up", "follow-up"),
    "prognosis": ("prognosis", "outcome", "course", "complication", "what happens"),
    "criteria_or_definition": ("criteria", "definition", "define", "classification", "acr", "eular"),
    "record_retrieval": ("what was", "again", "mentioned", "recall", "documented", "the crp again"),
    "summarisation": ("summar", "so far", "recap", "document the consultation"),
    "missing_information": ("missing", "not asked", "have i not", "what else", "overlooked"),
    "other": (),
}

CHOICE_OPTION_FEATURES: dict[str, dict[str, list[str]]] = {
    "syndrome.dominant_problem_type": {
        "musculoskeletal_pain": ["shoulder_hip_girdle", "hand_small_joint", "large_joint_involvement", "periarticular", "axial_spine"],
        "weakness": ["objective_weakness", "proximal_muscle_symptoms", "muscle_tenderness"],
        "swelling": ["peripheral_synovitis", "septic_arthritis_features", "large_joint_involvement"],
        "systemic_illness": ["systemic_features", "fever", "sepsis_features"],
        "neurological": ["focal_neurological", "peripheral_neuropathy", "saddle_anaesthesia"],
        "cardiorespiratory": ["breathlessness", "chest_pain", "productive_cough"],
        "other": [],
    },
    "syndrome.time_course": {
        "hyperacute_hours": ["immediate_instability"],
        "acute_days": ["acute_onset"],
        "subacute_weeks": ["subacute_onset"],
        "chronic_months": ["chronic_course"],
        "unknown": [],
    },
    "syndrome.focal_vs_multisystem": {
        "focal": ["monoarticular", "periarticular"],
        "regional": ["shoulder_hip_girdle", "large_joint_involvement"],
        "multisystem": ["systemic_features", "fever", "polyarticular"],
        "unclear": [],
    },
    "syndrome.anatomical_distribution": {
        "proximal": ["proximal_muscle_symptoms", "bilateral_girdle_pain", "shoulder_hip_girdle"],
        "distal": ["hand_small_joint", "peripheral_neuropathy"],
        "both": ["hand_small_joint", "bilateral_girdle_pain"],
        "not_applicable": [],
        "unclear": [],
    },
    "syndrome.tissue_level": {
        "articular": ["peripheral_synovitis", "monoarticular", "large_joint_involvement"],
        "periarticular": ["periarticular", "enthesitis_dactylitis"],
        "muscular": ["muscle_tenderness", "objective_weakness", "proximal_muscle_symptoms"],
        "mixed": ["peripheral_synovitis", "periarticular"],
        "unclear": [],
    },
}

FEATURE_SIGNAL_WEIGHT: dict[str, float] = {
    "raised_inflammatory_markers": 1.6,
    "peripheral_synovitis": 1.5,
    "objective_weakness": 1.4,
    "bilateral_girdle_pain": 1.5,
    "morning_stiffness_prolonged": 1.5,
    "age_over_50": 1.2,
    "systemic_features": 1.3,
    "fever": 1.2,
    "sepsis_features": 1.6,
    "immediate_instability": 2.0,
    "focal_neurological": 1.6,
    "saddle_anaesthesia": 1.8,
    "visual_disturbance": 1.7,
    "scalp_tenderness": 1.5,
    "jaw_claudication": 1.6,
    "septic_arthritis_features": 1.7,
    "critical_pathology": 1.6,
    "new_headache": 1.3,
    "immunosuppressed": 1.2,
}


class SimulatedJevEngine:
    name = "simulated"
    simulated = True

    def __init__(
        self,
        ontology: OntologyRegistry,
        watcher_pack: WatcherPack,
        management_tree: Any | None = None,
        *,
        metrics: Metrics | None = None,
    ) -> None:
        self._ontology = ontology
        self._watcher_pack = watcher_pack
        self._management = management_tree
        self._metrics = metrics
        self._available = True
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        return None

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> JevOutcome:
        started = time.perf_counter()
        corpus, request_text = _flatten_state(state)
        features = extract_features(corpus)

        answers: dict[str, JevAnswer] = {}
        for question_id, question in questions.items():
            question_type = _question_type(question)
            if question_type == "choice":
                answers[question_id] = self._answer_choice(question_id, question, features, request_text)
            elif question_type == "score":
                answers[question_id] = self._answer_score(question_id, question, features)
            else:
                answers[question_id] = self._answer_noul(question_id, features, request_text)

        return JevOutcome(
            answers=answers,
            model="simulated",
            provider="simulated",
            simulated=True,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            input_tokens=None,
            output_tokens=None,
        )

    # -- question handlers --------------------------------------------------
    def _answer_noul(self, question_id: str, features: FeatureExtraction, request_text: str) -> JevAnswer:
        if question_id == "intent.primary":
            return JevAnswer(question_id=question_id, type="noul", noul=0.5)

        if question_id.startswith("specialty."):
            family_id = question_id.split(".", 1)[1]
            return JevAnswer(
                question_id=question_id,
                type="noul",
                noul=self._specialty_relevance(family_id, features, question_id),
            )

        if question_id.startswith("management.") and self._management is not None:
            question = self._management.by_id(question_id.split(".", 1)[1])
            if question is not None:
                prior = 0.05 if question.severity in {"critical", "high"} else 0.08
                return JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=self._score_features(question.features, features, prior=prior, jitter_key=question_id),
                )

        if question_id.startswith("watcher.") or question_id.startswith("confirm."):
            watcher_id = question_id.split(".", 1)[1]
            spec = self._watcher_pack.by_id(watcher_id)
            if spec is not None:
                return JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=self._score_features(spec.features, features, prior=0.05, jitter_key=question_id),
                )

        if question_id.startswith("candidate."):
            disease_id = question_id.split(".", 1)[1]
            disease = self._ontology.diseases.diseases.get(disease_id)
            if disease is not None:
                return JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=self._candidate_score(disease, features, question_id),
                )

        if question_id.startswith("discriminator."):
            feature_key = question_id.split(".", 1)[1]
            return JevAnswer(
                question_id=question_id,
                type="noul",
                noul=self._feature_noul(feature_key, features, question_id),
            )

        if question_id.startswith("missing."):
            feature_key = question_id.split(".", 1)[1]
            status = features.status(feature_key)
            probability = {"present": 0.15, "absent": 0.15, "unknown": 0.85}[status]
            return JevAnswer(
                question_id=question_id,
                type="noul",
                noul=min(0.97, max(0.03, probability + _jitter(question_id))),
            )

        if question_id.startswith("med_safety."):
            feature_key = MEDICATION_SAFETY_FEATURE_BY_TOPIC.get(question_id)
            if feature_key:
                return JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=self._score_features([feature_key], features, prior=0.08, jitter_key=question_id),
                )

        if question_id.startswith("syndrome.") or question_id.startswith("systemic.") or question_id.startswith("ontology."):
            feature_key = question_id.split(".", 1)[1]
            if feature_key in FEATURE_QUESTIONS or feature_key in FEATURE_SIGNAL_WEIGHT:
                return JevAnswer(
                    question_id=question_id,
                    type="noul",
                    noul=self._feature_noul(feature_key, features, question_id),
                )

        return JevAnswer(question_id=question_id, type="noul", noul=0.5 + _jitter(question_id, 0.05))

    def _answer_choice(
        self,
        question_id: str,
        question: Any,
        features: FeatureExtraction,
        request_text: str,
    ) -> JevAnswer:
        options = _criteria_keys(question)

        if question_id == "intent.primary":
            probabilities = self._intent_probabilities(options, request_text)
        elif question_id in CHOICE_OPTION_FEATURES:
            probabilities = self._option_probabilities(CHOICE_OPTION_FEATURES[question_id], options, features, question_id)
        elif question_id == "family.primary":
            probabilities = self._family_probabilities(options, features)
        elif question_id.startswith("ontology."):
            probabilities = self._disease_option_probabilities(options, features, question_id)
        elif question_id.startswith("investigation."):
            probabilities = self._investigation_probabilities(options, features, question_id)
        elif question_id.startswith("criteria."):
            probabilities = _uniform(options, question_id)
        else:
            probabilities = self._keyword_probabilities(options, features.text, question_id)

        choice = max(probabilities, key=lambda key: probabilities[key]) if probabilities else ""
        return JevAnswer(
            question_id=question_id,
            type="choice",
            choice=choice,
            probabilities=probabilities,
            confidence=_confidence(list(probabilities.values())),
        )

    def _answer_score(self, question_id: str, question: Any, features: FeatureExtraction) -> JevAnswer:
        criteria = _score_criteria(question)
        levels = len(criteria)
        if levels < 2:
            return JevAnswer(question_id=question_id, type="score", score=0.0, probabilities={"0": 1.0}, confidence=1.0)

        if question_id.startswith("allocation."):
            family_id = question_id.split(".", 1)[1]
            relevance = self._specialty_relevance(family_id, features, f"specialty.{family_id}")
            # Map independent relevance onto the ordered "how many" levels.
            target = int(round(min(1.0, max(0.0, relevance)) * 3.4))
        elif question_id.startswith("discriminator.morning_stiffness") or question_id == "syndrome.morning_stiffness_minutes":
            minutes = features.values.get("morning_stiffness_minutes")
            target = _stiffness_level(minutes)
        else:
            target = 0

        probabilities: dict[str, float] = {}
        for level in range(levels):
            distance = abs(level - target)
            probabilities[str(level)] = math.exp(-1.4 * distance)
        total = sum(probabilities.values())
        probabilities = {key: value / total for key, value in probabilities.items()}
        score = sum(int(key) * value for key, value in probabilities.items())
        legend = {str(index): str(criteria[index]) for index in range(levels)}
        return JevAnswer(
            question_id=question_id,
            type="score",
            score=score,
            probabilities=probabilities,
            confidence=_confidence(list(probabilities.values())),
            legend=legend,
        )

    # -- scoring helpers ----------------------------------------------------
    def _feature_noul(self, feature_key: str, features: FeatureExtraction, question_id: str) -> float:
        status = features.status(feature_key)
        if status == "present":
            base = 0.93
        elif status == "absent":
            base = 0.07
        else:
            base = 0.42
        return min(0.98, max(0.02, base + _jitter(question_id)))

    def _score_features(
        self,
        feature_keys: list[str],
        features: FeatureExtraction,
        *,
        prior: float = 0.05,
        jitter_key: str = "",
    ) -> float:
        """Combine independent feature signals into a probability.

        The score rises with both the strength of each present feature and the
        *number* of independent present features. Not-yet-established features
        contribute nothing: missing information must not read as negative.
        """

        if not feature_keys:
            return prior + _jitter(jitter_key)
        present = [key for key in feature_keys if features.is_present(key)]
        absent = [key for key in feature_keys if features.is_absent(key)]
        if not present:
            return min(0.35, prior + 0.06 * len(absent) + _jitter(jitter_key))

        weights = [FEATURE_SIGNAL_WEIGHT.get(key, 1.0) for key in present]
        average_weight = sum(weights) / len(weights)
        raw = average_weight * 1.6 + 0.7 * (len(present) - 1)
        probability = prior + (1.0 - prior) * _sigmoid(raw - 1.2)
        if absent:
            probability -= 0.05 * len(absent)
        return min(0.98, max(0.02, probability + _jitter(jitter_key)))

    def _candidate_score(self, disease: DiseaseNode, features: FeatureExtraction, question_id: str) -> float:
        """Plausibility of one condition, judged on its own merits.

        Evidence strength matters more than the *fraction* of a short list that
        happens to match: a condition carried only by generic features (chronic
        course, no systemic features) must not outrank one with several specific
        features. Missing features contribute nothing.
        """

        support = disease.supporting_features
        contradict = disease.contradicting_features

        present_support = [key for key in support if features.is_present(key)]
        absent_support = [key for key in support if features.is_absent(key)]
        present_contradict = [key for key in contradict if features.is_present(key)]
        absent_contradict = [key for key in contradict if features.is_absent(key)]

        if not present_support:
            base = 0.03 - 0.02 * len(present_contradict)
            return min(0.98, max(0.01, base + _jitter(question_id)))

        weights = [FEATURE_SIGNAL_WEIGHT.get(key, 1.0) for key in present_support]
        total_weight = sum(weights)
        mean_weight = total_weight / len(weights)
        evidence_factor = min(1.0, total_weight / 4.0)

        raw = evidence_factor * (0.6 * total_weight + 0.9 * mean_weight) - 2.2
        score = 0.05 + 0.90 * _sigmoid(raw)
        score -= 0.25 * (len(present_contradict) / max(1, len(contradict)))
        score -= 0.05 * (len(absent_support) / max(1, len(support)))
        score += 0.03 * (len(absent_contradict) / max(1, len(contradict)))

        return min(0.98, max(0.02, score + _jitter(question_id)))

    def _option_probabilities(
        self,
        option_features: dict[str, list[str]],
        options: list[str],
        features: FeatureExtraction,
        question_id: str,
    ) -> dict[str, float]:
        raw: dict[str, float] = {}
        for option in options:
            keys = option_features.get(option, [])
            weight = sum(FEATURE_SIGNAL_WEIGHT.get(key, 1.0) for key in keys if features.is_present(key))
            raw[option] = math.exp(weight * 1.8) if weight else (0.35 if option in {"unknown", "unclear", "other", "not_applicable"} else 0.12)
        return _normalise(raw, question_id)

    def _disease_option_probabilities(
        self, options: list[str], features: FeatureExtraction, question_id: str
    ) -> dict[str, float]:
        """Score a Choice whose options are disease ids within one family."""

        raw: dict[str, float] = {}
        for option in options:
            disease = self._ontology.diseases.diseases.get(option)
            if disease is None:
                raw[option] = 0.04
                continue
            raw[option] = max(0.02, self._candidate_score(disease, features, f"{question_id}.{option}"))
        return _normalise(raw, question_id)

    def _specialty_relevance(self, family_id: str, features: FeatureExtraction, question_id: str) -> float:
        """Independent plausibility that a specialty contributes to the differential."""

        try:
            members = self._ontology.diseases.diseases_in_family(family_id)
        except KeyError:
            members = []
        if not members:
            return 0.05 + _jitter(question_id)
        scores = sorted(
            (self._candidate_score(member, features, f"specialty.{family_id}.{member.id}") for member in members),
            reverse=True,
        )
        top = scores[0]
        mean = sum(scores) / len(scores)
        # A specialty qualifies on its best member, tempered by the family average.
        return min(0.98, max(0.02, 0.72 * top + 0.28 * mean + _jitter(question_id)))

    def _family_probabilities(self, options: list[str], features: FeatureExtraction) -> dict[str, float]:
        raw: dict[str, float] = {}
        for option in options:
            try:
                members = self._ontology.diseases.diseases_in_family(option)
            except KeyError:
                members = []
            if not members:
                raw[option] = 0.05
                continue
            scores = sorted(
                (self._candidate_score(member, features, f"family.{option}.{member.id}") for member in members),
                reverse=True,
            )
            top = scores[0]
            mean = sum(scores) / len(scores)
            raw[option] = max(0.02, 0.65 * top + 0.35 * mean)
        return _normalise(raw, "family.primary")

    def _investigation_probabilities(
        self, options: list[str], features: FeatureExtraction, question_id: str
    ) -> dict[str, float]:
        raw: dict[str, float] = {}
        for option in options:
            if features.is_present(option):
                raw[option] = 0.10
            elif features.unknown(option):
                raw[option] = 1.0
            else:
                raw[option] = 0.20
        return _normalise(raw, question_id)

    def _intent_probabilities(self, options: list[str], request_text: str) -> dict[str, float]:
        lowered = request_text.lower()
        raw: dict[str, float] = {}
        for option in options:
            keywords = INTENT_KEYWORDS.get(option, ())
            hits = sum(1 for keyword in keywords if keyword in lowered)
            raw[option] = 0.35 + 1.6 * hits
        return _normalise(raw, "intent.primary")

    def _keyword_probabilities(self, options: list[str], corpus: str, question_id: str) -> dict[str, float]:
        lowered = corpus.lower()
        raw: dict[str, float] = {}
        for option in options:
            tokens = [token for token in option.replace("_", " ").split() if len(token) > 3]
            hits = sum(1 for token in tokens if token in lowered)
            raw[option] = 0.4 + hits
        return _normalise(raw, question_id)


# -- module helpers ---------------------------------------------------------


QUESTION_PREFIXES = (
    "any ",
    "any more",
    "have you",
    "has your",
    "do you",
    "does it",
    "is there",
    "are you",
    "are there",
    "when ",
    "where ",
    "how ",
    "how long",
    "what ",
    "which ",
    "who ",
    "why ",
    "can you",
    "could you",
    "would you",
    "tell me",
    "let me",
    "let us",
    "i will examine",
    "i'll examine",
    "on examination",
    "we will need",
    "we'll need",
    "i am going to",
    "i'm going to",
)


def _is_question(text: str) -> bool:
    stripped = text.strip().lower()
    if stripped.endswith("?"):
        return True
    return any(stripped.startswith(prefix) for prefix in QUESTION_PREFIXES)


def _flatten_state(state: Any) -> tuple[str, str]:
    """Return (clinical corpus, raw user request) from a TypeSafe state object.

    Clinician questions are excluded from the corpus: asking "any weight loss?"
    is not evidence of weight loss. Only facts and transcribed statements are
    treated as evidence.
    """

    if isinstance(state, str):
        return state, state
    if not isinstance(state, Mapping):
        return str(state), ""

    request_text = str(state.get("user_request") or "")
    parts: list[str] = []

    patient = state.get("patient")
    if isinstance(patient, Mapping):
        demographics = patient.get("demographics")
        if isinstance(demographics, Mapping):
            age = demographics.get("age")
            sex = demographics.get("sex")
            if age:
                parts.append(f"age {age}")
            if sex:
                parts.append(f"aged {age} {sex}" if age else str(sex))
        if patient.get("presenting_problem"):
            parts.append(str(patient["presenting_problem"]))
        for section, entries in patient.items():
            if section in {"demographics", "presenting_problem"} or not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                kind = str(entry.get("kind", "")).replace("_", " ")
                label = str(entry.get("label") or kind)
                status = entry.get("status")
                if status == "absent":
                    parts.append(f"no {kind}")
                    parts.append(f"denies {kind}")
                    continue
                if status in {"resolved", "historical"}:
                    parts.append(f"history of {kind}")
                else:
                    parts.append(kind)
                if label:
                    parts.append(label)
                value = entry.get("value")
                if isinstance(value, Mapping):
                    for key, item in value.items():
                        if item in (None, ""):
                            continue
                        if key in {"minutes", "hours", "days", "weeks", "months", "years"}:
                            parts.append(f"{item} {key}")
                        else:
                            parts.append(str(item))
                elif value not in (None, ""):
                    parts.append(str(value))
                temporality = entry.get("temporality")
                if temporality:
                    parts.append(str(temporality))

    conversation = state.get("recent_conversation")
    if isinstance(conversation, list):
        for turn in conversation:
            if not isinstance(turn, Mapping) or not turn.get("text"):
                continue
            text = str(turn["text"])
            if _is_question(text):
                continue
            parts.append(text)

    return " . ".join(part for part in parts if part), request_text


def _question_type(question: Any) -> str:
    if isinstance(question, Mapping):
        return str(question.get("type", "noul"))
    return type(question).__name__.lower()


def _criteria_keys(question: Any) -> list[str]:
    criteria = question.get("criteria") if isinstance(question, Mapping) else getattr(question, "criteria", None)
    if isinstance(criteria, Mapping):
        return list(criteria.keys())
    if isinstance(criteria, (list, tuple)):
        return [str(entry) for entry in criteria]
    return []


def _score_criteria(question: Any) -> list[Any]:
    criteria = question.get("criteria") if isinstance(question, Mapping) else getattr(question, "criteria", None)
    if isinstance(criteria, (list, tuple)):
        return list(criteria)
    return []


def _normalise(raw: dict[str, float], question_id: str) -> dict[str, float]:
    if not raw:
        return {}
    adjusted = {key: max(value, 1e-6) * (1.0 + _jitter(f"{question_id}.{key}", 0.02)) for key, value in raw.items()}
    total = sum(adjusted.values())
    return {key: round(value / total, 4) for key, value in adjusted.items()}


def _uniform(options: list[str], question_id: str) -> dict[str, float]:
    return _normalise({option: 1.0 for option in options}, question_id)


def _confidence(probabilities: list[float]) -> float:
    if not probabilities:
        return 0.0
    top = max(probabilities)
    return round(min(1.0, top), 4)


def _stiffness_level(minutes: int | None) -> int:
    if minutes is None:
        return 0
    if minutes < 15:
        return 1
    if minutes < 30:
        return 2
    if minutes <= 60:
        return 3
    return 4
