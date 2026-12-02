"""Deterministic clinical feature extraction.

This is a small, explicit, clinician-readable lexicon used in two places:

* the offline deterministic state reducer, and
* the simulated Jev engine (the demo fallback when no TypeSafe API key exists).

It is a demo convenience, not a clinical device, and it is deliberately kept out
of the live TypeSafe path: when a real API key is configured, Jev makes the
judgments and this lexicon is only used to build deterministic state from text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

NEGATION_CUES = (
    "no ",
    "no evidence of ",
    "denies ",
    "denied ",
    "without ",
    "negative for ",
    "not ",
    "never ",
    "absent",
    "unremarkable",
    "normal ",
)

_AGE_RE = re.compile(r"\b(?:aged?\s+)?(\d{1,3})\s*(?:-|\s)?\s*(?:year|yr|y)s?[ -]?old\b")
_AGE_RE2 = re.compile(r"\bage[d]?\s+(\d{1,3})\b")
_DURATION_RE = re.compile(
    r"\b(\d{1,3})\s*(minutes?|mins?|hours?|hrs?)\b",
)
_WORD_DURATION = {
    "half an hour": 30,
    "an hour": 60,
    "one hour": 60,
    "two hours": 120,
    "three hours": 180,
    "a couple of hours": 120,
    "all morning": 180,
    "over an hour": 75,
    "more than an hour": 75,
}
_LAB_RE = re.compile(
    r"\b(crp|esr|creatinine kinase|ck|haemoglobin|hemoglobin|hb|platelets|sodium|potassium|"
    r"lactate|troponin|wbc|white cell count|alt|ast|tsh|glucose|hba1c|ferritin)\b"
    r"[^0-9\-]{0,24}(\d{1,5}(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FeatureRule:
    key: str
    any_of: tuple[str, ...]
    description: str = ""
    weight: float = 1.0


FEATURE_RULES: tuple[FeatureRule, ...] = (
    # -- demographics / context -------------------------------------------
    # age_over_50 is derived numerically from the extracted age, not by keyword.
    FeatureRule("immunosuppressed", (
        "methotrexate", "azathioprine", "tocilizumab", "adalimumab", "etanercept",
        "infliximab", "rituximab", "cyclophosphamide", "mycophenolate", "leflunomide",
        "prednisolone", "prednisone", "steroid", "biologic", "secukinumab", "ustekinumab",
        "tofacitinib", "baricitinib", "upadacitinib", "jak inhibitor", "hydroxychloroquine",
    ), "On an immunomodulatory or immunosuppressive drug"),
    FeatureRule("jak_inhibitor_current", (
        "tofacitinib", "baricitinib", "upadacitinib", "filgotinib", "ruxolitinib", "jak inhibitor",
    ), "Currently on a JAK inhibitor"),
    FeatureRule("nsaid_or_analgesia", ("ibuprofen", "naproxen", "paracetamol", "acetaminophen", "diclofenac", "celecoxib")),
    FeatureRule("statin", ("atorvastatin", "simvastatin", "rosuvastatin", "statin")),
    FeatureRule("anticoagulant", ("warfarin", "apixaban", "rivaroxaban", "heparin", "edoxaban")),

    # -- temporal pattern --------------------------------------------------
    FeatureRule("acute_onset", ("sudden onset", "since this morning", "since yesterday", "abrupt", "acute onset")),
    FeatureRule("subacute_onset", ("for two weeks", "for 2 weeks", "for three weeks", "for a month", "over the last few weeks", "for several weeks")),
    FeatureRule("chronic_course", ("for six months", "for 6 months", "for years", "longstanding", "chronic", "for months")),
    FeatureRule("morning_stiffness", ("morning stiffness", "stiff in the morning", "stiffness in the morning", "stiff when i wake", "stiff on waking")),
    FeatureRule("better_with_activity", ("better with activity", "easier once i move", "loosens up", "improves with movement", "better after moving")),
    FeatureRule("worse_with_activity", ("worse with activity", "worse on walking", "worse with exercise", "aggravated by movement")),
    FeatureRule("night_pain", ("night pain", "wakes me at night", "wakes me from sleep")),
    FeatureRule("systemic_features", ("weight loss", "night sweats", "drenching sweats", "loss of appetite", "fevers and sweats", "feeling generally unwell", "malaise")),

    # -- anatomical pattern -------------------------------------------------
    FeatureRule("bilateral_girdle_pain", (
        "both shoulders", "bilateral shoulder", "both hips", "bilateral hip", "shoulder and hip",
        "hip and shoulder", "girdle", "both arms", "both thighs", "symmetrical shoulder",
        "shoulders and hips",
    ), "Bilateral shoulder and/or hip girdle involvement"),
    FeatureRule("shoulder_hip_girdle", ("shoulder", "hip", "girdle", "thigh", "upper arm")),
    FeatureRule("proximal_muscle_symptoms", ("proximal", "shoulder", "hip", "thigh", "upper arm", "difficulty lifting arms", "cannot raise arms", "trouble getting out of a chair")),
    FeatureRule("hand_small_joint", ("hands", "hand ", "wrists", "wrist", "fingers", "knuckles", "mcp", "pip", "small joints", "metacarpophalangeal")),
    FeatureRule("peripheral_synovitis", ("synovitis", "swollen joint", "swollen joints", "joint swelling", "symmetric swelling", "synovial thickening", "boggy swelling")),
    FeatureRule("large_joint_involvement", ("knee", "knees", "shoulder", "shoulders", "hip", "hips", "ankle", "elbow")),
    FeatureRule("axial_spine", ("back pain", "spine", "sacroiliac", "sacroiliitis", "neck pain", "cervical spine")),
    FeatureRule("enthesitis_dactylitis", ("dactylitis", "sausage digit", "enthesitis", "heel pain", "plantar fasciitis", "achilles")),
    FeatureRule("periarticular", ("bursitis", "tenosynovitis", "periarticular", "around the joint")),
    FeatureRule("monoarticular", ("single joint", "one joint", "monoarthritis")),
    FeatureRule("polyarticular", ("multiple joints", "several joints", "polyarthritis", "many joints")),

    # -- inflammatory vs mechanical ----------------------------------------
    FeatureRule("raised_inflammatory_markers", (
        "raised crp", "elevated crp", "crp is raised", "high crp", "raised esr", "elevated esr",
        "inflammatory markers are raised", "inflammatory markers raised", "high inflammatory markers",
        "raised inflammatory markers",
    ), "Objective inflammatory markers raised"),
    FeatureRule("mechanical_features", ("mechanical", "wear and tear", "osteoarthritis", "degenerative", "grinding", "crepitus", "stiffness after rest")),
    FeatureRule("no_systemic_features", ("no systemic", "no constitutional", "no fevers", "no weight loss", "systemically well", "no night sweats")),

    # -- neurological / muscular -------------------------------------------
    FeatureRule("objective_weakness", ("weakness", "cannot lift", "unable to lift", "difficulty rising from a chair", "cannot climb stairs", "muscle weakness", "reduced power", "proximal weakness")),
    FeatureRule("pain_limited_movement", ("pain on movement", "painful to move", "pain limits", "hurts to lift", "pain prevents", "too painful to move")),
    FeatureRule("focal_neurological", ("facial droop", "hemiparesis", "slurred speech", "one-sided weakness", "weakness on one side", "sudden weakness", "stroke", "hemiplegia", "unilateral numbness")),
    FeatureRule("saddle_anaesthesia", ("saddle anaesthesia", "saddle numbness", "saddle sensory", "numbness in the saddle")),
    FeatureRule("bladder_bowel_dysfunction", ("bladder dysfunction", "bowel dysfunction", "incontinence", "retention of urine", "cannot pass urine")),
    FeatureRule("bilateral_leg_weakness", ("both legs weak", "bilateral leg weakness", "progressive leg weakness", "legs giving way")),
    FeatureRule("peripheral_neuropathy", ("numbness", "tingling", "pins and needles", "neuropathy")),
    FeatureRule("muscle_tenderness", ("muscle tenderness", "tender muscles", "myalgia", "muscle pain", "aching muscles")),
    FeatureRule("muscle_atrophy", ("muscle wasting", "atrophy")),

    # -- GCA specific ------------------------------------------------------
    FeatureRule("new_headache", ("headache", "head pain", "new head pain")),
    FeatureRule("scalp_tenderness", ("scalp tenderness", "tender scalp", "sore scalp", "scalp is tender", "painful scalp")),
    FeatureRule("jaw_claudication", ("jaw claudication", "jaw pain when chewing", "pain chewing", "tired jaw", "jaw aches when eating")),
    FeatureRule("visual_disturbance", ("blurred vision", "blurring of vision", "visual blurring", "vision loss", "loss of vision", "amaurosis", "double vision", "diplopia", "transient visual", "visual disturbance", "sight loss")),
    FeatureRule("temporal_artery_abnormal", ("temporal artery", "tender temporal", "thickened temporal", "pulseless temporal")),
    FeatureRule("polymyalgic_symptoms", ("shoulder and hip", "girdle", "morning stiffness")),

    # -- infection ---------------------------------------------------------
    FeatureRule("fever", ("fever", "febrile", "temperature of", "high temperature", "rigors", "shivering")),
    FeatureRule("productive_cough", ("productive cough", "sputum", "phlegm", "coughing up")),
    FeatureRule("dysuria", ("dysuria", "burning when passing urine", "burning on urination", "urinary frequency", "urinary urgency", "urine infection", "uti")),
    FeatureRule("recent_infection", ("recent infection", "recently had a cold", "recent chest infection", "recent dental", "recent procedure")),
    FeatureRule("septic_arthritis_features", ("hot swollen joint", "single hot", "acute monoarthritis", "unable to weight bear", "unable to bear weight", "very hot joint")),
    FeatureRule("meningism", ("neck stiffness with fever", "photophobia", "meningitis")),
    FeatureRule("sepsis_features", (
        "hypotensive", "low blood pressure", "confused and febrile", "septic", "lactate",
        "tachycardic", "rigors", "shivery", "temperature is", "temperature of", "very unwell",
        "look unwell", "looks unwell", "feel unwell", "feels unwell", "very unwell and shivery",
    )),
    FeatureRule("systemically_unwell", ("very unwell", "feel terrible", "feeling terrible", "extremely unwell")),

    # -- cardiopulmonary ---------------------------------------------------
    FeatureRule("chest_pain", ("chest pain", "central chest", "crushing chest")),
    FeatureRule("breathlessness", ("breathless", "shortness of breath", "dyspnoea", "dyspnea", "sob ")),
    FeatureRule("haemoptysis", ("haemoptysis", "hemoptysis", "coughing up blood")),
    FeatureRule("palpitations", ("palpitations", "irregular heartbeat")),
    FeatureRule("leg_swelling", ("leg swelling", "calf swelling", "unilateral leg swelling")),

    # -- drug reaction -----------------------------------------------------
    FeatureRule("drug_rash", ("rash", "urticaria", "hives", "erythema multiforme")),
    FeatureRule("angioedema", ("angioedema", "swelling of lips", "swollen lips", "swollen tongue", "throat swelling")),
    FeatureRule("anaphylaxis", ("anaphylaxis", "anaphylactic")),
    FeatureRule("sjs_ten", ("stevens johnson", "toxic epidermal", "skin peeling", "mucosal ulceration")),

    # -- critical pathology ------------------------------------------------
    FeatureRule("critical_pathology", (
        "critical result", "panic value", "haemoglobin 6", "haemoglobin 7", "hemoglobin 6", "hemoglobin 7",
        "platelets 2", "platelets 3", "sodium 11", "sodium 12", "potassium 6", "potassium 7",
        "lactate 4", "lactate 5", "troponin", "acute kidney injury", "aki stage",
    )),
    FeatureRule("vte_history", ("deep vein thrombosis", "dvt", "pulmonary embolism", "pe ", "venous thromboembolism")),
    FeatureRule("malignancy_history", ("cancer", "carcinoma", "malignancy", "lymphoma", "myeloma", "melanoma")),
    FeatureRule("tb_history", ("tuberculosis", "tb ", "latent tb")),
    FeatureRule("hepatitis_history", ("hepatitis b", "hepatitis c", "cirrhosis")),
    FeatureRule("immunosuppression_history", ("splenectomy", "asplenia", "hiv", "neutropenia")),

    # -- instability -------------------------------------------------------
    FeatureRule("immediate_instability", ("unresponsive", "not breathing", "cardiac arrest", "severe hypotension", "shock", "collapsed", "unconscious", "gcs 3")),
    FeatureRule("tachycardia", ("tachycardic", "heart rate 1", "pulse 1")),
)

FEATURE_BY_KEY: dict[str, FeatureRule] = {rule.key: rule for rule in FEATURE_RULES}


@dataclass
class FeatureExtraction:
    present: set[str] = field(default_factory=set)
    absent: set[str] = field(default_factory=set)
    evidence: dict[str, list[str]] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)
    text: str = ""

    def is_present(self, key: str) -> bool:
        return key in self.present and key not in self.absent

    def is_absent(self, key: str) -> bool:
        return key in self.absent and key not in self.present

    def unknown(self, key: str) -> bool:
        return key not in self.present and key not in self.absent

    def status(self, key: str) -> str:
        if self.is_present(key):
            return "present"
        if self.is_absent(key):
            return "absent"
        return "unknown"

    def age(self) -> int | None:
        return self.values.get("age")

    def as_dict(self) -> dict[str, Any]:
        return {
            "present": sorted(self.present),
            "absent": sorted(self.absent),
            "values": self.values,
        }


def is_negated(text: str, position: int) -> bool:
    window = text[max(0, position - 32) : position]
    return any(cue in window for cue in NEGATION_CUES)


_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}


def _compiled(pattern: str) -> re.Pattern[str]:
    cached = _PATTERN_CACHE.get(pattern)
    if cached is None:
        body = re.escape(pattern).replace(r"\ ", r"\s+")
        # An optional plural suffix lets "fevers" match the pattern "fever" without
        # letting "myalgia" match inside "polymyalgia".
        cached = re.compile(r"\b" + body + r"(?:s|es)?\b", re.IGNORECASE)
        _PATTERN_CACHE[pattern] = cached
    return cached


def _occurrences(text: str, pattern: str) -> list[int]:
    return [match.start() for match in _compiled(pattern).finditer(text)]


def extract_features(text: str) -> FeatureExtraction:
    lowered = re.sub(r"\s+", " ", text.lower())
    extraction = FeatureExtraction(text=text)

    for rule in FEATURE_RULES:
        # Every occurrence is considered. A single non-negated mention establishes
        # presence; a feature is only absent when every mention is negated.
        present_at: int | None = None
        absent_at: int | None = None
        for pattern in rule.any_of:
            for index in _occurrences(lowered, pattern):
                if is_negated(lowered, index):
                    if absent_at is None:
                        absent_at = index
                elif present_at is None:
                    present_at = index
            if present_at is not None:
                break
        if present_at is not None:
            extraction.present.add(rule.key)
            snippet_start = max(0, present_at - 40)
            extraction.evidence.setdefault(rule.key, []).append(
                lowered[snippet_start : present_at + 60].strip()
            )
        elif absent_at is not None:
            extraction.absent.add(rule.key)

    age = _extract_age(lowered)
    if age is not None:
        extraction.values["age"] = age

    stiffness_minutes = _extract_stiffness_minutes(lowered)
    if stiffness_minutes is not None:
        extraction.values["morning_stiffness_minutes"] = stiffness_minutes
        if stiffness_minutes >= 45:
            extraction.present.add("morning_stiffness_prolonged")
        elif stiffness_minutes < 30:
            extraction.present.add("morning_stiffness_brief")

    extraction.values["labs"] = extract_lab_values(lowered)

    if extraction.is_present("pain_limited_movement") and not extraction.is_present("objective_weakness"):
        extraction.present.add("pain_limited_not_true_weakness")

    # The lexicon marker for age_over_50 is only meaningful once resolved numerically.
    extraction.present.discard("age_over_50")
    extraction.absent.discard("age_over_50")
    if age is not None:
        if age >= 50:
            extraction.present.add("age_over_50")
        else:
            extraction.absent.add("age_over_50")
    return extraction


def _extract_age(text: str) -> int | None:
    for regex in (_AGE_RE, _AGE_RE2):
        match = regex.search(text)
        if match:
            value = int(match.group(1))
            if 0 < value <= 120:
                return value
    return None


def _extract_stiffness_minutes(text: str) -> int | None:
    if "morning stiffness" not in text and "stiff in the morning" not in text and "stiffness in the morning" not in text:
        return None
    match = _DURATION_RE.search(text)
    if not match:
        for phrase, minutes in _WORD_DURATION.items():
            if phrase in text:
                return minutes
        return None
    amount = int(match.group(1))
    unit = match.group(2)
    if unit.startswith("h"):
        return amount * 60
    return amount


def extract_lab_values(text: str) -> dict[str, float]:
    labs: dict[str, float] = {}
    for name, raw in _LAB_RE.findall(text):
        key = name.strip().lower()
        try:
            labs[key] = float(raw)
        except ValueError:  # pragma: no cover - regex guarantees numeric
            continue
    return labs


def features_from_facts(kinds: Iterable[str], labels: Iterable[str], values: Iterable[Any]) -> FeatureExtraction:
    """Build an extraction directly from structured facts (used for watchers)."""

    corpus_parts: list[str] = []
    for kind, label in zip(kinds, labels, strict=False):
        corpus_parts.append((kind or "").replace("_", " "))
        if label:
            corpus_parts.append(label)
    for value in values:
        if isinstance(value, dict):
            corpus_parts.extend(str(v) for v in value.values() if v not in (None, ""))
        elif value is not None:
            corpus_parts.append(str(value))
    return extract_features(" ".join(corpus_parts))
