"""Generate varied synthetic clinical states from the ontology.

Training a local scorer needs orders of magnitude more labelled decisions than four
hand-written consultations can provide. This generates randomised states grounded in
the pinned ontology — a target condition with a random subset of its supporting
features, a variable amount of contrary evidence, distractors from other conditions,
and randomised demographics — which are then labelled by whichever decision engine is
configured.

The output is explicitly synthetic and is labelled as such. It is a way to scale a
distillation set, not a substitute for real de-identified data.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from backend.clinical_state.features import FEATURE_BY_KEY
from backend.ontology import OntologyRegistry
from backend.ontology.models import DiseaseNode

# Features whose value is naturally numeric and worth rendering as such.
NUMERIC_FEATURES: dict[str, tuple[str, Any]] = {
    "morning_stiffness_minutes": ("minutes", None),
}

# A short clinical phrase per feature, used as the fact label so the rendered context
# reads like a consultation note rather than a keyword list.
FEATURE_PHRASES: dict[str, str] = {
    "morning_stiffness": "morning stiffness",
    "morning_stiffness_prolonged": "morning stiffness lasting over an hour",
    "morning_stiffness_brief": "brief morning stiffness",
    "bilateral_girdle_pain": "bilateral shoulder and hip girdle pain",
    "shoulder_hip_girdle": "shoulder and hip girdle involvement",
    "polymyalgic_symptoms": "girdle pain with morning stiffness",
    "proximal_muscle_symptoms": "difficulty lifting arms and rising from a chair",
    "hand_small_joint": "pain and swelling of the hands and wrists",
    "peripheral_synovitis": "objective synovitis of the small joints",
    "polyarticular": "several joints involved",
    "monoarticular": "a single joint involved",
    "large_joint_involvement": "knee and ankle involvement",
    "axial_spine": "inflammatory back and neck pain",
    "enthesitis_dactylitis": "heel pain and a swollen digit",
    "periarticular": "periarticular tenderness",
    "raised_inflammatory_markers": "raised CRP and ESR",
    "objective_weakness": "objectively reduced proximal power",
    "pain_limited_movement": "movement limited by pain",
    "pain_limited_not_true_weakness": "difficulty explained by pain rather than weakness",
    "muscle_tenderness": "diffuse muscle tenderness",
    "muscle_atrophy": "visible muscle wasting",
    "peripheral_neuropathy": "symmetrical distal numbness",
    "focal_neurological": "focal neurological deficit",
    "saddle_anaesthesia": "saddle sensory loss",
    "bladder_bowel_dysfunction": "new bladder and bowel dysfunction",
    "bilateral_leg_weakness": "progressive bilateral leg weakness",
    "new_headache": "new headache",
    "scalp_tenderness": "scalp tenderness",
    "jaw_claudication": "jaw claudication when chewing",
    "visual_disturbance": "transient visual blurring",
    "temporal_artery_abnormal": "abnormal temporal artery on examination",
    "fever": "documented fever",
    "productive_cough": "productive cough with sputum",
    "dysuria": "dysuria and urinary frequency",
    "recent_infection": "recent infection",
    "septic_arthritis_features": "acutely hot swollen single joint",
    "sepsis_features": "hypotension and tachycardia",
    "tachycardia": "tachycardia",
    "immediate_instability": "haemodynamic instability",
    "chest_pain": "central chest pain",
    "breathlessness": "exertional breathlessness",
    "haemoptysis": "haemoptysis",
    "palpitations": "palpitations",
    "drug_rash": "widespread rash",
    "angioedema": "facial swelling",
    "anaphylaxis": "anaphylaxis",
    "sjs_ten": "skin peeling with mucosal involvement",
    "critical_pathology": "critical laboratory result",
    "vte_history": "previous pulmonary embolism",
    "malignancy_history": "treated malignancy five years ago",
    "tb_history": "latent tuberculosis",
    "mechanical_features": "mechanical pain worse with use",
    "worse_with_activity": "pain worse on walking",
    "better_with_activity": "symptoms ease with movement",
    "night_pain": "pain waking them at night",
    "systemic_features": "weight loss and night sweats",
    "no_systemic_features": "systemically well with no constitutional features",
    "acute_onset": "onset over two days",
    "subacute_onset": "onset over four weeks",
    "chronic_course": "symptoms for more than a year",
    "age_over_50": "aged over 50",
    "immunosuppressed": "taking methotrexate and prednisolone",
    "statin": "taking atorvastatin",
    "chronic_kidney_disease": "known chronic kidney disease",
    "diabetes": "type 2 diabetes",
}

PRESENTING_PROBLEMS: dict[str, str] = {
    "inflammatory_musculoskeletal": "joint and muscle pain with stiffness",
    "connective_tissue": "multisystem symptoms with arthralgia and rash",
    "vasculitic": "headache and systemic illness",
    "infectious": "fever and focal infective symptoms",
    "malignant": "constitutional symptoms and weight loss",
    "neurologic": "neurological symptoms affecting mobility",
    "endocrine_metabolic": "fatigue and muscle aching",
    "mechanical_degenerative": "chronic joint pain worse with use",
    "drug_related": "new symptoms since starting medication",
    "other": "non-specific symptoms",
}


@dataclass
class SyntheticState:
    disease_id: str
    family: str
    state: dict[str, Any]
    included: list[str] = field(default_factory=list)
    contrary: list[str] = field(default_factory=list)


def _fact(feature: str, index: int) -> dict[str, Any]:
    label = FEATURE_PHRASES.get(feature, feature.replace("_", " "))
    if feature == "morning_stiffness_minutes":
        minutes = random.choice([0, 10, 20, 30, 45, 60, 90, 120])
        return {
            "kind": "morning_stiffness",
            "label": label,
            "value": {"minutes": minutes},
            "status": "present",
            "source_type": "patient_report",
            "source_ids": [f"seg_{index:03d}"],
        }
    return {
        "kind": feature,
        "label": label,
        "value": None,
        "status": "present",
        "source_type": "patient_report",
        "source_ids": [f"seg_{index:03d}"],
    }


# Prefixes so the generated utterance reads like a consultation line rather than a
# keyword. The phrase itself is taken from the deterministic lexicon, which matters: the
# state reducer must recognise it, so the resulting state has the same shape as one built
# from a real transcript. Injecting pre-formed facts instead produced contexts whose
# surface form differed from deployment, and nothing trained on them transferred.
_UTTERANCE_PREFIX = {
    "patient_report": "Patient says ",
    "clinician_statement": "Clinician notes ",
    "clinical_exam": "On examination, ",
    "pathology": "Bloods show ",
    "imaging": "Imaging shows ",
}


# Patterns that are bare fragments make implausible utterances ("Patient says
# metacarpophalangeal"), so only clause-like patterns are used as sentences.
_FRAGMENT = re.compile(r"^(for|over|since|in|on|at|of|with|to)\b", re.IGNORECASE)


def _clause_like(patterns: tuple[str, ...], rng: random.Random | None = None) -> str | None:
    """A clause-like lexicon pattern.

    Chooses randomly among the qualifying patterns rather than always the longest, so the
    same clinical feature appears in different surface forms across states. A model that
    only ever sees one phrasing cannot learn that the others mean the same thing.
    """

    candidates = [
        pattern
        for pattern in patterns
        if len(pattern.split()) >= 3 and not _FRAGMENT.match(pattern) and not pattern.isdigit()
    ]
    if not candidates:
        return None
    if rng is not None and len(candidates) > 1:
        return candidates[rng.randrange(len(candidates))]
    return max(candidates, key=len)


def feature_utterance(feature: str, rng: random.Random) -> str:
    """A transcript-like statement that the reducer will actually recognise.

    Preference order: a clause-like lexicon pattern (so the reducer extracts the right
    canonical fact), then the curated phrase, then a humanised key. No speaker prefix —
    the transcript segment already carries the speaker, and "Patient says patient says"
    is not what a consultation looks like.
    """

    rule = FEATURE_BY_KEY.get(feature)
    phrase = _clause_like(rule.any_of, rng) if rule is not None else None
    if phrase is None:
        phrase = FEATURE_PHRASES.get(feature, feature.replace("_", " "))
    return phrase[:1].upper() + phrase[1:] + "."


def generate_state(
    ontology: OntologyRegistry,
    *,
    disease_id: str | None = None,
    rng: random.Random | None = None,
    contrary_rate: float = 0.35,
    completeness: float = 0.85,
    distractor_range: tuple[int, int] = (1, 4),
) -> SyntheticState:
    """Build one randomised state around a chosen condition."""

    rng = rng or random.Random()
    diseases = list(ontology.diseases.diseases.values())
    if not diseases:
        raise RuntimeError("the ontology is empty")
    disease: DiseaseNode = (
        ontology.diseases.disease(disease_id) if disease_id else rng.choice(diseases)
    )

    symptoms: list[dict[str, Any]] = []
    included: list[str] = []
    contrary: list[str] = []
    index = 1

    for feature in disease.supporting_features:
        if rng.random() > completeness:
            continue
        symptoms.append(_fact(feature, index))
        included.append(feature)
        index += 1

    for feature in disease.contradicting_features:
        if rng.random() < contrary_rate:
            symptoms.append(_fact(feature, index))
            contrary.append(feature)
            index += 1

    # Distractors: features belonging to a different condition, to prevent a model
    # from learning "the option whose keywords appear is always right".
    others = [item for item in diseases if item.id != disease.id]
    if others and included:
        distractor = rng.choice(others)
        pool = [feature for feature in distractor.supporting_features if feature not in included]
        for feature in rng.sample(pool, min(len(pool), rng.randint(*distractor_range))):
            symptoms.append(_fact(feature, index))
            index += 1

    age = None
    if "age_over_50" in included:
        age = rng.randint(52, 86)
    elif "age_over_50" in disease.contradicting_features:
        age = rng.randint(22, 48)
    else:
        age = rng.randint(25, 84)

    state: dict[str, Any] = {
        "patient": {
            "demographics": {"age": age, "sex": rng.choice(["female", "male"])},
            "presenting_problem": PRESENTING_PROBLEMS.get(disease.family, "non-specific symptoms"),
            "symptoms": symptoms,
            "examination": [],
            "medications": [],
            "allergies": [],
            "pathology": [],
            "imaging": [],
            "relevant_history": [],
            "current_assessment": [],
            "unresolved_questions": [],
        },
        "recent_conversation": [
            {
                "segment_id": f"seg_{index + offset:03d}",
                "speaker": rng.choice(["patient", "clinician"]),
                "text": feature_utterance(feature, rng),
            }
            for offset, feature in enumerate(included[:6])
        ],
    }
    return SyntheticState(
        disease_id=disease.id, family=disease.family, state=state, included=included, contrary=contrary
    )


def generate_states(
    ontology: OntologyRegistry,
    count: int,
    *,
    seed: int = 0,
    balance_families: bool = True,
) -> list[SyntheticState]:
    """Generate ``count`` varied states, optionally spreading them across families."""

    rng = random.Random(seed)
    diseases = list(ontology.diseases.diseases.values())
    if not diseases:
        return []

    if balance_families:
        # Round-robin across families, refilling each bucket when it empties, so the
        # set is spread evenly and can reach any requested size. Repeated conditions
        # still differ, because the feature subset and demographics are randomised.
        by_family: dict[str, list[DiseaseNode]] = {}
        for disease in diseases:
            by_family.setdefault(disease.family, []).append(disease)
        all_diseases = {key: list(bucket) for key, bucket in by_family.items()}
        keys = sorted(by_family)
        buckets = {key: list(all_diseases[key]) for key in keys}
        order: list[DiseaseNode] = []
        cursor = 0
        while len(order) < count:
            key = keys[cursor % len(keys)]
            if not buckets[key]:
                buckets[key] = list(all_diseases[key])
            order.append(buckets[key].pop(rng.randrange(len(buckets[key]))))
            cursor += 1
    else:
        order = [rng.choice(diseases) for _ in range(count)]

    return [
        generate_state(ontology, disease_id=disease.id, rng=random.Random(seed + index))
        for index, disease in enumerate(order[:count])
    ]


def feature_utterances(state: SyntheticState, rng: random.Random) -> list[str]:
    """One utterance per included feature, in the lexicon's own wording."""

    return [feature_utterance(feature, rng) for feature in state.included]


_CLINICIAN_PROMPTS = (
    "Tell me more about that.",
    "How long has that been going on?",
    "Anything else you have noticed?",
    "Does anything make it better or worse?",
    "Have you had anything like this before?",
    "Can you describe it for me?",
)


def conversation(state: SyntheticState, rng: random.Random) -> list[tuple[str, str]]:
    """Interleave clinician prompts with patient answers.

    A wall of patient statements is not what a consultation looks like, and the surface
    form of the transcript shapes the state the reducer builds from it.
    """

    turns: list[tuple[str, str]] = [("clinician", "What has been troubling you?")]
    for feature in state.included:
        turns.append(("patient", feature_utterance(feature, rng)))
        if rng.random() < 0.5:
            turns.append(("clinician", rng.choice(_CLINICIAN_PROMPTS)))
    for feature in state.contrary:
        turns.append(("patient", feature_utterance(feature, rng)))
    return turns


def to_questions(states: list[SyntheticState], *, target_disease: bool = True) -> list[dict[str, str]]:
    """Questions to ask about each generated state.

    ``target_disease`` includes a question that names the condition explicitly, which
    produces a discriminating labelled example rather than another open-ended one.
    """

    questions = ["What are the top differentials?"]
    if target_disease:
        questions.append("What should I investigate next?")
    return [{"request": question} for question in questions]
