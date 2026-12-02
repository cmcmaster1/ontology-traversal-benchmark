"""Canonical clinical fact vocabulary.

Two reducers write into the same patient state: the deterministic extractor and
the local generative model. They do not always agree on names — the extractor
writes ``pathology.crp`` where a model may write ``crp`` or ``C-reactive
protein``.

Provenance resolution must not break because of that. This module defines the
canonical concepts the evidence layer knows about, the aliases that map onto
them, and the vocabulary handed to the generative reducer so its output stays
close to the canonical set in the first place.
"""

from __future__ import annotations

# Namespace prefixes stripped before matching a fact kind to a concept.
NAMESPACES: tuple[str, ...] = (
    "pathology.",
    "lab.",
    "labs.",
    "result.",
    "medication.",
    "medications.",
    "drug.",
    "exam.",
    "examination.",
    "symptom.",
    "symptoms.",
    "finding.",
    "history.",
    "history_of_",
    "prior_",
)

# kind -> canonical concepts it can satisfy
ALIASES: dict[str, tuple[str, ...]] = {
    "crp": ("crp",),
    "c_reactive_protein": ("crp",),
    "c reactive protein": ("crp",),
    "esr": ("esr",),
    "erythrocyte_sedimentation_rate": ("esr",),
    "wbc": ("wbc",),
    "white_cell_count": ("wbc",),
    "white_cell": ("wbc",),
    "haemoglobin": ("haemoglobin",),
    "hemoglobin": ("haemoglobin",),
    "hb": ("haemoglobin",),
    "creatinine_kinase": ("creatinine_kinase",),
    "ck": ("creatinine_kinase",),
    "platelets": ("platelets",),
    "sodium": ("sodium",),
    "potassium": ("potassium",),
    "lactate": ("lactate",),
    "troponin": ("troponin",),
    # A model may not distinguish cough subtypes; accept either for either.
    "cough": ("dry_cough", "productive_cough"),
    "productive_cough": ("productive_cough", "cough"),
    "dry_cough": ("dry_cough", "cough"),
    # Common medication naming variants.
    "methotrexate": ("methotrexate",),
    "mtx": ("methotrexate",),
    "prednisolone": ("prednisolone",),
    "prednisone": ("prednisolone",),
    "steroid": ("corticosteroid",),
    "corticosteroid": ("corticosteroid",),
    # Swelling / synovitis naming.
    "joint_swelling": ("joint_swelling",),
    "synovitis": ("synovitis", "joint_swelling"),
    "joint_swelling_exam": ("joint_swelling",),
    "swelling": ("joint_swelling",),
    # Weakness naming.
    "muscle_weakness": ("muscle_weakness", "objective_weakness"),
    "objective_weakness": ("objective_weakness", "muscle_weakness"),
    "proximal_weakness_exam": ("objective_weakness",),
    # Inflammatory markers umbrella.
    "raised_inflammatory_markers": ("raised_inflammatory_markers",),
    "elevated_inflammatory_markers": ("raised_inflammatory_markers",),
    "inflammatory_markers": ("raised_inflammatory_markers",),
}

# Canonical fact kinds the generative reducer should prefer, grouped for review.
CANONICAL_KINDS_BY_SECTION: dict[str, tuple[str, ...]] = {
    "symptoms": (
        "morning_stiffness",
        "shoulder_girdle_pain",
        "hip_girdle_pain",
        "hand_joint_pain",
        "knee_pain",
        "joint_swelling",
        "back_pain",
        "neck_pain",
        "muscle_pain",
        "muscle_weakness",
        "night_pain",
        "headache",
        "scalp_tenderness",
        "jaw_claudication",
        "visual_disturbance",
        "fever",
        "weight_loss",
        "night_sweats",
        "fatigue",
        "productive_cough",
        "dry_cough",
        "dysuria",
        "chest_pain",
        "breathlessness",
        "palpitations",
        "numbness",
        "saddle_numbness",
        "bladder_dysfunction",
        "bowel_dysfunction",
        "focal_weakness",
        "rash",
        "lip_swelling",
        "systemically_well",
    ),
    "examination": (
        "synovitis",
        "joint_swelling_exam",
        "temporal_artery_abnormal",
        "proximal_weakness_exam",
        "systemically_well_exam",
        "mechanical_pattern",
    ),
    "pathology": (
        "pathology.crp",
        "pathology.esr",
        "pathology.wbc",
        "pathology.haemoglobin",
        "pathology.platelets",
        "pathology.sodium",
        "pathology.potassium",
        "pathology.lactate",
        "pathology.troponin",
        "pathology.creatinine_kinase",
        "raised_inflammatory_markers",
    ),
    "medications": ("medication.<name>",),
    "allergies": ("allergy.<substance>",),
    "relevant_history": (
        "history_of_dvt",
        "history_of_malignancy",
        "history_of_tb",
        "history_of_smoking",
        "recent_infection",
    ),
    "current_assessment": ("diagnosis_consideration", "presenting_problem"),
    "unresolved_questions": ("question.<topic>",),
    "imaging": ("imaging.<modality>",),
}


def normalise_kind(kind: str) -> str:
    value = kind.strip().lower().replace(" ", "_").replace("-", "_")
    changed = True
    while changed:
        changed = False
        for prefix in NAMESPACES:
            if value.startswith(prefix):
                value = value[len(prefix) :]
                changed = True
    return value


def concepts_for(kind: str) -> set[str]:
    """Every canonical concept a fact kind could satisfy."""

    value = kind.strip().lower()
    concepts: set[str] = set()

    for candidate in (value, normalise_kind(value), value.replace(" ", "_"), value.replace(" ", "")):
        if candidate in ALIASES:
            concepts.update(ALIASES[candidate])
        concepts.add(normalise_kind(candidate))

    if value in ALIASES:
        concepts.update(ALIASES[value])
    concepts.discard("")
    return concepts


def kinds_match(left: str, right: str) -> bool:
    return bool(concepts_for(left) & concepts_for(right))


def canonical_vocabulary_lines() -> list[str]:
    lines: list[str] = []
    for section, kinds in CANONICAL_KINDS_BY_SECTION.items():
        lines.append(f"  {section}: " + ", ".join(kinds))
    return lines
