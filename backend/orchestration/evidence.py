"""Map ontology feature keys back to concrete state for provenance.

The UI must be able to answer "why did the system say that?". Every surfaced
candidate or discriminator therefore resolves its feature keys to the fact ids
and transcript segment ids that support it.
"""

from __future__ import annotations

from backend.clinical_state.models import FactSection, PatientState
from backend.clinical_state.vocabulary import canonical_vocabulary_lines, kinds_match

# feature key -> fact kinds that evidence it
FEATURE_TO_FACT_KINDS: dict[str, tuple[str, ...]] = {
    "age_over_50": (),
    "acute_onset": ("acute_onset_fact",),
    "subacute_onset": ("subacute_onset_fact",),
    "chronic_course": ("chronic_course_fact",),
    "morning_stiffness": ("morning_stiffness",),
    "morning_stiffness_brief": ("morning_stiffness",),
    "morning_stiffness_prolonged": ("morning_stiffness",),
    "morning_stiffness_minutes": ("morning_stiffness",),
    "better_with_activity": ("better_with_activity",),
    "worse_with_activity": ("worse_with_activity",),
    "night_pain": ("night_pain",),
    "systemic_features": ("fever", "weight_loss", "night_sweats", "fatigue", "systemic_features_present"),
    "no_systemic_features": ("systemically_well", "systemically_well_exam"),
    "immunosuppressed": ("__medications__",),
    "statin": ("__medications__",),
    "nsaid_or_analgesia": ("__medications__",),
    "anticoagulant": ("__medications__",),
    "jak_inhibitor_current": ("__medications__",),
    "bilateral_girdle_pain": ("shoulder_girdle_pain", "hip_girdle_pain"),
    "shoulder_hip_girdle": ("shoulder_girdle_pain", "hip_girdle_pain", "knee_pain"),
    "polymyalgic_symptoms": ("shoulder_girdle_pain", "hip_girdle_pain", "morning_stiffness"),
    "proximal_muscle_symptoms": ("muscle_weakness", "proximal_weakness_exam"),
    "hand_small_joint": ("hand_joint_pain", "joint_swelling"),
    "peripheral_synovitis": ("synovitis", "joint_swelling", "joint_swelling_exam"),
    "polyarticular": ("joint_swelling", "hand_joint_pain", "knee_pain"),
    "monoarticular": ("joint_swelling", "joint_swelling_exam"),
    "large_joint_involvement": ("knee_pain", "shoulder_girdle_pain", "hip_girdle_pain"),
    "axial_spine": ("back_pain", "neck_pain"),
    "enthesitis_dactylitis": ("joint_swelling",),
    "periarticular": ("joint_swelling",),
    "mechanical_features": ("mechanical_pattern",),
    "raised_inflammatory_markers": ("raised_inflammatory_markers", "pathology.crp", "pathology.esr"),
    "objective_weakness": ("muscle_weakness", "proximal_weakness_exam"),
    "pain_limited_movement": ("muscle_pain", "joint_swelling"),
    "pain_limited_not_true_weakness": ("muscle_pain",),
    "muscle_tenderness": ("muscle_pain",),
    "muscle_atrophy": ("muscle_weakness",),
    "peripheral_neuropathy": ("numbness",),
    "focal_neurological": ("focal_weakness",),
    "saddle_anaesthesia": ("saddle_numbness",),
    "bladder_bowel_dysfunction": ("bladder_dysfunction", "bowel_dysfunction"),
    "bilateral_leg_weakness": ("muscle_weakness",),
    "new_headache": ("headache",),
    "scalp_tenderness": ("scalp_tenderness",),
    "jaw_claudication": ("jaw_claudication",),
    "visual_disturbance": ("visual_disturbance",),
    "temporal_artery_abnormal": ("temporal_artery_abnormal",),
    "fever": ("fever",),
    "productive_cough": ("productive_cough", "dry_cough"),
    "dysuria": ("dysuria",),
    "recent_infection": ("recent_infection",),
    "septic_arthritis_features": ("joint_swelling", "joint_swelling_exam"),
    "sepsis_features": ("fever", "pathology.lactate"),
    "tachycardia": ("pathology.tachycardia",),
    "immediate_instability": ("focal_weakness",),
    "chest_pain": ("chest_pain",),
    "breathlessness": ("breathlessness",),
    "haemoptysis": ("coughing_blood",),
    "palpitations": ("palpitations",),
    "drug_rash": ("rash",),
    "angioedema": ("lip_swelling",),
    "anaphylaxis": ("lip_swelling", "rash"),
    "sjs_ten": ("rash",),
    "critical_pathology": ("__critical_pathology__",),
    "vte_history": ("history_of_dvt",),
    "malignancy_history": ("history_of_malignancy",),
    "tb_history": ("history_of_tb",),
    "hepatitis_history": (),
    "immunosuppression_history": (),
}


def _citation(kind: str, fact_id: str) -> str:
    return f"fact:{fact_id}"


# Critical-range labs worth surfacing when flagged raised.
CRITICAL_LAB_CONCEPTS = {"lactate", "troponin", "sodium", "potassium", "haemoglobin", "platelets"}


def citations_for_kinds(state: PatientState, kinds: tuple[str, ...]) -> list[str]:
    """Resolve requested kinds to facts, tolerating cross-reducer naming.

    The deterministic extractor and the generative reducer may name the same
    concept differently, so matching is done on canonical concepts rather than
    exact kind strings. This keeps provenance intact regardless of which reducer
    wrote the fact.
    """

    citations: list[str] = []
    for kind in kinds:
        if kind == "__medications__":
            for fact in state.medications:
                if fact.status == "present":
                    citations.append(_citation(fact.kind, fact.id))
            continue
        if kind == "__critical_pathology__":
            for fact in state.pathology:
                value = fact.value if isinstance(fact.value, dict) else {}
                if value.get("flag") != "raised":
                    continue
                if any(kinds_match(fact.kind, concept) for concept in CRITICAL_LAB_CONCEPTS):
                    citations.append(_citation(fact.kind, fact.id))
            continue
        for fact in state.all_facts():
            if kinds_match(fact.kind, kind):
                citations.append(_citation(fact.kind, fact.id))
    return list(dict.fromkeys(citations))


def citations_for_feature(state: PatientState, feature_key: str) -> list[str]:
    return citations_for_kinds(state, FEATURE_TO_FACT_KINDS.get(feature_key, ()))


def citations_for_segments(state: PatientState, feature_key: str) -> list[str]:
    kinds = FEATURE_TO_FACT_KINDS.get(feature_key, ())
    fact_ids = {citation.split(":", 1)[1] for citation in citations_for_kinds(state, kinds)}
    segments: list[str] = []
    for fact in state.all_facts():
        if fact.id in fact_ids:
            segments.extend(fact.source_ids)
    return list(dict.fromkeys(segments))


def feature_status(state: PatientState, feature_key: str) -> str:
    """Deterministic status used only as a fallback when Jev has not been asked."""

    kinds = FEATURE_TO_FACT_KINDS.get(feature_key, ())
    if not kinds:
        if feature_key == "age_over_50":
            age = state.demographics.age
            if age is None:
                return "unknown"
            return "present" if age >= 50 else "absent"
        return "unknown"
    present = False
    absent = False
    for kind in kinds:
        if kind == "__medications__":
            if any(fact.status == "present" for fact in state.medications):
                present = True
            continue
        for fact in state.all_facts():
            if not kinds_match(fact.kind, kind):
                continue
            if fact.status == "present":
                present = True
            elif fact.status == "absent":
                absent = True
    if present:
        return "present"
    if absent:
        return "absent"
    return "unknown"


def feature_evidence_text(state: PatientState, feature_key: str) -> str | None:
    kinds = FEATURE_TO_FACT_KINDS.get(feature_key, ())
    for kind in kinds:
        if kind.startswith("__"):
            continue
        for fact in state.all_facts():
            if kinds_match(fact.kind, kind):
                return f"{fact.label or fact.kind}: {fact.display_value()}"
    return None


def all_citation_ids(state: PatientState) -> list[str]:
    facts = [f"fact:{fact.id}" for fact in state.all_facts()]
    segments = [segment.id for segment in state.recent_transcript]
    return facts + segments


def state_evidence_index(state: PatientState) -> dict[str, list[str]]:
    """feature key -> citation list, for every feature the ontology references."""

    return {
        feature_key: citations_for_feature(state, feature_key)
        for feature_key in FEATURE_TO_FACT_KINDS
    }


def sections_summary(state: PatientState) -> dict[str, int]:
    return {section.value: len(state.section_list(section)) for section in FactSection}


def vocabulary_for_reducer() -> list[str]:
    """The canonical kind vocabulary handed to the generative state reducer."""

    return canonical_vocabulary_lines()
