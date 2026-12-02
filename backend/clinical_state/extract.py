"""Deterministic transcript -> state operations.

Used in three places:

* the offline (no-Qwen) state reducer,
* the replay/debug reconstruction path required for reproducibility, and
* a safety net: if a generative reducer returns nothing usable, this still
  produces a defensible state rather than an empty one.

It only ever emits ``present`` or ``absent`` (the latter solely from an explicit
negation). Omission produces no operation at all, which is how
``not mentioned != negative`` is enforced in code.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.clinical_state.features import extract_lab_values, is_negated
from backend.clinical_state.models import FactSection, SourceType, StateOperation

_LAB_UNITS: dict[str, str] = {
    "crp": "mg/L",
    "esr": "mm/hr",
    "creatinine kinase": "U/L",
    "ck": "U/L",
    "haemoglobin": "g/L",
    "hemoglobin": "g/L",
    "hb": "g/L",
    "platelets": "x10^9/L",
    "sodium": "mmol/L",
    "potassium": "mmol/L",
    "lactate": "mmol/L",
    "troponin": "ng/L",
    "wbc": "x10^9/L",
    "white cell count": "x10^9/L",
    "alt": "U/L",
    "ast": "U/L",
    "tsh": "mIU/L",
    "glucose": "mmol/L",
    "hba1c": "%",
    "ferritin": "ug/L",
}

_RAISED_IF_ABOVE: dict[str, float] = {
    "crp": 5.0,
    "esr": 20.0,
    "creatinine kinase": 250.0,
    "ck": 250.0,
    "wbc": 11.0,
    "white cell count": 11.0,
    "lactate": 2.0,
}

# Common medication names. Presence is enough for a medication_list fact.
_MEDICATIONS: tuple[str, ...] = (
    "prednisolone", "prednisone", "methylprednisolone", "methotrexate", "hydroxychloroquine",
    "sulfasalazine", "leflunomide", "azathioprine", "mycophenolate", "tocilizumab",
    "adalimumab", "etanercept", "infliximab", "certolizumab", "golimumab", "secukinumab",
    "ustekinumab", "rituximab", "cyclophosphamide", "tofacitinib", "baricitinib",
    "upadacitinib", "filgotinib", "abatacept", "anakinra", "colchicine", "allopurinol",
    "febuxostat", "naproxen", "ibuprofen", "diclofenac", "celecoxib", "paracetamol",
    "acetaminophen", "codeine", "tramadol", "atorvastatin", "simvastatin", "rosuvastatin",
    "omeprazole", "pantoprazole", "ramipril", "amlodipine", "metformin", "warfarin",
    "apixaban", "rivaroxaban", "aspirin", "clopidogrel", "levothyroxine", "salbutamol",
)

_DOSE_RE = re.compile(r"(\d{1,4}(?:\.\d+)?)\s*(mg|microgram|mcg|g|ml)\b", re.IGNORECASE)
_FREQ_RE = re.compile(r"\b(once daily|twice daily|three times daily|daily|bd|tds|qds|nocte|weekly|once weekly|prn)\b", re.IGNORECASE)


@dataclass(frozen=True)
class FactPattern:
    kind: str
    section: FactSection
    patterns: tuple[str, ...]
    source_type: SourceType = "patient_report"
    value: Any = None
    value_from: Callable[[str], Any] | None = None
    temporality: str | None = None
    negatable: bool = True


def _minutes_from(text: str) -> dict[str, Any] | None:
    match = re.search(r"(\d{1,3})\s*(minutes?|mins?)", text)
    if match:
        return {"minutes": int(match.group(1))}
    match = re.search(r"(\d{1,2})\s*(hours?|hrs?)", text)
    if match:
        return {"hours": int(match.group(1))}
    if "an hour" in text or "one hour" in text:
        return {"minutes": 60}
    if "half an hour" in text:
        return {"minutes": 30}
    if "two hours" in text:
        return {"hours": 2}
    return None


FACT_PATTERNS: tuple[FactPattern, ...] = (
    # -- presenting problem -------------------------------------------------
    FactPattern(
        kind="presenting_problem",
        section=FactSection.current_assessment,
        patterns=("presenting problem", "main problem", "presenting with", "came in with", "referred with"),
        source_type="clinician_statement",
        negatable=False,
    ),
    # -- musculoskeletal symptoms ------------------------------------------
    FactPattern("morning_stiffness", FactSection.symptoms, ("morning stiffness", "stiff in the morning", "stiffness in the morning"), value_from=_minutes_from),
    FactPattern("shoulder_girdle_pain", FactSection.symptoms, ("shoulder pain", "shoulders are painful", "both shoulders", "shoulder girdle", "pain in both shoulders")),
    FactPattern("hip_girdle_pain", FactSection.symptoms, ("hip pain", "both hips", "hip girdle", "pain in both hips")),
    FactPattern("hand_joint_pain", FactSection.symptoms, ("hand pain", "hands are painful", "hands have been painful", "pain in my hands", "pain in the hands", "painful hands", "wrist pain", "wrists are painful", "pain in my wrists", "small joints", "knuckle pain", "finger pain")),
    FactPattern("knee_pain", FactSection.symptoms, ("knee pain", "knees are painful")),
    FactPattern("joint_swelling", FactSection.symptoms, ("joint swelling", "swollen joint", "swollen joints", "swelling in the joints", "swollen hands", "swollen wrists", "swollen wrist", "hands are swollen", "wrists are swollen", "swelling in my hands", "swelling in the hands", "fingers are swollen")),
    FactPattern("back_pain", FactSection.symptoms, ("back pain", "lower back", "spinal pain", "back is painful")),
    FactPattern("neck_pain", FactSection.symptoms, ("neck pain", "cervical pain")),
    FactPattern("muscle_pain", FactSection.symptoms, ("muscle pain", "myalgia", "aching muscles", "aching in the muscles", "muscles ache")),
    FactPattern("muscle_weakness", FactSection.symptoms, ("weakness", "cannot lift", "unable to lift", "difficulty lifting", "difficulty rising from a chair", "cannot get out of a chair", "reduced power")),
    FactPattern("better_with_activity", FactSection.symptoms, ("better with activity", "better with rest", "better when i rest", "eases with rest", "eases quickly", "easier once i move", "loosens up", "improves with movement", "better after moving")),
    FactPattern("worse_with_activity", FactSection.symptoms, ("worse with activity", "worse on walking", "worse with exercise", "aggravated by movement", "worse with use", "worse when i walk")),
    FactPattern("mechanical_pattern", FactSection.symptoms, ("mechanical", "wear and tear", "osteoarthritis", "degenerative", "crepitus", "grinding")),
    FactPattern("chronic_course_fact", FactSection.symptoms, ("for months", "for years", "longstanding", "chronic", "for six months", "for 6 months")),
    FactPattern("subacute_onset_fact", FactSection.symptoms, ("for two weeks", "for 2 weeks", "for three weeks", "over the last few weeks", "for several weeks", "for a month")),
    FactPattern("acute_onset_fact", FactSection.symptoms, ("since yesterday", "since this morning", "sudden onset", "came on suddenly", "started suddenly")),
    FactPattern("recent_infection", FactSection.relevant_history, ("recent chest infection", "recent urine infection", "recent uti", "recent dental work", "recent procedure", "recent infection"), source_type="prior_record"),
    FactPattern("night_pain", FactSection.symptoms, ("night pain", "wakes me at night", "wakes her at night", "wakes him at night", "wakes them at night")),
    FactPattern("early_morning_waking", FactSection.symptoms, ("early morning waking",)),
    # -- GCA / cranial ------------------------------------------------------
    FactPattern("headache", FactSection.symptoms, ("headache", "head pain", "pain in the head")),
    FactPattern("scalp_tenderness", FactSection.symptoms, ("scalp tenderness", "tender scalp", "sore scalp", "scalp is tender", "hurts to brush")),
    FactPattern("jaw_claudication", FactSection.symptoms, ("jaw claudication", "jaw pain when chewing", "jaw aches", "pain in the jaw when eating", "tired jaw")),
    FactPattern("visual_disturbance", FactSection.symptoms, ("blurred vision", "blurring of vision", "visual blurring", "vision loss", "loss of vision", "double vision", "diplopia", "visual disturbance", "amaurosis", "sight loss", "greying of vision")),
    # -- systemic -----------------------------------------------------------
    FactPattern("fever", FactSection.symptoms, ("fever", "febrile", "high temperature", "temperature of", "rigors")),
    FactPattern("weight_loss", FactSection.symptoms, ("weight loss", "lost weight", "losing weight")),
    FactPattern("night_sweats", FactSection.symptoms, ("night sweats", "drenching sweats")),
    FactPattern("systemic_features_present", FactSection.symptoms, ("fevers and sweats", "generally unwell", "malaise")),
    FactPattern("systemically_well", FactSection.symptoms, ("systemically well", "otherwise well", "feels well", "no systemic features", "no constitutional"), negatable=False),
    FactPattern("fatigue", FactSection.symptoms, ("fatigue", "tired all the time", "exhausted", "lethargy")),
    # -- infection ----------------------------------------------------------
    FactPattern("productive_cough", FactSection.symptoms, ("productive cough", "sputum", "phlegm", "coughing up")),
    FactPattern("dry_cough", FactSection.symptoms, ("dry cough", "cough")),
    FactPattern("dysuria", FactSection.symptoms, ("dysuria", "burning when passing urine", "burning on urination", "urinary frequency", "urinary urgency", "stinging when passing urine")),
    FactPattern("sore_throat", FactSection.symptoms, ("sore throat",)),
    # -- cardiopulmonary ----------------------------------------------------
    FactPattern("chest_pain", FactSection.symptoms, ("chest pain", "central chest", "crushing chest")),
    FactPattern("breathlessness", FactSection.symptoms, ("breathless", "shortness of breath", "dyspnoea", "dyspnea")),
    FactPattern("palpitations", FactSection.symptoms, ("palpitations", "irregular heartbeat", "racing heart")),
    FactPattern("coughing_blood", FactSection.symptoms, ("haemoptysis", "hemoptysis", "coughing up blood")),
    # -- neurological -------------------------------------------------------
    FactPattern("numbness", FactSection.symptoms, ("numbness", "tingling", "pins and needles", "sensory loss")),
    FactPattern("saddle_numbness", FactSection.symptoms, ("saddle numbness", "saddle anaesthesia", "saddle sensory", "numbness in the saddle")),
    FactPattern("bladder_dysfunction", FactSection.symptoms, ("cannot pass urine", "urinary retention", "incontinence", "bladder dysfunction")),
    FactPattern("bowel_dysfunction", FactSection.symptoms, ("bowel incontinence", "loss of bowel control", "bowel dysfunction")),
    FactPattern("focal_weakness", FactSection.symptoms, ("facial droop", "one-sided weakness", "weakness on one side", "slurred speech", "hemiparesis", "sudden weakness")),
    # -- skin ---------------------------------------------------------------
    FactPattern("rash", FactSection.symptoms, ("rash", "urticaria", "hives", "skin eruption")),
    FactPattern("lip_swelling", FactSection.symptoms, ("swollen lips", "swelling of lips", "swollen tongue", "throat swelling", "angioedema")),
    # -- psychiatric --------------------------------------------------------
    FactPattern("low_mood", FactSection.symptoms, ("low mood", "depressed", "depression", "anhedonia")),
    # -- examination --------------------------------------------------------
    FactPattern("synovitis", FactSection.examination, ("synovitis", "synovial thickening", "boggy swelling"), source_type="clinical_exam", negatable=False),
    FactPattern("joint_swelling_exam", FactSection.examination, ("swelling of the", "swollen on examination"), source_type="clinical_exam"),
    FactPattern("temporal_artery_abnormal", FactSection.examination, ("temporal artery is tender", "temporal artery is thickened", "tender temporal artery", "thickened temporal artery", "reduced temporal pulse"), source_type="clinical_exam"),
    FactPattern("proximal_weakness_exam", FactSection.examination, ("power is reduced proximally", "proximal weakness on examination", "reduced power in the shoulders", "reduced power in the hips"), source_type="clinical_exam"),
    FactPattern("systemically_well_exam", FactSection.examination, ("systemically well", "no systemic features", "systemically stable"), source_type="clinical_exam", negatable=False),
    # -- history ------------------------------------------------------------
    FactPattern("history_of_dvt", FactSection.relevant_history, ("deep vein thrombosis", "dvt", "pulmonary embolism"), source_type="prior_record"),
    FactPattern("history_of_malignancy", FactSection.relevant_history, ("history of cancer", "history of malignancy", "history of breast cancer", "history of lymphoma", "previous malignancy"), source_type="prior_record"),
    FactPattern("history_of_tb", FactSection.relevant_history, ("tuberculosis", "latent tb"), source_type="prior_record"),
    FactPattern("history_of_smoking", FactSection.relevant_history, ("smoker", "smoking history", "ex-smoker"), source_type="prior_record"),
    # -- diagnoses raised during the consultation ---------------------------
    FactPattern("diagnosis_consideration", FactSection.current_assessment, ("probable ", "impression is", "working diagnosis"), source_type="clinician_statement"),
)


_PHRASE_CACHE: dict[str, re.Pattern[str]] = {}


def _find_phrase(text: str, phrase: str) -> int:
    """Word-boundary search, so 'myalgia' does not match inside 'polymyalgia'."""

    compiled = _PHRASE_CACHE.get(phrase)
    if compiled is None:
        body = re.escape(phrase).replace(r"\ ", r"\s+")
        compiled = re.compile(r"\b" + body + r"(?:s|es)?\b")
        _PHRASE_CACHE[phrase] = compiled
    match = compiled.search(text)
    return match.start() if match else -1


def _lab_operations(text: str, segment_id: str, source_type: SourceType) -> list[StateOperation]:
    operations: list[StateOperation] = []
    raised_markers: list[str] = []
    for name, value in extract_lab_values(text).items():
        canonical = name.strip().lower()
        unit = _LAB_UNITS.get(canonical)
        raised_threshold = _RAISED_IF_ABOVE.get(canonical)
        flag = "raised" if raised_threshold is not None and value > raised_threshold else "reported"
        if flag == "raised" and canonical in {"crp", "esr"}:
            raised_markers.append(f"{canonical.upper()} {value:g}{' ' + unit if unit else ''}")
        operations.append(
            StateOperation(
                op="ADD",
                section=FactSection.pathology,
                kind=f"pathology.{canonical.replace(' ', '_')}",
                label=f"{canonical.upper()} {value:g}{' ' + unit if unit else ''}".strip(),
                value={"numeric": value, "flag": flag},
                unit=unit,
                status="present",
                source_type=source_type,
                source_ids=[segment_id],
                origin="objective",
                reason=f"extracted {canonical} from transcript",
            )
        )
    if raised_markers:
        operations.append(
            StateOperation(
                op="ADD",
                section=FactSection.pathology,
                kind="raised_inflammatory_markers",
                label="raised inflammatory markers (" + ", ".join(raised_markers) + ")",
                value={"markers": raised_markers},
                status="present",
                source_type=source_type,
                source_ids=[segment_id],
                origin="objective",
                reason="derived from raised CRP/ESR in transcript",
            )
        )
    return operations


def _medication_operations(text: str, segment_id: str, source_type: SourceType) -> list[StateOperation]:
    lowered = text.lower()
    operations: list[StateOperation] = []
    for drug in _MEDICATIONS:
        index = lowered.find(drug)
        if index == -1:
            continue
        if is_negated(lowered, index):
            operations.append(
                StateOperation(
                    op="ADD",
                    section=FactSection.medications,
                    kind=f"medication.{drug}",
                    label=drug.capitalize(),
                    value={"name": drug, "status": "not taking"},
                    status="absent",
                    source_type=source_type,
                    source_ids=[segment_id],
                    reason="explicitly not taking",
                )
            )
            continue
        window = text[max(0, index - 30) : index + 70]
        dose_match = _DOSE_RE.search(window)
        freq_match = _FREQ_RE.search(window)
        value: dict[str, Any] = {"name": drug}
        if dose_match:
            value["dose"] = f"{dose_match.group(1)}{dose_match.group(2).lower()}"
        if freq_match:
            value["frequency"] = freq_match.group(1).lower()
        operations.append(
            StateOperation(
                op="ADD",
                section=FactSection.medications,
                kind=f"medication.{drug}",
                label=drug.capitalize(),
                value=value,
                status="present",
                source_type=source_type,
                source_ids=[segment_id],
                origin="statement",
                reason="medication mentioned",
            )
        )
    return operations


def _allergy_operations(text: str, segment_id: str) -> list[StateOperation]:
    match = re.search(r"allerg(?:y|ic|ies)\s+to\s+([a-z0-9 ,\-]{2,40})", text.lower())
    if not match:
        return []
    substance = match.group(1).strip().rstrip(".")
    return [
        StateOperation(
            op="ADD",
            section=FactSection.allergies,
            kind=f"allergy.{substance.replace(' ', '_')}",
            label=f"Allergy to {substance}",
            value={"substance": substance},
            status="present",
            source_type="patient_report",
            source_ids=[segment_id],
            origin="statement",
            reason="allergy statement",
        )
    ]


def _negated_operations(text: str, segment_id: str) -> list[StateOperation]:
    """Explicit negatives become ``absent`` facts. This is the only source of absent."""

    lowered = text.lower()
    operations: list[StateOperation] = []
    candidates = (
        ("joint_swelling", FactSection.examination, ("swelling", "synovitis"), "clinical_exam"),
        ("fever", FactSection.symptoms, ("fever", "temperature"), "patient_report"),
        ("weight_loss", FactSection.symptoms, ("weight loss",), "patient_report"),
        ("night_sweats", FactSection.symptoms, ("night sweats",), "patient_report"),
        ("systemic_features", FactSection.symptoms, ("systemic features", "constitutional"), "patient_report"),
        ("morning_stiffness", FactSection.symptoms, ("morning stiffness",), "patient_report"),
        ("neurological_symptoms", FactSection.symptoms, ("neurological symptoms", "focal deficit", "numbness"), "patient_report"),
        ("chest_pain", FactSection.symptoms, ("chest pain",), "patient_report"),
        ("breathlessness", FactSection.symptoms, ("breathlessness", "shortness of breath"), "patient_report"),
        ("weakness", FactSection.symptoms, ("weakness",), "patient_report"),
    )
    cues = ("no ", "denies ", "denied ", "without ", "negative for ", "no evidence of ")
    for kind, section, keywords, source_type in candidates:
        for keyword in keywords:
            for cue in cues:
                phrase = f"{cue}{keyword}"
                index = lowered.find(phrase)
                if index == -1:
                    continue
                operations.append(
                    StateOperation(
                        op="ADD",
                        section=section,
                        kind=kind,
                        label=kind.replace("_", " "),
                        status="absent",
                        source_type=source_type,  # type: ignore[arg-type]
                        source_ids=[segment_id],
                        origin="objective" if source_type == "clinical_exam" else "statement",
                        reason=f"explicitly stated as absent: '{phrase}'",
                    )
                )
                break
    return operations


QUESTION_STARTS = (
    "any ",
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
    "what ",
    "which ",
    "who ",
    "why ",
    "can you",
    "could you",
    "would you",
    "tell me",
    "let me",
)


def is_interrogative(text: str) -> bool:
    """A question is not evidence that a feature is present.

    Clinicians ask "any weight loss?" precisely because it may not be there, so
    question-shaped segments must not create positive facts.
    """

    stripped = text.strip().lower()
    if stripped.endswith("?"):
        return True
    return any(stripped.startswith(prefix) for prefix in QUESTION_STARTS)


def extract_operations(
    text: str,
    segment_id: str,
    *,
    source_type: SourceType = "patient_report",
    include_labs: bool = True,
    include_medications: bool = True,
) -> list[StateOperation]:
    """Deterministically extract operations from one transcript segment."""

    if not text or not text.strip():
        return []

    lowered = re.sub(r"\s+", " ", text.lower())
    operations: list[StateOperation] = []

    if is_interrogative(text):
        # Only explicit negatives can be learned from a question.
        return _negated_operations(text, segment_id)

    for pattern in FACT_PATTERNS:
        for needle in pattern.patterns:
            index = _find_phrase(lowered, needle)
            if index == -1:
                continue
            negated = pattern.negatable and is_negated(lowered, index)
            value = pattern.value
            if pattern.value_from is not None:
                value = pattern.value_from(lowered) or pattern.value
            if pattern.kind == "presenting_problem":
                value = _sentence_containing(text, index)
            operations.append(
                StateOperation(
                    op="ADD",
                    section=pattern.section,
                    kind=pattern.kind,
                    label=pattern.kind.replace("_", " "),
                    value=None if negated else value,
                    status="absent" if negated else "present",
                    temporality=pattern.temporality,
                    source_type=pattern.source_type,
                    source_ids=[segment_id],
                    origin="objective" if pattern.source_type in {"clinical_exam", "pathology", "imaging"} else "statement",
                    reason=f"matched '{needle}'",
                )
            )
            break

    operations.extend(_negated_operations(text, segment_id))
    if include_labs:
        operations.extend(_lab_operations(text, segment_id, source_type))
    if include_medications:
        operations.extend(_medication_operations(text, segment_id, source_type))
    operations.extend(_allergy_operations(text, segment_id))

    # Drop duplicate kinds arising from both pattern and negation matching.
    deduped: list[StateOperation] = []
    seen_keys: set[tuple[str, str | None]] = set()
    for operation in operations:
        key = (operation.kind or "", operation.status)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(operation)
    return deduped


def _sentence_containing(text: str, index: int) -> str:
    start = max(text.rfind(".", 0, index), text.rfind("?", 0, index), text.rfind("!", 0, index)) + 1
    end_candidates = [position for position in (text.find(".", index), text.find("?", index), text.find("!", index)) if position != -1]
    end = min(end_candidates) + 1 if end_candidates else len(text)
    return text[start:end].strip()
