"""Score a generated note against the clinician's note and the recorded state.

Three questions matter when a note is written by a model and a clinician writes their own
for the same encounter:

* did the note **miss** anything the clinician documented? (omission)
* did it **claim** anything the clinician did not? (addition)
* did it **claim** anything the state does not support? (unsupported, the hallucination
  proxy that matters most clinically)

The measurement is deliberately deterministic. It matches canonical clinical concepts from
the project's own vocabulary rather than issuing another model call, so a score can be
reproduced exactly and argued about. Negation is handled, because "no fever" and "fever"
are opposite findings and a metric that cannot tell them apart is worse than none.

It is not a substitute for clinician review: it measures concept coverage, not whether the
note reads well or reasons correctly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from backend.clinical_state.vocabulary import ALIASES, CANONICAL_KINDS_BY_SECTION, concepts_for

# Cues that flip a finding to absent. Kept to phrases that are unambiguous in a note;
# a bare "not" is deliberately excluded because "not improving" is not an absence.
NEGATION_CUES: tuple[str, ...] = (
    "no ",
    "no evidence of",
    "denies",
    "denied",
    "without",
    "absent",
    "negative for",
    "nil ",
    "never had",
    "not present",
    "unremarkable",
    "normal",
)
NEGATION_WINDOW = 48
# Negation does not cross a clause boundary: in "no fever, scalp tenderness" the comma is
# what stops "no" from reaching the second finding.
CLAUSE_BREAKS: tuple[str, ...] = (",", ";", ".", " and ", " but ", " with ", " however ", " though ")


def _strip_namespace(kind: str) -> str:
    return kind.split(".", 1)[1] if "." in kind else kind


def _surface_map() -> dict[str, str]:
    """Every surface phrase that should be read as a canonical concept.

    Aliases give the variants a reducer or a clinician might write; the canonical kinds
    give the target concepts themselves. Placeholders such as ``medication.<name>`` are
    skipped, since ``<name>`` is not a phrase anyone writes.
    """

    surfaces: dict[str, str] = {}
    for alias, concepts in ALIASES.items():
        if not concepts:
            continue
        concept = concepts[0]
        for surface in (alias, alias.replace("_", " ")):
            surfaces[surface] = concept
    for kinds in CANONICAL_KINDS_BY_SECTION.values():
        for kind in kinds:
            if "<" in kind:
                continue
            concept = _strip_namespace(kind)
            for surface in (concept, concept.replace("_", " ")):
                surfaces.setdefault(surface, concept)
    return surfaces


_DISEASE_SURFACES: dict[str, str] | None = None


def _disease_surfaces() -> dict[str, str]:
    """Condition names from the disease ontology, mapped to their ids.

    The fact vocabulary knows findings, not diagnoses, and a note asserting a diagnosis
    the state does not support is the most clinically loaded unsupported claim there is.
    The ontology is loaded once and a failure to load degrades to finding-level concepts
    rather than breaking the measurement.
    """

    global _DISEASE_SURFACES
    if _DISEASE_SURFACES is None:
        surfaces: dict[str, str] = {}
        try:
            from backend.ontology import OntologyRegistry

            for disease_id, node in OntologyRegistry.load().diseases.diseases.items():
                for surface in {disease_id, _normalise(node.name).strip()}:
                    if surface:
                        surfaces.setdefault(surface, disease_id)
        except Exception:  # noqa: BLE001 - metrics must not depend on the ontology loading
            surfaces = {}
        _DISEASE_SURFACES = surfaces
    return _DISEASE_SURFACES


_SURFACES: dict[str, str] | None = None


def surfaces() -> dict[str, str]:
    """Every surface phrase to read, cached: findings plus conditions."""

    global _SURFACES
    if _SURFACES is None:
        merged = _surface_map()
        for surface, concept in _disease_surfaces().items():
            merged.setdefault(surface, concept)
        _SURFACES = merged
    return _SURFACES


_ORDERED: list[str] | None = None


def _ordered_surfaces() -> list[str]:
    """Longest first, so "productive cough" wins over "cough"."""

    global _ORDERED
    if _ORDERED is None:
        _ORDERED = sorted(surfaces(), key=len, reverse=True)
    return _ORDERED


def _normalise(text: str) -> str:
    """Lower-case and flatten, but keep commas, semicolons and full stops.

    They are clause boundaries, and dropping them here made "no fever, scalp tenderness"
    read as though the "no" reached the second finding. The word-boundary patterns below
    still match across them because punctuation is not in ``[a-z0-9]``.
    """

    lowered = text.lower().replace("_", " ").replace("-", " ")
    lowered = re.sub(r"[^a-z0-9,;. ]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered)


def _is_negated(normalised: str, start: int) -> bool:
    window = normalised[max(0, start - NEGATION_WINDOW) : start]
    cut = 0
    for marker in CLAUSE_BREAKS:
        index = window.rfind(marker)
        if index != -1:
            cut = max(cut, index + len(marker))
    window = window[cut:]
    return any(cue in window.lower() for cue in NEGATION_CUES)


def mentions(text: str) -> dict[str, bool]:
    """Canonical concepts in the text, mapped to present (True) or absent (False).

    A concept appearing both ways is treated as present; a note that says "fever, no
    rigors" is documenting fever.
    """

    normalised = _normalise(text)
    found: dict[str, bool] = {}
    consumed: list[tuple[int, int]] = []
    table = surfaces()
    for surface in _ordered_surfaces():
        for match in re.finditer(rf"(?<![a-z0-9]){re.escape(surface)}(?![a-z0-9])", normalised):
            if any(lo <= match.start() < hi for lo, hi in consumed):
                continue
            consumed.append((match.start(), match.end()))
            concept = table[surface]
            present = not _is_negated(normalised, match.start())
            found[concept] = found.get(concept, False) or present
    return found


def concepts_from_kinds(kinds: Iterable[str]) -> set[str]:
    """The canonical concepts a set of fact kinds covers."""

    out: set[str] = set()
    for kind in kinds:
        out |= concepts_for(kind)
    return out


@dataclass
class NoteComparison:
    gold_concepts: list[str] = field(default_factory=list)
    generated_concepts: list[str] = field(default_factory=list)
    covered: list[str] = field(default_factory=list)
    omitted: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    contradicted: list[str] = field(default_factory=list)
    recall: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    unsupported_rate: float = 0.0
    length_ratio: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "gold_concepts": self.gold_concepts,
            "generated_concepts": self.generated_concepts,
            "covered": self.covered,
            "omitted": self.omitted,
            "added": self.added,
            "unsupported": self.unsupported,
            "contradicted": self.contradicted,
            "recall": round(self.recall, 4),
            "precision": round(self.precision, 4),
            "f1": round(self.f1, 4),
            "unsupported_rate": round(self.unsupported_rate, 4),
            "length_ratio": round(self.length_ratio, 4),
        }


def compare_notes(
    generated: str,
    gold: str | None = None,
    *,
    state_kinds: Iterable[str] | None = None,
) -> NoteComparison:
    """Compare a generated note with the clinician's note and the recorded state.

    ``gold`` and ``state_kinds`` are optional so a note can be measured against the state
    alone when no clinician note exists — that still catches unsupported claims, which is
    the failure a clinician would care about most.
    """

    generated_map = mentions(generated)
    generated_present = {c for c, present in generated_map.items() if present}
    generated_absent = {c for c, present in generated_map.items() if not present}

    result = NoteComparison(generated_concepts=sorted(generated_present))

    if gold is not None:
        gold_map = mentions(gold)
        gold_present = {c for c, present in gold_map.items() if present}
        result.gold_concepts = sorted(gold_present)
        result.covered = sorted(gold_present & generated_present)
        result.omitted = sorted(gold_present - generated_present)
        result.added = sorted(generated_present - gold_present)
        if gold_present:
            result.recall = len(result.covered) / len(gold_present)
        if generated_present:
            result.precision = len(result.covered) / len(generated_present)
        if result.recall + result.precision > 0:
            result.f1 = 2 * result.recall * result.precision / (result.recall + result.precision)
        result.length_ratio = len(generated) / max(len(gold), 1)

    if state_kinds is not None:
        supported = concepts_from_kinds(state_kinds)
        # The state lists findings that are present; a note claiming something the state
        # never recorded is unsupported.
        result.unsupported = sorted(generated_present - supported)
        # A note that says a finding is absent while the state records it as present is a
        # direct contradiction, which is worse than an unsupported addition.
        result.contradicted = sorted(generated_absent & supported)
        if generated_present:
            result.unsupported_rate = len(result.unsupported) / len(generated_present)

    return result
