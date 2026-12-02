"""Multi-specialty differential allocation.

A clinical differential is a *set that spans plausible systems*, not the top-k of a
single distribution. Ranking every condition globally tends to return several
conditions from one specialty and nothing from the others — which is exactly what
happened with a PUO-like presentation before this module existed (four
rheumatology/vasculitis entries, nothing from infection or haematology).

The algorithm, in three parallel rounds:

1. **Specialty relevance** — one independent ``Noul`` per specialty. Specialties are
   not mutually exclusive, so a ``Choice`` would be the wrong primitive. Several can
   and should qualify at once.
2. **Allocation** — for each qualifying specialty, one ``Score`` asking how many of
   its conditions belong in the differential. This is what lets a clinician-shaped
   list emerge: "2 rheumatology, 2 infectious diseases, 1 haematology".
3. **Candidates** — one ``Noul`` per condition in the qualifying specialties, all in
   a single request. Conditions are judged independently, so this is a genuine
   plausibility per condition rather than a shared softmax.

Code then rebalances the allocation to a global budget while *preserving at least
one candidate from every qualifying specialty*, so breadth is not sacrificed to a
single strong specialty.

Nothing here diagnoses. Every candidate is a plausibility judgment for clinician
review, and missing information is never read as a negative.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from backend.ontology import OntologyRegistry
from backend.typesafe.client import JevEngine
from backend.typesafe.hierarchy import CandidateAssessment
from backend.typesafe.questions import (
    allocation_questions,
    candidate_question,
    specialty_questions,
)
from backend.typesafe.thresholds import Thresholds


@dataclass
class SpecialtyAllocation:
    family_id: str
    name: str
    relevance: float
    requested: int
    allocated: int
    candidates: list[CandidateAssessment] = field(default_factory=list)


@dataclass
class AllocationResult:
    allocations: list[SpecialtyAllocation] = field(default_factory=list)
    candidates: list[CandidateAssessment] = field(default_factory=list)
    considered: list[CandidateAssessment] = field(default_factory=list)
    round_trips: int = 0
    questions_asked: int = 0
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False
    strategy: str = "allocation"
    detail: dict[str, object] = field(default_factory=dict)


def _rebalance(allocations: list[SpecialtyAllocation], budget: int) -> None:
    """Trim the total allocation to ``budget`` without dropping a specialty.

    Specialties are reduced from the largest allocation downwards, and every
    qualifying specialty keeps at least one slot as long as the budget allows.
    """

    for allocation in allocations:
        allocation.allocated = max(0, allocation.requested)

    while sum(allocation.allocated for allocation in allocations) > budget:
        candidates = [allocation for allocation in allocations if allocation.allocated > 1]
        if not candidates:
            break
        # Prefer trimming the specialty that currently contributes the most.
        victim = max(candidates, key=lambda item: (item.allocated, -item.relevance))
        victim.allocated -= 1

    # If the budget is smaller than the number of qualifying specialties, keep the
    # most relevant ones rather than dropping breadth arbitrarily.
    ranked = sorted(allocations, key=lambda item: item.relevance, reverse=True)
    for index, allocation in enumerate(ranked):
        if index >= budget:
            allocation.allocated = 0


def _score_to_count(score: float) -> int:
    """Map a "how many" Score onto a count.

    Rounds half up rather than using banker's rounding, so a 2.5 reads as three
    conditions rather than silently dropping to two.
    """

    return max(0, math.floor(score + 0.5))


async def allocate_differential(
    engine: JevEngine,
    state: dict,
    ontology: OntologyRegistry,
    thresholds: Thresholds,
    *,
    budget: int | None = None,
) -> AllocationResult:
    started = time.perf_counter()
    result = AllocationResult(simulated=engine.simulated)
    budget = budget or thresholds.differential_budget

    families = [
        (family.id, family.name, family.summary)
        for family in ontology.diseases.families
        if ontology.diseases.diseases_in_family(family.id)
    ]

    # -- Round 1: independent specialty relevance ---------------------------
    relevance_outcome = await engine.ask(state, specialty_questions(families))
    result.round_trips += 1
    result.questions_asked += len(families)
    result.jev_latency_ms += relevance_outcome.latency_ms

    relevance: dict[str, float] = {}
    for family_id, _name, _summary in families:
        relevance[family_id] = relevance_outcome.noul(f"specialty.{family_id}", 0.0)

    qualifying = [
        (family_id, name)
        for family_id, name, _summary in families
        if relevance.get(family_id, 0.0) >= thresholds.specialty_min_relevance
    ]

    # If nothing clears the bar, keep the strongest specialties so the clinician
    # still gets a differential rather than an empty list.
    if not qualifying:
        strongest = sorted(relevance.items(), key=lambda item: item[1], reverse=True)[:3]
        qualifying = [
            (family_id, next(name for fid, name, _ in families if fid == family_id))
            for family_id, probability in strongest
            if probability > 0
        ]

    result.detail["specialty_relevance"] = relevance
    if not qualifying:
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.detail["note"] = "no specialty reached the relevance threshold"
        return result

    # -- Round 2: how many from each qualifying specialty -------------------
    allocation_specs = [
        (
            family_id,
            name,
            next(summary for fid, _n, summary in families if fid == family_id),
            len(ontology.diseases.diseases_in_family(family_id)),
        )
        for family_id, name in qualifying
    ]
    allocation_outcome = await engine.ask(state, allocation_questions(allocation_specs))
    result.round_trips += 1
    result.questions_asked += len(allocation_specs)
    result.jev_latency_ms += allocation_outcome.latency_ms

    allocations: list[SpecialtyAllocation] = []
    for family_id, name, _summary, available in allocation_specs:
        score_answer = allocation_outcome.answer(f"allocation.{family_id}")
        raw = score_answer.score if score_answer and score_answer.score is not None else 1.0
        requested = min(_score_to_count(raw), available, thresholds.max_candidates_per_specialty)
        allocations.append(
            SpecialtyAllocation(
                family_id=family_id,
                name=name,
                relevance=relevance.get(family_id, 0.0),
                requested=requested,
                allocated=0,
            )
        )

    _rebalance(allocations, budget)
    allocations = [allocation for allocation in allocations if allocation.allocated > 0]

    # -- Round 3: independent plausibility per condition --------------------
    disease_ids: list[str] = []
    for allocation in allocations:
        for disease in ontology.diseases.diseases_in_family(allocation.family_id):
            if disease.id not in disease_ids:
                disease_ids.append(disease.id)

    questions = {
        f"candidate.{disease_id}": candidate_question(
            disease_id,
            ontology.diseases.disease(disease_id).name,
            ontology.diseases.disease(disease_id).typical_presentation,
            ontology.diseases.disease(disease_id).supporting_features,
            ontology.diseases.disease(disease_id).contradicting_features,
        )
        for disease_id in disease_ids
    }
    candidate_outcome = await engine.ask(state, questions)
    result.round_trips += 1
    result.questions_asked += len(questions)
    result.jev_latency_ms += candidate_outcome.latency_ms
    result.simulated = result.simulated or candidate_outcome.simulated

    considered: dict[str, CandidateAssessment] = {}
    for disease_id in disease_ids:
        probability = candidate_outcome.noul(f"candidate.{disease_id}", 0.0)
        considered[disease_id] = CandidateAssessment(
            disease=ontology.diseases.disease(disease_id), probability=probability
        )
    result.considered = sorted(considered.values(), key=lambda item: item.probability, reverse=True)

    # Each specialty contributes its own best conditions. This is the step that
    # produces a multi-specialty list rather than a global top-k.
    eligible: dict[str, list[CandidateAssessment]] = {}
    for allocation in allocations:
        ranked = sorted(
            (
                considered[disease.id]
                for disease in ontology.diseases.diseases_in_family(allocation.family_id)
                if disease.id in considered
            ),
            key=lambda item: item.probability,
            reverse=True,
        )
        above = [item for item in ranked if item.probability >= thresholds.candidate_min_noul]
        if above:
            eligible[allocation.family_id] = above
        elif allocation.relevance >= thresholds.specialty_strong_relevance and ranked:
            # The specialty is strongly indicated but no individual condition is
            # confidently placed. Surface its best option for review so the specialty
            # is visible rather than silently dropped.
            eligible[allocation.family_id] = ranked[:1]
        else:
            # A weakly-indicated specialty whose best condition is implausible is
            # noise; contribute nothing and let the budget go to stronger specialties.
            eligible[allocation.family_id] = []

    taken: dict[str, int] = {
        allocation.family_id: min(allocation.allocated, len(eligible[allocation.family_id]))
        for allocation in allocations
    }

    # A specialty with fewer strong conditions than its allocation frees the
    # difference; give it to whichever specialty has the best next candidate.
    while sum(taken.values()) < budget:
        best: tuple[str, CandidateAssessment] | None = None
        for allocation in allocations:
            family_id = allocation.family_id
            index = taken[family_id]
            if index >= len(eligible[family_id]) or index >= thresholds.max_candidates_per_specialty:
                continue
            candidate = eligible[family_id][index]
            if best is None or candidate.probability > best[1].probability:
                best = (family_id, candidate)
        if best is None:
            break
        taken[best[0]] += 1

    admitted: dict[str, CandidateAssessment] = {}
    for allocation in allocations:
        allocation.allocated = taken[allocation.family_id]
        allocation.candidates = eligible[allocation.family_id][: allocation.allocated]
        for assessment in allocation.candidates:
            admitted[assessment.disease.id] = assessment

    ordered = sorted(admitted.values(), key=lambda item: item.probability, reverse=True)
    for rank, assessment in enumerate(ordered):
        assessment.rank = rank

    result.allocations = allocations
    result.candidates = ordered
    result.latency_ms = (time.perf_counter() - started) * 1000.0
    result.detail["allocation"] = {
        allocation.family_id: {
            "relevance": round(allocation.relevance, 3),
            "requested": allocation.requested,
            "allocated": allocation.allocated,
            "admitted": [candidate.disease.id for candidate in allocation.candidates],
        }
        for allocation in allocations
    }
    result.detail["budget"] = budget
    result.detail["considered_count"] = len(disease_ids)
    return result


def coverage_summary(result: AllocationResult) -> str:
    """Human-readable allocation, e.g. '2 inflammatory musculoskeletal, 1 infectious'."""

    parts = [
        f"{allocation.allocated} {allocation.name.lower()}"
        for allocation in result.allocations
        if allocation.allocated
    ]
    return ", ".join(parts) if parts else "no specialty contributed"


def specialty_entropy(result: AllocationResult) -> float:
    """Shannon entropy of the allocation — a breadth measure for the eval harness."""

    counts = [allocation.allocated for allocation in result.allocations if allocation.allocated]
    total = sum(counts)
    if total <= 0:
        return 0.0
    return -sum((count / total) * math.log(count / total) for count in counts if count)
