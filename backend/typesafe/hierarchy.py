"""Ontology traversal and candidate assessment over the disease ontology.

Uses parallel beam search with one API round trip per level: every frontier in
the beam is asked in a single TypeSafe request, so beam width costs latency only
in the number of *rounds*, not the number of questions.

A Choice distribution is a routing signal, not a probability that the patient
has each candidate. Candidates are therefore re-assessed independently with a
Noul per disease, which is the honest way to build a differential.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from backend.ontology import BeamSearchResult, OntologyRegistry, beam_search, greedy_search
from backend.ontology.models import DiseaseNode
from backend.typesafe.client import JevEngine
from backend.typesafe.questions import (
    candidate_question,
    discriminator_questions,
    family_question,
    ontology_child_question,
)
from backend.typesafe.thresholds import Thresholds

FAMILY_QUESTION_ID = "family.primary"


@dataclass
class FamilyRouting:
    probabilities: dict[str, float] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)
    confidence: float = 0.0
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False


@dataclass
class CandidateAssessment:
    disease: DiseaseNode
    probability: float
    rank: int = 0
    supporting_fact_ids: list[str] = field(default_factory=list)

    @property
    def strong(self) -> bool:
        return self.probability >= 0.65


@dataclass
class TraversalOutcome:
    routing: FamilyRouting
    traversal: BeamSearchResult
    candidates: list[CandidateAssessment]
    question_ids: list[str] = field(default_factory=list)
    round_trips: int = 0
    questions_asked: int = 0
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False


async def route_families(
    engine: JevEngine,
    state: dict,
    ontology: OntologyRegistry,
    thresholds: Thresholds,
) -> FamilyRouting:
    started = time.perf_counter()
    question = family_question(ontology.diseases.family_criteria())
    outcome = await engine.ask(state, {FAMILY_QUESTION_ID: question})
    latency_ms = (time.perf_counter() - started) * 1000.0

    answer = outcome.answer(FAMILY_QUESTION_ID)
    if answer is None or not answer.probabilities:
        return FamilyRouting(latency_ms=latency_ms, jev_latency_ms=outcome.latency_ms, simulated=outcome.simulated)

    selected = [
        family_id
        for family_id, probability in answer.ranked()
        if probability >= thresholds.family_min_probability
    ][: max(2, thresholds.beam_width)]

    return FamilyRouting(
        probabilities=answer.probabilities,
        selected=selected,
        confidence=answer.confidence or 0.0,
        latency_ms=latency_ms,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
    )


async def traverse_disease_ontology(
    engine: JevEngine,
    state: dict,
    ontology: OntologyRegistry,
    thresholds: Thresholds,
) -> TraversalOutcome:
    routing = await route_families(engine, state, ontology, thresholds)
    if not routing.selected:
        return TraversalOutcome(
            routing=routing,
            traversal=BeamSearchResult(),
            candidates=[],
            latency_ms=routing.latency_ms,
            jev_latency_ms=routing.jev_latency_ms,
            simulated=routing.simulated,
        )

    # Restrict the tree to the families that survived routing, then beam search
    # within them. The diseases in a family are the frontier; each is asked as a
    # Choice so the traversal can prune, and the survivors get independent Nouls.
    id_tree: dict[str, Any] = {
        family_id: ontology.diseases.to_id_tree()[family_id]
        for family_id in routing.selected
        if family_id in ontology.diseases.to_id_tree()
    }

    question_ids: list[str] = [FAMILY_QUESTION_ID]
    round_trips = 1
    questions_asked = 1

    async def choose_many(requests: list[tuple[tuple[str, ...], list[str]]]) -> list[dict[str, float]]:
        nonlocal round_trips, questions_asked
        questions: dict[str, Any] = {}
        ordered: list[dict[str, str]] = []
        for index, (path, _labels) in enumerate(requests):
            if path:
                family_id = path[0]
                criteria = ontology.diseases.disease_criteria(family_id)
                parent_label = ontology.diseases.label_for(family_id)
            else:
                criteria = ontology.diseases.family_criteria()
                parent_label = "root"
            question_id = f"ontology.{index}"
            questions[question_id] = ontology_child_question(parent_label, criteria)
            ordered.append(criteria)
            question_ids.append(question_id)

        outcome = await engine.ask(state, questions)
        round_trips += 1
        questions_asked += len(questions)
        results: list[dict[str, float]] = []
        for index, criteria in enumerate(ordered):
            answer = outcome.answer(f"ontology.{index}")
            if answer and answer.probabilities:
                results.append({key: answer.probabilities.get(key, 0.0) for key in criteria})
            else:
                uniform = 1.0 / max(1, len(criteria))
                results.append({key: uniform for key in criteria})
        return results

    seed = [
        ((family_id,), routing.probabilities.get(family_id, 1.0 / max(1, len(routing.selected))))
        for family_id in id_tree
    ]
    traversal = await beam_search(
        id_tree,
        choose_many,
        beam_width=thresholds.beam_width,
        max_depth=thresholds.max_ontology_depth,
        seed=seed,
    )

    greedy = await greedy_search(id_tree, choose_many, max_depth=thresholds.max_ontology_depth)
    traversal.greedy = greedy.greedy
    round_trips += greedy.api_round_trips
    questions_asked += greedy.questions_asked

    # Independent plausibility per surviving candidate (Step E).
    candidate_ids: list[str] = []
    for candidate in traversal.top_paths(limit=max(thresholds.max_candidates, thresholds.beam_width)):
        for node_id in candidate.path:
            if node_id in ontology.diseases.diseases and node_id not in candidate_ids:
                candidate_ids.append(node_id)
    for candidate in routing.selected:
        for disease in ontology.diseases.diseases_in_family(candidate):
            if disease.id not in candidate_ids:
                candidate_ids.append(disease.id)

    candidate_ids = candidate_ids[: max(thresholds.max_candidates * 2, 10)]
    candidate_questions: dict[str, Any] = {}
    for disease_id in candidate_ids:
        disease = ontology.diseases.diseases[disease_id]
        candidate_questions[f"candidate.{disease_id}"] = candidate_question(
            disease.id,
            disease.name,
            disease.typical_presentation,
            disease.supporting_features,
            disease.contradicting_features,
        )

    candidates: list[CandidateAssessment] = []
    if candidate_questions:
        started = time.perf_counter()
        outcome = await engine.ask(state, candidate_questions)
        round_trips += 1
        questions_asked += len(candidate_questions)
        question_ids.extend(candidate_questions.keys())
        latency_candidates = (time.perf_counter() - started) * 1000.0
        for disease_id in candidate_ids:
            answer = outcome.answer(f"candidate.{disease_id}")
            probability = answer.noul if answer and answer.noul is not None else 0.0
            candidates.append(
                CandidateAssessment(disease=ontology.diseases.diseases[disease_id], probability=probability)
            )
        candidates.sort(key=lambda item: item.probability, reverse=True)
        for rank, assessment in enumerate(candidates):
            assessment.rank = rank
    else:
        latency_candidates = 0.0

    return TraversalOutcome(
        routing=routing,
        traversal=traversal,
        candidates=candidates,
        question_ids=question_ids,
        round_trips=round_trips,
        questions_asked=questions_asked,
        latency_ms=routing.latency_ms + latency_candidates,
        jev_latency_ms=routing.jev_latency_ms,
        simulated=routing.simulated,
    )


@dataclass
class DiscriminatorOutcome:
    probabilities: dict[str, float] = field(default_factory=dict)
    feature_keys: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    jev_latency_ms: float = 0.0
    simulated: bool = False
    question_ids: list[str] = field(default_factory=list)


async def ask_discriminators(
    engine: JevEngine,
    state: dict,
    feature_keys: list[str],
) -> DiscriminatorOutcome:
    if not feature_keys:
        return DiscriminatorOutcome()

    questions = discriminator_questions(feature_keys)
    started = time.perf_counter()
    outcome = await engine.ask(state, questions)
    latency_ms = (time.perf_counter() - started) * 1000.0

    probabilities: dict[str, float] = {}
    for question_id in questions:
        feature_key = question_id.split(".", 1)[1]
        answer = outcome.answer(question_id)
        if answer is None:
            continue
        if answer.type == "noul" and answer.noul is not None:
            probabilities[feature_key] = answer.noul
        elif answer.type == "score" and answer.score is not None:
            probabilities[feature_key] = answer.score
    return DiscriminatorOutcome(
        probabilities=probabilities,
        feature_keys=feature_keys,
        latency_ms=latency_ms,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
        question_ids=list(questions.keys()),
    )


async def ask_missing_information(
    engine: JevEngine,
    state: dict,
    feature_keys: list[str],
) -> DiscriminatorOutcome:
    if not feature_keys:
        return DiscriminatorOutcome()

    from typesafe_sdk import Noul

    questions = {
        f"missing.{key}": Noul(
            instructions=(
                f"Does the available clinical state lack information about '{key.replace('_', ' ')}' "
                "that would change the leading considerations? Missing means not documented here; "
                "it does not mean absent or normal."
            ),
            criteria={
                "true": "This item is genuinely not established in the supplied state and would change the differential",
                "false": "This item is already established in the state, or would not change the differential",
            },
        )
        for key in feature_keys
    }
    started = time.perf_counter()
    outcome = await engine.ask(state, questions)
    latency_ms = (time.perf_counter() - started) * 1000.0

    probabilities = {
        key: (outcome.noul(f"missing.{key}") if outcome.answer(f"missing.{key}") else 0.0)
        for key in feature_keys
    }
    return DiscriminatorOutcome(
        probabilities=probabilities,
        feature_keys=feature_keys,
        latency_ms=latency_ms,
        jev_latency_ms=outcome.latency_ms,
        simulated=outcome.simulated,
        question_ids=list(questions.keys()),
    )
