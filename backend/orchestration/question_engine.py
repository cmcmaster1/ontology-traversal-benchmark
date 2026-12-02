"""The clinician-question pipeline.

Design invariant: a routine question is answered by **TypeSafe Jev judgments over
the clinical state**, composed by code. The local generative model is used only
to word the result, and only after the structured judgments exist.

Progressive rendering: the structured findings are emitted as soon as the Jev
work completes; the prose explanation follows and is appended.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from backend.clinical_state.models import FactSection, PatientState
from backend.llm.renderer import template_render
from backend.orchestration.evidence import (
    all_citation_ids,
    citations_for_feature,
    feature_status,
)
from backend.orchestration.models import Answer, CandidateView, DiscriminatorView
from backend.typesafe.hierarchy import (
    CandidateAssessment,
    ask_discriminators,
    ask_missing_information,
    traverse_disease_ontology,
)
from backend.typesafe.questions import (
    MEDICATION_SAFETY_QUESTIONS,
    syndrome_questions,
)
from backend.typesafe.routing import route_intent

if TYPE_CHECKING:
    from backend.orchestration.consultation import Consultation

SYNDROME_FEATURE_PREFIX = "syndrome."


def _feature_label(feature_key: str) -> str:
    return feature_key.replace("_", " ")


def _status_from_probability(probability: float | None) -> str:
    if probability is None:
        return "unknown"
    if probability >= 0.75:
        return "present"
    if probability <= 0.25:
        return "absent"
    return "uncertain"


async def answer_question(consultation: Consultation, request: str) -> Answer:
    started = time.perf_counter()
    state = consultation.state
    answer = Answer(
        request=request,
        intent="other",
        state_version=state.version,
        simulated=consultation.engines.jev.simulated,
    )

    jev_state = consultation.jev_state(user_request=request)

    intent = await route_intent(consultation.engines.jev, jev_state, request, consultation.engines.thresholds)
    answer.intent = intent.intent
    answer.intent_probabilities = intent.probabilities
    answer.intent_ambiguous = intent.ambiguous
    answer.intent_latency_ms = intent.latency_ms
    answer.jev_latency_ms = intent.jev_latency_ms
    answer.simulated = answer.simulated or intent.simulated
    answer.trace_ids.append(
        consultation.record_trace(
            kind="intent",
            label="Intent routing",
            request=request,
            question_id="intent.primary",
            question_type="choice",
            answer=intent.intent,
            probabilities=intent.probabilities,
            confidence=intent.confidence,
            latency_ms=intent.latency_ms,
            jev_latency_ms=intent.jev_latency_ms,
            simulated=intent.simulated,
            detail={"ambiguous": intent.ambiguous, "branches": intent.branches},
        ).id
    )

    handler = {
        "investigation": _handle_investigation,
        "medication_safety": _handle_medication_safety,
        "missing_information": _handle_missing_information,
        "criteria_or_definition": _handle_criteria,
        "record_retrieval": _handle_record_retrieval,
        "summarisation": _handle_summarisation,
        "monitoring": _handle_management,
        "prognosis": _handle_management,
        "treatment": _handle_management,
    }.get(intent.intent, _handle_diagnostic_reasoning)

    try:
        await handler(consultation, answer, jev_state)
    except Exception as error:  # pragma: no cover - defensive; one bad question must not kill the session
        answer.error = f"{type(error).__name__}: {error}"
        answer.rendered_text = (
            "Decision support could not complete this request. The transcript and clinical state "
            "continue to be recorded. No replacement result has been generated."
        )
        answer.rendered_by = "none"
        consultation.record_trace(kind="error", label="Question pipeline error", error=answer.error)

    answer.total_latency_ms = (time.perf_counter() - started) * 1000.0
    consultation.answers.append(answer)
    consultation.emit("answer", answer=answer.model_dump(mode="json"))
    return answer


# ---------------------------------------------------------------------------
# Diagnostic reasoning (§12)
# ---------------------------------------------------------------------------


async def _named_diseases(consultation: Consultation, request: str) -> list[str]:
    """If the clinician names a condition, keep it in play explicitly."""

    ontology = consultation.engines.ontology
    lowered = request.lower()
    matches: list[str] = []
    for disease in ontology.diseases.diseases.values():
        needles = [disease.name.lower(), disease.id.replace("_", " ")]
        if disease.mesh_ui:
            needles.append(disease.mesh_ui.lower())
        if any(needle and needle in lowered for needle in needles):
            matches.append(disease.id)
    aliases = {
        "gca": "giant_cell_arteritis",
        "pmr": "polymyalgia_rheumatica",
        "ra": "rheumatoid_arthritis",
        "eora": "rheumatoid_arthritis",
        "psa": "psoriatic_arthritis",
        "sle": "systemic_lupus_erythematosus",
        "myositis": "inflammatory_myopathy",
        "cauda equina": "cauda_equina_syndrome",
    }
    for alias, disease_id in aliases.items():
        if alias in lowered and disease_id not in matches:
            matches.append(disease_id)
    return matches


async def _handle_diagnostic_reasoning(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    await _diagnostic_core(consultation, answer, jev_state)
    await _synthesise(consultation, answer)
    consultation.schedule_evidence(answer, jev_state)


async def _attach_evidence(
    consultation: Consultation, answer: Answer, jev_state: dict, *, allow: bool = True
) -> None:
    """Ask Jev whether external information is needed, and retrieve it if so.

    Retrieval happens after the structured answer is already available, so the
    clinician never waits on a network service for the reasoning itself.
    """

    from backend.evidence.retriever import clinical_terms_from_answer

    retriever = consultation.engines.evidence
    if retriever is None or not retriever.enabled or not allow:
        return

    diagnoses, _ = clinical_terms_from_answer(answer)
    medications = [
        fact.label or fact.kind
        for fact in consultation.state.medications
        if fact.status == "present"
    ]
    bundle = await retriever.retrieve(
        jev_state,
        question=answer.request,
        diagnoses=diagnoses,
        medications=medications,
        intent=answer.intent,
    )
    answer.evidence = bundle.model_dump(mode="json")
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + bundle.jev_latency_ms
    answer.rounds = (answer.rounds or 0) + (1 if bundle.requested else 1)
    answer.questions_asked = (answer.questions_asked or 0) + 1

    consultation.record_trace(
        kind="evidence",
        label=(
            f"External evidence: {len(bundle.assessments)} of {bundle.records_retrieved} relevant"
            if bundle.requested
            else "External evidence not requested"
        ),
        question_id="evidence.needed,evidence.kind",
        question_type="noul+choice",
        state_version=consultation.state.version,
        latency_ms=bundle.latency_ms,
        jev_latency_ms=bundle.jev_latency_ms,
        simulated=bundle.simulated,
        detail={
            "requested": bundle.requested,
            "source_kind": str(bundle.source_kind) if bundle.source_kind else None,
            "kind_source": bundle.kind_source,
            "query": bundle.query,
            "retrieved": bundle.records_retrieved,
            "surfaced": len(bundle.assessments),
            "retrieval_ms": bundle.retrieval_ms,
            "available_sources": bundle.available_sources,
            "citations": bundle.citations,
            "notes": bundle.notes,
        },
    )
    if bundle.assessments:
        consultation.emit("answer_evidence", answer_id=answer.id, evidence=answer.evidence)


async def _diagnostic_core(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    """Dispatch the differential to the configured strategy.

    ``allocation`` (default) judges specialties independently and allocates a
    clinician-shaped, multi-specialty list. ``beam`` follows the strongest ontology
    branch and is retained for comparison and for very large ontologies.
    """

    if consultation.engines.thresholds.differential_strategy == "allocation":
        await _allocation_core(consultation, answer, jev_state)
    else:
        await _beam_core(consultation, answer, jev_state)


async def _allocation_core(
    consultation: Consultation, answer: Answer, jev_state: dict, *, discriminate: bool = True
) -> None:
    """Independent specialty relevance -> per-specialty allocation -> independent
    condition plausibility. Three batched rounds, no traversal, no generated text."""

    from backend.typesafe.allocation import (
        allocate_differential,
        coverage_summary,
        specialty_entropy,
    )
    from backend.typesafe.questions import candidate_question

    engine = consultation.engines.jev
    thresholds = consultation.engines.thresholds

    allocation = await allocate_differential(engine, jev_state, consultation.engines.ontology, thresholds)
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + allocation.jev_latency_ms
    answer.simulated = answer.simulated or allocation.simulated
    answer.rounds = allocation.round_trips
    answer.questions_asked = allocation.questions_asked
    answer.strategy = allocation.strategy
    answer.specialty_allocation = [
        {
            "family_id": item.family_id,
            "name": item.name,
            "relevance": round(item.relevance, 4),
            "requested": item.requested,
            "allocated": item.allocated,
            "candidates": [candidate.disease.id for candidate in item.candidates],
        }
        for item in allocation.allocations
    ]
    if allocation.allocations:
        answer.notes.append("Specialty coverage: " + coverage_summary(allocation) + ".")

    answer.trace_ids.append(
        consultation.record_trace(
            kind="allocation",
            label="Multi-specialty allocation",
            question_id="specialty.* + allocation.*",
            question_type="noul+score",
            probabilities=dict(
                sorted(
                    (allocation.detail.get("specialty_relevance") or {}).items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ),
            latency_ms=allocation.latency_ms,
            jev_latency_ms=allocation.jev_latency_ms,
            simulated=allocation.simulated,
            detail={
                "strategy": allocation.strategy,
                "budget": allocation.detail.get("budget"),
                "considered_conditions": allocation.detail.get("considered_count"),
                "coverage": coverage_summary(allocation),
                "breadth_entropy": round(specialty_entropy(allocation), 3),
                "allocation": allocation.detail.get("allocation"),
            },
        ).id
    )

    admitted_ids = {assessment.disease.id for assessment in allocation.candidates}
    for assessment in allocation.considered[:14]:
        answer.trace_ids.append(
            consultation.record_trace(
                kind="candidate",
                label=f"Candidate plausibility: {assessment.disease.name}",
                question_id=f"candidate.{assessment.disease.id}",
                question_type="noul",
                noul=assessment.probability,
                candidate=assessment.disease.name,
                ontology_path=[assessment.disease.family, assessment.disease.id],
                source_fact_ids=[
                    citation.split(":", 1)[1]
                    for citation in _candidate_citations(consultation.state, assessment.disease)
                ],
                simulated=allocation.simulated,
                detail={
                    "mesh_ui": assessment.disease.mesh_ui,
                    "admitted": assessment.disease.id in admitted_ids,
                },
            ).id
        )

    # The clinician may name a condition explicitly; keep it in play.
    named = await _named_diseases(consultation, answer.request)
    for disease_id in named:
        if disease_id in admitted_ids:
            continue
        disease = consultation.engines.ontology.diseases.diseases.get(disease_id)
        if disease is None:
            continue
        outcome = await engine.ask(
            jev_state,
            {
                f"candidate.{disease_id}": candidate_question(
                    disease.id,
                    disease.name,
                    disease.typical_presentation,
                    disease.supporting_features,
                    disease.contradicting_features,
                )
            },
        )
        answer.rounds = (answer.rounds or 0) + 1
        answer.questions_asked = (answer.questions_asked or 0) + 1
        answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + outcome.latency_ms
        probability = outcome.noul(f"candidate.{disease_id}", 0.0)
        assessment = CandidateAssessment(disease=disease, probability=probability)
        allocation.candidates.append(assessment)
        admitted_ids.add(disease_id)
        answer.trace_ids.append(
            consultation.record_trace(
                kind="candidate",
                label=f"Named candidate: {disease.name}",
                question_id=f"candidate.{disease_id}",
                question_type="noul",
                noul=probability,
                candidate=disease.name,
                latency_ms=outcome.latency_ms,
                simulated=outcome.simulated,
                detail={"introduced_by": "explicit clinician question"},
            ).id
        )

    ranked = sorted(allocation.candidates, key=lambda item: item.probability, reverse=True)
    for assessment in ranked:
        support, against = _support_and_against(consultation.state, assessment.disease, None)
        answer.candidates.append(
            CandidateView(
                disease_id=assessment.disease.id,
                name=assessment.disease.name,
                probability=assessment.probability,
                family=assessment.disease.family,
                summary=assessment.disease.summary,
                supporting=support,
                against=against,
                citations=_candidate_citations(consultation.state, assessment.disease),
            )
        )

    if not answer.candidates:
        answer.notes.append(
            "No specialty or condition reached the plausibility threshold for the current state. "
            "This reflects limited information, not the absence of disease."
        )

    if discriminate:
        await _discriminate_and_find_gaps(consultation, answer, jev_state)


async def _beam_core(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    engine = consultation.engines.jev
    thresholds = consultation.engines.thresholds
    answer.strategy = "beam"

    # Step B: broad parallel fan-out in a single request.
    started = time.perf_counter()
    fan_out = await engine.ask(jev_state, syndrome_questions())
    fan_out_latency = (time.perf_counter() - started) * 1000.0
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + fan_out.latency_ms
    answer.simulated = answer.simulated or fan_out.simulated
    answer.trace_ids.append(
        consultation.record_trace(
            kind="fan_out",
            label="Syndrome characterisation fan-out",
            question_id=",".join(syndrome_questions().keys()),
            question_type="mixed",
            probabilities={
                question_id: (syndrome_answer.noul if syndrome_answer.type == "noul" else None)
                for question_id, syndrome_answer in fan_out.answers.items()
                if syndrome_answer.type == "noul"
            }
            or None,
            latency_ms=fan_out_latency,
            jev_latency_ms=fan_out.latency_ms,
            simulated=fan_out.simulated,
            detail={
                "nouls": {
                    key: round(value.noul or 0.0, 4)
                    for key, value in fan_out.answers.items()
                    if value.type == "noul"
                },
                "choices": {
                    key: value.choice
                    for key, value in fan_out.answers.items()
                    if value.type == "choice"
                },
                "round_trips": 1,
            },
        ).id
    )

    # Steps C-E: ontology routing, beam traversal, independent candidate judgments.
    traversal = await traverse_disease_ontology(engine, jev_state, consultation.engines.ontology, thresholds)
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + traversal.jev_latency_ms
    answer.simulated = answer.simulated or traversal.simulated
    answer.rounds = traversal.round_trips
    answer.questions_asked = traversal.questions_asked

    answer.trace_ids.append(
        consultation.record_trace(
            kind="ontology",
            label="Disease-family routing",
            question_id="family.primary",
            question_type="choice",
            probabilities=traversal.routing.probabilities,
            confidence=traversal.routing.confidence,
            latency_ms=traversal.routing.latency_ms,
            jev_latency_ms=traversal.routing.jev_latency_ms,
            simulated=traversal.simulated,
            detail={"selected_families": traversal.routing.selected},
        ).id
    )

    for candidate in traversal.traversal.top_paths(limit=thresholds.beam_width):
        answer.trace_ids.append(
            consultation.record_trace(
                kind="ontology",
                label="Beam path",
                ontology_path=list(candidate.path),
                edge_probabilities=[
                    record.probabilities.get(label, 0.0)
                    for record, label in zip(traversal.traversal.records, candidate.path, strict=False)
                ],
                beam_score=candidate.score,
                simulated=traversal.simulated,
                detail={
                    "path": [consultation.engines.ontology.diseases.label_for(node) for node in candidate.path],
                    "decisions": candidate.decisions,
                    "separation_ratio": round(traversal.traversal.separation_ratio, 3),
                    "beam_width": thresholds.beam_width,
                    "api_round_trips": traversal.traversal.api_round_trips,
                    "greedy_path": [
                        consultation.engines.ontology.diseases.label_for(node)
                        for node in traversal.traversal.greedy.path
                    ],
                },
            ).id
        )

    # Keep named conditions in the differential explicitly.
    named = await _named_diseases(consultation, answer.request)
    candidates = {assessment.disease.id: assessment for assessment in traversal.candidates}
    if named:
        extra_questions = {}
        from backend.typesafe.questions import candidate_question

        for disease_id in named:
            if disease_id in candidates:
                continue
            disease = consultation.engines.ontology.diseases.diseases.get(disease_id)
            if disease is None:
                continue
            extra_questions[f"candidate.{disease_id}"] = candidate_question(
                disease.id, disease.name, disease.typical_presentation, disease.supporting_features, disease.contradicting_features
            )
        if extra_questions:
            outcome = await engine.ask(jev_state, extra_questions)
            answer.questions_asked = (answer.questions_asked or 0) + len(extra_questions)
            answer.rounds = (answer.rounds or 0) + 1
            answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + outcome.latency_ms
            from backend.typesafe.hierarchy import CandidateAssessment

            for disease_id in named:
                if disease_id in candidates:
                    continue
                disease = consultation.engines.ontology.diseases.diseases.get(disease_id)
                if disease is None:
                    continue
                probability = outcome.noul(f"candidate.{disease_id}", 0.0)
                candidates[disease_id] = CandidateAssessment(disease=disease, probability=probability)
                answer.trace_ids.append(
                    consultation.record_trace(
                        kind="candidate",
                        label=f"Named candidate: {disease.name}",
                        question_id=f"candidate.{disease_id}",
                        question_type="noul",
                        noul=probability,
                        candidate=disease.name,
                        latency_ms=outcome.latency_ms,
                        simulated=outcome.simulated,
                        detail={"introduced_by": "explicit clinician question"},
                    ).id
                )

    ranked = sorted(candidates.values(), key=lambda item: item.probability, reverse=True)
    for assessment in ranked:
        if assessment.probability < thresholds.candidate_min_noul:
            continue
        if len(answer.candidates) >= thresholds.max_candidates:
            break
        support, against = _support_and_against(consultation.state, assessment.disease, None)
        answer.candidates.append(
            CandidateView(
                disease_id=assessment.disease.id,
                name=assessment.disease.name,
                probability=assessment.probability,
                family=assessment.disease.family,
                summary=assessment.disease.summary,
                supporting=support,
                against=against,
                citations=_candidate_citations(consultation.state, assessment.disease),
            )
        )
        answer.trace_ids.append(
            consultation.record_trace(
                kind="candidate",
                label=f"Candidate plausibility: {assessment.disease.name}",
                question_id=f"candidate.{assessment.disease.id}",
                question_type="noul",
                noul=assessment.probability,
                candidate=assessment.disease.name,
                ontology_path=[assessment.disease.family, assessment.disease.id],
                source_fact_ids=[
                    citation.split(":", 1)[1] for citation in _candidate_citations(consultation.state, assessment.disease)
                ],
                simulated=traversal.simulated,
                detail={"mesh_ui": assessment.disease.mesh_ui},
            ).id
        )

    if not answer.candidates:
        answer.notes.append(
            "No candidate reached the plausibility threshold for the current state. "
            "This reflects limited information, not the absence of disease."
        )

    await _discriminate_and_find_gaps(consultation, answer, jev_state)


async def _discriminate_and_find_gaps(
    consultation: Consultation, answer: Answer, jev_state: dict
) -> None:
    """Discriminating features and genuine information gaps for the leading candidates."""

    engine = consultation.engines.jev

    # Step F: discriminating features for the leading candidates.
    discriminator_features: list[str] = []
    for candidate in answer.candidates[:3]:
        disease = consultation.engines.ontology.diseases.diseases[candidate.disease_id]
        for feature in disease.discriminator_features:
            if feature not in discriminator_features:
                discriminator_features.append(feature)
    discriminator_features = discriminator_features[:14]

    if discriminator_features:
        discriminators = await ask_discriminators(engine, jev_state, discriminator_features)
        answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + discriminators.jev_latency_ms
        answer.simulated = answer.simulated or discriminators.simulated
        answer.questions_asked = (answer.questions_asked or 0) + len(discriminators.question_ids)
        answer.rounds = (answer.rounds or 0) + 1
        for feature, probability in discriminators.probabilities.items():
            citations = citations_for_feature(consultation.state, feature)
            answer.discriminators.append(
                DiscriminatorView(
                    feature=feature,
                    label=_feature_label(feature),
                    probability=probability,
                    status=_status_from_probability(probability),  # type: ignore[arg-type]
                    citations=citations,
                    question_id=f"discriminator.{feature}",
                )
            )
            answer.trace_ids.append(
                consultation.record_trace(
                    kind="discriminator",
                    label=f"Discriminating feature: {_feature_label(feature)}",
                    question_id=f"discriminator.{feature}",
                    question_type="discriminator",
                    noul=probability,
                    source_fact_ids=[citation.split(":", 1)[1] for citation in citations],
                    latency_ms=discriminators.latency_ms,
                    simulated=discriminators.simulated,
                ).id
            )
        # Most uncertain features are the most useful to resolve.
        answer.discriminators.sort(key=lambda item: abs((item.probability or 0.5) - 0.5))

    # Missing information: features the state does not establish. An "uncertain"
    # judgment is exactly as useful to resolve as an unassessed one.
    unknown_features = [
        item.feature
        for item in answer.discriminators
        if item.status in {"unknown", "uncertain"}
    ][:8]
    if unknown_features:
        missing = await ask_missing_information(engine, jev_state, unknown_features)
        answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + missing.jev_latency_ms
        answer.simulated = answer.simulated or missing.simulated
        answer.questions_asked = (answer.questions_asked or 0) + len(missing.question_ids)
        answer.rounds = (answer.rounds or 0) + 1
        for feature, probability in sorted(missing.probabilities.items(), key=lambda item: item[1], reverse=True):
            if probability >= 0.5:
                answer.missing_information.append(_feature_label(feature))
        if not answer.missing_information:
            for item in answer.discriminators:
                if item.status == "unknown":
                    answer.missing_information.append(item.label)
                    break

    answer.notes.append(
        "Missing information means not established in this consultation, not absent or normal."
    )


def _candidate_citations(state: PatientState, disease: Any) -> list[str]:
    citations: list[str] = []
    for feature in disease.supporting_features:
        if feature_status(state, feature) == "present":
            citations.extend(citations_for_feature(state, feature))
    return list(dict.fromkeys(citations))[:6]


def _support_and_against(
    state: PatientState,
    disease: Any,
    probabilities: dict[str, float] | None,
) -> tuple[list[str], list[str]]:
    def status(feature: str) -> str:
        if probabilities and feature in probabilities:
            return _status_from_probability(probabilities[feature])
        return feature_status(state, feature)

    supporting = [
        _feature_label(feature) for feature in disease.supporting_features if status(feature) == "present"
    ][:5]
    against = [
        _feature_label(feature) for feature in disease.contradicting_features if status(feature) in {"present", "absent"}
    ][:5]
    if not against:
        absent_support = [
            _feature_label(feature) for feature in disease.supporting_features if status(feature) == "absent"
        ]
        against = absent_support[:3]
    return supporting, against


async def enrich_answer(consultation: Consultation, answer: Answer) -> Answer:
    """Re-render an existing answer with the local generative model, on demand.

    The model is off the realtime path; this is the explicit clinician action that
    spends the extra seconds only when a better-written explanation is wanted. The
    structured findings are unchanged — only the prose is regenerated.
    """

    from backend.llm.renderer import RenderResult, template_render

    payload = _render_payload(consultation, answer)
    if not answer.candidates and not answer.discriminators and not answer.management:
        answer.rendered_text = template_render(payload)
        answer.rendered_by = "template"
        return answer

    if consultation.engines.llm.simulated or not consultation.engines.llm.available:
        answer.notes.append(
            "Local model enrichment is unavailable, so the answer remains assembled in code."
        )
        return answer

    answer.expanding = True
    consultation.emit("answer_findings", answer_id=answer.id, answer=answer.model_dump(mode="json"))
    render = await consultation.engines.renderer.render(
        answer.request,
        payload,
        source_ids=all_citation_ids(consultation.state),
        allow_llm=True,
    )
    answer.rendered_text = render.text
    answer.rendered_by = render.rendered_by
    answer.citations = render.citations or answer.citations
    answer.qwen_latency_ms = render.latency_ms if render.rendered_by == "qwen" else None
    answer.expanding = False
    consultation.record_trace(
        kind="answer",
        label="Answer enriched by local model",
        request=answer.request,
        latency_ms=render.latency_ms,
        qwen_latency_ms=answer.qwen_latency_ms,
        simulated=render.simulated,
        error=render.error,
        detail={"rendered_by": render.rendered_by, "enriched": True},
    )
    _ = RenderResult  # imported for typing parity
    return answer


async def _synthesise(consultation: Consultation, answer: Answer, allow_llm: bool = True) -> None:
    payload = _render_payload(consultation, answer)
    if not payload.get("candidates") and not payload.get("discriminators"):
        answer.rendered_text = template_render(payload)
        answer.rendered_by = "template"
        return

    # The generative model is off the realtime path by default: findings are
    # emitted immediately and the answer is assembled in code. Enrichment with the
    # local model is an explicit clinician action.
    generator_available = (
        allow_llm
        and not consultation.engines.llm.simulated
        and consultation.engines.llm.available
        and consultation.settings.renderer_mode == "qwen"
    )
    answer.expanding = generator_available
    if answer.expanding:
        consultation.emit("answer_findings", answer_id=answer.id, answer=answer.model_dump(mode="json"))

    render = await consultation.engines.renderer.render(
        answer.request,
        payload,
        source_ids=all_citation_ids(consultation.state),
        allow_llm=generator_available,
    )
    answer.rendered_text = render.text
    answer.rendered_by = render.rendered_by
    answer.citations = render.citations
    answer.qwen_latency_ms = render.latency_ms if render.rendered_by == "qwen" else None
    answer.expanding = False

    consultation.record_trace(
        kind="answer",
        label=f"Answer rendered by {render.rendered_by}",
        request=answer.request,
        latency_ms=render.latency_ms,
        qwen_latency_ms=answer.qwen_latency_ms,
        simulated=render.simulated or answer.simulated,
        error=render.error,
        detail={
            "rendered_by": render.rendered_by,
            "candidates": len(answer.candidates),
            "discriminators": len(answer.discriminators),
        },
    )


def _render_payload(consultation: Consultation, answer: Answer) -> dict[str, Any]:
    return {
        "intent": answer.intent,
        "candidates": [
            {
                "disease_id": candidate.disease_id,
                "name": candidate.name,
                "probability": candidate.probability,
                "summary": candidate.summary,
                "supporting": candidate.supporting,
                "against": candidate.against,
                "citations": candidate.citations,
            }
            for candidate in answer.candidates
        ],
        "discriminators": [
            {
                "feature": item.feature,
                "label": item.label,
                "probability": item.probability,
                "status": item.status,
                "citations": item.citations,
            }
            for item in answer.discriminators[:6]
        ],
        "missing": [{"label": item} for item in answer.missing_information],
        "notes": answer.notes,
    }


# ---------------------------------------------------------------------------
# Other intents
# ---------------------------------------------------------------------------


async def _handle_investigation(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    await _diagnostic_core(consultation, answer, jev_state)

    # Ask Jev which investigation would best resolve the leading uncertainty.
    from typesafe_sdk import Choice

    from backend.typesafe.questions import INVESTIGATION_BY_FEATURE

    feature_options: dict[str, str] = {}
    for item in answer.discriminators:
        if item.feature in INVESTIGATION_BY_FEATURE and item.status in {"unknown", "uncertain"}:
            feature_options[item.feature] = INVESTIGATION_BY_FEATURE[item.feature]
    if not feature_options:
        await _synthesise(consultation, answer)
        return

    question = Choice(
        instructions=(
            "Given this clinical state, which single next investigation or examination would most "
            "usefully discriminate between the leading considerations? Prefer the item whose result "
            "would most change management."
        ),
        criteria=feature_options,
    )
    started = time.perf_counter()
    outcome = await consultation.engines.jev.ask(jev_state, {"investigation.next": question})
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + outcome.latency_ms
    answer.questions_asked = (answer.questions_asked or 0) + 1
    answer.rounds = (answer.rounds or 0) + 1
    chosen = outcome.answer("investigation.next")
    if chosen and chosen.choice:
        feature = chosen.choice
        answer.discriminators.insert(
            0,
            DiscriminatorView(
                feature=feature,
                label=INVESTIGATION_BY_FEATURE.get(feature, feature),
                probability=chosen.probability_of(feature),
                status="uncertain",
                citations=citations_for_feature(consultation.state, feature),
                question_id="investigation.next",
            ),
        )
        consultation.record_trace(
            kind="discriminator",
            label="Next investigation selected",
            question_id="investigation.next",
            question_type="choice",
            answer=INVESTIGATION_BY_FEATURE.get(feature, feature),
            probabilities=chosen.probabilities,
            confidence=chosen.confidence,
            ontology_path=[feature],
            latency_ms=latency_ms,
            jev_latency_ms=outcome.latency_ms,
            simulated=outcome.simulated,
        )
    await _synthesise(consultation, answer)
    consultation.schedule_evidence(answer, jev_state)


async def _handle_medication_safety(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    outcome = await consultation.engines.jev.ask(jev_state, MEDICATION_SAFETY_QUESTIONS)
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + outcome.latency_ms
    answer.questions_asked = len(MEDICATION_SAFETY_QUESTIONS)
    answer.rounds = 1
    answer.simulated = answer.simulated or outcome.simulated

    for topic in MEDICATION_SAFETY_QUESTIONS:
        probability = outcome.noul(topic, 0.0)
        answer.discriminators.append(
            DiscriminatorView(
                feature=topic.split(".", 1)[1],
                label=topic.split(".", 1)[1].replace("_", " "),
                probability=probability,
                status=_status_from_probability(probability),  # type: ignore[arg-type]
                question_id=topic,
            )
        )
        answer.trace_ids.append(
            consultation.record_trace(
                kind="discriminator",
                label=f"Medication safety: {topic.split('.', 1)[1].replace('_', ' ')}",
                question_id=topic,
                question_type="noul",
                noul=probability,
                latency_ms=outcome.latency_ms,
                simulated=outcome.simulated,
            ).id
        )

    # Add the medications actually present so the answer is grounded.
    medications = [fact for fact in consultation.state.medications if fact.status == "present"]
    if medications:
        answer.notes.append(
            "Medications recorded in this consultation: "
            + ", ".join(fact.label or fact.kind for fact in medications)
            + "."
        )
    else:
        answer.notes.append(
            "No current medications are recorded in this consultation. Absence here means not documented, not nil."
        )
    answer.discriminators.sort(key=lambda item: item.probability or 0.0, reverse=True)
    await _synthesise(consultation, answer)
    consultation.schedule_evidence(answer, jev_state)


async def _handle_missing_information(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    await _diagnostic_core(consultation, answer, jev_state)
    if not answer.missing_information:
        answer.missing_information.append("No specific gap identified from the leading candidates.")
    await _synthesise(consultation, answer)


async def _handle_criteria(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    from backend.typesafe.questions import criteria_question as build_criteria_question

    outcome = await consultation.engines.jev.ask(jev_state, {"criteria.topic": build_criteria_question(answer.request)})
    answer.intent = "criteria_or_definition"
    chosen = outcome.answer("criteria.topic")
    if chosen and chosen.choice:
        from backend.typesafe.questions import CRITERIA_TOPICS

        answer.notes.append(
            f"Request classified as: {CRITERIA_TOPICS.get(chosen.choice, chosen.choice)} "
            f"(probability {chosen.probability_of(chosen.choice):.2f})."
        )
        answer.notes.append(
            "This demonstration does not bundle classification criteria text. The request has been "
            "classified; the criteria themselves should be read from the current published source."
        )
        answer.trace_ids.append(
            consultation.record_trace(
                kind="discriminator",
                label="Criteria topic routing",
                question_id="criteria.topic",
                question_type="choice",
                answer=chosen.choice,
                probabilities=chosen.probabilities,
                confidence=chosen.confidence,
                jev_latency_ms=outcome.latency_ms,
                simulated=outcome.simulated,
            ).id
        )
    await _synthesise(consultation, answer, allow_llm=False)
    answer.rendered_text = "\n".join(answer.notes) or "No criteria topic identified."


async def _handle_record_retrieval(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    state = consultation.state
    lowered = answer.request.lower()
    lines: list[str] = []
    for fact in state.all_facts():
        haystack = f"{fact.kind} {fact.label or ''} {fact.display_value()}".lower()
        if any(token in haystack for token in lowered.split() if len(token) > 3):
            source = ", ".join(fact.source_ids) or "no source"
            lines.append(f"- {fact.label or fact.kind}: {fact.display_value()} ({fact.status}; {source})")
    if state.presenting_problem:
        lines.insert(0, f"Presenting problem: {state.presenting_problem}")
    answer.rendered_text = "\n".join(lines[:20]) if lines else "Nothing matching that request is recorded in this consultation."
    answer.rendered_by = "template"
    answer.notes.append("Retrieved directly from the structured state and transcript. No model inference used.")


async def _handle_summarisation(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    del jev_state
    state = consultation.state
    lines = [f"Consultation so far ({state.version} state updates):"]
    if state.presenting_problem:
        lines.append(f"Presenting problem: {state.presenting_problem}")
    for section in (
        FactSection.symptoms,
        FactSection.examination,
        FactSection.pathology,
        FactSection.imaging,
        FactSection.medications,
        FactSection.relevant_history,
    ):
        present = [fact for fact in state.section_list(section) if fact.status == "present"]
        if present:
            lines.append(
                f"{section.value.replace('_', ' ').capitalize()}: "
                + "; ".join(
                    f"{fact.label or fact.kind} ({', '.join(fact.source_ids) or 'no source'})"
                    for fact in present
                )
            )
    lines.append(f"Transcript segments: {len(state.recent_transcript)}")
    lines.append("Unresolved questions: " + ("; ".join(state.unresolved_question_labels()) or "none recorded"))
    answer.rendered_text = "\n".join(lines)
    answer.rendered_by = "template"
    answer.notes.append("Assembled from structured state by code, not generated by a model.")


async def _handle_management(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    """Management reasoning over the declarative management tree.

    Management is never generated free-form. The leading considerations are
    established first (so the judgments are anchored to a differential), then every
    management node is judged in one batched request and the true ones are surfaced
    as considerations for review, grouped by domain.
    """

    from backend.orchestration.management import assess_management, group_by_domain

    tree = consultation.engines.management
    if tree is None:
        answer.rendered_text = "Management reasoning is not configured."
        answer.rendered_by = "none"
        return

    # Anchor the judgments to leading considerations if we do not have them yet.
    if not answer.candidates:
        await _allocation_core(consultation, answer, jev_state, discriminate=False)

    leading = [candidate.name for candidate in answer.candidates[:3]]
    if leading:
        answer.notes.append("Management judged against the leading considerations: " + "; ".join(leading) + ".")
    else:
        answer.notes.append(
            "No leading consideration could be established from the current state, so management "
            "judgments are made against the state alone."
        )

    result = await assess_management(
        consultation.engines.jev,
        jev_state,
        tree,
        consultation.engines.thresholds,
        citations_for_question=lambda question_id: _management_citations(consultation, tree, question_id),
    )
    answer.jev_latency_ms = (answer.jev_latency_ms or 0.0) + result.jev_latency_ms
    answer.simulated = answer.simulated or result.simulated
    answer.rounds = (answer.rounds or 0) + 1
    answer.questions_asked = (answer.questions_asked or 0) + result.evaluated
    answer.management = group_by_domain(tree, result)
    answer.notes.append(result.note)

    consultation.record_trace(
        kind="management",
        label="Management considerations",
        question_id="management.*",
        question_type="noul",
        state_version=consultation.state.version,
        latency_ms=result.latency_ms,
        jev_latency_ms=result.jev_latency_ms,
        simulated=result.simulated,
        detail={
            "evaluated": result.evaluated,
            "surfaced": len(result.findings),
            "domains": sorted({finding.domain for finding in result.findings}),
            "leading": leading,
            "thresholds": consultation.engines.thresholds.management_thresholds,
        },
    )

    # Management output is assembled in code from the gathered considerations.
    answer.rendered_text = _render_management(answer, leading)
    answer.rendered_by = "template"
    consultation.schedule_evidence(answer, jev_state)


def _management_citations(consultation: Consultation, tree: Any, question_id: str) -> list[str]:
    question = tree.by_id(question_id)
    if question is None:
        return []
    citations: list[str] = []
    for feature in question.features:
        citations.extend(citations_for_feature(consultation.state, feature))
    return list(dict.fromkeys(citations))


def _render_management(answer: Answer, leading: list[str]) -> str:
    lines: list[str] = ["Considerations for clinician review", ""]
    if leading:
        lines.append("Judged against: " + "; ".join(leading))
        lines.append("")
    if not answer.management:
        lines.append("No management consideration reached its threshold for the current state.")
        lines.append("This reflects limited information, not the absence of a need to act.")
        return "\n".join(lines)

    for group in answer.management:
        lines.append(f"{group['name']}")
        for finding in group["findings"]:
            suffix = ""
            if finding.get("citations"):
                suffix = " [" + ", ".join(finding["citations"][:3]) + "]"
            lines.append(f"  - {finding['suggestion']}{suffix}")
        lines.append("")
    lines.append("No order, prescription, or referral has been made. Nothing has been transmitted.")
    return "\n".join(lines).strip()


async def _handle_generic_structured(consultation: Consultation, answer: Answer, jev_state: dict) -> None:
    """Monitoring, prognosis, treatment and 'other': Jev first, then prose."""

    await _diagnostic_core(consultation, answer, jev_state)
    answer.notes.append(
        "This demonstration's ontology covers diagnostic reasoning, investigations and medication "
        "safety. For this request it reports the relevant structured judgments and does not "
        "generate management advice."
    )
    await _synthesise(consultation, answer)
