"""TypeSafe Jev integration layer."""

from __future__ import annotations

from typing import Any

from backend.config import Settings
from backend.obs.metrics import Metrics
from backend.ontology import OntologyRegistry
from backend.typesafe.client import (
    JevAnswer,
    JevEngine,
    JevOutcome,
    JevUnavailable,
    JevValidationError,
    TypeSafeJevEngine,
)
from backend.typesafe.decider_mlx import DeciderMlxEngine
from backend.typesafe.distill import DecisionLog, RecordingJevEngine, choice_options
from backend.typesafe.hierarchy import (
    CandidateAssessment,
    DiscriminatorOutcome,
    FamilyRouting,
    TraversalOutcome,
    ask_discriminators,
    ask_missing_information,
    route_families,
    traverse_disease_ontology,
)
from backend.typesafe.local_scorer import (
    JevbetterBackend,
    MlxScorerBackend,
    ReferenceScorerBackend,
    ScorerBackend,
    ScorerJevEngine,
    build_scorer_engine,
)
from backend.typesafe.logprob import LogprobJevEngine
from backend.typesafe.questions import (
    INTENT_QUESTION_ID,
    candidate_question,
    discriminator_questions,
    family_question,
    intent_question,
    syndrome_questions,
)
from backend.typesafe.routing import IntentResult, route_intent
from backend.typesafe.simulated import SimulatedJevEngine
from backend.typesafe.thresholds import Thresholds
from backend.typesafe.watchers import WatcherPack, WatcherSpec, WatcherState

__all__ = [
    "CandidateAssessment",
    "DiscriminatorOutcome",
    "FamilyRouting",
    "INTENT_QUESTION_ID",
    "IntentResult",
    "JevAnswer",
    "JevEngine",
    "JevOutcome",
    "JevUnavailable",
    "JevValidationError",
    "DecisionLog",
    "DeciderMlxEngine",
    "JevbetterBackend",
    "MlxScorerBackend",
    "LogprobJevEngine",
    "RecordingJevEngine",
    "ReferenceScorerBackend",
    "ScorerBackend",
    "ScorerJevEngine",
    "SimulatedJevEngine",
    "build_scorer_engine",
    "choice_options",
    "Thresholds",
    "TraversalOutcome",
    "TypeSafeJevEngine",
    "WatcherPack",
    "WatcherSpec",
    "WatcherState",
    "ask_discriminators",
    "ask_missing_information",
    "build_jev_engine",
    "candidate_question",
    "discriminator_questions",
    "family_question",
    "intent_question",
    "route_families",
    "route_intent",
    "syndrome_questions",
    "traverse_disease_ontology",
]


def build_jev_engine(
    settings: Settings,
    ontology: OntologyRegistry,
    watcher_pack: WatcherPack,
    management_tree: Any | None = None,
    *,
    metrics: Metrics | None = None,
) -> JevEngine:
    """Pick the decision engine explicitly. Never silently substitutes."""

    mode = settings.resolved_jev_mode()

    if mode == "gateway":
        from backend.typesafe.gateway import GatewayJevEngine

        if not settings.jev_gateway_url:
            raise JevUnavailable("JEV_GATEWAY_URL is required for JEV_MODE=gateway")
        return GatewayJevEngine(settings.jev_gateway_url)

    if mode == "live":
        if not settings.typesafe_api_key:
            raise JevUnavailable(
                "TYPESAFE_API_KEY is not set. Set it, choose JEV_MODE=local to run entirely "
                "on-device, or JEV_MODE=simulated for the labelled offline demo engine."
            )
        return TypeSafeJevEngine(
            settings.typesafe_api_key,
            default_model=settings.typesafe_model,
            metrics=metrics,
        )

    if mode == "local":
        if settings.jev_local_backend == "decider":
            return DeciderMlxEngine(settings.jev_decider_model)
        if settings.jev_local_backend == "logprob":
            return LogprobJevEngine(settings.qwen_base_url, settings.qwen_model, api_key=settings.qwen_api_key)
        return build_scorer_engine(settings)

    return SimulatedJevEngine(ontology, watcher_pack, management_tree, metrics=metrics)
