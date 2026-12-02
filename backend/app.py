"""Application wiring.

Builds every engine explicitly so the composition is visible in one place:
which components are local, which is external, and which are simulated.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.audio.omi_asr import ASRBackend, build_asr_backend
from backend.audio.speaker import build_speaker_attributor
from backend.config import Settings, get_settings
from backend.events import EventBus
from backend.evidence import EvidenceRetriever, build_router
from backend.llm.client import ChatMessage, LocalLLM, build_llm
from backend.llm.extract import EvidenceExtractor
from backend.llm.renderer import AnswerRenderer
from backend.llm.state_reducer import StateReducer
from backend.llm.warmer import PrefixWarmer
from backend.obs.metrics import Metrics
from backend.ontology import OntologyRegistry
from backend.ontology.mesh_lookup import MeshLookup
from backend.orchestration.consultation import ConsultationManager, Engines
from backend.orchestration.management import ManagementTree
from backend.orchestration.replay import ReplayRunner
from backend.storage.db import Storage
from backend.typesafe import RecordingJevEngine, build_jev_engine
from backend.typesafe.distill import DecisionLog
from backend.typesafe.thresholds import Thresholds
from backend.typesafe.watchers import DEFAULT_WATCHER_PACK_PATH, WatcherPack

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    metrics: Metrics
    bus: EventBus
    storage: Storage
    ontology: OntologyRegistry
    watcher_pack: WatcherPack
    thresholds: Thresholds
    engines: Engines
    manager: ConsultationManager
    asr: ASRBackend
    decision_log: DecisionLog | None = None
    mesh_lookup: Any | None = None
    replays: dict[str, ReplayRunner] = field(default_factory=dict)
    background: list[asyncio.Task[Any]] = field(default_factory=list)
    startup_notes: list[str] = field(default_factory=list)

    def asr_status(self) -> tuple[bool, str]:
        if getattr(self.asr, "available", False):
            return True, self.asr.name
        return False, getattr(self.asr, "last_error", None) or "not warmed"

    async def warm_components(self) -> None:
        """Warm the local models and the prompt prefix without blocking startup."""

        async def _warm_asr() -> None:
            if getattr(self.asr, "available", False) or self.asr.simulated:
                return
            warm = getattr(self.asr, "warm", None)
            if warm is None:
                return
            ok = await warm()
            self.startup_notes.append(
                f"Omi Med STT {'ready' if ok else 'unavailable: ' + str(self.asr.last_error)}"
            )

        async def _probe_qwen() -> None:
            if self.engines.llm.simulated or not hasattr(self.engines.llm, "health"):
                return
            ok = await self.engines.llm.health()  # type: ignore[attr-defined]
            self.startup_notes.append(
                f"Qwen {'ready' if ok else 'unavailable: ' + str(self.engines.llm.last_error)}"
            )

        async def _warm_jev() -> None:
            mode = self.settings.resolved_jev_mode()
            label = "simulated (demo)" if self.engines.jev.simulated else self.engines.jev.name
            self.startup_notes.append(f"Decision engine: {label} ({'external' if mode in {'live', 'gateway'} else 'local'})")

        async def _warm_prompt_prefixes() -> None:
            """Pre-fill the constant prompt prefixes used by every synthesis call."""

            warmer = self.engines.warmer
            if warmer is None or not warmer.enabled:
                return
            self.engines.warmer.start()
            from backend.llm.prompts import RENDERER_SYSTEM

            warmed = await self.engines.llm.warm_prefix([ChatMessage(role="system", content=RENDERER_SYSTEM)])
            self.startup_notes.append(
                "Prompt prefix cache: warmed renderer instructions"
                if warmed
                else "Prompt prefix cache: warmup declined (real work in flight or caching disabled)"
            )

        self.background = [
            asyncio.create_task(_warm_asr(), name="warm-asr"),
            asyncio.create_task(_probe_qwen(), name="probe-qwen"),
            asyncio.create_task(_warm_jev(), name="warm-jev"),
            asyncio.create_task(_warm_prompt_prefixes(), name="warm-prefix"),
        ]

    async def shutdown(self) -> None:
        for task in self.background:
            task.cancel()
        for runner in self.replays.values():
            runner.stop()
        for consultation_id in self.manager.list_ids():
            await self.manager.close(consultation_id)
        if self.engines.warmer is not None:
            await self.engines.warmer.stop()
        closer = getattr(self.asr, "aclose", None)
        if closer is not None:
            await closer()
        if self.mesh_lookup is not None:
            await self.mesh_lookup.aclose()
        if self.engines.evidence is not None:
            await self.engines.evidence.aclose()
        await self.engines.jev.aclose()
        await self.engines.llm.aclose()
        await self.storage.close()


def build_context(settings: Settings | None = None) -> AppContext:
    settings = settings or get_settings()
    metrics = Metrics()
    bus = EventBus()

    ontology = OntologyRegistry.load(settings.ontology_dir)
    watcher_pack = WatcherPack.load(DEFAULT_WATCHER_PACK_PATH)
    management_tree = ManagementTree.load()
    thresholds = Thresholds.load(settings.ontology_dir / "thresholds.yaml")

    jev = build_jev_engine(settings, ontology, watcher_pack, management_tree, metrics=metrics)
    decision_log = DecisionLog()
    if settings.decision_log_enabled:
        # Every decision is a potential training example for a local scorer. The
        # wrapper is applied here so all three engine modes are recorded identically.
        from backend.typesafe.local_scorer import render_context

        jev = RecordingJevEngine(jev, decision_log, context_renderer=render_context)
    llm: LocalLLM = build_llm(settings, metrics=metrics)
    reducer = StateReducer(llm, metrics=metrics)
    renderer = AnswerRenderer(llm, metrics=metrics)
    extractor = EvidenceExtractor(llm, metrics=metrics, ocr_url=settings.remote_ocr_url, parser_url=settings.remote_parser_url)
    if settings.asr_mode == "remote":
        from backend.audio.remote_asr import RemoteASRBackend
        if not settings.remote_asr_url:
            raise ValueError("REMOTE_ASR_URL is required for ASR_MODE=remote")
        asr = RemoteASRBackend(settings.remote_asr_url)
    else:
        asr = build_asr_backend(settings.asr_mode, settings.omi_model_repo)
    speaker = build_speaker_attributor("heuristic")
    evidence_router = build_router(settings)
    evidence_retriever = EvidenceRetriever(
        jev,
        evidence_router,
        thresholds,
        metrics=metrics,
        enabled=settings.evidence_enabled,
    )

    warmer = PrefixWarmer(
        llm,
        debounce_seconds=settings.qwen_prefix_warm_debounce_s,
        enabled=settings.qwen_prefix_warming,
        metrics=metrics,
    )

    mesh_lookup = MeshLookup()

    engines = Engines(
        jev=jev,
        llm=llm,
        reducer=reducer,
        renderer=renderer,
        extractor=extractor,
        ontology=ontology,
        watcher_pack=watcher_pack,
        thresholds=thresholds,
        asr=asr,
        speaker=speaker,
        warmer=warmer,
        management=management_tree,
        evidence=evidence_retriever,
    )
    manager = ConsultationManager(settings, engines, metrics, bus)
    storage = Storage(settings.database_path)

    return AppContext(
        settings=settings,
        decision_log=decision_log,
        mesh_lookup=mesh_lookup,
        metrics=metrics,
        bus=bus,
        storage=storage,
        ontology=ontology,
        watcher_pack=watcher_pack,
        thresholds=thresholds,
        engines=engines,
        manager=manager,
        asr=asr,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper())

    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from backend.api.routes import router, websocket_router

    context = build_context(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await context.storage.init()
        await context.warm_components()
        logger.info("clinical-ambient-demo backend ready")
        try:
            yield
        finally:
            await context.shutdown()

    app = FastAPI(
        title="Clinical ambient scribe decision support (research demo)",
        version="0.1.0",
        description=(
            "Research/demonstration application. Outputs are suggestions for clinician review only. "
            "No clinical action is taken. Default configuration uses synthetic patient data."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.ctx = context

    app.include_router(router)
    app.include_router(websocket_router)
    return app


def watchers_yaml_path() -> Path:
    return DEFAULT_WATCHER_PACK_PATH
