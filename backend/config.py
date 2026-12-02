"""Application configuration.

Every external dependency has an explicit mode so the demo can run offline and
so that nothing is silently substituted for another component.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Mode = Literal["auto", "live", "simulated"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    demo_synthetic_only: bool = True

    typesafe_api_key: str | None = None
    typesafe_model: str = "jev-latest"
    # auto       the best available on-device engine. Never contacts a remote service,
    #            even when TYPESAFE_API_KEY is set.
    # typesafe   require the live TypeSafe API. Opt-in: sends patient context to a third
    #            party, which the project's data boundary does not cover, so it is never
    #            selected by default and must be asked for by name.
    # local      on-device engine; no patient context leaves the machine
    # simulated  the offline demonstration engine
    jev_mode: Literal["auto", "live", "typesafe", "local", "gateway", "simulated"] = "auto"
    # Which local engine: a trained one-pass scorer (recommended) or the
    # experimental decoder-logprob reader.
    jev_local_backend: Literal["scorer", "logprob", "diffusiongemma", "qwen", "decider"] = "scorer"
    # Set to an original Mapika checkpoint downloaded locally (0.8B or 2B).
    jev_decider_model: str = "var/models/decider-0.8b"
    jev_gateway_url: str = ""
    remote_asr_url: str = ""
    remote_ocr_url: str = ""
    remote_parser_url: str = ""
    note_backend: Literal["read_service", "llm"] = "read_service"
    # Path to a jevlike / jevbetter checkpoint. Empty uses the lexical reference
    # scorer, which is a baseline and is labelled as such.
    jev_scorer_checkpoint: str = ""
    jev_scorer_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    # mlx is the intended path (MLX trains and serves it). torch is retained only for
    # compatibility with an existing jevlike/jevbetter checkpoint.
    jev_scorer_framework: Literal["mlx", "torch"] = "mlx"
    # Frozen pretrained encoder for the embedding-head path. Empty disables it and the
    # hashed n-gram scorer is used instead.
    jev_encoder_model: str = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    # The DiffusionGemma read service (services/diffusiongemma/server.py). One forward
    # answers every question of a round, so the engine sends a round as one request.
    jev_diffusiongemma_url: str = "http://127.0.0.1:8091"
    # The Qwen3.6 constrained-decoding service (services/qwen_decide/server.py). Same
    # request contract as the DiffusionGemma service, but it also writes the notes, so one
    # resident model covers both roles.
    jev_qwen_decide_url: str = "http://127.0.0.1:8092"
    # Refuse to serve decisions from a substitute engine. Solomon's runtime binding refuses
    # to load on an engine or calibration that differs from the one measured, rather than
    # quietly serving different numbers; the same logic applies here, where the substitute
    # is a lexical baseline rather than a decision model. Set False to allow the old
    # graceful fallback.
    jev_local_strict: bool = True
    # Fitted per-question-family readout temperatures (see backend/typesafe/calibration.py).
    # Absent means temperature 1.0, which is always safe.
    jev_read_temperature: str = "var/models/read_temperature.json"
    # Log every decision as a potential training example for the local scorer.
    decision_log_enabled: bool = True

    qwen_base_url: str = "http://127.0.0.1:8080/v1"
    qwen_model: str = "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"
    qwen_api_key: str = "local"
    qwen_mode: Mode = "auto"
    qwen_timeout_s: float = 120.0
    qwen_max_concurrency: int = 1
    qwen_prefix_warming: bool = True
    qwen_prefix_warm_debounce_s: float = 0.8

    # The local generative model is deliberately OFF the realtime reasoning path.
    # Jev reads the transcript directly and the tree questions carry the reasoning,
    # so structured-state extraction does not need a 35B model in the loop.
    #   reducer_mode  deterministic -> rule-based extraction (milliseconds)
    #                 qwen          -> generative extraction (seconds, richer)
    #   renderer_mode template      -> code-assembled answer (milliseconds)
    #                 qwen          -> generative prose (seconds)
    # The local model remains available on demand for enrichment and for
    # documents/images regardless of these settings.
    reducer_mode: Literal["deterministic", "qwen"] = "deterministic"
    renderer_mode: Literal["template", "qwen"] = "template"

    asr_mode: Literal["auto", "omi", "remote", "simulated"] = "auto"
    omi_model_repo: str = "omi-health/omi-med-stt-v1-mlx-q8"
    omi_runtime: str = "mlx"

    audio_sample_rate: int = 16000
    audio_chunk_seconds: float = 2.5
    audio_context_seconds: float = 12.0
    audio_overlap_seconds: float = 1.5
    audio_vad_min_speech_ms: int = 250

    # --- Evidence retrieval (optional) ----------------------------------------
    # Jev decides whether external information is needed and what kind; code does
    # the retrieval. Sources are public services (Europe PMC, openFDA) plus an
    # optional local corpus directory. Everything degrades to "no evidence
    # retrieved" rather than inventing a reference.
    evidence_enabled: bool = True
    evidence_online: bool = True
    evidence_local_dir: Path = Field(default=Path("./var/evidence"))
    evidence_timeout_s: float = 12.0
    evidence_cache_ttl_s: float = 3600.0
    # MCP servers are preferred over the built-in HTTP adapters when configured.
    evidence_mcp_enabled: bool = True
    evidence_acr_enabled: bool = True
    evidence_source_priority: str = "acr:0.15"
    evidence_mcp_config: Path = Field(
        default=Path(__file__).resolve().parent / "evidence" / "mcp_servers.yaml"
    )

    surveillance_enabled: bool = True
    surveillance_debounce_seconds: float = 4.0

    redact_before_typesafe: bool = True

    database_path: Path = Field(default=Path("./var/clinical_demo.sqlite3"))
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    log_level: str = "info"

    ontology_dir: Path = Field(default=Path(__file__).resolve().parent / "ontology")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolved_jev_mode(self) -> Literal["live", "local", "gateway", "simulated"]:
        """Which engine to build. Remote Jev is opt-in only.

        A configured ``TYPESAFE_API_KEY`` deliberately does *not* select the remote engine:
        the key proves the deployment can reach TypeSafe, not that it is covered to send
        patient context there. Live is reached only by naming it (``JEV_MODE=live`` or
        ``typesafe``), so an environment variable left over in a shell or a ``.env`` cannot
        silently put a consultation on the wire.
        """

        if self.jev_mode == "gateway":
            return "gateway"
        if self.jev_mode in {"live", "typesafe"}:
            return "live"
        if self.jev_mode == "simulated":
            return "simulated"
        # "auto" and "local" both stay on the machine.
        return "local"

    @property
    def qwen_is_remote(self) -> bool:
        from urllib.parse import urlparse
        return self.qwen_mode != "simulated" and urlparse(self.qwen_base_url).hostname not in {"localhost", "127.0.0.1", "::1"}

    @property
    def note_service_url(self) -> str:
        """Where notes and letters are written: whichever local service is selected."""

        if self.jev_local_backend == "qwen":
            return self.jev_qwen_decide_url
        return self.jev_diffusiongemma_url

    def resolved_qwen_mode(self) -> Literal["live", "simulated"]:
        if self.qwen_mode == "live":
            return "live"
        if self.qwen_mode == "simulated":
            return "simulated"
        return "live"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
