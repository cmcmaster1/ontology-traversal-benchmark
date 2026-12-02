"""REST and WebSocket API."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from backend.app import AppContext
from backend.audio.capture import MicrophoneCapture
from backend.orchestration.cases import load_cases
from backend.orchestration.replay import ReplayRunner

router = APIRouter(prefix="/api")
websocket_router = APIRouter()


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def _consultation(request: Request, consultation_id: str):
    consultation = _ctx(request).manager.get(consultation_id)
    if consultation is None:
        raise HTTPException(status_code=404, detail=f"unknown consultation {consultation_id}")
    return consultation


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    return {
        "status": "ok",
        "time": time.time(),
        "disclaimer": (
            "Research/demonstration application. Outputs are suggestions for clinician review only. "
            "It does not diagnose, prescribe, order, or act."
        ),
        "synthetic_only": ctx.settings.demo_synthetic_only,
    }


@router.get("/status")
async def status(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    asr_available, asr_detail = ctx.asr_status()
    decision_mode = ctx.settings.resolved_jev_mode()
    decision_model = (
        "simulated" if ctx.engines.jev.simulated else
        ctx.settings.typesafe_model if decision_mode == "live" else
        ctx.engines.jev.model_name if decision_mode == "gateway" or (decision_mode == "local" and ctx.settings.jev_local_backend == "decider") else
        ctx.engines.jev.name
    )
    return {
        "components": [
            {
                "name": "Omi Med STT (remote)" if ctx.settings.asr_mode == "remote" else "Omi Med STT v1 (MLX q8)",
                "kind": "external" if ctx.settings.asr_mode == "remote" else "local",
                "mode": ctx.settings.asr_mode,
                "available": asr_available,
                "detail": asr_detail,
                "model": ctx.settings.omi_model_repo,
            },
            {
                "name": "Qwen (remote)" if ctx.settings.qwen_is_remote else "Local Qwen (MLX)",
                "kind": "external" if ctx.settings.qwen_is_remote else "local",
                "mode": ctx.settings.qwen_mode,
                "available": ctx.engines.llm.available and not ctx.engines.llm.simulated,
                "detail": ctx.engines.llm.last_error or ctx.settings.qwen_model,
                "model": ctx.settings.qwen_model,
            },
            {
                "name": ctx.engines.jev.name,
                "kind": "external" if decision_mode in {"live", "gateway"} else "local",
                "mode": decision_mode,
                "available": ctx.engines.jev.available,
                "detail": "simulated decision engine (demo only)" if ctx.engines.jev.simulated else (ctx.engines.jev.last_error or decision_model),
                "model": decision_model,
            },
            {
                "name": "Disease ontology",
                "kind": "local",
                "mode": "pinned",
                "available": True,
                "detail": f"{len(ctx.ontology.diseases.diseases)} conditions; MeSH {ctx.ontology.diseases.mesh_release}",
                "model": ctx.ontology.diseases.version,
            },
        ],
        "data_boundary": {
            "local": ["audio capture", "structured state reducer", "ontology"]
            + ([] if ctx.settings.asr_mode == "remote" else ["Omi transcription"])
            + ([] if ctx.settings.qwen_is_remote else ["Qwen synthesis"])
            + ([f"{ctx.engines.jev.name} decision engine"] if decision_mode not in {"live", "gateway"} else []),
            "external": (["TypeSafe Jev - receives selected structured patient context"] if decision_mode == "live" else [])
            + (["Remote decision gateway - receives redacted clinical context and typed questions"] if decision_mode == "gateway" else [])
            + (["Remote Qwen - receives clinical context for notes and extraction"] if ctx.settings.qwen_is_remote else [])
            + (["Remote Omi - receives audio windows"] if ctx.settings.asr_mode == "remote" else [])
            + (["Remote OCR - receives uploaded images"] if ctx.settings.remote_ocr_url else [])
            + (["Remote document parser - receives uploaded files"] if ctx.settings.remote_parser_url else [])
            + (["Evidence sources - receive clinical search terms"] if ctx.settings.evidence_enabled and ctx.settings.evidence_online else []),
            "redaction_enabled": ctx.settings.redact_before_typesafe,
            "external_queries": (
                "Evidence retrieval and MeSH lookup send clinical search terms "
                "(condition or drug names and a task word, never identifiers or patient text) "
                "to the configured MCP servers."
            ),
            "disclaimer": "No compliance claim is made (not HIPAA, GDPR, Privacy Act, or hospital policy).",
        },
        "startup_notes": ctx.startup_notes,
        "guideline_sources": {
            "acr": {
                "enabled": ctx.settings.evidence_acr_enabled,
                "conditions": len(__import__("backend.evidence.acr", fromlist=["AcrIndex"]).AcrIndex.load().guidelines),
                "index": "backend/evidence/acr_guidelines.yaml (pinned metadata; regenerate with scripts/fetch_acr_guidelines.py)",
                "note": "Preferred for rheumatology guideline questions; returns nothing for conditions the ACR has not covered.",
            },
            "source_priority": ctx.settings.evidence_source_priority,
        },
        "mcp": {
            "enabled": ctx.settings.evidence_mcp_enabled,
            "config": str(ctx.settings.evidence_mcp_config),
            "mesh_lookup_available": bool(ctx.mesh_lookup and ctx.mesh_lookup.available),
            "note": (
                "Evidence retrieval and MeSH lookup are delegated to MCP servers. "
                "Queries (clinical terms only, never identifiers) leave the machine."
            ),
        },
        "evidence_sources": {
            "enabled": ctx.settings.evidence_enabled,
            "online": ctx.settings.evidence_online,
            "available": ctx.engines.evidence.available if ctx.engines.evidence else False,
            "sources": ctx.engines.evidence._router.available_sources if ctx.engines.evidence else [],
            "kinds": ctx.engines.evidence._router.available_kinds if ctx.engines.evidence else [],
            "local_dir": str(ctx.settings.evidence_local_dir),
            "note": "External public material. Citations come from the retrieval service, never generated.",
        },
        "reasoning_path": {
            "realtime": ctx.settings.reducer_mode == "deterministic" and ctx.settings.renderer_mode == "template",
            "decision_engine": ctx.engines.jev.name,
            "reducer_mode": ctx.settings.reducer_mode,
            "renderer_mode": ctx.settings.renderer_mode,
            "differential_strategy": ctx.thresholds.differential_strategy,
            "differential_budget": ctx.thresholds.differential_budget,
            "local_model_role": "on demand (enrichment, documents, images) - not on the reasoning path",
        },
        "prefix_cache": {
            "enabled": bool(ctx.engines.warmer and ctx.engines.warmer.enabled),
            "debounce_seconds": ctx.settings.qwen_prefix_warm_debounce_s,
            "stats": ctx.engines.warmer.stats if ctx.engines.warmer else {},
            "requires": "run the local-qwen-service with APC_ENABLED=1 (scripts/run_qwen.sh does this)",
        },
    }


@router.get("/cases")
async def cases(request: Request) -> list[dict[str, Any]]:
    ctx = _ctx(request)
    return [
        {
            "id": case.id,
            "title": case.title,
            "note": case.note,
            "segments": len(case.script),
            "expectations": len(case.expectations),
            "demographics": case.demographics,
            "ontology_version": ctx.ontology.diseases.version,
        }
        for case in load_cases()
    ]


@router.get("/ontology")
async def ontology_summary(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    return {
        "reasoning": {
            "version": ctx.ontology.reasoning.version,
            "root": ctx.ontology.reasoning.root,
            "nodes": [
                {"id": node.id, "description": node.description, "question_type": node.question_type, "children": node.children}
                for node in ctx.ontology.reasoning.nodes.values()
            ],
        },
        "diseases": {
            "version": ctx.ontology.diseases.version,
            "source": ctx.ontology.diseases.source,
            "mesh_release": ctx.ontology.diseases.mesh_release,
            "families": [
                {"id": family.id, "name": family.name, "count": len(family.children)}
                for family in ctx.ontology.diseases.families
            ],
            "count": len(ctx.ontology.diseases.diseases),
        },
        "watchers": [
            {
                "id": watcher.id,
                "severity": watcher.severity,
                "threshold": watcher.threshold,
                "cooldown_seconds": watcher.cooldown_seconds,
                "features": watcher.features,
                "has_confirmation": watcher.confirmation is not None,
                "instructions": watcher.instructions,
            }
            for watcher in ctx.watcher_pack.watchers
        ],
        "thresholds": ctx.thresholds.model_dump(),
    }


@router.get("/guidelines/acr")
async def acr_guidelines(request: Request) -> dict[str, Any]:
    """The conditions the ACR has published clinical practice guidelines for.

    Metadata only: condition, official page, official document, year. The index is
    pinned (regenerate with scripts/fetch_acr_guidelines.py) and is deliberately not a
    mirror of guideline content.
    """

    from backend.evidence.acr import AcrIndex

    index = AcrIndex.load()
    return {
        "version": index.version,
        "source": index.source,
        "note": index.note,
        "count": len(index.guidelines),
        "conditions": [
            {
                "id": guideline.id,
                "condition": guideline.condition,
                "year": guideline.year,
                "url": guideline.url,
                "document": guideline.primary_document,
                "journals": guideline.journals,
                "synonyms": guideline.synonyms,
            }
            for guideline in index.guidelines
        ],
    }


@router.get("/mesh/lookup")
async def mesh_lookup(request: Request, q: str, limit: int = 5) -> dict[str, Any]:
    """Resolve a clinical term to MeSH descriptors via MCP.

    The disease ontology is anchored to MeSH 2026, so this validates a term against
    the vocabulary the ontology actually uses. Lookup, not retrieval: the same MCP
    server, a different tool.
    """

    ctx = _ctx(request)
    if ctx.mesh_lookup is None or not ctx.mesh_lookup.available:
        raise HTTPException(
            status_code=503,
            detail="No MeSH-capable MCP server is configured. See backend/evidence/mcp_servers.yaml.",
        )
    entries = await ctx.mesh_lookup.lookup(q, limit=limit)
    return {"query": q, "count": len(entries), "descriptors": entries, "error": ctx.mesh_lookup.last_error}


@router.get("/metrics")
async def metrics(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    return {
        "summary": ctx.metrics.summary(),
        "recent": [
            {
                "stage": record.stage,
                "at": record.at,
                "duration_ms": record.duration_ms,
                "detail": record.detail,
                "error": record.error,
            }
            for record in ctx.metrics.recent(limit=200)
        ],
        "storage_writes": ctx.storage.writes,
        "prefix_cache": ctx.engines.warmer.stats if ctx.engines.warmer else {},
    }


# ---------------------------------------------------------------------------
# consultations
# ---------------------------------------------------------------------------


class CreateConsultation(BaseModel):
    title: str = "Consultation"
    note: str = ""
    case_id: str | None = None
    autostart_replay: bool = False
    speed: float = 1.0


class AskRequest(BaseModel):
    request: str = Field(min_length=1)


class SegmentRequest(BaseModel):
    text: str = Field(min_length=1)
    speaker: str = "unknown"
    start_s: float | None = None
    end_s: float | None = None


class EditSegmentRequest(BaseModel):
    text: str = Field(min_length=1)
    speaker: str | None = None


class ReplayRequest(BaseModel):
    case_id: str
    speed: float = 1.0


class NoteRequest(BaseModel):
    kind: str = "referral"


class CreatePatient(BaseModel):
    age: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = None
    # Hashed and discarded; never stored in the clear.
    mrn: str | None = None


class CreateEncounter(BaseModel):
    patient_id: str
    clinician: str | None = None
    setting: str | None = None
    encounter_type: str = "clinic"
    note_kind: str = "clinic"
    consent: str = "granted"
    consent_reference: str | None = None
    title: str | None = None


class ConsentRequest(BaseModel):
    status: str
    reference: str | None = None


class GoldNoteRequest(BaseModel):
    text: str = Field(min_length=1)


class DocumentRequest(BaseModel):
    content: str = Field(min_length=1)
    source_type: str = "pathology"
    description: str = "supplied document"


@router.post("/consultations")
async def create_consultation(request: Request, body: CreateConsultation) -> dict[str, Any]:
    ctx = _ctx(request)
    asr_available, asr_detail = ctx.asr_status()
    consultation = ctx.manager.create(
        title=body.title,
        note=body.note,
        asr_available=asr_available,
        asr_detail=asr_detail,
    )
    await consultation.start()
    await ctx.storage.upsert_consultation(consultation.id, consultation.title, consultation.note, consultation.state.version)

    replay_started = False
    if body.case_id:
        replay_started = await _start_replay(ctx, consultation, body.case_id, body.speed if body.autostart_replay else 0.0, autostart=body.autostart_replay)

    return {"consultation": consultation.snapshot().model_dump(mode="json"), "replay_started": replay_started}


@router.get("/consultations")
async def list_consultations(request: Request) -> list[dict[str, Any]]:
    ctx = _ctx(request)
    return await ctx.storage.list_consultations()


@router.get("/consultations/{consultation_id}")
async def get_consultation(request: Request, consultation_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = ctx.manager.get(consultation_id)
    if consultation is not None:
        return consultation.snapshot().model_dump(mode="json")
    stored = await ctx.storage.latest_snapshot(consultation_id)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"unknown consultation {consultation_id}")
    return stored


@router.post("/consultations/{consultation_id}/replay")
async def start_replay(request: Request, consultation_id: str, body: ReplayRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    started = await _start_replay(ctx, consultation, body.case_id, body.speed, autostart=True)
    return {"started": started, "case_id": body.case_id}


@router.post("/consultations/{consultation_id}/replay/stop")
async def stop_replay(request: Request, consultation_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    runner = ctx.replays.pop(consultation_id, None)
    if runner is None:
        return {"stopped": False}
    runner.stop()
    return {"stopped": True}


async def _start_replay(ctx: AppContext, consultation: Any, case_id: str, speed: float, *, autostart: bool) -> bool:
    from backend.orchestration.cases import find_case

    case = find_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"unknown case {case_id}")
    existing = ctx.replays.pop(consultation.id, None)
    if existing is not None:
        existing.stop()
    runner = ReplayRunner(consultation, case)
    runner.apply_demographics()
    ctx.replays[consultation.id] = runner
    consultation.emit("replay_started", case={"id": case.id, "title": case.title, "note": case.note, "segments": len(case.script)})
    if autostart:
        await runner.start(speed=speed)
    return autostart


@router.post("/consultations/{consultation_id}/segments")
async def add_segment(request: Request, consultation_id: str, body: SegmentRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    # A consultation opened as an encounter is gated on consent. A bare consultation (the
    # demo and replay paths) has no encounter record and is unaffected.
    encounter = await ctx.storage.get_encounter(consultation_id)
    if encounter is not None and encounter["consent"]["status"] != "granted":
        raise HTTPException(
            status_code=403,
            detail=f"capture refused: consent is {encounter['consent']['status']!r} for this encounter",
        )
    start_s = body.start_s if body.start_s is not None else (time.time() - consultation.started_at)
    end_s = body.end_s if body.end_s is not None else start_s + 4.0
    segment = consultation.add_segment(body.text, start_s, end_s, speaker=body.speaker, source="asr")
    if segment is None:
        raise HTTPException(status_code=400, detail="empty segment")
    await ctx.storage.audit(consultation_id, "manual_segment", {"segment_id": segment.id, "text": segment.text})
    return {"segment": segment.model_dump(mode="json")}


@router.patch("/consultations/{consultation_id}/segments/{segment_id}")
async def edit_segment(request: Request, consultation_id: str, segment_id: str, body: EditSegmentRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    segment = consultation.edit_segment(segment_id, body.text)
    if segment is None:
        raise HTTPException(status_code=404, detail=f"unknown segment {segment_id}")
    if body.speaker:
        segment.speaker = body.speaker  # type: ignore[assignment]
    await ctx.storage.audit(
        consultation_id,
        "transcript_edit",
        {"segment_id": segment_id, "original": segment.original_text, "edited": segment.text},
    )
    return {"segment": segment.model_dump(mode="json")}


@router.post("/consultations/{consultation_id}/ask")
async def ask(request: Request, consultation_id: str, body: AskRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    started = time.perf_counter()
    answer = await consultation.ask(body.request)
    await ctx.storage.save_answer(
        consultation_id, answer.id, answer.request, answer.intent, answer.created_at, answer.model_dump(mode="json")
    )
    await ctx.storage.audit(consultation_id, "question", {"request": answer.request, "intent": answer.intent})
    return {
        "answer": answer.model_dump(mode="json"),
        "server_latency_ms": (time.perf_counter() - started) * 1000.0,
    }


# ---------------------------------------------------------------------------
# patients and encounters: the capture layer
# ---------------------------------------------------------------------------


@router.post("/patients")
async def create_patient(request: Request, body: CreatePatient) -> dict[str, Any]:
    from backend.clinical_state.encounter import Patient, hash_identifier

    ctx = _ctx(request)
    patient = Patient(
        age=body.age,
        sex=body.sex,
        mrn_hash=hash_identifier(body.mrn) if body.mrn else None,
    )
    await ctx.storage.save_patient(patient)
    await ctx.storage.audit(patient.id, "patient_created", {"study_id": patient.study_id})
    return {"patient": patient.model_dump(mode="json")}


@router.get("/patients")
async def list_patients(request: Request) -> dict[str, Any]:
    return {"patients": await _ctx(request).storage.list_patients()}


@router.get("/patients/{patient_id}")
async def get_patient(request: Request, patient_id: str) -> dict[str, Any]:
    patient = await _ctx(request).storage.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"unknown patient {patient_id}")
    return {"patient": patient, "encounters": await _ctx(request).storage.list_encounters(patient_id)}


@router.post("/encounters")
async def create_encounter(request: Request, body: CreateEncounter) -> dict[str, Any]:
    """Open an encounter for a patient. The encounter id is the consultation id.

    One id means the transcript, the state and the notes all hang off the same record, so
    a later consent check is a single lookup rather than a join that could be missed.
    """

    from backend.clinical_state.encounter import Consent, Encounter

    ctx = _ctx(request)
    if await ctx.storage.get_patient(body.patient_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown patient {body.patient_id}")
    if body.consent not in ("granted", "declined", "not_recorded"):
        raise HTTPException(status_code=400, detail="consent must be granted, declined or not_recorded")

    consent = Consent(status=body.consent, reference=body.consent_reference)
    if body.consent == "granted":
        consent = consent.granted(body.consent_reference)
    encounter = Encounter(
        patient_id=body.patient_id,
        title=body.title or f"Encounter for {body.patient_id}",
        clinician=body.clinician,
        setting=body.setting,
        encounter_type=body.encounter_type,
        note_kind=body.note_kind,
        consent=consent,
    )
    consultation = ctx.manager.create(title=encounter.title, consultation_id=encounter.id)
    await consultation.start()
    await ctx.storage.upsert_consultation(consultation.id, consultation.title, "", consultation.state.version)
    await ctx.storage.save_encounter(encounter)
    await ctx.storage.audit(encounter.id, "encounter_opened", {"patient_id": body.patient_id, "consent": body.consent})
    return {"encounter": encounter.model_dump(mode="json"), "consultation": consultation.snapshot().model_dump(mode="json")}


@router.get("/encounters")
async def list_encounters(request: Request, patient_id: str | None = None) -> dict[str, Any]:
    return {"encounters": await _ctx(request).storage.list_encounters(patient_id)}


@router.get("/encounters/{encounter_id}")
async def get_encounter(request: Request, encounter_id: str) -> dict[str, Any]:
    encounter = await _ctx(request).storage.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail=f"unknown encounter {encounter_id}")
    patient = await _ctx(request).storage.get_patient(encounter["patient_id"])
    return {"encounter": encounter, "patient": patient}


@router.post("/encounters/{encounter_id}/consent")
async def record_consent(request: Request, encounter_id: str, body: ConsentRequest) -> dict[str, Any]:
    from backend.clinical_state.encounter import Consent

    ctx = _ctx(request)
    encounter = await ctx.storage.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail=f"unknown encounter {encounter_id}")
    if body.status not in ("granted", "declined", "withdrawn", "not_recorded"):
        raise HTTPException(status_code=400, detail="unsupported consent status")
    consent = Consent(
        status=body.status,
        reference=body.reference or encounter["consent"].get("reference"),
        scope=encounter["consent"].get("scope", Consent().scope),
    )
    if body.status == "granted":
        consent = consent.granted(body.reference)
    await ctx.storage.save_consent(encounter_id, consent)
    await ctx.storage.audit(encounter_id, "consent_recorded", {"status": body.status, "reference": body.reference})
    return {"consent": consent.model_dump(mode="json")}


@router.post("/encounters/{encounter_id}/gold-note")
async def record_gold_note(request: Request, encounter_id: str, body: GoldNoteRequest) -> dict[str, Any]:
    """Record the clinician's own note for the encounter, which is the comparison standard."""

    ctx = _ctx(request)
    if await ctx.storage.get_encounter(encounter_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown encounter {encounter_id}")
    await ctx.storage.save_gold_note(encounter_id, body.text)
    await ctx.storage.audit(encounter_id, "gold_note_recorded", {"chars": len(body.text)})
    return {"encounter_id": encounter_id, "gold_note_chars": len(body.text)}


@router.post("/encounters/{encounter_id}/note")
async def generate_encounter_note(request: Request, encounter_id: str, body: NoteRequest) -> dict[str, Any]:
    """Generate the note for an encounter with the resident model and keep it."""

    from backend.llm.diffusiongemma import NOTE_KINDS, write_note
    from backend.typesafe.local_scorer import render_context

    if body.kind not in NOTE_KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {NOTE_KINDS}")
    ctx = _ctx(request)
    encounter = await ctx.storage.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail=f"unknown encounter {encounter_id}")
    if not encounter["consent"]["status"] == "granted":
        raise HTTPException(
            status_code=403,
            detail="this encounter has no granted consent, so no note may be generated for it",
        )
    consultation = _consultation(request, encounter_id)
    state_text = render_context(consultation.state)
    started = time.perf_counter()
    try:
        result = await write_note(ctx.settings.note_service_url, state_text, body.kind, llm=ctx.engines.llm if ctx.settings.note_backend == "llm" else None)
    except Exception as error:  # noqa: BLE001 - surfaced as 503, not a crash
        raise HTTPException(status_code=503, detail=f"the resident model could not write this note: {error}") from error
    await ctx.storage.save_generated_note(encounter_id, result["text"])
    await ctx.storage.audit(encounter_id, "note_generated", {"kind": body.kind, "tokens": result.get("tokens")})
    return {
        "note": result,
        "kind": body.kind,
        "state_chars": len(state_text),
        "server_latency_ms": (time.perf_counter() - started) * 1000.0,
    }


@router.post("/encounters/{encounter_id}/compare")
async def compare_encounter_note(request: Request, encounter_id: str) -> dict[str, Any]:
    """Score the generated note against the clinician's note and the recorded state."""

    from backend.eval.note_compare import compare_notes

    ctx = _ctx(request)
    encounter = await ctx.storage.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail=f"unknown encounter {encounter_id}")
    if not encounter["generated_note"]:
        raise HTTPException(status_code=400, detail="no generated note yet: call /note first")
    if not encounter["gold_note"]:
        raise HTTPException(status_code=400, detail="no gold note yet: record the clinician's note first")

    consultation = _consultation(request, encounter_id)
    state_kinds = [fact.kind for fact in consultation.state.present_facts()]
    comparison = compare_notes(
        encounter["generated_note"], encounter["gold_note"], state_kinds=state_kinds
    )
    await ctx.storage.audit(encounter_id, "note_compared", {"f1": comparison.f1})
    return {"encounter_id": encounter_id, "comparison": comparison.to_dict(), "state_fact_kinds": state_kinds}


@router.post("/consultations/{consultation_id}/note")
async def write_note_endpoint(request: Request, consultation_id: str, body: NoteRequest) -> dict[str, Any]:
    """Generate a note or letter from the current state with the resident model.

    Same model process as the decision engine; this only exercises the prose role.
    """

    from backend.llm.diffusiongemma import NOTE_KINDS, write_note
    from backend.typesafe.local_scorer import render_context

    if body.kind not in NOTE_KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {NOTE_KINDS}")

    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    state_text = render_context(consultation.state)
    started = time.perf_counter()
    try:
        result = await write_note(
            ctx.settings.note_service_url, state_text, body.kind,
            llm=ctx.engines.llm if ctx.settings.note_backend == "llm" else None,
        )
    except Exception as error:  # noqa: BLE001 - surfaced as a 503, not a crash
        raise HTTPException(
            status_code=503,
            detail=f"the resident model could not write this note: {error}",
        ) from error
    await ctx.storage.audit(consultation_id, "note", {"kind": body.kind, "tokens": result.get("tokens")})
    return {
        "note": result,
        "kind": body.kind,
        "state_chars": len(state_text),
        "server_latency_ms": (time.perf_counter() - started) * 1000.0,
    }


@router.post("/consultations/{consultation_id}/answers/{answer_id}/enrich")
async def enrich_answer_endpoint(request: Request, consultation_id: str, answer_id: str) -> dict[str, Any]:
    """Regenerate an answer's prose with the local model. Structured findings are unchanged."""

    from backend.orchestration.question_engine import enrich_answer

    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    answer = next((item for item in consultation.answers if item.id == answer_id), None)
    if answer is None:
        raise HTTPException(status_code=404, detail=f"unknown answer {answer_id}")
    await enrich_answer(consultation, answer)
    await ctx.storage.save_answer(
        consultation_id, answer.id, answer.request, answer.intent, answer.created_at, answer.model_dump(mode="json")
    )
    return {"answer": answer.model_dump(mode="json")}


class ModeRequest(BaseModel):
    """Set the case mode explicitly, or hand control back to Jev."""

    diagnostic: bool | None = None
    management: bool | None = None
    hand_to_jev: bool = False


@router.get("/consultations/{consultation_id}/mode")
async def get_mode(request: Request, consultation_id: str) -> dict[str, Any]:
    consultation = _consultation(request, consultation_id)
    return {
        "mode": consultation.mode.mode.to_dict(),
        "clinician_override": consultation.mode.clinician_override,
        "history": consultation.mode.history[-10:],
    }


@router.post("/consultations/{consultation_id}/mode")
async def set_mode(request: Request, consultation_id: str, body: ModeRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    if body.hand_to_jev:
        mode = consultation.hand_mode_to_jev()
        # Re-classify immediately so the handover takes effect rather than waiting.
        await consultation.evaluate_mode(force=True)
        mode = consultation.mode.mode.to_dict()
    else:
        mode = consultation.set_mode(
            diagnostic=bool(body.diagnostic),
            management=bool(body.management),
        )
    await ctx.storage.audit(
        consultation_id,
        "case_mode",
        {"mode": mode["label"], "source": mode["source"], "hand_to_jev": body.hand_to_jev},
    )
    return {"mode": mode, "clinician_override": consultation.mode.clinician_override}


@router.post("/consultations/{consultation_id}/mode/evaluate")
async def evaluate_mode(request: Request, consultation_id: str) -> dict[str, Any]:
    consultation = _consultation(request, consultation_id)
    changed = await consultation.evaluate_mode(force=True)
    return {"changed": changed, "mode": consultation.mode.mode.to_dict()}


@router.post("/consultations/{consultation_id}/answers/{answer_id}/evidence")
async def evidence_endpoint(request: Request, consultation_id: str, answer_id: str) -> dict[str, Any]:
    """Retrieve external evidence for an existing answer on demand."""

    from backend.orchestration.question_engine import _attach_evidence

    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    answer = next((item for item in consultation.answers if item.id == answer_id), None)
    if answer is None:
        raise HTTPException(status_code=404, detail=f"unknown answer {answer_id}")
    await _attach_evidence(consultation, answer, consultation.jev_state(user_request=answer.request))
    await ctx.storage.save_answer(
        consultation_id, answer.id, answer.request, answer.intent, answer.created_at, answer.model_dump(mode="json")
    )
    return {"answer": answer.model_dump(mode="json")}


@router.post("/consultations/{consultation_id}/surveillance")
async def run_surveillance(request: Request, consultation_id: str) -> dict[str, Any]:
    consultation = _consultation(request, consultation_id)
    insights = await consultation.run_surveillance()
    return {"insights": [insight.model_dump(mode="json") for insight in insights]}


@router.post("/consultations/{consultation_id}/insights/{insight_id}/dismiss")
async def dismiss_insight(request: Request, consultation_id: str, insight_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    insight = consultation.dismiss_insight(insight_id)
    if insight is None:
        raise HTTPException(status_code=404, detail=f"unknown insight {insight_id}")
    await ctx.storage.audit(consultation_id, "insight_dismissed", {"insight_id": insight_id, "watcher_id": insight.watcher_id})
    return {"insight": insight.model_dump(mode="json")}


@router.post("/consultations/{consultation_id}/insights/{insight_id}/review")
async def review_insight(request: Request, consultation_id: str, insight_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    insight = consultation.review_insight(insight_id)
    if insight is None:
        raise HTTPException(status_code=404, detail=f"unknown insight {insight_id}")
    await ctx.storage.audit(consultation_id, "insight_reviewed", {"insight_id": insight_id})
    return {"insight": insight.model_dump(mode="json")}


@router.get("/consultations/{consultation_id}/trace")
async def get_trace(request: Request, consultation_id: str, limit: int = 200) -> dict[str, Any]:
    _consultation(request, consultation_id)
    ctx = _ctx(request)
    consultation = ctx.manager.get(consultation_id)
    assert consultation is not None
    return {
        "traces": [record.model_dump(mode="json") for record in consultation.traces.recent(limit=limit)],
        "note": (
            "Application decision trace: records what the application asked and what came back. "
            "It is not model chain-of-thought."
        ),
    }


@router.get("/consultations/{consultation_id}/export")
async def export_consultation(request: Request, consultation_id: str) -> dict[str, Any]:
    consultation = _consultation(request, consultation_id)
    return {
        "snapshot": consultation.snapshot().model_dump(mode="json"),
        "traces": [record.model_dump(mode="json") for record in consultation.traces.recent(limit=1000)],
        "metrics": consultation.metrics.summary(),
    }


@router.post("/consultations/{consultation_id}/documents")
async def add_document(request: Request, consultation_id: str, body: DocumentRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    operations, error = await ctx.engines.extractor.extract_text(
        body.content, source_type=body.source_type, description=body.description, source_id="doc_text"
    )
    if error:
        return {"accepted": False, "error": error, "facts": []}
    from backend.clinical_state.reducer import apply_operations

    outcome = apply_operations(consultation.state, operations, metrics=consultation.metrics)
    consultation.emit(
        "state_updated",
        version=consultation.state.version,
        reducer="document-extraction",
        operations=[
            {"op": applied.op.op, "action": applied.action, "kind": applied.op.kind, "fact_id": applied.fact_id}
            for applied in outcome.applied
        ],
        rejected=outcome.rejected,
        note=f"document: {body.description}",
        partial=False,
    )
    if outcome.applied:
        consultation._surveillance_trigger.set()
    await ctx.storage.audit(consultation_id, "document_text", {"description": body.description, "source_type": body.source_type})
    return {
        "accepted": bool(outcome.applied),
        "source_type": body.source_type,
        "facts": [
            {"kind": applied.op.kind, "value": applied.op.value, "action": applied.action, "fact_id": applied.fact_id}
            for applied in outcome.applied
        ],
        "rejected": outcome.rejected,
    }


@router.post("/consultations/{consultation_id}/documents/image")
async def add_document_image(
    request: Request,
    consultation_id: str,
    file: Annotated[UploadFile, File()],
    description: str = "uploaded document image",
) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    payload = await file.read()
    if len(payload) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="image larger than 12 MB")
    operations, error = await ctx.engines.extractor.extract_image(
        payload, mime_type=file.content_type or "image/png", description=description, source_id="doc_image"
    )
    if error:
        return {"accepted": False, "error": error, "facts": []}
    from backend.clinical_state.reducer import apply_operations

    outcome = apply_operations(consultation.state, operations, metrics=consultation.metrics)
    consultation.emit(
        "state_updated",
        version=consultation.state.version,
        reducer="document-image-extraction",
        operations=[
            {"op": applied.op.op, "action": applied.action, "kind": applied.op.kind, "fact_id": applied.fact_id}
            for applied in outcome.applied
        ],
        rejected=outcome.rejected,
        note=f"document image: {description}",
        partial=False,
    )
    await ctx.storage.audit(consultation_id, "document_image", {"description": description})
    return {
        "accepted": bool(outcome.applied),
        "source_type": "document_image",
        "facts": [
            {"kind": applied.op.kind, "value": applied.op.value, "action": applied.action, "fact_id": applied.fact_id}
            for applied in outcome.applied
        ],
        "rejected": outcome.rejected,
    }


@router.post("/consultations/{consultation_id}/documents/file")
async def add_document_file(request: Request, consultation_id: str, file: Annotated[UploadFile, File()], description: str = "uploaded clinical document") -> dict[str, Any]:
    import uuid

    from backend.clinical_state.reducer import apply_operations

    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    payload = await file.read(25 * 1024 * 1024 + 1)
    if len(payload) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="document larger than 25 MB")
    operations, pages, error = await ctx.engines.extractor.extract_document(
        payload, filename=file.filename or "document.pdf", mime_type=file.content_type or "application/octet-stream",
        description=description, source_id=f"document_{uuid.uuid4().hex[:10]}",
    )
    if error:
        return {"accepted": False, "error": error, "pages": pages, "facts": []}
    outcome = apply_operations(consultation.state, operations, metrics=consultation.metrics)
    consultation.evidence_extractions.append({"description": description, "pages": pages})
    consultation.emit("state_updated", version=consultation.state.version, reducer="remote-document-parser", partial=False)
    if outcome.applied:
        consultation._surveillance_trigger.set()
    await ctx.storage.audit(consultation_id, "document_file", {"pages": len(pages), "facts": len(outcome.applied)})
    return {"accepted": bool(outcome.applied), "pages": pages, "facts": [
        {"kind": x.op.kind, "value": x.op.value, "fact_id": x.fact_id} for x in outcome.applied
    ], "rejected": outcome.rejected}


# ---------------------------------------------------------------------------
# microphone
# ---------------------------------------------------------------------------


@router.post("/consultations/{consultation_id}/microphone/start")
async def microphone_start(request: Request, consultation_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    consultation = _consultation(request, consultation_id)
    capture = MicrophoneCapture(sample_rate=ctx.settings.audio_sample_rate)
    if not capture.start():
        return {
            "started": False,
            "error": capture.last_error,
            "detail": "Microphone unavailable. Use replay mode or type transcript segments manually.",
        }
    consultation._microphone = capture
    consultation._asr_available = getattr(ctx.asr, "available", False)
    consultation._asr_detail = getattr(ctx.asr, "last_error", None) or ctx.asr.name
    task = asyncio.create_task(
        consultation.attach_audio_segments(capture.frames()),
        name=f"mic-{consultation_id}",
    )
    consultation._tasks.append(task)
    consultation.emit("microphone_started", sample_rate=ctx.settings.audio_sample_rate)
    return {"started": True, "asr": ctx.asr.name}


@router.post("/consultations/{consultation_id}/microphone/stop")
async def microphone_stop(request: Request, consultation_id: str) -> dict[str, Any]:
    consultation = _consultation(request, consultation_id)
    capture = getattr(consultation, "_microphone", None)
    if capture is not None:
        capture.stop()
    transcriber = getattr(consultation, "_transcriber", None)
    if transcriber is not None:
        transcriber.stop()
    consultation.emit("microphone_stopped")
    return {"stopped": True}


# ---------------------------------------------------------------------------
# websocket
# ---------------------------------------------------------------------------


@websocket_router.websocket("/ws/{consultation_id}")
async def websocket_endpoint(websocket: WebSocket, consultation_id: str) -> None:
    await websocket.accept()
    ctx: AppContext = websocket.app.state.ctx
    consultation = ctx.manager.get(consultation_id)
    if consultation is None:
        await websocket.send_json({"type": "error", "payload": {"error": f"unknown consultation {consultation_id}"}})
        await websocket.close()
        return

    queue = ctx.bus.subscribe()
    await websocket.send_json(
        {"type": "snapshot", "seq": 0, "at": time.time(), "payload": consultation.snapshot().model_dump(mode="json")}
    )
    try:
        while True:
            event = await queue.get()
            await websocket.send_text(json.dumps(event.envelope(), default=str))
    except WebSocketDisconnect:
        pass
    except Exception:  # pragma: no cover - transport errors
        pass
    finally:
        ctx.bus.unsubscribe(queue)
