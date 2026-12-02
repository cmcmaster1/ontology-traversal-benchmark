"""Evidence retrieval, gated and ranked by Jev.

The retrieval itself is ordinary code calling public services. What makes this
fit the architecture is that **Jev decides the parts that are judgments**:

1. does answering this question actually need information from outside the patient
   state, or is the state sufficient? (Noul)
2. if so, what *kind* of source would settle it — a guideline, a systematic review,
   a trial, approved product information, a local protocol? (Choice)
3. once passages are retrieved, does each one actually address this question, and
   does it apply to *this* patient? (batched Nouls)

Everything else — building the query, calling the service, assembling citations — is
code, so no reference can be invented. If retrieval is unavailable the bundle records
that plainly and the answer is unchanged.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.evidence.models import (
    EvidenceAssessment,
    EvidenceBundle,
    EvidenceRecord,
    SourceKind,
    build_query,
    key_point,
    record_key,
)
from backend.evidence.sources import EvidenceRouter
from backend.obs.metrics import STAGE_EVIDENCE, Metrics
from backend.typesafe.client import JevEngine
from backend.typesafe.questions import (
    evidence_applicability_question,
    evidence_kind_question,
    evidence_needed_question,
    evidence_relevance_question,
)
from backend.typesafe.thresholds import Thresholds

logger = logging.getLogger(__name__)

EVIDENCE_NEEDED_ID = "evidence.needed"
EVIDENCE_KIND_ID = "evidence.kind"


class EvidenceCache:
    def __init__(self, *, max_entries: int = 128, ttl_seconds: float = 3600.0) -> None:
        self._entries: dict[str, tuple[float, list[EvidenceRecord]]] = {}
        self._max = max_entries
        self._ttl = ttl_seconds

    def get(self, key: str) -> list[EvidenceRecord] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, records = entry
        if time.time() - stored_at > self._ttl:
            self._entries.pop(key, None)
            return None
        return records

    def put(self, key: str, records: list[EvidenceRecord]) -> None:
        if len(self._entries) >= self._max:
            oldest = min(self._entries, key=lambda item: self._entries[item][0])
            self._entries.pop(oldest, None)
        self._entries[key] = (time.time(), records)

    def clear(self) -> None:
        self._entries.clear()

    @property
    def size(self) -> int:
        return len(self._entries)


class EvidenceRetriever:
    def __init__(
        self,
        engine: JevEngine,
        router: EvidenceRouter,
        thresholds: Thresholds,
        *,
        metrics: Metrics | None = None,
        cache: EvidenceCache | None = None,
        enabled: bool = True,
    ) -> None:
        self._engine = engine
        self._router = router
        self._thresholds = thresholds
        self._metrics = metrics
        self._cache = cache or EvidenceCache()
        self._enabled = enabled
        self._last_error: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def available(self) -> bool:
        return self._router.any_available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def cache(self) -> EvidenceCache:
        return self._cache

    async def retrieve(
        self,
        state: dict,
        *,
        question: str,
        diagnoses: list[str] | None = None,
        medications: list[str] | None = None,
        intent: str | None = None,
        allow: bool = True,
    ) -> EvidenceBundle:
        """Decide, retrieve, and rank evidence for one question."""

        if not self._enabled or not allow:
            return EvidenceBundle(
                requested=False,
                available_sources=self._router.available_sources,
                notes=["Evidence retrieval is disabled for this answer."],
            )

        started = time.perf_counter()
        answers = await self._engine.ask(
            state,
            {
                EVIDENCE_NEEDED_ID: evidence_needed_question(),
                EVIDENCE_KIND_ID: evidence_kind_question(),
            },
        )
        jev_latency = answers.latency_ms

        needed = answers.noul(EVIDENCE_NEEDED_ID, 0.0)
        kind = answers.choice(EVIDENCE_KIND_ID) or "none"
        kind_source = "jev"

        # A known rule, kept in code: a question about whether a named medicine is
        # safe, contraindicated, or interacting is answered by that medicine's
        # approved product information. Jev is not always consistent between
        # `guideline` and `drug_label` for these, and the correct source is not a
        # judgment call.
        if intent == "medication_safety" and medications:
            if kind != "drug_label":
                kind_source = "rule"
            kind = "drug_label"
        bundle = EvidenceBundle(
            requested=needed >= self._thresholds.evidence_needed_threshold,
            source_kind=SourceKind(kind) if kind in SourceKind._value2member_map_ else None,
            kind_source=kind_source,
            available_sources=self._router.available_sources,
            jev_latency_ms=jev_latency,
            simulated=answers.simulated,
        )

        if not bundle.requested or kind == "none":
            bundle.latency_ms = (time.perf_counter() - started) * 1000.0
            bundle.notes.append(
                f"External evidence not requested (Jev {needed:.2f} < {self._thresholds.evidence_needed_threshold:.2f})."
            )
            self._record(bundle)
            return bundle

        if not self._router.any_available:
            bundle.latency_ms = (time.perf_counter() - started) * 1000.0
            bundle.notes.append(
                "External sources are unavailable, so no evidence was retrieved. "
                "No reference has been invented to fill the gap."
            )
            self._record(bundle)
            return bundle

        query = build_query(kind, diagnoses=diagnoses, medications=medications, intent=intent)
        if not query:
            bundle.latency_ms = (time.perf_counter() - started) * 1000.0
            bundle.notes.append("No clinical search terms could be derived for this question.")
            self._record(bundle)
            return bundle
        bundle.query = query

        cache_key = record_key(kind, query)
        records = self._cache.get(cache_key)
        if records is None:
            try:
                records, retrieval_ms = await self._router.search(
                    kind, query, self._thresholds.evidence_max_records
                )
            except Exception as error:  # pragma: no cover - defensive
                self._last_error = str(error)
                logger.info("evidence retrieval failed: %s", error)
                records, retrieval_ms = [], 0.0
            self._cache.put(cache_key, records)
        else:
            retrieval_ms = 0.0
        bundle.retrieval_ms = retrieval_ms
        bundle.records_retrieved = len(records)

        if not records:
            bundle.latency_ms = (time.perf_counter() - started) * 1000.0
            bundle.notes.append(
                f"No {kind.replace('_', ' ')} records were found for this question. "
                "Nothing was retrieved, so nothing is cited."
            )
            self._record(bundle)
            return bundle

        assessments, assess_latency = await self._rank(state, question, query, records)
        bundle.jev_latency_ms += assess_latency
        bundle.assessments = assessments
        bundle.latency_ms = (time.perf_counter() - started) * 1000.0

        if not assessments:
            bundle.notes.append(
                "Retrieved records were assessed as not addressing this question, so none are shown."
            )
        else:
            bundle.notes.append(
                f"{len(assessments)} of {len(records)} retrieved "
                f"{kind.replace('_', ' ')} record(s) were assessed as relevant."
            )
        bundle.notes.append("External public material for clinician review; not patient data and not a recommendation.")
        self._record(bundle)
        return bundle

    async def _rank(
        self, state: dict, question: str, query: str, records: list[EvidenceRecord]
    ) -> tuple[list[EvidenceAssessment], float]:
        candidates = records[: self._thresholds.evidence_max_records]
        questions: dict[str, Any] = {}
        for record in candidates:
            questions[f"evidence.relevance.{record.id}"] = evidence_relevance_question(question, record)
            questions[f"evidence.applicability.{record.id}"] = evidence_applicability_question(question, record)
        if not questions:
            return [], 0.0

        outcome = await self._engine.ask(state, questions)
        assessments: list[EvidenceAssessment] = []
        for record in candidates:
            relevance = outcome.noul(f"evidence.relevance.{record.id}", 0.0)
            if relevance < self._thresholds.evidence_relevance_threshold:
                continue
            applicability_answer = outcome.answer(f"evidence.applicability.{record.id}")
            applicability = None
            if applicability_answer is not None and applicability_answer.score is not None:
                # Scores run 0-2 on this three-level rubric; normalise to 0-1.
                applicability = min(1.0, max(0.0, applicability_answer.score / 2.0))
            assessments.append(
                EvidenceAssessment(
                    record_id=record.id,
                    relevance=relevance,
                    applicability=applicability,
                    key_point=key_point(record, query),
                    citation=record.citation,
                    title=record.title,
                    url=record.url,
                    source=record.source,
                    kind=str(record.kind),
                    journal=record.journal,
                    year=record.year,
                    pmid=record.pmid,
                    doi=record.doi,
                    excerpt=record.excerpt(),
                    document_url=record.document_url,
                    priority_boost=record.priority_boost,
                )
            )
        # Order by judged relevance plus the declared source prior. Both are reported,
        # so a source leading on its prior rather than on relevance is visible.
        assessments.sort(key=lambda item: (item.relevance + item.priority_boost), reverse=True)
        return assessments, outcome.latency_ms

    def _record(self, bundle: EvidenceBundle) -> None:
        if self._metrics is None:
            return
        self._metrics.record(
            STAGE_EVIDENCE,
            duration_ms=bundle.latency_ms,
            requested=bundle.requested,
            kind=str(bundle.source_kind) if bundle.source_kind else None,
            retrieved=bundle.records_retrieved,
            surfaced=len(bundle.assessments),
            retrieval_ms=bundle.retrieval_ms,
            jev_latency_ms=bundle.jev_latency_ms,
            available_sources=bundle.available_sources,
        )

    async def aclose(self) -> None:
        await self._router.aclose()


def clinical_terms_from_answer(answer: Any, limit: int = 4) -> tuple[list[str], list[str]]:
    """(diagnoses, medications) derived from the answer and its state.

    Clinical content only: no patient identifiers reach the query.
    """

    diagnoses = [candidate.name for candidate in (answer.candidates or [])[:limit]]
    return diagnoses, []
