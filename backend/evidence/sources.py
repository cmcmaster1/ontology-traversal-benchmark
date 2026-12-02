"""Retrieval sources.

Each source is a small adapter over a public service (or a local directory). They
are deliberately interchangeable and individually optional: if one is unreachable
or disabled the others still work, and if none are reachable the application
reports that no external evidence was retrieved rather than fabricating any.

No source returns anything the service did not actually return. Citations are
assembled from real metadata in `models.EvidenceRecord.citation`.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from backend.evidence.models import EvidenceRecord, SourceKind

logger = logging.getLogger(__name__)

EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"

# Publication-type filters. Guidelines are what a clinician actually wants when
# they ask "what does the guidance say", so they are a separate branch rather than
# being left to a general relevance ranking.
PUB_TYPE_FILTERS: dict[str, str] = {
    "guideline": '(PUB_TYPE:"Guideline" OR PUB_TYPE:"Practice Guideline")',
    "systematic_review": '(PUB_TYPE:"Systematic Review" OR PUB_TYPE:"Meta-Analysis")',
    "trial": '(PUB_TYPE:"Randomized Controlled Trial" OR PUB_TYPE:"Clinical Trial")',
    "review": '(PUB_TYPE:"Review")',
}


@runtime_checkable
class EvidenceSource(Protocol):
    name: str
    kinds: frozenset[str]

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]: ...

    async def aclose(self) -> None: ...

    @property
    def available(self) -> bool: ...


class EuropePmcSource:
    """Europe PMC: guidelines, systematic reviews, trials, reviews.

    Free, no API key required.
    """

    name = "europepmc"
    kinds = frozenset({"guideline", "systematic_review", "trial", "review"})

    def __init__(self, *, timeout_s: float = 12.0, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))
        self._owns_client = client is None
        self._available = True
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        pub_type = PUB_TYPE_FILTERS.get(kind)
        full_query = f"({query}) AND {pub_type}" if pub_type else query
        params = {
            "query": full_query,
            "format": "json",
            "pageSize": str(max(1, min(limit, 10))),
            "resultType": "core",
        }
        try:
            response = await self._client.get(EUROPEPMC_SEARCH, params=params)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            self._last_error = str(error)
            logger.info("europepmc retrieval failed: %s", error)
            return []

        records: list[EvidenceRecord] = []
        for item in (payload.get("resultList") or {}).get("result") or []:
            pmid = str(item.get("pmid")) if item.get("pmid") else None
            doi = str(item.get("doi")) if item.get("doi") else None
            identifier = f"epmc:{pmid or doi or item.get('id', '')}"
            journal_info = item.get("journalInfo") or {}
            journal = ((journal_info.get("journal") or {}).get("title")) or None
            year = None
            if journal_info.get("yearOfPublication"):
                try:
                    year = int(journal_info["yearOfPublication"])
                except (TypeError, ValueError):
                    year = None
            records.append(
                EvidenceRecord(
                    id=identifier,
                    source=self.name,
                    kind=SourceKind(kind),
                    title=(item.get("title") or "").strip().rstrip("."),
                    abstract=(item.get("abstractText") or None),
                    authors=item.get("authorString") or None,
                    journal=journal,
                    year=year,
                    pmid=pmid,
                    doi=doi,
                    url=f"https://europepmc.org/article/MED/{pmid}" if pmid else None,
                    query=query,
                )
            )
        self._last_error = None
        return records


class OpenFdaLabelSource:
    """openFDA approved product information, for medication-safety questions.

    Free, no API key required. Returns label sections verbatim.
    """

    name = "openfda"
    kinds = frozenset({"drug_label"})

    def __init__(self, *, timeout_s: float = 12.0, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))
        self._owns_client = client is None
        self._available = True
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        del kind
        # Prefer systemic formulations. Without the route filter the first hits for a
        # generic name are often ophthalmic or topical products, which are irrelevant
        # to a systemic safety question and are correctly rejected downstream.
        attempts = [
            f'openfda.generic_name:"{query}" AND openfda.route:"ORAL"',
            f'openfda.generic_name:"{query}"',
        ]
        payload: dict | None = None
        last_error: str | None = None
        for search in attempts:
            try:
                response = await self._client.get(
                    OPENFDA_LABEL, params={"search": search, "limit": str(max(1, min(limit, 5)))}
                )
                response.raise_for_status()
                candidate = response.json()
            except (httpx.HTTPError, ValueError) as error:
                last_error = str(error)
                continue
            if candidate.get("results"):
                payload = candidate
                break
        if payload is None:
            self._last_error = last_error or "no results"
            if last_error:
                logger.info("openfda retrieval failed: %s", last_error)
            return []

        records: list[EvidenceRecord] = []
        for item in payload.get("results") or []:
            openfda = item.get("openfda") or {}
            brand = (openfda.get("brand_name") or [None])[0]
            generic = (openfda.get("generic_name") or [query])[0]
            sections: list[str] = []
            for field, label in (
                ("boxed_warning", "Boxed warning"),
                ("warnings", "Warnings"),
                ("contraindications", "Contraindications"),
                ("drug_interactions", "Drug interactions"),
            ):
                values = item.get(field)
                if values:
                    text = " ".join(str(value) for value in values)
                    sections.append(f"{label}: {text[:900]}")
            if not sections:
                continue
            records.append(
                EvidenceRecord(
                    id=f"openfda:{openfda.get('spl_id', [generic])[0]}",
                    source=self.name,
                    kind=SourceKind.drug_label,
                    title=f"{brand or generic} — approved product information",
                    abstract="\n\n".join(sections),
                    journal="openFDA",
                    url=f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:%22{generic}%22",
                    query=query,
                )
            )
        self._last_error = None
        return records


class LocalCorpusSource:
    """A local directory of guideline or protocol text files.

    Lets a service drop in its own documents so evidence retrieval works with no
    network at all. Files are searched by keyword overlap; the matched file is
    returned as a record with its own metadata.
    """

    name = "local"
    kinds = frozenset({"local_protocol", "guideline"})

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._available = directory.exists()
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def aclose(self) -> None:
        return None

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        if not self._available:
            return []
        terms = {token for token in query.lower().split() if len(token) > 3}
        if not terms:
            return []

        scored: list[tuple[int, Path]] = []
        for path in sorted(self._directory.glob("**/*")):
            if path.suffix.lower() not in {".md", ".txt", ".yaml", ".yml"} or not path.is_file():
                continue
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            lowered = text.lower()
            score = sum(lowered.count(term) for term in terms)
            if score:
                scored.append((score, path))

        scored.sort(reverse=True)
        records: list[EvidenceRecord] = []
        for _score, path in scored[: max(1, limit)]:
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            title = _first_heading(text) or path.stem.replace("_", " ").title()
            records.append(
                EvidenceRecord(
                    id=f"local:{path.name}",
                    source=self.name,
                    kind=SourceKind(kind if kind in self.kinds else "local_protocol"),
                    title=title,
                    abstract=text[:4000],
                    journal="Local corpus",
                    url=str(path),
                    query=query,
                )
            )
        return records


class NullSource:
    """No retrieval available. Exists so the application can say so honestly."""

    name = "none"
    kinds: frozenset[str] = frozenset()

    @property
    def available(self) -> bool:
        return False

    @property
    def last_error(self) -> str | None:
        return "no evidence source configured"

    async def aclose(self) -> None:
        return None

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        del query, kind, limit
        return []


def _first_heading(text: str) -> str | None:
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


class EvidenceRouter:
    """Dispatches a source-kind request to whichever sources support it."""

    def __init__(self, sources: list[EvidenceSource], priority: dict[str, float] | None = None) -> None:
        self._sources = sources
        self._priority = priority or {}

    def priority_for(self, source: str) -> float:
        return float(self._priority.get(source, 0.0))

    @property
    def available_sources(self) -> list[str]:
        return [source.name for source in self._sources if source.available]

    @property
    def available_kinds(self) -> list[str]:
        kinds: set[str] = set()
        for source in self._sources:
            if source.available:
                kinds.update(source.kinds)
        return sorted(kinds)

    def source_names_for(self, kind: str) -> list[str]:
        return [source.name for source in self._sources if source.available and kind in source.kinds]

    @property
    def any_available(self) -> bool:
        return any(source.available for source in self._sources)

    async def search(self, kind: str, query: str, limit: int) -> tuple[list[EvidenceRecord], float]:
        started = time.perf_counter()
        records: list[EvidenceRecord] = []
        for source in self._sources:
            if not source.available or kind not in source.kinds:
                continue
            if len(records) >= limit:
                break
            records.extend(await source.search(query, kind, limit - len(records)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # Deduplicate by identifier, preserving source order (most authoritative first),
        # and stamp the configured source-priority prior onto each record.
        seen: set[str] = set()
        unique: list[EvidenceRecord] = []
        for record in records:
            if record.id in seen:
                continue
            seen.add(record.id)
            record.priority_boost = self.priority_for(record.source)
            unique.append(record)
        return unique[:limit], elapsed_ms

    async def aclose(self) -> None:
        for source in self._sources:
            await source.aclose()


def build_router(settings: object) -> EvidenceRouter:
    """Construct the router from settings.

    Sources that are disabled or unavailable are skipped; if none remain, a
    NullSource is used so the application can state plainly that no external
    evidence was retrieved.
    """

    sources: list[EvidenceSource] = []

    # ACR first: it is the authoritative rheumatology guideline body and its index is
    # condition-matched, so it answers rheumatology guideline questions with far higher
    # precision than a literature search. It returns nothing for conditions it has not
    # published guidance on, and the sources below then answer.
    if getattr(settings, "evidence_acr_enabled", True):
        from backend.evidence.acr import AcrGuidelineSource

        acr = AcrGuidelineSource()
        if acr.available:
            sources.append(acr)

    local_dir = getattr(settings, "evidence_local_dir", None)
    if local_dir and Path(local_dir).exists():
        sources.append(LocalCorpusSource(Path(local_dir)))

    # MCP servers first: they are the preferred integration surface, and a binding
    # only covers the kinds it declares, so kind-specific routes still fall through
    # to the adapters below.
    if getattr(settings, "evidence_mcp_enabled", False):
        from backend.evidence.mcp import McpConfig, build_mcp_sources

        config = McpConfig.load(Path(settings.evidence_mcp_config))
        sources.extend(build_mcp_sources(config))

    if getattr(settings, "evidence_online", False):
        timeout = float(getattr(settings, "evidence_timeout_s", 12.0))
        sources.append(EuropePmcSource(timeout_s=timeout))
        sources.append(OpenFdaLabelSource(timeout_s=timeout))

    if not sources:
        sources.append(NullSource())

    # A deployment may declare a source authoritative for a kind. The ACR is the
    # rheumatology guideline body, so its index outranks a general literature hit when
    # a condition matches. The prior is small: a clearly better literature result still
    # wins, and the boost is reported on the assessment.
    priority: dict[str, float] = {}
    for item in str(getattr(settings, "evidence_source_priority", "") or "").split(","):
        if ":" not in item:
            continue
        name, _, value = item.partition(":")
        try:
            priority[name.strip()] = float(value)
        except ValueError:
            continue
    if not priority:
        priority = {"acr": 0.15}
    return EvidenceRouter(sources, priority)
