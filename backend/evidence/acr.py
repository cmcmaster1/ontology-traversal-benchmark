"""ACR clinical practice guidelines.

The American College of Rheumatology publishes its clinical practice guidelines as a
server-rendered listing with no public API. This source searches a **pinned index of
metadata** built by ``scripts/fetch_acr_guidelines.py``: condition, official ACR page,
official document locations, and journal references.

Two deliberate decisions:

* **No guideline content is mirrored.** The source returns where the authoritative
  document is, not a copy of it. Retrieved records carry the ACR page and the official
  PDF location so a clinician reads the document the college published.
* **Matching is curated, not fuzzy.** Each guideline carries clinician-reviewed
  synonyms. Where the ACR has published no guideline for a condition — polymyalgia
  rheumatica and giant cell arteritis are not in the current list — this source returns
  nothing and the literature sources answer instead. Fuzzily attaching an unrelated
  guideline to a condition would be worse than returning no result.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from backend.evidence.models import EvidenceRecord, SourceKind

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PATH = Path(__file__).resolve().parent / "acr_guidelines.yaml"


class AcrGuideline(BaseModel):
    id: str
    condition: str
    name: str = ""
    url: str
    documents: list[str] = Field(default_factory=list)
    primary_document: str | None = None
    year: int | None = None
    years: list[int] = Field(default_factory=list)
    journals: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    summary: str | None = None

    @property
    def citation(self) -> str:
        parts = ["American College of Rheumatology"]
        if self.year:
            parts.append(f"{self.year} guideline")
        if self.journals:
            parts.append(self.journals[0])
        return " · ".join(parts)


class AcrIndex(BaseModel):
    version: str = "unknown"
    source: str = "https://rheumatology.org/clinical-practice-guidelines"
    note: str = ""
    guidelines: list[AcrGuideline] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> AcrIndex:
        target = path or DEFAULT_INDEX_PATH
        if not target.exists():
            return cls()
        return cls.model_validate(yaml.safe_load(target.read_text()) or {})

    def by_id(self, guideline_id: str) -> AcrGuideline | None:
        return next((item for item in self.guidelines if item.id == guideline_id), None)

    def match(self, query: str, *, limit: int = 3) -> list[tuple[AcrGuideline, float]]:
        """Score guidelines against a query using curated synonyms.

        Scoring favours longer, more specific synonym matches so that "juvenile
        idiopathic arthritis" beats a bare "arthritis" hit.
        """

        normalized = " ".join(query.lower().split())
        if not normalized:
            return []
        padded = f" {normalized} "

        scored: list[tuple[AcrGuideline, float]] = []
        for guideline in self.guidelines:
            best = 0.0
            terms = [guideline.condition.lower(), *(synonym.lower() for synonym in guideline.synonyms)]
            for term in terms:
                if not term:
                    continue
                # Word-boundary match so "oa" does not match inside "tofacitinib".
                if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", padded):
                    # Longer matches are more specific; a whole-phrase hit scores highest.
                    best = max(best, min(1.0, 0.4 + len(term) / 30.0))
            if best:
                scored.append((guideline, round(best, 3)))

        scored.sort(key=lambda item: (-item[1], item[0].condition))
        return scored[:limit]


class AcrGuidelineSource:
    """An EvidenceSource over the pinned ACR guideline index."""

    name = "acr"
    kinds = frozenset({"guideline", "local_protocol"})

    def __init__(self, index_path: Path | None = None, *, index: AcrIndex | None = None) -> None:
        self._index = index if index is not None else AcrIndex.load(index_path)
        self._available = bool(self._index.guidelines)
        self._last_error: str | None = None
        self._last_match_at: float = 0.0

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def index(self) -> AcrIndex:
        return self._index

    async def aclose(self) -> None:
        return None

    async def search(self, query: str, kind: str, limit: int) -> list[EvidenceRecord]:
        del kind
        if not self._available:
            return []
        matches = self._index.match(query, limit=max(1, limit))
        if not matches:
            # No ACR guideline covers this condition. Returning nothing is the correct
            # behaviour: another source answers, or the clinician is told nothing was
            # found.
            self._last_error = None
            return []

        self._last_match_at = time.time()
        self._last_error = None
        records: list[EvidenceRecord] = []
        for guideline, score in matches:
            records.append(
                EvidenceRecord(
                    id=f"acr:{guideline.id}",
                    source=self.name,
                    kind=SourceKind.guideline,
                    title=f"ACR clinical practice guideline: {guideline.condition}",
                    abstract=guideline.summary,
                    authors="American College of Rheumatology",
                    journal=guideline.journals[0] if guideline.journals else "American College of Rheumatology",
                    year=guideline.year,
                    url=guideline.url,
                    document_url=guideline.primary_document,
                    query=query,
                )
            )
            del score
        return records

    async def conditions(self) -> list[dict[str, object]]:
        """The indexed guideline conditions, for the ontology/UI to expose."""

        return [
            {
                "id": guideline.id,
                "condition": guideline.condition,
                "year": guideline.year,
                "url": guideline.url,
                "synonyms": guideline.synonyms,
            }
            for guideline in self._index.guidelines
        ]
