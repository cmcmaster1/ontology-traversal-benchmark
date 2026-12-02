"""Evidence retrieval: Jev-gated, code-retrieved, never fabricated."""

from backend.evidence.acr import AcrGuideline, AcrGuidelineSource, AcrIndex
from backend.evidence.mcp import (
    McpClient,
    McpConfig,
    McpEvidenceSource,
    McpServerSpec,
    ToolBinding,
    build_mcp_sources,
    records_from_pubmed_markdown,
    records_from_structured,
)
from backend.evidence.models import (
    KIND_LABELS,
    EvidenceAssessment,
    EvidenceBundle,
    EvidenceRecord,
    SourceKind,
    build_query,
)
from backend.evidence.retriever import EvidenceCache, EvidenceRetriever, clinical_terms_from_answer
from backend.evidence.sources import (
    EuropePmcSource,
    EvidenceRouter,
    EvidenceSource,
    LocalCorpusSource,
    NullSource,
    OpenFdaLabelSource,
    build_router,
)

__all__ = [
    "AcrGuideline",
    "AcrGuidelineSource",
    "AcrIndex",
    "KIND_LABELS",
    "EuropePmcSource",
    "EvidenceAssessment",
    "EvidenceBundle",
    "EvidenceCache",
    "EvidenceRecord",
    "EvidenceRouter",
    "EvidenceRetriever",
    "EvidenceSource",
    "McpClient",
    "McpConfig",
    "McpEvidenceSource",
    "McpServerSpec",
    "McpServerSpec",
    "ToolBinding",
    "LocalCorpusSource",
    "NullSource",
    "OpenFdaLabelSource",
    "SourceKind",
    "build_mcp_sources",
    "build_router",
    "clinical_terms_from_answer",
    "records_from_pubmed_markdown",
    "records_from_structured",
    "build_query",
]
