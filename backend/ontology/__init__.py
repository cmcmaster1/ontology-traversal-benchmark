"""Ontology package: reasoning workflow plus a MeSH-anchored disease space."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from backend.ontology.disease_spec import build_disease_ontology
from backend.ontology.mesh import MeshCache
from backend.ontology.models import (
    DiseaseFamily,
    DiseaseNode,
    DiseaseOntology,
    ReasoningNode,
    ReasoningOntology,
)
from backend.ontology.search import (
    BeamCandidate,
    BeamSearchResult,
    ChoiceRecord,
    beam_search,
    greedy_search,
    subtree,
)

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(__file__).resolve().parent


class OntologyRegistry:
    """Loads and holds the pinned ontologies used by the demo."""

    def __init__(
        self,
        reasoning: ReasoningOntology,
        diseases: DiseaseOntology,
        mesh: MeshCache | None,
        *,
        mesh_source: str,
    ) -> None:
        self.reasoning = reasoning
        self.diseases = diseases
        self.mesh = mesh
        self.mesh_source = mesh_source

    @property
    def mesh_available(self) -> bool:
        return self.mesh is not None

    @classmethod
    def load(cls, directory: Path | None = None) -> OntologyRegistry:
        directory = directory or DEFAULT_DIR

        reasoning_path = directory / "reasoning.yaml"
        reasoning_payload = yaml.safe_load(reasoning_path.read_text())
        for node_id, node in (reasoning_payload.get("nodes") or {}).items():
            node.setdefault("id", node_id)
        reasoning = ReasoningOntology.model_validate(reasoning_payload)

        diseases_path = directory / "disease_demo.yaml"
        mesh_path = directory / "mesh_subset.json"

        mesh: MeshCache | None = None
        mesh_source = "unavailable"
        if mesh_path.exists():
            try:
                mesh = MeshCache.load(mesh_path)
                mesh_source = f"pinned subset, MeSH {mesh.release}"
            except (OSError, ValueError, KeyError) as error:  # pragma: no cover - defensive
                logger.warning("could not load pinned MeSH subset: %s", error)

        if diseases_path.exists():
            diseases = DiseaseOntology.model_validate(yaml.safe_load(diseases_path.read_text()))
        else:
            if mesh is None:
                raise RuntimeError(
                    "disease_demo.yaml is missing and no pinned MeSH cache is available; "
                    "run scripts/fetch_mesh.py && scripts/gen_disease_ontology.py"
                )
            diseases = build_disease_ontology(mesh)
            mesh_source = f"rebuilt from {mesh.source}"

        return cls(reasoning=reasoning, diseases=diseases, mesh=mesh, mesh_source=mesh_source)

    def reasoning_node(self, node_id: str) -> ReasoningNode:
        return self.reasoning.node(node_id)

    def disease_tree(self) -> dict[str, object]:
        return self.diseases.to_tree()

    def mesh_tree(self) -> dict[str, object]:
        if self.mesh is None:
            raise RuntimeError("MeSH cache is not available")
        return self.mesh.to_tree()


__all__ = [
    "BeamCandidate",
    "BeamSearchResult",
    "ChoiceRecord",
    "DiseaseFamily",
    "DiseaseNode",
    "DiseaseOntology",
    "MeshCache",
    "OntologyRegistry",
    "ReasoningNode",
    "ReasoningOntology",
    "beam_search",
    "greedy_search",
    "subtree",
]
