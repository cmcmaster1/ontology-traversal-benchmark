"""Ontology models.

Two separate ontologies are kept deliberately distinct:

* the **reasoning ontology** - *how* to think through a clinical question, and
* the **disease ontology** - the candidate space, anchored to MeSH 2026.

Keeping them apart means the reasoning workflow is reviewable and stable while
the candidate space can be swapped or expanded independently.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

ReasoningQuestionType = Literal["choice", "noul", "score", "fanout", "pipeline", "retrieval"]


class ReasoningNode(BaseModel):
    id: str
    description: str
    question_type: ReasoningQuestionType = "choice"
    instructions: str | dict[str, Any] | None = None
    criteria: dict[str, Any] | list[Any] | None = None
    children: list[str] = Field(default_factory=list)
    consumes: list[str] = Field(default_factory=list)
    produces: list[str] = Field(default_factory=list)


class ReasoningOntology(BaseModel):
    version: str
    root: str
    nodes: dict[str, ReasoningNode] = Field(default_factory=dict)

    def node(self, node_id: str) -> ReasoningNode:
        if node_id not in self.nodes:
            raise KeyError(f"unknown reasoning node {node_id}")
        return self.nodes[node_id]

    def children_of(self, node_id: str) -> list[ReasoningNode]:
        return [self.nodes[child] for child in self.node(node_id).children]

    def path_to(self, node_id: str) -> list[str]:
        parents: dict[str, str] = {}
        for node in self.nodes.values():
            for child in node.children:
                parents.setdefault(child, node.id)
        path = [node_id]
        while path[-1] in parents:
            path.append(parents[path[-1]])
        return list(reversed(path))


class DiseaseNode(BaseModel):
    id: str
    name: str
    family: str
    mesh_ui: str | None = None
    mesh_tree_numbers: list[str] = Field(default_factory=list)
    summary: str = ""
    typical_presentation: str = ""
    supporting_features: list[str] = Field(default_factory=list)
    contradicting_features: list[str] = Field(default_factory=list)
    discriminator_features: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)

    @property
    def label(self) -> str:
        return self.name


class DiseaseFamily(BaseModel):
    id: str
    name: str
    mesh_category: str | None = None
    summary: str = ""
    children: list[str] = Field(default_factory=list)


class DiseaseOntology(BaseModel):
    version: str
    source: str
    mesh_release: str | None = None
    families: list[DiseaseFamily] = Field(default_factory=list)
    diseases: dict[str, DiseaseNode] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_diseases(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("diseases"), list):
            data = dict(data)
            data["diseases"] = {
                entry["id"]: entry for entry in data["diseases"] if isinstance(entry, dict) and entry.get("id")
            }
        return data

    def family(self, family_id: str) -> DiseaseFamily:
        for family in self.families:
            if family.id == family_id:
                return family
        raise KeyError(f"unknown disease family {family_id}")

    def diseases_in_family(self, family_id: str) -> list[DiseaseNode]:
        family = self.family(family_id)
        return [self.diseases[child] for child in family.children if child in self.diseases]

    def disease(self, disease_id: str) -> DiseaseNode:
        if disease_id not in self.diseases:
            raise KeyError(f"unknown disease {disease_id}")
        return self.diseases[disease_id]

    def search(self, term: str) -> list[DiseaseNode]:
        needle = term.strip().lower()
        if not needle:
            return []
        matches = [
            disease
            for disease in self.diseases.values()
            if needle in disease.name.lower() or any(needle in alias.lower() for alias in self._aliases(disease))
        ]
        return matches

    @staticmethod
    def _aliases(disease: DiseaseNode) -> list[str]:
        aliases = [disease.id.replace("_", " ")]
        aliases.extend(disease.mesh_tree_numbers)
        if disease.mesh_ui:
            aliases.append(disease.mesh_ui)
        return aliases

    def to_tree(self) -> dict[str, Any]:
        """Nested family -> disease tree for hierarchical traversal."""

        tree: dict[str, Any] = {}
        for family in self.families:
            tree[family.name] = {
                self.diseases[child].name: {}
                for child in family.children
                if child in self.diseases
            }
        return tree

    def to_id_tree(self) -> dict[str, Any]:
        """Tree keyed by stable ids, for traversal where ids must not change."""

        return {
            family.id: {child: {} for child in family.children if child in self.diseases}
            for family in self.families
        }

    def family_criteria(self) -> dict[str, str]:
        return {family.id: f"{family.name} - {family.summary}" for family in self.families}

    def disease_criteria(self, family_id: str) -> dict[str, str]:
        return {
            disease.id: f"{disease.name} - {disease.summary}"
            for disease in self.diseases_in_family(family_id)
        }

    def label_for(self, node_id: str) -> str:
        if node_id in self.diseases:
            return self.diseases[node_id].name
        for family in self.families:
            if family.id == node_id:
                return family.name
        return node_id.replace("_", " ")
