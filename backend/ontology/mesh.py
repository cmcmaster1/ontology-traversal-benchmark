"""MeSH 2026 loader.

MeSH is a DAG: one descriptor can appear under several tree-number paths. This
module preserves every official tree-number path rather than picking one parent,
which matters when a disease legitimately sits under two branches.

The demo ships a pinned subset (``mesh_subset.json``) so it runs offline. Run
``scripts/fetch_mesh.py`` to download the full 2026 release and rebuild the
cache.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

MESH_RELEASE = "2026"
MESH_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.zip"
MESH_ARCHIVE_MEMBER = "desc2026.xml"

MESH_CATEGORIES: dict[str, str] = {
    "A": "Anatomy",
    "B": "Organisms",
    "C": "Diseases",
    "D": "Chemicals and Drugs",
    "E": "Analytical, Diagnostic and Therapeutic Techniques, and Equipment",
    "F": "Psychiatry and Psychology",
    "G": "Phenomena and Processes",
    "H": "Disciplines and Occupations",
    "I": "Anthropology, Education, Sociology, and Social Phenomena",
    "J": "Technology, Industry, and Agriculture",
    "K": "Humanities",
    "L": "Information Science",
    "M": "Named Groups",
    "N": "Health Care",
    "V": "Publication Characteristics",
    "Z": "Geographicals",
}


@dataclass(frozen=True)
class MeshDescriptor:
    ui: str
    name: str
    tree_numbers: tuple[str, ...] = ()
    scope_note: str | None = None

    @property
    def category(self) -> str | None:
        if not self.tree_numbers:
            return None
        return self.tree_numbers[0][0]

    @property
    def paths(self) -> list[tuple[str, ...]]:
        return [tuple(tree_number.split(".")) for tree_number in self.tree_numbers]


class MeshCache:
    """A pinned, offline-friendly view over the MeSH release actually used."""

    def __init__(self, release: str, descriptors: dict[str, MeshDescriptor], source: str) -> None:
        self.release = release
        self._by_ui = descriptors
        self._by_name = {descriptor.name.lower(): descriptor for descriptor in descriptors.values()}
        self.source = source

    def __len__(self) -> int:
        return len(self._by_ui)

    def by_ui(self, ui: str) -> MeshDescriptor | None:
        return self._by_ui.get(ui)

    def find(self, name: str) -> MeshDescriptor | None:
        return self._by_name.get(name.strip().lower())

    def all(self) -> Iterator[MeshDescriptor]:
        return iter(self._by_ui.values())

    def to_tree(self) -> dict[str, object]:
        """Nested category -> ... -> descriptor tree, expanding every DAG path.

        MeSH is a DAG, so a descriptor with several tree numbers appears under
        every one of its official paths.
        """

        name_by_tree_number: dict[str, str] = {}
        for descriptor in self.all():
            for tree_number in descriptor.tree_numbers:
                name_by_tree_number.setdefault(tree_number, descriptor.name)

        tree: dict[str, object] = {}
        for descriptor in self.all():
            for path in descriptor.paths:
                if not path or path[0][0] not in MESH_CATEGORIES:
                    continue
                prefix = path[0][0]
                node: dict[str, object] = tree.setdefault(
                    f"{prefix} {MESH_CATEGORIES[prefix]}", {}
                )
                for index in range(len(path)):
                    tree_number = ".".join(path[: index + 1])
                    label = f"{tree_number} {name_by_tree_number.get(tree_number, '')}".strip()
                    node = node.setdefault(label, {})  # type: ignore[assignment]
                node[f"[{descriptor.ui}] {descriptor.name}"] = {}
        return tree

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "release": self.release,
            "source": self.source,
            "descriptors": [
                {
                    "ui": descriptor.ui,
                    "name": descriptor.name,
                    "tree_numbers": list(descriptor.tree_numbers),
                }
                for descriptor in self.all()
            ],
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> MeshCache:
        payload = json.loads(path.read_text())
        descriptors = {
            entry["ui"]: MeshDescriptor(
                ui=entry["ui"],
                name=entry["name"],
                tree_numbers=tuple(entry.get("tree_numbers", [])),
            )
            for entry in payload["descriptors"]
        }
        return cls(release=payload.get("release", MESH_RELEASE), descriptors=descriptors, source=payload.get("source", str(path)))


def iter_descriptors(xml_path: Path) -> Iterator[MeshDescriptor]:
    """Stream descriptor records without loading the whole 300 MB file."""

    for _event, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != "DescriptorRecord":
            continue
        ui = elem.findtext("DescriptorUI") or ""
        name = (elem.findtext("DescriptorName/String") or "").strip()
        tree_numbers = tuple(
            tree.text for tree in elem.findall("TreeNumberList/TreeNumber") if tree.text
        )
        scope = elem.findtext("ScopeNote")
        if ui and name:
            yield MeshDescriptor(ui=ui, name=name, tree_numbers=tree_numbers, scope_note=scope)
        elem.clear()


def build_subset(xml_path: Path, names: Iterable[str], *, source: str = MESH_URL) -> MeshCache:
    wanted = {name.strip().lower() for name in names}
    descriptors: dict[str, MeshDescriptor] = {}
    remaining = set(wanted)
    for descriptor in iter_descriptors(xml_path):
        if descriptor.name.lower() in remaining:
            descriptors[descriptor.ui] = descriptor
            remaining.discard(descriptor.name.lower())
            if not remaining:
                break
    missing = sorted(remaining)
    if missing:
        raise KeyError(f"MeSH descriptors not found: {missing}")
    return MeshCache(release=MESH_RELEASE, descriptors=descriptors, source=source)
