"""Synthetic demonstration case loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_CASES_DIR = Path(__file__).resolve().parents[1] / "ontology" / "cases"


class ScriptLine(BaseModel):
    speaker: str = "unknown"
    text: str
    at_s: float | None = None


class ExternalResult(BaseModel):
    after_segment: int
    kind: str
    label: str | None = None
    value: Any = None
    unit: str | None = None
    status: str = "present"
    source_type: str = "pathology"


class Expectation(BaseModel):
    after_segment: int | None = None
    watcher: str | None = None
    expected: bool | None = None
    question: str | None = None
    expected_intent: str | None = None
    expected_candidates: list[str] = Field(default_factory=list)


class DemoCase(BaseModel):
    id: str
    title: str
    note: str = ""
    speed_factor: float = 1.0
    demographics: dict[str, Any] = Field(default_factory=dict)
    script: list[ScriptLine] = Field(default_factory=list)
    external_results: list[ExternalResult] = Field(default_factory=list)
    expectations: list[Expectation] = Field(default_factory=list)

    @property
    def questions(self) -> list[str]:
        return [item.question for item in self.expectations if item.question]


def load_case(path: Path) -> DemoCase:
    return DemoCase.model_validate(yaml.safe_load(path.read_text()))


def load_cases(directory: Path | None = None) -> list[DemoCase]:
    directory = directory or DEFAULT_CASES_DIR
    cases = [load_case(path) for path in sorted(directory.glob("*.yaml"))]
    return cases


def find_case(case_id: str, directory: Path | None = None) -> DemoCase | None:
    for case in load_cases(directory):
        if case.id == case_id or case.id.startswith(case_id):
            return case
    return None
