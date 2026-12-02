"""Deterministic application of structured state operations.

Malformed or unsafe operations are rejected individually: a bad operation can
never destroy the accumulated state. Each ``apply_operation`` call either
applies fully or raises before mutating, so no rollback is required.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from backend.clinical_state.models import (
    OBJECTIVE_SOURCE_TYPES,
    ClinicalFact,
    FactSection,
    PatientState,
    StateOperation,
    default_origin_for_source,
    default_section_for_kind,
)
from backend.obs.metrics import Metrics


@dataclass
class AppliedOperation:
    op: StateOperation
    action: str
    fact_id: str | None = None
    detail: str = ""


@dataclass
class ReductionOutcome:
    applied: list[AppliedOperation] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)

    def touched_fact_ids(self) -> list[str]:
        return [a.fact_id for a in self.applied if a.fact_id]


def _normalise_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalise_value(v) for k, v in sorted(value.items()) if v not in (None, "", [])}
    if isinstance(value, list):
        return [_normalise_value(v) for v in value]
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _find_matching_fact(state: PatientState, op: StateOperation, section: FactSection) -> ClinicalFact | None:
    if not op.kind:
        return None
    for fact in state.section_list(section):
        if fact.kind != op.kind:
            continue
        if op.value is not None and _normalise_value(fact.value) != _normalise_value(op.value):
            continue
        if op.status is not None and fact.status != op.status:
            continue
        return fact
    return None


def _is_unsafe(state: PatientState, op: StateOperation) -> str | None:
    """Guard rails that protect objective data and the meaning of 'absent'."""

    if op.status == "absent" and (op.origin == "inferred" or op.source_type == "inferred"):
        return "inferred facts may not mark a feature absent (not mentioned != negative)"

    if op.op in {"UPDATE", "RESOLVE"} and op.fact_id:
        existing = state.get_fact(op.fact_id)
        if existing is None:
            return f"unknown fact_id {op.fact_id}"
        if existing.source_type in OBJECTIVE_SOURCE_TYPES and (
            op.origin == "inferred" or op.source_type == "inferred"
        ):
            return f"inferred fact may not overwrite objective fact {existing.id}"
    return None


def apply_operation(state: PatientState, op: StateOperation) -> AppliedOperation:
    if op.op == "NO_CHANGE":
        return AppliedOperation(op=op, action="no_change")

    unsafe = _is_unsafe(state, op)
    if unsafe:
        raise ValueError(unsafe)

    if op.op == "ADD":
        assert op.kind is not None  # validated by StateOperation
        section = op.section or default_section_for_kind(
            op.kind, op.source_type or "patient_report"
        )
        if op.kind == "presenting_problem":
            state.presenting_problem = str(op.value)
            return AppliedOperation(op=op, action="set_presenting_problem", detail=str(op.value))

        existing = _find_matching_fact(state, op, section)
        if existing is not None:
            for source_id in op.source_ids:
                if source_id not in existing.source_ids:
                    existing.source_ids.append(source_id)
            if op.confidence is not None:
                existing.confidence = op.confidence
            existing.updated_at = time.time()
            return AppliedOperation(
                op=op,
                action="merged",
                fact_id=existing.id,
                detail=f"confirmed {op.kind} from {', '.join(op.source_ids)}",
            )

        fact = ClinicalFact(
            kind=op.kind,
            label=op.label,
            value=op.value,
            unit=op.unit,
            status=op.status or "present",
            temporality=op.temporality,
            source_type=op.source_type or "patient_report",
            source_ids=list(op.source_ids),
            confidence=op.confidence,
            origin=op.origin or default_origin_for_source(op.source_type or "patient_report"),
            section=section,
        )
        state.section_list(section).append(fact)
        return AppliedOperation(op=op, action="added", fact_id=fact.id, detail=f"new {op.kind}")

    if op.op in {"UPDATE", "RESOLVE"}:
        assert op.fact_id is not None
        fact = state.get_fact(op.fact_id)
        if fact is None:  # pragma: no cover - guarded by _is_unsafe
            raise ValueError(f"unknown fact_id {op.fact_id}")
        changes: list[str] = []
        if op.value is not None and _normalise_value(fact.value) != _normalise_value(op.value):
            fact.value = op.value
            changes.append("value")
        if op.status is not None and fact.status != op.status:
            fact.status = op.status
            changes.append("status")
        if op.temporality is not None:
            fact.temporality = op.temporality
            changes.append("temporality")
        if op.label is not None:
            fact.label = op.label
        for source_id in op.source_ids:
            if source_id not in fact.source_ids:
                fact.source_ids.append(source_id)
        if op.confidence is not None:
            fact.confidence = op.confidence
        if op.section is not None and op.section != fact.section:
            old_section = fact.section
            if old_section is not None:
                state.section_list(old_section).remove(fact)
            fact.section = op.section
            state.section_list(op.section).append(fact)
            changes.append("section")
        fact.updated_at = time.time()
        action = "resolved" if op.op == "RESOLVE" else "updated"
        return AppliedOperation(op=op, action=action, fact_id=fact.id, detail=", ".join(changes) or action)

    raise ValueError(f"unsupported op {op.op}")  # pragma: no cover - Literal constrained


def apply_operations(
    state: PatientState,
    operations: list[StateOperation],
    *,
    metrics: Metrics | None = None,
) -> ReductionOutcome:
    outcome = ReductionOutcome()
    for op in operations:
        try:
            outcome.applied.append(apply_operation(state, op))
        except (ValueError, ValidationError) as error:
            outcome.rejected.append(f"{op.op} {op.kind or op.fact_id}: {error}")
            if metrics is not None:
                metrics.record(
                    "state_operation_rejected",
                    duration_ms=None,
                    error=str(error),
                    op=op.op,
                )
    if any(applied.action != "no_change" for applied in outcome.applied):
        state.bump_version()
    return outcome


def clone_state(state: PatientState) -> PatientState:
    return copy.deepcopy(state)
