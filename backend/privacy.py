"""State minimisation before data leaves the machine.

TypeSafe Jev is an external service. Before any state is sent, this module
removes direct identifiers and reduces unnecessary precision while retaining the
clinically relevant content: age, sex, symptoms, examination, results,
medications, and the recent conversation.

The summary it returns is shown verbatim in the UI so the data boundary is
visible, not claimed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
MRN_RE = re.compile(
    r"\b(?:mrn|medical record number|hospital number|nhs number|patient id|ur number)\b[:\s#]*([A-Za-z0-9-]{4,})",
    re.IGNORECASE,
)
POSTCODE_RE = re.compile(r"\b[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}\b")
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
TITLE_NAME_RE = re.compile(r"\b(?i:mr|mrs|ms|miss|dr|prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")
NAME_INTRO_RE = re.compile(r"\b(?i:my name is|i am|this is|patient is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
ADDRESS_HINT_RE = re.compile(r"\b\d{1,4}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|court|ct|way|place|pl)\b", re.IGNORECASE)

REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("email", EMAIL_RE, "[email]"),
    ("mrn", MRN_RE, "[identifier]"),
    ("phone", PHONE_RE, "[phone]"),
    ("postcode", POSTCODE_RE, "[postcode]"),
    ("address", ADDRESS_HINT_RE, "[address]"),
    ("title_name", TITLE_NAME_RE, "[name]"),
    ("intro_name", NAME_INTRO_RE, "[name]"),
    ("date", DATE_RE, "[date]"),
)

IDENTIFIER_KEYS = frozenset(
    {
        "name",
        "full_name",
        "patient_name",
        "first_name",
        "last_name",
        "address",
        "email",
        "phone",
        "mobile",
        "mrn",
        "medical_record_number",
        "hospital_number",
        "nhs_number",
        "patient_id",
        "ur_number",
        "date_of_birth",
        "dob",
    }
)


@dataclass
class PrivacyReport:
    enabled: bool = True
    counts: dict[str, int] = field(default_factory=dict)
    keys_removed: list[str] = field(default_factory=list)
    strings_scanned: int = 0

    @property
    def total_removed(self) -> int:
        return sum(self.counts.values()) + len(self.keys_removed)

    def summary(self) -> str:
        if not self.enabled:
            return "State minimisation disabled: full supplied state is sent to TypeSafe Jev."
        parts = [f"{name}: {count}" for name, count in sorted(self.counts.items()) if count]
        if self.keys_removed:
            parts.append(f"fields removed: {', '.join(sorted(set(self.keys_removed)))}")
        if not parts:
            return "No direct identifiers detected in the state sent to TypeSafe Jev."
        return "Minimised before sending to TypeSafe Jev - " + "; ".join(parts)


class Redactor:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def redact_text(self, text: str, report: PrivacyReport) -> str:
        if not self.enabled or not text:
            return text
        report.strings_scanned += 1
        result = text
        for name, pattern, replacement in REDACTION_PATTERNS:
            result, count = pattern.subn(replacement, result)
            if count:
                report.counts[name] = report.counts.get(name, 0) + count
        return result

    def redact_state(self, state: Any) -> tuple[Any, PrivacyReport]:
        report = PrivacyReport(enabled=self.enabled)
        if not self.enabled:
            return state, report
        return self._walk(state, report), report

    def _walk(self, node: Any, report: PrivacyReport) -> Any:
        if isinstance(node, dict):
            cleaned: dict[str, Any] = {}
            for key, value in node.items():
                if isinstance(key, str) and key.lower() in IDENTIFIER_KEYS:
                    report.keys_removed.append(key)
                    continue
                cleaned[key] = self._walk(value, report)
            return cleaned
        if isinstance(node, list):
            return [self._walk(item, report) for item in node]
        if isinstance(node, str):
            return self.redact_text(node, report)
        return node
