"""Patients, consent and encounters: the capture layer of an ambient scribe.

A consultation is a *session*; an encounter is the clinical event it records, belonging to
a patient, under a consent. Splitting them is what lets the system say who an encounter was
for, whether it may be kept, and what was written about it.

Direct identifiers are deliberately not persisted. A patient record holds a pseudonymous
``study_id`` used in exports and logs, the clinically useful demographics, and a salted
hash of the medical record number so records can still be linked without the number itself
being stored. A name or an MRN passed to the API is hashed and discarded. Encryption at
rest is a deployment property of the volume the database lives on, not something this
module pretends to provide.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field

ConsentStatus = Literal["not_recorded", "granted", "declined", "withdrawn"]

CONSENT_SCOPE = "ambient documentation and quality evaluation"

# A per-database salt, so a stolen MRN hash cannot be checked against a precomputed table
# without also holding the database. Not a secret in the cryptographic sense; it exists to
# stop the hash being a global fingerprint.
IDENTIFIER_SALT = "clinical-ambient-demo.mrn.v1"


def new_patient_id() -> str:
    return f"pat_{uuid.uuid4().hex[:10]}"


def new_encounter_id() -> str:
    return f"enc_{uuid.uuid4().hex[:10]}"


def new_study_id() -> str:
    return f"study_{uuid.uuid4().hex[:12]}"


def hash_identifier(value: str, *, salt: str = IDENTIFIER_SALT) -> str:
    """A salted digest, so an identifier can be matched but not read back."""

    return hashlib.sha256(f"{salt}:{value.strip().lower()}".encode()).hexdigest()


class Consent(BaseModel):
    """Whether this encounter may be captured, and on what terms."""

    status: ConsentStatus = "not_recorded"
    reference: str | None = None
    scope: str = CONSENT_SCOPE
    recorded_at: float | None = None

    @property
    def permits_capture(self) -> bool:
        return self.status == "granted"

    def granted(self, reference: str | None = None) -> Consent:
        return Consent(
            status="granted",
            reference=reference or self.reference,
            scope=self.scope,
            recorded_at=time.time(),
        )

    def withdrawn(self) -> Consent:
        return Consent(
            status="withdrawn",
            reference=self.reference,
            scope=self.scope,
            recorded_at=self.recorded_at,
        )


class Patient(BaseModel):
    """A pseudonymous record. No name, no MRN in the clear."""

    id: str = Field(default_factory=new_patient_id)
    study_id: str = Field(default_factory=new_study_id)
    age: int | None = None
    sex: str | None = None
    mrn_hash: str | None = None
    created_at: float = Field(default_factory=time.time)

    def demographics_summary(self) -> str:
        if self.age is not None and self.sex:
            return f"{self.age}-year-old {self.sex}"
        if self.age is not None:
            return f"age {self.age}"
        return "unknown demographics"


class Encounter(BaseModel):
    """One clinical event: a patient, a clinician, a setting, and what was produced."""

    id: str = Field(default_factory=new_encounter_id)
    patient_id: str
    title: str = "Encounter"
    clinician: str | None = None
    setting: str | None = None
    encounter_type: str = "clinic"
    note_kind: str = "clinic"
    started_at: float = Field(default_factory=time.time)
    ended_at: float | None = None
    consent: Consent = Field(default_factory=Consent)
    gold_note: str | None = None
    generated_note: str | None = None

    @property
    def closed(self) -> bool:
        return self.ended_at is not None

    @property
    def comparable(self) -> bool:
        """Both notes exist, so the encounter can be scored."""

        return bool(self.gold_note and self.generated_note)
