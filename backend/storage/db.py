"""SQLite persistence.

The demo keeps an append-only event log plus periodic state snapshots, so a
consultation can be reconstructed and every surfaced suggestion can be audited
after the fact. Writes happen on a background thread so the live pipeline is
never blocked by disk I/O.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS consultations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    state_version INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    consultation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    at REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_consultation ON events(consultation_id, seq);
CREATE TABLE IF NOT EXISTS snapshots (
    consultation_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    at REAL NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (consultation_id, version)
);
CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY,
    consultation_id TEXT NOT NULL,
    request TEXT NOT NULL,
    intent TEXT NOT NULL,
    created_at REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS insights (
    id TEXT PRIMARY KEY,
    consultation_id TEXT NOT NULL,
    watcher_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    created_at REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL UNIQUE,
    age INTEGER,
    sex TEXT,
    mrn_hash TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS encounters (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    title TEXT NOT NULL,
    clinician TEXT,
    setting TEXT,
    encounter_type TEXT NOT NULL,
    note_kind TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    consent TEXT NOT NULL,
    gold_note TEXT,
    generated_note TEXT
);
CREATE INDEX IF NOT EXISTS idx_encounters_patient ON encounters(patient_id);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    consultation_id TEXT NOT NULL,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL
);
"""


class Storage:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._write_count = 0

    @property
    def writes(self) -> int:
        return self._write_count

    async def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = await asyncio.to_thread(self._connect)
        self._connection = connection

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, check_same_thread=False)
        connection.executescript(SCHEMA)
        connection.commit()
        return connection

    async def _execute(self, sql: str, params: Iterable[Any]) -> None:
        if self._connection is None:
            return

        def _run() -> None:
            assert self._connection is not None
            self._connection.execute(sql, tuple(params))
            self._connection.commit()

        async with self._lock:
            try:
                await asyncio.to_thread(_run)
                self._write_count += 1
            except sqlite3.Error as error:  # pragma: no cover - disk problems
                logger.warning("storage write failed: %s", error)

    async def upsert_consultation(self, consultation_id: str, title: str, note: str, version: int) -> None:
        now = time.time()
        await self._execute(
            """
            INSERT INTO consultations (id, title, note, created_at, updated_at, state_version)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title, note=excluded.note,
                updated_at=excluded.updated_at, state_version=excluded.state_version
            """,
            (consultation_id, title, note, now, now, version),
        )

    async def save_event(self, consultation_id: str, seq: int, event_type: str, at: float, payload: dict[str, Any]) -> None:
        await self._execute(
            "INSERT INTO events (consultation_id, seq, type, at, payload) VALUES (?, ?, ?, ?, ?)",
            (consultation_id, seq, event_type, at, json.dumps(payload, default=str)),
        )

    async def save_snapshot(self, consultation_id: str, version: int, payload: dict[str, Any]) -> None:
        await self._execute(
            "INSERT OR REPLACE INTO snapshots (consultation_id, version, at, payload) VALUES (?, ?, ?, ?)",
            (consultation_id, version, time.time(), json.dumps(payload, default=str)),
        )

    async def save_answer(self, consultation_id: str, answer_id: str, request: str, intent: str, created_at: float, payload: dict[str, Any]) -> None:
        await self._execute(
            "INSERT OR REPLACE INTO answers (id, consultation_id, request, intent, created_at, payload) VALUES (?, ?, ?, ?, ?, ?)",
            (consultation_id, answer_id, request, intent, created_at, json.dumps(payload, default=str)),
        )

    async def save_insight(self, consultation_id: str, insight_id: str, watcher_id: str, severity: str, created_at: float, payload: dict[str, Any]) -> None:
        await self._execute(
            "INSERT OR REPLACE INTO insights (id, consultation_id, watcher_id, severity, created_at, payload) VALUES (?, ?, ?, ?, ?, ?)",
            (consultation_id, insight_id, watcher_id, severity, created_at, json.dumps(payload, default=str)),
        )

    async def audit(self, consultation_id: str, kind: str, payload: dict[str, Any]) -> None:
        await self._execute(
            "INSERT INTO audit (consultation_id, at, kind, payload) VALUES (?, ?, ?, ?)",
            (consultation_id, time.time(), kind, json.dumps(payload, default=str)),
        )

    async def list_consultations(self) -> list[dict[str, Any]]:
        if self._connection is None:
            return []

        def _run() -> list[dict[str, Any]]:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT id, title, note, created_at, updated_at, state_version FROM consultations ORDER BY created_at DESC"
            )
            return [
                {
                    "id": row[0],
                    "title": row[1],
                    "note": row[2],
                    "created_at": row[3],
                    "updated_at": row[4],
                    "state_version": row[5],
                }
                for row in cursor.fetchall()
            ]

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def latest_snapshot(self, consultation_id: str) -> dict[str, Any] | None:
        if self._connection is None:
            return None

        def _run() -> dict[str, Any] | None:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT version, payload FROM snapshots WHERE consultation_id = ? ORDER BY version DESC LIMIT 1",
                (consultation_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return {"version": row[0], "payload": json.loads(row[1])}

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def events(self, consultation_id: str, limit: int = 500) -> list[dict[str, Any]]:
        if self._connection is None:
            return []

        def _run() -> list[dict[str, Any]]:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT seq, type, at, payload FROM events WHERE consultation_id = ? ORDER BY seq DESC LIMIT ?",
                (consultation_id, limit),
            )
            return [
                {"seq": row[0], "type": row[1], "at": row[2], "payload": json.loads(row[3])}
                for row in reversed(cursor.fetchall())
            ]

        async with self._lock:
            return await asyncio.to_thread(_run)

    # -- patients and encounters ---------------------------------------------------

    async def save_patient(self, patient: Any) -> None:
        payload = patient.model_dump() if hasattr(patient, "model_dump") else dict(patient)
        await self._execute(
            """
            INSERT INTO patients (id, study_id, age, sex, mrn_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                study_id=excluded.study_id, age=excluded.age, sex=excluded.sex,
                mrn_hash=excluded.mrn_hash
            """,
            (
                payload["id"],
                payload["study_id"],
                payload.get("age"),
                payload.get("sex"),
                payload.get("mrn_hash"),
                payload["created_at"],
            ),
        )

    async def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        if self._connection is None:
            return None

        def _run() -> dict[str, Any] | None:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT id, study_id, age, sex, mrn_hash, created_at FROM patients WHERE id = ?",
                (patient_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return {
                "id": row[0], "study_id": row[1], "age": row[2],
                "sex": row[3], "mrn_hash": row[4], "created_at": row[5],
            }

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def list_patients(self) -> list[dict[str, Any]]:
        if self._connection is None:
            return []

        def _run() -> list[dict[str, Any]]:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT id, study_id, age, sex, mrn_hash, created_at FROM patients ORDER BY created_at DESC"
            )
            return [
                {
                    "id": row[0], "study_id": row[1], "age": row[2],
                    "sex": row[3], "mrn_hash": row[4], "created_at": row[5],
                }
                for row in cursor.fetchall()
            ]

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def save_encounter(self, encounter: Any) -> None:
        data = encounter.model_dump() if hasattr(encounter, "model_dump") else dict(encounter)
        await self._execute(
            """
            INSERT INTO encounters (id, patient_id, title, clinician, setting, encounter_type,
                                    note_kind, started_at, ended_at, consent, gold_note, generated_note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title, clinician=excluded.clinician, setting=excluded.setting,
                encounter_type=excluded.encounter_type, note_kind=excluded.note_kind,
                ended_at=excluded.ended_at, consent=excluded.consent,
                gold_note=excluded.gold_note, generated_note=excluded.generated_note
            """,
            (
                data["id"], data["patient_id"], data["title"], data.get("clinician"),
                data.get("setting"), data["encounter_type"], data["note_kind"],
                data["started_at"], data.get("ended_at"), json.dumps(data["consent"]),
                data.get("gold_note"), data.get("generated_note"),
            ),
        )

    async def get_encounter(self, encounter_id: str) -> dict[str, Any] | None:
        if self._connection is None:
            return None

        def _run() -> dict[str, Any] | None:
            assert self._connection is not None
            cursor = self._connection.execute(
                "SELECT id, patient_id, title, clinician, setting, encounter_type, note_kind, "
                "started_at, ended_at, consent, gold_note, generated_note FROM encounters WHERE id = ?",
                (encounter_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return {
                "id": row[0], "patient_id": row[1], "title": row[2], "clinician": row[3],
                "setting": row[4], "encounter_type": row[5], "note_kind": row[6],
                "started_at": row[7], "ended_at": row[8], "consent": json.loads(row[9]),
                "gold_note": row[10], "generated_note": row[11],
            }

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def list_encounters(self, patient_id: str | None = None) -> list[dict[str, Any]]:
        if self._connection is None:
            return []

        def _run() -> list[dict[str, Any]]:
            assert self._connection is not None
            if patient_id:
                cursor = self._connection.execute(
                    "SELECT id, patient_id, title, clinician, setting, encounter_type, note_kind, "
                    "started_at, ended_at, consent, gold_note, generated_note FROM encounters "
                    "WHERE patient_id = ? ORDER BY started_at DESC",
                    (patient_id,),
                )
            else:
                cursor = self._connection.execute(
                    "SELECT id, patient_id, title, clinician, setting, encounter_type, note_kind, "
                    "started_at, ended_at, consent, gold_note, generated_note FROM encounters "
                    "ORDER BY started_at DESC"
                )
            return [
                {
                    "id": row[0], "patient_id": row[1], "title": row[2], "clinician": row[3],
                    "setting": row[4], "encounter_type": row[5], "note_kind": row[6],
                    "started_at": row[7], "ended_at": row[8], "consent": json.loads(row[9]),
                    "gold_note": row[10], "generated_note": row[11],
                }
                for row in cursor.fetchall()
            ]

        async with self._lock:
            return await asyncio.to_thread(_run)

    async def save_gold_note(self, encounter_id: str, text: str) -> None:
        await self._execute("UPDATE encounters SET gold_note = ? WHERE id = ?", (text, encounter_id))

    async def save_generated_note(self, encounter_id: str, text: str) -> None:
        await self._execute("UPDATE encounters SET generated_note = ? WHERE id = ?", (text, encounter_id))

    async def save_consent(self, encounter_id: str, consent: Any) -> None:
        payload = consent.model_dump() if hasattr(consent, "model_dump") else dict(consent)
        await self._execute(
            "UPDATE encounters SET consent = ? WHERE id = ?",
            (json.dumps(payload), encounter_id),
        )

    async def end_encounter(self, encounter_id: str, ended_at: float) -> None:
        await self._execute("UPDATE encounters SET ended_at = ? WHERE id = ?", (ended_at, encounter_id))

    async def close(self) -> None:
        if self._connection is not None:
            connection = self._connection
            self._connection = None
            await asyncio.to_thread(connection.close)
