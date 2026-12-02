"""Evidence extraction from supplied source material.

Used for:
  * text sources such as a pasted pathology report or referral letter, and
  * document images (screenshots, photographs) through the model's vision path.

Everything it produces is labelled with its source type so it can never be
confused with a clinician statement or an examination finding. It extracts chart
context; it does not diagnose from pixels.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
from pydantic import ValidationError

from backend.clinical_state.models import (
    SourceType,
    StateOperation,
    default_origin_for_source,
    default_section_for_kind,
)
from backend.llm.client import ChatMessage, LLMUnavailable, LocalLLM
from backend.llm.prompts import EVIDENCE_EXTRACTION_SYSTEM, EVIDENCE_EXTRACTION_USER
from backend.llm.state_reducer import _extract_json
from backend.obs.metrics import Metrics

ALLOWED_SOURCE_TYPES: tuple[str, ...] = (
    "pathology",
    "imaging",
    "medication_list",
    "prior_record",
    "document_image",
    "patient_report",
)


class EvidenceExtractor:
    def __init__(
        self, llm: LocalLLM, *, metrics: Metrics | None = None, ocr_url: str = "", parser_url: str = ""
    ) -> None:
        self._llm = llm
        self._metrics = metrics
        self._ocr_url = ocr_url.rstrip("/")
        self._parser_url = parser_url.rstrip("/")

    async def extract_text(
        self,
        content: str,
        *,
        source_type: str = "pathology",
        description: str = "supplied document",
        source_id: str = "document",
    ) -> tuple[list[StateOperation], str | None]:
        messages = [
            ChatMessage(role="system", content=EVIDENCE_EXTRACTION_SYSTEM),
            ChatMessage(
                role="user",
                content=EVIDENCE_EXTRACTION_USER.format(
                    source_type=source_type,
                    description=description,
                    content=content[:12000],
                ),
            ),
        ]
        try:
            result = await self._llm.complete(messages, temperature=0.0, max_tokens=1200, json_mode=True)
        except LLMUnavailable as error:
            return [], str(error)
        return self._to_operations(result.text, source_type, description, source_id), None

    async def extract_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        description: str = "uploaded document image",
        source_id: str = "image",
    ) -> tuple[list[StateOperation], str | None]:
        if self._ocr_url:
            try:
                async with httpx.AsyncClient(timeout=300) as client:
                    response = await client.post(
                        self._ocr_url + "/api/ocr",
                        json={
                            "image_url": f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}",
                            "mode": "transcription",
                            "max_tokens": 4096,
                        },
                    )
                    response.raise_for_status()
                    choice = response.json()["choices"][0]
                    if choice.get("finish_reason") == "length":
                        return [], "OCR output was truncated; supply a smaller page image"
                    text = choice["message"]["content"]
                    if not isinstance(text, str):
                        raise ValueError("OCR omitted transcription text")
                return await self.extract_text(
                    text, source_type="document_image", description=description, source_id=source_id
                )
            except (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError) as error:
                return [], f"Remote OCR failed: {error}"
        if not hasattr(self._llm, "complete_raw"):
            return [], "the configured local model adapter does not support image input"

        encoded = base64.b64encode(image_bytes).decode("ascii")
        prompt = EVIDENCE_EXTRACTION_USER.format(
            source_type="document_image",
            description=description,
            content="[image supplied]",
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": EVIDENCE_EXTRACTION_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
                ],
            },
        ]
        try:
            result = await self._llm.complete_raw(messages, temperature=0.0, max_tokens=1200, json_mode=True)  # type: ignore[attr-defined]
        except LLMUnavailable as error:
            return [], str(error)
        del description
        return self._to_operations(result.text, "document_image", "uploaded document image", source_id), None

    async def extract_document(
        self, payload: bytes, *, filename: str, mime_type: str, description: str, source_id: str
    ):
        if not self._parser_url:
            return [], [], "REMOTE_PARSER_URL is not configured"
        try:
            async with httpx.AsyncClient(timeout=600) as client:
                response = await client.post(
                    self._parser_url + "/api/parse",
                    files={"files": (filename, payload, mime_type)},
                    data={"output_format": "markdown", "force_ocr": "false"},
                )
                response.raise_for_status()
                documents = response.json()["documents"]
            operations, pages = [], []
            for document in documents:
                for page in document["pages"]:
                    index = page["index"]
                    text = page.get("text", "")
                    if not isinstance(text, str):
                        raise ValueError("Parser page text must be a string")
                    page_id = f"{source_id}:page:{index}"
                    pages.append({**page, "source_id": page_id, "document_metadata": document.get("metadata", {})})
                    if text.strip():
                        extracted, error = await self.extract_text(
                            text,
                            source_type="prior_record",
                            description=f"{description}, page {index}",
                            source_id=page_id,
                        )
                        if error:
                            return [], pages, error
                        operations.extend(extracted)
            return operations, pages, None
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
            return [], [], f"Remote document parser failed: {error}"

    @staticmethod
    def _to_operations(text: str, source_type: str, description: str, source_id: str) -> list[StateOperation]:
        payload = _extract_json(text)
        if payload is None:
            return []
        facts = payload.get("facts")
        if not isinstance(facts, list):
            return []

        operations: list[StateOperation] = []
        for raw in facts:
            if not isinstance(raw, dict) or not raw.get("kind"):
                continue
            raw_source_type = raw.get("source_type")
            resolved_source_type: SourceType = (
                raw_source_type
                if raw_source_type in ALLOWED_SOURCE_TYPES
                else (source_type if source_type in ALLOWED_SOURCE_TYPES else "document_image")
            )
            try:
                operations.append(
                    StateOperation(
                        op="ADD",
                        section=default_section_for_kind(str(raw["kind"]), resolved_source_type),
                        kind=str(raw["kind"]),
                        label=raw.get("label"),
                        value=raw.get("value"),
                        unit=raw.get("unit"),
                        status=raw.get("status") or "present",
                        source_type=resolved_source_type,
                        source_ids=[source_id],
                        confidence=raw.get("confidence"),
                        origin=default_origin_for_source(resolved_source_type),
                        reason=f"extracted from {description}",
                    )
                )
            except ValidationError:
                continue
        return operations


def operations_to_fact_preview(operations: list[StateOperation]) -> list[dict[str, Any]]:
    return [
        {
            "kind": operation.kind,
            "label": operation.label,
            "value": operation.value,
            "unit": operation.unit,
            "status": operation.status,
            "source_type": operation.source_type,
            "section": operation.section.value
            if operation.section
            else default_section_for_kind(operation.kind or "").value,
        }
        for operation in operations
    ]


def parse_facts_json(text: str) -> list[dict[str, Any]]:
    payload = _extract_json(text)
    if not payload:
        return []
    return json.loads(json.dumps(payload.get("facts") or []))
