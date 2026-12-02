"""Render structured decision-engine results for the clinician.

Two renderers share one interface:

* ``AnswerRenderer`` calls the local model to polish the explanation.
* ``template_render`` assembles the same structure in code, with no model.

Both consume identical structured results and cite the same provenance, so the
UI can honestly label which one produced the text. The template path is also the
graceful-degradation path when the local model is unavailable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from backend.llm.client import ChatMessage, LLMUnavailable, LocalLLM
from backend.llm.prompts import RENDERER_SYSTEM, RENDERER_USER
from backend.obs.metrics import STAGE_ANSWER, Metrics

RenderedBy = Literal["qwen", "template"]


@dataclass
class RenderResult:
    text: str
    rendered_by: RenderedBy
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    simulated: bool = False
    error: str | None = None
    citations: list[str] = field(default_factory=list)


def _citation_suffix(citations: list[str], limit: int = 3) -> str:
    if not citations:
        return ""
    return " [" + ", ".join(citations[:limit]) + "]"


def _status_word(probability: float | None) -> str:
    if probability is None:
        return "not assessed"
    if probability >= 0.75:
        return "present"
    if probability <= 0.25:
        return "not supported"
    return "uncertain"


def template_render(payload: dict[str, Any]) -> str:
    """Assemble a clinician-facing answer from structured results, in code."""

    lines: list[str] = []
    candidates = payload.get("candidates") or []
    if candidates:
        lines.append("Leading considerations")
        for index, candidate in enumerate(candidates, start=1):
            probability = candidate.get("probability")
            score = f"{probability:.2f}" if isinstance(probability, (int, float)) else "n/a"
            supporting = ", ".join(candidate.get("supporting") or []) or "no supporting features identified"
            against = ", ".join(candidate.get("against") or []) or "no contrary features identified"
            lines.append(
                f"{index}. {candidate.get('name', 'unknown')} ({score})"
                f"\n   + {supporting}{_citation_suffix(candidate.get('citations') or [])}"
                f"\n   - {against}"
            )
    else:
        lines.append("Leading considerations")
        lines.append("No candidate reached the plausibility threshold for the current state.")

    discriminators = payload.get("discriminators") or []
    if discriminators:
        lines.append("")
        lines.append("Useful discriminators now")
        for item in discriminators[:4]:
            label = item.get("label") or item.get("feature")
            probability = item.get("probability")
            lines.append(
                f"- {label}: {_status_word(probability)}"
                f"{_citation_suffix(item.get('citations') or [])}"
            )

    missing = payload.get("missing") or []
    if missing:
        lines.append("")
        lines.append("Missing information")
        for item in missing[:5]:
            label = item.get("label") if isinstance(item, dict) else str(item)
            lines.append(f"- {label}")

    notes = payload.get("notes") or []
    if notes:
        lines.append("")
        for note in notes[:2]:
            lines.append(f"Note: {note}")

    return "\n".join(lines).strip()


class AnswerRenderer:
    def __init__(self, llm: LocalLLM, *, metrics: Metrics | None = None) -> None:
        self._llm = llm
        self._metrics = metrics

    async def render(
        self,
        request: str,
        payload: dict[str, Any],
        *,
        source_ids: list[str] | None = None,
        allow_llm: bool = True,
    ) -> RenderResult:
        citations = _collect_citations(payload)
        if not allow_llm or not payload.get("candidates"):
            return RenderResult(
                text=template_render(payload),
                rendered_by="template",
                citations=citations,
                latency_ms=0.0,
            )

        import json

        started = time.perf_counter()
        messages = [
            ChatMessage(role="system", content=RENDERER_SYSTEM),
            ChatMessage(
                role="user",
                content=RENDERER_USER.format(
                    request=request,
                    results_json=json.dumps(payload, separators=(",", ":"), default=str),
                    source_ids=", ".join((source_ids or [])[:40]),
                ),
            ),
        ]
        try:
            result = await self._llm.complete(messages, temperature=0.2, max_tokens=700, json_mode=False)
        except LLMUnavailable as error:
            fallback = template_render(payload)
            if self._metrics is not None:
                self._metrics.record(
                    STAGE_ANSWER,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    rendered_by="template",
                    error=str(error),
                )
            return RenderResult(
                text=fallback,
                rendered_by="template",
                citations=citations,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error=str(error),
            )

        text = (result.text or "").strip()
        if not text:
            return RenderResult(
                text=template_render(payload),
                rendered_by="template",
                citations=citations,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error="empty model response",
            )

        if self._metrics is not None:
            self._metrics.record(
                STAGE_ANSWER,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                rendered_by="qwen",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
        return RenderResult(
            text=text,
            rendered_by="qwen",
            citations=citations,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            simulated=result.simulated,
        )


def _collect_citations(payload: dict[str, Any]) -> list[str]:
    citations: list[str] = []
    for candidate in payload.get("candidates") or []:
        for citation in candidate.get("citations") or []:
            if citation not in citations:
                citations.append(citation)
    for item in payload.get("discriminators") or []:
        for citation in item.get("citations") or []:
            if citation not in citations:
                citations.append(citation)
    return citations
