"""Typed decisions from the user's remote decision gateway."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import httpx

from backend.typesafe.client import JevAnswer, JevOutcome, JevUnavailable
from backend.typesafe.local_scorer import _describe_question


class GatewayJevEngine:
    name = "remote-decision-gateway"
    simulated = False
    calibrated = False  # clinical disposition thresholds have not been validated
    experimental = True

    def __init__(self, base_url: str, *, timeout_s: float = 300.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s, transport=transport)
        self._available = True
        self._last_error = None
        self.model_name = "remote-decision-model-unspecified"

    @property
    def available(self):
        return self._available

    @property
    def last_error(self):
        return self._last_error

    async def aclose(self):
        await self._client.aclose()

    async def ask(self, state: Any, questions: Mapping[str, Any], *, model=None, timeout=None):
        started = time.perf_counter()
        requests = []
        descriptions = {}

        def tree(instructions, texts, qtype):
            if len(texts) == 1:
                return {"leaf": True}
            if len(texts) <= 10:
                index = len(requests)
                requests.append({"question": instructions, "options": texts, "qtype": qtype, "orders": 2})
                return {"request": index}
            # The API's ten-option ceiling requires an explicit hierarchy. Each
            # leaf probability is P(group) * P(option | group), not a direct
            # full-menu model distribution. This method is recorded per answer.
            size = math.ceil(len(texts) / 10)
            groups = [texts[i : i + size] for i in range(0, len(texts), size)]
            index = len(requests)
            requests.append(
                {
                    "question": instructions
                    + "\nChoose the group containing the single best answer to the original question.",
                    "options": ["Group: " + " | ".join(g) for g in groups],
                    "qtype": "choice",
                    "orders": 2,
                }
            )
            return {
                "request": index,
                "children": [
                    tree(instructions + "\nWithin this group, choose the best answer.", group, "choice")
                    for group in groups
                ],
            }

        for key, question in questions.items():
            kind, instructions, (labels, texts) = _describe_question(question)
            if kind == "noul":
                meanings = dict(zip(labels, texts, strict=True))
                instructions += (
                    f"\nYes means: {meanings.get('true', 'True')}. No means: {meanings.get('false', 'False')}."
                )
                labels, texts = ["true", "false"], ["Yes", "No"]
            if not labels:
                raise JevUnavailable(f"Question {key} has no options")
            descriptions[key] = (kind, labels, tree(instructions, texts, kind))

        distributions = []
        served_models = set()
        try:
            for start in range(0, len(requests), 32):
                chunk = requests[start : start + 32]
                response = await self._client.post(
                    "/api/decide/batch",
                    json={"state": state, "questions": chunk},
                    timeout=timeout or self._client.timeout,
                )
                response.raise_for_status()
                results = response.json()["results"]
                if len(results) != len(chunk):
                    raise ValueError("Gateway omitted question results")
                served_models.update(row["model"] for row in results if isinstance(row.get("model"), str))
                if len(served_models) > 1:
                    raise ValueError("Gateway changed models within a decision request")
                indexed = {row["index"]: row for row in results}
                if set(indexed) != set(range(len(chunk))):
                    raise ValueError("Gateway returned invalid question indices")
                for i, item in enumerate(chunk):
                    options = indexed[i]["options"]
                    indexed_options = {o["index"]: o for o in options}
                    if len(options) != len(item["options"]) or set(indexed_options) != set(range(len(options))):
                        raise ValueError("Gateway returned invalid option indices")
                    values = [float(indexed_options[j]["probability"]) for j in range(len(options))]
                    if any(not math.isfinite(p) or p < 0 or p > 1 for p in values) or abs(sum(values) - 1) > 0.01:
                        raise ValueError("Gateway returned invalid probabilities")
                    distributions.append([p / sum(values) for p in values])
            self._available = True
            self._last_error = None
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            self._available = False
            self._last_error = f"Remote decision request failed: {type(error).__name__}: {error}"
            raise JevUnavailable(self._last_error) from error

        def probabilities(node):
            if node.get("leaf"):
                return [1.0]
            weights = distributions[node["request"]]
            if "children" not in node:
                return weights
            return [
                weight * p
                for weight, child in zip(weights, node["children"], strict=True)
                for p in probabilities(child)
            ]

        self.model_name = next(iter(served_models), "remote-decision-model-unspecified")
        answers = {}
        for key, (kind, labels, node) in descriptions.items():
            values = probabilities(node)
            chosen = max(range(len(values)), key=values.__getitem__)
            answers[key] = JevAnswer(
                question_id=key,
                type=kind,
                probabilities=dict(zip(labels, values, strict=True)),
                choice=labels[chosen] if kind == "choice" else None,
                noul=values[0] if kind == "noul" else None,
                score=sum(i * p for i, p in enumerate(values)) if kind == "score" else None,
                confidence=(len(values) * max(values) - 1) / (len(values) - 1) if len(values) > 1 else 1,
                probability_method="hierarchical" if "children" in node else "direct",
            )
        return JevOutcome(
            answers=answers,
            model=self.model_name,
            provider=self.name,
            simulated=False,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
