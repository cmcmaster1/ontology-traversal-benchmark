"""Paired live prompt evaluation using production questions, model adapters and acceptance gates.

Run: .venv/bin/python scripts/eval_disposition_prompts.py --repeats 2
Labels are synthetic author expectations, not clinical ground truth.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from typesafe_sdk import Choice, Noul

from backend.orchestration.disposition import assess_disposition, build_disposition_questions
from backend.typesafe.gateway import GatewayJevEngine
from backend.typesafe.thresholds import Thresholds

ROOT = Path(__file__).resolve().parents[1]


async def run(repeats: int, url: str, output: Path, engine_name: str = "gateway"):
    fixture = json.loads((ROOT / "tests/fixtures/disposition/urgency_cases.json").read_text())
    baseline = json.loads((ROOT / "tests/fixtures/disposition/baseline_prompt.json").read_text())
    revised_questions, _ = build_disposition_questions({})
    revised_prompt = {
        "level": revised_questions["disposition.level"].instructions,
        "confirm": revised_questions["disposition.confirm_emergency"].instructions,
    }
    if engine_name == "diffusiongemma":
        from backend.typesafe.local_scorer import ReadServiceScorerBackend, ScorerJevEngine

        backend = ReadServiceScorerBackend(url, name="diffusiongemma")
        backend._ensure_loaded()
        engine = ScorerJevEngine(backend)
        model_name = "diffusiongemma-26B-A4B-it-8bit"
    else:
        engine = GatewayJevEngine(url)
        model_name = "remote-decision-model-unspecified"
    rows = []
    started = time.perf_counter()
    try:
        for case in fixture["cases"]:
            state = {
                "patient": {"demographics": {}, "symptoms": []},
                "recent_conversation": [{"segment_id": case["id"], "speaker": "clinician", "text": case["text"]}],
            }
            for repeat in range(repeats):
                # Alternate order to reduce service-load/order confounding.
                for variant in ["baseline", "revised"] if repeat % 2 == 0 else ["revised", "baseline"]:
                    questions, sources = build_disposition_questions(state)
                    if variant == "baseline":
                        questions["disposition.level"] = Choice(
                            instructions=baseline["level"], criteria=questions["disposition.level"].criteria
                        )
                        questions["disposition.confirm_emergency"] = Noul(
                            instructions=baseline["confirm"],
                            criteria=questions["disposition.confirm_emergency"].criteria,
                        )
                    outcome = await engine.ask(state, questions)
                    if engine_name == "gateway":
                        model_name = outcome.model
                    consultation = SimpleNamespace(
                        engines=SimpleNamespace(thresholds=Thresholds()),
                        watcher_states={},
                        insights=[],
                        record_trace=lambda **kwargs: SimpleNamespace(id="synthetic-trace"),
                        emit=lambda *args, **kwargs: None,
                    )
                    assess_disposition(consultation, outcome, sources, state_version=1)
                    assessment = consultation.disposition.model_dump(mode="json")
                    row = {
                        "case_id": case["id"],
                        "expected": case["expected"],
                        "repeat": repeat,
                        "variant": variant,
                        "latency_ms": outcome.latency_ms,
                        "assessment": assessment,
                        "correct": assessment["level"] == case["expected"],
                    }
                    rows.append(row)
                    print(
                        case["id"],
                        repeat,
                        variant,
                        assessment["level"],
                        round(assessment["probability"], 3),
                        flush=True,
                    )
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text(
                        json.dumps(
                            {
                                "fixture": fixture,
                                "baseline_prompt": baseline,
                                "revised_prompt": revised_prompt,
                                "repeats": repeats,
                                "model": model_name,
                                "engine": engine_name,
                                "url": url,
                                "rows": rows,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
    finally:
        await engine.aclose()
    summary = {}
    for variant in ["baseline", "revised"]:
        subset = [r for r in rows if r["variant"] == variant]
        emergency = [r for r in subset if r["expected"] == "emergency_now"]
        nonemergency = [r for r in subset if r["expected"] != "emergency_now"]
        summary[variant] = {
            "correct": sum(r["correct"] for r in subset),
            "total": len(subset),
            "emergencies_detected": sum(r["assessment"]["level"] == "emergency_now" for r in emergency),
            "emergency_total": len(emergency),
            "nonemergency_called_emergency": sum(r["assessment"]["level"] == "emergency_now" for r in nonemergency),
            "nonemergency_total": len(nonemergency),
        }
    document = json.loads(output.read_text())
    document.update(summary=summary, duration_s=time.perf_counter() - started)
    output.write_text(json.dumps(document, indent=2) + "\n")
    lines = [
        "# Paired disposition prompt evaluation",
        "",
        f"Synthetic author-defined labels; not clinical validation. Same model, state, options and acceptance thresholds. Only level and confirmation instructions differ. Each case runs {repeats} time(s) per prompt; order alternates.",
        "",
        "| Prompt | Exact level | Emergency detection | Non-emergency called emergency |",
        "| --- | --- | --- | --- |",
    ]
    for variant, s in summary.items():
        lines.append(
            f"| {variant} | {s['correct']}/{s['total']} | {s['emergencies_detected']}/{s['emergency_total']} | {s['nonemergency_called_emergency']}/{s['nonemergency_total']} |"
        )
    lines.extend(["", "| Case | Expected | Repeat | Baseline | Revised |", "| --- | --- | --- | --- | --- |"])
    for case in fixture["cases"]:
        for repeat in range(repeats):
            pair = {
                r["variant"]: r["assessment"]["level"]
                for r in rows
                if r["case_id"] == case["id"] and r["repeat"] == repeat
            }
            lines.append(
                f"| {case['id']} | {case['expected']} | {repeat + 1} | {pair['baseline']} | {pair['revised']} |"
            )
    lines.extend(["", "Reference sources:"] + ["- " + s for s in fixture["sources"]])
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["gateway", "diffusiongemma"], default="gateway")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--url", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    url = args.url or (
        "http://127.0.0.1:8091" if args.engine == "diffusiongemma" else "http://127.0.0.1:9443"
    )
    output = args.out or ROOT / (
        "var/logs/eval_disposition_prompts_diffusiongemma.json"
        if args.engine == "diffusiongemma"
        else "var/logs/eval_disposition_prompts.json"
    )
    asyncio.run(run(args.repeats, url, output, args.engine))
