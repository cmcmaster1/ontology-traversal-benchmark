"""Command-line entry point.

    uv run clinical-demo serve                 # run the clinical backend
    uv run clinical-demo cases                 # list synthetic consultations
    uv run clinical-demo replay case1_pmr_gca  # run a case through the pipeline
    uv run clinical-demo eval                   # offline evaluation report
    uv run clinical-demo status                 # component and data-boundary report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from backend.config import Settings, get_settings


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=args.host or settings.backend_host,
        port=args.port or settings.backend_port,
        log_level=settings.log_level,
        reload=args.reload,
    )
    return 0


def cmd_cases(_args: argparse.Namespace) -> int:
    from backend.orchestration.cases import load_cases

    for case in load_cases():
        print(f"{case.id:36s} {len(case.script):3d} segments  {case.title}")
        print(f"{'':36s} {case.note}")
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    from backend.app import build_context

    context = build_context()
    asr_available, asr_detail = context.asr_status()
    _print_json(
        {
            "decision_engine": {
                "name": context.engines.jev.name,
                "simulated": context.engines.jev.simulated,
                "available": context.engines.jev.available,
                "mode": context.settings.resolved_jev_mode(),
            },
            "local_qwen": {
                "model": context.settings.qwen_model,
                "base_url": context.settings.qwen_base_url,
                "mode": context.settings.qwen_mode,
            },
            "asr": {"name": context.asr.name, "available": asr_available, "detail": asr_detail},
            "ontology": {
                "version": context.ontology.diseases.version,
                "mesh_release": context.ontology.diseases.mesh_release,
                "diseases": len(context.ontology.diseases.diseases),
                "families": len(context.ontology.diseases.families),
                "reasoning_nodes": len(context.ontology.reasoning.nodes),
            },
            "watchers": len(context.watcher_pack.watchers),
            "data_boundary": {
                "local": ["audio", "Omi transcription", "Qwen", "ontology"],
                "external": (["TypeSafe Jev (selected structured patient context)"]
                             if context.settings.resolved_jev_mode() == "live" else []),
                "redaction_enabled": context.settings.redact_before_typesafe,
            },
        }
    )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from backend.app import build_context
    from backend.orchestration.cases import find_case
    from backend.orchestration.replay import ReplayRunner

    case = find_case(args.case_id)
    if case is None:
        print(f"unknown case {args.case_id}", file=sys.stderr)
        return 2

    async def run() -> int:
        context = build_context(Settings())
        consultation = context.manager.create(title=case.title, note=case.note)
        runner = ReplayRunner(consultation, case)
        runner.realtime = not args.fast
        await consultation.start()
        result = await runner.run(realtime=not args.fast)

        print("")
        print(f"case: {case.title}")
        print(f"segments: {result.segments_fed}")
        print(f"state version: {consultation.state.version}")
        print(f"facts: {len(consultation.state.all_facts())}")
        print("")
        print("insights raised:")
        for insight in consultation.insights:
            print(
                f"  [{insight.severity:8s}] {insight.watcher_id} "
                f"p={insight.jev_probability:.2f} (threshold {insight.threshold:.2f})"
            )
            for line in insight.evidence[:3]:
                print(f"           {line}")
        if not consultation.insights:
            print("  none")

        if args.question:
            answer = await consultation.ask(args.question)
        else:
            answer = await consultation.ask("What are the top differentials?")

        print("")
        print(f"question: {answer.request}")
        print(f"intent: {answer.intent} (ambiguous={answer.intent_ambiguous})")
        print(f"round trips: {answer.rounds}, questions: {answer.questions_asked}")
        print(f"latency: total {answer.total_latency_ms:.0f} ms, Jev {answer.jev_latency_ms or 0:.0f} ms")
        print("")
        print(answer.rendered_text)
        print("")
        if args.trace:
            print("decision trace (most recent 40 records):")
            for record in consultation.traces.recent(40):
                print(
                    f"  {record.kind:14s} {str(record.label)[:60]:60s} "
                    f"noul={record.noul if record.noul is None else round(record.noul, 3)}"
                )
        await consultation.stop()
        await context.engines.jev.aclose()
        await context.engines.llm.aclose()
        return 0

    return asyncio.run(run())


def cmd_eval(args: argparse.Namespace) -> int:
    from backend.eval.harness import EvalHarness

    async def run() -> int:
        harness = EvalHarness(Settings())
        report = await harness.run_all()
        markdown = report.to_markdown()
        if args.out:
            Path(args.out).write_text(markdown)
            print(f"wrote {args.out}")
        if args.json:
            Path(args.json).write_text(
                json.dumps(
                    {"aggregate": report.aggregate(), "outcomes": [outcome.to_dict() for outcome in report.outcomes]},
                    indent=2,
                    default=str,
                )
            )
            print(f"wrote {args.json}")
        print(markdown)
        return 0

    return asyncio.run(run())


def cmd_distill(args: argparse.Namespace) -> int:
    """Run consultations and export the decision log as local-scorer training data.

    Labels come from whichever engine is configured: run with TypeSafe Jev present and
    the export distils Jev's judgments into a small local model. The JSONL format is
    shared by jevlike and jevbetter.
    """

    from backend.app import build_context
    from backend.orchestration.cases import find_case, load_cases
    from backend.orchestration.replay import ReplayRunner

    async def run() -> int:
        context = build_context(Settings())
        engine = context.engines.jev
        print(f"engine: {engine.name} (simulated={engine.simulated})")
        print(f"decisions are labelled by: {engine.name}")

        # Generated states first: scaling the distillation set needs volume, and four
        # hand-written consultations cannot supply it.
        if args.generate:
            from backend.orchestration.synthetic import generate_states

            states = generate_states(context.ontology, args.generate, seed=args.seed)
            print(f"generated {len(states)} synthetic states across "
                  f"{len({state.family for state in states})} specialties")
            questions = ["What are the top differentials?", "What should I investigate next?"]
            for index, synthetic in enumerate(states, start=1):
                consultation = context.manager.create(
                    title=f"generated {index}: {synthetic.disease_id}", note="synthetic, generated"
                )
                consultation.state.demographics.age = synthetic.state["patient"]["demographics"]["age"]
                consultation.state.demographics.sex = synthetic.state["patient"]["demographics"]["sex"]
                consultation.state.presenting_problem = synthetic.state["patient"]["presenting_problem"]
                import random as _random

                from backend.orchestration.synthetic import conversation

                # A conversational rendering whose wording comes from the lexicon, so the
                # reducer recognises it and the resulting state has a deployment-shaped
                # form rather than one built from injected facts.
                for offset, (speaker, utterance) in enumerate(
                    conversation(synthetic, _random.Random(index))
                ):
                    segment = consultation.add_segment(
                        utterance, offset * 3.0, offset * 3.0 + 2.5,
                        speaker=speaker, source="asr", final=True,
                    )
                    if segment is not None:
                        await consultation.reduce_segments([segment.id])
                for question in questions:
                    await consultation.ask(question)
                await consultation.run_surveillance()
                await consultation.stop()
                if index % 20 == 0:
                    print(f"  {index}/{len(states)} states, {context.decision_log.stats()['decisions']} decisions logged")

        case_ids = [case.id for case in load_cases()] if args.cases == "all" else [args.cases]
        questions = [
            "What are the top differentials?",
            "Could this be GCA?",
            "What should I investigate next?",
        ]
        for case_id in case_ids:
            case = find_case(case_id)
            if case is None:
                print(f"  ! unknown case {case_id}")
                continue
            consultation = context.manager.create(title=case.title, note=case.note)
            runner = ReplayRunner(consultation, case)
            await consultation.start()
            await runner.run(realtime=False)
            for question in questions:
                await consultation.ask(question)
            await consultation.run_surveillance()
            await consultation.stop()
            print(f"  {case_id}: {len(consultation.state.all_facts())} facts, "
                  f"{len(consultation.insights)} insights, {len(consultation.answers)} answers")

        log = context.decision_log
        if log is None:
            print("decision logging is disabled (DECISION_LOG_ENABLED=false)")
            return 2
        stats = log.stats()
        print(f"\nlogged decisions: {stats}")

        if engine.simulated and not args.allow_simulated:
            print(
                "\nrefusing to export labels from the simulated engine: they are demonstration "
                "values, not judgments. Use a live TypeSafe key or a trained local scorer, or pass "
                "--allow-simulated to export them anyway for pipeline testing."
            )
            return 2

        out = Path(args.out)
        total = log.to_jsonl(out, min_confidence=args.min_confidence)
        print(f"wrote {total} rows to {out} (min confidence {args.min_confidence})")

        if args.validation:
            rows = out.read_text().splitlines()
            split = max(1, int(len(rows) * args.validation_fraction))
            validation = Path(args.validation)
            validation.parent.mkdir(parents=True, exist_ok=True)
            validation.write_text("\n".join(rows[:split]) + "\n")
            out.write_text("\n".join(rows[split:]) + ("\n" if rows[split:] else ""))
            print(f"wrote {split} validation rows to {validation}, {len(rows) - split} train rows to {out}")

        print("\nnext:")
        print("  uv pip install git+https://github.com/olanotolu/jevbetter")
        print(f"  jevbetter-train {out} --validation {args.validation or 'VAL.jsonl'} --output runs/clinical.pt")
        print("  then set JEV_MODE=local and JEV_SCORER_CHECKPOINT=runs/clinical.pt")
        await engine.aclose()
        return 0

    return asyncio.run(run())


def cmd_train_scorer(args: argparse.Namespace) -> int:
    """Train the MLX option scorer on exported decision data. No torch involved."""

    from backend.typesafe.mlx_scorer import ScorerConfig, train

    config = ScorerConfig(dim=args.dim, hidden=args.hidden, context_tokens=args.context_tokens)
    print(f"training MLX scorer: dim={config.dim} hidden={config.hidden} buckets={config.hash_buckets}")
    print(f"  data:       {args.data}")
    print(f"  validation: {args.validation or '(split from training data)'}")

    report = train(
        Path(args.data),
        validation_path=Path(args.validation) if args.validation else None,
        out_path=Path(args.out),
        config=config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        init_from=Path(args.init_from) if args.init_from else None,
        freeze_encoder=args.freeze_encoder,
    )

    print("")
    print(f"  trainable parameters    : {report.trainable_params:,}"
          + (" (encoder frozen: head only)" if report.frozen_encoder else ""))
    print(f"  epochs run              : {report.epochs}")
    print(f"  train / validation rows : {report.train_rows} / {report.validation_rows}")
    print(f"  validation top-1        : {report.validation_top1:.3f}")
    print(f"  validation top-3        : {report.validation_top3:.3f}")
    print(f"  expected calibration err: {report.expected_calibration_error:.4f}")
    print(f"  shuffled-context control: {report.shuffled_control_top1:.3f}")
    print(f"  fitted temperature      : {report.temperature:.2f}")
    print(f"  seconds                 : {report.seconds:.1f}")
    print(f"  wrote {args.out} and {Path(args.out).with_suffix('.json')}")

    if report.validation_rows < 20:
        print("")
        print("  note: the validation set is very small, so these numbers are indicative only.")
    if report.shuffled_control_top1 and report.validation_top1 <= report.shuffled_control_top1 + 0.05:
        print("  warning: the model does not clearly beat the shuffled-context control,")
        print("           which means it is not reading the context. More data is needed.")
    print("")
    print("  deploy with:  JEV_MODE=local JEV_SCORER_CHECKPOINT=" + str(args.out))
    return 0


def cmd_extract_embeddings(args: argparse.Namespace) -> int:
    """Encode a decision set with a frozen pretrained encoder. Runs once; cached."""

    from backend.typesafe.mlx_scorer import EncoderCache, MlxPretrainedEncoder, build_embeddings, save_embeddings

    out = Path(args.out)
    cache = EncoderCache(out / "encoder_cache.npz")
    encoder = MlxPretrainedEncoder(args.encoder, cache=cache, batch_size=args.batch_size)
    print(f"encoder: {args.encoder}")

    for split, data in (("train", args.data), ("validation", args.validation)):
        if not data or not Path(data).exists():
            print(f"{split}: skipped ({data!r} not found)")
            continue
        print(f"{split}: {data}")
        dataset = build_embeddings(Path(data), encoder, log=print)
        save_embeddings(out / f"{split}.npz", dataset)
        print(f"  wrote {out / (split + '.npz')}  ({len(dataset)} rows, dim {dataset.context.shape[1]})")

    cache.save()
    print(f"\n{cache.stats}")
    print("next: clinical-demo train-head --embeddings " + str(out))
    return 0


def cmd_train_head(args: argparse.Namespace) -> int:
    """Train the decision head on frozen encoder embeddings. No encoder training."""

    from backend.typesafe.mlx_scorer import HeadConfig, load_embeddings, train_head

    embedding_dir = Path(args.embeddings)
    train_data = load_embeddings(embedding_dir / "train.npz")
    validation_path = embedding_dir / "validation.npz"
    validation_data = load_embeddings(validation_path) if validation_path.exists() else train_data

    import json as _json

    sidecar = Path(args.out).with_suffix(".json")
    encoder_model = args.encoder
    if sidecar.exists():
        encoder_model = _json.loads(sidecar.read_text()).get("encoder_model", encoder_model)
    config = HeadConfig(
        encoder_model=encoder_model,
        encoder_dim=int(train_data.context.shape[1]),
        hidden=args.hidden,
    )
    print(f"head: encoder={config.encoder_model} dim={config.encoder_dim} hidden={config.hidden}")

    report = train_head(
        train_data,
        validation_data,
        out_path=Path(args.out),
        config=config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
    )

    print("")
    print(f"  trainable head parameters: {report.trainable_params:,}")
    print(f"  train / validation rows  : {report.train_rows} / {report.validation_rows}")
    print(f"  validation top-1         : {report.validation_top1:.3f}")
    print(f"  validation top-3         : {report.validation_top3:.3f}")
    print(f"  majority-class baseline  : {report.majority_baseline:.3f}")
    print(f"  shuffled-context control : {report.shuffled_control_top1:.3f}")
    print(f"  expected calibration err : {report.expected_calibration_error:.4f}")
    print(f"  fitted temperature       : {report.temperature:.2f}")
    print(f"  class-balanced loss      : {report.balanced}")
    print(f"  seconds                  : {report.seconds:.1f}")
    print(f"  wrote {args.out} and {sidecar}")
    if report.group_accuracy:
        print("")
        print("  accuracy by question family (this is where failures hide):")
        for group, values in report.group_accuracy.items():
            print(f"    {group:14s} n={int(values['rows']):5d}  accuracy {values['accuracy']:.3f}")

    lift = report.validation_top1 - report.majority_baseline
    print("")
    print(f"  lift over majority class : {lift:+.3f}")
    if report.shuffled_control_top1 and report.validation_top1 <= report.shuffled_control_top1 + 0.05:
        print("  warning: does not clearly beat the shuffled-context control; it is not reading context")
    print(f"  deploy with:  JEV_MODE=local JEV_SCORER_CHECKPOINT={args.out}")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    import urllib.request

    settings = get_settings()
    url = f"http://{args.host or settings.backend_host}:{args.port or settings.backend_port}/api/metrics"
    with urllib.request.urlopen(url, timeout=10) as response:
        _print_json(json.loads(response.read()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clinical-demo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the clinical backend")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    cases = sub.add_parser("cases", help="list synthetic consultations")
    cases.set_defaults(func=cmd_cases)

    status = sub.add_parser("status", help="report components and the data boundary")
    status.set_defaults(func=cmd_status)

    replay = sub.add_parser("replay", help="run a synthetic consultation through the pipeline")
    replay.add_argument("case_id", help="case id, e.g. case1_pmr_gca")
    replay.add_argument("--question", help="question to ask after the replay")
    replay.add_argument("--trace", action="store_true", help="print the decision trace")
    replay.add_argument("--fast", action="store_true", help="skip real-time pacing")
    replay.set_defaults(func=cmd_replay)

    evaluate = sub.add_parser("eval", help="run the offline evaluation report")
    evaluate.add_argument("--out", help="write the markdown report here")
    evaluate.add_argument("--json", help="write the JSON report here")
    evaluate.set_defaults(func=cmd_eval)

    distill = sub.add_parser("distill", help="export the decision log as local-scorer training data")
    distill.add_argument("--out", default="var/distill/train.jsonl")
    distill.add_argument("--validation", default="var/distill/validation.jsonl")
    distill.add_argument("--validation-fraction", type=float, default=0.2)
    distill.add_argument("--min-confidence", type=float, default=0.6)
    distill.add_argument("--cases", default="all", help="case id, or 'all'")
    distill.add_argument("--generate", type=int, default=0, help="also generate N varied synthetic states from the ontology")
    distill.add_argument("--seed", type=int, default=0)
    distill.add_argument("--allow-simulated", action="store_true", help="export even when labels come from the demo engine")
    distill.set_defaults(func=cmd_distill)

    scorer = sub.add_parser("train-scorer", help="train the MLX local scorer on exported decisions")
    scorer.add_argument("--data", default="var/distill/train.jsonl")
    scorer.add_argument("--validation", default="var/distill/validation.jsonl")
    scorer.add_argument("--out", default="var/models/clinical_scorer.npz")
    scorer.add_argument("--epochs", type=int, default=60)
    scorer.add_argument("--batch-size", type=int, default=8)
    scorer.add_argument("--learning-rate", type=float, default=3e-3)
    scorer.add_argument("--patience", type=int, default=12)
    scorer.add_argument("--dim", type=int, default=128)
    scorer.add_argument("--hidden", type=int, default=256)
    scorer.add_argument("--context-tokens", type=int, default=512)
    scorer.add_argument("--init-from", default="", help="start from this checkpoint before training")
    scorer.add_argument("--freeze-encoder", action="store_true", help="fine-tune only the decision head; the encoder is frozen")
    scorer.set_defaults(func=cmd_train_scorer)

    extract = sub.add_parser("extract-embeddings", help="encode a decision set with a frozen pretrained encoder")
    extract.add_argument("--data", default="var/distill_v2/train.jsonl")
    extract.add_argument("--validation", default="var/distill_v2/validation.jsonl")
    extract.add_argument("--out", default="var/embeddings")
    extract.add_argument("--encoder", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    extract.add_argument("--batch-size", type=int, default=32)
    extract.set_defaults(func=cmd_extract_embeddings)

    head = sub.add_parser("train-head", help="train the decision head on frozen encoder embeddings")
    head.add_argument("--embeddings", default="var/embeddings")
    head.add_argument("--out", default="var/models/head.npz")
    head.add_argument("--encoder", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    head.add_argument("--epochs", type=int, default=80)
    head.add_argument("--batch-size", type=int, default=32)
    head.add_argument("--learning-rate", type=float, default=3e-3)
    head.add_argument("--patience", type=int, default=15)
    head.add_argument("--hidden", type=int, default=512)
    head.set_defaults(func=cmd_train_head)

    metrics = sub.add_parser("metrics", help="fetch live metrics from a running backend")
    metrics.add_argument("--host")
    metrics.add_argument("--port", type=int)
    metrics.set_defaults(func=cmd_metrics)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
