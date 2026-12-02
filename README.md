# Medical ontology traversal benchmark

Contains the production decision adapter, prompts, acceptance gates, clinical-state reducer,
16 synthetic urgency examples, four full consultation scripts, and a runner for comparing decision gateways.
No model weights, credentials, patient records, local database, or Mac environment are included.
The remote-gateway benchmarks run on Windows or Linux without MLX, ASR, or a GPU on the client.
Python 3.12 or newer is required. The model server must expose the documented decision API.

## Windows PowerShell

Open PowerShell in the repository, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_benchmark.py --url http://127.0.0.1:9443 --out results\my-model
```

To test the gateway on the hosting PC directly, replace the URL with its actual local
HTTP listener, for example `http://127.0.0.1:9443`. Port 9443 is an example; use the URL of your own decision gateway. Do not append `/docs`
or `/api/decide`, and do not use private engine ports 18002/18003.
If `py -3.12` is unavailable, install Python 3.12+ or use the matching installed version.

## Linux / WSL

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_benchmark.py --url http://127.0.0.1:9443 --out results/my-model
```

## Run separately

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --suite short --url http://127.0.0.1:9443 --out results\my-model
.\.venv\Scripts\python.exe run_benchmark.py --suite replay --url http://127.0.0.1:9443 --out results\my-model
```

Use a fresh output folder for every model/configuration. Run one benchmark at a time,
and avoid OCR/ASR or other workloads sharing the GPU. Keep the model fixed during a run.
There are no automatic request retries; a failure is saved and the runner exits nonzero.
Rerunning with the same output folder overwrites results. Server cache state is uncontrolled:
repeats can reuse cached answers and are not independent patients. For rigorous speed
comparisons, repeat under comparable server load and record cold/warm cache conditions.

An offline installation check (not a decision-model benchmark):

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --suite replay --simulate --out results\smoke
```

## What is measured

The replay suite uses beam search through the demonstration disease ontology. Each differential records its strategy, candidate IDs and recall over the candidates returned. The export uses the existing replay harness with beam enabled. Synthetic expectations provide engineering coverage for the four cases.

- **Short suite:** 16 cases, two repeats per prompt, original and revised wording: 64
  calls with four typed questions each. Measures exact urgency, emergency detection,
  false emergency escalations, probabilities and latency. Alternates prompt order.
- **Replay:** four evolving consultations, using real gateway decisions, deterministic
  state reduction, and simulated ASR/prose. Measures intent routing, differential recall,
  named watchers, generic urgency, alert transcript segment and decision latency.
- The generic urgency assessment and named watchers are separate metrics.
- Urgency levels: emergency now, planned hospital care, close outpatient followup,
  routine outpatient, insufficient information. Gates remain unchanged (level 0.65,
  emergency confirmation 0.60, supporting evidence required for escalation).
- Menus with more than ten options use the production hierarchical probability adapter.
- Labels are author-defined synthetic expectations, not clinical validation.

## Output

`short.json`/`short.md`: all cases, both prompt texts, model identity, individual assessments
and aggregate results. Short JSON is checkpointed after each call.
`replay.json`/`replay.md`: per-case results, latency and alert timing. Replay JSON is
checkpointed after each case; `status=complete` confirms completion. Failed replay writes
case and error; HTTP failures additionally save response body and synthetic request.
`deployment.json` and `endpoint_guide.md`: health, URL, run timestamp and endpoint docs.
The full model identity is captured by the short suite. Save the model configuration
separately for replay-only runs.

## Code and test text

- `run_benchmark.py`: portable runner.
- `scripts/eval_disposition_prompts.py`: exact paired test previously used.
- `tests/fixtures/disposition/urgency_cases.json`: short scenarios and expected labels.
- `tests/fixtures/disposition/baseline_prompt.json`: original instructions.
- `backend/typesafe/questions.py`: revised instructions and option text.
- `backend/orchestration/disposition.py`: source selection and acceptance logic.
- `backend/ontology/cases/*.yaml`: full consultation text and expectations.
- `backend/eval/harness.py`: replay scoring.
- `backend/typesafe/gateway.py`: request formatting and probability mapping.

The included backend contains optional local model implementations for completeness;
those paths require their own platform dependencies. Use the gateway mode above on the PC.

## Streaming extension

Use `--suite streaming --cycles 8 --stages 5 --batch-size 4`. Both append-only and
rolling-state workloads use exact 128-token transcript updates. Supply
`--tokenizer-file /path/to/exact/tokenizer.json` or implement server tokenizer
endpoints. See `docs/streaming-benchmark.md` for instrumentation, cache control,
processed/cached token counts and verification rules. No estimated tokenizer fallback.
The API can also be hosted with `python -m uvicorn backend.benchmark_api:app`.
