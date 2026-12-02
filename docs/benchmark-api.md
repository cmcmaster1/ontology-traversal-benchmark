# Tailnet benchmark API

Base URL: **http://127.0.0.1:8766**

Interactive API: `/docs`; schema: `/openapi.json`; workload description: `/benchmark/spec`.
This service runs on the MacBook and calls the specified decision gateway. The MacBook
must remain awake and online. Use the gateway's tailnet URL, not a PC-local loopback URL.
Access follows Tailscale ACLs; there is no additional application authentication.

## Start a run

```sh
curl -X POST http://127.0.0.1:8766/benchmark/runs \
  -H 'Content-Type: application/json' \
  -d '{"url":"http://127.0.0.1:9443","suite":"all","repeats":2}'
```

PowerShell:

```powershell
$base = 'http://127.0.0.1:8766'
$body = @{ url='http://127.0.0.1:9443'; suite='all'; repeats=2 } | ConvertTo-Json
$run = Invoke-RestMethod "$base/benchmark/runs" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$base/benchmark/runs/$($run.id)"
```

Returns HTTP 202 and an `id`. Only one job runs at once; another submission returns 409.
Poll `/benchmark/runs/{id}` for `status`, available artifacts and log tail. Statuses:
`running`, `complete`, `failed`, `cancelled`, `interrupted`.
Get `/benchmark/runs/{id}/results` for JSON results, or
`/benchmark/runs/{id}/artifacts/replay.md` and `.../short.md` for reports.
POST `/benchmark/runs/{id}/cancel` to stop a job. GET `/benchmark/runs` lists history.
Partial JSON results are provisional; require completed status for a full comparison.
HTTP error response bodies are saved when available. No automatic retries.

Suites: `short` (16 examples, both prompts), `replay` (4 evolving consultations),
`all` (short then replay). Installation smoke test: `suite=replay, simulate=true`.
Simulation results are explicitly marked and are not model performance results.
These fixtures are synthetic, author-labelled, and not clinical validation.
The replay uses segment/state updates and variable decision depth. The separate
`streaming` suite implements exact 128-token updates and 4–5 dependent stages across
append-only and rolling-state workloads. See `/benchmark/instrumentation` or
[streaming-benchmark.md](streaming-benchmark.md) for tokenizer and telemetry contracts.
Cache state is observational unless the streaming server reset extension is used. Run with an otherwise idle model server and record its configuration.

## Start / stop the local service

```sh
.venv/bin/python -m uvicorn backend.benchmark_api:app --host 127.0.0.1 --port 8766
tailscale serve --bg --https=9446 http://127.0.0.1:8766
```

One uvicorn worker only. Current background PID is recorded in `var/benchmark_api.pid`;
logs are in `var/logs/benchmark_api.log`. Job files persist in `var/benchmark_jobs/`.
The API process is not installed as a login/boot service; restart it after a reboot.
Disable its tailnet route with `tailscale serve --https=9446 off`.


## Streaming suite

```json
{
  "url": "http://127.0.0.1:9443",
  "suite": "streaming",
  "cycles": 8,
  "stages": 5,
  "batch_size": 4,
  "seed_tokens": 256,
  "rolling_tokens": 512,
  "cache_mode": "observe"
}
```

Requires server tokenizer endpoints or `tokenizer_file` on this API host.
For local tokenizer.json mode install the optional dependency with
`.venv/bin/python -m pip install 'tokenizers>=0.20'`.
The current decision gateway's published schema does not expose tokenizer or
cache telemetry routes: its server agent must implement the extensions in
[streaming-benchmark.md](streaming-benchmark.md), or supply the exact local tokenizer.
See `/benchmark/instrumentation` for the complete instructions over HTTP.
Without server cache counters, token increments are measured but prefill is unverified.
