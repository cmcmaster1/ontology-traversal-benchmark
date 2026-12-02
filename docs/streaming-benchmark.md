# Streaming benchmark and server prefill instrumentation

## API request

POST `/benchmark/runs`:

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

The tokenizer defaults to server endpoints at the gateway URL. Alternatively set
`tokenizer_url` to a separate tokenizer service, or `tokenizer_file` to the absolute
path of the exact deployed model's tokenizer.json **on the benchmark API host**.
Local tokenizer.json mode requires `pip install tokenizers`. A tokenizer from a
similarly named model is not sufficient. For GGUF, server-side tokenization using
the loaded llama.cpp model is the authoritative choice.

Runs are sequential: append-only first, rolling state second. `cycles=8` means a
seed cycle plus eight update cycles in each workload, not eight cycles total.
Each cycle has 4 or 5 dependent stages, each containing `batch_size` independent
questions. Each question uses both original and reversed option orders.
The default run submits 90 batch requests and 720 scoring readouts.
`all` retains its historical meaning (short test then consultation replay);
run `streaming` separately.

## Workload definition

- **Append-only:** the shared state is plain transcript text. Each subsequent prefix
  is byte append-only and an identical token prefix with exactly 128 added tokens.
  Tokenization excludes automatic BOS/EOS. The fixed seed includes a unique run ID
  to avoid answer-cache reuse across runs. Questions remain outside the transcript.
- **Rolling state:** the same expanding transcript drives updates, but the submitted
  state contains a changing structured review field, stable synthetic clinical facts,
  and a rolling transcript window of at most `rolling_tokens`. The state is a JSON
  object. The exact 128-token increment applies to the underlying full transcript,
  not the serialized JSON state. Facts and window turnover intentionally reduce
  prefix reuse. The JSON client token count is diagnostic; server serialization may
  differ. This is an app-like stress workload, not a claim to exactly replicate its
  semantic reducer or 16-turn window.
- **Stages:** the first batch checks care level, missing information, threat and
  evidence. Subsequent question topics and option sets depend on previous selected
  answers; each stage waits for the preceding batch. This is a speed workload with
  synthetic text, not a clinical accuracy evaluation. Run `short`/`replay` for accuracy.
- Prefix decoding is roundtrip checked. If a boundary is not valid for the supplied
  tokenizer, the job fails rather than estimating counts or silently changing the
  update size. No whitespace/token heuristic is used.

Per-cycle latency includes all sequential HTTP decision calls and result validation,
excluding transcript generation/tokenization and report checkpoint I/O. Per-stage
latency includes network, server queueing and inference. Initial cycles and later
cycles are reported separately. An initial cycle is not automatically a cold-cache
measurement; model warmup and server load remain additional factors.

## Required tokenizer endpoints (if no local tokenizer file)

Add these to the decision gateway using the tokenizer of the **resident model**:

`POST /benchmark/tokenize`

```json
{"text": "ASCII synthetic clinical transcript", "add_special_tokens": false}
```

Response:

```json
{"token_ids": [101, 202], "model": "actual-model-id", "tokenizer_sha256": "stable-tokenizer-fingerprint"}
```

`POST /benchmark/detokenize`

```json
{"token_ids": [101, 202]}
```

Response: `{"text":"decoded text"}`. Decode without stripping special tokens or
normalizing whitespace. Encode without implicit special tokens. Use the same
vocabulary, merges and settings as inference. With llama.cpp, wrap its loaded
model's tokenize/detokenize functions; with vLLM, use the engine's actual tokenizer.
These are proposed benchmark extensions, not endpoints supplied by upstream engines.
Do not substitute word counts. Existing servers without these routes fail clearly
unless an exact local tokenizer.json is supplied.

## Optional explicit cache control

`cache_mode=observe` does not change server cache state. The unique run ID prevents
identical full prompts across runs, but shared static-prefix caches may still be warm.

For `reset_per_workload`, implement `POST /benchmark/cache/reset`, accepting:

```json
{"run_id":"UUID", "workload":"append_only"}
```

Return `{"cleared":["answer","prefix"]}` only after both exact-answer cache and
prefix/KV caches have been cleared and pending work has been drained. Clear all
engine-side prefix caches as well as gateway caches. Serialize reset with inference.
If reset is unavailable or incomplete, the benchmark fails; it does not label an
observational run cold. Isolate this server during reset and benchmarking. The second
workload is also reset so it does not inherit the first workload's cache.

## Decision response telemetry

The client sends `X-Benchmark-Request-ID`, `X-Benchmark-Workload`,
`X-Benchmark-Cycle` and `X-Benchmark-Stage` headers with each normal
`POST /api/decide/batch`. Existing gateways can ignore these headers. Forward them
through the scheduler so engine readouts can be correlated with requests.

Keep the existing `results` response intact. Add optional top-level
`benchmark_telemetry` with a `readouts` array containing one item for every question
and option order, including exact-answer hits. Example (illustrative numbers):

```json
{
  "results": [],
  "benchmark_telemetry": {
    "schema_version": 1,
    "tokenizer_sha256": "same-fingerprint-as-tokenizer-endpoint",
    "readouts": [{
      "question_index": 0,
      "order": "original",
      "prompt_tokens": 1100,
      "cached_tokens": 800,
      "processed_tokens": 300,
      "context_tokens": 640,
      "context_cached_tokens": 512,
      "context_processed_tokens": 128,
      "previous_context_tokens": 512,
      "previous_context_lcp_tokens": 512,
      "answer_cache_hit": false,
      "cache_kind": "prefix_kv",
      "engine_prefill_ms": 12.3
    }]
  }
}
```

Also preserve any standard `usage` object. The client saves it verbatim; standard
usage.prompt_tokens alone does not prove how many tokens were actually processed.
Missing telemetry is reported as unavailable, never as zero or as successful prefill
verification. The response must still return real options/probabilities in `results`.

## How to instrument actual prefill

1. Capture the **final engine prompt token IDs**, after state serialization, templates,
   special tokens, question text and option-order construction. Log a prompt hash and
   model/tokenizer identity. HTTP state token counts are not final prompt token counts.
2. Mark the token span belonging to the shared clinical context in the actual prompt.
   Token boundaries can cross template delimiters. Define an attribution convention
   and use it consistently; report that convention. Prefer engine tokenization with
   offsets or explicitly delimit the context. Do not count question/option suffixes
   as transcript tokens.
3. At the engine's actual cache lookup/restore and prefill submission, capture the
   reused prefix/KV length and number of prompt positions actually evaluated. For
   llama.cpp this means instrumenting context restore and actual decode/prefill batch
   submissions, not merely the gateway request. For vLLM use per-request scheduler/cache
   and prefill accounting, not just generated usage counters. Avoid double counting
   across chunked prefill calls, batching or forward/reverse readouts.
4. Split counts into shared-context positions and other prompt positions. Assert
   `prompt_tokens = cached_tokens + processed_tokens` and
   `context_tokens = context_cached_tokens + context_processed_tokens` for each
   readout when there is no exact-answer shortcut. If the engine recomputes positions,
   report separate total evaluated positions; logical unique-position counts alone
   understate repeated GPU work. These fields measure unique positions; add a raw
   `evaluated_token_positions` counter for repeated work and preserve it in telemetry.
5. For the same run/workload/stage/question index/order in the preceding update cycle,
   calculate the longest common prefix of the **engine context tokens**. Return that
   as `previous_context_lcp_tokens`, and the prior length as `previous_context_tokens`.
   Later question branches may change; context-only accounting is deliberately separate
   from question suffix accounting. Include correlation IDs in server logs.
6. Exact-answer cache hits must be identified with `answer_cache_hit=true`. Do not
   report them as prefix-prefill successes. Original/reversed orders are distinct
   readouts; document any shared-prefix computation once versus per-readout logical
   reuse and include aggregate physical evaluated-token counts when supported.
7. A client verdict of `verified_128_context_tokens_processed` requires: 128 extra
   server context tokens; an unchanged full prior context token prefix; all those
   prior context tokens cached; exactly 128 new context positions processed; and
   explicitly no exact-answer cache hit. This is a context-only claim, not that total
   prompt prefill was 128. For strong GPU-work verification also inspect physical
   evaluated-position counters and server logs.

Expect extra work from question/option suffixes, BOS/template tokens, cache block
rounding, eviction or limited snapshot positions. If cache restores only to a
256-token boundary, processing can exceed 128 even when prefix caching works.
If question text precedes the transcript, cross-question prefix sharing may be limited.
If the old question suffix follows the old transcript, it will be replaced after the
transcript grows: the entire old prompt is not an unchanged prefix of the new prompt.
Report actual behavior, rather than assuming batching guarantees one shared prefill.

## Artifacts

`streaming.json` is checkpointed after every stage. It includes both workloads,
exact transcript counts, all states/questions/answers, per-stage and cycle latency,
raw usage/telemetry and verification verdicts. `streaming.md` summarizes latency.
API status and artifact routes are unchanged. Results are provisional until status
is complete. No automatic retries; failed HTTP responses are captured separately.
