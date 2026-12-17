# Bounded live DSPy VisiLang trial

Experimental package `0.1.0a6` adds a separate live transport and a frozen
eight-case synthetic experiment. The deterministic proposal implementation and
fixtures from `0.1.0a5` remain unchanged. The proposal API still validates against
host-pinned source authority and never evaluates or admits runtime execution.

## Fixed profile

The provider is OpenAI, model snapshot `gpt-4.1-mini-2025-04-14`, at the fixed
`https://api.openai.com/v1/chat/completions` endpoint. DSPy remains pinned to
3.4.1. This is a compatibility trial, not a recommendation that this older model
is best. The snapshot is deprecated with shutdown announced for 14 January 2027.
Availability and pricing were checked on 31 October 2026 against the official
[model page](https://developers.openai.com/api/docs/models/gpt-4.1-mini),
[deprecations](https://developers.openai.com/api/docs/deprecations), and
[Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
Recheck these assumptions before a later trial; this implementation does not
silently switch model or provider if access fails.

The fixed trial uses two development cases followed by six final cases. All
tasks, scalar files, registries, evaluator-only oracles, protocol settings and
implementation hashes are frozen before the first call. The final split is a
tiny predeclared synthetic set, not an independent population benchmark. There
is no tuning between splits, optimizer, corrective call or automatic resume.

The limits are:

- Eight HTTP attempts per session at most, one per candidate, no retries.
- 16 KiB serialized request, 1,536 generated tokens and 64 KiB raw response.
- $0.25 reservation allowance; every attempted request permanently reserves
  $0.02. Eight requests reserve at most $0.16. Errors never refund a reservation.
- 45-second per-call and 600-second session deadline checks. HTTP connect/read/
  write/pool waits are bounded to remaining time, and streamed chunks and late
  returns are checked. These are phase/read limits and late-return rejection,
  **not forced process interruption** of arbitrary blocking DNS/TLS/HTTP code.

The price assumptions are $0.40 per million input tokens and $1.60 per million
output tokens. Observed prompt/completion counts produce a conservative usage
estimate without cached-input discounts. This is not an invoice, tax-inclusive
total or provider-side account spending cap. Missing/invalid usage, model drift,
HTTP errors, truncation and transport failures stop the trial. Unknown remote
outcomes retain a reservation and unknown cost, never an invented zero.

## Public seam and custody

`dspy_visilang_live.LiveSession(api_key, max_calls=8,
max_spend_nanodollars=250000000, before_attempt=None)` is an explicitly created
session. `propose(request, *, registry, source_root, session)` uses the existing
`ProposalRequest` and deterministic candidate validator. Imports and session
construction make no network calls or credential lookups. The live API is
separate from the frozen fixture engine and does not pretend to be a fixture.

Only task text, a reduced host-selected lexical catalog and context constraints
enter DSPy. Raw scalar values, filesystem paths, source IDs, hashes and scoring
oracles are not added to model inputs. The host task text is sent as supplied.
The model cannot supply registry authority. Source files are checked by the
unchanged workbench compiler, and accepted output retains
`execution=NOT_RUN`, `intent=NOT_ESTABLISHED`. A valid-but-wrong candidate stays
wrong in the separate semantic score; it is never repaired automatically.

The transport sends one text-only request with `n=1`, `store=false`, no tools,
no redirects, no environment proxies, no transport/SDK retries and no response
cache. DSPy parser fallback, inherited callbacks and history are disabled.
`store=false` is a request setting, not a claim of zero provider retention.
The Authorization header is never included in artifacts or exception messages.
Literal and decoded credential reflection paths are rejected and tested.

Trace records include exact non-credential request bodies and, after successful
HTTP and credential/JSON checks, response bodies, plus hashes, bytes, usage,
finish reason, model and elapsed time. Provider error bodies and invalid JSON
are not retained as text. Credential-reflection failures discard raw body fields.
Treat all saved model text as untrusted data. No artifact loader executes it.

## Running a new trial

With Python 3.12+ and the package's optional `[dspy]` dependency installed:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_live_trial/runner.py prepare /tmp/visilang-live-trial
```

Retain the returned manifest SHA-256 independently. Preparation is offline and
requires a new directory. After configuring `OPENAI_API_KEY` locally, explicitly
run once:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_live_trial/runner.py run /tmp/visilang-live-trial --manifest-sha256 RETAINED_DIGEST
```

Never put a key in a command argument or saved trial artifact. The Python runner
also accepts an explicit credential from the host's existing secure configuration.
No credential file is bundled with this package.

The runner exclusively creates `RUN_STARTED.json`, then fsyncs a permanent
uncertain-outcome attempt journal **before** sending each HTTP request. Per-case
results and the final report use new files and never overwrite observations.
Frozen files and code pins are checked before and after each case. A stopped or
interrupted run cannot be resumed: a remote request may already have been billed.
Any follow-up is a distinct trial with a new frozen set and explicit budget.

The runner explicitly evaluates admitted candidates only for known-answer
comparisons. Exact plan comparison includes the task-prescribed IDs/order and
bound values; arithmetic comparison includes total/count/valid and distinguishes
valid zero from unknown evidence. Abstention is scored separately. `COMPLETED`
means the pass finished, not that its semantic scores passed. Read the separate
development/final scores and operational-failure/NOT_RUN counts.

See the [verification and live results](VISILANG_LIVE_TRIAL_VERIFICATION.md).
This stage adds no float64 syntax, changes no exact integer/float64 runtime
contract, and makes no production, GPU, formal-proof or generalization claim.
