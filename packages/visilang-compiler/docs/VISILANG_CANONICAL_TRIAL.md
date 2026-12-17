# Canonical-spelling guidance and a separately frozen live retest

Experimental package `0.1.0a7` adds an inert request helper and a separate
experiment. All earlier source modules, experiments, live observations, parser
rules, source-authority checks and exact integer/float64 contracts are preserved.

The first live trial produced four unsupported `alpha_1`/`beta_2` spellings.
This follow-up adds a fixed instruction to copy each selected catalog entry's
`safe` string exactly, including braces. Its generic example distinguishes
`sensor_{2}` from invalid `sensor_2`; the example does not add an available symbol
or disclose a case answer. Guidance changes serialization only. It does not
rewrite model output, relax the parser, pick sources or evaluate a program.

## Request helper

`visilang_canonical_guidance.guide_request(request)` returns a fresh
`ProposalRequest` whose task is the original task followed by fixed `GUIDANCE`.
The original request, selected declarations, edge budget and empty-program policy
are preserved. Normal request-size validation still applies; oversized guided
requests fail before any provider call. Imports and guidance construction need
no optional runtime or credential. Apply the helper once to the original request.

Pass the guided request to the unchanged `dspy_visilang_live.propose` API with
the host-pinned registry, source root and explicit `LiveSession`. There is no
global signature mutation, alternate transport, output repair or automatic
execution. The result's request hash identifies the actual guided request.

## Separately frozen diagnostic retest

`experiments/visilang_canonical_trial/runner.py` retains the first trial's eight
cases, task wording, contexts, scalar records and exact scoring oracles. Only the
extra task guidance is planned to change in the provider payload. This is a
**same-case diagnostic retest**, not an unseen holdout. The inherited development
and final labels are reported for comparison; neither split is newly unseen.
One repeat cannot establish causality or generalization, even at temperature 0.

Preparation writes 48 frozen input files: six per case, including both the
original request and the guided request. The manifest pins all inputs, guidance,
current implementation and previous runner, and identifies the prior trial's
manifest. Verification checks exact expected filenames and the guided/original
request relationship before any call. All cases are frozen before the first
request; no tuning occurs between splits.

The prior manifest is retained as:

`dd1236e688c4d33f91f190195a24828052d93a282a148da5511505e9e116414a`

The unchanged live transport uses OpenAI `gpt-4.1-mini-2025-04-14`, DSPy 3.4.1,
at most eight requests, one per case, no retries, 1,536 output tokens, 16 KiB
request and 64 KiB response caps. Each request permanently reserves $0.02;
the allowance is $0.25 and eight reservations total $0.16. Usage-derived costs
are estimates, not invoices or a provider-side account cap. The old transport's
phase/read timeouts and late-return checks are unchanged; they are not forced
process interruption.

The [official model rates](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
were rechecked on 31 October 2026: $0.40 per million input tokens and $1.60 per
million output tokens. The snapshot remains deprecated; the previous availability
limit and [transport caveats](VISILANG_LIVE_TRIAL.md) apply. There is no automatic
model/provider substitution.

## Commands

With the package and optional `[dspy]` extra installed, prepare a new folder:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_canonical_trial/runner.py prepare /tmp/visilang-canonical-trial
```

Retain the printed manifest SHA-256 independently. After configuring
`OPENAI_API_KEY` locally, run that frozen bundle once:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_canonical_trial/runner.py run /tmp/visilang-canonical-trial --manifest-sha256 RETAINED_DIGEST
```

The runner requires a new directory, exclusively creates a run marker, fsyncs
attempt journals before HTTP, and saves observations without overwriting files.
Operational failures stop the pass; uncertain remote outcomes retain their
reservations. No stopped/completed trial may be resumed automatically.

Only the synthetic tasks, lexical catalog and bounded constraints enter the
provider. Oracles, scalar values and source files stay local. Candidate validation
and semantic scoring are separate; the runner explicitly evaluates known-answer
candidates through the unchanged exact runtime. Proposal results retain
`execution=NOT_RUN` and `intent=NOT_ESTABLISHED`. Malformed spellings must still
be rejected if the model returns them.

See [verification and observed results](VISILANG_CANONICAL_TRIAL_VERIFICATION.md).
