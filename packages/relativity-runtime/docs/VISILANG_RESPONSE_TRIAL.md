# Explanation and polarity guidance: bounded diagnostic retest

Experimental package `0.1.0a8` adds an inert request helper and a separate
experiment. All earlier source files, experiments, prompts and observations
remain unchanged. The validator, source authority and exact integer/float64
runtime contracts are not modified.

The canonical-spelling run returned three envelopes without the required
`explanation` field. It also returned a valid-zero program with unknown rather
than aligned polarity. The new guidance addresses these observed failures while
retaining the original spelling guidance.

## Guidance and public API

`visilang_response_guidance.guide_request(original_request)` copies the original
`ProposalRequest`, applies the unchanged canonical-spelling helper, then appends
the new fixed `GUIDANCE`. Pass the result to the unchanged live proposal API.
Apply this helper once to the original request, not to an already guided one.
The original declaration, selected symbols, edge budget and empty-program policy
are preserved. The existing task-size bound applies after both guidance blocks;
overflow fails before any provider call. Import/construction remain inert.

The fixed guidance says:

- The outer object must contain exactly `schema`, `decision`, `source`, and
  `explanation`. `explanation` must always be a JSON string, for both propose and
  abstain. For abstention it must be a nonempty reason, and source must be empty.
- Aligned polarity maps to `⊕`, opposed to `⊖`, and explicitly unknown to `?`.
  Hidden or zero scalar values do not change the task's requested polarity.
- Preserve the task's IDs/order, symbols, eligibility, context and destination;
  check field completeness and each edge's polarity before returning one response.

This is prompt guidance only. It does not fill omitted fields, rewrite returned
glyphs, normalize source, authorize execution or make a corrective model call.
Missing `explanation` remains a rejection. A schema-valid but task-wrong polarity
can still validate and must fail the separate semantic oracle comparison.

## Separately frozen trial

The new runner is `experiments/visilang_response_trial/runner.py`. It keeps the
same eight cases and exact local oracles as both prior live trials. This is a
same-case diagnostic retest; the development/final labels do not imply unseen
holdouts. No causal attribution or generalization claim follows from one repeat.
Only the added response guidance is intended to change in provider requests
relative to the canonical-spelling run.

Preparation freezes 56 files: original request, canonical-only request, combined
guided request, registry, two scalar files and oracle for each case. Verification
checks the exact inventory and both request transformations. The manifest pins
all inputs, guidance and implementation, plus the old runners. The prior manifest
identities remain:

- Initial live trial: `dd1236e688c4d33f91f190195a24828052d93a282a148da5511505e9e116414a`
- Canonical retest: `cea26dcad24993a4353979d2edef3de79a3492c3e664eda49ccfa3d82f23d24a`

The unchanged transport uses DSPy 3.4.1 and OpenAI
`gpt-4.1-mini-2025-04-14`, at most eight HTTP attempts, one per case, no retries,
1,536 output tokens per request, 16 KiB serialized requests and 64 KiB responses.
Each attempted call permanently reserves $0.02; eight reserve $0.16 within the
$0.25 allowance. Token costs are usage estimates, not invoices or provider-side
account limits. The [published rates](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
were rechecked for this trial: $0.40/million input and $1.60/million output tokens.
The model snapshot is deprecated; the prior [transport caveats](VISILANG_LIVE_TRIAL.md)
and phase/read timeout limitations remain unchanged.

## Use

With the package installed, prepare a new directory offline:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_response_trial/runner.py prepare /tmp/visilang-response-trial
```

Retain the manifest SHA-256 independently. With the optional `[dspy]` dependency
and `OPENAI_API_KEY` configured locally, explicitly run that frozen trial once:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_response_trial/runner.py run /tmp/visilang-response-trial --manifest-sha256 RETAINED_DIGEST
```

Never place credentials in command arguments or artifacts. All cases, oracles,
prompts and implementation hashes are frozen before any provider call. The
single-use marker, durable pre-call journals and create-exclusive output files
remain in force. Operational failures stop remaining cases; never resume a
stopped trial or silently retry an uncertain remote outcome.

Only guided task text, selected lexical catalog and context constraints enter
DSPy. Scalar records, paths, source IDs, hashes and oracle answers stay local.
The runner explicitly evaluates admitted candidates only for known-answer
scoring. The proposal API never evaluates and retains `execution=NOT_RUN` and
`intent=NOT_ESTABLISHED`. Report acceptance, semantic matches, abstentions,
rejections and operational failures separately.

See [verification and observed results](VISILANG_RESPONSE_TRIAL_VERIFICATION.md).
