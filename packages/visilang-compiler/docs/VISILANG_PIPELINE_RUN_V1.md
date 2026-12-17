# VisiLang pipeline run requests v1

This opt-in adapter connects a frozen VisiLang pipeline intent to the existing
bounded pipeline executor and replay. It adds no arithmetic, source admission,
capability classification or global execution policy. Existing direct APIs,
experiments, receipts and exact integer/float64 runtime contracts are unchanged.

## Host selection and frozen inputs

`draft_run_request_v1(candidate, request_id=..., max_steps=..., intent=...,
bindings=..., catalog=..., expected_intent_sha256=...,
expected_bindings_sha256=..., expected_catalog_sha256=...)` returns an inert
`PipelineRunRequestV1`. A freshly checked intent MATCH is required. Drafting
never executes and never manufactures expected snapshots by running a candidate.

The canonical `visilang.pipeline-run-request.v1` document stores the exact UTF-8
candidate source, intent, host bindings, catalog, request identity and budget.
Its pins bind raw source, canonical AST, intent, bindings, catalog, lowered
pipeline and initial snapshot. The fixed policy is
`PINNED_INTENT_AND_PIPELINE_V1`. All fields participate in the request digest.
Unknown fields (including approval flags), duplicate keys, unknown versions and
noncanonical request documents are rejected.

After reviewing the complete request, the host separately retains its hash.
`request_sha256_v1` computes content identity; this operation does not prove that
review occurred. Supplying a hash copied from untrusted candidate metadata defeats
host selection. Pins do not authenticate a person or grant source authority.

Intent comparison still accepts supported equivalent spellings. Once a particular
run request is selected, its exact raw source is frozen: even a whitespace-only
substitution fails the retained request identity. A different selected source
needs a separately reviewed request. This does not alter the intent policy.

`load_run_request_v1` performs bounded structural loading. Loading or hashing a
request is not semantic checking and cannot substitute for fresh preflight.

## Checking and explicit execution

`check_run_request_v1(request, expected_request_sha256=...)` returns a
`CheckedPipelineRunV1`. It reloads frozen host inputs, rechecks the separate intent,
requires a fresh MATCH, recompiles the candidate, verifies all selected identities
and runs the existing non-executing pipeline checks. It reconstructs the compiler
receipt's exact inventory, nonauthority flags, resolved schema/snapshot identities
and composition-plan hash before linking that evidence.

The checked run binds the request, fresh intent report, compile receipt and
pipeline plan. It records `RUN_REQUEST_CHECKED`, `execution=NOT_RUN`,
`source_authority=NOT_GRANTED`, `formal_proof=NOT_PROVED`,
`natural_language_intent=NOT_ESTABLISHED` and
`expected_values_correctness=NOT_ESTABLISHED`.

`execute_run_request_v1(request, checked_run, expected_request_sha256=...)` is an
explicit host action. It reconstructs preflight, requires the exact fresh checked
run and passes that same immutable compiled pipeline and checked plan to the
unchanged pipeline executor. Saved MATCH reports, candidate-supplied flags and
forged or stale checked runs cannot substitute for this chain.

The request budget can be smaller than the source ceiling when it still covers
all stage allocations. The original compile receipt remains bound to the source
ceiling; the execution plan and receipts bind the selected smaller run budget.
No stages are reordered or fused. Original integer overflow and f32 rounding
boundaries are retained. The separate exact integer/float64 adapters are untouched.

MATCH does not prove frozen arithmetic expectations. A matching declaration with
an incorrect expected snapshot can pass preflight but fails during the existing
runtime checks. No outer success result is returned, and the existing executor
stops before successor stages. Earlier stages may have computed immutable
temporary values; this is not rollback of arbitrary external effects.

## Receipts and replay

`PipelineRunResultV1` contains `output`, `output_snapshot`, outer `receipt` and
`replay`, plus the unchanged original `pipeline_receipt` and `pipeline_replay`
bytes. The adapter verifies the returned output object against its frozen final
snapshot, reconstructs the existing pipeline receipt bindings and checks the
ordered stage evidence before emitting the outer result.

The outer `visilang.pipeline-run-receipt.v1` receipt links the selected request,
checked run, fresh intent report, compile receipt, pipeline receipt/replay and
initial/final states. Success is `PASS`, `execution=EXECUTED`, with
`checks=INTENT_AND_RUNTIME_CHECKS_PASSED`. Source authority stays `NOT_GRANTED`,
formal proof stays `NOT_PROVED`, native execution stays `NOT_RUN`, performance
stays `NOT_QUALIFIED`, and natural-language intent stays `NOT_ESTABLISHED`.

The outer `visilang.pipeline-run-replay.v1` packet embeds the request, checked run,
intent report, compile receipt, original pipeline replay and outer receipt.
`replay_run_v1(data, expected_replay_sha256, expected_request_sha256=...)` requires
both independently retained pins. It freshly checks the request and all outer
links, validates the nested pipeline/catalog/plan, ordered stage bindings and
receipt identities, then invokes the existing pipeline replay runner. The complete
regenerated packet must equal the saved bytes.

Changes under the retained replay pin reject before dispatch. Re-pinning altered
evidence does not make inconsistent links valid. Self-consistent changes to inner
runtime evidence still require the existing replay computation to verify them;
the wrapper does not claim to prove arithmetic by inspecting a saved receipt.
Replay uses the frozen historical catalog and is explicitly requested by the host.
It does not establish current revocation policy or authorize future live actions.

The adapter reuses the existing versioned non-executing pipeline/stage validators;
the compiler, checker and CPU interpreter remain trusted collaborators. This is
an opt-in API boundary, not an OS sandbox or a restriction on existing direct APIs.

## Bounds and CLI

Requests are limited to 48 MiB, outer replay packets to 144 MiB, and checked-run
and outer-receipt documents to 32 KiB. Existing source (64 KiB), binding/catalog,
pipeline/replay, 1–8 stage and 1,000,000-step limits also apply. These are serialized
data and interpreter bounds, not wall-time or resident-memory guarantees.

Use a new output directory for every command:

```sh
relativity-visilang-pipeline-run draft candidate.json \
  --intent intent.json --intent-sha256 "$INTENT_PIN" \
  --bindings bindings.json --bindings-sha256 "$BINDINGS_PIN" \
  --catalog catalog.json --catalog-sha256 "$CATALOG_PIN" \
  --request-id example/run-01 --max-steps 14 --output drafted

# REQUEST_PIN is independently retained after host review of drafted/request.json.
relativity-visilang-pipeline-run check drafted/request.json \
  --request-sha256 "$REQUEST_PIN" --output checked

relativity-visilang-pipeline-run execute drafted/request.json \
  --request-sha256 "$REQUEST_PIN" --plan checked/checked-run.json --output executed

# REPLAY_PIN is retained from the completed execution evidence.
relativity-visilang-pipeline-run replay executed/replay.json \
  --request-sha256 "$REQUEST_PIN" --replay-sha256 "$REPLAY_PIN" --output replayed
```

Draft writes `request.json` and a draft receipt. Check writes the request and
`checked-run.json`. Execute/replay write `output.json`, outer `receipt.json` and
`replay.json`, and verbatim `pipeline-receipt.json` and `pipeline-replay.json`.
Each completed directory includes a non-self-referential SHA-256 manifest.
Success exits 0; rejection exits 2. Files are read with bounded reads and existing
output directories are refused before execution. A write failure can leave a
partial new directory; publication is not a filesystem transaction.

CLI errors record `NOT_RUN` before entering an execution/replay adapter,
`ATTEMPTED` after entering it without a successful result (possibly zero dispatch),
or `EXECUTED` if computation completed but later publication failed. An unsuccessful
command must not be interpreted as proof that nothing computed.

## Offline qualification

The additive `experiments/visilang_pipeline_run_mutations` suite freezes independent
expected states before execution, covers records and sparse 2D/3D across
DENSE/AOS/SOA and i32/u32/f32, compares direct/adapted original receipts and output
bytes, and reproduces linked replay. Compact fixtures preserve inactive data and
the f32 two-addition rounding boundary. Mutation probes cover request substitution,
pins, stale intent, budgets, saved plans and replay links. Preflight denials require
zero dispatch; incorrect frozen arithmetic and forged output are distinguished as
runtime/result rejection. All fixture gates remain active under optimized Python.
These are bounded CPU-reference fixtures, with no provider or network calls.
