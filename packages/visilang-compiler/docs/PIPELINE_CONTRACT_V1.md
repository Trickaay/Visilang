# Bounded pipeline contracts v1

This opt-in layer composes one to eight existing operation contracts in a fixed
sequential order. Each stage uses the unchanged operation-contract executor and
its checked scalar addition. DENSE/AOS/SOA records and sparse 2D/3D fields retain
the existing layout32 numeric policy. Original exact-integer and float64
experimental adapters, source admission, registry and earlier evidence are unchanged.

## Frozen requirements and host custody

`draft_pipeline_v1(contracts, snapshots, pipeline_id=..., max_steps=...,
stage_max_steps=..., catalog=...)` builds an inert `PipelineContractV1`. Both
contracts and snapshots must be immutable tuples. For N stages, supply N+1
canonical snapshots: initial input, every expected intermediate state, and
expected final state. All snapshots are declared before execution. Drafting
performs no arithmetic dispatch and does not establish semantic conformance.

The envelope schema is `relativity.pipeline-contract/v1`. It includes ordered
operation contracts, each stage's input/output digest and allocated budget,
snapshots, catalog digest, pipeline ceiling and a closed law vocabulary.
Stages are identified by position; there is no dependency scheduler, branch,
loop, callback, activation or implicit stage reordering.

The host independently retains the pipeline, catalog and initial input SHA-256
pins after reviewing the entire envelope. The pipeline pin commits to all
embedded operation contracts and intermediate snapshots. Stage pins may then
be derived from that pinned envelope; they are not approvals derived from a
fresh runtime output. New output bytes can never silently replace a frozen
expected state. Synthetic fixture snapshots are calculated independently using
scalar expectations and record packing, not by running the proposed pipeline.

The envelope is intentionally conservative: it requires exact expected states.
It does not infer them, perform general symbolic execution or authorize an
unknown future state. Later generalization needs a separately versioned design.
Pins express trusted caller content selection; they are not authentication,
proof of evidence provenance, current revocation policy or source admission.

## Checking and execution

`check_pipeline_v1(pipeline, catalog=..., expected_pipeline_sha256=...,
expected_catalog_sha256=..., expected_input_sha256=..., max_steps=...)` checks
every stage before any execution and emits `CheckedPipelinePlanV1`.

- Every adjacent snapshot must match its declared input/output pin.
- Mode, ordered schema, layout, topology, coordinates and selected locations
  remain identical throughout the chain. Values may change only through the
  existing operations and their independently checked frame/arithmetic rules.
- Every stage passes the existing capability, operation, IR and effect checker.
  Contract-only, missing or unsupported capabilities reject the entire plan.
- Each stage allocation must fit its own contract. Their sum must fit the
  requested pipeline budget, which must fit the pinned pipeline ceiling.
- The plan records each stage's required and allocated steps, ordered effects,
  aggregate read/write member sets and the common coordinate domain. Whole-input
  validation reads remain distinct from selected-member computation reads.

`execute_pipeline_v1(pipeline, checked_plan, **same_arguments)` reconstructs the
whole plan, rejects stale or forged plans and executes stages in order. After
each operation it checks the returned object against its snapshot, checks that
snapshot against the frozen next state, and validates the operation receipt
and replay bindings. Only then may the successor execute using those identical
frozen input bytes. No operations are fused: each original integer overflow
check and f32 rounding boundary remains intact. Two f32 additions of 1 at 2^24
therefore remain distinct from a single addition of 2.

A failed stage prevents all later dispatches and returns no pipeline result or
success receipt. Earlier stages may already have computed immutable temporary
results; this is not rollback of arbitrary external effects. The public error
identifies the failed stage and retains its underlying cause. Original inputs
and frozen snapshots remain unchanged.

## Replay and evidence

Successful receipts bind the pipeline, catalog, checked plan, initial/final
states and ordered per-stage receipt/replay hashes. The replay packet embeds
all required data. `replay_pipeline_v1(data, replay_pin, expected_pipeline_sha256=...,
expected_catalog_sha256=..., expected_input_sha256=...)` requires all four
separately retained pins. It preflights the complete composition and saved stage
requirements, executes the stages again and compares the complete regenerated
packet. A saved PASS cannot substitute for execution. Historical catalog replay
does not implement present-day revocation.

Plans say `COMPOSITION_CHECKED`, `execution=NOT_RUN`. Successful receipts say
`COMPOSITION_AND_STAGE_CHECKS_PASSED`. All retain `formal_proof=NOT_PROVED`,
`source_authority=NOT_GRANTED`, `native_execution=NOT_RUN`,
`performance=NOT_QUALIFIED`. This extends the preceding contract discipline;
no Bend runtime, proof system or new numeric semantics are adopted.

The unchanged operation wrapper and interpreter remain trusted collaborators.
Their lower-level physical-buffer/layout digests remain interpreter evidence;
the pipeline binds them but does not independently prove the interpreter.
Existing direct executor APIs remain available; this is an opt-in boundary,
not a global execution policy or operating-system sandbox.

## Bounds and command line

Limits: 1–8 stages, 40 MiB pipeline document (including all snapshots), 80 MiB
replay document and at most 1,000,000 allocated interpreter steps across the
pipeline. Existing per-stage record, catalog and storage limits still apply.
Empty selections may use zero steps; an empty pipeline is invalid. Step budgets
do not measure validation, serialization, wall time or total process memory.

Use `examples/pipeline_contract_demo.py` for inert assembly and the Python
workflow. The command line accepts a previously assembled pipeline and a
host-supplied catalog; it never creates executable capability classifications.

```sh
relativity-pipeline-contract check pipeline.json --pipeline-sha256 PIPELINE_PIN \
  --catalog host-catalog.json --catalog-sha256 CATALOG_PIN \
  --input-sha256 INITIAL_INPUT_PIN --max-steps 14 --output checked

relativity-pipeline-contract execute pipeline.json --pipeline-sha256 PIPELINE_PIN \
  --catalog host-catalog.json --catalog-sha256 CATALOG_PIN \
  --input-sha256 INITIAL_INPUT_PIN --max-steps 14 \
  --plan checked/checked-plan.json --output run

relativity-pipeline-contract replay run/replay.json --replay-sha256 REPLAY_PIN \
  --pipeline-sha256 PIPELINE_PIN --catalog-sha256 CATALOG_PIN \
  --input-sha256 INITIAL_INPUT_PIN --output replayed
```

Output directories must be new. Files are written after successful computation;
a filesystem error can still leave an incomplete new directory. This is not a
transactional filesystem guarantee. See the offline matrix in
`experiments/pipeline_contract_conformance/README.md`. Its catalogs and pins are
explicitly fixtures, not production authority or proof.
