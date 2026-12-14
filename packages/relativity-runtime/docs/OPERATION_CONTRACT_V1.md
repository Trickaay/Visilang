# Versioned operation contracts v1

This opt-in layer wraps the existing `field_execution_v1` CPU reference executor.
It accepts only that executor's checked scalar addition on records and sparse
fields, in DENSE, AOS and SOA layouts. Existing executor entry points remain
available and unchanged. This is not a global enforcement mechanism or sandbox.

## Contract discipline

Bend separates a stated law from its implementation/proof. Its examples also
show why a weak property can admit an unintended implementation. Here we adapt
the separation of requirements, checking and execution, with explicit effects.
We do not import Bend's compiler, runtime, proof system or arithmetic semantics.
References inspected 2026-11-01: [Bend2 overview](https://bend2.dev/notes/what-is-bend2/)
and [pinned guide](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/guide/GUIDE.md#laws-and-proofs).

The v1 law vocabulary is closed. Free-form declarations, arbitrary IR, callbacks,
provider proposals and a printed PASS cannot extend it. Contracts are canonical
JSON documents with an explicit `relativity.operation-contract/v1` version.
Unknown schemas, fields or changed laws fail closed at loading or semantic checking.

## Host workflow and trust boundary

1. The host selects the exact input snapshot, operation and capability catalog.
2. `draft_contract_v1` produces an inert candidate. Review the operation, selection,
   effects, arithmetic policy and budget; drafting does not approve them.
3. Retain the input, contract and catalog SHA-256 pins separately in a trusted
   caller configuration. Obtaining a digest from the same untrusted packet is
   not independent selection or authorization.
4. `check_contract_v1` reconstructs the input and admitted TypedIR, matches the
   exact operation/route/target capability and emits an inert checked plan.
5. `execute_contract_v1` rechecks every binding and the plan before dispatching
   the unchanged executor. It checks the returned state before publishing a result.
6. `replay_contract_v1` requires the replay pin and all three separately retained
   pins, repeats the gate, executes and compares the entire regenerated packet.

Pins establish content identity relative to trusted caller choices; they do not
authenticate a person, prove evidence provenance, implement revocation, or admit
a source. The existing capability catalog remains a static classification data
structure. This wrapper requires a unique `HEADLESS_EXECUTABLE` match for:

| Identity field | Required value |
| --- | --- |
| operation_ref | `field/checked-add-constant/v1` |
| capability | `field.pointwise.checked-add/v1` |
| artifact_route | `field_execution_v1.execute_prepared_v1` |
| target | `layout-ir-cpu-reference` |

`HEADLESS_CONTRACT_ONLY`, unsupported, missing and wrong-route entries cannot
dispatch through the wrapper. Catalog evidence hashes are content bindings,
not independently verified evidence. A hostile caller able to choose new pins
and catalogs can choose different requirements. The host must retain that control.
Historical replay checks the historical catalog; current revocation policy is
the host's responsibility. Test/demo catalogs are fixtures, not production grants.

## Checked laws and effects

| Law | Enforcement |
| --- | --- |
| PINNED_INPUT_AND_SCHEMA | Reconstruct snapshot, schema and selection; compare pins and metadata. |
| NO_CAPABILITY_ESCALATION | Match pinned catalog, identity and executable classification. |
| SCALAR_MEMBER_ONLY | Normalize the one admitted scalar operation against the schema. |
| FROZEN_TOPOLOGY | Match schema, layout, blocks, masks and visited coordinates before/after. |
| FRAME_PRESERVATION | Compare every non-target member and every unselected stored record. |
| CHECKED_ARITHMETIC | Independently calculate the selected scalar results and compare. |
| NO_PARTIAL_RESULT_ON_FAILURE | Return no result when execution or postcondition checks fail. |
| DETERMINISTIC_REPLAY | Reconstruct the gate and execution, compare complete canonical replay. |
| BOUNDED_INTERPRETER_STEPS | Require seven interpreter steps per invocation within the pinned ceiling. |

The whole pinned input is read for validation, layout packing and frame checks.
`validation_reads` therefore lists every record member; `compute_reads` and
`writes` list only the selected scalar member. Coordinates are explicit and
bounded. `external_effects` is empty for the admitted numeric operation. It does
not describe Python process imports or the CLI's artifact I/O. The TypedIR is
independently reconstructed, its resource reads/writes are inspected, and its
digest must match the executor's receipt. Existing trusted interpreter and
serialization code remain part of the trusted implementation.

The `layout32-v1.checked-add-v1` policy preserves existing i32/u32 overflow rejection
and f32 addition/rounding. It does not change the original exact-integer and
float64 experiment adapters. No numeric-profile conversion is added.

Limits remain finite: up to 16,384 selected records, 1,000,000 interpreter steps,
4 MiB contracts, 1 MiB/256-entry catalogs, and 40 MiB input/replay envelopes.
The interpreter step budget is not a wall-clock, memory-allocation or validation
work meter. Artifact I/O errors can leave an incomplete new output directory;
the API's no-partial-result guarantee is not a filesystem transaction guarantee.

## Python and command line

Use `examples/operation_contract_demo.py` for the fixture-only Python workflow.
The independent catalog must be supplied; the CLI never creates an executable
classification automatically. In these commands, uppercase pin placeholders
mean values retained by the host after review, not hashes trusted from the input.

```sh
relativity-operation-contract draft input.json --input-sha256 INPUT_PIN \
  --mode RECORDS --member count --operand 3 --catalog host-catalog.json \
  --max-steps 7 --contract-id example/add-count --output draft

relativity-operation-contract check input.json --input-sha256 INPUT_PIN \
  --mode RECORDS --member count --operand 3 --catalog host-catalog.json \
  --max-steps 7 --contract draft/contract.json --contract-sha256 CONTRACT_PIN \
  --catalog-sha256 CATALOG_PIN --output checked

relativity-operation-contract execute input.json --input-sha256 INPUT_PIN \
  --mode RECORDS --member count --operand 3 --catalog host-catalog.json \
  --max-steps 7 --contract draft/contract.json --contract-sha256 CONTRACT_PIN \
  --catalog-sha256 CATALOG_PIN --plan checked/checked-plan.json --output run

relativity-operation-contract replay run/replay.json --replay-sha256 REPLAY_PIN \
  --input-sha256 INPUT_PIN --contract-sha256 CONTRACT_PIN \
  --catalog-sha256 CATALOG_PIN --output replayed
```

All output directories must be new. Draft output is `DRAFT_UNCONFIRMED`;
checked plans say `CHECKED_AGAINST_IR`, `execution=NOT_RUN`. Successful receipts
say `IR_AND_RUNTIME_CHECKS_PASSED`, `formal_proof=NOT_PROVED`,
`source_authority=NOT_GRANTED`, `native_execution=NOT_RUN`,
`performance=NOT_QUALIFIED`. The receipt binds the checked plan, contract,
catalog, input/output and original executor receipt/replay digests. These states
must not be promoted to formal proof, source admission, GPU qualification or
production authorization.

Run the offline conformance experiment documented in
`experiments/operation_contract_conformance/README.md`. Original experiments,
source registry/admission and historical result artifacts are unchanged.
