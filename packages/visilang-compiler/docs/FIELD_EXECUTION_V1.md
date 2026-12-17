# Bounded pointwise field execution v1

This opt-in CPU reference executes **one checked addition** on one scalar member
of a frozen record array or sparse field. It builds TypedIR and runs the existing
`execute_layout_ir_entry_v1` interpreter without changing that interpreter, the
record/sparse reference, any kernel grammar, source registry, or runtime adapter.

## Execution contract

`CHECKED_ADD_CONSTANT_V1` reads one `i32`, `u32` or `f32` member at each selected
location, adds a same-type constant, and writes that member exactly once into a
new state. All other members, unselected records, inactive cells, tile masks,
coordinates and bounds retain their original values. Vector members may be
stored and preserved but are not arithmetic targets in this version.

- `i32` and `u32`: parameters require exact nonbool in-range integers. Addition
  is checked at the destination width. Overflow rejects the whole operation;
  there is no wraparound or saturating conversion. A u32 constant is unsigned.
- `f32`: parameters require finite in-range floats and are normalized to
  binary32 at operation construction. The existing interpreter adds the two
  binary32 operands using Python's floating arithmetic and rounds the result
  to binary32; a nonfinite result fails. Signed zero and subnormals follow that
  existing interpreter policy. There is no contraction or fused operation.
- The explicit `layout32-v1` profile and ordered record schema are bound into
  the operation. Experimental exact integers and float64 remain separate and
  unchanged. Unsupported types/profiles are rejected rather than converted.
- No arbitrary callbacks, dynamic code, neighbour loads, reductions, concurrent
  writes, activation/deactivation during execution, or native dispatch.

## Prepare, execute, replay

```python
from relativity_kernel_dsl.field_execution_v1 import (
    prepare_sparse_v1, add_constant_v1, execute_prepared_v1, replay_execution_v1,
)

prepared = prepare_sparse_v1(field)
operation = add_constant_v1(field.spec.record, "count", 7)
result = execute_prepared_v1(
    prepared, operation,
    expected_input_sha256=retained_input_digest,
    max_steps=7 * len(prepared.coordinates),
)
```

`prepare_sparse_v1(field)` captures canonical input bytes and deterministic
active coordinates with `(block_index, slot_index)` locations.
`prepare_records_v1(packed, active_indices=...)` handles dense logical arrays
in any of DENSE/AOS/SOA layouts. Selection defaults to all records; an explicit
selection must be a sorted, unique immutable tuple of in-range exact integers.
An empty selection is valid. Its coordinates are `(record_index,)` tuples.

`PreparedFieldV1` binds the input, schema, topology, layout and location table.
`prepare_snapshot_v1(mode, bytes, expected_sha256)` loads a saved input, with
mode `SPARSE` or `RECORDS`. Sparse snapshots use the unchanged prior-stage format.
Record execution snapshots additionally include the selected index set.

`execute_prepared_v1` requires a separately supplied input digest. It reloads
and validates the immutable input at the batch boundary and reconstructs the
prepared table before trusting it. This rejects stale pins and forged metadata.
There is no global token cache or assertion that a public dataclass is trusted.
Schema/layout decoding occurs at the boundary, not through a whole-field read
for each cell; the existing validation/decoding helpers may make more than one
pass over storage.

The adapter gathers the selected scalar into compact source/destination arrays,
lowers `dst[i] = src[i] + constant` to TypedIR, and uses the existing planner,
packer and byte interpreter in the chosen DENSE/AOS/SOA layout. The interpreter
retains its direct-index, single-store proof and canary/padding checks. This is
scalar projection execution, not a new record-valued TypedIR instruction.
Successful results are scattered into new record buffers or sparse tiles.

`FieldExecutionResultV1` contains immutable output, output snapshot bytes,
receipt bytes and self-contained replay bytes. Failure returns no result or
success receipt and does not change the input. An overflow after earlier
invocations therefore cannot publish those partial writes.

`replay_execution_v1(bytes, expected_sha256)` validates the caller's replay pin,
reconstructs the input and operation, re-executes the interpreter and compares
the entire generated replay/receipt. It does not accept a saved PASS flag as
proof of execution. Output snapshots can become the next operation's input,
provided the caller explicitly retains and supplies their new digest.

## Receipt, bounds and authority

Receipts bind the operation and its normalized parameter, input/output hashes,
schema and topology hashes, layout, visited coordinates, location table,
invocation count, step budget, TypedIR/layout/resolution identities and the
underlying interpreter's physical-buffer hashes and write checks.

Storage bounds are inherited from the unchanged record/sparse reference:
at most 16,384 stored records, fixed sparse tile/block/domain limits and a
16 MiB physical-payload budget. Serialized input/replay documents are limited
to 40 MiB. Canonical JSON is required; duplicate/extra keys and malformed
physical bytes fail validation. Prepared coordinate/location tables are bounded.

The instruction budget is an exact nonbool integer from zero to 1,000,000.
This operation takes seven interpreter ticks per selected cell. Empty selections
execute zero invocations and may use a zero budget. The budget covers interpreter
ticks, not wall time, serialization, validation, planning or packing; those are
bounded separately by fixed input limits. It is not a cancellation deadline.

Pins require independent caller custody. Supplying the hash of newly received
untrusted data does not authenticate that data or establish the latest state.
Prepared snapshots cannot determine which state the caller intended without the
caller-provided pin. Execution and replay grant **no source authority**, evidence
admission or VisiLang execution permission. Existing source and intent checks
remain separate and unmodified.

This stage is headless CPU interpreter execution only. The reused interpreter
copies defensive buffer views during loads/stores; removing per-cell sparse
validation does not establish linear-time execution or a speedup. Native/GPU
execution and performance remain **NOT_RUN / NOT_QUALIFIED**. Neighbour stencils
need a separate future access contract.

## CLI and offline conformance

```sh
python examples/field_execution_example.py
relativity-field-execution execute input-sparse.json --sha256 RETAINED_INPUT_PIN \
  --member count --operand=7 --max-steps=700 --output new-execution
relativity-field-execution replay new-execution/replay.json \
  --sha256 RETAINED_REPLAY_PIN --output new-replayed-execution
python experiments/field_execution_conformance/run_conformance.py --output new-conformance
```

Use `--mode RECORDS` for saved record execution inputs. Use a JSON decimal such
as `--operand=1.0` for f32; integers and booleans are not float parameters.
Existing output directories are refused. Successful bundles contain output,
receipt, replay and a file-hash manifest. A filesystem failure while writing
can leave a partial new directory; retry does not overwrite it.

The offline suite executes 72 cases: 2D/3D × DENSE/AOS/SOA × i32/u32/f32 ×
empty/edge/checkerboard/full occupancy. Each compares masked dense execution
and sparse execution against an independent scalar/IEEE-byte oracle, checks
unchanged topology and inputs, then independently replays both results.
Across-layout comparisons concern decoded logical payloads; physical bytes,
state hashes and receipts can legitimately differ with the layout. Evidence
checks remain active under optimized Python; empty case matrices are rejected.
