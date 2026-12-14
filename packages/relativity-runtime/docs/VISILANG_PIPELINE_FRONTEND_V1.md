# Declarative VisiLang pipeline frontend v1

This additive frontend lowers strict JSON declarations into the existing bounded
pipeline contract. It is a separate `layout32-v1` source profile. The existing TVA
frontend, exact-integer scalar registry, source eligibility/admission, float64
adapters, operation executor and pipeline executor are unchanged. No old registry
entry is reinterpreted or converted to a field binding.

Compilation is inert. It does not run a stage, infer an expected state, request a
provider, read a source file, approve a capability or grant execution authority.
The CLI explicitly reads only its supplied source/binding/catalog files and writes
new artifacts; the core compiler has no filesystem or network operations.

## Source profile

A two-stage example (with host-selected snapshots containing counts 4, 7 and 9):

```json
{
  "schema": "visilang.pipeline-source.v1",
  "pipeline_id": "example/count",
  "profile": "layout32-v1",
  "bindings": {"id": "example", "revision": "r1"},
  "record": "Cell",
  "snapshots": ["state₀", "state₁", "state₂"],
  "max_steps": 14,
  "stages": [
    {"id": "first", "operation": "CHECKED_ADD_CONSTANT_V1", "member": "count", "dtype": "i32", "operand": 3, "max_steps": 7},
    {"id": "second", "operation": "CHECKED_ADD_CONSTANT_V1", "member": "count", "dtype": "i32", "operand": 2, "max_steps": 7}
  ]
}
```

Only the shown field inventories are accepted. Duplicate JSON keys, extra approval
fields, unsupported versions/profiles/operations and coercions fail closed. Stage
IDs are unique and ordered. Each generated operation contract ID is
`pipeline_id + '/' + stage.id`; it must fit the unchanged 128-character limit.
Each stage budget is both its operation-contract ceiling and its allocated
pipeline budget. Their sum must fit the source's pipeline ceiling.

`i32` and `u32` operands require nonbool JSON integers within their exact widths.
`f32` requires a finite JSON floating number, such as `1.0`; `1` is not coerced.
Existing operation construction performs its unchanged binary32 normalization.
The AST preserves the parsed numeric value before that normalization. Original
number spelling, whitespace and Unicode spelling remain in the raw source bytes.
No stage fusion, reassociation, vector arithmetic, profile conversion or new
mathematical interpretation is added. Execution still checks overflow and rounds
at each existing stage boundary.

Record and snapshot references use the existing declaration lexer and its exact
lexical triples. `state₀` and `state_{0}` resolve to the same key. AST rendering uses
the escaped safe spelling. There is no case folding, Unicode normalization,
confusable substitution, qualifier-derived permission or fallback resolution.
Record members are exact ASCII member names, not context-dependent references.

## Host bindings

`make_bindings_v1(binding_id, revision, schemas=..., snapshots=...)` accepts two
immutable tuples: `(lexical_name, RecordSchemaV1)` pairs and
`(lexical_name, PreparedFieldV1)` pairs. Prepared metadata is reconstructed from
the underlying bytes and must match; forged metadata is rejected. Its canonical
`HostBindingsV1.document` uses schema `visilang.pipeline-bindings.v1` and embeds
explicit schema documents and frozen snapshots, never filesystem paths or TVA
scalar-source declarations.

The host reviews these bindings and retains their digest independently.
`load_bindings_v1(bytes, expected_sha256)` verifies the pin and every stored schema
and snapshot, including unused entries. `bindings_sha256_v1` computes an identity;
it does not authenticate review. The source's binding ID/revision must match.

Names are resolved separately within schema and snapshot bindings. No match is
`UNRESOLVED_REFERENCE`; multiple lexical matches are `AMBIGUOUS_REFERENCE`, even
if their stored contents happen to agree. There is no first-match selection.
The host resolves ambiguity by supplying a revised binding document and pin.
Every selected snapshot must match the named record schema; all pipeline state
domain and frozen-link requirements remain enforced by the existing checker.

## APIs and candidate custody

- `parse_source_v1(raw_bytes)` returns an immutable `PipelineSourceV1` containing
  a canonical `visilang.pipeline-ast.v1` document.
- `render_source_v1(ast)` validates that AST and returns canonical source JSON.
  Parsing it must reproduce the exact AST. Forged/noncanonical ASTs are rejected.
- `compile_source_v1(raw_bytes, bindings=..., catalog=...,
  expected_bindings_sha256=..., expected_catalog_sha256=...)` resolves references,
  constructs existing operation and pipeline contracts and calls their
  non-executing checks. It returns `CompiledPipelineV1(raw_source, ast, pipeline,
  receipt)`.

The compile receipt binds raw source, AST, host bindings, catalog, resolved schema,
snapshot identities and indices, pipeline candidate and non-executing composition
check. It records `CANDIDATE`, `confirmation=UNCONFIRMED`, `execution=NOT_RUN`,
`source_authority=NOT_GRANTED` and `formal_proof=NOT_PROVED`.

The compiler computes a candidate digest to perform consistency checks; it never
passes that digest to an executor. A caller must independently review and retain
the pipeline/catalog/initial-state pins before using the unchanged pipeline
runner. A compile receipt, name such as `verified`, saved PASS or model-generated
pin cannot substitute for host selection. Pins do not provide authentication,
source truth, current revocation policy or an OS sandbox.

Composition checking establishes structural/capability/budget consistency. It
does not establish that declared expected values are correct: explicit later
execution must match every frozen intermediate snapshot. The compiler never
runs a proposed computation to manufacture those expected states.

## Diagnostics and bounds

`FrontendErrorV1` carries `.code`, `.path` and `.diagnostic`. Semantic paths use
JSON pointers such as `/stages/1/member` or `/snapshots/2`. Invalid JSON syntax
also reports line/column. No partial candidate is returned after failure.

Bounds: 64 KiB raw source and canonical AST, 1–8 stages, N+1 snapshot references,
32 schema entries and 32 snapshot entries per host binding document, and 40 MiB
host bindings in total. Pipeline IDs are at most96 characters; stage IDs at
most32, subject to the combined128 limit. Members are at most64 ASCII identifier
characters. Host IDs/revisions are at most128 UTF-8 bytes of printable text.
Existing lexical, record, catalog, storage and pipeline budgets still apply.
These are data/work bounds, not wall-time or resident-memory guarantees.

## Offline command line

```sh
relativity-visilang-pipeline inspect source.json --output inspected

relativity-visilang-pipeline compile source.json \
  --bindings host-bindings.json --bindings-sha256 HOST_BINDINGS_PIN \
  --catalog host-catalog.json --catalog-sha256 HOST_CATALOG_PIN \
  --output compiled
```

Inspect writes the raw source, AST, canonical source and manifest. Compile adds
`pipeline.json` and `compile-receipt.json`. Neither command executes. Output
paths must be new; malformed input produces structured stderr diagnostics and
exit2 without result artifacts. A filesystem failure while publishing files can
leave an incomplete new directory; publication is not a filesystem transaction.

After independent review, use the existing `relativity-pipeline-contract`
check/execute/replay workflow with the reviewed pipeline and retained pins.
See [the pipeline guide](PIPELINE_CONTRACT_V1.md). The new frontend CLI deliberately
has no execution command.

Run `examples/visilang_pipeline_demo.py` for the explicit fixture workflow and
`experiments/visilang_pipeline_conformance/run_conformance.py --output NEW_DIR`
for the offline matrix. Those fixtures assemble manual expected pipelines before
compiler use, compare exact candidate bytes, then explicitly execute/replay with
pins selected from the manual fixture. Catalogs remain synthetic test evidence.
