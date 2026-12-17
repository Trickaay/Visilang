# Typed VisiLang pipeline templates v1

This additive, non-executing authoring layer produces ordinary
`visilang.pipeline-source.v1` documents for the unchanged frontend, independent
intent checker, run-request adapter and linked replay. Original experiments,
source admission, exact integer/float64 adapters and layout32 arithmetic remain
unchanged. This profile retains the existing checked-add operation only.

## Fixed structure and typed arguments

A `visilang.pipeline-template.v1` document contains exactly:

- `template_id`: a bounded pipeline-style identity, plus `profile: "layout32-v1"`;
- `parameters`: up to eight unique `{ "name": ..., "dtype": "i32" | "u32" | "f32" }`
  declarations; every declaration must be used;
- `snapshot_slots`: one to nine unique ASCII identifiers, all used;
- `field`: `{ "schema_sha256": ..., "mode": "RECORDS" | "SPARSE2D" | "SPARSE3D",
  "layout": "DENSE" | "AOS" | "SOA" }`;
- `source`: the existing pipeline source structure, with its original schema and
  profile, fixed pipeline/binding identities, record reference, stage identities,
  operation kinds, members, types, ordering and budgets.

Only two source positions accept placeholders: a stage operand can be
`{"parameter":"first_increment"}`, and each snapshot reference is
`{"slot":"before"}`. Stage operands can also be exact numeric literals.
Parameters and slots can be reused. Zero scalar parameters is valid for a
template with literal operands. There are no defaults or textual interpolation.

An arguments document has this shape:

```json
{
  "schema": "visilang.pipeline-template-arguments.v1",
  "template_id": "demo/two-adds-template",
  "values": {"first_increment": 3, "second_increment": 2},
  "snapshots": {"before": "start", "between": "middle", "after": "finish"}
}
```

Argument maps must match the declared inventories exactly. `i32` and `u32` values
must be JSON integers in their existing widths; booleans, strings and floating
values cannot substitute. `f32` arguments must be finite JSON floating values
(use `1.0`, not `1`). Parsed float precision and signed zero survive expansion;
the original compiler applies its existing binary32 normalization. Out-of-range
binary32 operands fail through that compiler. This does not introduce a float64
pipeline profile or change the separate float64 experimental contracts.

Host references resolve only through explicitly supplied, pinned bindings. The
template fixes record schema, storage layout and record/sparse dimensionality.
An empty sparse field retains its rank from the validated specification. Field
shape, active selection and topology may differ between instances; the existing
composition checker still requires compatible snapshots within each instance.
Binding ID/revision are fixed in the template; a different revision requires a
different template. New binding bytes always require their own selected hash.

## API and deterministic evidence

`parse_template_v1(raw_bytes)` returns `PipelineTemplateV1(document)` with canonical
JSON. `parse_arguments_v1(raw_bytes, template)` returns validated canonical
`TemplateArgumentsV1(document)`. Parsing is inert and does not resolve host data.

`instantiate_template_v1(template_bytes, argument_bytes,
expected_template_sha256=..., expected_arguments_sha256=..., bindings=...,
catalog=..., expected_bindings_sha256=..., expected_catalog_sha256=...)` requires
separately retained hashes of the **raw** template and argument bytes. Whitespace
changes alter these raw identities. The result retains both originals and their
canonical representations, alongside `compiled` (the unchanged frontend result),
`source` (its concrete canonical source bytes), and `manifest`.

The instantiation manifest links raw and canonical input hashes, expanded source,
AST, pipeline, compiler receipt, host inputs, fixed field constraints and stage
count. Repeating with identical inputs yields identical bytes.
`verify_instantiation_v1(manifest, template=..., arguments=..., **inputs)` freshly
instantiates the selected inputs and requires exact equality with the saved
canonical manifest. Saved success labels do not bypass these checks.

The manifest records `CANDIDATE`, `UNCONFIRMED`, `execution=NOT_RUN`,
`source_authority=NOT_GRANTED`, `formal_proof=NOT_PROVED`, `intent=NOT_CHECKED`,
and expected-value/natural-language correctness as `NOT_ESTABLISHED`.
Pins establish content selection, not authenticated review or source truth.

Expansion never drafts intent, creates run requests, executes arithmetic, or
manufactures expected snapshots. Supply independently prepared requirements to
the existing intent workflow, then explicitly select a run request. Deriving
requirements from the generated candidate would defeat the independent check.
Changing arguments or host data requires reconsidering the concrete intent and
run request; a template pin alone never selects a run. The existing run/replay
format is unchanged and does not embed the template manifest: retain that manifest
and its inputs separately to reproduce the authoring lineage.

Bounds: 128 KiB template, 16 KiB arguments, 16 KiB manifest; existing 64 KiB
concrete source, 1–8 stages, host document and interpreter limits still apply.
Strict JSON rejects duplicate keys, unknown fields/versions, non-finite numbers,
malformed UTF-8/surrogates and coercions. `TemplateErrorV1` provides a stable code,
semantic path, message and syntax position when available. No partial candidate
is returned on error. The core has no filesystem/network or execution calls.

## CLI and offline example

```sh
relativity-visilang-pipeline-template inspect template.json --output inspection-01

relativity-visilang-pipeline-template instantiate template.json \
  --template-sha256 "$TEMPLATE_PIN" \
  --arguments arguments.json --arguments-sha256 "$ARGUMENTS_PIN" \
  --bindings bindings.json --bindings-sha256 "$BINDINGS_PIN" \
  --catalog catalog.json --catalog-sha256 "$CATALOG_PIN" \
  --output instance-01
```

Inspect retains raw/canonical template bytes. Instantiate additionally writes
raw/canonical arguments, supplied host documents, concrete source, AST, existing
pipeline and compiler receipt, and `instantiation.json`. `manifest.json` checksums
every other file. Commands never execute. Existing output paths are refused;
invalid inputs exit 2 without publishing candidates. A publication failure can
leave an incomplete new directory, without a completed file manifest; publication
is not transactional.

Run `examples/visilang_pipeline_template_demo.py` for an explicit offline
fixture: independent frozen requirements, inert expansion, existing intent/run
checks, then execution and linked replay. See
`experiments/visilang_pipeline_template_conformance` for the independent manual
pipeline matrix and mutations. Synthetic fixture catalogs and matching replay
qualify these CPU-reference cases only, not source admission, native performance
or broader language support.
