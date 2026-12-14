# Versioned VisiLang pipeline intent

This additive `visilang.pipeline-intent.v1` profile freezes independently prepared
structured requirements and compares a VisiLang pipeline candidate against them.
It uses the existing frontend, host bindings, operation catalog and bounded
pipeline checker. It never executes or replays a field, operation or pipeline.
The original TVA intent profile, experiments, source registry, source admission
rules and exact integer/float64 runtime contracts are unchanged.

## Requirement identity and confirmation

`draft_intent_v1(requirements_source, **host_inputs)` validates the host inputs,
parses the requirements and lowers them through the existing frontend. The
canonical intent document retains the original requirements source, its canonical
AST, the host bindings and catalog hashes, the lowered pipeline hash, and an exact
comparison policy. This is a draft; it contains no approval field.

The host must review and retain the intent hash separately, before receiving a
candidate. Pass that retained hash as `expected_intent_sha256` when checking.
Deriving the expected hash from an unreviewed candidate or an accompanying intent
document defeats this separation. A digest proves content identity, not who
approved it. `HOST_PIN_MATCHED` means only that the caller's separate pin matched;
it is neither an authenticated approval nor execution permission.

Every check revalidates the complete host binding document, including unused
entries, and the separate catalog pin. It reloads the intent, checks its separate
pin if supplied, checks the bound host identities and freshly recompiles the
requirements. A stale or internally inconsistent intent cannot become a semantic
mismatch. Candidate declarations cannot add approval, admission or capability
fields: the existing frontend's strict inventory remains authoritative.

## Comparison policy

`EXACT_CANONICAL_AST_AND_PIPELINE_V1` requires both the full canonical requirements
AST and the exact lowered pipeline document to match. Raw source hashes are
retained separately. Whitespace, JSON key order and supported equivalent Unicode
subscript spellings may produce a MATCH. Different lexical binding names remain
different requirements even if they refer to identical snapshots or schemas.
Stage order, stage identities, operands, member/type, record/snapshot references,
pipeline identity and budgets all participate in the comparison.

The existing frontend parses JSON numbers before producing the canonical AST.
The policy compares those parsed values, not numeric token text. For example,
`1.00000001` and `1.00000002` are distinct parsed requirements even though both
lower to the same `f32` constant. Positive and negative zero remain distinct.
Different numeric strings that already parse to the same Python float are not
distinguished beyond their retained raw source hashes. This stage introduces no
new arithmetic and does not change rounding or runtime data contracts.

The intent document is bounded at 256 KiB, the report at 512 KiB. Existing source,
binding and pipeline stage limits apply. At most 128 AST differences and one
pipeline identity difference are recorded. Unknown versions, duplicate JSON keys,
noncanonical intent documents, invalid number forms and extra fields are rejected.

| Result | Meaning | CLI exit |
| --- | --- | --- |
| `MATCH` | Both canonical AST and lowered pipeline match a separately pinned intent | 0 |
| `MISMATCH` | Candidate compiles, but one or both comparisons differ | 1 |
| `UNCONFIRMED` | Candidate compiles, but there is no separately pinned intent | 3 |
| `INVALID_INTENT` | Missing, malformed, stale, incorrectly pinned or inconsistent requirements | 2 |
| `INVALID_CANDIDATE` | Candidate cannot pass the existing frontend/compiler checks | 2 |
| `HOST_INPUT_FAILURE` | Host binding/catalog validation or a host pin failed | 2 |

The ordering is host validation, supplied intent validation, candidate compilation,
then comparison. Even an unpinned supplied intent is validated. A malformed
candidate is `INVALID_CANDIDATE` rather than `UNCONFIRMED`. A pin without an intent
is `INVALID_INTENT`.

## Readable report and CLI

`render_report_v1(report)` emits plain text with a one-based stage label, a JSON
pointer, and expected/actual values for each difference. JSON quoting escapes
control characters. Saved reports are untrusted views: shape and internal status
consistency are checked when rendering, but rendering does not recheck original
inputs or confer authority. Reproduce a result by checking the frozen inputs
again through `check_intent_v1`.

The existing bindings and catalog artifacts and their separately retained hashes
are required by both commands. Use new output directories:

```sh
relativity-visilang-pipeline-intent draft requirements.json \
  --bindings bindings.json --bindings-sha256 "$BINDINGS_PIN" \
  --catalog catalog.json --catalog-sha256 "$CATALOG_PIN" \
  --output intent-draft-01

# Supply the intent pin retained after reviewing the independent requirements.
relativity-visilang-pipeline-intent check candidate.json \
  --bindings bindings.json --bindings-sha256 "$BINDINGS_PIN" \
  --catalog catalog.json --catalog-sha256 "$CATALOG_PIN" \
  --intent intent-draft-01/intent.json --intent-sha256 "$INTENT_PIN" \
  --output intent-comparison-01
```

Draft output includes source, intent, a receipt and a non-self-referential SHA-256
manifest. Check output includes the raw candidate, supplied intent when present,
JSON report, `comparison.txt` and manifest, including unsuccessful comparisons.
Keep the original host artifacts and pins for reproduction. Oversized or unreadable
files and malformed catalog serialization fail at the CLI input boundary with
`REJECTED` and exit 2, before output creation. An I/O error while writing may leave
a partial output directory; it must not be treated as a completed artifact.
Existing output directories are never overwritten.

## Qualification limits and offline evidence

Every result retains `execution=NOT_RUN`, `source_authority=NOT_GRANTED`,
`formal_proof=NOT_PROVED`, `natural_language_intent=NOT_ESTABLISHED` and
`expected_values_correctness=NOT_ESTABLISHED`. MATCH shows agreement with the
structured requirements. It does not establish that those requirements represent
a person's free-form request or that the supplied expected snapshots have correct
arithmetic values. Existing execution/replay qualification remains separate.

The additive `experiments/visilang_pipeline_intent_mutations` suite freezes
requirements and independent snapshots before generating candidates, checks all
six result states, preserves inputs and reports, and guards all field, operation
and pipeline execution/replay entry points. It includes records, sparse 2D/3D,
DENSE/AOS/SOA, i32/u32/f32, spelling equivalence, changed references, operands,
stage order, budgets, stale pins and malformed declarations. Its artifacts qualify
synthetic intent comparisons only. No provider or network access is involved.
