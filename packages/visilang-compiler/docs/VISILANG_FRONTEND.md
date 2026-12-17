# VisiLang declaration frontend, v1

Experimental package `0.1.0a3`. This is the next bounded frontend stage after the
exact runtime adapters: declaration surface -> lexical AST -> host context ->
existing `tva.message-int.v1` candidate plan. It does not change the original
experiments, runtime adapters, glyph codec, exact arithmetic or float64 transport.

## Contract and grammar

`relativity_kernel_dsl.visilang_frontend` is a standard-library-only module.
`parse_declaration(text)` returns a `ParsedDeclaration` with original `surface`,
`mode` and a `Declaration(base, suffix=None, modifier=None)` lexical AST. The
AST has schema `visilang.declaration.v1` and strict `to_json/from_json` methods.
It does not claim a semantic interpretation.

The supported surface grammar is:

```ebnf
atom        = ASCII_ALNUM+ | JSON_STRING ;
safe        = atom [ "_{" atom "}" ] [ "^{" atom "}" ] ;
unicode     = ASCII_ALNUM+ SUBSCRIPT* SUPERSCRIPT* ;
```

All input must be consumed. Empty components, repeated/reordered qualifiers,
interior qualifiers, mixed safe/Unicode suffixes and unquoted whitespace are
invalid. JSON strings provide escaping for quotes, backslashes and delimiters;
quoted components may carry explicit Unicode glyphs without interpreting them.
Control, format, surrogate and line/paragraph separator characters are rejected,
including escaped forms. No Unicode normalization, confusable substitution or
case folding occurs. Unquoted superscript/subscript glyphs use exactly the
explicit v0.2 tables, not Unicode-block guesses. `Aᵀ` and `H₂O` are outside this
profile; unsupported tails are never discarded. `2³` parses lexically but is
not evaluated as exponentiation.

`render_declaration(declaration, mode='safe')` produces the deterministic escaped
safe form. `mode='unicode'` works only when the base is ASCII alphanumeric and
all qualifier characters exist in the explicit tables; otherwise it raises a
structured error. Parsing either representation preserves the lexical AST.
The original spelling is kept separately; AST equality does not imply identical
source bytes. Empty string and missing qualifier are not interchangeable.

Limits: 4,096 UTF-8 bytes per surface; 512 bytes per component; 1 MiB per source
or AST JSON document; 4,096 ordered edges; 1,024 context symbols; eight unranked
candidate sources per symbol; 1 MiB canonical context. These are frontend limits,
not changes to runtime limits or an OS resource sandbox. Parsing is synchronous.

## Explicit context and source ownership

A host constructs `Context(context_id, revision, destination, symbols)` with
`SymbolBinding(declaration, sources)` entries. IDs/revisions are nonempty exact
text; `sources` is a tuple of runtime integer source IDs. The context has profile
`visilang.tva-context.v1`, a single allowed destination and exact lexical keys.
Duplicate keys or candidate IDs are rejected. Candidate ordering is not a rank.
Different contexts may map the same declaration to different sources. Qualifiers
are part of the key, not routing, execution, truth or eligibility instructions.

`resolve(declaration, context=context)` returns `Resolution(status, candidates)`:
zero candidates is `UNRESOLVED`, one is `RESOLVED`, more is `AMBIGUOUS`.
Missing and explicitly empty entries are unresolved. There is no first-match,
confidence threshold, external lookup or model fallback. Hosts must resolve
ambiguity explicitly by supplying a revised context. The frontend has no context
JSON loader that would promote a model-authored context into host authority.

Source values, source identity/revision/hash and eligibility are separately
supplied as the existing immutable `SourceBinding` records. The frontend records
these declarations but does not authenticate source bytes or truth. The host
must obtain them independently of a generated source document.

## Program source and lowering

`SourceEdge(id, source, eligible, polarity)` and
`SourceProgram(destination, context_id, context_revision, edges)` provide a
versioned source AST with strict `to_json/from_json`. In Python `eligible` is a
Boolean and polarity is exactly `-1`, `0` or `1`. Its JSON spelling deliberately
uses the existing profile's exact eligibility and polarity glyphs:

```json
{"schema":"visilang.tva-source.v1","context":{"id":"demo","revision":"r1"},"destination":7,"edges":[{"id":0,"source":"memory_{ctx}^{verified}","eligibility":"✓","polarity":"⊕"}]}
```

This is a **new source profile**, not the existing `visilang.tva-message.v1`
wire codec. Edges contain source expressions, never scalar values or source
provenance records. Explicit edge IDs preserve order and repeated-source
multiplicity. Unknown polarity `?` means zero contribution under the unchanged
TVA field contract; it does not permit an unresolved source meaning. Duplicate
JSON keys, extra fields, floats, Booleans-as-integers and glyph aliases fail.

`compile_source(text, *, context, bindings)` parses and lowers only. It requires
matching context ID/revision and allowed destination, a unique resolution for
every edge, and exactly one independent binding for every referenced source.
Binding IDs/source identities are unique. A requested eligible edge cannot
increase host eligibility. Scalar values come solely from bindings. Empty edge
lists are allowed, with an empty binding tuple. It returns `CompiledProgram`:

- `source`: original decoded UTF-8 source text, including spelling and whitespace;
- `plan`: unchanged `StructuredPlan`, with existing `Program`/`Edge` types;
- `bindings`: owned snapshots for explicit later runtime validation;
- `resolutions`: per-edge lexical AST and unambiguous source resolution;
- `receipt`: raw source, lexical AST, context, source binding and canonical
  runtime program SHA-256 identities, plus profile/version and candidate status.

Errors use `FrontendError.diagnostic` with a stable code and optional character
offset or edge ID. Ambiguity errors also retain their candidate IDs. No partial
plan is returned. A receipt records custody, not attestation; lowering neither
calls `evaluate` nor claims that Lean checked the frontend. A caller explicitly
invokes `structured_runtime.evaluate` afterward with `backend='exact-reference'`.
There is no automatic feature_vector transport, router, tool, file, model or network action.

## Runnable example

```python
from relativity_kernel_dsl import visilang_frontend as v
from relativity_kernel_dsl.structured_runtime import SourceBinding, evaluate

symbol = v.Declaration('memory', 'ctx', 'verified')
context = v.Context('demo', 'r1', 7, (v.SymbolBinding(symbol, (1,)),))
bindings = (SourceBinding(1, 'fixture:memory', 'r1', '0' * 64, True, 2**63 - 1),)
source = v.SourceProgram(7, 'demo', 'r1', (
    v.SourceEdge(0, 'memory_{ctx}^{verified}', True, 1),
    v.SourceEdge(1, 'memory_{ctx}^{verified}', True, 1),
))
compiled = v.compile_source(source.to_json(), context=context, bindings=bindings)
result = evaluate(compiled.plan, backend='exact-reference', bindings=compiled.bindings)
assert (result.total, result.count) == (18446744073709551614, 2)
```

Install with `python -m pip install .`, then run
`python examples/visilang_frontend_example.py`. No optional dependency is needed.

## Source lineage and deferred work

This contract adopts lexical triples and explicit presentation tables from
parser v0.2, context dependence from Experiment 22, and AST/provenance/ambiguity
boundaries from the recovered VisiLang roadmap §§1–3 and §§9–10. It is
new implementation and a newly specified bounded grammar. The original parser
is not patched or presented as having previously implemented this contract.
The reference manifest that pins those inputs is not part of this public subset.

Experiment 22's 13 declared design cases are calibration material, not a trained
resolver or general solver benchmark. Mathematical powers/indexing/transposition,
chemistry, concept normalization, natural language, routing/parallelism, STGA,
and numerical/GPU lowering remain separate future profiles.
The title `verified` in a qualifier is just text, and `agent₂` launches no workers.
See [verification](VISILANG_FRONTEND_VERIFICATION.md) for executed checks and limits.
