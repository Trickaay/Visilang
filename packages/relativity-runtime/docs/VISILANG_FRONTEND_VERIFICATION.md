# VisiLang declaration frontend verification

31 October 2026, package `0.1.0a3`. Scope: the newly specified declaration grammar,
explicit host context and lowering into the existing exact TVA runtime. Attached
materials are design/evidence inputs; historical instructions were not executed.

## Acceptance results

| Requirement | Fresh evidence | Result |
|---|---|---|
| Explicit bounded grammar, no partial acceptance | Malformed/reordered delimiters, unsupported tails, invalid UTF-8, duplicate JSON keys, Unicode controls/format characters, wrong types and size/capacity boundaries | PASS |
| Lossless lexical AST with separate source spelling | All six supplied parser round-trip examples; escaped quotes/braces/backslashes; Unicode vs safe spelling; exact raw-source and AST hashes; no normalization | PASS |
| Context-dependent meaning without inferred execution | All 13 Experiment 22 cases used as scoped lexical/collision controls; two unsupported forms rejected, eleven lexically parsed but unresolved without host mappings; ambiguity retained and blocks lowering | PASS for this declaration profile |
| Host source authority and destination boundary | Context ID/revision and destination checks; exact independent binding set; no source-authored scalar/provenance fields; eligibility cannot be increased by qualifier or edge | PASS |
| Exact TVA compatibility | Exact runtime class/serialization parity; signed64 minimum negation; repeated signed64 maximum totals beyond signed64; ordered multiplicity; unknown/ineligible and valid-zero distinction; 100 seeded oracle comparisons; frontend-to-transport max-profile float64 round trip | PASS |
| Compilation is separate from evaluation | Independent test forbids runtime `evaluate` and codec `aggregate` during lowering; receipts enforce candidate/NOT_RUN claims; import/compile does not import optional runtimes | PASS |
| Integrated regression | 93 frontend cases plus the existing 276 focused runtime, SDK, agent, DSPy, TypedIR and retrieval cases | 369 passed, 10 subtests passed |
| Installed package | Wheel/sdist build; source parity; clean base environment without crypto/NumPy/DSPy/SDL; runnable example and guide snippet; 93 frontend tests against installed wheel outside repository imports | PASS |
| Original/runtime preservation | All existing runtime/codec/proof/transport source hashes unchanged; original snapshots unchanged; 57 feature_vector and 111 Lean seal entries verify; 34 supplied-reference hashes verify | PASS |

The 100 seeded comparisons run inside one test. Installed checks rerun the same
93 frontend cases; they are not 93 additional independent requirements.
The initial gap check failed because the frontend module did not exist. It is
retained alongside the successful checks. Independent review produced 50 of the
93 frontend cases and checked that compilation crosses no evaluation boundary.
A superscript-table alignment error was found during construction and corrected
to exact explicit dictionary literals before the first successful frontend run.

## Reproduce

Use Python 3.12 or newer. Frontend tests require the repository test extra; the single transport
integration case skips when the optional `[feature_vector]` dependency is absent;
the broader checks also use its pinned DSPy/feature_vector optional dependencies and the
preserved retrieval-pilot package via `RELATIVITY_PILOT_ROOT`.

```sh
python -m pytest -p no:cacheprovider \
  tests/test_visilang_frontend.py tests/test_visilang_frontend_independent.py -q
python examples/visilang_frontend_example.py
python -m build --no-isolation
```

The combined command adds `test_structured_runtime.py`,
`test_runtime_adapters_integration.py`, `test_feature_vector_transport_independent.py`,
`test_python_sdk_preview.py`, `test_agent_preview.py`, `test_dspy_bridge_preview.py`,
`test_typed_ir.py`, `test_typed_ir_lowering.py`, and
`experiments/python_dspy_preview/test_runner.py`.
Checks set `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0` and
`LITELLM_LOCAL_MODEL_COST_MAP=true`; no live model or network is required.

The separate local evidence bundle is under the project mirror's
`outputs/relativity-visilang-frontend-v1-2026-10-31/`. It retains baseline and
before/after hashes, original source/reference checks, guarded overlay,
reviewable patch, test/build/install logs, wheel and source distribution, and
post-overlay verification. No original experiment or reference file is changed.

## Limits

This implements `visilang.tva-source.v1`, not generic VisiLang/STGA or an ML
resolver. Experiment 22's declared operator/value results are not rerun as solver
results. `2³`, `eight` and `VIII` acquire no automatic mathematical identity.
Quoted strings allow literal glyph names; they do not add chemistry or arithmetic.
Context and source hashes record caller declarations, not verified source truth.

No frontend proof, Lean rebuild, live-provider call, router activation, native/GPU
execution or cross-platform campaign was performed. Existing exact runtime and
float64 transport contracts remain unchanged. Their prior verification applies
to their bounded claims; it does not prove a frontend interpretation correct.
The earlier full legacy suite's 174 failures and 554 errors were not rerun or
reclassified here; the affected focused suite is green.
