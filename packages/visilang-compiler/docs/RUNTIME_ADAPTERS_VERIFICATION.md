# Runtime adapters: verification and stage record

31 October 2026; package `0.1.0a2`; experimental local Python APIs.
The user authorized both adapters while preserving exact integer and float64
contracts and leaving the original experiments unchanged. Supplied documents were
read as reference material; their historical directions did not expand that scope.

## Implemented acceptance gates

| Gate | Implementation | Fresh evidence | Status |
|---|---|---|---|
| STRUCTURED-TVA-001 | `structured_runtime`: pinned canonical program/glyph codec; explicit host source bindings; exact-reference backend; bounded inputs; exact total/count and rational pair; provenance receipts | 48 dedicated tests, including signed64 endpoints, totals beyond signed64, unknown/ineligible/valid-zero behavior, reordered/duplicate bindings, serialization and cancellation | PASS for the bounded Python profile |
| FEATURE_VECTOR-TRANSPORT-001 | `feature_vector_transport`: optional pinned crypto dependency; unchanged wire/state implementation; float64 derived features; host-policy preflight before atomic replay admission; explicit uncertain outcomes | 18 adapter integration/independent tests, plus 10 subtests: 256-edge max-value fixture, f32 failure control, replay/reopen, concurrent duplicate admission, policy rejection, tamper, cancellation, post-reservation and post-admission failures | PASS for local synthetic fixtures |
| Preserved behavior | Exact codec/proof bytes; feature/envelope implementation copies with package-relative imports only | Original unchanged suites redirected to packaged implementations in disposable copies: 40 feature_vector tests and 22 TVA Python tests pass | PASS |
| Prior Python/DSPy/retrieval seams | Existing SDK, agent boundary, bridge, TypedIR and deterministic retrieval runner | Combined focused suite: 276 tests and 10 subtests pass (includes the 66 adapter tests above) | PASS |
| Distribution | Wheel and source distribution; vendored JSON/Lean package data; `[feature_vector]` extra; no base dependency added | Clean base installation imports adapters with crypto/NumPy/DSPy/SDL absent; exact example runs; optional installation runs local transport example; 66 adapter tests and 10 subtests pass against installed wheel outside source tree | PASS |
| Experiment custody | Original experiment trees and seals remain unchanged | FeatureVector: 59 snapshot files unchanged, 57 seal entries verify. Lean: 110 snapshot files unchanged, all 111 seal entries verify. Packaged codec/proof exact, feature/envelope differences limited to imports | PASS |
| New reference custody | Separate read-only intake of supplied documents/archives | 34 reference files hashed; corpus seal 19/19 and source-register hashes 9/9 verify; duplicates identified | PASS for byte custody |

Counts overlap intentionally; installed-package checks are a second execution of
the same 66 adapter cases, not 66 additional independent contracts. The 10
subtests are reported separately from pytest's test count.

## Commands and evidence

Focused staged and post-overlay repository verification uses Python 3.12.14,
cryptography 50.0.2 and DSPy 3.4.1. With `PYTHONDONTWRITEBYTECODE=1`,
`PYTHONHASHSEED=0`, `LITELLM_LOCAL_MODEL_COST_MAP=true` and
`RELATIVITY_PILOT_ROOT` pointing to the preserved retrieval-pilot extraction:

```sh
python -m pytest -p no:cacheprovider \
  tests/test_structured_runtime.py \
  tests/test_runtime_adapters_integration.py \
  tests/test_feature_vector_transport_independent.py \
  tests/test_python_sdk_preview.py tests/test_agent_preview.py \
  tests/test_dspy_bridge_preview.py tests/test_typed_ir.py \
  tests/test_typed_ir_lowering.py \
  experiments/python_dspy_preview/test_runner.py -q --tb=short
python -m build --no-isolation
```

Original experiment test files were copied to separate temporary trees and run
with `python -m unittest discover -s tests -v`. Their local source imports were
redirected through tiny import-only shims to the packaged implementations.
The originals and their test fixtures were never edited. Installed-wheel checks
copy the three new adapter test files outside the repository so its conftest
cannot substitute source imports for installed code.

Local evidence is retained separately in the project mirror under
`outputs/relativity-runtime-adapters-v1-2026-10-31/`: test/build/install logs,
installed verification commands, preservation hashes, source intake, original
baseline inventory, guarded overlay manifest and post-overlay verification.
The distribution includes the source pins; raw experimental evidence is not
added to the library or made into runtime authority.

## Explicit limits and remaining stages

- This pass does not run Lean during evaluation or rerun the complete Lean build.
  The preceding experiment review recorded 16 theorem audits, two rejected false
  controls and 6,182 executable comparisons. Those are earlier scoped evidence;
  each new runtime receipt says `NOT_RUN_THIS_CALL` for proof checking.
- The earlier full legacy numerical suite had 174 failures and 554 errors, largely
  environment-dependent shader/tool/path issues. That complete suite was not
  rerun for this adapter pass. The affected focused suite is green; this is not a
  claim that the whole legacy repository is green.
- Float64 feature tolerance remains the original absolute `1e-7`; receivers
  return the recomputed canonical view. Features are not source identity or proof.
- External source hashes/revisions are caller declarations, not authenticated
  source bytes. Receiver provenance is receiver-local; v1 transport does not
  carry or authenticate an external source map.
- Replay protection is bounded local at-most-once admission, not exactly-once
  application processing. Directional key ownership, rollback/cloning, distributed
  coordination and production key lifecycle remain outside qualification.
- Windows/Linux, GPU/ANE/MLX execution, live provider DSPy calls and production
  cryptographic deployment remain NOT_RUN in this pass.
- HARMONIC-EVAL-001 remains deferred with no presumption of retrieval gain.
  The newly supplied parser/Experiment 22 are design inputs requiring a separate
  grammar/context/typed-lowering stage, as detailed in the reference intake.
