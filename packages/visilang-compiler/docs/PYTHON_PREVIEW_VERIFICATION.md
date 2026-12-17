# Python/DSPy integration preview — stage and verification ledger

31 October 2026. Version `0.1.0a1`. Implemented against the supplied 870-file
Relativity DSL snapshot. The numerical implementation, existing tests, contracts
and frozen evidence are unchanged. The original README is preserved in the
separate evidence bundle; the repository README now introduces the preview.

## Stage status

| Stage | Status | Delivered / remaining |
|---|---|---|
| PY-SDK-001 | PASS for bounded preview | Installable wheel/sdist; headless public facade; capability/diagnostic/artifact APIs; owned CPU arrays and explicit reference execution; existing imports preserved |
| AGENT-CONTRACT-001 | PASS for declared selector contract | Versioned strict records; one typed selection signature; safe serialization; input/output/call/time limits; actual-attempt traces; cancellation; rejection of stateful providers; tool declarations only |
| DSPY-BRIDGE-001 | PARTIAL | DSPy 3.4.1 optional engine bridge, pinned adapter, disabled retries/cache, sync/async isolation, mock and OpenAI/Anthropic fake-wire tests pass. Live configured provider NOT_RUN |
| EVIDENCE-PILOT-001 | PARTIAL | Existing deterministic successors retained. Combined baseline plus replay/DSPy mocks reproduced on all 176 original questions with unchanged reader and dual byte caps. Fresh split-world real-selector comparison NOT_RUN |
| OPTIMIZATION-001 | NOT_RUN | Requires real unoptimized baseline, separate train/development/final worlds, pinned provider and observation/spend budget. No optimizer or weight training launched |
| LANGUAGE-AND-RUNTIME-002 | NOT_RUN | Requires stable Python semantics and separate native/checkpoint/tokenizer/platform qualification; existing grammar/registry unchanged |
| STRUCTURED-TVA-001 | REVIEWED / adapter NOT_RUN | Existing exact profile/proofs freshly checked; add an optional exact adapter with separate arithmetic contract |
| FEATURE_VECTOR-TRANSPORT-001 | REVIEWED / adapter NOT_RUN | Existing local envelope/replay prototype freshly checked; payload mapping and key/state/application lifecycle integration still required |
| HARMONIC-EVAL-001 | NOT_RUN | Preserve recorded null feature advantage; require separate held-out structural/bin/feature comparison |

The broader roadmap is not complete. `PASS` above applies to the explicit preview
scope, not general Python-on-GPU, deployed agent execution, native models, S11,
cryptographic production qualification or learned retrieval quality.

## Fresh implementation checks

Environment: macOS arm64, Python 3.12.14, DSPy 3.4.1. Full installed dependency
versions, raw commands/results and hash manifests are in the separate evidence
bundle. These tests use no live model credentials.

- **210 passed** in the final integrated focused run: 35 SDK, 30 agent boundary,
  25 DSPy bridge, 19 retrieval integration checks and 101 existing TypedIR/lowering
  checks. Command: `python -m pytest tests/test_agent_preview.py
  tests/test_python_sdk_preview.py tests/test_dspy_bridge_preview.py
  tests/test_typed_ir.py tests/test_typed_ir_lowering.py
  experiments/python_dspy_preview/test_runner.py -q`, with
  `PYTHONHASHSEED=0`, offline DSPy metadata and explicit preserved pilot root.
- Wheel and source distribution build using `python -m build --no-isolation`.
  The wheel installs offline with `pip install --no-index --no-deps` into a
  fresh virtual environment. Installed examples run with Python `-I` from outside
  the checkout, without `PYTHONPATH` or test-conftest injection.
- Base environment contains none of NumPy, DSPy, pygame or SDL. SDK/reference and
  deterministic selector examples pass; importing legacy compiler/parser/TypedIR
  plus new modules imports no optional packages. Packaged kernel/shader resources
  are present. Installed DSPy example is separately tested in the dependency
  environment with `-I` and no source-path injection.
- Independently identified record-validation and async-event cancellation gaps
  were repaired and covered by regression tests. Strict decoding rejects invalid
  versions/types, negative counts, nonfinite/oversized numeric conversions and
  invalid Unicode. In-flight async event/task cancellation retains an attempt trace.

## Historical full-suite comparison — not a green full suite

The full suite cannot pass in this host environment/snapshot:

| Tree | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| Untouched supplied baseline | 4,345 | 174 | 554 | 55 |
| Staged tree at broad comparison | 4,417 | 174 | 554 | 55 |

All **728 failure/error test IDs match exactly**, with zero added or removed
failures. Many require missing `glslangValidator`/`spirv-cross`, pinned legacy
inputs whose saved hashes do not match this supplied snapshot, or hardcoded
Windows source locations absent on this Mac. Initial collection also lacked
pygame; installing the existing visualization dependencies into the isolated
test environment resolved that collection blocker before this comparison.

This comparison ran before the final additional validation tests and experiment
harness. The final 210-test check above exercises their final state. Existing
implementation/test bytes remain unchanged; failures were neither patched out
nor recast as skips. A separate direct-GLSL test run likewise encountered missing
external shader tools. Native GPU/Windows, real model and external toolchain
qualification remain NOT_RUN; source generation is not execution evidence.

## Retrieval archive and current diagnostic

Supplied archive SHA-256:
`68e23dc8f1b1460daa4b7e4ade1a0a4ef428c8cc97d66dda23c5ec12ff81156e`.
Validated 5,245 members, 353,266,209 expanded bytes, bounded size and safe member
paths before extraction. Retained source archive is unchanged; extracted originals
are separate from new outputs. The active runner pins 195 code/data files and
loads reviewed source bytes, never downloaded bytecode or ancestor runners.

Two complete diagnostic runs each processed **176 questions**, made **176 actual
mocked provider attempts** and **352 unchanged-reader calls** (baseline plus
selector). One uses the direct replay mock; one uses actual DSPy formatting and
an lm15 mock engine. Both have zero operational failures and exact selected-ID,
order and reader-output agreement with the freshly derived baseline. The maximum
combined reader payload was 2,973 bytes; maximum rendered source was 1,308 bytes.
The application retains the four-record limit and both independent 4,096-byte caps.

Fresh combined evaluation reproduced **46/52 complete known tasks and 80/80
missing-task abstentions**. A separate post-prediction comparison with all 176
archived `combined_nav_seeds` decisions found zero differences in selected IDs,
exact reader-input hash or full reader output. Source pins match before and after.
These are reused scored worlds; mocks receive fresh baseline IDs by design.
This establishes compatibility/custody, not model quality or generalization.

Later archive experiments remain relevant: external prose can exceed the fixed
reader's supported semantics even with full gold evidence. A selector cannot
claim to solve that reader limitation. See the experiment's `REVIEW.md`.

## Additional experiment review

Freshly rerun feature_vector suite: **40 tests pass**, seal intact. Freshly rerun Lean
slice: **22 tests, 16 theorem audits, two rejected false controls and 6,182 compiled
comparisons pass**, seal intact. Shared codec identity verified. No benchmark
campaign, key-management deployment or runtime integration was performed.

The main cross-contract blockers are exact integer versus finite-width arithmetic,
float64 harmonic validation versus SDK f32 rounding, different payload schemas,
and explicit key/replay/application lifecycle responsibilities. See
[`EXPERIMENT_INTEGRATION_REVIEW.md`](EXPERIMENT_INTEGRATION_REVIEW.md) for the added
stages and acceptance gates. Both original experiments remain unchanged.

## Continue in order

1. Configure one chosen OpenAI or Anthropic model/revision locally and run a capped
   development-only live provider diagnostic. Keep keys out of saved files.
2. Freeze new training/development/final worlds and comparison controls before
   measuring selector quality. Retain competing evidence and record total
   candidate observation, tokens, attempts and latency separately from final
   reader evidence size.
3. Establish the unoptimized real baseline before bounded prompt optimization.
4. Develop the exact structured-program adapter and a versioned transport payload
   as optional stages; qualify numeric lowering only if needed. Native models,
   expanded syntax and scheduling retain their own later gates.
