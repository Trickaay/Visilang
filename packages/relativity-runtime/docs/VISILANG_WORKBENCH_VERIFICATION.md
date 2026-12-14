# Offline workbench and source registry verification

31 October 2026, package `0.1.0a4`. Authorized scope: offline workbench plus source
registry and replay, preserving original experiments and exact runtime contracts.
No provider, credential, router, network or native numerical backend is invoked.

## Acceptance evidence

| Requirement | Fresh check | Result |
|---|---|---|
| Inspect, resolve, compile and evaluate are distinct stages | CLI/API fixtures forbid evaluator/aggregation calls during inspection, resolution and compilation; unresolved/ambiguous candidates remain visible; resolution does not read scalar files | PASS |
| Actual source contents determine scalar bindings | Byte hashes, exact source identity/revision, strict signed64 record schema and registry-owned eligibility; malformed, stale, missing, extra, duplicate and coerced fields fail | PASS |
| Explicit host registry selection | Required independent raw registry SHA-256; no digest read from the selected document as approval; changed bytes fail; context source references must exist | PASS |
| Bounded source access | Relative path grammar, no-follow descriptor traversal, regular-file-only reads, FIFO rejection with subprocess timeout, leaf/ancestor symlinks, per-record and aggregate budgets, change-during-read rejection, root-directory replacement probe | PASS on macOS |
| Saved replay versus current-source check | Saved snapshots reproduce after source deletion; explicit current mode rejects missing/changed files before evaluation; saved replay performs no current-source reads | PASS |
| Saved claims do not become authority | Independent registry and bundle pins; rehashed tampered plans/results/receipts/metadata/snapshots/source/implementation rejected; canonical JSON comparison catches Boolean/integer aliases | PASS |
| Exact runtime preservation | Existing runtime objects/evaluator; signed64 minimum negation, totals beyond signed64, valid-zero/no-evidence distinction; current float64 transport and frontend regressions retained | PASS |
| Safe artifact output | No write without explicit output request; complete file published exclusively; existing file/symlink unchanged; eight-writer collision has one complete winner | PASS |
| Integrated regression | 93 new workbench tests plus 369 existing focused frontend/runtime/SDK/DSPy/TypedIR/retrieval tests | 462 passed, 10 subtests passed |
| Distribution and user workflow | Wheel/sdist build; clean base install; console entrypoint and module entrypoint; temporary/persistent synthetic demo; all commands exercised; installed workbench tests outside source imports | PASS |
| Custody | All 168 existing source files unchanged; original experiment snapshots unchanged; 57 feature_vector and 111 Lean seal entries; all 34 reference hashes | PASS |

The 93 new cases comprise 15 core workflow/snapshot cases, 22 CLI cases and 56
independent registry/replay cases. Installed checks repeat those same tests and
are not additional distinct requirements. Earlier frontend and runtime tests
also overlap their historical verification records. The initial missing-module
failure is retained as gap evidence.

## Reproduce and evidence

With the repository's test dependencies, and its optional DSPy/feature_vector dependencies
for the broader regression suite:

```sh
python -m pytest -p no:cacheprovider tests/test_visilang_workbench.py tests/test_visilang_cli.py tests/test_visilang_registry_independent.py -q
python examples/visilang_workbench_example.py
python -m build --no-isolation
```

The broader check additionally runs both frontend files, all three runtime-adapter
files, SDK/agent/DSPy preview checks, TypedIR/lowering and the retrieval preview
runner. Environment: Python 3.12.14 on macOS arm64; bytecode disabled;
`PYTHONHASHSEED=0`; `LITELLM_LOCAL_MODEL_COST_MAP=true`; preserved retrieval package
selected through `RELATIVITY_PILOT_ROOT`. No live inference is performed.

Evidence is retained separately under the project mirror's
`outputs/relativity-visilang-workbench-v1-2026-10-31/`: test/build/install logs,
commands, source/experiment hashes, guarded overlay, original metadata/README
backups, reviewable patch, wheel/sdist, synthetic CLI fixture and final verification.
No original source/evidence tree is edited. Post-overlay tests run from the actual
repository with cache/bytecode output disabled.

## Limits

- Source files must use the explicit scalar-record schema. Arbitrary prose
  extraction, learned interpretation and general mathematical semantics are absent.
- Pins establish selected byte identities. They do not prove truth, authorship,
  historical execution, user approval or global freshness. A replay digest from
  the artifact itself is not an independent host pin.
- The host-selected root is resolved once (including an explicitly selected root
  alias), then registry-controlled path components are anchored through no-follow
  descriptors. Source snapshots are individually verified; the filesystem is not
  globally locked or made transactionally atomic. Hash/collision resistance and
  an uncompromised host are assumed.
- Saved replay makes no current-source claim. Current mode verifies only the
  program's selected source subset; use `verify-sources` to check the full registry.
- Replay pins implementation bytes and fails on drift; migration to later code is
  separate work. No saved plan/result is executed directly. No formal frontend or
  workbench proof is claimed.
- CLI help uses conventional argparse text; command results and expected failures
  are JSON. Publication is atomic and non-overwriting, but not a power-loss
  durability or distributed transaction guarantee.
- Windows/Linux qualification, live models, GPU/native execution and production
  key/state deployment remain outside this stage. The earlier full legacy suite's
  174 failures and 554 errors were not rerun or reclassified; the affected focused
  suite is green.
