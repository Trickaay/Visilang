<!-- PRIVATE STAGING — not published. -->

# Walkthroughs

Three routes into the umbrella, matching the landing page. Run the ones this host supports:

```powershell
python examples/run_walkthroughs.py
```

Outcomes are three-valued: **PASS** (ran and succeeded), **SKIP** (a dependency this host lacks —
not a defect), **FAIL** (ran but did not satisfy its success condition). SKIPs do not fail the run.

| # | Route | Points to | Needs | Runs on the staging host? |
|---|---|---|---|---|
| 1 | Run the mathematical reference | `packages/math-reference/` (sealed rc1 → `quickstart.py`) | Python + SymPy | **Yes** — 7 operations, verified-exact |
| 2 | Try the computational examples | `packages/relativity-runtime/examples/` (template → contract → run → replay) | Python (stdlib) | **Yes** — 4/4 pipeline demos PASS |
| 3 | Explore the research | `research/case-studies/certified-periods/` (period-bounds figure) | Python + Matplotlib | **Partial** — data validates; figure render SKIPs without Matplotlib |

## What each demonstrates

1. **Mathematical reference.** The bounded 7-operation reference with explicit types and
   mathematical contracts, straight from the unmodified sealed `0.1.0-rc1` ZIP. The full test suite
   (`tests/`) needs `pytest` and is a release-environment check.
2. **Computational examples.** The existing authoring→execution profile: a pipeline template is
   instantiated, its operation/stage contracts are checked, it is run, and the run is replayed for
   byte-identical receipts. These are stdlib-only and emit `source_authority: NOT_GRANTED` /
   `formal_proof: NOT_PROVED` — they demonstrate the mechanism, not a proof. The GPU/SDL3 `.rfrk`
   and pygame demos in the same directory need the native toolchain and are **not** part of this
   runner.
3. **Research.** Loads the transcribed certificate radii and (where Matplotlib is present)
   regenerates the figure from the source table. It does **not** rerun a certificate verifier; the
   scientific results live in the private sources (see
   [`../research/dra/SOURCES.md`](../research/dra/SOURCES.md)).

## Recorded result on the staging host (Windows, 2026-12-10)

```
PASS  1. Run the mathematical reference
PASS  2. Try the computational examples
SKIP  3. Explore the research        (data OK; Matplotlib not installed)
```

A fresh run belongs in the release environment; a historical PASS is never carried forward as fresh
release evidence.
