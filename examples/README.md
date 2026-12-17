<!-- PRIVATE STAGING — not published. -->

# Walkthroughs

Two routes into the VisiLang language. Run the ones this host supports:

```sh
python examples/run_walkthroughs.py
```

Outcomes are three-valued: **PASS** (ran and succeeded), **SKIP** (a dependency this host lacks —
not a defect), **FAIL** (ran but did not satisfy its success condition). SKIPs do not fail the run.

| # | Route | Points to | Needs | Runs on the staging host? |
|---|---|---|---|---|
| 1 | Run the mathematical reference | `packages/math-reference/` (sealed rc1 → `quickstart.py`) | Python (stdlib; optional SymPy oracle) | **Yes** — 7 operations, verified-exact |
| 2 | Try the computational examples | `packages/visilang-compiler/examples/` (template → contract → run → replay) | Python (stdlib) | **Yes** — 4/4 pipeline demos PASS |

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

## Sibling projects (separate repositories)

The research and the showcase that the landing site links to live in their own repositories:

- **Domain Representation Algebra** — the mathematical basis VisiLang is built around:
  <https://github.com/Trickaay/Domain-Representation-Algebra>
- **Relativity** — the live Solar System gravity showcase/simulator:
  <https://github.com/Trickaay/relativity>

## Recorded result on the staging host (Windows)

```
PASS  1. Run the mathematical reference
PASS  2. Try the computational examples
```

A fresh run belongs in the release environment; a historical PASS is never carried forward as fresh
release evidence.
