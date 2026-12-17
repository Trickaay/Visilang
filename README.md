# VisiLang

**VisiLang is a programming language you read as pictures, not lines of text.** A program is a short sequence of glyphs — a visual grammar — and a typed compiler turns it into code that runs on the GPU. The language is built on the **Domain Representation Algebra (DRA)**, which gives its types and operations their mathematical meaning.

This repository holds the **language** itself: an executable mathematical reference, plus a bounded, Python-hosted compiler and runtime. You can read and run real programs in it today, though it is early. The DRA mathematics and the Relativity showcase live in their own repositories (see Related projects).

> **Status: first public release (`0.1`).** This is an early, honest release: it runs from a source checkout (no install step is needed for the walkthroughs), and a few things — such as an installable CLI — are deferred to a later revision. The sealed mathematical reference and component identities are preserved exactly.

## Two routes

1. **Run the mathematical reference** — `packages/math-reference/` (sealed `0.1.0-rc1`, Apache-2.0,
   7 bounded operations, stdlib-only).
2. **Try the computational examples** — `packages/visilang-compiler/` (the Relativity kernel DSL +
   pipeline, and the standalone VisiLang general-purpose language; Apache-2.0, scrubbed public
   subset, no trained weights).

Run both with `python examples/run_walkthroughs.py`.

### Install & run (first release)

This first release runs from a **source checkout** — the supported route; no install step is needed
to run the walkthroughs. To run a VisiLang program directly, from `packages/visilang-compiler/`:

```sh
PYTHONPATH=src python -B -m relativity_kernel_dsl.visilang_tool run apps/calculator/calculator.vl
```

An installable wheel / console CLI is **deferred to a later reviewed revision**: the current
packaging metadata is a draft (it omits some example data and the entry points), so the wheel is not
a supported install path for this release. The proposal lives in
`packages/visilang-compiler/packaging/`.

## Components

| Component | Path | Version | Status |
|---|---|---|---|
| VisiLang Mathematical Reference | `packages/math-reference/` | `0.1.0-rc1` (`da30166c…`) | **Ready** — sealed asset preserved, validated |
| VisiLang compiler | `packages/visilang-compiler/` | `0.1.0a19-public3` (tree `cc67953a…`) | **Released** — scrubbed public subset (837 files), Apache-2.0; the Relativity kernel DSL compiler/SDK (`.rfrk` → typed IR → GLSL/SDL3-GPU) plus the standalone VisiLang language; derivation in `packages/visilang-compiler/PROVENANCE_AND_SCRUB.md` |
| Walkthroughs | `examples/` | — | **Included** — `run_walkthroughs.py`: host-supported routes report PASS/SKIP/FAIL (2 PASS here) |

## Related projects (separate repositories)

VisiLang is built around the Domain Representation Algebra, and its kernel DSL drives the Relativity
showcase. Both are published independently:

- **Domain Representation Algebra** — the mathematical basis (research under CC BY 4.0, code under
  Apache-2.0): <https://github.com/Trickaay/Domain-Representation-Algebra>
- **Relativity** — the live Solar System gravity showcase/simulator: <https://github.com/Trickaay/relativity>
- **Cross Dynamics** — the portal site linking all three (GitHub Pages).

See `CAPABILITY_STATUS.md` for exactly what each component does and does **not** claim.

## Licence

The VisiLang language is released under **Apache-2.0** (the root `LICENSE`), with **MIT** as an
accepted alternative and a **Developer Certificate of Origin (DCO)** sign-off for contributions. The
IDE and Cloud components are **proprietary** and are **not** part of this public repository. The
repository root carries the Apache-2.0 `LICENSE` and a `NOTICE`; the components under `packages/`
keep their own `LICENSE`/`NOTICE`, preserved intact. The Domain Representation Algebra is licensed in
its own repository (research under CC BY 4.0, code under Apache-2.0). Imported components preserve
their applicable third-party notices. The sealed `rc1` ZIP is never edited; any source change gets a
new component revision and fresh verification, never a relabelled old artifact.

## Acknowledgements

Built in partnership with Claude — a peer for rapid-fire feedback and pattern recognition, and a steady insistence on provenance over silent assumptions. The work and its direction are my own.
