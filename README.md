<!-- PRIVATE STAGING TREE — NOT PUBLISHED. Build target for the unified VisiLang release.
     Nothing here is public until the owner creates the repo and publishes. -->

# VisiLang

VisiLang is an open language project for expressing typed computations and mathematical
representations through machine-readable, textual and visual forms. This first release brings
together an executable mathematical reference, bounded Python-hosted computational workflows, and
the representation research guiding their next integration.

> **Status: private staging — not published.** This tree is the staging build for a single umbrella
> release. Component identities and sealed assets are preserved exactly; see `release/RELEASE_MANIFEST.md`.

## Three routes

1. **Run the mathematical reference** — `packages/math-reference/` (sealed `0.1.0-rc1`, Apache-2.0,
   7 bounded operations, stdlib-only).
2. **Try the computational examples** — `packages/relativity-runtime/` (the Relativity DSL +
   pipeline, and the standalone VisiLang general-purpose language; Apache-2.0, scrubbed public
   subset, no trained weights).
3. **Explore the research** — `research/dra/` (field contract, TVT, corrected COGA→STGA→TVA lineage)
   and `research/case-studies/` (certified-period / Hodge working note).

Run the supported routes with `python examples/run_walkthroughs.py`.

### Install & run (first release)

This first release runs from a **source checkout** — the supported route; no install step is needed
to run the walkthroughs. To run a VisiLang program directly, from `packages/relativity-runtime/`:

```sh
PYTHONPATH=src python -B -m relativity_kernel_dsl.visilang_tool run apps/calculator/calculator.vl
```

An installable wheel / console CLI is **deferred to a later reviewed revision**: the current
packaging metadata is a draft (it omits some example data and the entry points), so the wheel is not
a supported install path for this release. The proposal lives in
`packages/relativity-runtime/packaging/`.

## Components

| Component | Path | Version | Status |
|---|---|---|---|
| VisiLang Mathematical Reference | `packages/math-reference/` | `0.1.0-rc1` (`da30166c…`) | **Ready** — sealed asset preserved, validated |
| Relativity computational runtime | `packages/relativity-runtime/` | `0.1.0a19-public3` (tree `cc67953a…`) | **Staged** — scrubbed public subset (837 files), Apache-2.0; refreshed from the current compiler checkpoint (`949b7187…`), adding the sampler2D/image2D kernel work, three versioned example fixtures, and the standalone VisiLang language; fresh leakage scan 2026-12-17 clean (no personal paths, names, keys); derivation in `packages/relativity-runtime/PROVENANCE_AND_SCRUB.md`. Fresh component PASS to be run in the release environment |
| DRA / COGA→STGA→TVA / TVT research | `research/dra/` | planning-0.2 | **Curated** — definitions, corrected lineage, worked examples, claim-to-source index, source register (S1–S14 links private, pending public replacement) |
| Certified-period / Hodge case study | `research/case-studies/` | note-0.1 | **Curated** — K3 certificate note + claim table, period data/figure/script, precise open Hodge question (no conjecture-resolution claimed) |
| Walkthroughs | `examples/` | — | **Wired** — `run_walkthroughs.py`: host-supported routes report PASS/SKIP/FAIL (2 PASS, 1 SKIP here) |
| Public site | `docs/` | — | **Built** — reviewed DRA research page (`docs/index.html`), self-contained; rendered-browser check PASS in-app (toggle + figure live). Repo/DOI/source links pending |

See `CAPABILITY_STATUS.md` for exactly what each component does and does **not** claim, and
`release/PRE_PUBLICATION_CHECKLIST.md` for the remaining owner-only steps before publishing.

## Licence

Apache-2.0 is the settled choice for owner-authored release code, including the Relativity runtime
in this release. The repository root carries the Apache-2.0 `LICENSE` and a `NOTICE`; the components
under `packages/` keep their own `LICENSE`/`NOTICE`, preserved intact. Terms for the research
material under `research/` and for external contributions are confirmed separately by the owner.
Imported components preserve their applicable existing and third-party notices. The sealed `rc1` ZIP
is never edited; any source change gets a new component revision and fresh verification, never a
relabelled old artifact.
