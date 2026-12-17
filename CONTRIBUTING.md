<!-- PRIVATE STAGING — not published. Draft contribution guide for the first VisiLang release. -->

# Contributing to VisiLang

Thanks for your interest in VisiLang. This is an early, experimental release; the guidance below
describes how the project is organised and the norms a contribution is expected to respect.

> **Contribution sign-off is not yet finalised.** The owner will confirm the mechanism (a
> lightweight Developer Certificate of Origin, or a Contributor License Agreement) before the
> repository accepts outside contributions. Until then, treat this file as a draft and open an issue
> to discuss a change before sending one.

## What lives here

This repository is a curated **public** release. It is not the engineering history: the private
development repository, internal accounting artifacts, and the internals of the sealed mathematical
reference are intentionally not part of it. Components:

- `packages/math-reference/` — the sealed `0.1.0-rc1` reference. **Never edit the sealed ZIP.** A
  correction is published as a *new version*, never a relabelled old artifact.
- `packages/relativity-runtime/` — the scrubbed public subset of the Relativity DSL, compiler and
  reference runtimes, plus the standalone VisiLang language. It carries its own `LICENSE`, `NOTICE`
  and `PROVENANCE_AND_SCRUB.md`.
- `research/` — definitions, lineage and worked notes. Preserve historical filenames, source hashes
  and theorem statements; corrections are kept as **labelled history**, not silent rewrites.
- `examples/`, `docs/`, `release/` — walkthrough runner, site, and release records.

## Running the code

This release runs from a **source checkout** — no install step is required. From
`packages/relativity-runtime/`:

```sh
PYTHONPATH=src python -B -m pytest -q          # component tests
PYTHONPATH=src python -B -m relativity_kernel_dsl.visilang_tool run apps/calculator/calculator.vl
```

The umbrella walkthroughs run with `python examples/run_walkthroughs.py`.

## Changing a derived component

`packages/relativity-runtime/` is a **derived revision** with a content-addressed identity. If you
change any content file under it:

1. Regenerate its `COMPONENT_SHA256SUMS.txt` and record the **new tree digest** (the derivation
   recipe is described in that component's `PROVENANCE_AND_SCRUB.md`).
2. Treat the result as a **new owner-named revision** with its own identity — do not relabel an
   existing one.
3. Re-run the component's verification in the release environment and record it as **fresh evidence**
   on the exact tree. A historical PASS is never carried forward as fresh evidence.

Do not perform blanket hash replacement to make reviewed-evidence (golden) tests pass; a changed
reviewed input needs its diff reviewed and its evidence reproduced before any digest is re-pinned.

## Claims and honesty

- Do not overstate what the code establishes. Keep the capability boundaries in
  [`CAPABILITY_STATUS.md`](CAPABILITY_STATUS.md) accurate; state what is bounded, unproven or open.
- Any model- or tool-assisted result must attribute the arithmetic, argument selection and routing
  to the component that performed it.
- Preserve third-party and component notices; keep attribution intact when copying source.

## Reporting issues

Open an issue describing what you observed, the exact command, and the environment (OS, Python
version, and whether a GPU / `glslangValidator` toolchain was present). For anything
security-sensitive, contact the owner privately rather than opening a public issue.
