<!-- PRIVATE STAGING — draft release notes for the unified first release. Not published. -->

# VisiLang — first release (draft notes)

**Draft · staging 2026-12-17 · nothing published.** Repository creation, tagging, release bodies
and any DOI are owner actions.

VisiLang is an open language project for expressing typed computations and mathematical
representations through machine-readable, textual and visual forms. This first release brings
together an executable mathematical reference, bounded Python-hosted computational workflows, and
the representation research guiding their next integration.

## What's in this release

| Component | Version | What it is |
|---|---|---|
| Mathematical reference | `0.1.0-rc1` (`da30166c…`) | Sealed, Apache-2.0, 7 bounded operations, deterministic evaluator + glyph codec, stdlib-only |
| Relativity runtime | `0.1.0a19-public3` (tree `cc67953a…`) | Scrubbed public subset of the Relativity DSL: `.rfrk` kernel compiler → GLSL/SDL3-GPU, pipeline/contract tooling, TensorIR, TernPipe, reference `ModelRuntime`, storage-image/sampler2D codegen, and a standalone general-purpose language. Apache-2.0, no trained weights |
| DRA research | planning-0.2 | Domain Representation Algebra: definitions, corrected COGA→STGA→TVA lineage, worked examples, claim-to-source index |
| Case studies | note-0.1 | Certified-period K3 note + the precise open Hodge-correspondence question |

## Three routes (and what runs now)

`python examples/run_walkthroughs.py` — on the Windows staging host: **mathematical reference PASS**,
**computational examples PASS** (4/4 stdlib pipeline demos), **research SKIP** (period data validates;
the figure needs Matplotlib, which isn't installed here). SKIP is "unsupported host", not a defect.

**Supported install:** a source checkout, with no install step. To run a VisiLang program, from
`packages/relativity-runtime/`: `PYTHONPATH=src python -B -m relativity_kernel_dsl.visilang_tool run
apps/calculator/calculator.vl`. An installable wheel / console CLI is **deferred** to a later
reviewed revision — the current packaging metadata is a draft (missing example data and entry
points), so the wheel is not a supported install path for this release.

## The next language milestone

> A VisiLang computational profile accepts typed new inputs, computes named intermediate values
> through the existing TensorIR reference, and retains explicit field meanings and representation
> mappings.

Start with a small operation subset and immutable values; keep expected outputs as independent
tests. The reviewed manual TensorIR block example is a **starting fixture**, not an already-completed
VisiLang→TVT compiler.

## Honesty boundaries carried into this release

- The mathematical rc1 and Relativity a19 are **separate component version tracks**.
- `layout32-v1` supports **1–8 checked scalar additions** with N+1 frozen snapshots — not general
  runtime dataflow. TensorIR was used **directly**; no VisiLang→TVT compiler was executed.
- TernPipe's two-rail reference is **not** GPU-scheduling or speed evidence; repeated agreement is
  not independent mathematical evidence.
- A general ternary **field** needs ID, mapping version, scope and meaning; a buffer named `field`,
  a `vec3`, TriGraph's three roles or a 3-bit selector do **not** supply that contract.
- TVA operator laws (closure/composition/identity/invertibility) remain **open**; evidence ruling
  is `TVT_PARTIALLY_COMPATIBLE`.
- The research does **not** establish the Hodge conjecture or that a solution is close. Reported
  certificate values are not re-proved here; raw research sources are not redistributed.
- Any published model-assisted result must attribute arithmetic, argument selection and routing to
  the component that performed them. Any retrieval-benefit claim from auxiliary tooling is a
  separate, unestablished trial.

## Provenance & licensing

- Apache-2.0 for owner-authored release code (math reference, Relativity runtime). The sealed rc1
  ZIP is retained unchanged; the Relativity public component is a **derived** revision with its own
  identity (see `packages/relativity-runtime/PROVENANCE_AND_SCRUB.md`), not a relabelling of source.
- DRA source links (S1–S14) are private and must be replaced with public locations before publishing;
  the research payload selection is an owner step.
- Fresh verification runs in the release environment on the exact published tree; historical PASS
  labels are never copied forward as fresh evidence. See `release/RELEASE_MANIFEST.md`.
