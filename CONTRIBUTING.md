<!-- PRIVATE STAGING — not published. -->

# Contributing to VisiLang

VisiLang is an open language project with an executable mathematical reference, bounded
Python-hosted computational workflows, and a representation-research edition. Contributions that
**sharpen claims, add tests, or attempt the open questions** are especially welcome. The source
release is useful before the proposed language adapter is finished — you do not need to complete the
whole language, hardware or ML programme to contribute.

## Where things live

| You want to… | Go to |
|---|---|
| Run the bounded math reference | [`packages/math-reference/`](packages/math-reference/) (sealed `0.1.0-rc1`) |
| Try / extend computational examples | [`packages/relativity-runtime/`](packages/relativity-runtime/) |
| Read or challenge the research | [`research/`](research/) (DRA + case studies) |
| Run the walkthroughs | `python examples/run_walkthroughs.py` |

## The headline contribution target — the next language milestone

> **A VisiLang computational profile accepts typed new inputs, computes named intermediate values
> through the existing TensorIR reference, and retains explicit field meanings and representation
> mappings.**

How to approach it:

1. **Start small and immutable.** A small operation subset and fixed values. Keep expected outputs
   as **independent tests/assertions**, not as mandatory programme inputs.
2. **Then add the graph/block-tensor adapter** with an explicit node/feature index map and a numeric
   profile. `TensorIR MATMUL` is the proposed first target for the TVT block contraction.
3. **Concise text and glyph forms** can reuse the existing parser/AST/template work once the
   programme contract is stable.

The reviewed manual TensorIR block example is a **starting fixture**, not an already-completed
VisiLang→TVT compiler. See [`CAPABILITY_STATUS.md`](CAPABILITY_STATUS.md) for what is and is not
claimed.

## Smaller first contributions

- **Math reference:** glyph feedback, additional bounded-operation test cases, documentation fixes.
- **Relativity runtime:** new pipeline/contract examples, docs, portability notes. (The GPU/SDL3
  `.rfrk` and pygame demos need the native toolchain; the stdlib pipeline demos do not.)
- **Research:** **defect reports, mathematical counterexamples**, independent re-computation of a
  reported certificate, or a sharper statement of a claim. The open Hodge-correspondence steps are
  in [`research/case-studies/hodge-correspondence/OPEN_QUESTION.md`](research/case-studies/hodge-correspondence/OPEN_QUESTION.md).

## Claim discipline (please keep this)

- A published model-assisted result must **attribute arithmetic, argument selection and routing** to
  the component that performed them.
- A general ternary **field** needs ID, mapping version, scope and meaning — a buffer named `field`,
  a `vec3`, "three roles" or a 3-bit selector does not supply that contract.
- Reported research values are **not re-proved** by inclusion; cite the source version. A DOI
  identifies an artifact, it does not validate its mathematical claims.
- Separate component version tracks (math `rc1` vs Relativity `a18`) stay separate.

## Licensing

Owner-authored release code is **Apache-2.0**; imported components keep their own notices. The
contributor agreement / sign-off mechanism (e.g. DCO) is an owner decision and will be stated here
before the repository opens for external contributions.
