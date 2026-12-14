<!-- PRIVATE STAGING — not published. -->

# The frozen ternary field contract, and the layer roles

## The field contract

The governing field contract is **`TVA_TERNARY_FIELD_CONTRACT_v0_1`**, frozen 2026-09-17 [S9]. It
defines one carrier, `{-1, 0, +1}`, whose meaning is supplied by a **field-specific, versioned
map**. Each field definition already includes:

- `field_id`, `mapping_version`, `scope`,
- meanings for all three values, and
- provenance.

This semantic design is **existing work**, not a new obligation introduced by the release.

- Temporal, polarity, evidence and Möbius fields are explicit examples. Multiple fields may coexist
  on one object.
- Cross-field computation uses a **declared interaction rule** (input types, operator,
  applicability, invariants, version, evidence); the shared carrier does **not** silently supply
  that operation.
- Further intended uses the owner identifies: geometric/axis transformations and phase/frequency
  states (**resonant, base, dissonant**). Their sign assignment, thresholds and reference
  frequencies are **not invented here** — they are preserved as intended field meanings.
- A separate concrete example [S13]: `tau_K` selects hyperbolic, Euclidean/parabolic or
  spherical/elliptic geometry, while an independent continuous magnitude `rho` supplies
  `K = tau_K · rho`. Curvature regimes and three-axis transformation fields must **not** be
  silently substituted for one another. (S13 is an exploratory precommitment — a definition and
  planned checks, not a result.)

> A storage buffer named `field`, a numeric `vec3`, "TriGraph's three roles", or a 3-bit routing
> selector do **not** by themselves supply this semantic contract.

## The layer roles

| Layer | Existing or intended role |
|---|---|
| TVA / proposed DRA framing | Objects, geometry, admissible transformations, preservation questions |
| Frozen ternary field contract | Field-specific meanings, versions, permitted relationships |
| TVT-Core | Tensor-valued numerical state and tensor/matrix operators representing TVA calculations |
| Matrix and graph representations | Alternate encodings of a declared operator, preserving types, index maps and required structure |
| Computation / ML profiles | Transport, recurrent state, selection, readout — each separately measured |
| VisiLang | Intended programming language and typed IR; rc1 implements a bounded subset |

## The TVT core operator

The TVT core correction returns it to the tensor/matrix representation layer inside TVA [S10]. For
state `X ∈ F^(N×d)` and an operator indexed `(j, α, i, β)`:

```text
Y[j, α] = Σ over i, β of  T[j, α, i, β] · X[i, β]
```

A block `T[j,:,i,:]` is a directed map from the feature space at node `i` to that at node `j`.
Flattening the paired site/feature indices gives a matrix form of the **same** linear operator. A
graph view **must retain the edge maps and metadata** — a picture of connectivity alone does not
carry the whole operator [S12]. Higher cells, history or boundary conditions need additional
structure when the operation depends on them.

Typed ternary fields bind to this numerical state through **explicit references**, not by being
flattened into anonymous tensor entries; ordinary real/complex coefficients remain available. An
encoding that quantizes the whole payload to three levels is a **different proposal** with its own
fidelity contract [S11, S14]. The tensor's index rank is **not** a claim about physical spatial
dimensions.
