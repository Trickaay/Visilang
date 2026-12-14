<!-- PRIVATE STAGING — research edition scaffold. Not published. -->

# VisiLang research edition — Domain Representation Algebra (DRA)

This is the research half of the VisiLang umbrella: the representation research that
motivates the language and names its next integration milestone. It is an **open research
programme under development**, not a finished algebra and not a solved problem.

> **Scope of what is staged here.** These pages are a curated, public-facing *explanation and
> claim index* authored from the owner's planning material. They are **not** the research
> source release. The underlying research artifacts (sources **S1–S14** in
> [`dra/SOURCES.md`](dra/SOURCES.md)) are **private** and are **not redistributed** in this
> tree; their links must be replaced with public source/release locations before publication,
> and the selected original artifacts added by the owner. Where a page states a numerical
> result it is a **reported** source value, not a fresh computation performed here.

## Layout

- [`dra/`](dra/) — the DRA framework: [definitions](dra/definitions/), corrected
  [lineage](dra/lineage/) (COGA → STGA → TVA), worked [examples](dra/examples/), the
  [claim-to-source index](dra/CLAIM_TO_SOURCE_INDEX.md) and the [source register](dra/SOURCES.md).
- [`case-studies/`](case-studies/) — scoped computational notes kept independent of the general
  DRA proposal: [certified-periods](case-studies/certified-periods/) (reported K3-programme
  certificate bounds, with data + figure + plotting script) and
  [hodge-correspondence](case-studies/hodge-correspondence/) (the precise open question).

## What this edition does and does not claim

- It offers inspectable definitions, a corrected historical lineage, reproducible-where-supported
  computational components, and clearly stated open questions.
- It does **not** establish the general Hodge conjecture, or that a solution is close; it does
  **not** assert closure/composition/identity/invertibility of the proposed TVA operators; and a
  shared repository with VisiLang does **not** imply a unified grammar, arithmetic profile or
  backend already exists. See [`../CAPABILITY_STATUS.md`](../CAPABILITY_STATUS.md).
