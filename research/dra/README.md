<!-- PRIVATE STAGING — not published. -->

# Domain Representation Algebra (DRA)

**Typed representations, geometric transport and verifiable transformations.**

Domain Representation Algebra is an open research programme investigating how mathematical
objects and operations can be represented across domains while retaining explicit meaning,
assumptions and evidence. Developed through the **COGA, STGA and TVA** investigations, it brings
together proposed definitions, reproducible computations and clearly stated open questions.
VisiLang provides an executable, bounded example of this approach.

The name describes an **agenda**; it does not retrospectively establish algebraic laws. TVA's
candidate definition explicitly leaves closure, composition, identity and invertibility of its
proposed operators **open** [S1 §11]. The COGA journal corrects earlier geometric claims and
describes a narrower construction inside a fixed Clifford algebra [S2]. Earlier proposals are
retained as **labelled history**, not silently rewritten.

## The central bridge

The architecture this edition presents is:

> **typed ternary field contract → TVT tensor/matrix representation → declared graph/matrix
> operations**, with VisiLang as the intended typed programming language and visual interface.

Temporal state is one field instance; it does not define the meaning of the shared carrier for
every domain. See the [layer roles and field contract](definitions/FIELD_AND_LAYERS.md) and the
[minimum mathematical contract](definitions/MINIMUM_CONTRACT.md).

## Read in this order

1. [`lineage/COGA_STGA_TVA.md`](lineage/COGA_STGA_TVA.md) — where the ideas came from and what was corrected.
2. [`definitions/MINIMUM_CONTRACT.md`](definitions/MINIMUM_CONTRACT.md) — the per-transformation contract.
3. [`definitions/FIELD_AND_LAYERS.md`](definitions/FIELD_AND_LAYERS.md) — the frozen ternary field contract and the TVT/matrix/graph layers.
4. [`examples/REPRESENTATION_PARITY.md`](examples/REPRESENTATION_PARITY.md) — one computation in two representations; and why source context matters.
5. [`CLAIM_TO_SOURCE_INDEX.md`](CLAIM_TO_SOURCE_INDEX.md) — every claim mapped to its source and evidence status.

## Evidence status (current)

The historical evidence ruling retains **`TVT_PARTIALLY_COMPATIBLE`**: the older broad v0.1 schema
omitted the ternary-field binding, and the claimed v0.4/M/A execution chain remains **unverified**
in the governing record. The accepted repair keeps typed field definitions separate and binds them
explicitly from TVT [S11]. This is an implementation/version boundary; it does not erase the
already-specified semantic contract or the intended architecture.
