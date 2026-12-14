<!-- PRIVATE STAGING — not published. -->

# The minimum mathematical contract

For each supported representation or transformation, DRA asks the author to state eight things.
This is the unit of honesty in the programme: a representation is only as trustworthy as the
contract it declares.

| Item | Question it answers |
|---|---|
| Domain and carrier | What objects and values are admissible? |
| Representation | What encoding or coordinates describe them? |
| Operation | Which typed map is being applied? |
| Preconditions | When is that map defined? |
| Equivalence or observation | What must remain the same for the intended task? |
| Composition | Which maps can be composed, and what laws hold? |
| Loss and inverse | What information is discarded; what can be reconstructed? |
| Witness and evidence | What checks support the result and its source binding? |

## Operation-preservation square

For a suitable pair of representations, an operation-preservation claim may take the form:

```text
rho_B( F(x) ) = G( rho_A(x) )
```

This is a **proposed way to state a contract**, not a claim that all current mappings satisfy it.

- Approximate maps need a declared norm, tolerance and justification.
- Lossy maps need a specified query or equivalence relation.
- Ordinary function-composition laws are **established mathematics**, identified as such — not
  presented as a new theorem of DRA.

## What the name does not buy

"Algebra" here names an agenda, not proven algebraic laws. The proposed TVA operators' closure,
composition, identity and invertibility are **open proof obligations** [S1 §11], listed in the
[claim-to-source index](../CLAIM_TO_SOURCE_INDEX.md).
