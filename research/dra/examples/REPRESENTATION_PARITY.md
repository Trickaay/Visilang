<!-- PRIVATE STAGING — not published. -->

# Worked examples: representation parity, and why source context matters

## One computation in two representations [S12]

Take the directed path `1 → 2 → 3` with edge weights 2 and 3, and the vector `x = (1, −2, 4)`.

```text
B = [[-1, 1, 0],
     [ 0,-1, 1]]            # incidence
W = diag(2, 3)              # edge weights
Bx = (-3, 6)                # edge differences
L  = Bᵀ W B = [[ 2,-2, 0],
               [-2, 5,-3],
               [ 0,-3, 3]]  # weighted Laplacian
E  = (Bx)ᵀ W (Bx) / 2  =  xᵀ L x / 2  =  63
```

The **edge expression** and the **Laplacian expression** give the same energy, 63. A faithful visual
switches between the graph, matrix and typed-operator views while retaining the same node order,
orientation, weights, field references and result.

**What this does and does not show.** It demonstrates **representation parity for this energy
computation** — not an ML improvement, and not that all representations are interchangeable:

- Changing a basis requires changing the associated operators and metric.
- Reversing an incidence convention is **not** automatically a physical phase reversal.
- The Laplacian alone does **not** recover all original directed edge identities or their
  orientation. Parity holds for the scalar energy, not for edge identity.

## Why source context matters

Multiplication by two:

- **mod 5:** `1, 2, 4, 3, 1`
- **mod 15:** `1, 2, 4, 8, 1`

Both cyclic sequences have **order four**, yet they remain **different source systems**. A witness-
preserving representation bundle keeps `(N, a, r)` and the checks supporting its arithmetic,
polynomial, geometric and temporal views. The same observed quantity (here, order four) can arise
from distinct objects; the representation must carry enough to tell them apart. This is a supporting
illustration of source preservation — it is no longer presented as the whole TVA/TVT bridge.

> Note on the preview: the browser demonstration of these examples runs fixed educational
> arithmetic in the page script. It does **not** call a TVT runtime, the Python reference evaluator
> or a certificate verifier.
