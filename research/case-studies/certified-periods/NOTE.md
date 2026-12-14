<!-- PRIVATE STAGING — not published. -->

# Certified period computations and correspondence questions in a fixed spectral K3 research programme

**Working note · case-study version 0.1 · reported results, not re-proved here**

## Abstract

This note records certified period/energy computations from a fixed spectral-K3 research programme
and states the correspondence questions that remain open. It is a **named computational case study
and open working note**, not a resolution of the Hodge conjecture and not a claim that one is close.
The numbers below are **reported** from the source reports [S4, S6, S7]; they are not re-computed in
this curation, and the raw certificate bundles are not redistributed here.

## What is fixed, used, constructed, or open

| Element | What it is here |
|---|---|
| Surface, curves, markings, maps | The exact objects under discussion (named in the sources; selection pending in the public payload) |
| Established mathematics | Standard results being *used* (exact/interval arithmetic, elliptic-curve periods) |
| Project constructions | The energy/period pipeline, refinements and certificate construction |
| Open / to prove | Cycle-support equations, rational descent, the K3 **correspondence**, transport |

## Reported evidence (claim table)

| ID | Reported result | Source | Trust boundary |
|---|---|---|---|
| Certified energy bounds (v0.23) | 8 finite certificates; 4 refinements for each of 2 auxiliary elliptic curves; numerical proposals checked by exact/interval calculation | S4 | Inherits its analytic assumptions and arithmetic trust boundary |
| Final rounded period-disk radii | E1 `0.00622`, E2 `0.0076` (terminating-decimal outward radii reported with rounded disk centres) | S4 | **Distinct** from the 8 approximate refinement-table radii plotted in the figure — do not interchange in a proof statement |
| C14 replay | Pinned-runtime install + unchanged v16/v17 examples passed | S6 | C13's earlier missing-dependency record is **historical**, not the latest status |
| C15 full periods | Two executions of the v17 pipeline each passed 99 checks; 58 historical enclosure comparisons overlapped; observer preserved numerical output | S7 | **Two runs of one method**, not two independent integrators |
| Hodge-facing construction | Expanded cycle-support equations and rational descent remain constructive tasks in C15 | S4, S7 | The v0.23 energy result does **not** supply the K3 correspondence — see [`../hodge-correspondence/OPEN_QUESTION.md`](../hodge-correspondence/OPEN_QUESTION.md) |

## Figure and data

- [`data/certified_period_radii.json`](data/certified_period_radii.json) — eight approximate radii
  transcribed from the v0.23 report, with the rounding and scope notes carried in the file itself.
- [`figures/certified-period-radii.png`](figures/certified-period-radii.png) /
  [`.svg`](figures/certified-period-radii.svg) — the reported finite certificate bounds.
  Joining points is a **visual guide**, not a fitted or proved asymptotic convergence law.
- Reproduce with [`scripts/render_period_bounds.py`](scripts/render_period_bounds.py); see
  [`REPRODUCE.md`](REPRODUCE.md). The script renders the saved table; it does **not** rerun a
  certificate verifier.

## A narrow contribution another researcher can attempt or falsify

Inspect the concrete construction, check the certificate inputs and what they enclose, and attempt
the missing cycle-support / descent / correspondence steps — or produce a counterexample. The note
invites expert inspection of a concrete construction; it does **not** estimate distance to a
general solution.
