# DSPy VisiLang proposals: verification record

31 October 2026. Experimental package `0.1.0a5`, deterministic fixtures only.

## Delivered boundary

The new `visilang_proposal` module provides inert, strict host requests and a
dependency-free candidate validator. The separate `dspy_visilang_proposal`
module uses DSPy 3.4.1 with a typed signature and explicitly injected scripted
fixture engine. It records actual calls, hashes, byte counts, nullable token
usage and observed latency. It disables retries, caching, parser repair,
inherited callbacks/history and automatic execution.

The host supplies a pinned registry, source root and selected lexical symbols.
Only the task, reduced lexical catalog and bounded context constraints enter
DSPy. Candidate checking reuses the unchanged frontend, source-file verification
and workbench compiler. Saved proposal output cannot supply registry authority.
`CANDIDATE_VALIDATED` retains `execution=NOT_RUN` and `intent=NOT_ESTABLISHED`.

## Fresh checks

- **545 tests plus 10 subtests passed** in the combined focused suite. This
  includes the prior 462 checks and 83 new proposal/runner checks, including
  50 independent review tests. The suite covers the SDK, existing DSPy selector,
  retrieval pilot integration, TypedIR, exact integer runtime, float64 feature_vector
  adapter, frontend, workbench, source registry and replay.
- **26 deterministic fixture checks passed**, with 23 actual DSPy engine calls.
  Six candidates have separate plan/result oracles: five match and one
  intentionally valid-but-task-wrong candidate does not. That mismatch remains
  visible; passing the fixture control is not a semantic success or model score.
- New proposal tests block socket connections and DNS. They cover malformed
  output, extra authority/scalar fields, context and eligibility escalation,
  selected-symbol limits, source drift, strict integer types, exact signed64
  values, no-op policy, formatting overhead, raw-output caps before parsing,
  no retry, zero-call controls, cancellation, late synchronous returns, caller
  mutation and concurrent DSPy settings isolation.
- All **172 existing source files** remain byte-identical, including frontend,
  registry, replay, integer/float64 contracts, experimental ports and proof.
  Original experiment snapshots remain unchanged and their **57 feature_vector and
  111 Lean seal entries** verify. All **34 reference hashes** and the original
  parser's literal presentation tables still match.

Reproduce from the repository with Python 3.12+, the existing test dependencies,
DSPy 3.4.1 and cryptography 50.0.2:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LITELLM_LOCAL_MODEL_COST_MAP=true \
python -B -m pytest -p no:cacheprovider \
  tests/test_visilang_proposal.py tests/test_visilang_proposal_independent.py \
  experiments/visilang_proposal_preview/test_proposal_runner.py -q
```

The full focused invocation and source/install/build/preservation logs are
retained in the local `relativity-visilang-proposal-v1-2026-10-31` evidence
bundle. Full retrieval integration requires `RELATIVITY_PILOT_ROOT` pointing
to the preserved pilot package. The source distribution includes the runner,
fixtures, example, tests and these documents.

## Limits

`LIVE_PROVIDER=NOT_RUN`. No keys, paid requests, optimizer, training, automatic
corrective calls, live-model quality benchmark or deployment is included.
Scripted fixtures exercise the actual DSPy formatter/parser and application
boundary; they do not measure language understanding or generalization.
Latency varies; provider token usage remains unknown and spend is not applicable.

Injected fixture code is trusted host Python, not a sandbox. Synchronous timeouts
and cancellation detect a late return but cannot forcibly interrupt arbitrary
Python. This stage targets the existing integer VisiLang source profile; it adds
no float64 syntax or new runtime semantics. The existing float64 adapter is
preserved and regression-tested. Formal proof execution, GPU/native execution,
Windows/Linux qualification and the earlier unrelated full legacy suite remain
outside this check; prior legacy failures were not rerun or reclassified.

The change adds new modules and experiment files. Among existing repository
files, only `README.md`, `MANIFEST.in` and package-version metadata change.
Earlier verification ledgers and all supplied source materials remain unchanged.
