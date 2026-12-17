# Required explanation and polarity: verification and live observations

31 October 2026. Experimental package `0.1.0a8`.

## Separately frozen live result

The new pass completed eight OpenAI requests from 23:45:17 to 23:45:28 UTC with
`gpt-4.1-mini-2025-04-14`. There were no retries, corrective calls, prompt changes
between splits or operational failures. All cases, oracles, guidance and code
were frozen before the first call. Retained manifest SHA-256:

`f12a6aa5c602c9fe49d8658dbdbbde4dbdced07e9a5ceca2caaa62e10f9deafc`

| Measure | Initial live | Canonical spelling | Explanation and polarity |
|---|---:|---:|---:|
| Development semantic matches | 1/2 | 1/2 | 2/2 |
| Final semantic matches | 3/6 | 3/6 | 6/6 |
| Exact program matches | 1/5 | 1/5 | 5/5 |
| Correct abstentions | 3/3 | 3/3 | 3/3 |
| Rejected candidates | 4 | 3 | 0 |
| Accepted but task-wrong programs | 0 | 1 | 0 |

All eight responses contained exactly the four required outer fields, including
`explanation`. The five programs matched the exact plan and arithmetic oracles:
aligned total 11/count 2; opposed total 23/count 2; repeated signed64 maximum
total 18446744073709551614/count 2; valid zero total 0/count 1/valid true; unknown
total 0/count 0/valid false. The other three cases correctly abstained. Spelling
and polarity matched the unchanged grammar and task requirements.

This is an observed improvement on **the same previously observed eight cases**.
Neither split is an unseen holdout. Both explanation and polarity guidance were
added together; a single repeat cannot isolate causal effects or establish
generalization, model superiority or production reliability. Earlier failures
remain recorded unchanged. Nothing was repaired, relabelled or retried to obtain
this result.

Usage was **7,420 input and 994 output tokens**, for estimated standard-rate
token cost **$0.0045584**. Eight permanent reservations total **$0.16**, within
the **$0.25** allowance. This is a usage estimate, not an invoice or account-level
cap. The explicitly supplied key was read privately and was not printed or
copied into repository/evidence files. The trial passed a credential artifact
scan; the original key file remains untouched.

## Offline verification

**718 tests plus 10 subtests passed** in the combined focused suite: 667 prior
checks plus 51 new checks (one public seam, 28 independent guidance checks and
22 runner checks). New tests block network/DNS and patch only the provider
boundary while exercising real DSPy formatting/parsing.

The checks demonstrate owned/inert requests, unchanged size bounds and catalog/
context constraints, explicit polarity mapping, exact signed64 values, source
authority and drift checks, strict rejection of missing explanations, and no
automatic repair. A deliberately wrong `?` for a valid-zero task still compiles
as a candidate but fails the separate semantic score. Guidance does not turn
validation into intent correctness or permit implicit evaluation.

The runner freezes an exact 56-file inventory and 16 implementation pins. It
checks original, canonical-only and combined request transformations, preserves
the cases/oracles, retains the previous manifest references, and enforces the
existing limits, journals, single-use run and operational stop. Real formatted
requests were compared with the canonical run: only the appended response
guidance differs. Scripted passing wire fixtures remain separate from live scores.

All **176 pre-existing source files** remain byte-identical, including earlier
guidance, parser, source registry, DSPy transport and exact integer/float64
contracts. Original experiment snapshots and **57 feature_vector/111 Lean seal entries**,
all **34 reference hashes**, and earlier result bundles remain unchanged.

## Reproduce and interpret

See the [guide](VISILANG_RESPONSE_TRIAL.md). Offline checks:

```sh
PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
python -B -m pytest -p no:cacheprovider \
  tests/test_visilang_response_guidance.py tests/test_visilang_response_independent.py \
  experiments/visilang_response_trial/test_response_trial_runner.py -q
```

The local `relativity-visilang-response-v1-2026-10-31` evidence bundle holds
frozen inputs, permanent journals, raw non-credential request/response bodies,
per-case results, usage, case comparisons, source/build/install/review logs and
guarded overlay hashes. `COMPLETED` is an execution status; independent oracle
scores supply the semantic comparison. The model itself has no source authority.

The proposal API never evaluates. The runner explicitly uses the unchanged
exact evaluator only for its known-answer comparison; proposal results retain
`execution=NOT_RUN` and `intent=NOT_ESTABLISHED`. No optimizer, training, tool
execution, release or deployment is included. Timeout checks remain phase/read
limits and late-return rejection, not forced interruption. Formal proof execution,
GPU/native execution, other host platforms and unrelated legacy-suite failures
were not rerun or reclassified.
