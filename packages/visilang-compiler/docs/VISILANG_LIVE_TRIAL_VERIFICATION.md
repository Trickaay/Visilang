# Bounded live proposal trial: verification and observed results

31 October 2026. Experimental package `0.1.0a6`.

## Frozen live pass

The OpenAI trial ran from 05:44:03 to 05:44:15 UTC using the pinned
`gpt-4.1-mini-2025-04-14` snapshot. All eight requests returned that model, with
no retries, corrective calls, prompt tuning or operational failure. All cases,
source files, scoring oracles, settings and implementation hashes were frozen
before the first request. The retained manifest SHA-256 is:

`dd1236e688c4d33f91f190195a24828052d93a282a148da5511505e9e116414a`

| Split | Planned/run | Semantic matches | Rejected candidates | Correct abstentions | Exact program matches |
|---|---:|---:|---:|---:|---:|
| Development | 2/2 | 1/2 | 1 | 1/1 | 0/1 |
| Final | 6/6 | 3/6 | 3 | 2/2 | 1/4 |

The four rejected candidates used `alpha_1` and/or `beta_2`, which are outside
the unchanged strict declaration grammar. The provided catalog carried valid
safe forms, but the model substituted unsupported spellings. The compiler
returned `SURFACE_SYNTAX`; the runner did not normalize, repair or retry them.
The accepted valid-zero case used `alpha₁` and reproduced total 0, count 1,
valid true. The unsupported-task, ineligible-source and absent-source cases
correctly abstained.

This is **one of five program requests matched**, plus **three of three
abstentions matched**, on a tiny synthetic set. Candidate-boundary controls
worked on these observations, but semantic reliability is not established.
The final 3/6 result includes abstentions; it must not be presented as three
successful compiled programs. No claim of generalization, model superiority,
retrieval improvement or production qualification follows.

Observed usage: **4,260 input tokens and 980 output tokens**, yielding an
estimated **$0.003272** at the frozen standard token rates. The eight permanent
reservations total **$0.16**, within the **$0.25** allowance. Usage-derived cost
is not an invoice or provider-side account cap. There were no unknown-cost
outcomes in this pass.

Only newly authored synthetic tasks and reduced lexical catalogs went to the
provider. The explicitly supplied credential was read privately, not printed or
copied into the repository or artifacts; the completed trial passed a literal
credential artifact scan. The original credential file was left untouched.

## Implementation and offline checks

**628 tests plus 10 subtests passed** in the combined focused regression suite:
the prior 545 checks and 83 new live-boundary/runner checks. Those new checks
include **52 independent review checks**. They block network/DNS and use real
DSPy formatting/parsing with fake HTTP responses; they are separate from the
eight live observations above.

The tests cover actual HTTP serialization, fixed endpoint/model, no redirects
or retries, cumulative call/spend limits, usage validation, error bodies,
streamed-response byte caps, missing credentials, durable pre-call journals,
single-use runs, interruption and uncertain outcomes, frozen-input drift,
separate scoring, and preservation of exact signed64 inputs. They also cover
no implicit evaluation, inherited callback/history isolation, concurrency, and
credential reflection in raw and nested JSON.

Independent review demonstrated credential leakage through journal errors and
encoded response text. Both were fixed before freezing or sending the trial.
The failing logs and passing regressions are retained. An initial parent HTTP
test-double failure was traced to an already-consumed response stream; the mock
was corrected to use a raw stream. No live result or oracle was edited to improve
scores, and no production implementation changed after the freeze.

All **174 pre-existing source files** remain byte-identical, including the
deterministic proposer, frontend, registry, replay, exact integer and float64
runtime contracts and experimental ports. Original snapshots remain unchanged:
**57 feature_vector and 111 Lean seal entries** verify. All **34 supplied-reference
hashes** and original parser presentation tables match. Among existing repository
files, only README.md, MANIFEST.in and package-version metadata change.

## Reproduction and evidence

See the [trial guide](VISILANG_LIVE_TRIAL.md) and experiment README for offline
preparation and a deliberate new live run. Do not rerun or resume the completed
frozen trial: its attempt journals and observations are permanent.

```sh
PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
python -B -m pytest -p no:cacheprovider \
  tests/test_visilang_live.py tests/test_visilang_live_independent.py \
  experiments/visilang_live_trial/test_live_trial_runner.py -q
```

The local `relativity-visilang-live-v1-2026-10-31` evidence bundle contains the
frozen manifest, original synthetic inputs/oracles, permanent attempt journals,
per-case outputs and complete report; source/build/install/review logs; guarded
overlay before/after hashes; distributions; and final integrity receipt.

The next research change would be an explicit canonical-spelling instruction
and a separately frozen follow-up trial. That change was **not applied** to this
pass. The strict parser and runtime contracts must remain the authority. Timeout
checks reject late returns but do not forcibly interrupt blocking Python/HTTP
code. Formal proof execution, GPU/native execution, other host platforms and
the earlier unrelated legacy full suite remain outside this verification.
