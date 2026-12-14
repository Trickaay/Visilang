# Canonical-spelling diagnostic retest: verification

31 October 2026. Experimental package `0.1.0a7`.

## Scope and fixed comparison

The new request helper appends explicit guidance to copy each selected symbol's
exact `safe` catalog spelling, including braces. It copies the host request and
does not change source authority, parser acceptance, validation or execution.
The previous deterministic and live implementations and experiments remain intact.

The separately frozen retest uses the same eight cases as the first live trial.
Original task/context/source/oracle bytes are preserved; guided requests are
stored beside their originals. This is an observed-case diagnostic retest, not
an unseen holdout or a causal/generalization study. The previous results remain
1/2 development and 3/6 final matches, including three correct abstentions and
only one exact program match. They are not overwritten or reclassified.

The new frozen manifest SHA-256 is:

`cea26dcad24993a4353979d2edef3de79a3492c3e664eda49ccfa3d82f23d24a`

It pins 48 input files, guidance, implementation and the old/new runners. Its
baseline reference is the first trial manifest:

`dd1236e688c4d33f91f190195a24828052d93a282a148da5511505e9e116414a`

## Offline results

- **667 tests plus 10 subtests passed** in the combined focused suite: the prior
  628 tests plus 39 new checks (one initial seam, 20 independent guidance checks,
  and 18 runner checks).
- Actual DSPy formatting was compared with all eight retained first-trial HTTP
  request bodies. **Only the appended task guidance differs**; catalog,
  constraints, signature, model and provider settings are identical.
- Independent checks verify owned requests, inert imports, existing 8 KiB task
  bounds, exact signed64 values, source eligibility/drift checks, no evaluation,
  and continued rejection of malformed `alpha_1` without repair. Existing
  Unicode and safe spellings still validate under the unchanged grammar.
- Runner checks verify identical original cases and input bytes, the exact
  48-file inventory, original/guided request consistency, immutable preparation,
  strict pins, no resume, durable attempt journals, operational stop and
  separate semantic scoring. Fake HTTP responses validate machinery only.
- All **175 existing source files** remain byte-identical. Original experiment
  snapshots remain unchanged; **57 feature_vector and 111 Lean seal entries**, **34
  reference hashes** and the original presentation tables verify.

The fixed profile remains eight requests maximum, one per case, no retries,
1,536 output tokens, and a $0.25 allowance with permanent $0.02 reservations.
The unchanged transport's deadlines are phase/read limits and late-return
checks, not forced process interruption. Costs are usage estimates, not invoices.

## Live execution status

**NOT_RUN — awaiting replacement credential configuration.** The previously
supplied Desktop credential file was deleted and no OPENAI_API_KEY is configured.
Preparation and offline verification made no paid requests and consumed no
trial run marker. The frozen inputs are ready for the already requested run.
No live accuracy, improvement or cost result is claimed at this stage.

## Reproduction and custody

See the [guide](VISILANG_CANONICAL_TRIAL.md) and experiment README. Offline checks:

```sh
PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
python -B -m pytest -p no:cacheprovider \
  tests/test_visilang_canonical_guidance.py \
  tests/test_visilang_canonical_independent.py \
  experiments/visilang_canonical_trial/test_canonical_trial_runner.py -q
```

The local `relativity-visilang-canonical-v1-2026-10-31` bundle retains the frozen
trial, wire comparison, source/build/install/review logs, original snapshots and
guarded overlay hashes. Only README.md, MANIFEST.in and package-version metadata
change among existing repository files. Earlier ledgers and evidence remain
historical records. The unrelated legacy full suite, formal proof execution,
GPU/native execution and other-platform qualification are outside this change.
