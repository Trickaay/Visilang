# Windows validation addendum — VisiLang Mathematical Reference 0.1.0-rc1

**Recorded 9 December 2026 · Apache-2.0 · supplemental validation record**

This addendum records maintainer-reported Windows validation of the exact release
candidate below. It accompanies the sealed archive; it does not modify or replace
any file inside that archive.

## Artifact identity

| Field | Value |
|---|---|
| Archive | `VisiLang_Math_Reference_v0_1_0_rc1.zip` |
| Version | `0.1.0-rc1` |
| Internal root | `visilang-math-reference-v0.1.0-rc1/` |
| Archive size | 51,271 bytes |
| Entries | 40 files, one top-level directory |
| Expanded file size | 109,969 bytes |
| Internal checksum verification | 39 of 39 listed files match |

Archive SHA-256:

```text
da30166c8c1f37ec7b78ad9dbf694c4c304d192a6c9d459876bec4324d630b84
```

The archive identity, entry count and 39 internal checksums were also checked
while preparing this addendum. That packaging check is separate from the Windows
execution report.

## Windows environment and results

The Windows validation report records Windows 11 Home 10.0.26200, Python
3.13.15 (MSC v.1944, 64-bit), and optional SymPy 1.14.0. The archive was extracted
into an empty directory. Commands were run from its internal root.

| Check | Command or procedure | Reported result |
|---|---|---|
| Seven-operation quickstart | `python quickstart.py` | Seven operation records; exit 0 |
| Reference selfcheck | `python reference/math_semantics_v01.py --selfcheck` | `REFERENCE_SELFCHECK_PASS`; exit 0 |
| Worked modular-order request | `python reference/math_semantics_v01.py --request queries/order_N15_a2.json` | `VERIFIED_EXACT`, order 4 and minimality certificate; exit 0 |
| Tests with SymPy 1.14.0 | `python -m unittest discover -s tests -p 'test_*.py'` | 33 ran, 33 passed, no skips; exit 0 |
| Tests without SymPy | Same test command, using the Python executable in a separate SymPy-free virtual environment | 33 ran, 31 passed, two optional checks skipped; exit 0 |
| Internal checksums | Verify the entries in `SHA256SUMS.txt` | 39/39 match |

A second fresh extraction on the same Windows setup repeated the selfcheck,
checksum verification and both test configurations with the same results. This
is a repeatability check on that setup, not an independent implementation or a
second operating-system configuration. The two skipped tests require SymPy for
independent algebra comparisons.

## Relationship to the sealed validation record

The archive already contains a Linux validation record in
`verification/RESULTS.json`: Python 3.12.16 and SymPy 1.14.0, 33 passing tests with
SymPy, and 31 passing tests plus two optional skips on the standard-library path.
Its selfcheck, seven-operation quickstart and seven example requests also passed.

The archive was sealed before the Windows work. Consequently its manifest and
embedded validation records still say `native_windows: NOT_RUN`. Those fields
describe the packaging-time snapshot. This dated addendum records the subsequent
Windows result for the same archive hash; the original records remain intact.
Likewise, `RELEASE_CANDIDATE_NOT_PUBLISHED` is the recorded packaging-time status.
An eventual publication is a separate hosting event, not a reason to rewrite the
validated archive.

These results cover the stated environments and tests. Native macOS validation
has not been recorded for this candidate. Python 3.11 is the documented minimum;
the supplied execution records cover Python 3.12.16 and 3.13.15.

## Scope

This is an experimental, bounded mathematical reference with seven operations.
The runtime uses the Python standard library; SymPy is an optional test dependency.
The accompanying glyph mappings are provisional. The validation reports establish
the outcomes of the listed checks, not general correctness beyond their scope.

Copyright 2026 Richard Cross. Licensed under the Apache License, Version 2.0;
see the accompanying `LICENSE` and `NOTICE`.
