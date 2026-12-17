# VisiLang Mathematical Reference v0.1.0-rc1

**Experimental release candidate · Apache-2.0**

VisiLang explores a simple idea: a mathematical operation can have a stable typed
identity, a readable textual label and a visual representation of the same
meaning. This first reference packet opens a small, executable subset for people
to test, inspect and improve together.

## What you can try

The packet provides seven bounded operations: integer factorisation, modular
order discovery, modular order verification, factorisation of a checked order,
symbolic cyclotomic decomposition, formal roots of unity, and a temporal cycle
description for a specified modular orbit.

It includes:

- A Python standard-library evaluator and a canonical JSON request writer.
- Public-subset semantics, typed outputs and worked examples.
- Seven symbol-registry entries with textual labels and provisional glyphs.
- An offline glyph gallery and documented mappings.
- Thirty-three tests, including two optional SymPy comparisons.
- Licence, provenance, change notes and internal checksums.

After extracting `VisiLang_Math_Reference_v0_1_0_rc1.zip`, open a terminal inside
`visilang-math-reference-v0.1.0-rc1/` and run:

```sh
python quickstart.py
python reference/math_semantics_v01.py --selfcheck
python reference/math_semantics_v01.py --request queries/order_N15_a2.json
```

The documented minimum is Python 3.11. The runtime needs no third-party packages.
Open `glyph_gallery.html` locally to inspect the visual mappings.

## Validation available for these exact bytes

| Environment | With SymPy 1.14.0 | Standard-library path |
|---|---|---|
| Linux, Python 3.12.16 — embedded validation record | 33 passed | 31 passed; two optional skips |
| Windows 11 Home 10.0.26200, Python 3.13.15 — subsequent maintainer report | 33 passed | 31 passed; two optional skips |

Windows selfcheck, checksums and both test configurations reproduced after a
second clean extraction on the same setup. See the accompanying
`WINDOWS_VALIDATION_ADDENDUM_v0_1_0_rc1.md` for commands, provenance of the report
and the distinction between repeatability and independent validation.

Archive SHA-256:

```text
da30166c8c1f37ec7b78ad9dbf694c4c304d192a6c9d459876bec4324d630b84
```

The ZIP is unchanged from the validated candidate. Its embedded Windows
`NOT_RUN` and `RELEASE_CANDIDATE_NOT_PUBLISHED` fields are packaging-time records;
the addendum records the later Windows result. No native macOS result has been
recorded for this candidate.

## The scope of this first packet

Polynomial descriptions are symbolic, roots of unity are formal, and the glyph
codec performs exact registry-template lookup. This packet is a bounded Python
reference; a general mathematical parser and full visual-language compiler are
future work. Glyph designs remain open to improvement while the versioned symbol
identities preserve an explicit connection to meaning.

For canonical requests, the public reference evaluates the declared operation
directly. There is no model dependency in this packet. The published checks make
no claim about learned reasoning or improved model performance.

## Help improve the next version

Useful first contributions include a small independent mathematical check, a
minimal failing request, a clearer worked example, a platform report, or a glyph
proposal that resolves a specific ambiguity. The packet's `CONTRIBUTING.md`
describes how to report and propose changes.

For a defect report, include the package version and hash, Python version,
smallest reproducing request, expected outcome and actual outcome. For a glyph
proposal, identify the stable symbol, explain the mapping and show what becomes
clearer. Changes to semantics should be explicit, versioned and accompanied by
examples and checks.

Code and included documentation are licensed under Apache-2.0. Optional SymPy is
installed separately under its own licence.
