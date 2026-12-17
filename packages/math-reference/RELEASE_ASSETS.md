# VisiLang rc1 public release assets

Prepared 9 December 2026. These materials are ready for an owner-selected public
destination. Their preparation does not publish a repository or release.

## Contents

| File | Purpose |
|---|---|
| `VisiLang_Math_Reference_v0_1_0_rc1.zip` | Unchanged, validated reference packet |
| `WINDOWS_VALIDATION_ADDENDUM_v0_1_0_rc1.md` | Public account of the later Windows validation |
| `RELEASE_NOTES_v0_1_0_rc1.md` | Release-page copy |
| `LICENSE` | Apache License, Version 2.0 |
| `NOTICE` | Project attribution |
| `SHA256SUMS.txt` | SHA-256 values for the other six files in this directory |
| `RELEASE_ASSETS.md` | This guide |

The archive's internal root is `visilang-math-reference-v0.1.0-rc1/`. That root
contains the source tree, documentation, examples and tests. The archive has its
own checksum file; the checksum file beside it covers the release assets.

## Suggested publication

1. Populate the chosen repository from the contents of the archive's internal
   root, preserving those source files and its `LICENSE` and `NOTICE`.
2. Use `v0.1.0-rc1` as the release tag and label the hosting release as a prerelease.
3. Use `RELEASE_NOTES_v0_1_0_rc1.md` for the release body. Make the Windows addendum
   available beside the original ZIP; the other files in this directory can be
   attached with `SHA256SUMS.txt` for a complete, verifiable set of release assets.
4. Keep the original ZIP unchanged. Corrections to source files should receive
   a new candidate version and a new archive identity.

The outer release-assets bundle is a convenience transport. The validated
software artifact remains `VisiLang_Math_Reference_v0_1_0_rc1.zip` with SHA-256
`da30166c8c1f37ec7b78ad9dbf694c4c304d192a6c9d459876bec4324d630b84`.

Supplementary documents record later knowledge without rewriting the packaging
snapshot inside the software archive. Only the explicitly listed materials are
included in this public assets set.

Copyright 2026 Richard Cross. Licensed under Apache-2.0; see `LICENSE` and `NOTICE`.
