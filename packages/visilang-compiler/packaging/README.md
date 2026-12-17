# Packaging proposal — `visilang` console scripts (L2.3)

The L2 CLIs (`visilang_tool.py`, `program_cli.py`) and the L1.5 app sources
(`apps/summariser/*.vl`) are implemented and tested, but **not** yet wired into
packaging, because the inherited `pyproject.toml` is kept **byte-exact** (it is an
imported checkpoint file). This directory is the owner-apply proposal to make the
console scripts installable at integration time.

## What to apply

Merge the tables in [`visilang_scripts.proposed.toml`](visilang_scripts.proposed.toml)
into `base/pyproject.toml`:

1. **`[project.scripts]`** — add two entries (the inherited `relativity-*` entries
   are unchanged):

   ```toml
   visilang = "relativity_kernel_dsl.visilang_tool:main"
   visilang-summarise = "relativity_kernel_dsl.program_cli:main"
   ```

   Names are deliberately unprefixed: the general-purpose VisiLang front-end is
   distinct from the `relativity-*` numerical-DSL tools, and `relativity-visilang`
   is already taken by the workbench CLI. If you prefer namespace consistency,
   `relativity-visilang-lang` / `relativity-visilang-summarise` work equally well —
   only the left-hand names change.

2. **`[tool.setuptools.package-data]`** — extend the existing
   `relativity_kernel_dsl` glob so the `.vl` app sources ship in a built wheel:

   ```toml
   relativity_kernel_dsl = ["kernels/*.rfrk", "apps/summariser/*.vl"]
   ```

   This replaces the existing `relativity_kernel_dsl = ["kernels/*.rfrk"]` line.
   Needed only for a **built wheel**; in an editable/source install the `.vl`
   files already resolve on disk relative to the package.

## Why it is correct

- Both entry-point targets import to a zero-arg `main()` that returns an `int`;
  setuptools `console_scripts` call `sys.exit(main())`, so the return value becomes
  the process exit code (the `0`/`2` discipline is preserved).
- The package-data glob matches exactly `summarise.vl` and `textstats.vl`.
- `tests/test_packaging_proposal_v1.py` parses this proposal and asserts the
  targets import as callables, the glob covers the real `.vl` files, and the names
  don't collide with the inherited `relativity-*` scripts.

## Scope / integrity

Applying this changes `pyproject.toml` bytes — an **owner integration action**,
not done here. `DELIVERY_SHA256.json` does not track `pyproject.toml` content for
these additions, and nothing else in the checkpoint changes. Until applied, run the
CLIs from the source tree:

```
PYTHONPATH=src python -m relativity_kernel_dsl.visilang_tool run <file>
PYTHONPATH=src python -m relativity_kernel_dsl.program_cli <file>
```
