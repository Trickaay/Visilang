# Relativity runtime — provenance

This public component is **derived**, not the original source bytes. It is a curated subset of a
larger private Relativity DSL source, prepared for public release. Its identity is its own; it is
not a relabelling of the source.

## Identities

| Role | Value |
|---|---|
| Public derived revision | `0.1.0a19-public3` |
| Derived tree digest | `cc67953a034c6a4d17cbfd4f4d9e28aa33404ee158ec02b79dc308d2280c0d8b` |
| Content file count | 837 (see `COMPONENT_SHA256SUMS.txt`) |
| Previous derived revision | `0.1.0a18-public2`, tree `4fcf1c1bbb444f69c3388c8613a99f1f77db5f2c9215be74beb999b828cbab02` (761 files), superseded (itself superseded `public1` `67e33c5f929c80a541f3979f7ae8498792f47c73b18dcbba78bee197a6af2788`) |
| Source | the `public2` baseline (`4fcf1c1b…`) **advanced by** the candidate additions tracked in the pipeline checkpoint `visilang-pipeline-lead-2026-12-12-r1r2` (frozen delivery_digest `949b7187819fbd1c0c9033456bb989239eee017fbfd8bd7521c3730ab6f61724`) — via its `CANDIDATE_SHA256SUMS.json` (baseline `4fcf1c1b…`) and `CANDIDATE_PROGRAM_PROFILE_V1_SHA256.json`. Not redistributed; supersedes the earlier `0.1.0a18` archive source `4209c6930fe291f2006b05625e750b7669c6116fc47b243dabde70e8ad3942ca` |

The derived tree digest is the SHA-256 of `COMPONENT_SHA256SUMS.txt`, which lists `path\nsha256\n`
for every **content** file in this package, sorted by path (from `public2`: Python code-point order of the POSIX relative path; the `public1` listing used an unrecorded order), excluding the two provenance-metadata
files that describe the subset rather than belong to it (`COMPONENT_SHA256SUMS.txt` and this file).
This lets anyone re-verify the exact public subset.

## How this subset was prepared

- It is a **curated selection** of the private source: internal development logs, experiment
  harnesses and internal research-intake materials were **excluded** from the public release.
- One internal feature-representation subsystem was **renamed to a neutral public name**; its
  capability (a float64 feature-vector representation and transport for bounded similarity/ranking)
  is preserved.
- **Apache-2.0** (`LICENSE`) and a component `NOTICE` were applied (the private source carried
  none). Cross-platform packaging artifacts were stripped.

## What is not present

- **No trained model weights.** `tests/golden/model-runtime-v1/nonclaims-v1.json` explicitly
  declares `real_gpt2:false`, `pretrained_checkpoint_parity:false`, `native_execution:false`,
  `mlx_execution:false`, `redistribution_clearance:false`, `production:false`. The included
  `ModelRuntime` is a standard-library reference runtime; the largest binaries are ≤12 KiB golden
  test vectors.

## Verification state

- `python -I -m compileall` over `src`/`tests`/`examples`: **PASS** (syntax). The public subset was
  scanned for internal project identifiers and private-research vocabulary before staging. That
  `public1` scan missed a personal filesystem path in legacy-oracle test evidence; see `public2` below.
- GPU / SDL3 / `glslangValidator` native suite: **not runnable** on the preparation host; a fresh
  component verification is to be recorded in the release environment on this exact derived tree,
  not copied forward from any historical label.

## Revision `0.1.0a18-public2` (2026-12-10)

Owner-approved correction of `public1`. No source behaviour changed; every change is in tests,
test evidence or documentation.

**1. Personal path removed from legacy-oracle evidence.** Four ExecutionGraph-v1 tests and two
golden files named a private legacy oracle (`frame_graph.py`, SHA-256 `652110d2…1fb4d`) by an
absolute path on a personal machine. In `public2`:

- the evidence names it by the neutral label `private-legacy-source/desktop_app/frame_graph.py`
  with the same pinned SHA-256 (an identity, not a location);
- `tests/_legacy_oracle.py` (new) locates the live oracle through `RELATIVITY_LEGACY_FRAME_GRAPH`.
  Unset, empty or whitespace-only: the live-oracle tests skip; the frozen-evidence validator still
  runs. Note that `test_native_resolver_evidence_and_bounded_checker_rebuild_twice_…` in
  `test_execution_graph_goldens_v1.py` rebuilds all 15 artifacts in one pass, so without the oracle
  it skips **as a whole** (including the 14 non-legacy re-derivations); in `public1` it failed on
  every host without the hard-coded path. Set to a missing file or to different bytes: the run fails
  loudly rather than skipping. `_legacy_oracle.py` is covered by the tree digest but is not pinned
  by any golden manifest;
- the golden manifests and test constants that hash-pin the edited files were re-bound
  mechanically, to a fixed point. Only hash strings (and the one changed size) were rewritten:

| File | `public1` SHA-256 | `public2` SHA-256 |
|---|---|---|
| `tests/golden/channel-v1/manifest-v1.json` | `65fcc5717925dcca…` | `db0a1c6a843f5921…` |
| `tests/golden/execution-graph-v1/legacy/basic-v1.json` | `945255eaacaf93e5…` | `eda277cbee257bc5…` |
| `tests/golden/execution-graph-v1/manifest-v1.json` | `a46d845473e52c57…` | `303e18da4747aa76…` |
| `tests/golden/model-runtime-v1/manifest-v1.json` | `28ab7cb9b6d20c17…` | `a54c07200e518995…` |
| `tests/golden/model-runtime-v1/protected/identities-v1.json` | `0abbe01fb0a7c02a…` | `529aad4e1b07f454…` |
| `tests/golden/resource-model-v1/manifest-v1.json` | `9a83241ce4575e35…` | `a9f19f990cfc46f6…` |
| `tests/test_channel_v1_goldens_v1.py` | `15224d8c458989d7…` | `fa84063dc454625d…` |
| `tests/test_execution_graph_goldens_v1.py` | `8066aa3d8148093d…` | `a5e9444b654b2d08…` |
| `tests/test_execution_graph_legacy_adapter_v1.py` | `af2a77875c23147f…` | `98c6b2b1a4fe089c…` |
| `tests/test_execution_graph_legacy_diagnostics_v1.py` | `a0430b43bbc7ea42…` | `8929f3232bda6e41…` |
| `tests/test_execution_graph_legacy_differential_v1.py` | `967e6494a0561646…` | `346c2711808f4acb…` |
| `tests/test_model_runtime_goldens_v1.py` | `ff6129eca74636d6…` | `8e38fb06e210daf7…` |
| `tests/test_resource_model_goldens_v1.py` | `9f44c42e335c2864…` | `d7d0d9eeb3232e97…` |

**2. Dangling internal links removed.** `README.md`, `docs/python-integration-preview.md`,
`docs/RUNTIME_ADAPTERS.md` and `docs/VISILANG_FRONTEND.md` linked to excluded material (an internal
integration ADR, a reference-intake note and manifest, and five offline conformance/mutation suite
READMEs); those links now say the material is not part of this public subset. One README phrase
("frozen worklogs") was reworded. Remaining: about ten docs still mention excluded `experiments/…`
paths as plain-text run instructions inside historical verification notes; they are not links and
were left for a later documentation pass.

**2a. Packaging and collection fixes.** `MANIFEST.in` no longer grafts 14 excluded `experiments/…`
directories. `tests/test_lpb_fmm_tracer.py` was **removed**: it imports the excluded `experiments`
package, so under `pytest.ini` (`testpaths = tests`) it caused a collection error that aborts the
whole run. It was not hash-pinned by any golden.

**3. Known pre-existing evidence failures (not caused by the public subset; not re-pinned).**
These protected-source hashes already mismatch in the original source archive `4209c693…`; the
public files are byte-identical to it. Re-pinning them would relabel evidence, so they are
recorded instead, for the release-environment run:

- `tests/golden/layout-ir-v1` (manifest + `protected/identities-v1.json`): `ast_nodes.py`,
  `codegen_glsl.py`, `lexer.py`, `parser.py`;
- `tests/golden/poc0/manifest-v1.json`: `ast_nodes.py`, `lexer.py`, `parser.py`,
  `codegen_glsl.py`, `compiler.py`, `gpu_bvh_pipeline.py`, `kernels/bvh_pipeline.rfrk`,
  `tests/test_kernel_dsl.py`;
- `tests/golden/native-msl-v1/manifest-v1.json`: `compiler.py`.

**4. Known failures caused by the public-subset exclusion (left unmodified).**
`tests/test_{compact,reduce,scan}_core_gate_v1.py` validate internal gate records under the
excluded `docs/worklog/`. The source module `src/relativity_kernel_dsl/native_msl_evidence_v1.py`
lists one such record as a protected path, and `tests/golden/native-msl-v1/manifest-v1.json` pins it
(entry `docs/worklog/gates/S4-PRIMITIVES-HEADLESS-CONTRACT-001_GATE.md`, missing). These test files are themselves hash-pinned by six other golden manifests, so they were not
edited; they are expected to fail in the public subset until an owner decision either ships
redacted gate records or removes the gates with a further revision.

**Verification of `public2`** is recorded in the release environment, not here. On the
preparation host: no new pin failures relative to `public1` (all `{path, sha256, size}` golden
entries re-checked); `compileall` syntax check; leakage re-scan (see `release/RELEASE_MANIFEST.md`).

## Revision `0.1.0a19-public3` (2026-12-17, owner-approved)

Owner-approved refresh of the public subset from the **current canonical compiler lineage**.
The `public1`/`public2` subsets were cut from the older `0.1.0a18` archive (`4209c693…`); this
revision is derived instead from the reviewed pipeline checkpoint
`visilang-pipeline-lead-2026-12-12-r1r2` (delivery_digest `949b7187…`), which carries every
`public2` scrub operation already (Apache-2.0 + `NOTICE` present, `feature_vector_transport.py`
public rename in place, `test_lpb_fmm_tracer.py` removed, no `experiments/` dir, no
`docs/worklog`, legacy-oracle named by the neutral `private-legacy-source/...` label). Precisely,
the source bytes are the `public2` baseline (`4fcf1c1b…`) advanced by the candidate additions made
in that checkpoint's working area **after** its frozen `949b7187…` delivery, as recorded in its two
candidate manifests; this subset's own identity is its regenerated `COMPONENT_SHA256SUMS.txt`
(`cc67953a…`), which is self-verifying regardless of the source. The source is not redistributed.

**Net content change: 761 → 837 files (+76).** Two tracks were folded in:

1. **Kernel-DSL additions** (sampler2D and storage-image2D work): selectable sampler `wrap` and
   `filter` modes, the sampler descriptor table, 2-D storage-image codegen/dispatch/execution, the
   `_planetary_math_v1.py` finite-binary32 intrinsic profile and `resource_set_layout_v1.py`, plus
   three **versioned, self-reproducing example fixtures** under `tests/fixtures/`
   (`dependency-example-v1.json`, `typed-check-example-v1.json`, `rc1-language-check-example-v1.json`)
   and their regenerating tests. These match the kernel candidate manifest exactly.
2. **The standalone VisiLang general-purpose language** (`program.py` + `program_{lexer,parser,ast,
   types,interp,stdlib,modules,io,cli,errors}.py`, the `visilang_tool.py` build/run tool, example
   `.vl` apps under `apps/` and `src/.../apps/summariser/`, a `packaging/` console-scripts proposal)
   with its **28 `test_program_*` suites** and the app tests. This is a bounded interpreter +
   static-type layer + small stdlib written over the same package; it ships as source + tests.

**Excluded from the public subset (internal accounting / candidate-process artifacts, not
deliverables):** `CANDIDATE_SHA256SUMS.json`, `BASELINE_COMPONENT_SHA256SUMS.txt`,
`CANDIDATE_PROGRAM_PROFILE_V1_SHA256.json`, `PLANETARY-CANDIDATE.md`, and the un-wired orphan
`src/relativity_kernel_dsl/_ir_load_v1.py` (imported by nothing). The three showcase `media/*.gif`
files are preserved unchanged from `public2` (they are excluded from the dev checkpoint but are
part of the published component).

**Known failures: unchanged policy.** The pre-existing protected-hash drift inherited from the
source and the core-gate tests that need the excluded `docs/worklog/` gate records (§3–4 above) are
carried forward **as documented known failures** — no gates removed, no redacted records added, no
hashes re-pinned. They are to be recorded fresh in the release environment.

**Known failures newly surfaced in `a19-public3` (refresh-introduced, documented).** Folding the
sampler2D / storage-image2D kernel work into this subset modified six reviewed IR source files in
`src/relativity_kernel_dsl/` — `_ir_codegen_glsl.py`, `_ir_dump.py`, `_ir_lowering.py`,
`_ir_model.py`, `_ir_validation.py` and `typed_ir_interpreter_v1.py`. Those files are hash-pinned by
the reviewed-evidence manifests of five golden suites, so their `test_manifest_is*` /
`test_reviewed_files_exist` assertions now **fail** where they **passed on `public2`**:

| Golden suite (under `tests/`) | Pinned assertion (approx. line) |
| --- | ---: |
| `test_execution_graph_goldens_v1.py` | 423 |
| `test_execution_scope_contract_goldens_v1.py` | 347 |
| `test_scratch_contract_goldens_v1.py` | 327 |
| `test_segmented_reduce_goldens_v1.py` | 367 |
| `test_synchronization_contract_goldens_v1.py` | 411 |

These failures invalidate the **reviewed identity** of the six inputs; they do **not** by themselves
establish a wrong computation. Per owner decision they ship **as documented known exceptions** with
claims narrowed accordingly: the reviewed-evidence pins for these six files are **stale against the
`a19` source** and are deliberately **not re-pinned here**. The proper resolution — reviewing the
six diffs, reproducing the relevant evidence in the release environment, and approving replacement
digests as a **new derived revision + rebuilt checksums + re-review** — is deferred to the release
environment. No blanket hash replacement is performed.

**Checks on this host (not release evidence):** all **837/837** files hash-verified against the
source candidate manifests during materialization; the new derived tree digest
`cc67953a034c6a4d17cbfd4f4d9e28aa33404ee158ec02b79dc308d2280c0d8b` reproduces from the regenerated
`COMPONENT_SHA256SUMS.txt`; `python -I -m compileall` over `src`/`tests`: **PASS**; personal-term
leakage scan on the final tree: **clean** (no personal email, filesystem paths, keys or tokens).
The GPU / SDL3 / `glslangValidator` native suite and the full `pytest` run are **not** runnable on
the Windows staging host and must be recorded fresh in the release environment on this exact tree.
`public2` is preserved as a private snapshot for audit.
