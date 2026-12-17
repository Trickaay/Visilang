<!-- PRIVATE STAGING — component/source manifest for the unified release. Not published. -->

# Release manifest (staging)

Unified VisiLang first release · staging prepared 2026-12-09 · **nothing published**.

> **Repository split (2026-12-17).** This repository is now the **VisiLang language** only
> (`packages/math-reference/` + `packages/visilang-compiler/` + `examples/`). The Domain
> Representation Algebra moved to `Trickaay/Domain-Representation-Algebra`, the Relativity showcase to
> `Trickaay/relativity` (keeping its own history), and the portal site to a dedicated Cross Dynamics
> Pages repo. Entries below that mention `research/`, `docs/`, or an "umbrella" scope are the
> **historical** record of how the public VisiLang compiler subset was derived; those research and
> showcase identities now live in their own repositories.

## Component identities (exact, preserved)

| Component | Source artifact | Version | SHA-256 |
|---|---|---|---|
| Mathematical reference | `VisiLang_Math_Reference_v0_1_0_rc1.zip` | 0.1.0-rc1 | `da30166c8c1f37ec7b78ad9dbf694c4c304d192a6c9d459876bec4324d630b84` |
| VisiLang compiler (private source) | `Relativity_0_1_0a18_Source.zip` (orig `relativity_v2-main(5).zip`) | 0.1.0a18 | `4209c6930fe291f2006b05625e750b7669c6116fc47b243dabde70e8ad3942ca` |
| VisiLang compiler (public derived) | `packages/visilang-compiler/` (scrubbed subset, 837 files) | 0.1.0a19-public3 | tree digest `cc67953a034c6a4d17cbfd4f4d9e28aa33404ee158ec02b79dc308d2280c0d8b` (supersedes public2 `4fcf1c1bbb444f69c3388c8613a99f1f77db5f2c9215be74beb999b828cbab02`; source checkpoint `949b7187819fbd1c0c9033456bb989239eee017fbfd8bd7521c3730ab6f61724`) |
| DRA research planning | `DRA_Release_Planning_Packet_2026-12-09.zip` | planning-0.2 | `eaf1d2f2a3d413676a0963055da3fe17f4ac936701870c6515a29197b7b66ca9` |
| Capability ledger | `Liquid_Metal_Language_Capability_Research_Ledger_v0_2.pdf` | 0.2 | `cee0aa4435bf856055bd4f98c66f4ee56e5868afd6d5d16ce92e394ad1c2a41d` |
| Computational-language review | `VisiLang_Computational_Language_Review_Packet_2026-12-09.zip` | review-0.1 | `a270511df69d203268284c209e514570656fbfd19b229f2efa501fcda9264540` |
| Source bundle (private) | `VisiLang_Unified_Release_Handoff_2026-12-09.zip` | v1 | `8776bed5773bf70ee50cc33b390c1c30dedd0f78c99c3cfc49f332f570b253ad` |

## Provenance & licence

- Apache-2.0 for owner-authored release code (incl. VisiLang compiler, per owner 2026-12-09).
- The sealed `rc1` ZIP is retained unchanged as a versioned asset; its identity never moves.
- Relativity's original Python package name (`relativity_kernel_dsl`) is preserved.
- The public Relativity component is a **derived** subset (current rev `0.1.0a19-public3`), not relabelled
  source: see `packages/visilang-compiler/PROVENANCE_AND_SCRUB.md` for the source→derived chain and
  the exact scrub operations. Its tree digest is its own identity.
- Imported third-party notices preserved where present.

## Verification notes (this session, Windows)

- Bundle + all 8 inner checksums verified; rc1 and DRA byte-identical to prior validated copies.
- rc1: validated Linux (embedded) + Windows addendum (selfcheck PASS; 33/33 SymPy; 31+2 stdlib; 39/39 sums).
- Relativity: macOS artifacts stripped; **public subset finalised** (owner decision 2026-12-10,
  keep the reference ModelRuntime and remove internal project identifiers). Scrubbed 759→staged 761
  (internal worklogs, experiment harnesses and research-intake docs removed; one internal subsystem
  renamed to `feature_vector`; two internal references reworded; Apache-2.0 applied). Post-scrub
  leakage re-scan reported clean — **superseded 2026-12-10**: a later scan found a personal path in
  legacy-oracle tests, fixed in derived rev `0.1.0a18-public2` (see the public2 section below); `compileall` **PASS**; no trained weights present.
- GPU/native suite **not runnable** on this Windows host; stdlib review smoke + template demo are the
  only re-runnable checks here. **No fresh Relativity PASS recorded yet** — to be run in the release
  environment on the final derived tree (`4fcf1c1b…`).
- Research curated into `research/dra/` (definitions, corrected COGA→STGA→TVA lineage, worked
  examples, `CLAIM_TO_SOURCE_INDEX.md`, `SOURCES.md`) and `research/case-studies/` (certified-period
  K3 note + claim table + data/figure/script; precise open Hodge question). **S1–S14 source links are
  private and not redistributed** — replace with public locations and add the selected payload before
  publishing. Reported values are not re-proved here.
- Walkthroughs wired at `examples/run_walkthroughs.py`. This host: **route 1 PASS** (rc1 quickstart,
  7 ops), **route 2 PASS** (4/4 stdlib pipeline demos), **route 3 SKIP** (period data validates;
  Matplotlib absent, figure not re-rendered). SKIP = unsupported host, not a defect.
- Public site built at `docs/index.html` (reviewed DRA research page, self-contained, no private
  vocabulary). **Rendered-browser check PASS** (in-app pane, 2026-12-10) — the check the review packet
  left `NOT_RUN`: hero renders; graph/matrix **toggle works live** with energy 63 in both views
  (`Bx=(-3,6)`; `½xᵀLx=½(6+48+72)=63`); embedded certificate figure renders (E1 0.006220 / E2 0.007600).
  Pre-publish: replace repo/DOI/source-link placeholders; S1–S14 stay private until public locations exist.

## Revision `0.1.0a18-public2` (2026-12-10, owner-approved)

- **Why:** a staging-host readiness check found a personal filesystem path (and private repository
  name) in 4 legacy-oracle tests and 2 golden files, contradicting the `public1` "re-scan clean" note.
- **What changed:** neutral oracle label + pinned SHA-256 in evidence; new `tests/_legacy_oracle.py`
  (env-var lookup; unset skips, misconfigured fails); hash pins re-bound mechanically to a fixed point
  (13 files); dangling links to excluded material neutralised (4 docs); `MANIFEST.in` no longer grafts
  excluded `experiments/` dirs; `tests/test_lpb_fmm_tracer.py` removed (it imported the excluded
  `experiments` package and would abort pytest collection). Full detail in `PROVENANCE_AND_SCRUB.md`.
- **Release docs:** internal vocabulary reworded here and in `CAPABILITY_STATUS.md`; the internal rc1
  readiness checklist was removed from `packages/math-reference/` (original preserved privately; it is
  not one of the rc1 public assets and is not covered by `SHA256SUMS.txt`).
- **Checks on this host (not release evidence):** derived tree digest `4fcf1c1bbb444f69…` (761 files)
  reproduces from `COMPONENT_SHA256SUMS.txt`; every golden `{path, sha256, size}` pin re-checked — no new
  failures relative to `public1`; fresh leakage scan: no personal paths or internal names; rc1 ZIP
  still `da30166c…`. pytest is absent here, so the suite itself was **not run**.
- **Known failures (documented, not re-pinned):** pre-existing protected-hash drift inherited from
  source `4209c693…`; three core-gate tests (and one native-msl pin) that need excluded internal
  records. Without `RELATIVITY_LEGACY_FRAME_GRAPH` the live-oracle tests skip, including the whole
  ExecutionGraph rebuild test. Owner decision.
- `public1` is preserved as a private snapshot for audit.

## Revision `0.1.0a19-public3` (2026-12-17, owner-approved)

- **Why:** refresh the public Relativity subset from the current canonical compiler lineage. The
  source moves from the `0.1.0a18` archive (`4209c693…`) to the reviewed pipeline checkpoint
  `visilang-pipeline-lead-2026-12-12-r1r2` (delivery_digest `949b7187…`), which already carries the
  `public2` scrub.
- **What changed:** 761 → **837** content files. Folds in (1) the sampler2D (`wrap`/`filter`) and
  storage-image2D kernel work, the `_planetary_math_v1` intrinsic profile, and three versioned
  self-reproducing example fixtures; and (2) the **standalone VisiLang general-purpose language**
  (`program_*` interpreter + static type layer + stdlib + `visilang_tool` + example apps) with 28
  `test_program_*` suites. Internal accounting/candidate-process files and one un-wired orphan were
  excluded; the three showcase `media/*.gif` are preserved from `public2`. Full detail in
  `packages/visilang-compiler/PROVENANCE_AND_SCRUB.md`.
- **Checks on this host (not release evidence):** 837/837 files hash-verified against the source
  candidate manifests; new tree digest `cc67953a…` reproduces from `COMPONENT_SHA256SUMS.txt`;
  `compileall` **PASS**; leakage scan **clean**. The GPU/native suite and full `pytest` run remain
  release-environment owner steps.
- **Known failures: unchanged policy** — carried forward as documented (no gate changes).
- `public2` is preserved as a private snapshot for audit.

## Status

`PRIVATE_STAGING_NOT_PUBLISHED`. Repo creation, tagging (`v0.1.0-rc1` prerelease for the math
reference), release bodies and any DOI are owner actions.

All remaining owner-only steps are consolidated in [`PRE_PUBLICATION_CHECKLIST.md`](PRE_PUBLICATION_CHECKLIST.md).
