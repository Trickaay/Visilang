<!-- PRIVATE STAGING — owner action list. Nothing here is a publish action taken by the assistant. -->

# Pre-publication checklist — VisiLang first release

Consolidated owner-only steps. Everything below is **yours to decide and execute**; the staging tree
is prepared and verified only as far as this host allows. Legend: **✓ done in staging** ·
**☐ owner action** · **◑ partly done, needs release-env confirmation**.

Status of the tree as handed over: `PRIVATE_STAGING_NOT_PUBLISHED`. Nothing has been published,
tagged, or given a DOI.

> **Repository split applied (2026-12-17).** Per the decisions recorded in section A, the umbrella
> was split into separate public repos: **VisiLang language** (this repo — `packages/` + `examples/`),
> **DRA** (`Trickaay/Domain-Representation-Algebra`), **Relativity** showcase (`Trickaay/relativity`,
> which keeps its own July history rather than a clean export), and a dedicated **Cross Dynamics
> Pages** repo for the portal site. Items below about `research/`, `docs/`, the S1–S14 links and the
> "umbrella" scope are handled in the DRA / relativity / Pages repos, not here. The compiler component
> was renamed `packages/relativity-runtime` → `packages/visilang-compiler` (tree digest `cc67953a…`
> unchanged). This restructure is staged on branch `split/visilang-language`.

---

## A. Decisions to make first

- ☐ **Confirm the public repository shape** — one umbrella repo (current staging) vs. separate repos.
  Staging is built for the umbrella.
separate repos, relativity is for the showcase/simulator there is the separate dra and visilang repos for their public versions - 
is contained in attached zip
- ☐ **Contributor agreement / sign-off** (DCO or CLA?) — stated as "owner decision" in
  [`../CONTRIBUTING.md`](../CONTRIBUTING.md); fill it in before opening to external contributors.
 Apache 2.0 / MIT + DCO for language; Proprietary for IDE/Cloud 

- ☐ **What ships in the first cut** — the release is useful before the VisiLang→TVT adapter is
  finished; decide whether research payload selection (section C) blocks release 1 or follows it.
 follows 

## B. Per-component readiness

**Mathematical reference (`packages/math-reference/`)**
- ✓ Sealed `0.1.0-rc1` ZIP preserved unchanged (`da30166c…`); Apache-2.0 + NOTICE present.
- ☐ Tag the prerelease (suggested `v0.1.0-rc1`); attach the sealed ZIP as the release asset.
- ◑ Full test suite (`tests/`, needs `pytest`) — run in the release env; `quickstart.py` already PASSES here.

**VisiLang compiler (`packages/visilang-compiler/`)**
- ✓ Scrubbed public subset staged as derived rev `0.1.0a19-public3` (tree `cc67953a…`, 837 files;
  supersedes `public2` `4fcf1c1b…`), refreshed from compiler checkpoint `949b7187…` — adds the
  sampler2D/image2D kernel work, three versioned example fixtures and the standalone VisiLang
  language; Apache-2.0 + NOTICE; fresh leakage scan 2026-12-17 clean (no personal paths, names or
  keys); no trained weights. Provenance and known failures in `PROVENANCE_AND_SCRUB.md`.
- ☐ **Owner decision — known test failures in the public subset** (`PROVENANCE_AND_SCRUB.md` §3–4):
  pre-existing protected-hash drift inherited from source `4209c693…` (layout-ir, poc0, native-msl)
  and three core-gate tests that need excluded internal gate records. Ship as documented known
  failures, ship redacted gate records, or remove those gates in a further revision.
- ◑ **Fresh component verification in the release environment** — the GPU/SDL3/`glslangValidator`
  native suite is **not runnable** on the Windows staging host. Record a fresh PASS on the
  `cc67953a…` tree; do **not** copy a historical label forward. To run the live legacy-oracle
  tests, set `RELATIVITY_LEGACY_FRAME_GRAPH` to the oracle file; otherwise they skip.
- ☐ Record the derived identity in the release notes/manifest when tagging (it is **not** the source
  `4209c693…`).

**Research (`research/dra/`, `research/case-studies/`)**
- ✓ Definitions, corrected lineage, worked examples, claim-to-source index, source register, and the
  certified-period + open-Hodge notes authored with claim boundaries intact.
- ◑ Certificate figure: committed render is carried over; re-render with Matplotlib in the release env
  (`research/case-studies/certified-periods/REPRODUCE.md`) and diff against the committed figure.

**Walkthroughs (`examples/`)**
- ✓ `run_walkthroughs.py` wired (here: 2 PASS, 1 SKIP).
- ◑ Re-run in the release env; route 3 needs Matplotlib to move SKIP → PASS.

**Public site (`docs/`)**
- ✓ `docs/index.html` built, self-contained, rendered-browser check PASS (toggle + figure live).
- ☐ Drop/adjust the "research-page preview · not published" label at publication. yes 
- ◑ Keep an original Cross Dynamics visual design (the reference site informed only the IA). Provided
  as the portal site and staged into the dedicated **Cross Dynamics Pages** repo (self-contained;
  scrub-scanned clean).

- ☐ **Release-run evidence for the live oracle:** set `RELATIVITY_LEGACY_FRAME_GRAPH` and record the
  skip count; without it the legacy-oracle tests (and the whole ExecutionGraph rebuild test) skip.yes
- ☐ Optional doc pass: about ten historical docs still mention excluded `experiments/…` paths as
  plain-text run instructions (not links).sanitize

## C. Research payload & links (the private→public boundary)

- ☐ **This is not yet a research-source release.** Select the actual original artifacts for the public
  scope from the source register; do not reconstruct missing proofs from summaries.
- ☐ **Replace every private S1–S14 link** (now in the **DRA repo**, `Trickaay/Domain-Representation-Algebra`,
  `SOURCES.md`) with a public source/release location. The private library links are **not redistributed**.
- ☐ Replace the site's placeholders — repository revision, release-citation and contribution
  destinations, DOI/venue/peer-review status — with real public links once the repo exists.
- ☐ Preserve historical filenames, source hashes and theorem statements; keep corrections as labelled
  history (COGA/STGA/TVA), not silent rewrites.

- ☐ **Staging banners:** after the split, **9** files in this repo begin with a `PRIVATE STAGING — not
  published` marker on their first line (the 5 root docs, `examples/README.md`, and the 3 `release/`
  docs); strip or adjust them in the final pre-tag commit. Regenerate the exact list with a first-line
  scan over tracked files — every occurrence in the tree is a leading banner, none hidden in bodies.
- ☐ **Decide whether `release/` ships** (this checklist and `RELEASE_MANIFEST.md` describe the private
  staging history, including the corrected personal-path incident).
- ☐ **Confirm the "Sims" edition label** (`research/dra/SOURCES.md:24`, `docs/index.html:233`) is fine
  to publish; the 2026-12-10 leakage scan treats it as an open owner decision.

## D. Verification to record in the release environment

- ☐ Math reference full suite; Relativity native/GPU suite; walkthrough runner; figure re-render.
- ☐ Record results in `release/RELEASE_MANIFEST.md` **as fresh evidence**, dated, on the exact
  published tree. A historical PASS is never fresh release evidence.
- ☐ Re-run the private-vocabulary leakage scan on the final tree as a last gate before publish.

## E. Repository creation & publish (owner actions)

- ◑ Create the repository; add top-level README, `CAPABILITY_STATUS.md`, `CONTRIBUTING.md`, `LICENSE`.
  Root `LICENSE` (Apache-2.0), `NOTICE` and a draft `CONTRIBUTING.md` are **in place**; the
  contribution sign-off mechanism (DCO vs CLA) and the terms for `research/` are still to confirm.
- ☐ Apache-2.0 for owner-authored code; preserve third-party notices in imported components.
- ☐ Publish the chosen scoped edition(s); tag; write release bodies (draft in
  [`RELEASE_NOTES_v0_1_0.md`](RELEASE_NOTES_v0_1_0.md)).
- ☐ **Publish via a clean export (chosen approach).** Strip the staging banners in the final
  pre-tag tree, then build the public repository with **fresh history** from that exact approved
  tree (e.g. a fresh `git init` / orphan branch with a single initial commit), so that no staging
  commit or `PRIVATE STAGING` content ever enters the public record. Keep **this** staging
  repository private as the original; do **not** push its existing history.
- ☐ Enable GitHub Pages from `docs/` if serving the site there.

## F. Citation, DOI & credit

- ◑ `CITATION.cff` **drafted** at the repo root (author Richard Cross / Cross Dynamics, Apache-2.0,
  version `0.1.0-rc1`, no email; `PRIVATE STAGING` banner). Owner: confirm `repository-code`, set
  `date-released` at tag time, add a `doi:` once a versioned archive is minted. Still to add: a
  paper-style reference and an acknowledgements/provenance note (roles: conceptual development,
  assisted derivation, code, verification).
- ☐ Archive a tagged research edition with a version-specific DOI (Zenodo integration) if desired.
- ☐ Keep expectations honest: a DOI identifies an artifact, it does not validate its claims; the
  research does **not** claim the Hodge conjecture or nearness to a solution. yes I am happy with that

---

**Assistant boundary:** repository creation, tagging, DOI minting, publishing, and any send to an
external service are **not** performed here — they are yours. The staging tree, its identities, and
the verification recorded in `RELEASE_MANIFEST.md` are what this session prepared.
