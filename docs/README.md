<!-- PRIVATE STAGING — not published. -->

# Public site (`docs/`)

`docs/index.html` is the public research site for the umbrella — the reviewed Domain Representation
Algebra research page. It is **self-contained**: no external services, no model, no remote assets,
no JavaScript framework. The certificate figure is embedded as a base64 data-URI (Matplotlib SVG).
GitHub Pages can serve it as ordinary HTML/CSS/JS.

It walks the information architecture from the release plan: overview → TVT bridge → graph/matrix
parity → VisiLang → definitions → reported results → open Hodge question → contribute → sources.

## Carried-in verification (from the review packet)

- 40 unique IDs; 11 internal links; 19 ARIA references; 0 remote assets; self-contained; JavaScript
  syntax PASS.
- Graph/matrix toggle, modular cases and slider interaction checked with a minimal DOM.
- The graph/matrix example preserves energy **63** in both views (edge differences `(-3, 6)`).

## Rendered-browser check (this session)

The review packet left `rendered_browser_check: NOT_RUN` (no local engine there). It was re-run here
in the in-app browser pane — see `../release/RELEASE_MANIFEST.md` verification notes for the result.

## Before publishing (owner steps)

1. Replace the page's honest placeholders — repository revision, release-citation and contribution
   destinations, DOI/venue/peer-review status — with real public links once the repository exists.
2. Replace the **source list** (currently research filenames only, no links) with public source
   locations, consistent with [`../research/dra/SOURCES.md`](../research/dra/SOURCES.md) (S1–S14 are
   private and not redistributed).
3. The page keeps a "research-page preview · not published" label; drop/adjust it at publication.
4. Keep an original Cross Dynamics design; the reference-site pattern informed only the information
   architecture, not the visual identity.
