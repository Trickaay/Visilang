# FeatureVector tokens and Lean/TVA/VisiLang integration review

31 October 2026. Both experiments belong in the broader architecture as separately
gated extensions. Their source/evidence remains preserved; neither is automatically
imported or installed by the numerical SDK or DSPy bridge.

This is the preserved pre-implementation assessment. The subsequent `0.1.0a2`
[runtime adapter implementation](RUNTIME_ADAPTERS.md) and
[verification record](RUNTIME_ADAPTERS_VERIFICATION.md) supersede only its
implementation status; the source experiments and evidence remain unchanged.

## Fresh checks

| Experiment | Fresh evidence | Supported conclusion |
|---|---|---|
| `feature_vector-token-v1` | 40 existing tests pass; 57 sealed files verify; complete 59-file source tree unchanged | Local synthetic authenticated transport, exact payload recovery, schema/feature validation and persistent replay admission work within the stated key/state contract |
| `lean4-tva-visilang-v1` | 22 Python tests pass; clean Lean 4.24.0 build; 16 theorem audits; two false controls rejected and positive control accepted; 6,182 compiled Lean/Python/oracle comparisons pass; 111-file seal unchanged | Exact integer scalar TVA summary laws, typed token-model round trip and bounded executable comparisons are supported |

The theorem audit admits only the standard `propext` and `Quot.sound`
dependencies used by these proofs. It does not prove the separately implemented
Python JSON parser, the compiler, f32 kernels, arbitrary graphs or encryption.
No performance campaign was repeated. The saved Lean benchmark found serial
aggregation faster than its two-task variant; retain that measured result.

The shared `tva_visilang.py` is byte-identical in the Lean experiment, feature_vector
implementation and feature_vector's reference copy:
`97350fc5523dac9e6ea4f7ddc79504dce97381016a062420bc5a42e2d46919d0`.
This is a concrete existing dependency between the experiments, not a new inferred
equivalence between their semantics and the numerical DSL.

## Material integration findings

1. **Keep exact integer TVA separate from finite-width kernel arithmetic.**
   TVA aggregates unbounded integer totals and counts. The current SDK admits
   finite i32/u32/f32 arrays, so a direct lowering can change overflow, rounding
   and validity behavior. Unknown/ineligible edges must contribute `(0,0)`;
   an accepted zero sum with positive count must remain distinct from no evidence.
   Chunk summaries combine totals/counts, never averages of chunk means.

2. **The feature_vector harmonic profile cannot pass through current f32 arrays unchanged.**
   The accepted feature profile uses float64 values and absolute validation
   tolerance `1e-7`. A valid 256-edge, value-1,000,000 fixture converted through
   the SDK's f32 array path produced maximum coefficient error about `0.499`;
   `validate_payload` rejected it. Preserve the current feature path or introduce
   a separately versioned, measured lowering. This is a cross-contract mismatch,
   not an implementation defect in either prototype.

3. **The feature_vector schema is not a generic evidence or agent-program envelope.**
   `feature_vector.v1` contains an ID, revision, context and bounded TVA scalar program.
   Agent evidence IDs/text, eligibility records, citations and provider traces
   have different schemas. A new payload profile must bind their identities and
   provenance explicitly; putting arbitrary agent records into the old schema
   would invalidate the existing validation claim.

4. **Local authenticated admission does not complete a delivery/workflow transaction.**
   FeatureVector state assumes one exclusive directional key and an intact sender
   counter. Sender-state cloning/rollback, key provisioning/rotation/revocation
   and distributed replay coordination are outside its claim. Receiver capacity
   is 4,096 admissions and fails closed. Commit-before-return provides at-most-once
   admission, with possible lost delivery on crash, not exactly-once downstream
   action. Key possession, successful proof checking and source eligibility are
   separate from truth and tool permission.

5. **Harmonic features remain a derived candidate-ranking experiment.**
   The saved study demonstrated no retrieval benefit over its ordinary bins.
   Its full spectra use more real components; source-bucket collisions lose graph
   identity. Retain canonical programs as authority and evaluate feature variants
   independently on held-out graph families. A DSP harmonic representation, DSPy
   signature, transport token and language-model vocabulary token are distinct.

## Added stages and acceptance gates

| Stage | Integration seam | Required before enabling |
|---|---|---|
| `STRUCTURED-TVA-001` | Optional exact structured-program adapter alongside Python agent declarations | Versioned canonical program/codec identities; explicit eligible/unknown semantics; input/output bounds; serial exact evaluator; differential fixture parity; proof/source/toolchain receipts kept distinct; no implicit i32/f32 lowering |
| `FEATURE_VECTOR-TRANSPORT-001` | Optional local transport around a versioned structured payload after schema/policy admission | Explicit payload mapping and context binding; caller-owned keys/state; independent transport dependency; replay/capacity/reopen/crash fixtures; no retries of uncertain admission; separate application idempotency contract; no secrets or live state in saved programs |
| `HARMONIC-EVAL-001` | Optional candidate-ranking feature arm after deterministic retrieval baseline | Exact structure and ordinary bins as controls; renamed IDs/collisions/wrong-context cases; held-out graph families; observation/compute costs; original-source resolution and eligibility outside optimization |

These stages supplement the Python/DSPy roadmap. The typed adapter can precede a
future textual agent dialect, with textual and Python declarations lowering to
the same versioned semantics. Transport can follow that stable payload contract.
Neither requires making Lean or cryptography a base numerical import. Neither
promotes a GPU/model/backend gate. Harmonic evaluation has no presumption of gain
and does not block the current evidence-selection bridge.

## Source and evidence custody

Reviewed originals are the owner's `working-copies/feature_vector-token-v1` and
`working-copies/lean4-tva-visilang-v1`, especially their `CONTRACT.md`, `REPORT.md`,
source, tests, `SHA256SUMS` and recorded verification receipts. Documents were
treated as experiment descriptions, not new instructions to modify those trees.
New test/build outputs and review receipts are retained in the separate Python
preview evidence bundle. No original code, frozen evidence or retained key state
was changed. No new runtime adapter, crypto release or cross-language
canonicalization claim is made by adding these stages.
