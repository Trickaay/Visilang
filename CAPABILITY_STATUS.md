<!-- PRIVATE STAGING — capability/status table for the public release. Preserves the claim
     discipline the owner required ("Facts the public capability table must preserve"). -->

# VisiLang capability & status

Honest capability table. Each row states what runs **now** and what is explicitly **not** claimed.

| Capability | What it does now | Not claimed |
|---|---|---|
| Mathematical reference (`rc1`) | 7 bounded operations, canonical JSON requests, deterministic evaluator, glyph codec; stdlib-only; validated on Linux + Windows | Not a general math parser; glyphs provisional |
| `layout32-v1` pipeline | Real computation + conformance checking for **1–8 checked scalar additions**; requires **N+1 supplied frozen snapshots** | **Not** general runtime dataflow |
| TensorIR | Typed tensor operations + a reference evaluator; the reviewed block-matrix example used this API **directly** | Did **not** execute a VisiLang→TVT compiler; no lowering from VisiLang source |
| Computed-dataflow / typed-field TVT adapter | **Next milestone.** The manual TensorIR block example is a **starting fixture** | Not an implemented language adapter |
| TernPipe (a18) | Two immutable rails + explicit reconciliation under the current bounded adapter | **Not** GPU scheduling or speed evidence; repeated agreement ≠ independent mathematical evidence |
| Arithmetic profiles | Exact integer/rational, layout32/F32, float64 — each with **distinct** arithmetic and conversion contracts | One profile is not a drop-in for another |
| Ternary field semantics | Field ID, mapping version, scope and meaning are the contract | A storage buffer named `field`, a numeric `vec3`, TriGraph's three roles, or a 3-bit routing selector do **not** by themselves supply that contract |
| `ModelRuntime` (reference) | A standard-library reference transformer runtime + MLX/DSPy adapters, with golden-fixture tests | Ships **no trained weights**; `nonclaims-v1.json` asserts `real_gpt2:false`, `pretrained_checkpoint_parity:false`, `native_execution:false`, `mlx_execution:false`, `production:false` |
| `feature_vector` transport | A float64 feature-vector representation + transport for bounded similarity/ranking (renamed from an internal name in the public subset) | A feature vector is **not** a source record, lossless payload, permission, signature or model tokenizer |

**Component version tracks are separate:** the mathematical `rc1` and Relativity `a18` are
independent version lines.

**Model-assisted results (attribution discipline):** any published model-assisted result must
attribute arithmetic, argument selection and routing to the component that performed them. Any
retrieval-benefit claim from auxiliary tooling is a separate, unestablished trial, not established
by this release.

**Evidence rule:** fresh checks are run in the release environment and recorded there. A historical
PASS label is never copied forward as fresh release evidence.
