<!-- PRIVATE STAGING — not published. Inventory authored 2026-12-12; read-only mapping of the
     existing tree. It adds no file inside packages/visilang-compiler and changes no component
     identity. -->

# VisiLang source inventory & qualification status

A read-only map of what is already in this repository, which IR responsibility each part realises,
and what is qualified versus not-run. It **mirrors** the existing structure — it does **not**
propose a restructure, and it does **not** duplicate any implementation. For the per-capability
claim discipline see [`CAPABILITY_STATUS.md`](CAPABILITY_STATUS.md); for component versions and the
remaining owner steps see [`README.md`](README.md).

## Identity & edit constraints (read before changing anything)

- **Sealed asset:** `packages/math-reference/VisiLang_Math_Reference_v0_1_0_rc1.zip`
  (`da30166c…`) is **never edited**. Any change is a new component revision, never a relabelled
  artifact.
- **Derived-tree identity:** the Relativity subset is pinned by
  `packages/visilang-compiler/COMPONENT_SHA256SUMS.txt` (837 listed files). **Any** edit inside
  `packages/visilang-compiler/` changes that identity and requires a new derived revision named by
  the owner (current: `0.1.0a19-public3`, tree `cc67953a…`; refreshed from checkpoint `949b7187…`,
  superseding `0.1.0a18-public2`). This inventory lives at the **repo root**, outside that
  subset, precisely so it changes no identity.
- **Staging markers** (`PRIVATE STAGING`) are stripped only in the owner's final pre-tag commit.

## Packages

| Package | Version | What it is | Licence |
|---|---|---|---|
| `packages/math-reference/` | `0.1.0-rc1` (`da30166c…`) | Sealed mathematical reference: 7 bounded operations, canonical JSON requests, deterministic evaluator, glyph codec; **stdlib-only** | Apache-2.0 |
| `packages/visilang-compiler/` | `0.1.0a19-public3` | The Relativity DSL + compiler + typed IR stack + reference runtimes, **plus the standalone VisiLang general-purpose language** (`program_*`); scrubbed public subset; **no trained weights** | Apache-2.0 |

Source size (visilang-compiler): **175** top-level modules in `src/relativity_kernel_dsl/` (incl.
the `program_*` general-purpose language and `_planetary_math_v1`/`resource_set_layout_v1`), plus
`relativity_lpb/` (7), `relativity_visualization/` (6) and `_experimental_v1/` (4); **215+** test
modules **plus the 28 `test_program_*` GP-language suites**; **16** golden suites; three versioned
example fixtures under `tests/fixtures/`; **15** shader artifacts (GLSL `.frag`/`.vert` + translated
`.msl` + `.spv`). Exact content is pinned by `COMPONENT_SHA256SUMS.txt` (837 files).

## IR responsibilities → existing modules

The brief's conceptual `src/ir/{stream, algebraic-graph, state, tensor, tile, token}` view is
**already realised** by module families in the flat `relativity_kernel_dsl` package. Families are
indicative (some modules serve more than one), not a strict partition.

| IR responsibility (brief) | Realised today by | Notes |
|---|---|---|
| **Parser / Stream IR** | `lexer.py`, `parser.py`, `ast_nodes.py`, `compiler.py`, `*_frontend.py`, `visilang_frontend.py`, `visilang_intent.py`, `compact_v1.py` | Glyph/text → typed operations; source maps retained |
| **Core typed IR + lowering** | `_ir_model.py`, `_ir_builder.py`, `_ir_validation.py` (57 KB), `_ir_lowering.py`, `_ir_dump.py`, `typed_ir_interpreter_v1.py`, `_ir_codegen_glsl.py` (68 KB) | Canonical dump/load/validate; GLSL codegen |
| **DRA / algebraic-graph IR** | `execution_graph_v1.py` + resolver/hazards/capabilities, `execution_scope_contract_ir_v1.py` | Typed operations, dependencies, hazards |
| **State IR (stateful execution)** | `channel_v1*.py` (state/transitions/ledger/model-check/recording), `synchronization_abstract_machine_v1.py`, `synchronization_contract_ir_v1.py`, `structured_runtime.py`, `resource_model_sync_state_v1.py` | ASM-adjacent: `synchronization_abstract_machine_v1` is an explicit abstract state machine. The **VSIR** prototype (below) is the design successor |
| **TensorIR** | `tensor_ir_v1.py`, `tensor_ops_v1.py` (57 KB), `tensor_oracle_v1.py`, `tensor_shapes_v1.py`, `tensor_execution_graph_v1.py`, `tensor_resource_projection_v1.py`, `tensor_router_v1.py`, `tensor_transformer_v1.py`, `tensor_abi_v1.py` | Typed tensor ops + reference evaluator |
| **TileIR / numerical tiling** | `layout_ir_v1.py`, `layout_*` (physical plan, csr, fmm, transform, interpreter), `scratch_contract_ir_v1.py`, `segmented_reduce_*`, `reduce_*`, `scan_*`, `compact_*`, `fmm_compact_v1.py`, `gpu_*`, `bvh_*` | Tiling, coverage/masks, reduction order, storage layout |
| **TokenIR / model runtime (inference)** | `model_runtime_session_v1.py` (38 KB), `model_runtime_load_v1.py`, `_prefill_v1`, `_decode_v1`, `_tokenizer_v1`, `_registry_v1`, `_package_v1`, `_multisession_v1`, `_reference_v1`, `feature_vector_*` | Reference transformer runtime + tokenizer; **no trained weights** |
| **Backend adapters** | `codegen_glsl.py`, `native_msl_v1.py` (83 KB) + inspection/integrity/router, `tensor_mlx_native_v1.py` (70 KB)/`_source`/`_inspection`, `relativity_visualization/sdl3_gpu_bridge.py`, `shaders/` | GLSL→SPIR-V (glslang), SPIRV-Cross→MSL, MLX source/native, SDL3 GPU |
| **Transport (TernPipe)** | `ternpipe_v1.py`, `ternpipe_pipeline_v1.py` | Two immutable rails + explicit reconciliation (bounded) |
| **SDK / CLIs / support** | `sdk.py`, `source_registry.py`, `visilang_capabilities.py`, 10 `*_cli.py` | Entry points |
| **Simulation (showcase domain)** | `relativity_lpb/` (Barnes–Hut, FMM, harness), `relativity_visualization/` (renderers, camera, overlays) | Owned by the showcase worker |

## State IR (VSIR) prototype — design, not yet integrated

A back-end-agnostic **State IR** prototype inspired by abstract state machines was built as a
**design-only, additive** proposal. It currently lives in the pipeline work area
(`Research/visilang-pipeline-lead-2026-12-12/`), **not** in this repository, and is **not** wired
into the compiler.

| Slice | File(s) | Status |
|---|---|---|
| Proposal | `proposals/STATE_IR_PROPOSAL.md` | Design; dual target (inference control-plane + hardware HDL) |
| S1 — VSIR core (inference control-plane) | `slice1-vsir/vsir.py`, `s1_vsir_evidence.py` | 7/7 green |
| S2 — hardware (minimise / encode / RTL emit / FSM bridge) | `vsir_hw.py`, `s2_hw_evidence.py` | 6/6 green |
| S2b — RTL validated in a real simulator | `s2b_iverilog_evidence.py` | 7/7 green (Icarus Verilog 12.0) |
| S3 — bounded verification (three-valued + bounded exhaustive) | `vsir_verify.py`, `s3_verify_evidence.py` | 6/6 green |
| Hand-off bundle | `vsir_handoff.zip` | 17 files; `500549be…`; self-contained (re-run clean) |

`vsir.py` is **clean-room**: it mirrors the M1 dump/load/validate discipline but imports no compiler
code. Integrating VSIR as the repo's `state` IR layer is a **future engineering decision**, not done
here.

## Qualification status

| Area | Status | Evidence / boundary |
|---|---|---|
| Mathematical reference (`rc1`) | **Qualified** (Linux + Windows) | 7 bounded ops; deterministic evaluator; stdlib-only |
| `layout32-v1` pipeline | **Bounded** | Real computation + conformance for **1–8 checked scalar additions**; needs N+1 frozen snapshots; **not** general dataflow |
| TensorIR block example | **Qualified via API directly** | Did **not** execute a VisiLang→TVT compiler; no lowering from VisiLang source |
| Windows **CUDA** | **Qualified** (existing) | Preserve; see `VISILANG_WINDOWS_CUDA_MAC_HANDOFF` lineage |
| **Vulkan**/GLSL→SPIR-V | **Qualified** (existing) | glslang + SPIRV-Cross path; golden SPIR-V/MSL present |
| Mac **Metal / MLX** | **NOT_STARTED** | Qualify from a frozen Windows checkpoint; MSL/MLX/ANE are separate claims |
| CUDA→Metal compatibility | **NOT qualified** | Do not describe as a capability |
| Full inference engine | **Reference only** | `ModelRuntime` ships **no trained weights**; `nonclaims-v1.json`: `real_gpt2:false`, `native_execution:false`, `mlx_execution:false`, `production:false` |
| Arbitrary model portability | **Not claimed** | TokenIR/state envelope are bounded designs |

**Integration objective (next, not done here):** `TokenIR → State IR → TensorIR → TileIR →
qualified backend`; first demonstration: input → model execution → state update → snapshot →
restart → restored continuation. The reference-model fixture is a **small (~0.2M-parameter)
reference model**; it must remain distinct from the separate, larger model-training programme.

## Git state & preserved work

- This repository is now the **VisiLang language** only; the DRA research, the Relativity showcase
  and the portal site are **separate repositories**. The restructure (remove `research/` + the
  DRA-preview `docs/`; rename `packages/relativity-runtime` → `packages/visilang-compiler`, tree
  digest `cc67953a…` unchanged; reframe the docs) is staged on branch `split/visilang-language`; the
  working tree is clean. **Nothing is pushed** — pushing, repository creation, tagging and release
  bodies are owner actions. Remote: `github.com/Trickaay/Visilang` (private).
- The `0.1.0a19-public3` refresh is a declared **derived revision** of `packages/visilang-compiler/`
  with its own regenerated identity (`cc67953a…`, see its `PROVENANCE_AND_SCRUB.md`); the sealed rc1
  zip is unchanged.

## Open engineering items (from the receiving review — NOT done here)

1. **Package external fixtures** (the small reference model, recurrence and gravity fixtures) so the
   runtime can be **independently replayed**. Currently referenced, not bundled.
2. **Strengthen the M7 manifest checker** so that **missing files cause verification failure** (not
   a silent pass).
3. Known Relativity-subset scrub items tracked in the umbrella readiness check (legacy-oracle
   test/goldens, dangling `docs/worklog` references, a native-MSL golden identity mismatch) — all
   **identity-changing**, owner-approved, out of scope for this inventory.

These are recorded as follow-ups; this task was inventory only.
