# Relativity — Python integration preview

The additive `0.1.0a9` offline capability and structured-intent layer describes the
existing VisiLang profiles, checks raw proposals against separately host-confirmed
requirements, and retains `execution=NOT_RUN`. It makes no provider calls and does
not establish free-form intent or explanation truth. Start with
`relativity-visilang-intent capabilities --format help`; see the
[contract, CLI and conformance guide](docs/VISILANG_INTENT.md).
All earlier runtime/source-authority modules and experiments remain unchanged.

The current Python preview packages the existing numerical DSL and adds an optional
structured evidence-selector bridge, exact integer TVA runtime, and float64 local
feature_vector transport. Existing numerical implementations and their frozen
records retain their contracts. This preview does not complete S10/S11/S12.

Use Python 3.12+: `python -m pip install .`, then
`python examples/python_sdk_preview.py` and
`python examples/evidence_selection_preview.py`.
For DSPy: `python -m pip install '.[dspy]'`, then
`python examples/dspy_evidence_preview.py` (offline deterministic mock).

| Public preview route | Capability | Qualification boundary |
|---|---|---|
| `.rfrk` / TypedIR | Parse, validate, canonical inspection | Existing numerical dialect |
| Direct GLSL | Source generation | No shader/GPU execution claim |
| CPU reference | Bounded race-free compute, owned scalar arrays | Explicit `backend="reference"` |
| Agent boundary | Versioned records, budgets, traces, ID resolution | Stateless selection only |
| DSPy 3.4.1 | Optional engine bridge; OpenAI/Anthropic routes | Mock/wire tests; live gate separate |
| DSPy VisiLang proposals | Typed candidate signature, host validation, metered deterministic fixtures | Candidate only; no automatic execution or model-quality claim |
| Bounded live proposal trial | Frozen synthetic cases, pinned OpenAI model, durable call accounting | Separate development/final scores; no retries, tuning or generalization claim |
| Offline VisiLang workbench | Inspect, resolve, verify sources, compile, evaluate and replay | Explicit host pins; exact reference execution only |
| VisiLang declaration frontend | Strict surface grammar, host context, checked TVA lowering | Candidate plans only; ambiguous or unresolved meanings block lowering |
| Exact TVA / typed glyphs | Signed64 inputs, unbounded integer sums, exact rational normalization | Separate `exact-reference` runtime; host-owned bindings |
| FeatureVector local transport | Float64 features, authenticated payload, persistent replay admission | Optional `[feature_vector]`; bounded local experimental profile |
| Native / recording / translated MSL | Existing separate modules | Not exposed as executable SDK backends |
| Windows/Linux/macOS Python host | Portable pure-Python facade | Current run on macOS; other hosts not freshly tested |

Read the [Python API and data contract](docs/python-integration-preview.md)
and the [fresh verification/stage ledger](docs/PYTHON_PREVIEW_VERIFICATION.md).
(The internal integration ADR is not part of this public subset.)
The [Lean/TVA/VisiLang and feature_vector review](docs/EXPERIMENT_INTEGRATION_REVIEW.md)
records the original stage gates. The [runtime adapter guide](docs/RUNTIME_ADAPTERS.md)
and [verification](docs/RUNTIME_ADAPTERS_VERIFICATION.md) cover the implemented
`0.1.0a2` adapters.
The [VisiLang frontend guide](docs/VISILANG_FRONTEND.md) and
[frontend verification](docs/VISILANG_FRONTEND_VERIFICATION.md) cover the next
`0.1.0a3` stage; try `python examples/visilang_frontend_example.py`.
The [offline workbench and source registry](docs/VISILANG_WORKBENCH.md) add
`0.1.0a4` CLI and replay support without changing those contracts. Run
`python examples/visilang_workbench_example.py` for a temporary offline demonstration.
The [DSPy proposal experiment](docs/VISILANG_DSPY_PROPOSALS.md) adds `0.1.0a5`
deterministic fixtures with a separate signature and source-authority checks.
With the optional `[dspy]` extra installed, run
`LITELLM_LOCAL_MODEL_COST_MAP=true python examples/visilang_proposal_example.py`.
See its [verification record](docs/VISILANG_DSPY_PROPOSALS_VERIFICATION.md) for scope and results.
The [bounded live trial](docs/VISILANG_LIVE_TRIAL.md) adds a separate `0.1.0a6`
transport and frozen evaluation protocol, preserving the deterministic experiment.
The separate [canonical-spelling retest](docs/VISILANG_CANONICAL_TRIAL.md) adds
`0.1.0a7` prompt guidance that copies catalog spellings exactly. It preserves the
first live trial and uses a new frozen bundle with the same cases for diagnosis.
The [explanation and polarity retest](docs/VISILANG_RESPONSE_TRIAL.md) adds
`0.1.0a8` guidance for the four required response fields and exact polarity
mapping, with a separate frozen trial and unchanged validation/runtime rules.
The earlier shader demonstration documentation follows unchanged; its SDL/GPU
requirements apply to those demos rather than the new headless SDK.

---

# Relativity — SDL3 GPU compute + a pygame-embeddable shader DSL

A small, from-scratch compiler for a tiny Python-like kernel DSL, targeting SDL3's new GPU API (compute *and* graphics shaders), designed to run alongside pygame's existing 2D drawing in the same window and the same frame — proving a real shader/compute pipeline can coexist with pygame's legacy blit API without either replacing the other.

This repo is a focused, curated subset of a larger personal project (a physics-simulation engine) — just the pieces relevant to that one idea, so it's easy to read end to end.

## The problem

pygame has no access to modern GPU compute/shader pipelines today — everything goes through its legacy 2D surface/blit API. SDL3 (which pygame-ce is migrating to) introduces a real cross-platform GPU API with compute and graphics shaders, but there's currently no path for a pygame program to use it without dropping down to raw `ctypes`/SDL3 C-API calls by hand.

## The approach

`src/relativity_kernel_dsl` parses a small `.rfrk` DSL — Taichi-style ergonomics (`for i in range(n):` inside a `kernel` automatically becomes parallel GPU dispatch; array/"field" references never need a manual binding number in source) — compiles it to real GLSL, then through `glslangValidator` → `spirv-cross` → SDL3's GPU API (Metal on macOS; SDL3 also supports Vulkan/D3D12, not yet tested here).

It deliberately does **not** depend on Taichi (or any other heavy runtime) at runtime — keeping the dependency footprint small enough to be realistic for pygame-ce to actually take on. The entire subsystem needs only `numpy`, `pygame-ce`/`PySDL3`, and the two external CLI tools above.

## Two examples, smallest first

- **`examples/relativity_pygame_sdl3_compute_minimal.py`** — the core proof point in its simplest form: a real GPU compute dispatch (a parallel per-point sine-wave kernel, authored in the DSL) running every frame, its output read back and drawn with ordinary `pygame.draw.circle` calls, in the same window, same frame.

  ![Compute-minimal demo: a sine wave computed on the GPU each frame, drawn with pygame.draw.circle](media/compute_minimal.gif)

- **`examples/relativity_bvh_demo.py`** — a substantially more ambitious real workload: a Karras binary-radix-tree BVH build and primary-ray GPU traversal, entirely authored in the DSL, interactively camera-controlled.

  ![BVH demo: a Karras-tree BVH built and ray-traced entirely in the kernel DSL, camera orbiting the scene](media/bvh_demo.gif)

A third example is included too, though it's a **separate achievement, not DSL-authored**:

- **`examples/relativity_pygame_planet_showcase_minimal.py`** — a procedural rocky planet (an altitude-banded biome surface) with a real ray-marched Rayleigh/Mie atmosphere layered on top, composited onto an ordinary pygame window every frame. `planet_surface.frag`/`atmosphere.frag` are hand-written GLSL, compiled through the same glslang → spirv-cross → SDL3/MSL toolchain, but independent of the `.rfrk` compiler. Included because it's a more visually concrete demonstration of the same underlying "GPU shaders + pygame coexist" story.

  ![Planet showcase demo: a biome-ladder rocky planet with a ray-marched atmosphere, rotating](media/planet_showcase.gif)

## Getting started

```
pip install -r requirements.txt
```

You'll also need `glslangValidator` and `spirv-cross` on `PATH` (both are commonly available via your platform's package manager, e.g. Homebrew on macOS: `brew install glslang spirv-cross`).

```
python examples/relativity_pygame_sdl3_compute_minimal.py
python examples/relativity_bvh_demo.py
python examples/relativity_pygame_planet_showcase_minimal.py
```

**Important**: like any SDL3-GPU-backed program, these need a real windowing-system connection and will not run under a headless/dummy SDL video driver.

Controls: left-drag to orbit the camera (BVH demo only), scroll to zoom, esc to quit.

## Honest limitations

- Only tested on macOS/Metal so far — not Vulkan or D3D12.
- The BVH demo's scope is capped at ≤256 primitives (a single-workgroup radix sort, a deliberate simplification, not a hard architectural limit).
- Primary-ray visibility only — no shadows, reflections, or multi-bounce GI yet.
- Needs a real windowing-system connection; no headless/CI support.

## Running tests

```
python -m pytest tests/
```

Most tests run under a dummy SDL driver automatically. Tests that touch a real SDL3 GPU device need:
```
SDL_VIDEODRIVER=cocoa python -m pytest tests/
```
(substitute the appropriate driver for your platform)

## More context

- [`docs/bug_log.md`](docs/bug_log.md) — real bugs found building this, written up in detail: what broke, why, how it was fixed, and why the fix works.

## Typed records and bounded sparse fields (0.1.0a10)

The opt-in CPU reference adds checked record declarations, dense/AoS/SoA storage,
explicit 2D/3D sparse-cell lifecycle, and externally pinned snapshot/replay checks.
See [the API and CLI guide](docs/RECORD_SPARSE_FIELDS_V1.md) and
`examples/record_sparse_example.py`. This separate storage frontend leaves
VisiLang source authority and the exact integer/float64 runtime adapters unchanged.
Native backend execution and performance are not qualified by this milestone.

## Bounded field execution (0.1.0a11)

Frozen record arrays and sparse fields can execute one checked scalar addition
through the unchanged LayoutIR CPU interpreter. The adapter preserves topology,
requires an input digest and emits replayable execution receipts. See
[the execution guide](docs/FIELD_EXECUTION_V1.md) and
`examples/field_execution_example.py`. Source authority and experimental exact
integer/float64 runtimes remain separate and unchanged. Native execution and
performance are not qualified by this CPU-reference milestone.

### Versioned operation contracts (preview a12)

The opt-in `relativity-operation-contract` command adds draft, check, execute and
replay stages around the existing bounded field executor. Independently retained
input, contract and catalog pins bind the operation, effects, capability and
budget. Runtime arithmetic, topology and frame checks precede result publication.
This is bounded conformance checking, not formal proof or source authority.
The existing executor, experiments and exact numeric adapters are unchanged.
See [the contract guide](docs/OPERATION_CONTRACT_V1.md)
(its offline conformance suite is not part of this public subset).

### Bounded pipeline contracts (preview a13)

The opt-in pipeline layer composes one to eight frozen operation contracts,
checks all stages before dispatch, enforces a total interpreter budget and
checks each output against the frozen next input. Sequential arithmetic and
rounding boundaries are preserved. Complete pipeline replay binds ordered
stage evidence. Existing executors, experiments and source authority remain
unchanged. See [the guide](docs/PIPELINE_CONTRACT_V1.md)
(its offline conformance suite is not part of this public subset).

### Declarative VisiLang pipelines (preview a14)

A separate versioned source profile now compiles ordered typed declarations
into inert bounded-pipeline candidates. Explicit host bindings supply schemas
and frozen snapshots; independently retained pins bind their identities.
Compilation preserves raw source and canonical ASTs and never executes or grants
source authority. Existing TVA, numeric and pipeline contracts remain unchanged.
See [the frontend guide](docs/VISILANG_PIPELINE_FRONTEND_V1.md)
(its offline conformance suite is not part of this public subset).

### Versioned pipeline intent (preview a15)

The opt-in pipeline intent checker compares candidates against independently
prepared structured requirements and separately retained host pins. It checks
both the complete canonical AST and the lowered pipeline, reports readable
expected/actual differences, and distinguishes mismatches from malformed inputs.
Drafting does not confirm requirements; MATCH does not execute or grant authority.
Existing experiments, executors and exact numeric contracts remain unchanged.
See [the intent guide](docs/visilang_pipeline_intent_v1.md)
(its offline mutations suite is not part of this public subset).

### Pipeline run requests and linked replay (preview a16)

The opt-in run adapter freezes a matching candidate, intent and host inputs in a
versioned request. A separately retained request pin binds explicit execution;
fresh preflight precedes the unchanged pipeline runner. Linked receipts and replay
retain the original execution evidence byte-for-byte. Existing experiments,
source authority and exact numeric contracts remain unchanged. See
[the run guide](docs/VISILANG_PIPELINE_RUN_V1.md)
(its offline mutations suite is not part of this public subset).

## Typed pipeline templates (preview a17)

The additive [typed template layer](docs/VISILANG_PIPELINE_TEMPLATES_V1.md) expands
strict typed operands and named snapshot slots into ordinary pipeline source.
Raw input pins and a reproducible manifest retain authoring lineage; independent
intent and explicit run-request selection remain required. Template inspection
and instantiation never execute or infer expected snapshots. Existing experiments,
source authority and exact runtime contracts are unchanged.

Use `relativity-visilang-pipeline-template inspect` or `instantiate`, or run
`examples/visilang_pipeline_template_demo.py` for the explicit offline workflow.
Its offline conformance suite (manual pipelines, original receipt/replay bytes and
invalid-input behavior) is not part of this public subset.
