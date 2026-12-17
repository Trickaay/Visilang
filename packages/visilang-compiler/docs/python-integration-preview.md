# Python / agent integration preview

Version 0.1.0a1, 31 October 2026. This interface exposes bounded existing behavior.
It does not complete the repository's S10, S11 or S12 native/model gates.

## Install and run

Use Python 3.12 or newer. From the repository root:

```sh
python -m venv .venv
# Activate the environment using your shell's usual activation command.
python -m pip install .
python examples/python_sdk_preview.py
python examples/evidence_selection_preview.py
```

The base package has no third-party dependencies. The numerical SDK and mock
agent example need no NumPy, DSPy, SDL, model, API key or GPU. Existing imports
such as `relativity_kernel_dsl.compiler` remain unchanged. Versioned modules
with optional dependencies retain their existing requirements.

Optional groups: `.[test]` (pytest/NumPy), `.[visualization]`
(NumPy/pygame-ce/PySDL3), `.[dspy]` (exactly DSPy 3.4.1), and `.[mlx]`
(MLX on Apple Silicon macOS). Extras install dependencies; they do not qualify
backend execution. Legacy GLSL-to-MSL compilation additionally needs the external
`glslangValidator` and `spirv-cross` executables.

```sh
python -m pip install '.[dspy]'
python examples/dspy_evidence_preview.py
```

That example explicitly uses DSPy's bundled model metadata snapshot via
`LITELLM_LOCAL_MODEL_COST_MAP=true`, preventing a metadata refresh during mock
execution. Set the same environment variable in offline applications before
importing DSPy. The bridge does not change process-global DSPy settings or your
environment. Live provider inference is separate from metadata retrieval.

## Numerical contract

Import `relativity_kernel_dsl.sdk`. `capabilities()` reports availability **in
this facade**, not a host qualification. `parse_source` lowers the existing
`.rfrk` dialect to validated TypedIR; `validate_source` returns a structured
diagnostic. `compile_source(..., target='glsl')` produces canonical IR and direct
GLSL sources. `inspect_artifact` reports bindings and the source-only claim.
Private feature frontends remain separate; no unified grammar is promised.

`execute(artifact, entry, backend='reference', parameters=..., arrays=...)`
requires an explicit backend. Unknown targets/backends fail with stable codes.
Only the existing bounded, race-free compute interpreter subset is admitted.
An unsupported operation fails without falling back to another backend.

`CPUArray.from_values(values, dtype=...)` accepts a Python list/tuple of Python
scalars. `f32` accepts finite float/int excluding bool, rounds to IEEE binary32;
`i32`/`u32` accept only int excluding bool within their exact input ranges.
Arrays are rank one, contiguous, little-endian, stride four, immutable owned
bytes. Resource and parameter names/dtypes must match the selected entry.
All execution buffers are copied, including readonly inputs. Aliases are not
preserved. The call is synchronous and returns new arrays; callers retain their
input arrays on success and rejection. Object lifetime owns the bytes. No
borrowed device buffer, arbitrary stride, DLPack, zero-copy or stream semantics
are exposed. The existing interpreter's arithmetic and resource checks apply.

## Agent contract

Import `relativity_kernel_dsl.agent_preview`. `AgentProgram` is a versioned
declaration of one typed evidence-selection signature and `CallBudget`.
Construction and JSON loading perform no provider calls. The closed record
codec `encode_record` / `decode_record` supports signatures, evidence, results,
provider capabilities, tool declarations, budgets and traces without pickle or
class-name imports. Unknown fields, versions, types and invalid numeric values
are rejected. `ToolSpec` does not execute or authorize a tool.

`SelectionRequest` contains the question, obligation names, already-eligible
original candidates and hard limits (at most four records/4096 UTF-8 text bytes).
The application determines eligibility. `run` / `arun` resolve returned IDs from
those original objects, reject invented/duplicate IDs and unknown obligations,
and enforce input/output/call/time limits. A selector cannot supply replacement
source text. Nonempty `missing_evidence` yields `insufficient_evidence` even when
a partial bundle was selected. Empty unexplained selection is invalid.

This generic source-text cap is **not** a qualified reader serialization cap.
The retrieval experiment adapter additionally checks the original full reader
JSON and rendered-source byte budgets before calling its unchanged reader.
Candidate text exposure and serialized input bytes are separately recorded.
Neither includes framework prompt overhead; provider-reported tokens remain
separate and unknown token counts are `null`, never inferred zero.

The selector returns `selected`, `insufficient_evidence` or
`operational_failure`; it does not claim to answer the question. `AnswerResult`
separately declares `answer`, `conflict`, `insufficient_evidence` and
`operational_failure`. Its citation membership check cannot validate entailment.

Trusted provider adapters must use `CallContext.call/acall` around **each actual
attempt**. No automatic retries exist. Stateful providers are rejected: this
preview cannot determine whether an uncertain stateful side effect committed.
Attempt records retain IDs, outcomes, elapsed time, provider/model identity,
usage, finish reason, cache status and effective settings where available.
Operational exceptions omit raw provider messages from public result JSON.

Sync calls enforce a deadline before and after each attempt; they cannot forcibly
interrupt arbitrary Python. HTTP adapters configure transport timeouts within the
remaining budget. Custom synchronous engines must honor their own timeouts.
Async engines must be cancellation-cooperative. `arun` enforces total timeout and
monitors the optional cancellation event; external task cancellation propagates
`CancelledError` with `selection_result` attached for the recorded attempt.
No background sync engine is used as a substitute for native async cancellation.

## DSPy bridge and real-provider gate

Import `relativity_kernel_dsl.dspy_bridge`. This optional module loads DSPy only
on execution and rejects versions other than 3.4.1. It uses typed
`dspy.Signature`, a small `dspy.Module`/`Predict`, explicit
`ChatAdapter(use_json_adapter_fallback=False)` and per-call `dspy.context`.
The lm15 request/response engine interface replaces deprecated custom
`BaseLM.forward` integrations. Response caching and retries are disabled at
both the formatting and HTTP transport layers. Parser failure does not trigger
a hidden repair call. Custom engines are caller-owned; HTTP transports are
closed by the bridge. Sync/async custom engines must be supplied separately.

`BridgeConfig.to_json/from_json` saves only the model declaration, instruction,
generation limits, declared revision and timeout. It saves no credentials, LM
object, engine, evidence, response, cache or live session. Supply engines again
after loading. Arbitrary text fields are not a secret scrubber; never put a
secret in an instruction or model name. Actual returned model identity is
recorded separately from caller-declared revision, which is not a server
checkpoint attestation.

Explicit application configuration (replace placeholders with chosen IDs):

```python
from relativity_kernel_dsl.dspy_bridge import BridgeConfig, DSPySelector

provider = DSPySelector(BridgeConfig(
    model='openai/YOUR_MODEL_ID',
    model_revision='YOUR_PINNED_REVISION',
    max_tokens=512,
    timeout_seconds=30,
))
# Or model='anthropic/YOUR_MODEL_ID'. Creating this object is inert.
# Invoke agent_preview.run(program, request, provider) only when ready.
```

Use the provider's standard local `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`
configuration; do not put keys in files saved by this preview. No live provider
has been qualified by the mock/fake-wire tests. Choose the model/revision and
spend/request cap before a live benchmark. The fixture ModelRuntime is not used
as a language model by this bridge.

## Retrieval evidence and continuation

The supplied `retrieval-pilot.zip` includes the successor work that the original
plan called `subject-seeds-v2`: isolated `narrow-fallback-v1`, `packing-only-v1`
and `combined-v1` already exist. Preserve their names and frozen results.
`combined-v1` reports 46/52 complete evaluation answers for combined navigation,
versus 41/52 broad fallback and 30/52 BM25 on the same worlds. These are supplied
results until a separately recorded rerun confirms them; cross-world historical
fractions are not paired comparisons.

Later memo and external studies change the hypothesis: selection cannot by
itself establish prose comprehension. `external-ami-memos-v2` reports zero of
twenty public sections admitted by the frozen parser and conservative
overblocking on associated synthetic tasks. Keep these limitations visible;
do not tune on the scored public sample and call it untouched generalization.

The new experiment in `experiments/python_dspy_preview` is a diagnostic bridge
over the existing fixed reader. Reused scored worlds and mock selections are
integration evidence only. A fresh selector evaluation still needs newly frozen
world/template-family splits, a configured real provider, explicit observation
budgets and unchanged-reader comparisons. Optimization follows that unoptimized
baseline; no GEPA/MIPRO run or model-weight training is implied here.

Textual agent syntax, Python AST kernels, real checkpoints, Windows/native
qualification, heterogeneous scheduling and autodiff retain their separate
later acceptance gates. The `.rfrk` grammar and ModelRuntime registry are unchanged.

## References

- [DSPy 3.4.1 custom engines](https://dspy.ai/3.4.1/tutorials/custom_lm_engines/)
- [DSPy 3.4.1 release](https://github.com/stanfordnlp/dspy/releases/tag/3.4.1)
- [Reviewed Lean/TVA/VisiLang and feature_vector extension stages](EXPERIMENT_INTEGRATION_REVIEW.md)
- [Fresh verification and stage status](PYTHON_PREVIEW_VERIFICATION.md)
