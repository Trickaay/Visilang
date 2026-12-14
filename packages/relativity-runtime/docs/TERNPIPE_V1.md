# TernPipe reference v1 — preview a18

Two immutable computation rails, **A and B**, followed by explicit reconciliation. This optional additive API preserves all previous executor and numeric contracts. It borrows the scheduling separation/overlap idea from [DeepSeek DualPipe](https://github.com/deepseek-ai/DualPipe/blob/main/README.md); it does not implement DualPipe's bidirectional GPU training schedule, gradient machinery or performance claims.

`ternpipe_v1` provides canonical bounded plans, exact scope and input pins, READ_ONLY effects, serial/two-worker execution and explicit joins. Generic callbacks are trusted host code. A plan is inert; content hashes do not confer capability or prove execution. Domain adapters own eligibility and output schema checks.

`ternpipe_pipeline_v1` wraps the existing `visilang_pipeline_run_v1` API:

```python
from relativity_kernel_dsl import ternpipe_v1 as T, ternpipe_pipeline_v1 as D

# left/right are separately drafted existing PipelineRunRequestV1 objects.
requests = (left, right)
scope = dict(session='local', task='compare', turn='1', revision='r1')
plan = D.make_plan(requests, scope, 'EXACT_BYTES_V1')  # inert
selected_plan = T.sha(plan)  # host retains this selection independently
result = D.execute(plan, requests, expected_plan=selected_plan, scope=scope)
again = D.replay(result.document, expected_replay=T.sha(result.document),
                 expected_plan=selected_plan, scope=scope)
assert result.document == again.document
```

Both original run requests are semantically checked before either dispatches. Total declared step allowance is capped at 1,000,000 across the pair; each request is capped at 2 MiB, each resulting inner replay at 4 MiB, outer canonical data at 16 MiB. A post-execution output-size failure is INCOMPLETE, never a success. Existing per-pipeline stage and budget checks still apply.

Inner snapshot, receipt and replay bytes are base64-retained exactly; they are not reformatted. The join compares original output snapshot bytes, including their type/layout representation. Different request IDs can agree on the same output. No floating-point tolerance, reassociation, new numeric coercion or cross-layout equivalence is introduced. Existing exact integer/float64 adapters remain unchanged; this wrapper's current concrete path is the existing layout32 pipeline request API.

`EXACT_BYTES_V1`: AGREEMENT or CONFLICT only when both rails complete successfully with matching declared output types. `COLLECT_PAIR_V1`: PAIRED, without an equivalence claim. Any rail error remains visible and produces INCOMPLETE. Failed tool exceptions are represented by a bounded generic error; no retry occurs.

Replay is explicit historical re-execution, not passive loading or current authorization. The caller supplies an independently retained plan pin and scope. Rehashed tampering with saved outputs/receipts is rejected by complete regenerated comparison. This does not defend against a compromised host changing all selected inputs and pins, and two agreeing calculations are not two independent evidence sources.

The optional `mode='threads'` starts at most two independent workers and preserves canonical A/B output order. It provides no hard deadline, cancellation guarantee, distributed transport, GPU utilization claim or performance qualification.
