# Exact TVA and local feature_vector runtime adapters

Experimental Python API, `0.1.0a2`, 31 October 2026. These adapters implement the
two reviewed runtime seams while preserving the original experiments. They do
not lower through the numerical SDK's i32/u32/f32 arrays or expand `.rfrk` syntax.

## Install and try

Python 3.12 or newer:

```sh
python -m pip install .
python examples/structured_runtime_example.py

python -m pip install '.[feature_vector]'
python examples/feature_vector_transport_example.py
```

The exact runtime needs only the standard library. Importing either adapter
does not import cryptography, NumPy, DSPy, SDL or a Lean toolchain. Transport
endpoint construction requires exactly `cryptography==50.0.2` and Python binary64
floats. Its example uses an ephemeral random key and temporary local state;
it makes no network/model call and retains no key. `sdk.capabilities()` lists the
separate entry points and reports whether the optional transport dependency is
available. It does not make them numerical `sdk.execute` backends.

## Exact structured runtime

Import `relativity_kernel_dsl.structured_runtime`:

```python
from relativity_kernel_dsl.structured_runtime import (
    Edge, Program, SourceBinding, StructuredPlan, evaluate,
)

binding = SourceBinding(
    source=1, source_id='fixture:scalar', revision='r1',
    sha256='0' * 64, eligible=True, value=2**63 - 1,
)  # Synthetic provenance declaration; the host owns this binding.
plan = StructuredPlan(Program(8, (
    Edge(1, 1, True, 1, binding.value),
    Edge(2, 1, True, 1, binding.value),
)))
result = evaluate(plan, backend='exact-reference', bindings=(binding,))
assert (result.total, result.count) == (18446744073709551614, 2)
```

The profile is specifically `tva.message-int.v1`: one scalar feature at one
destination; signed64 input values; ordered unique edge IDs; repeated-source
multiplicity with consistent source values. IDs are integers from 0 to
`2**31 - 1`, with at most 1,000,000 edges and 64 MiB JSON. Sums use unbounded
Python integer arithmetic. Normalization returns an exact unreduced
`numerator=total`, `denominator=max(count,1)` pair, never float division.
`valid=count>0` distinguishes a valid zero sum from absent known evidence.

The frozen transport-polarity field maps aligned/opposed/unknown to `+1/-1/0`.
Unknown and ineligible edges contribute zero **total and count**. This is the
mapping of this versioned field, not a universal meaning for every ternary
field, evidence class, time state or glyph. Unknown profiles fail closed.

`SourceBinding` supplies the host-owned scalar and eligibility for each source,
plus exact source ID, revision and SHA-256 declaration. Bindings must uniquely
and exactly cover referenced sources. An edge cannot invent a different scalar
or increase host eligibility. The adapter validates this relationship but does
not read/authenticate the source bytes or establish truth. A model-generated
plan is a candidate; the host must obtain bindings independently of that model.

`StructuredPlan.to_json/from_json` exchanges the canonical program only; it
never loads source bindings as authority. `to_tokens/from_tokens` exchanges the
separate exact `visilang.tva-message.v1` glyph JSON profile. Duplicate keys,
coerced/Boolean integers, floats, glyph aliases and extra fields are rejected.
Program and token hashes remain distinct; edge order and multiplicity remain
identity-bearing. Original experiment objects can cross the package boundary
through these serializations; separately imported Python classes are not
assumed interchangeable.

Results serialize through `StructuredResult.to_json/from_json`. Consistent
loading does not attest a receipt's origin. Receipts identify canonical program,
token, host bindings, packaged codec, proof source and provenance manifest. Each
call checks the packaged codec/proof hashes. `proof_check_status` is explicitly
`NOT_RUN_THIS_CALL`: execution does not invoke Lean, prove the Python parser or
attest a new model-authored interpretation. The exact formal model's proof is
separate from Python/runtime observations.

Evaluation owns snapshots and mutates no caller plan, bindings, model or store.
Its synchronous cancellation check runs before and after computation, not inside
each loop iteration; input caps are not an OS resource sandbox. Unsupported
backends are rejected without native or f32 fallback.

## FeatureVector transport and host admission

Import `relativity_kernel_dsl.feature_vector_transport`. `policy_for` binds an expected
plan, host bindings, feature_vector ID/revision/context and a canonical-program byte cap:

```python
from relativity_kernel_dsl.feature_vector_transport import policy_for
from relativity_kernel_dsl.structured_runtime import Edge, Program, SourceBinding, StructuredPlan

# A small fixture within the narrower transport profile.
bindings = (SourceBinding(1, "fixture:scalar", "r1", "0" * 64, True, 7),)
feature_vector_plan = StructuredPlan(Program(8, (Edge(1, 1, True, 1, 7),)))
policy = policy_for(
    feature_vector_plan, feature_vector_id='example', revision=1, context='local-stream',
    bindings=bindings, max_program_bytes=65536,
)
```

The transport preserves the narrower **existing** `feature_vector.v1` payload: at most
256 edges, absolute input values at most 1,000,000; feature_vector ID/context use 1–64
ASCII identifier characters; revision is 0 through `2**31-1`. Full plaintext
is limited to 128 KiB and outer envelope to 192 KiB. A plan valid for the broader
exact runtime can therefore be rejected by this narrower transport profile.

Construct `RuntimeSender` and `RuntimeReceiver` with a caller-owned `state_path`
and keyword arguments `key`, `key_id`, `sender`, `recipient`, `context` and
explicit `create=True` only for initial provisioning. Defaults reopen existing
intact state. Keys must be fresh 32-byte directional secrets assigned exclusively
to one sender counter; no automatic key creation, loading, exchange, rotation,
state cloning or rollback recovery is implemented. Endpoint objects refuse
serialization and never export a key in a receipt.

`sender.seal(plan, policy=policy)` returns immutable token bytes and a receipt.
`receiver.open(token, policy=policy)` returns detached canonical feature_vector and
float64 feature dictionaries, an exact structured result and an admission receipt.
Use the complete runnable example for synthetic provisioning and teardown.

The receiver performs:

1. Bounded strict envelope parsing and authentication of the pinned v1 peer,
   key-ID, context and sequence header.
2. Payload/schema validation and recomputation of both full binary64 harmonic
   spectra under the original absolute `1e-7` tolerance.
3. Host-policy checks for exact feature_vector ID/revision/context/program digest,
   source scalar/eligibility bindings and canonical-program byte budget.
4. The **unchanged original receiver** authenticates those same immutable token
   bytes again and atomically admits the unseen sequence to its replay store.

The deliberate bounded second decryption preserves the original transaction
implementation. Policy rejection, malformed data, tampering and feature mismatch
do not consume a replay slot. Concurrent duplicate deliveries still have one
winner. State persists across reopen; capacity is 4,096 admissions with no eviction.

The wire does **not** contain the external source map. A successful receipt labels
that provenance `receiver_host_policy`, while sealing labels it
`sender_host_policy`. These may legitimately differ between hosts. The envelope
authenticates the exact structured payload and configured context; it does not
cryptographically attest an external revision/hash map or confer tool authority.
Cross-host source-map agreement requires a separately designed payload/stream
policy contract, not a silent reinterpretation of v1 context.

The source/reader 4,096-byte caps in the retrieval pilot are separate application
budgets. `max_program_bytes` bounds structured JSON, not evidence text. Applications
resolving source IDs to text must independently enforce eligibility and reader
budgets after resolution; these APIs do not feed feature_vectors into the text reader.

## Stateful outcomes, cancellation and retry ownership

Both endpoints are synchronous. There is no automatic retry, background thread
wrapper or application tool execution. Cancellation is honored until entry to
the original stateful `Sender.seal` / `Receiver.open` operation. Once entered,
a late event cannot roll back a counter reservation or admission; success returns
its committed receipt. This cutoff precedes the SQLite commit itself.

The sender reserves its sequence before encryption; a later failure can consume
that sequence. The receiver commits replay admission before returning; a crash
can therefore lose delivery while preventing a second admission. This is
at-most-once local admission, not exactly-once application processing.
`TransportError` records `code`, `phase`, `mutation_possible` and
`automatic_retry=False`. Unknown state/return failures are explicitly uncertain.
Callers must reconcile their own lifecycle rather than repeat an uncertain
stateful operation as a text request. No live endpoint is a stateless DSPy provider.

## Source custody and limits

The package contains the exact original TVA codec and Lean proof source.
The feature_vector feature and envelope copies differ only in package-relative imports.
`_experimental_v1/provenance.json` records both original and packaged hashes and
the precise adjustment. All original experiment files and evidence remain
unchanged. Numerical and crypto behavior are covered by both new adapter tests
and the unchanged original test suites redirected to the packaged implementations
in separate temporary copies.

Float64 features remain derived views: no identity, permission, proof verdict
or exact source is reconstructed from them. The preserved harmonic study found
no retrieval advantage. Exact TVA proofs do not cover float32 GPU lowering,
float64 transform accuracy, JSON parsing, encryption or arbitrary-language
semantics. Windows state/ACL behavior, distributed replay, malicious state
rollback/cloning, key compromise and production key management remain unqualified.

See [verification](RUNTIME_ADAPTERS_VERIFICATION.md) and the earlier
[integration review](EXPERIMENT_INTEGRATION_REVIEW.md).
