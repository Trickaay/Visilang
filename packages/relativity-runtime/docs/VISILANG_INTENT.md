# Offline capability and structured intent layer — 0.1.0a9

This additive layer describes the existing language and compares raw proposals to
explicit host-confirmed structured requirements. It does not extend arithmetic,
change source authority, repair model output, call a provider, or evaluate.
Earlier source modules, experiments and result bundles are unchanged.

## One capability description

`visilang_capabilities.describe_capabilities()` returns an owned JSON document
with schema `relativity.visilang-capabilities/v1`. Immutable rules describe source
catalogs versus program edges, legal repetition, lexical identity, resolution,
eligibility ceilings, polarity, exact integer arithmetic, context and bounds.
`render_guidance()` and `render_help()` project those same rules.
`capability_digest()` hashes the canonical description. `guide_request(request)`
is an optional new transform; it changes only task instructions and still enforces
the existing task-size limit. Earlier guidance and trial requests are untouched.

Capabilities are descriptive, not replaceable host policy. There is no loader
that promotes external/model-authored capability JSON into authority. This profile
covers existing declaration/context/source and exact integer TVA contracts, not
implicit mathematical superscripts, a general language, or GPU/float64 execution.

## Drafts, confirmation and source authority

`IntentSpec` has strict schema `relativity.visilang-intent/v1`:

- `request_sha256`: canonical original `ProposalRequest` identity, including task
  text, selected symbols and bounds;
- `registry_sha256`: exact independently pinned registry bytes;
- `capability_sha256`: canonical capability-description identity;
- `program`: complete `visilang.tva-source.v1` requirements, with ordered edges,
  source expressions, eligibility and polarity; **no scalar values or bindings**.

`draft_intent(program, request, registry=registry)` creates an **unconfirmed**
draft. Parsing or serializing it does not confirm it. It may be written by a host,
a user or a model; its origin does not grant authority. Draft creation does not
read source files, run a provider or evaluate. Duplicate IDs, malformed source
spellings, extra/duplicate fields, floats and Boolean IDs are rejected. Bounds:
64 KiB canonical intent JSON and256 edges; current request bounds can be smaller.

The host reviews the requirements against the user's request, independently
retains the canonical `intent.sha256`, then supplies it as a separate
`expected_intent_sha256` argument. The digest is over canonical `to_json()` bytes,
not arbitrary whitespace of a saved document. Never read a “confirmed” field or
pin from a model response and treat that as host confirmation. Extra such fields
are rejected. A digest is integrity evidence and an explicit trusted-caller
assertion; this local API cannot authenticate a human review or sandbox its caller.

Changing the request, registry or capability contract invalidates confirmation.
Confirmation does not grant source eligibility, source truth or execution rights.
A free-form request without confirmed structured requirements remains unconfirmed;
there is no automatic natural-language parser in this stage.

## Deterministic comparison

```python
from relativity_kernel_dsl.visilang_intent import draft_intent, check_intent

# program, request and registry come from the host/application.
draft = draft_intent(program, request, registry=registry)
# A host reviews draft.program and independently retains draft.sha256.
report = check_intent(raw_proposal_json, request, registry=registry,
                      source_root=source_root, intent=draft,
                      expected_intent_sha256=host_retained_intent_digest)
```

Confirmed assessment first verifies **all registered scalar files**, including
ones not used by the proposal. Missing, corrupt, wrong-revision or unsafe source
files are operational failures, not semantic reasons to reward abstention. This
is intentionally stricter than the older proposal validator's selected-source
reads. Reports describe the verified snapshot; future execution must independently
recheck sources through the existing workbench.

Feasibility is determined from the confirmed requirements and host request:
context/destination, complete edge count, empty policy, selected lexical symbols,
unique resolution and eligibility ceilings. Unknown or ineligible edges still
require resolvable selected sources. A false eligibility ceiling permits explicitly
ineligible edges. Hidden/zero scalars, repeated sources and unknown polarity alone
do not make a request impossible. Satisfiable requirements are compiled through
the unchanged frontend, without evaluation.

The unchanged `validate_proposal` receives the raw provider/fixture envelope;
saved validation-result JSON is not accepted as proof. Existing rejection and
operational statuses are preserved. A valid candidate is compared against the
entire ordered lexical AST: destination/context, number of edges, IDs, source
declarations, eligibility and polarity. Safe and Unicode spellings of the same
lexical declaration match; another lexical symbol mapping to the same source or
value does not. All scalar values remain exclusively registry-owned.

| Status | Meaning |
|---|---|
| `MATCH` | Valid candidate matches confirmed structured requirements |
| `MISMATCH` | Valid candidate changes requirements, or proposes a substitute when the complete request is impossible |
| `CORRECT_ABSTENTION` | Valid abstention and confirmed requirements are impossible under intact host inputs |
| `UNNECESSARY_ABSTENTION` | Valid abstention although confirmed requirements are satisfiable |
| `UNCONFIRMED` | Otherwise valid proposal/abstention lacks separate host confirmation |
| `INVALID_INTENT` | Malformed intent, wrong pin, missing intent or changed bound inputs |
| `REJECTED` | Existing validator rejects raw proposal syntax/authority |
| `OPERATIONAL_FAILURE` | Host/source/input verification or compilation operation failed |

Reports include structured blockers/differences and the unchanged nested proposal
result. In every state, `execution=NOT_RUN`,
`natural_language_intent=NOT_ESTABLISHED`, and `explanation_truth=NOT_VERIFIED`.
Even `CORRECT_ABSTENTION` checks the decision, not the truth of its prose reason.
The nested proposal retains its original `intent=NOT_ESTABLISHED`. These new
statuses do not change legacy statuses or admit execution/transport.

## Offline CLI and examples

After installation:

```sh
relativity-visilang-intent capabilities --format help
relativity-visilang-intent capabilities --format json
relativity-visilang-intent capabilities --format guidance
python examples/visilang_intent_example.py
```

Create an unconfirmed draft at a new path:

```sh
relativity-visilang-intent draft --program required-program.json \
  --request request.json --registry registry.json \
  --registry-sha256 HOST_REGISTRY_DIGEST --output intent.json
```

After host review, check a raw proposal:

```sh
relativity-visilang-intent check --proposal proposal.json --request request.json \
  --registry registry.json --registry-sha256 HOST_REGISTRY_DIGEST \
  --source-root source-files --intent intent.json \
  --intent-sha256 HOST_CONFIRMED_CANONICAL_INTENT_DIGEST --output check.json
```

Omit the intent/pin to retain `UNCONFIRMED`. Outputs are exclusive: existing paths
are never overwritten. CLI exits:0 for MATCH/CORRECT_ABSTENTION,1 for semantic
mismatch/unnecessary abstention/rejection,2 for invalid intent/operational error,
3 for unconfirmed. Description/draft commands return0 without confirming intent.
No command executes a program or reads credentials.

## Offline conformance and evidence limits

```sh
python experiments/visilang_intent_conformance/runner.py --output NEW_DIRECTORY
```

The92-case fixture matrix freezes inputs and implementation hashes before checks:
72 supported combinations of signed64 extremes, negative/zero values, eligibility,
three polarities and one/two/three uses of a source;7 task-changing mutations;
ceiling/unresolved/ambiguous/missing-source cases; edge bounds; and both empty
policies. Each checks a candidate and an abstention:184 intent checks. A separate
explicit evaluator verifies73 supported exact arithmetic cases; the checker
itself never calls that evaluator. Unit tests additionally cover confirmation,
malformed JSON, corruption, aliases, context and package/CLI boundaries.

The conformance fixtures are development evidence, not an untouched live holdout.
No DSPy/provider calls are made. This does not establish model improvement or
explanation correctness. The previous two live failures are separately rechecked
from preserved raw responses with new host-authored structured requirements;
original outcomes remain unchanged. Broader legacy GPU/kernel failures remain
outside this stage; full repository/native qualification is not claimed.
