# DSPy VisiLang proposal experiment: deterministic stage

Experimental package `0.1.0a5`. This adds a separate proposal signature and
fixture-only DSPy adapter around the unchanged registry, frontend and exact
runtime. The existing evidence selector is not repurposed. No live model,
credential lookup, HTTP route, optimizer, training, evaluator or transport
admission is invoked by proposal generation or validation.

## Host inputs and authority

From the repository, with Python 3.12+ and the optional `[dspy]` extra installed:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=true python examples/visilang_proposal_example.py
LITELLM_LOCAL_MODEL_COST_MAP=true python experiments/visilang_proposal_preview/runner.py --output /tmp/visilang-proposal-report.json
```

The report path must be new. These commands use scripted local responses and
temporary synthetic source files. The runner explicitly evaluates accepted
candidates for its fixture comparisons; the smaller example only validates.
The dependency-free `validate_proposal` API also works without the DSPy extra.
See the [verification record](VISILANG_DSPY_PROPOSALS_VERIFICATION.md).

`visilang_proposal.ProposalRequest(task, allowed_symbols, max_edges=16,
allow_empty=False)` is a frozen host declaration. Symbols are a tuple of existing
`Declaration` lexical ASTs, at most 64 unique keys, selected from the pinned
registry context. Tasks are nonempty UTF-8 text up to 8 KiB. `max_edges` is 1..256.
The declaration has strict `to_json/from_json`, schema
`relativity.visilang-proposal-request/v1`, and contains no registry, bindings,
paths, credentials, executable objects or expected answer.

The registry is independently loaded with `source_registry.load_registry` and a
host-retained digest. The host chooses the source root. The adapter snapshots
request, budget and registry before calling the fixture. The model-visible input
contains task text, the selected lexical catalog (canonical safe spellings,
declarations, resolution state, candidate count and eligibility ceilings), and
context ID/revision, destination and edge constraints. It does not add raw source
records, scalar values, filesystem paths, source hashes or evaluator labels.
User task text is sent as supplied. Prompt instructions do not enforce authority;
the deterministic checks below do.

The DSPy signature has three string inputs, `task`, `catalog_json` and
`constraints_json`, and one string output, `proposal_json`. The output must be
strict JSON with exactly these fields:

```json
{"schema":"visilang.proposal.v1","decision":"propose","source":"A visilang.tva-source.v1 JSON document encoded as a string","explanation":"Brief proposal explanation"}
```

For `decision='abstain'`, `source` must be empty and explanation nonempty.
For `propose`, source must be nonempty. Explanation is at most 2 KiB; envelope and
candidate source are at most 64 KiB each. Extra/duplicate fields, invalid types,
floats and unknown profiles fail. Registry, eligibility, source values or tool
instructions cannot be supplied as additional authority fields.

## Validation and results

`validate_proposal(data, request, *, registry, source_root)` is dependency-free.
It parses the envelope and source, checks edge count/no-op policy and each
lexical reference against the host's selected subset, then calls the unchanged
workbench compilation path. That path checks exact context/destination,
unambiguous meanings, actual source bytes/revisions and registry eligibility.
Unknown or ineligible edges do not bypass these checks. Validation never evaluates.

Results are JSON-compatible dictionaries with schema
`relativity.visilang-proposal-result/v1`, `execution='NOT_RUN'`,
`intent='NOT_ESTABLISHED'`, request/registry hashes, `candidate_source`,
`explanation`, `compilation` and `diagnostic`:

- `CANDIDATE_VALIDATED`: compilation attached; source authority constraints pass.
- `ABSTAINED`: no candidate or compilation; the explanation is a model claim.
- `REJECTED`: invalid envelope/source or unauthorized candidate; no compilation.
- `OPERATIONAL_FAILURE`: call/dependency/budget/cancellation failure or unavailable,
  changed or invalid registered source; no compilation.

A syntactically valid but task-wrong proposal can be `CANDIDATE_VALIDATED`.
Fixture scoring compares its plan to an evaluator-only oracle separately.
No status proves interpretation, intent, truth or permission to execute. To run a
candidate later, the host explicitly uses the existing workbench evaluation path,
which rechecks source bytes. Saved result JSON never becomes an execution command.

## Pinned DSPy fixture adapter

`dspy_visilang_proposal.propose(request, *, registry, source_root, engine,
budget=ProposalBudget(), cancellation=None)` uses DSPy **3.4.1**, a fresh
`dspy.Predict` proposal module and `ChatAdapter(use_json_adapter_fallback=False)`.
Caching, retries, parser-repair fallback, tools and inherited callbacks/history
are disabled for this call. Importing the new modules, constructing declarations
or fixture engines, or loading their inert JSON does not import DSPy or call an
engine. The optional dependency is checked only at explicit invocation.

`FixtureProposalEngine(proposal_json, fixture_id='fixture-v1', raw_reply=None)`
returns a scripted local lm15 response. `raw_reply` supports negative formatting
fixtures. Other injected test engines must explicitly declare `fixture_id`,
`stateful=False` and synchronous `complete(Request)`. They are trusted host test
code, not a sandbox; metadata is not proof that arbitrary injected code is safe.
There is no default engine or live-provider factory in this stage.

`ProposalBudget(max_attempts=1, timeout_ms=30000, max_input_bytes=65536,
max_output_bytes=16384, max_tokens=1024)` is an inert frozen declaration with
strict serialization. Attempts are only 0 or 1; byte caps are 1..262144; timeout
is 1..60000 ms; token setting is 1..8192. Both application inputs and actual DSPy
message text/roles are byte-counted before engine invocation. Raw response bytes
are bounded before DSPy parsing. These byte counts are not tokenizer estimates.
The token setting is sent to the engine; scripted fixtures report token usage as
unknown rather than invent token/spend figures.

The result's `trace` records actual attempts, formatted-request and raw-response
hashes/byte counts, response model/finish reason, nullable token usage and observed
latency in integer milliseconds. Settings identify the pinned signature/adapter,
cache/retry policy and fixture. Failed parsing is still one actual attempt; blocked
pre-call budgets/cancellation record zero. No automatic corrective call occurs.
Synchronous timeout/cancellation is checked before/after the call and validation;
it detects late return but cannot forcibly interrupt arbitrary synchronous Python.
There is no async/thread wrapper or live-provider qualification claim.

## Deterministic experiment and interpretation

The separate `experiments/visilang_proposal_preview/` runner exercises real DSPy
formatting/parsing with scripted fixture responses. It uses newly authored local
scalar records and host registries; the original experiments are not loaded as
mutable fixtures. Fixture inputs and evaluator-only expected plans stay separate.
The runner explicitly evaluates admitted plans only for its known-answer test
comparison, outside the proposal API. No source or runtime contract is changed.

Report boundary outcomes and semantic-oracle agreement separately. Include an
admitted-but-task-wrong fixture as a control: its successful rejection-by-oracle
check must not be reported as semantic success by the proposer. These are
compatibility and authority-boundary fixtures, not model quality, generalization,
retrieval gain, optimization or a benchmark of natural-language understanding.
Latency is observed and may vary; scripted decisions and canonical plans are the
deterministic parts. Token use and provider spend remain unknown/not applicable.

Before a later live trial: select one explicit provider/model revision, freeze
fresh development/final cases and observation/spend budgets, add a separately
qualified transport, and retain this deterministic suite unchanged. A future
proposal engine cannot receive source authority or auto-execution through prompts.
