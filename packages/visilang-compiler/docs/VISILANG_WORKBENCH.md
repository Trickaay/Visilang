# Offline VisiLang workbench and source registry

Experimental `0.1.0a4`. This layer adds offline inspection, resolution, compilation,
explicit evaluation, source verification and replay around the unchanged v1
frontend and exact runtime. No provider, router, network, feature_vector admission or
numerical backend runs implicitly. Original experiments remain unchanged.

## Trust and source contract

The host selects a registry and supplies its expected **raw-file SHA-256** outside
that file. `--registry-sha256` is required for every registry-consuming command.
A matching hash pins the selected bytes; it does not identify the author, verify
truth, or grant permission. Review the registry's context and eligibility choices
before recording its digest. Never take a model-provided digest as host approval.
No trust database, automatic approval, key access or global configuration is used.

Registry JSON (`visilang.registry.v1`) has exactly:

```json
{"schema":"visilang.registry.v1","registry_id":"demo","revision":"r1","context":{"schema":"visilang.tva-context.v1","id":"demo","revision":"r1","destination":7,"symbols":[{"declaration":{"schema":"visilang.declaration.v1","base":"memory","suffix":"ctx","modifier":"verified"},"sources":[1]}]},"sources":[{"source":1,"source_id":"fixture:memory","revision":"r1","path":"memory.json","sha256":"REPLACE_WITH_RAW_SOURCE_SHA256","eligible":true}]}
```

Registry IDs, source identities and revisions are nonempty exact text of at most
512 UTF-8 bytes. All candidate source IDs in the context must be registered. Source integers,
source identities and paths must be unique. Source IDs/revisions remain exact
strings; no alias or revision fallback occurs. Missing meanings and multiple
candidates remain visible in resolution and block compilation. Registry JSON is
strict: duplicate/extra keys, invalid versions, floats and coerced types fail.

Each source is an explicitly typed scalar record (`visilang.scalar-source.v1`):

```json
{"schema":"visilang.scalar-source.v1","source_id":"fixture:memory","revision":"r1","value":9223372036854775807}
```

The workbench reads a bounded snapshot of the actual file, checks its byte hash,
then checks exact source ID/revision and signed64 integer value. It constructs the
existing `SourceBinding` from these checked bytes and the **registry's** eligibility
ceiling. Source text cannot declare eligibility. Arbitrary prose is not converted
to a scalar; extraction from prose is a separate future contract. Hash agreement
establishes byte identity, not truth or eligibility.

Paths are portable relative components beneath an explicit `--source-root`.
Each path component starts with an ASCII letter or digit and contains only ASCII
letters, digits, dot, underscore or hyphen (at most 128 characters). Absolute
paths, `.`/`..`, backslashes and registry-controlled symlink traversal are rejected.
The explicit host-selected root itself is resolved once and may be a root alias;
its opened directory descriptor then anchors every registry path component. Reads use
directory-relative no-follow file descriptors and accept only regular files;
FIFO/device/directory inputs fail. No snapshot follows a path obtained from a
source record. Each opened file is bounded and checked for observed change during
reading. This is a set of hash-pinned byte snapshots, not a globally atomic
filesystem transaction or protection against a compromised OS.

## Commands

After `python -m pip install .`, use `relativity-visilang` or
`python -m relativity_kernel_dsl.visilang_cli`:

```text
inspect SOURCE
inspect-token TOKEN
resolve SOURCE --registry REGISTRY --registry-sha256 DIGEST
verify-sources --registry REGISTRY --registry-sha256 DIGEST --source-root ROOT
compile SOURCE --registry REGISTRY --registry-sha256 DIGEST --source-root ROOT
evaluate SOURCE --registry REGISTRY --registry-sha256 DIGEST --source-root ROOT [--bundle NEW_FILE]
replay BUNDLE --bundle-sha256 DIGEST --registry-sha256 DIGEST [--source-root ROOT]
```

`inspect` shows the parsed source, lexical AST and canonical safe spelling without
loading a registry. `inspect-token` inspects one declaration. `resolve` shows every
edge's candidates and registry metadata without reading source files or executing
anything. A blocked resolution exits 2 and still reports all candidates. Source
content verification is explicitly `NOT_CHECKED` at that stage. `READY` means all
meanings are unique, not that source bytes or requested eligibility have passed.

`verify-sources` checks all registry records. `compile` verifies only the uniquely
resolved source subset, then produces the unchanged exact candidate plan and
frontend receipt. `evaluate` repeats those checks and explicitly calls only
`backend='exact-reference'`. Unknown/ineligible edges still require valid source
records. Eligibility, exact integer totals and rational normalization retain
their existing contracts. Compilation never calls the evaluator.

Success emits JSON on stdout. Errors emit structured JSON on stderr and exit 2;
CLI usage errors also exit 2. No traceback or repair fallback is used for expected
input/filesystem failures. Output includes stage and verification status so a
parsed, resolved, compiled and evaluated object cannot be confused.

Without `--bundle`, evaluation creates no file. With it, the workbench writes a
complete replay artifact atomically to a **new** regular file, refuses replacement
of any existing path and prints its digest. No implicit parent-directory creation.
The artifact includes raw source program, pinned registry and the selected raw
source records, so it contains their contents. It records no credentials or live
state. CLI output is a summary; `--bundle` is the explicit preservation operation.

## Replay contract

Replay requires an independently retained expected bundle digest **and** registry
digest. Neither is learned from the artifact itself. The saved inputs, source
snapshots, context, compile report, exact result and implementation hashes are
validated and reconstructed before comparison. The bundle's plan/result is never
executed as authority: the frontend recompiles the raw program against the pinned
registry and verified scalar snapshots, then the exact reference runtime reruns.
Every recorded compile/result field must match the fresh computation.

Default replay uses saved snapshots and reports `SAVED_SNAPSHOTS_VERIFIED` plus
`current_sources=NOT_CHECKED`; it needs no original root and makes no claim that
current files still exist or match. With explicit `--source-root`, it additionally
verifies the current selected files against the same pinned hashes/revisions and
reports `CURRENT_SOURCES_MATCH`. Missing/changed current files fail that mode;
there is no fallback to frozen snapshots after failure.

The replay payload is deterministic and records implementation hashes, including
the frontend, workbench, registry, shared I/O helpers, exact runtime, codec, proof
and provenance manifest. A different implementation fails closed; migrating old
replays requires a separately specified comparison. This is deterministic local
reproduction, not proof of original execution, source truth, global freshness or
an approval signature. No transport replay-store mutation is involved.

## Python API

`source_registry` provides `load_registry(data, *, expected_sha256)` and
`verify_sources(registry, source_root, *, sources=None)`. `sources=None` checks all
registered records; an explicit unique tuple selects a subset. A verified result
exposes `.bindings`, `.snapshots` and `.report`. Snapshots contain source integer
and original UTF-8 content. Registry and verified values are validated and copied
at consumption boundaries; saved claims are not accepted as source authority.

`visilang_workbench` provides:

- `inspect_source(data) -> dict`
- `resolve_source(data, *, registry) -> dict`
- `compile_registered(data, *, registry, source_root) -> dict`
- `evaluate_registered(data, *, registry, source_root) -> dict` (replay payload)
- `replay_bundle(data, *, expected_sha256, expected_registry_sha256, source_root=None) -> dict`
- `evaluation_summary(bundle) -> dict`

Shared `_workbench_io` supplies `WorkbenchError` with `.code`, `.message` and
`.details`, strict `loads`, canonical `dumps`, `digest(bytes)`, bounded
`read_file(path, limit)` and `write_new(path, bytes)`. It is internal support, not
an alternate runtime contract. CLI inputs use 1 MiB program/registry limits and
32 MiB replay limit. Scalar records are at most 64 KiB each, with at most 4 MiB
consumed per verification; registries contain at most 1,024 records. All numbers
are exact integers; no float coercion or silent truncation occurs.

Directory-relative no-follow reads require the corresponding OS capabilities;
unsupported hosts fail explicitly. Current qualification is macOS. Windows/Linux
and concurrent hostile filesystem replacement beyond the documented snapshot
checks remain separate gates. See the verification record and runnable example.

## Try the complete synthetic workflow

```sh
python examples/visilang_workbench_example.py --directory /tmp/visilang-demo
```

Choose a new directory. The example creates source, registry and replay JSON,
checks every stage, and prints independently retained registry/bundle digests.
Without `--directory`, it uses and removes a temporary directory. These are
host-authored synthetic fixtures, not approval of an imported registry.

Use the printed digests in the following commands (replace the uppercase values):

```sh
relativity-visilang inspect /tmp/visilang-demo/source.json
relativity-visilang resolve /tmp/visilang-demo/source.json --registry /tmp/visilang-demo/registry.json --registry-sha256 REGISTRY_DIGEST
relativity-visilang compile /tmp/visilang-demo/source.json --registry /tmp/visilang-demo/registry.json --registry-sha256 REGISTRY_DIGEST --source-root /tmp/visilang-demo
relativity-visilang replay /tmp/visilang-demo/replay.json --bundle-sha256 BUNDLE_DIGEST --registry-sha256 REGISTRY_DIGEST
```

Add `--source-root /tmp/visilang-demo` to replay to check current records too.
See [verification](VISILANG_WORKBENCH_VERIFICATION.md) for checks and limits.
