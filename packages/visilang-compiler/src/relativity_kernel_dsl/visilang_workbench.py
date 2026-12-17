"""Offline inspection, verified compilation, explicit evaluation and replay."""
from __future__ import annotations

from dataclasses import asdict
from importlib.resources import files

from . import visilang_frontend as frontend
from . import structured_runtime as runtime
from . import source_registry as registry_api
from ._workbench_io import (MAX_BUNDLE, WorkbenchError, check_digest, digest, dumps,
                            fields, loads, require, text)

BUNDLE_SCHEMA = 'relativity.visilang-replay.v1'
_BUNDLE_FIELDS = ('schema', 'source_text', 'registry_text', 'registry_sha256',
                  'snapshots', 'compile_report', 'runtime_result', 'implementation')
_IMPLEMENTATION_FILES = (
    'visilang_frontend.py', 'source_registry.py', 'visilang_workbench.py', '_workbench_io.py',
    'structured_runtime.py', '_experimental_v1/tva_visilang.py',
    '_experimental_v1/TVA.lean', '_experimental_v1/provenance.json',
)


def _implementation():
    root = files('relativity_kernel_dsl')
    return {name: digest(root.joinpath(name).read_bytes()) for name in _IMPLEMENTATION_FILES}


def _registry(value):
    require(type(value) is registry_api.Registry, 'INVALID_REGISTRY', 'expected explicitly host-pinned registry')
    return registry_api.load_registry(value.raw, expected_sha256=value.sha256)


def inspect_source(data):
    source = text(data)
    program = frontend.SourceProgram.from_json(source)
    declarations = []
    for edge in program.edges:
        parsed = frontend.parse_declaration(edge.source)
        declarations.append({'edge_id': edge.id, 'surface': parsed.surface, 'mode': parsed.mode,
                             'declaration': parsed.declaration.to_dict(),
                             'safe': frontend.render_declaration(parsed.declaration)})
    return {'schema': 'relativity.visilang-inspection/v1', 'status': 'PARSED',
            'execution': 'NOT_RUN', 'source_sha256': digest(source.encode('utf-8')),
            'program': program.to_dict(), 'declarations': declarations}


def resolve_source(data, *, registry):
    source, registry = text(data), _registry(registry)
    program = frontend.SourceProgram.from_json(source)
    _, context, entries = registry.validated()
    require((program.context_id, program.context_revision) == (context.context_id, context.revision),
            'CONTEXT_MISMATCH', 'requested context identity/revision differs from registry')
    require(program.destination == context.destination, 'DESTINATION_MISMATCH', 'destination is not admitted by registry context')
    # Build the exact lexical map once. No source bytes, values or runtime calls.
    mapping = {symbol.declaration.to_json(): symbol.sources for symbol in context.symbols}
    metadata = {entry.source: asdict(entry) for entry in entries}
    resolutions, blocked = [], False
    for edge in program.edges:
        declaration = frontend.parse_declaration(edge.source).declaration
        candidates = mapping.get(declaration.to_json(), ())
        status = 'UNRESOLVED' if not candidates else 'RESOLVED' if len(candidates) == 1 else 'AMBIGUOUS'
        blocked |= status != 'RESOLVED'
        resolutions.append({'edge_id': edge.id, 'surface': edge.source, 'declaration': declaration.to_dict(),
                            'status': status, 'candidates': list(candidates),
                            'records': [metadata[source] for source in candidates]})
    return {'schema': 'relativity.visilang-resolution/v1', 'status': 'BLOCKED' if blocked else 'READY',
            'execution': 'NOT_RUN', 'source_verification': 'NOT_CHECKED',
            'registry_sha256': registry.sha256, 'source_sha256': digest(source.encode('utf-8')),
            'resolutions': resolutions}


def _selected(source, registry):
    resolution = resolve_source(source, registry=registry)
    require(resolution['status'] == 'READY', 'UNRESOLVED_PROGRAM',
            'every edge requires exactly one context meaning', resolutions=resolution['resolutions'])
    return tuple(sorted({item['candidates'][0] for item in resolution['resolutions']}))


def _compile(source, registry, verified):
    compiled = frontend.compile_source(source, context=registry.context, bindings=verified.bindings)
    report = {'schema': 'relativity.visilang-compilation/v1', 'status': 'CANDIDATE', 'execution': 'NOT_RUN',
              'source': compiled.source, 'plan': loads(compiled.plan.to_json()),
              'frontend_receipt': loads(compiled.receipt.to_json()), 'registry_sha256': registry.sha256,
              'source_verification': verified.report}
    return compiled, report


def compile_registered(data, *, registry, source_root):
    source, registry = text(data), _registry(registry)
    verified = registry_api.verify_sources(registry, source_root, sources=_selected(source, registry))
    return _compile(source, registry, verified)[1]


def _evaluate(source, registry, verified, compiled, report):
    result = runtime.evaluate(compiled.plan, backend='exact-reference', bindings=verified.bindings)
    bundle = {'schema': BUNDLE_SCHEMA, 'source_text': source, 'registry_text': registry.raw,
              'registry_sha256': registry.sha256,
              'snapshots': [asdict(snapshot) for snapshot in verified.snapshots],
              'compile_report': report, 'runtime_result': loads(result.to_json()),
              'implementation': _implementation()}
    dumps(bundle)  # Enforce the output cap before returning or publishing anything.
    return bundle


def evaluate_registered(data, *, registry, source_root):
    """Explicit reference evaluation of freshly verified byte snapshots."""
    source, registry = text(data), _registry(registry)
    verified = registry_api.verify_sources(registry, source_root, sources=_selected(source, registry))
    compiled, report = _compile(source, registry, verified)
    return _evaluate(source, registry, verified, compiled, report)


def evaluation_summary(bundle):
    """Display a newly evaluated bundle; this helper does not authenticate input."""
    fields(bundle, _BUNDLE_FIELDS)
    require(bundle['schema'] == BUNDLE_SCHEMA, 'INVALID_SCHEMA', 'unsupported replay schema')
    return {'schema': 'relativity.visilang-evaluation/v1', 'status': 'EVALUATED',
            'backend': 'exact-reference', 'registry_sha256': bundle['registry_sha256'],
            'source_verification': bundle['compile_report']['source_verification'],
            'frontend_receipt': bundle['compile_report']['frontend_receipt'],
            'plan': bundle['compile_report']['plan'], 'result': bundle['runtime_result']}


def replay_bundle(data, *, expected_sha256, expected_registry_sha256, source_root=None):
    """Recompile and reevaluate saved inputs; optionally verify current sources.

    Host pins are explicit arguments. Saved plans, receipts and results are only
    comparison targets, never authority for execution, source access or bindings.
    """
    raw = text(data, MAX_BUNDLE)
    check_digest(expected_sha256)
    check_digest(expected_registry_sha256)
    require(digest(raw.encode('utf-8')) == expected_sha256, 'BUNDLE_PIN_MISMATCH', 'replay bytes differ from host pin')
    bundle = loads(raw, MAX_BUNDLE)
    fields(bundle, _BUNDLE_FIELDS)
    require(bundle['schema'] == BUNDLE_SCHEMA, 'INVALID_SCHEMA', 'unsupported replay schema')
    require(type(bundle['registry_text']) is str and type(bundle['source_text']) is str,
            'INVALID_SCHEMA', 'saved inputs must be text')
    require(bundle['registry_sha256'] == expected_registry_sha256,
            'REGISTRY_PIN_MISMATCH', 'saved registry pin differs from host pin')
    registry = registry_api.load_registry(bundle['registry_text'], expected_sha256=expected_registry_sha256)
    require(dumps(bundle['implementation']) == dumps(_implementation()),
            'IMPLEMENTATION_MISMATCH', 'replay implementation differs; migration is a separate operation')
    source = text(bundle['source_text'])
    selected = _selected(source, registry)
    require(type(bundle['snapshots']) is list and len(bundle['snapshots']) <= registry_api.MAX_SOURCES,
            'INVALID_SNAPSHOTS', 'saved snapshots must be a bounded array')
    snapshots = []
    for snapshot in bundle['snapshots']:
        fields(snapshot, ('source', 'content'))
        snapshots.append(registry_api.SourceSnapshot(snapshot['source'], snapshot['content']))
    verified = registry_api.verify_snapshots(registry, tuple(snapshots), sources=selected)
    compiled, report = _compile(source, registry, verified)
    # Compare canonical JSON, not Python equality (where True == 1).
    require(dumps(report) == dumps(bundle['compile_report']), 'COMPILE_MISMATCH', 'saved compilation differs from fresh lowering')
    runtime.StructuredResult.from_json(dumps(bundle['runtime_result']))
    if source_root is not None:
        current = registry_api.verify_sources(registry, source_root, sources=selected)
        require(current.snapshots == verified.snapshots, 'SOURCE_SNAPSHOT_MISMATCH', 'current source snapshots differ')
    fresh = _evaluate(source, registry, verified, compiled, report)
    require(dumps(fresh) == dumps(bundle), 'REPLAY_MISMATCH', 'saved artifact differs from deterministic re-execution')
    return {'schema': 'relativity.visilang-replay-result/v1', 'status': 'REPRODUCED',
            'mode': 'SAVED_SNAPSHOTS_VERIFIED' if source_root is None else 'CURRENT_SOURCES_MATCH',
            'current_sources': 'NOT_CHECKED' if source_root is None else 'VERIFIED',
            'bundle_sha256': expected_sha256, 'registry_sha256': expected_registry_sha256,
            'backend': 'exact-reference', 'plan': report['plan'], 'result': fresh['runtime_result'],
            'source_verification': verified.report}


__all__ = ('inspect_source', 'resolve_source', 'compile_registered', 'evaluate_registered',
           'replay_bundle', 'evaluation_summary', 'BUNDLE_SCHEMA')
