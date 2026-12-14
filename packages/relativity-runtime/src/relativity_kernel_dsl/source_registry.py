"""Explicitly pinned host registry and bounded scalar-source byte verification."""
from __future__ import annotations

from dataclasses import dataclass

from . import visilang_frontend as frontend
from .structured_runtime import SourceBinding
from ._workbench_io import (MAX_DOCUMENT, WorkbenchError, check_digest, digest, dumps,
                            fields, identifier, loads, name, read_under, relative_path,
                            require, text)

REGISTRY_SCHEMA = 'visilang.registry.v1'
SOURCE_SCHEMA = 'visilang.scalar-source.v1'
MAX_SOURCES = 1024
MAX_SOURCE_BYTES = 64 * 1024
MAX_TOTAL_SOURCE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class RegistryEntry:
    source: int
    source_id: str
    revision: str
    path: str
    sha256: str
    eligible: bool

    def __post_init__(self):
        identifier(self.source)
        name(self.source_id)
        name(self.revision)
        relative_path(self.path)
        check_digest(self.sha256)
        require(type(self.eligible) is bool, 'INVALID_ELIGIBILITY', 'registry eligibility must be Boolean')


def _parse_registry(raw):
    doc = loads(raw)
    fields(doc, ('schema', 'registry_id', 'revision', 'context', 'sources'))
    require(doc['schema'] == REGISTRY_SCHEMA, 'INVALID_SCHEMA', 'unsupported registry schema')
    name(doc['registry_id'])
    name(doc['revision'])
    item = doc['context']
    fields(item, ('schema', 'id', 'revision', 'destination', 'symbols'))
    require(item['schema'] == frontend.CONTEXT_SCHEMA, 'INVALID_SCHEMA', 'unsupported context schema')
    require(type(item['symbols']) is list and len(item['symbols']) <= frontend.MAX_SYMBOLS,
            'CONTEXT_LIMIT', 'context symbols must be a bounded list')
    symbols = []
    for symbol in item['symbols']:
        fields(symbol, ('declaration', 'sources'))
        require(type(symbol['sources']) is list, 'INVALID_CONTEXT', 'candidate sources must be an array')
        symbols.append(frontend.SymbolBinding(frontend.Declaration.from_json(dumps(symbol['declaration'])),
                                               tuple(symbol['sources'])))
    context = frontend.Context(item['id'], item['revision'], item['destination'], tuple(symbols))
    require(type(doc['sources']) is list and len(doc['sources']) <= MAX_SOURCES,
            'REGISTRY_LIMIT', 'sources must be a bounded array')
    entries, ids, identities, paths = [], set(), set(), set()
    for record in doc['sources']:
        fields(record, ('source', 'source_id', 'revision', 'path', 'sha256', 'eligible'))
        entry = RegistryEntry(**record)
        require(entry.source not in ids and entry.source_id not in identities and entry.path not in paths,
                'DUPLICATE_SOURCE', 'source integers, identities and paths must be unique')
        ids.add(entry.source)
        identities.add(entry.source_id)
        paths.add(entry.path)
        entries.append(entry)
    require(all(source in ids for symbol in context.symbols for source in symbol.sources),
            'UNREGISTERED_SOURCE', 'context references an unregistered source')
    return doc, context, tuple(sorted(entries, key=lambda entry: entry.source))


@dataclass(frozen=True)
class Registry:
    raw: str
    sha256: str

    def __post_init__(self):
        self.validated()

    def validated(self):
        require(type(self.raw) is str, 'INVALID_INPUT', 'registry raw input must be immutable text')
        raw = text(self.raw, MAX_DOCUMENT)
        check_digest(self.sha256)
        require(digest(raw.encode('utf-8')) == self.sha256, 'REGISTRY_PIN_MISMATCH', 'registry bytes differ from explicit host pin')
        return _parse_registry(raw)

    @property
    def context(self):
        return self.validated()[1]

    @property
    def entries(self):
        return self.validated()[2]


def load_registry(data, *, expected_sha256):
    """A digest must come from the host, never from the file being loaded."""
    return Registry(text(data, MAX_DOCUMENT), expected_sha256)


def _registry(value):
    require(type(value) is Registry, 'INVALID_REGISTRY', 'expected explicitly pinned Registry')
    return Registry(value.raw, value.sha256)


@dataclass(frozen=True)
class SourceSnapshot:
    source: int
    content: str


@dataclass(frozen=True)
class VerifiedSources:
    bindings: tuple[SourceBinding, ...]
    snapshots: tuple[SourceSnapshot, ...]
    report: dict


def _select(registry, sources):
    doc, _, entries = registry.validated()
    by_source = {entry.source: entry for entry in entries}
    if sources is None:
        sources = tuple(by_source)
    require(type(sources) is tuple and len(sources) <= MAX_SOURCES,
            'INVALID_SOURCE_SET', 'selected sources must be a bounded tuple')
    for source in sources:
        identifier(source)
    require(len(set(sources)) == len(sources), 'DUPLICATE_SOURCE', 'duplicate selected source')
    require(set(sources) <= set(by_source), 'UNREGISTERED_SOURCE', 'selected source is not registered')
    return doc, tuple(by_source[source] for source in sorted(sources))


def _verify_record(entry, content):
    content = text(content, MAX_SOURCE_BYTES)
    actual = digest(content.encode('utf-8'))
    require(actual == entry.sha256, 'SOURCE_HASH_MISMATCH', 'registered source bytes changed', source=entry.source)
    record = loads(content, MAX_SOURCE_BYTES)
    fields(record, ('schema', 'source_id', 'revision', 'value'))
    require(record['schema'] == SOURCE_SCHEMA, 'INVALID_SCHEMA', 'unsupported scalar source profile', source=entry.source)
    require(record['source_id'] == entry.source_id, 'SOURCE_ID_MISMATCH', 'source identity differs from registry', source=entry.source)
    require(record['revision'] == entry.revision, 'SOURCE_REVISION_MISMATCH', 'source revision differs from registry', source=entry.source)
    require(type(record['value']) is int and -(2**63) <= record['value'] <= 2**63 - 1,
            'INVALID_SCALAR', 'source value must be an exact signed64 integer', source=entry.source)
    binding = SourceBinding(entry.source, entry.source_id, entry.revision, actual, entry.eligible, record['value'])
    report = {'source': entry.source, 'source_id': entry.source_id, 'revision': entry.revision,
              'path': entry.path, 'sha256': actual, 'bytes': len(content.encode('utf-8')),
              'value': record['value'], 'eligible': entry.eligible, 'status': 'BYTES_VERIFIED'}
    return binding, report


def verify_snapshots(registry, snapshots, *, sources):
    """Revalidate raw snapshot contents. No saved binding/report is authoritative."""
    registry = _registry(registry)
    doc, entries = _select(registry, sources)
    require(type(snapshots) is tuple and len(snapshots) <= MAX_SOURCES,
            'INVALID_SNAPSHOTS', 'expected bounded snapshot tuple')
    by_source, total = {}, 0
    for snapshot in snapshots:
        require(type(snapshot) is SourceSnapshot, 'INVALID_SNAPSHOTS', 'expected SourceSnapshot')
        identifier(snapshot.source)
        require(snapshot.source not in by_source, 'DUPLICATE_SOURCE', 'duplicate snapshot source')
        require(type(snapshot.content) is str, 'INVALID_SNAPSHOTS', 'snapshot content must be text')
        raw = text(snapshot.content, MAX_SOURCE_BYTES)
        total += len(raw.encode('utf-8'))
        require(total <= MAX_TOTAL_SOURCE_BYTES, 'SOURCE_BUDGET', 'aggregate source snapshot bytes exceeded')
        by_source[snapshot.source] = SourceSnapshot(snapshot.source, raw)
    require(set(by_source) == {entry.source for entry in entries}, 'SNAPSHOT_SET_MISMATCH', 'snapshot set differs from resolved sources')
    bindings, records, owned = [], [], []
    for entry in entries:
        snapshot = by_source[entry.source]
        binding, report = _verify_record(entry, snapshot.content)
        bindings.append(binding)
        records.append(report)
        owned.append(snapshot)
    report = {'schema': 'relativity.source-verification/v1', 'status': 'BYTES_VERIFIED',
              'registry_id': doc['registry_id'], 'registry_revision': doc['revision'],
              'registry_sha256': registry.sha256, 'total_bytes': total, 'records': records,
              'eligibility_authority': 'HOST_PINNED_REGISTRY', 'truth': 'NOT_ESTABLISHED'}
    return VerifiedSources(tuple(bindings), tuple(owned), report)


def verify_sources(registry, source_root, *, sources=None):
    registry = _registry(registry)
    _, entries = _select(registry, sources)
    snapshots, total = [], 0
    for entry in entries:
        raw = read_under(source_root, entry.path, min(MAX_SOURCE_BYTES, MAX_TOTAL_SOURCE_BYTES - total))
        total += len(raw)
        snapshots.append(SourceSnapshot(entry.source, text(raw, MAX_SOURCE_BYTES)))
    return verify_snapshots(registry, tuple(snapshots), sources=tuple(entry.source for entry in entries))


__all__ = ('Registry', 'RegistryEntry', 'SourceSnapshot', 'VerifiedSources', 'load_registry',
           'verify_sources', 'verify_snapshots', 'REGISTRY_SCHEMA', 'SOURCE_SCHEMA')
