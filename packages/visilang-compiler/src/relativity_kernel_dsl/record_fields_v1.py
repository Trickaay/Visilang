"""Opt-in typed record declarations over the unchanged LayoutIR-v1 ABI.

This storage frontend is separate from the VisiLang evidence language and the
kernel grammar. It neither executes kernels nor changes experimental numeric
profiles. Only the explicit layout32-v1 profile is admitted.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
from types import MappingProxyType

from . import ast_nodes as A
from . import _ir_model as M
from .typed_ir import lower_module, dump_module, validate_module
from .layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, ResolvedLayoutDomainsV1,
    StandaloneFieldV1, StaticExtentV1, resolve_layout_domains_v1,
)
from .layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, PhysicalLayoutPlanV1,
    plan_physical_layout_v1,
)
from .layout_transform_v1 import pack_layout_v1, unpack_layout_v1

MAX_RECORDS = 16384
MAX_MEMBERS = 16
MAX_STORAGE_BYTES = 16 * 1024 * 1024
PROFILE = 'layout32-v1'
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}\Z')
_TYPES = ('i32', 'u32', 'f32', 'vec2', 'vec3', 'vec4')


class RecordErrorV1(ValueError):
    """Invalid declaration, value, bounds, or serialized record storage."""


@dataclass(frozen=True, slots=True)
class RecordMemberV1:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class RecordSchemaV1:
    name: str
    members: tuple[RecordMemberV1, ...]
    numeric_profile: str = PROFILE


@dataclass(frozen=True, slots=True)
class RecordValueV1:
    schema_sha256: str
    values: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class RecordPlanV1:
    schema: RecordSchemaV1
    extent: int
    layout: str
    module: M.IRModule
    logical: LayoutIRModuleV1
    resolved: ResolvedLayoutDomainsV1
    physical: PhysicalLayoutPlanV1


@dataclass(frozen=True, slots=True)
class PackedRecordsV1:
    schema: RecordSchemaV1
    extent: int
    layout: str
    buffers: tuple[tuple[str, bytes], ...]


def canonical_json_v1(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('ascii')


def validate_schema_v1(schema: RecordSchemaV1) -> None:
    if (type(schema) is not RecordSchemaV1 or type(schema.name) is not str
            or not _NAME.fullmatch(schema.name) or type(schema.numeric_profile) is not str
            or schema.numeric_profile != PROFILE or type(schema.members) is not tuple
            or not 1 <= len(schema.members) <= MAX_MEMBERS):
        raise RecordErrorV1('invalid record schema or unsupported numeric profile')
    seen = set()
    for member in schema.members:
        if (type(member) is not RecordMemberV1 or type(member.name) is not str
                or not _NAME.fullmatch(member.name) or member.name in seen
                or type(member.type) is not str or member.type not in _TYPES):
            raise RecordErrorV1('invalid, duplicate, or unsupported record member')
        seen.add(member.name)


def parse_record_v1(source: str) -> RecordSchemaV1:
    """Parse one record, four-space member indentation, no executable Python."""
    if type(source) is not str or len(source) > 8192:
        raise RecordErrorV1('record source must be a string of at most 8192 characters')
    lines = source.splitlines()
    if not lines or not (header := re.fullmatch(r'record ([A-Za-z_][A-Za-z0-9_]{0,63}):', lines[0])):
        raise RecordErrorV1('expected record Name:')
    members = []
    for line in lines[1:]:
        match = re.fullmatch(r'    ([A-Za-z_][A-Za-z0-9_]{0,63}): (i32|u32|f32|vec2|vec3|vec4)', line)
        if match is None:
            raise RecordErrorV1('expected an indented name: supported_type declaration')
        members.append(RecordMemberV1(*match.groups()))
    schema = RecordSchemaV1(header[1], tuple(members))
    validate_schema_v1(schema)
    return schema


def schema_document_v1(schema: RecordSchemaV1) -> dict:
    validate_schema_v1(schema)
    return {'schema': 'relativity.record/v1', 'name': schema.name,
            'numeric_profile': schema.numeric_profile,
            'members': [{'name': m.name, 'type': m.type} for m in schema.members]}


def schema_from_document_v1(document: dict) -> RecordSchemaV1:
    if (type(document) is not dict or set(document) != {'schema', 'name', 'numeric_profile', 'members'}
            or document['schema'] != 'relativity.record/v1'
            or type(document['members']) is not list or len(document['members']) > MAX_MEMBERS):
        raise RecordErrorV1('invalid record document')
    members = []
    for m in document['members']:
        if type(m) is not dict or set(m) != {'name', 'type'}:
            raise RecordErrorV1('invalid member document')
        members.append(RecordMemberV1(m['name'], m['type']))
    schema = RecordSchemaV1(document['name'], tuple(members), document['numeric_profile'])
    validate_schema_v1(schema)
    return schema


def schema_sha256_v1(schema: RecordSchemaV1) -> str:
    return hashlib.sha256(canonical_json_v1(schema_document_v1(schema))).hexdigest()


def _normalize(kind: str, value: object) -> object:
    if kind in ('i32', 'u32'):
        low, high = (-2**31, 2**31-1) if kind == 'i32' else (0, 2**32-1)
        if type(value) is not int or not low <= value <= high:
            raise RecordErrorV1(f'{kind} requires an exact nonbool in-range integer')
        return value
    width = 1 if kind == 'f32' else int(kind[-1])
    parts = (value,) if width == 1 else value
    if type(parts) is not tuple or len(parts) != width:
        raise RecordErrorV1('vector requires an exact tuple of the declared width')
    if any(type(x) is not float or not math.isfinite(x) or abs(x) > 3.4028234663852886e38
           for x in parts):
        raise RecordErrorV1('f32 components require finite in-range Python floats')
    rounded = struct.unpack('<' + 'f'*width, struct.pack('<' + 'f'*width, *parts))
    return rounded[0] if width == 1 else rounded


def make_record_v1(schema: RecordSchemaV1, values: dict) -> RecordValueV1:
    validate_schema_v1(schema)
    if (type(values) is not dict or any(type(k) is not str for k in values)
            or set(values) != {m.name for m in schema.members}):
        raise RecordErrorV1('values must cover declared members exactly')
    return RecordValueV1(schema_sha256_v1(schema), tuple(
        _normalize(m.type, values[m.name]) for m in schema.members))


def validate_record_v1(schema: RecordSchemaV1, value: RecordValueV1) -> None:
    validate_schema_v1(schema)
    if (type(value) is not RecordValueV1 or type(value.schema_sha256) is not str
            or value.schema_sha256 != schema_sha256_v1(schema)
            or type(value.values) is not tuple or len(value.values) != len(schema.members)):
        raise RecordErrorV1('record does not match its schema')
    for member, part in zip(schema.members, value.values):
        normalized = _normalize(member.type, part)
        # Construction commits binary32 rounding. Reject forged unrounded values.
        if canonical_json_v1(normalized) != canonical_json_v1(part):
            raise RecordErrorV1('record value is not canonical binary32')


def member_v1(schema: RecordSchemaV1, value: RecordValueV1, name: str) -> object:
    validate_record_v1(schema, value)
    if type(name) is not str:
        raise RecordErrorV1('member name must be a string')
    for index, member in enumerate(schema.members):
        if member.name == name:
            return value.values[index]
    raise RecordErrorV1('unknown member')


def zero_record_v1(schema: RecordSchemaV1) -> RecordValueV1:
    validate_schema_v1(schema)
    return make_record_v1(schema, {m.name: 0 if m.type in ('i32', 'u32') else
        0.0 if m.type == 'f32' else tuple(0.0 for _ in range(int(m.type[-1])))
        for m in schema.members})


def plan_record_layout_v1(schema: RecordSchemaV1, extent: int, layout: str) -> RecordPlanV1:
    validate_schema_v1(schema)
    if type(extent) is not int or not 0 <= extent <= MAX_RECORDS:
        raise RecordErrorV1('record extent exceeds the bounded reference limit')
    if type(layout) is not str or layout not in ('DENSE', 'AOS', 'SOA'):
        raise RecordErrorV1('layout must be DENSE, AOS, or SOA')
    # Structural lowering avoids source interpolation and supports vec2 without
    # extending the legacy lexer. The empty loop is metadata, never dispatched.
    ast = A.Module([A.FieldDecl(f'm{i}', m.type) for i, m in enumerate(schema.members)], [],
                   [A.KernelDecl('record_storage', [], [A.ForRange('i', A.Literal(0), [])])])
    module = lower_module(ast, source_id='record:' + schema_sha256_v1(schema))
    if validate_module(module):
        raise RecordErrorV1('record storage failed TypedIR validation')
    rids = tuple(r.id for r in module.resources)
    logical = LayoutIRModuleV1('relativity.layout-ir/v1',
        hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1('records', StaticExtentV1(extent), MAX_RECORDS),),
        () if layout == 'DENSE' else (FieldBundleV1(schema.name, 'records', tuple(
            (m.name, rid) for m, rid in zip(schema.members, rids))),),
        tuple(StandaloneFieldV1(rid, 'records') for rid in rids) if layout == 'DENSE' else (), ())
    resolved = resolve_layout_domains_v1(logical, module, module.entries[0].id, ())
    requests = (tuple(StandaloneLayoutRequestV1(rid, 'DENSE') for rid in rids)
                if layout == 'DENSE' else (BundleLayoutRequestV1(schema.name, layout),))
    physical = plan_physical_layout_v1(module, logical, resolved, requests)
    if sum(b.capacity_bytes for b in physical.buffers) > MAX_STORAGE_BYTES:
        raise RecordErrorV1('record storage exceeds byte budget')
    return RecordPlanV1(schema, extent, layout, module, logical, resolved, physical)


def pack_records_v1(schema: RecordSchemaV1, records: tuple[RecordValueV1, ...],
                    layout: str = 'AOS') -> PackedRecordsV1:
    if type(records) is not tuple or len(records) > MAX_RECORDS:
        raise RecordErrorV1('records require a bounded immutable tuple')
    plan = plan_record_layout_v1(schema, len(records), layout)
    for value in records:
        validate_record_v1(schema, value)
    # Copy vector tuples to satisfy the pre-existing packer's ownership contract.
    content = MappingProxyType({r.id: tuple(tuple(x for x in value.values[i])
        if type(value.values[i]) is tuple else value.values[i] for value in records)
        for i, r in enumerate(plan.module.resources)})
    buffers, _ = pack_layout_v1(plan.module, plan.logical, plan.resolved, plan.physical, content)
    return PackedRecordsV1(schema, len(records), layout, tuple(buffers.items()))


def unpack_records_v1(packed: PackedRecordsV1) -> tuple[RecordValueV1, ...]:
    if type(packed) is not PackedRecordsV1 or type(packed.buffers) is not tuple:
        raise RecordErrorV1('invalid packed records')
    plan = plan_record_layout_v1(packed.schema, packed.extent, packed.layout)
    expected = tuple((b.id, b.capacity_bytes) for b in plan.physical.buffers)
    if len(packed.buffers) != len(expected):
        raise RecordErrorV1('missing or extra physical buffers')
    for pair, (name, size) in zip(packed.buffers, expected):
        if (type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                or pair[0] != name or type(pair[1]) is not bytes or len(pair[1]) != size):
            raise RecordErrorV1('physical buffer identity, order, or capacity mismatch')
    try:
        content = unpack_layout_v1(plan.module, plan.logical, plan.resolved, plan.physical,
                                   MappingProxyType(dict(packed.buffers)))
    except ValueError as exc:
        raise RecordErrorV1('invalid physical record bytes') from exc
    return tuple(make_record_v1(packed.schema, {m.name: content[r.id][i]
        for m, r in zip(packed.schema.members, plan.module.resources)}) for i in range(packed.extent))
