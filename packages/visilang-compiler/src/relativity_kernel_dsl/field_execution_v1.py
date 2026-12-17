"""Bounded pointwise execution over frozen records or sparse fields.

Gather one scalar member, run the unchanged physical LayoutIR interpreter, and
scatter into a new state. No kernel grammar, source authority, native backend,
or experimental exact-integer/float64 contract is extended here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import re
from types import MappingProxyType

from . import ast_nodes as A
from .typed_ir import lower_module, dump_module
from .layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StandaloneFieldV1,
    EntryParameterExtentV1, resolve_layout_domains_v1,
)
from .layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, plan_physical_layout_v1,
)
from .layout_transform_v1 import pack_layout_v1, unpack_layout_v1
from .layout_interpreter_v1 import execute_layout_ir_entry_v1, LayoutInterpreterErrorV1
from .record_fields_v1 import (
    MAX_RECORDS, PROFILE, PackedRecordsV1, RecordSchemaV1, RecordErrorV1,
    canonical_json_v1, schema_document_v1, schema_from_document_v1, schema_sha256_v1,
    zero_record_v1, make_record_v1, pack_records_v1, unpack_records_v1, plan_record_layout_v1,
)
from .sparse_fields_v1 import (
    SparseBlockV1, SparseFieldV1, SparseErrorV1, dump_sparse_v1, load_sparse_v1,
)

MAX_STEPS = 1_000_000
MAX_DOCUMENT_BYTES = 40 * 1024 * 1024
OPERATION = 'CHECKED_ADD_CONSTANT_V1'


class FieldExecutionErrorV1(ValueError):
    """Execution failure; no partial output or success receipt is returned."""


@dataclass(frozen=True, slots=True)
class PreparedFieldV1:
    mode: str
    input_bytes: bytes
    input_sha256: str
    schema_sha256: str
    topology_sha256: str
    layout: str
    coordinates: tuple[tuple[int, ...], ...]
    locations: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class AddConstantV1:
    schema_sha256: str
    member: str
    dtype: str
    operand: int | float
    kind: str = OPERATION
    numeric_profile: str = PROFILE


@dataclass(frozen=True, slots=True)
class FieldExecutionResultV1:
    output: PackedRecordsV1 | SparseFieldV1
    output_snapshot: bytes
    receipt: bytes
    replay: bytes


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pin(data: bytes, expected: str) -> None:
    if (type(data) is not bytes or len(data) > MAX_DOCUMENT_BYTES or type(expected) is not str
            or not re.fullmatch('[0-9a-f]{64}', expected) or _sha(data) != expected):
        raise FieldExecutionErrorV1('input does not match the retained digest or document bounds')


def _document(data: bytes, expected: str) -> dict:
    _pin(data, expected)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise FieldExecutionErrorV1('duplicate JSON key')
            result[key] = value
        return result
    try:
        doc = json.loads(data, object_pairs_hook=unique)
        if type(doc) is not dict or canonical_json_v1(doc) != data:
            raise FieldExecutionErrorV1('expected canonical JSON object bytes')
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise FieldExecutionErrorV1('invalid or noncanonical document') from exc
    return doc


def _indices(indices: tuple[int, ...], extent: int) -> None:
    if (type(indices) is not tuple or len(indices) > extent
            or any(type(i) is not int or not 0 <= i < extent for i in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))):
        raise FieldExecutionErrorV1('active indices must be unique, ascending exact in-range integers')


def _records_snapshot(packed: PackedRecordsV1, indices: tuple[int, ...]) -> bytes:
    unpack_records_v1(packed)
    _indices(indices, packed.extent)
    return canonical_json_v1({'schema': 'relativity.record-execution-input/v1',
        'record': schema_document_v1(packed.schema), 'extent': packed.extent,
        'layout': packed.layout, 'buffers': [[name, data.hex()] for name, data in packed.buffers],
        'active_indices': list(indices)})


def _load_records(data: bytes, expected: str):
    doc = _document(data, expected)
    if (set(doc) != {'schema', 'record', 'extent', 'layout', 'buffers', 'active_indices'}
            or doc['schema'] != 'relativity.record-execution-input/v1'
            or type(doc['buffers']) is not list or type(doc['active_indices']) is not list):
        raise FieldExecutionErrorV1('invalid record execution input')
    schema = schema_from_document_v1(doc['record'])
    plan = plan_record_layout_v1(schema, doc['extent'], doc['layout'])
    indices = tuple(doc['active_indices'])
    _indices(indices, doc['extent'])
    if len(doc['buffers']) != len(plan.physical.buffers):
        raise FieldExecutionErrorV1('physical buffer inventory mismatch')
    buffers = []
    for pair, buffer in zip(doc['buffers'], plan.physical.buffers):
        if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str
                or pair[0] != buffer.id or type(pair[1]) is not str
                or len(pair[1]) != buffer.capacity_bytes * 2
                or re.fullmatch('[0-9a-f]*', pair[1]) is None):
            raise FieldExecutionErrorV1('invalid physical record bytes')
        buffers.append((pair[0], bytes.fromhex(pair[1])))
    packed = PackedRecordsV1(schema, doc['extent'], doc['layout'], tuple(buffers))
    return packed, indices, (unpack_records_v1(packed),)


def _restore(mode: str, data: bytes, expected: str):
    """Validate at the batch boundary and build indexed rows; never per-cell reads."""
    _pin(data, expected)
    if type(mode) is not str or mode not in ('RECORDS', 'SPARSE'):
        raise FieldExecutionErrorV1('unsupported execution input mode')
    if mode == 'RECORDS':
        field, indices, groups = _load_records(data, expected)
        coordinates = tuple((i,) for i in indices)
        locations = tuple((0, i) for i in indices)
        topology = {'mode': mode, 'extent': field.extent, 'active_indices': indices}
        schema, layout = field.schema, field.layout
    else:
        field = load_sparse_v1(data, expected)
        schema, layout = field.spec.record, field.spec.layout
        groups = tuple(unpack_records_v1(block.storage) for block in field.blocks)
        rows = []
        for block_index, block in enumerate(field.blocks):
            for slot, local in enumerate(itertools.product(*(range(n) for n in field.spec.tile_shape))):
                if block.active_mask & (1 << slot):
                    coord = tuple(b * n + x for b, n, x in zip(
                        block.coordinate, field.spec.tile_shape, local))
                    rows.append((coord, (block_index, slot)))
        rows.sort()
        coordinates = tuple(row[0] for row in rows)
        locations = tuple(row[1] for row in rows)
        topology = {'mode': mode, 'shape': field.spec.shape, 'tile_shape': field.spec.tile_shape,
            'max_blocks': field.spec.max_blocks,
            'blocks': [(b.coordinate, b.active_mask) for b in field.blocks]}
    prepared = PreparedFieldV1(mode, data, expected, schema_sha256_v1(schema),
                               _sha(canonical_json_v1(topology)), layout, coordinates, locations)
    return prepared, field, groups


def prepare_records_v1(packed: PackedRecordsV1, *, active_indices=None) -> PreparedFieldV1:
    """Select all records by default, or an explicit sorted immutable index set."""
    try:
        unpack_records_v1(packed)
        indices = tuple(range(packed.extent)) if active_indices is None else active_indices
        data = _records_snapshot(packed, indices)
        return _restore('RECORDS', data, _sha(data))[0]
    except (RecordErrorV1, SparseErrorV1) as exc:
        raise FieldExecutionErrorV1('invalid record input') from exc


def prepare_sparse_v1(field: SparseFieldV1) -> PreparedFieldV1:
    try:
        data = dump_sparse_v1(field)
        return _restore('SPARSE', data, _sha(data))[0]
    except (RecordErrorV1, SparseErrorV1) as exc:
        raise FieldExecutionErrorV1('invalid sparse input') from exc


def prepare_snapshot_v1(mode: str, data: bytes, expected_sha256: str) -> PreparedFieldV1:
    """Load a bounded saved input against a caller-retained digest."""
    try:
        return _restore(mode, data, expected_sha256)[0]
    except (RecordErrorV1, SparseErrorV1) as exc:
        raise FieldExecutionErrorV1('invalid saved execution input') from exc


def _descriptor(prepared: PreparedFieldV1) -> bytes:
    if (type(prepared) is not PreparedFieldV1 or type(prepared.input_bytes) is not bytes
            or type(prepared.mode) is not str or type(prepared.layout) is not str
            or type(prepared.coordinates) is not tuple or type(prepared.locations) is not tuple
            or len(prepared.coordinates) > MAX_RECORDS
            or len(prepared.locations) != len(prepared.coordinates)):
        raise FieldExecutionErrorV1('invalid prepared field')
    for value in (prepared.input_sha256, prepared.schema_sha256, prepared.topology_sha256):
        if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
            raise FieldExecutionErrorV1('invalid prepared identity')
    for coordinate, location in zip(prepared.coordinates, prepared.locations):
        if (type(coordinate) is not tuple or not 1 <= len(coordinate) <= 3
                or any(type(x) is not int for x in coordinate)
                or type(location) is not tuple or len(location) != 2
                or any(type(x) is not int for x in location)):
            raise FieldExecutionErrorV1('invalid prepared coordinate/location table')
    return canonical_json_v1({'mode': prepared.mode, 'input_sha256': prepared.input_sha256,
        'schema_sha256': prepared.schema_sha256, 'topology_sha256': prepared.topology_sha256,
        'layout': prepared.layout, 'coordinates': prepared.coordinates, 'locations': prepared.locations})


def add_constant_v1(schema: RecordSchemaV1, member: str, operand: int | float) -> AddConstantV1:
    """Normalize a parameter under the explicit existing layout32-v1 profile."""
    try:
        zero = zero_record_v1(schema)
        if type(member) is not str:
            raise FieldExecutionErrorV1('member must be an exact string')
        position = next((i for i, m in enumerate(schema.members) if m.name == member), None)
        if position is None or schema.members[position].type not in ('i32', 'u32', 'f32'):
            raise FieldExecutionErrorV1('operation requires one declared scalar i32/u32/f32 member')
        values = {m.name: x for m, x in zip(schema.members, zero.values)}
        values[member] = operand
        normalized = make_record_v1(schema, values).values[position]
        return AddConstantV1(schema_sha256_v1(schema), member, schema.members[position].type, normalized)
    except RecordErrorV1 as exc:
        raise FieldExecutionErrorV1('invalid operation schema or operand') from exc


def _operation_document(schema: RecordSchemaV1, op: AddConstantV1) -> dict:
    if (type(op) is not AddConstantV1 or any(type(x) is not str for x in (
            op.schema_sha256, op.member, op.dtype, op.kind, op.numeric_profile))):
        raise FieldExecutionErrorV1('invalid operation record')
    expected = add_constant_v1(schema, op.member, op.operand)
    try:
        doc = asdict(op)
        if canonical_json_v1(doc) != canonical_json_v1(asdict(expected)):
            raise FieldExecutionErrorV1('operation identity, profile, type or normalized operand mismatch')
    except (ValueError, TypeError) as exc:
        raise FieldExecutionErrorV1('invalid operation document') from exc
    return doc


def _operation_from_document(schema: RecordSchemaV1, doc: dict) -> AddConstantV1:
    if type(doc) is not dict or set(doc) != {'schema_sha256', 'member', 'dtype', 'operand', 'kind', 'numeric_profile'}:
        raise FieldExecutionErrorV1('invalid replay operation document')
    op = AddConstantV1(**doc)
    _operation_document(schema, op)
    return op


def _interpret(values: tuple, op: AddConstantV1, layout_name: str, max_steps: int):
    n = len(values)
    # Only canonical, type-checked scalars enter the AST. No source evaluation,
    # arbitrary callbacks, neighbour loads, or relaxation of interpreter checks.
    ast = A.Module([A.FieldDecl('src', op.dtype), A.FieldDecl('dst', op.dtype)], [], [
        A.KernelDecl('checked_add', [A.Param('n', 'i32')], [A.ForRange('i', A.Name('n'), [
            A.Assign(A.Index(A.Name('dst'), A.Name('i')), A.BinOp('+',
                A.Index(A.Name('src'), A.Name('i')), A.Literal(op.operand, op.dtype == 'u32')))
        ])])])
    module = lower_module(ast, source_id='field-operation:' + _sha(canonical_json_v1(asdict(op))))
    entry = module.entries[0]
    rids = tuple(r.id for r in module.resources)
    logical = LayoutIRModuleV1('relativity.layout-ir/v1', _sha(dump_module(module).encode()),
        (IndexDomainV1('active', EntryParameterExtentV1(entry.id, entry.parameters[0].id), MAX_RECORDS),),
        () if layout_name == 'DENSE' else (FieldBundleV1('projection', 'active',
            (('src', rids[0]), ('dst', rids[1]))),),
        tuple(StandaloneFieldV1(rid, 'active') for rid in rids) if layout_name == 'DENSE' else (), ())
    resolved = resolve_layout_domains_v1(logical, module, entry.id, ((entry.parameters[0].id, n),))
    requests = (tuple(StandaloneLayoutRequestV1(rid, 'DENSE') for rid in rids)
                if layout_name == 'DENSE' else (BundleLayoutRequestV1('projection', layout_name),))
    plan = plan_physical_layout_v1(module, logical, resolved, requests)
    content = MappingProxyType({rids[0]: tuple(x for x in values),
                                rids[1]: tuple(0.0 if op.dtype == 'f32' else 0 for _ in values)})
    buffers, _ = pack_layout_v1(module, logical, resolved, plan, content)
    try:
        result, evidence = execute_layout_ir_entry_v1(module, logical, resolved, plan,
            entry.id, (n,), buffers, max_steps=max_steps)
    except LayoutInterpreterErrorV1 as exc:
        raise FieldExecutionErrorV1('interpreter rejected arithmetic or exhausted the step budget') from exc
    decoded = unpack_layout_v1(module, logical, resolved, plan, result)
    return decoded[rids[1]], evidence


def execute_prepared_v1(prepared: PreparedFieldV1, operation: AddConstantV1, *,
                        expected_input_sha256: str, max_steps: int = MAX_STEPS) -> FieldExecutionResultV1:
    descriptor = _descriptor(prepared)
    if type(max_steps) is not int or not 0 <= max_steps <= MAX_STEPS:
        raise FieldExecutionErrorV1('max_steps must be an exact integer from zero to one million')
    _pin(prepared.input_bytes, expected_input_sha256)
    if expected_input_sha256 != prepared.input_sha256:
        raise FieldExecutionErrorV1('prepared snapshot is stale for the retained input digest')
    try:
        derived, field, groups = _restore(prepared.mode, prepared.input_bytes, expected_input_sha256)
        if descriptor != _descriptor(derived):
            raise FieldExecutionErrorV1('prepared schema, topology, layout or table differs from input')
        schema = field.schema if prepared.mode == 'RECORDS' else field.spec.record
        op_doc = _operation_document(schema, operation)
        member_index = next(i for i, m in enumerate(schema.members) if m.name == operation.member)
        values = tuple(groups[block][slot].values[member_index] for block, slot in derived.locations)
        output_values, interpreter_evidence = _interpret(values, operation, prepared.layout, max_steps)
        updated = [list(group) for group in groups]
        for (block, slot), scalar in zip(derived.locations, output_values):
            members = {m.name: value for m, value in zip(schema.members, groups[block][slot].values)}
            members[operation.member] = scalar
            updated[block][slot] = make_record_v1(schema, members)
        if prepared.mode == 'RECORDS':
            output = pack_records_v1(schema, tuple(updated[0]), prepared.layout)
            output_snapshot = _records_snapshot(output, tuple(c[0] for c in prepared.coordinates))
        else:
            output = SparseFieldV1(field.spec, tuple(SparseBlockV1(b.coordinate, b.active_mask,
                pack_records_v1(schema, tuple(updated[i]), prepared.layout)) for i, b in enumerate(field.blocks)))
            output_snapshot = dump_sparse_v1(output)
    except (RecordErrorV1, SparseErrorV1) as exc:
        raise FieldExecutionErrorV1('invalid execution field or output') from exc
    receipt_doc = {'schema': 'relativity.field-execution-receipt/v1', 'status': 'PASS',
        'backend': 'LAYOUT_IR_CPU_REFERENCE', 'operation': op_doc,
        'operation_sha256': _sha(canonical_json_v1(op_doc)),
        'input_sha256': prepared.input_sha256, 'output_sha256': _sha(output_snapshot),
        'schema_sha256': prepared.schema_sha256, 'topology_sha256': prepared.topology_sha256,
        'mode': prepared.mode, 'layout': prepared.layout,
        'visited_coordinates': prepared.coordinates, 'locations': prepared.locations,
        'max_steps': max_steps, 'invocations': len(values),
        'interpreter': asdict(interpreter_evidence),
        'source_authority': 'NOT_GRANTED', 'native_execution': 'NOT_RUN', 'performance': 'NOT_QUALIFIED'}
    receipt = canonical_json_v1(receipt_doc)
    replay = canonical_json_v1({'schema': 'relativity.field-execution-replay/v1',
        'mode': prepared.mode, 'input': json.loads(prepared.input_bytes),
        'operation': op_doc, 'max_steps': max_steps, 'receipt': receipt_doc})
    if len(replay) > MAX_DOCUMENT_BYTES:
        raise FieldExecutionErrorV1('execution replay exceeds document budget')
    return FieldExecutionResultV1(output, output_snapshot, receipt, replay)


def replay_execution_v1(data: bytes, expected_sha256: str) -> FieldExecutionResultV1:
    doc = _document(data, expected_sha256)
    if (set(doc) != {'schema', 'mode', 'input', 'operation', 'max_steps', 'receipt'}
            or doc['schema'] != 'relativity.field-execution-replay/v1'):
        raise FieldExecutionErrorV1('invalid execution replay inventory or schema')
    try:
        input_bytes = canonical_json_v1(doc['input'])
        prepared, field, _ = _restore(doc['mode'], input_bytes, _sha(input_bytes))
        schema = field.schema if prepared.mode == 'RECORDS' else field.spec.record
        operation = _operation_from_document(schema, doc['operation'])
        result = execute_prepared_v1(prepared, operation,
            expected_input_sha256=prepared.input_sha256, max_steps=doc['max_steps'])
    except (RecordErrorV1, SparseErrorV1) as exc:
        raise FieldExecutionErrorV1('invalid replay input') from exc
    if result.replay != data:
        raise FieldExecutionErrorV1('recomputed execution receipt differs from saved replay')
    return result
