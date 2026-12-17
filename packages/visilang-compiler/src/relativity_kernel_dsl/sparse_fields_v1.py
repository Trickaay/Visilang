"""Bounded, immutable CPU sparse-field reference and externally pinned replay.

Topology changes occur between states. No concurrent mutation, native kernels,
automatic activation, source admission, or performance guarantee is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import re

from .record_fields_v1 import (
    MAX_RECORDS, MAX_STORAGE_BYTES, PackedRecordsV1, RecordSchemaV1, RecordValueV1,
    RecordErrorV1, canonical_json_v1, validate_schema_v1, validate_record_v1,
    zero_record_v1, make_record_v1, plan_record_layout_v1, pack_records_v1,
    unpack_records_v1, schema_document_v1, schema_from_document_v1,
)

MAX_STEPS = 256
MAX_DOCUMENT_BYTES = 40 * 1024 * 1024


class SparseErrorV1(ValueError):
    """Fail-closed bounded sparse field or replay violation."""


@dataclass(frozen=True, slots=True)
class SparseSpecV1:
    record: RecordSchemaV1
    shape: tuple[int, ...]
    tile_shape: tuple[int, ...]
    max_blocks: int
    layout: str = 'AOS'


@dataclass(frozen=True, slots=True)
class SparseBlockV1:
    coordinate: tuple[int, ...]
    active_mask: int
    storage: PackedRecordsV1


@dataclass(frozen=True, slots=True)
class SparseFieldV1:
    spec: SparseSpecV1
    blocks: tuple[SparseBlockV1, ...]


def validate_spec_v1(spec: SparseSpecV1) -> None:
    if type(spec) is not SparseSpecV1:
        raise SparseErrorV1('expected an exact SparseSpecV1')
    try:
        validate_schema_v1(spec.record)
    except RecordErrorV1 as exc:
        raise SparseErrorV1('invalid sparse record schema') from exc
    if (type(spec.shape) is not tuple or len(spec.shape) not in (2, 3)
            or any(type(x) is not int or not 1 <= x <= 1024 for x in spec.shape)
            or math.prod(spec.shape) > 1048576
            or type(spec.tile_shape) is not tuple or len(spec.tile_shape) != len(spec.shape)
            or any(type(x) is not int or not 1 <= x <= 16 for x in spec.tile_shape)
            or math.prod(spec.tile_shape) > 512
            or type(spec.max_blocks) is not int or not 1 <= spec.max_blocks <= 256
            or spec.max_blocks * math.prod(spec.tile_shape) > MAX_RECORDS):
        raise SparseErrorV1('invalid or excessive domain, tile, or block capacity')
    try:
        plan = plan_record_layout_v1(spec.record, math.prod(spec.tile_shape), spec.layout)
    except RecordErrorV1 as exc:
        raise SparseErrorV1('unsupported sparse record layout') from exc
    if sum(b.capacity_bytes for b in plan.physical.buffers) * spec.max_blocks > MAX_STORAGE_BYTES:
        raise SparseErrorV1('sparse payload budget exceeded')


def _coordinate(spec: SparseSpecV1, coordinate: tuple[int, ...]) -> None:
    if (type(coordinate) is not tuple or len(coordinate) != len(spec.shape)
            or any(type(x) is not int or not 0 <= x < n for x, n in zip(coordinate, spec.shape))):
        raise SparseErrorV1('coordinate must be an exact in-domain integer tuple')


def _location(spec: SparseSpecV1, coordinate: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    block = tuple(x // n for x, n in zip(coordinate, spec.tile_shape))
    index = 0
    for x, n in zip(coordinate, spec.tile_shape):
        index = index * n + x % n
    return block, index


def _coordinates(spec: SparseSpecV1, block: tuple[int, ...]):
    for local in itertools.product(*(range(n) for n in spec.tile_shape)):
        yield tuple(b * n + x for b, n, x in zip(block, spec.tile_shape, local))


def validate_sparse_v1(field: SparseFieldV1) -> None:
    if type(field) is not SparseFieldV1:
        raise SparseErrorV1('expected an exact SparseFieldV1')
    validate_spec_v1(field.spec)
    if type(field.blocks) is not tuple or len(field.blocks) > field.spec.max_blocks:
        raise SparseErrorV1('invalid or excessive block table')
    volume = math.prod(field.spec.tile_shape)
    previous = None
    zero = canonical_json_v1(zero_record_v1(field.spec.record).values)
    for block in field.blocks:
        if (type(block) is not SparseBlockV1 or type(block.coordinate) is not tuple
                or len(block.coordinate) != len(field.spec.shape)
                or any(type(x) is not int or not 0 <= x < (n + t - 1)//t
                       for x, n, t in zip(block.coordinate, field.spec.shape, field.spec.tile_shape))
                or (previous is not None and block.coordinate <= previous)
                or type(block.active_mask) is not int or not 0 < block.active_mask < 1 << volume
                or type(block.storage) is not PackedRecordsV1
                or block.storage.schema != field.spec.record
                or block.storage.extent != volume or block.storage.layout != field.spec.layout):
            raise SparseErrorV1('invalid, unordered, duplicate, or empty sparse block')
        try:
            records = unpack_records_v1(block.storage)
        except RecordErrorV1 as exc:
            raise SparseErrorV1('invalid block storage') from exc
        for i, (coordinate, record) in enumerate(zip(_coordinates(field.spec, block.coordinate), records)):
            active = bool(block.active_mask & (1 << i))
            if active and any(x >= n for x, n in zip(coordinate, field.spec.shape)):
                raise SparseErrorV1('partial tile contains an active out-of-domain cell')
            if not active and canonical_json_v1(record.values) != zero:
                raise SparseErrorV1('inactive cells must contain canonical positive zero')
        previous = block.coordinate


def empty_sparse_v1(spec: SparseSpecV1) -> SparseFieldV1:
    validate_spec_v1(spec)
    return SparseFieldV1(spec, ())


def _find(field: SparseFieldV1, coordinate: tuple[int, ...]):
    validate_sparse_v1(field)
    _coordinate(field.spec, coordinate)
    key, index = _location(field.spec, coordinate)
    block = next((b for b in field.blocks if b.coordinate == key), None)
    return key, index, block


def _replace(field: SparseFieldV1, key: tuple[int, ...], block: SparseBlockV1 | None):
    blocks = [b for b in field.blocks if b.coordinate != key]
    if block is not None:
        blocks.append(block)
    return SparseFieldV1(field.spec, tuple(sorted(blocks, key=lambda b: b.coordinate)))


def activate_v1(field: SparseFieldV1, coordinate: tuple[int, ...]) -> SparseFieldV1:
    key, index, block = _find(field, coordinate)
    if block is None:
        if len(field.blocks) >= field.spec.max_blocks:
            raise SparseErrorV1('active block capacity exhausted')
        zero = zero_record_v1(field.spec.record)
        storage = pack_records_v1(field.spec.record,
            tuple(zero for _ in range(math.prod(field.spec.tile_shape))), field.spec.layout)
        block = SparseBlockV1(key, 0, storage)
    return _replace(field, key, SparseBlockV1(key, block.active_mask | (1 << index), block.storage))


def deactivate_v1(field: SparseFieldV1, coordinate: tuple[int, ...]) -> SparseFieldV1:
    key, index, block = _find(field, coordinate)
    if block is None or not block.active_mask & (1 << index):
        return field
    mask = block.active_mask & ~(1 << index)
    if not mask:
        return _replace(field, key, None)
    records = list(unpack_records_v1(block.storage))
    records[index] = zero_record_v1(field.spec.record)
    storage = pack_records_v1(field.spec.record, tuple(records), field.spec.layout)
    return _replace(field, key, SparseBlockV1(key, mask, storage))


def write_v1(field: SparseFieldV1, coordinate: tuple[int, ...], value: RecordValueV1) -> SparseFieldV1:
    key, index, block = _find(field, coordinate)
    if block is None or not block.active_mask & (1 << index):
        raise SparseErrorV1('writes require explicit activation')
    try:
        validate_record_v1(field.spec.record, value)
    except RecordErrorV1 as exc:
        raise SparseErrorV1('write record does not match the sparse field') from exc
    records = list(unpack_records_v1(block.storage))
    records[index] = value
    storage = pack_records_v1(field.spec.record, tuple(records), field.spec.layout)
    return _replace(field, key, SparseBlockV1(key, block.active_mask, storage))


def read_v1(field: SparseFieldV1, coordinate: tuple[int, ...]) -> RecordValueV1:
    _, index, block = _find(field, coordinate)
    if block is None or not block.active_mask & (1 << index):
        return zero_record_v1(field.spec.record)
    return unpack_records_v1(block.storage)[index]


def is_active_v1(field: SparseFieldV1, coordinate: tuple[int, ...]) -> bool:
    _, index, block = _find(field, coordinate)
    return block is not None and bool(block.active_mask & (1 << index))


def active_coordinates_v1(field: SparseFieldV1) -> tuple[tuple[int, ...], ...]:
    validate_sparse_v1(field)
    return tuple(sorted(coordinate for block in field.blocks
        for i, coordinate in enumerate(_coordinates(field.spec, block.coordinate))
        if block.active_mask & (1 << i)))


def _spec_document(spec: SparseSpecV1) -> dict:
    validate_spec_v1(spec)
    return {'record': schema_document_v1(spec.record), 'shape': list(spec.shape),
            'tile_shape': list(spec.tile_shape), 'max_blocks': spec.max_blocks, 'layout': spec.layout}


def _spec_from_document(doc: dict) -> SparseSpecV1:
    if (type(doc) is not dict or set(doc) != {'record', 'shape', 'tile_shape', 'max_blocks', 'layout'}
            or type(doc['shape']) is not list or type(doc['tile_shape']) is not list):
        raise SparseErrorV1('invalid sparse specification document')
    try:
        spec = SparseSpecV1(schema_from_document_v1(doc['record']), tuple(doc['shape']),
                            tuple(doc['tile_shape']), doc['max_blocks'], doc['layout'])
    except RecordErrorV1 as exc:
        raise SparseErrorV1('invalid sparse record document') from exc
    validate_spec_v1(spec)
    return spec


def dump_sparse_v1(field: SparseFieldV1) -> bytes:
    validate_sparse_v1(field)
    return canonical_json_v1({'schema': 'relativity.sparse-field/v1', 'spec': _spec_document(field.spec),
        'blocks': [{'coordinate': list(b.coordinate), 'active_mask': b.active_mask,
                    'buffers': [[name, data.hex()] for name, data in b.storage.buffers]}
                   for b in field.blocks]})


def _pinned_document(data: bytes, expected_sha256: str) -> dict:
    if (type(data) is not bytes or len(data) > MAX_DOCUMENT_BYTES
            or type(expected_sha256) is not str or not re.fullmatch('[0-9a-f]{64}', expected_sha256)
            or hashlib.sha256(data).hexdigest() != expected_sha256):
        raise SparseErrorV1('document exceeds bounds or does not match the externally retained digest')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise SparseErrorV1('duplicate JSON key')
            result[key] = value
        return result
    try:
        doc = json.loads(data, object_pairs_hook=unique)
        if type(doc) is not dict or canonical_json_v1(doc) != data:
            raise SparseErrorV1('document must use exact canonical JSON bytes')
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise SparseErrorV1('invalid or noncanonical document') from exc
    return doc


def load_sparse_v1(data: bytes, expected_sha256: str) -> SparseFieldV1:
    doc = _pinned_document(data, expected_sha256)
    if (set(doc) != {'schema', 'spec', 'blocks'} or doc['schema'] != 'relativity.sparse-field/v1'
            or type(doc['blocks']) is not list):
        raise SparseErrorV1('invalid sparse snapshot document')
    spec = _spec_from_document(doc['spec'])
    if len(doc['blocks']) > spec.max_blocks:
        raise SparseErrorV1('snapshot exceeds block capacity')
    plan = plan_record_layout_v1(spec.record, math.prod(spec.tile_shape), spec.layout)
    blocks = []
    for block in doc['blocks']:
        if (type(block) is not dict or set(block) != {'coordinate', 'active_mask', 'buffers'}
                or type(block['coordinate']) is not list or type(block['buffers']) is not list
                or len(block['buffers']) != len(plan.physical.buffers)):
            raise SparseErrorV1('invalid block document')
        buffers = []
        for pair, expected in zip(block['buffers'], plan.physical.buffers):
            if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str
                    or pair[0] != expected.id or type(pair[1]) is not str
                    or len(pair[1]) != expected.capacity_bytes * 2
                    or re.fullmatch('[0-9a-f]*', pair[1]) is None):
                raise SparseErrorV1('invalid physical block buffer')
            buffers.append((pair[0], bytes.fromhex(pair[1])))
        blocks.append(SparseBlockV1(tuple(block['coordinate']), block['active_mask'],
            PackedRecordsV1(spec.record, math.prod(spec.tile_shape), spec.layout, tuple(buffers))))
    field = SparseFieldV1(spec, tuple(blocks))
    validate_sparse_v1(field)
    return field


def _operation(field: SparseFieldV1, op: dict) -> SparseFieldV1:
    if (type(op) is not dict or type(op.get('op')) is not str
            or op['op'] not in ('activate', 'deactivate', 'write')
            or set(op) != ({'op', 'coordinate', 'values'} if op['op'] == 'write' else {'op', 'coordinate'})
            or type(op['coordinate']) is not list):
        raise SparseErrorV1('invalid sparse operation')
    coordinate = tuple(op['coordinate'])
    if op['op'] == 'activate':
        return activate_v1(field, coordinate)
    if op['op'] == 'deactivate':
        return deactivate_v1(field, coordinate)
    if type(op['values']) is not dict:
        raise SparseErrorV1('write values must be a member dictionary')
    values = dict(op['values'])
    for m in field.spec.record.members:
        if m.type.startswith('vec') and type(values.get(m.name)) is list:
            values[m.name] = tuple(values[m.name])
    try:
        record = make_record_v1(field.spec.record, values)
    except RecordErrorV1 as exc:
        raise SparseErrorV1('invalid replay write value') from exc
    return write_v1(field, coordinate, record)


def create_replay_v1(spec: SparseSpecV1, operations: tuple[dict, ...]) -> bytes:
    if type(operations) is not tuple or len(operations) > MAX_STEPS:
        raise SparseErrorV1('replay requires a tuple of at most 256 operations')
    field = empty_sparse_v1(spec)
    steps = []
    for op in operations:
        # Validate before serializing; snapshot the caller's operation immediately.
        field = _operation(field, op)
        try:
            owned_op = json.loads(canonical_json_v1(op))
        except (TypeError, ValueError) as exc:
            raise SparseErrorV1('operation is not JSON-compatible') from exc
        steps.append({'operation': owned_op, 'state_sha256': hashlib.sha256(dump_sparse_v1(field)).hexdigest()})
    data = canonical_json_v1({'schema': 'relativity.sparse-replay/v1', 'spec': _spec_document(spec),
        'steps': steps, 'final_sha256': hashlib.sha256(dump_sparse_v1(field)).hexdigest()})
    if len(data) > MAX_DOCUMENT_BYTES:
        raise SparseErrorV1('replay document exceeds byte budget')
    return data


def replay_sparse_v1(data: bytes, expected_sha256: str) -> SparseFieldV1:
    doc = _pinned_document(data, expected_sha256)
    if (set(doc) != {'schema', 'spec', 'steps', 'final_sha256'}
            or doc['schema'] != 'relativity.sparse-replay/v1' or type(doc['steps']) is not list
            or len(doc['steps']) > MAX_STEPS):
        raise SparseErrorV1('invalid replay document')
    field = empty_sparse_v1(_spec_from_document(doc['spec']))
    for step in doc['steps']:
        if type(step) is not dict or set(step) != {'operation', 'state_sha256'}:
            raise SparseErrorV1('invalid replay step')
        field = _operation(field, step['operation'])
        if hashlib.sha256(dump_sparse_v1(field)).hexdigest() != step['state_sha256']:
            raise SparseErrorV1('replayed state does not match checkpoint')
    if hashlib.sha256(dump_sparse_v1(field)).hexdigest() != doc['final_sha256']:
        raise SparseErrorV1('replayed final state does not match checkpoint')
    return field
