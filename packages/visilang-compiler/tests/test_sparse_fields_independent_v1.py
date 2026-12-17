"""Independent state-machine, coordinate, and externally pinned replay checks."""
from dataclasses import replace
import hashlib
import itertools
import json

import pytest

from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1, make_record_v1, pack_records_v1, parse_record_v1,
    unpack_records_v1, zero_record_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    MAX_DOCUMENT_BYTES, MAX_STEPS, SparseBlockV1, SparseErrorV1, SparseFieldV1,
    SparseSpecV1, activate_v1, active_coordinates_v1, create_replay_v1,
    deactivate_v1, dump_sparse_v1, empty_sparse_v1, is_active_v1, load_sparse_v1,
    read_v1, replay_sparse_v1, validate_sparse_v1, validate_spec_v1, write_v1,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def spec(shape=(3, 5), tile=(2, 3), layout='AOS', max_blocks=6):
    return SparseSpecV1(parse_record_v1('record Cell:\n    value: i32\n    speed: vec2\n'),
                        shape, tile, max_blocks, layout)


def row(s, value=7, speed=(1.0, -0.0)):
    return make_record_v1(s.record, {'value': value, 'speed': speed})


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('shape,tile', [((3, 5), (2, 3)), ((3, 2, 5), (2, 2, 3))])
def test_dense_oracle_every_coordinate_partial_tiles_and_snapshot(shape, tile, layout):
    s = spec(shape, tile, layout)
    field = empty_sparse_v1(s)
    oracle = {}
    coordinates = list(itertools.product(*(range(n) for n in shape)))
    selected = coordinates[::3] + [coordinates[-1]]
    for coordinate in reversed(selected):
        value = row(s, sum((i + 1) * n for i, n in enumerate(coordinate)))
        field = write_v1(activate_v1(field, coordinate), coordinate, value)
        oracle[coordinate] = value
    assert active_coordinates_v1(field) == tuple(sorted(oracle))
    for coordinate in coordinates:
        assert is_active_v1(field, coordinate) == (coordinate in oracle)
        assert read_v1(field, coordinate) == oracle.get(coordinate, zero_record_v1(s.record))
    raw = dump_sparse_v1(field)
    restored = load_sparse_v1(raw, digest(raw))
    assert dump_sparse_v1(restored) == raw
    for coordinate in coordinates:
        assert read_v1(restored, coordinate) == oracle.get(coordinate, zero_record_v1(s.record))


def test_active_zero_is_not_inactive_and_activation_is_idempotent():
    s = spec()
    original = empty_sparse_v1(s)
    field = activate_v1(original, (1, 2))
    assert read_v1(field, (1, 2)) == read_v1(field, (0, 0))
    assert is_active_v1(field, (1, 2))
    assert not is_active_v1(field, (0, 0))
    assert not original.blocks
    assert dump_sparse_v1(activate_v1(field, (1, 2))) == dump_sparse_v1(field)


def test_deactivation_resets_payload_reactivation_and_reclaims_last_block():
    s = spec()
    original = activate_v1(activate_v1(empty_sparse_v1(s), (0, 0)), (0, 1))
    written = write_v1(original, (0, 0), row(s))
    cleared = deactivate_v1(written, (0, 0))
    assert len(cleared.blocks) == 1
    assert not is_active_v1(cleared, (0, 0))
    assert read_v1(activate_v1(cleared, (0, 0)), (0, 0)) == zero_record_v1(s.record)
    assert read_v1(written, (0, 0)) == row(s)
    assert deactivate_v1(cleared, (0, 0)) is cleared
    assert deactivate_v1(cleared, (0, 1)).blocks == ()


def test_block_capacity_failure_does_not_modify_previous_state():
    s = spec(max_blocks=1)
    field = activate_v1(empty_sparse_v1(s), (0, 0))
    before = dump_sparse_v1(field)
    # Another cell in the existing tile consumes no additional block.
    assert len(activate_v1(field, (1, 2)).blocks) == 1
    with pytest.raises(SparseErrorV1):
        activate_v1(field, (2, 4))
    assert dump_sparse_v1(field) == before
    freed = deactivate_v1(field, (0, 0))
    assert active_coordinates_v1(activate_v1(freed, (2, 4))) == ((2, 4),)


@pytest.mark.parametrize('coordinate', [(-1, 0), (3, 0), (0, 5), (True, 0), (0.0, 0), [0, 0], (0,), (0, 0, 0)])
@pytest.mark.parametrize('operation', [activate_v1, deactivate_v1, read_v1, is_active_v1])
def test_invalid_coordinates_rejected(operation, coordinate):
    with pytest.raises(SparseErrorV1):
        operation(empty_sparse_v1(spec()), coordinate)


@pytest.mark.parametrize('replacement', [
    {'shape': ()}, {'shape': (3,)}, {'shape': (0, 1)}, {'shape': (True, 1)},
    {'shape': (1025, 1)}, {'shape': (1024, 1024, 2)}, {'shape': [3, 5]},
    {'tile_shape': (0, 1)}, {'tile_shape': (17, 1)}, {'tile_shape': (2,)},
    {'tile_shape': (True, 1)}, {'tile_shape': [2, 3]},
    {'shape': (16, 16, 16), 'tile_shape': (16, 16, 16)},
    {'max_blocks': 0}, {'max_blocks': 257}, {'max_blocks': True},
    {'tile_shape': (16, 16), 'max_blocks': 256}, {'layout': 'MORTON_AOS'},
])
def test_spec_bounds_and_exact_shapes_rejected(replacement):
    with pytest.raises(SparseErrorV1):
        validate_spec_v1(replace(spec(), **replacement))


@pytest.mark.parametrize('attack', ['empty_mask', 'negative_mask', 'bool_mask', 'overflow_mask',
    'duplicate', 'unordered', 'bad_block_coordinate', 'bool_block_coordinate', 'mutable_table',
    'mutable_block_coordinate', 'wrong_extent', 'wrong_layout', 'wrong_record'])
def test_forged_state_rejected(attack):
    s = spec()
    field = activate_v1(activate_v1(empty_sparse_v1(s), (0, 0)), (2, 4))
    first, second = field.blocks
    candidates = {
        'empty_mask': replace(field, blocks=(replace(first, active_mask=0), second)),
        'negative_mask': replace(field, blocks=(replace(first, active_mask=-1), second)),
        'bool_mask': replace(field, blocks=(replace(first, active_mask=True), second)),
        'overflow_mask': replace(field, blocks=(replace(first, active_mask=1 << 6), second)),
        'duplicate': replace(field, blocks=(first, first)),
        'unordered': replace(field, blocks=(second, first)),
        'bad_block_coordinate': replace(field, blocks=(replace(first, coordinate=(-1, 0)),)),
        'bool_block_coordinate': replace(field, blocks=(replace(first, coordinate=(False, 0)),)),
        'mutable_table': replace(field, blocks=list(field.blocks)),
        'mutable_block_coordinate': replace(field, blocks=(replace(first, coordinate=[0, 0]),)),
        'wrong_extent': replace(field, blocks=(replace(first, storage=replace(first.storage, extent=5)),)),
        'wrong_layout': replace(field, blocks=(replace(first, storage=replace(first.storage, layout='SOA')),)),
        'wrong_record': replace(field, blocks=(replace(first, storage=replace(first.storage,
                             schema=replace(s.record, name='Other'))),)),
    }
    with pytest.raises(SparseErrorV1):
        validate_sparse_v1(candidates[attack])


@pytest.mark.parametrize('shape,tile,coordinate,bad_bit', [
    ((3, 5), (2, 3), (2, 4), 2),  # coordinate (2,5), outside y
    ((3, 2, 5), (2, 2, 3), (2, 1, 4), 11),  # coordinate (3,1,5), outside x,z
])
def test_edge_tile_out_of_domain_activity_rejected(shape, tile, coordinate, bad_bit):
    field = activate_v1(empty_sparse_v1(spec(shape, tile)), coordinate)
    block = field.blocks[0]
    forged = replace(field, blocks=(replace(block, active_mask=block.active_mask | (1 << bad_bit)),))
    with pytest.raises(SparseErrorV1, match='out-of-domain'):
        validate_sparse_v1(forged)


@pytest.mark.parametrize('value,speed', [(7, (0.0, 0.0)), (0, (-0.0, 0.0))])
def test_inactive_slots_require_positive_zero(value, speed):
    s = spec()
    field = activate_v1(empty_sparse_v1(s), (0, 0))
    block = field.blocks[0]
    rows = list(unpack_records_v1(block.storage))
    rows[1] = row(s, value, speed)
    storage = pack_records_v1(s.record, tuple(rows), s.layout)
    with pytest.raises(SparseErrorV1, match='positive zero'):
        validate_sparse_v1(replace(field, blocks=(replace(block, storage=storage),)))


def test_same_state_has_same_bytes_regardless_of_activation_order():
    s = spec((4, 7), (2, 3))
    coordinates = ((3, 6), (0, 4), (2, 0), (1, 2))
    snapshots = []
    for order in (coordinates, tuple(reversed(coordinates))):
        field = empty_sparse_v1(s)
        for coordinate in order:
            field = write_v1(activate_v1(field, coordinate), coordinate, row(s, sum(coordinate)))
        snapshots.append(dump_sparse_v1(field))
        assert active_coordinates_v1(field) == tuple(sorted(coordinates))
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize('mutation', ['duplicate_key', 'noncanonical', 'unknown_field', 'bad_schema',
    'bad_hex', 'extra_buffer', 'extra_blocks', 'unknown_spec_field', 'bool_mask'])
def test_invalid_pinned_snapshot_rejected_even_with_matching_outer_digest(mutation):
    field = activate_v1(empty_sparse_v1(spec(max_blocks=1)), (0, 0))
    raw = dump_sparse_v1(field)
    doc = json.loads(raw)
    if mutation == 'duplicate_key':
        raw = raw.replace(b'"active_mask":1', b'"active_mask":1,"active_mask":1')
    elif mutation == 'noncanonical':
        raw = json.dumps(doc, indent=2).encode()
    else:
        if mutation == 'unknown_field': doc['extra'] = True
        elif mutation == 'bad_schema': doc['schema'] = 'other'
        elif mutation == 'bad_hex': doc['blocks'][0]['buffers'][0][1] = 'z' * len(doc['blocks'][0]['buffers'][0][1])
        elif mutation == 'extra_buffer': doc['blocks'][0]['buffers'].append(['extra', ''])
        elif mutation == 'extra_blocks': doc['blocks'].append(doc['blocks'][0])
        elif mutation == 'unknown_spec_field': doc['spec']['extra'] = True
        elif mutation == 'bool_mask': doc['blocks'][0]['active_mask'] = True
        raw = canonical_json_v1(doc)
    with pytest.raises(SparseErrorV1):
        load_sparse_v1(raw, digest(raw))


@pytest.mark.parametrize('loader', [load_sparse_v1, replay_sparse_v1])
def test_pins_limits_and_malformed_json(loader):
    raw = dump_sparse_v1(empty_sparse_v1(spec())) if loader is load_sparse_v1 else create_replay_v1(spec(), ())
    for pin in ('0' * 64, '', True, digest(raw).upper()):
        with pytest.raises(SparseErrorV1):
            loader(raw, pin)
    for invalid in (b'{"x":NaN}\n', b'[]\n', b'{}', b'\xff', b'[' * 2000 + b']' * 2000):
        with pytest.raises(SparseErrorV1):
            loader(invalid, digest(invalid))
    oversized = b' ' * (MAX_DOCUMENT_BYTES + 1)
    with pytest.raises(SparseErrorV1):
        loader(oversized, digest(oversized))


def operations():
    return ({'op': 'activate', 'coordinate': [0, 0]},
            {'op': 'write', 'coordinate': [0, 0], 'values': {'value': 7, 'speed': [1.0, -0.0]}},
            {'op': 'activate', 'coordinate': [2, 4]},
            {'op': 'deactivate', 'coordinate': [0, 0]})


def test_replay_detaches_operations_and_reproduces_state():
    s = spec()
    ops = operations()
    raw = create_replay_v1(s, ops)
    expected = activate_v1(empty_sparse_v1(s), (2, 4))
    assert dump_sparse_v1(replay_sparse_v1(raw, digest(raw))) == dump_sparse_v1(expected)
    ops[1]['values']['value'] = 100
    ops[1]['values']['speed'][0] = 42.0
    assert dump_sparse_v1(replay_sparse_v1(raw, digest(raw))) == dump_sparse_v1(expected)


@pytest.mark.parametrize('mutation', ['changed_write', 'changed_checkpoint', 'changed_final',
    'removed_step', 'reordered_steps', 'extra_step_key', 'extra_op_key', 'unknown_op', 'excess_steps'])
def test_replay_tamper_detected_with_recomputed_outer_hash(mutation):
    doc = json.loads(create_replay_v1(spec(), operations()))
    if mutation == 'changed_write': doc['steps'][1]['operation']['values']['value'] = 8
    elif mutation == 'changed_checkpoint': doc['steps'][0]['state_sha256'] = '0' * 64
    elif mutation == 'changed_final': doc['final_sha256'] = '0' * 64
    elif mutation == 'removed_step': del doc['steps'][2]
    elif mutation == 'reordered_steps': doc['steps'][0], doc['steps'][1] = doc['steps'][1], doc['steps'][0]
    elif mutation == 'extra_step_key': doc['steps'][0]['extra'] = True
    elif mutation == 'extra_op_key': doc['steps'][0]['operation']['extra'] = True
    elif mutation == 'unknown_op': doc['steps'][0]['operation']['op'] = 'exec'
    elif mutation == 'excess_steps': doc['steps'] = [doc['steps'][0]] * (MAX_STEPS + 1)
    raw = canonical_json_v1(doc)
    with pytest.raises(SparseErrorV1):
        replay_sparse_v1(raw, digest(raw))


def test_write_requires_activation_and_schema_match():
    s = spec()
    empty = empty_sparse_v1(s)
    with pytest.raises(SparseErrorV1, match='activation'):
        write_v1(empty, (0, 0), row(s))
    field = activate_v1(empty, (0, 0))
    other = replace(s, record=replace(s.record, name='Other'))
    with pytest.raises(SparseErrorV1):
        write_v1(field, (0, 0), row(other))
    with pytest.raises(SparseErrorV1):
        create_replay_v1(s, ({'op': 'write', 'coordinate': [0, 0], 'values': {'value': 1, 'speed': [0.0, 0.0]}},))
