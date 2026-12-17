"""Independent byte oracles and rejection checks for pointwise execution."""
from dataclasses import replace
import hashlib
import itertools
import json
import math
import struct

import pytest

from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1, parse_record_v1, make_record_v1,
    pack_records_v1, unpack_records_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseSpecV1, empty_sparse_v1, activate_v1, write_v1, read_v1,
    active_coordinates_v1, dump_sparse_v1,
)
from relativity_kernel_dsl.field_execution_v1 import (
    FieldExecutionErrorV1, prepare_records_v1, prepare_sparse_v1,
    add_constant_v1, execute_prepared_v1, replay_execution_v1,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def setup(kind='i32', values=(1, 2, 3), layout='AOS'):
    schema = parse_record_v1(f'record Sample:\n    marker: vec3\n    value: {kind}\n    tail: u32\n')
    records = tuple(make_record_v1(schema, {
        'marker': (float(i), -0.0, math.ldexp(1.0, -149)), 'value': value, 'tail': 2**32-1-i,
    }) for i, value in enumerate(values))
    packed = pack_records_v1(schema, records, layout)
    return schema, records, packed


def run(prepared, operation, **kwargs):
    return execute_prepared_v1(prepared, operation, expected_input_sha256=prepared.input_sha256, **kwargs)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('kind,values,operand,expected', [
    ('i32', (-2**31, -1, 2**31-2), 1, (-2**31+1, 0, 2**31-1)),
    ('i32', (0, 2**31-1, 1), -2**31, (-2**31, -1, -2**31+1)),
    ('u32', (0, 1, 2**32-2), 1, (1, 2, 2**32-1)),
    ('u32', (0, 0, 0), 2**32-1, (2**32-1,)*3),
    ('f32', (2**24*1.0, -0.0, math.ldexp(1.0, -149)), 1.0, (2**24*1.0, 1.0, 1.0)),
    ('f32', (-0.0, 0.0, -math.ldexp(1.0, -149)), -0.0, (-0.0, 0.0, -math.ldexp(1.0, -149))),
    ('f32', (0.0, math.ldexp(1.0, -149), -math.ldexp(1.0, -149)), math.ldexp(1.0, -149),
     (math.ldexp(1.0, -149), math.ldexp(1.0, -148), 0.0)),
])
def test_literal_physical_outputs_and_interpreter_receipts(layout, kind, values, operand, expected):
    schema, records, packed = setup(kind, values, layout)
    prepared = prepare_records_v1(packed)
    result = run(prepared, add_constant_v1(schema, 'value', operand), max_steps=21)
    format_ = {'i32': 'i', 'u32': 'I', 'f32': 'f'}[kind]
    markers = [struct.pack('<3f', *record.values[0]) + bytes(4) for record in records]
    scalars = [struct.pack('<'+format_, value) for value in expected]
    tails = [struct.pack('<I', record.values[2]) for record in records]
    if layout == 'AOS':
        assert result.output.buffers[0][1] == b''.join(
            marker+scalar+tail+bytes(8) for marker, scalar, tail in zip(markers, scalars, tails))
    else:
        assert tuple(data for _, data in result.output.buffers) == (
            b''.join(markers), b''.join(scalars), b''.join(tails))
    receipt = json.loads(result.receipt)
    assert receipt['visited_coordinates'] == [[0], [1], [2]]
    assert receipt['locations'] == [[0, 0], [0, 1], [0, 2]]
    assert receipt['interpreter']['steps'] == 21
    assert receipt['interpreter']['canaries_preserved'] is True
    assert receipt['interpreter']['direct_native_executed'] is False
    assert receipt['source_authority'] == 'NOT_GRANTED'
    assert receipt['input_sha256'] == prepared.input_sha256
    assert receipt['output_sha256'] == sha(result.output_snapshot)
    assert receipt['operation_sha256'] == sha(canonical_json_v1(receipt['operation']))
    assert replay_execution_v1(result.replay, sha(result.replay)).receipt == result.receipt
    assert unpack_records_v1(packed) == records


@pytest.mark.parametrize('kind,value,operand', [
    ('i32', 2**31-1, 1), ('i32', -2**31, -1),
    ('u32', 2**32-1, 1), ('f32', f32(3.4028234663852886e38), f32(3.4028234663852886e38)),
])
def test_overflow_has_no_partial_output_or_receipt(kind, value, operand):
    zero = 0.0 if kind == 'f32' else 0
    schema, records, packed = setup(kind, (zero, value))
    prepared = prepare_records_v1(packed)
    before = prepared.input_bytes
    with pytest.raises(FieldExecutionErrorV1) as caught:
        run(prepared, add_constant_v1(schema, 'value', operand))
    assert not hasattr(caught.value, 'output')
    assert not hasattr(caught.value, 'receipt')
    assert prepared.input_bytes == before
    assert unpack_records_v1(packed) == records


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_masked_records_preserve_unselected_overflow_and_bytes(layout):
    schema, records, packed = setup('i32', (2**31-1, 5, -2**31), layout)
    prepared = prepare_records_v1(packed, active_indices=(1,))
    result = run(prepared, add_constant_v1(schema, 'value', 1))
    decoded = unpack_records_v1(result.output)
    assert decoded[0] == records[0] and decoded[2] == records[2]
    assert decoded[1].values[1] == 6
    empty = prepare_records_v1(packed, active_indices=())
    unchanged = run(empty, add_constant_v1(schema, 'value', 1), max_steps=0)
    assert unchanged.output == packed
    assert unchanged.output_snapshot == empty.input_bytes
    assert json.loads(unchanged.receipt)['interpreter']['steps'] == 0


@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_partial_tiles_active_zero_and_global_order(rank, layout):
    schema, records, _ = setup('i32', (0, 10, -10), layout)
    field = empty_sparse_v1(SparseSpecV1(schema, (3,)*rank, (2,)*rank, 2**rank, layout))
    coords = ((2,)*rank, (0,)*rank, (1,)*rank)
    oracle = {}
    for coordinate, record in zip(coords, records):
        field = write_v1(activate_v1(field, coordinate), coordinate, record)
        oracle[coordinate] = record
    original = dump_sparse_v1(field)
    prepared = prepare_sparse_v1(field)
    assert prepared.coordinates == tuple(sorted(coords))
    result = run(prepared, add_constant_v1(schema, 'value', 2))
    assert active_coordinates_v1(result.output) == tuple(sorted(coords))
    for coordinate in itertools.product(range(3), repeat=rank):
        value = read_v1(result.output, coordinate)
        if coordinate in oracle:
            assert value.values[1] == oracle[coordinate].values[1] + 2
            assert struct.pack('<3f', *value.values[0]) == struct.pack('<3f', *oracle[coordinate].values[0])
            assert value.values[2] == oracle[coordinate].values[2]
        else:
            assert value.values == ((0.0, 0.0, 0.0), 0, 0)
    assert [(b.coordinate, b.active_mask) for b in result.output.blocks] == [
        (b.coordinate, b.active_mask) for b in field.blocks]
    assert dump_sparse_v1(field) == original
    assert replay_execution_v1(result.replay, sha(result.replay)).output_snapshot == result.output_snapshot


@pytest.mark.parametrize('indices', [[], (True,), (1.0,), (-1,), (3,), (1, 0), (0, 0), (0, 1, 2, 2)])
def test_bad_selection(indices):
    _, _, packed = setup()
    with pytest.raises(FieldExecutionErrorV1):
        prepare_records_v1(packed, active_indices=indices)


@pytest.mark.parametrize('changes', [
    {'mode': 'OTHER'}, {'layout': 'SOA'}, {'input_bytes': b'{}\n'},
    {'input_sha256': '0'*64}, {'schema_sha256': '0'*64}, {'topology_sha256': '0'*64},
    {'coordinates': ((1,), (0,), (2,))}, {'coordinates': ((True,), (1,), (2,))},
    {'coordinates': [(0,), (1,), (2,)]}, {'coordinates': ((0,), (1,))},
    {'locations': ((0, 2), (0, 1), (0, 0))}, {'locations': ((True, 0), (0, 1), (0, 2))},
    {'locations': ((0, -1), (0, 1), (0, 2))}, {'locations': ((0, 0), (0, 0), (0, 2))},
])
def test_prepared_table_forgery(changes):
    schema, _, packed = setup()
    prepared = prepare_records_v1(packed)
    with pytest.raises(FieldExecutionErrorV1):
        execute_prepared_v1(replace(prepared, **changes), add_constant_v1(schema, 'value', 1),
                            expected_input_sha256=prepared.input_sha256)


@pytest.mark.parametrize('changes', [
    {'schema_sha256': '0'*64}, {'member': 'unknown'}, {'member': 'marker'},
    {'dtype': 'u32'}, {'kind': 'CALL_PYTHON'}, {'numeric_profile': 'exact-int'},
    {'operand': True}, {'operand': 1.0}, {'operand': 2**31}, {'member': ['value']},
])
def test_operation_forgery(changes):
    schema, _, packed = setup()
    operation = add_constant_v1(schema, 'value', 1)
    with pytest.raises(FieldExecutionErrorV1):
        run(prepare_records_v1(packed), replace(operation, **changes))


@pytest.mark.parametrize('operand', [True, 1, math.inf, math.nan, 1e40])
def test_float_operand_rejects_coercion_and_nonfinite(operand):
    schema, _, _ = setup('f32', (0.0,))
    with pytest.raises(FieldExecutionErrorV1):
        add_constant_v1(schema, 'value', operand)


def test_float_operand_rounding_is_recorded_and_forged_unrounded_parameter_rejected():
    schema, _, packed = setup('f32', (0.0,))
    op = add_constant_v1(schema, 'value', 1.00000006)
    assert struct.pack('<f', op.operand).hex() == '0100803f'
    result = run(prepare_records_v1(packed), op)
    assert json.loads(result.receipt)['operation']['operand'] == f32(1.00000006)
    with pytest.raises(FieldExecutionErrorV1):
        run(prepare_records_v1(packed), replace(op, operand=1.00000006))


@pytest.mark.parametrize('budget', [True, 1.0, -1, 1_000_001, 0, 20])
def test_step_budget_failures(budget):
    schema, _, packed = setup()
    with pytest.raises(FieldExecutionErrorV1):
        run(prepare_records_v1(packed), add_constant_v1(schema, 'value', 0), max_steps=budget)


def test_new_state_and_changed_selection_require_new_pin():
    schema, _, first = setup(values=(1, 2, 3))
    _, _, second = setup(values=(1, 2, 4))
    old = prepare_records_v1(first)
    for current in (prepare_records_v1(second), prepare_records_v1(first, active_indices=(0,))):
        assert current.input_sha256 != old.input_sha256
        with pytest.raises(FieldExecutionErrorV1):
            execute_prepared_v1(old, add_constant_v1(schema, 'value', 0),
                                expected_input_sha256=current.input_sha256)


def saved_replay():
    schema, _, packed = setup()
    return run(prepare_records_v1(packed), add_constant_v1(schema, 'value', 1)).replay


@pytest.mark.parametrize('attack', [
    'receipt_status', 'authority', 'native', 'output_hash', 'input_hash', 'visits', 'locations',
    'steps', 'canaries', 'operation_value', 'selection', 'profile', 'budget', 'extra', 'missing',
])
def test_replay_forgery_rejected_even_with_recomputed_outer_digest(attack):
    doc = json.loads(saved_replay())
    receipt = doc['receipt']
    if attack == 'receipt_status': receipt['status'] = 'FAIL'
    elif attack == 'authority': receipt['source_authority'] = 'GRANTED'
    elif attack == 'native': receipt['native_execution'] = 'PASS'
    elif attack == 'output_hash': receipt['output_sha256'] = '0'*64
    elif attack == 'input_hash': receipt['input_sha256'] = '0'*64
    elif attack == 'visits': receipt['visited_coordinates'].reverse()
    elif attack == 'locations': receipt['locations'][0] = [0, 2]
    elif attack == 'steps': receipt['interpreter']['steps'] = 0
    elif attack == 'canaries': receipt['interpreter']['canaries_preserved'] = False
    elif attack == 'operation_value': doc['operation']['operand'] = 2
    elif attack == 'selection': doc['input']['active_indices'] = [0]
    elif attack == 'profile': doc['operation']['numeric_profile'] = 'float64'
    elif attack == 'budget': doc['max_steps'] = 20
    elif attack == 'extra': doc['extra'] = 'ignored?'
    elif attack == 'missing': del doc['receipt']
    data = canonical_json_v1(doc)
    with pytest.raises(FieldExecutionErrorV1):
        replay_execution_v1(data, sha(data))


@pytest.mark.parametrize('data', [b'{}', b'[]\n', b'{"x":1,"x":2}\n', b'{"x":NaN}\n', b'\xff', b'['*1200+b']'*1200])
def test_replay_malformed_canonical_boundary(data):
    with pytest.raises(FieldExecutionErrorV1):
        replay_execution_v1(data, sha(data))


def test_replay_requires_separately_supplied_exact_pin():
    data = saved_replay()
    for pin in (None, True, '0'*64, sha(data).upper(), ''):
        with pytest.raises(FieldExecutionErrorV1):
            replay_execution_v1(data, pin)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_empty_sparse_state_executes_zero_invocations(layout):
    schema, _, _ = setup()
    field = empty_sparse_v1(SparseSpecV1(schema, (3, 3), (2, 2), 4, layout))
    prepared = prepare_sparse_v1(field)
    result = run(prepared, add_constant_v1(schema, 'value', 1), max_steps=0)
    assert result.output == field
    assert result.output_snapshot == dump_sparse_v1(field)
    assert json.loads(result.receipt)['visited_coordinates'] == []
    assert replay_execution_v1(result.replay, sha(result.replay)).receipt == result.receipt
