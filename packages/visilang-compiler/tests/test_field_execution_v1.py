from dataclasses import replace
import hashlib
import struct

import pytest

from relativity_kernel_dsl.record_fields_v1 import (
    parse_record_v1, make_record_v1, pack_records_v1, unpack_records_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseSpecV1, empty_sparse_v1, activate_v1, write_v1, read_v1, dump_sparse_v1,
)
from relativity_kernel_dsl.field_execution_v1 import (
    FieldExecutionErrorV1, prepare_records_v1, prepare_sparse_v1, add_constant_v1,
    execute_prepared_v1, replay_execution_v1,
)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('kind,initial,operand,expected', [
    ('i32', -5, 3, -2), ('u32', 2, 7, 9), ('f32', 16777216.0, 1.0, 16777216.0),
])
def test_dense_sparse_execute_and_replay(layout, kind, initial, operand, expected):
    schema = parse_record_v1(f'record Cell:\n    value: {kind}\n    marker: vec3\n')
    value = make_record_v1(schema, {'value': initial, 'marker': (1.0, -0.0, 3.0)})
    dense = pack_records_v1(schema, (value, value), layout)
    sparse = empty_sparse_v1(SparseSpecV1(schema, (3, 3), (2, 2), 4, layout))
    sparse = write_v1(activate_v1(sparse, (2, 2)), (2, 2), value)
    before = dump_sparse_v1(sparse)
    for prepared in (prepare_records_v1(dense, active_indices=(1,)), prepare_sparse_v1(sparse)):
        operation = add_constant_v1(schema, 'value', operand)
        result = execute_prepared_v1(prepared, operation, expected_input_sha256=prepared.input_sha256)
        output = (unpack_records_v1(result.output)[1] if prepared.mode == 'RECORDS'
                  else read_v1(result.output, (2, 2)))
        assert output.values[0] == expected
        assert struct.pack('<3f', *output.values[1]) == struct.pack('<3f', *value.values[1])
        replayed = replay_execution_v1(result.replay, hashlib.sha256(result.replay).hexdigest())
        assert replayed.receipt == result.receipt
        assert replayed.output_snapshot == result.output_snapshot
        if prepared.mode == 'RECORDS':
            assert unpack_records_v1(result.output)[0] == value
    assert dump_sparse_v1(sparse) == before


def test_checked_overflow_stale_input_budget_and_forged_table():
    schema = parse_record_v1('record C:\n    value: i32\n')
    packed = pack_records_v1(schema, (make_record_v1(schema, {'value': 2**31-1}),), 'AOS')
    prepared = prepare_records_v1(packed)
    with pytest.raises(FieldExecutionErrorV1, match='interpreter'):
        execute_prepared_v1(prepared, add_constant_v1(schema, 'value', 1),
                            expected_input_sha256=prepared.input_sha256)
    operation = add_constant_v1(schema, 'value', 0)
    with pytest.raises(FieldExecutionErrorV1):
        execute_prepared_v1(prepared, operation, expected_input_sha256='0'*64)
    with pytest.raises(FieldExecutionErrorV1):
        execute_prepared_v1(prepared, operation, expected_input_sha256=prepared.input_sha256, max_steps=6)
    result = execute_prepared_v1(prepared, operation, expected_input_sha256=prepared.input_sha256, max_steps=7)
    assert result.output == packed
    with pytest.raises(FieldExecutionErrorV1):
        execute_prepared_v1(replace(prepared, coordinates=((1,),)), operation,
                            expected_input_sha256=prepared.input_sha256)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_empty_execution_with_zero_budget(layout):
    schema = parse_record_v1('record C:\n    value: f32\n')
    prepared = prepare_records_v1(pack_records_v1(schema, (), layout))
    result = execute_prepared_v1(prepared, add_constant_v1(schema, 'value', -0.0),
                                expected_input_sha256=prepared.input_sha256, max_steps=0)
    assert unpack_records_v1(result.output) == ()
