import struct

import pytest

from relativity_kernel_dsl.record_fields_v1 import (
    RecordErrorV1, parse_record_v1, make_record_v1, member_v1,
    pack_records_v1, unpack_records_v1, plan_record_layout_v1,
)


SOURCE = 'record Particle:\n    position: vec3\n    count: i32\n    weight: f32\n'


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_record_layout_roundtrip_and_binary32_policy(layout):
    schema = parse_record_v1(SOURCE)
    value = make_record_v1(schema, {'position': (1.0, -0.0, 3.0), 'count': -2147483648,
                                    'weight': 1.00000006})
    packed = pack_records_v1(schema, (value,), layout)
    decoded = unpack_records_v1(packed)
    assert decoded == (value,)
    assert struct.pack('<f', member_v1(schema, decoded[0], 'weight')).hex() == '0100803f'
    assert struct.pack('<f', member_v1(schema, decoded[0], 'position')[1]).hex() == '00000080'
    if layout == 'AOS':
        assert packed.buffers[0][1] == (struct.pack('<3f', 1, -0.0, 3) + bytes(4)
                                      + struct.pack('<if', -2147483648, 1.00000006) + bytes(8))


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_empty_record_storage(layout):
    schema = parse_record_v1(SOURCE)
    packed = pack_records_v1(schema, (), layout)
    assert unpack_records_v1(packed) == ()
    assert all(data == b'' for _, data in packed.buffers)


@pytest.mark.parametrize('source', [
    'record A:\n    x: f64\n', 'record A:\n    x: int\n',
    'record A:\n    x: f32\n    x: i32\n', 'record A:\n',
    'record A:\n    x: Other\n', 'record A:\n    def x():\n',
])
def test_bad_declarations_rejected(source):
    with pytest.raises(RecordErrorV1):
        parse_record_v1(source)


@pytest.mark.parametrize('values', [
    {'x': True}, {'x': 2**31}, {'x': -2**31-1}, {'x': 1.0}, {}, {'x': 1, 'y': 2},
])
def test_no_integer_coercion(values):
    with pytest.raises(RecordErrorV1):
        make_record_v1(parse_record_v1('record A:\n    x: i32\n'), values)


def test_plan_uses_existing_layout_ir():
    schema = parse_record_v1(SOURCE)
    plan = plan_record_layout_v1(schema, 2, 'AOS')
    assert plan.physical.buffers[0].record_layout.stride == 32
    assert plan.logical.bundles[0].members[0][0] == 'position'
