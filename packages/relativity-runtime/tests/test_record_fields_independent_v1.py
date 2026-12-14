"""Independent literal-byte and failure-boundary checks for record storage."""
from dataclasses import FrozenInstanceError, replace
import math
import struct

import pytest

from relativity_kernel_dsl.record_fields_v1 import (
    MAX_MEMBERS, MAX_RECORDS, PackedRecordsV1, RecordErrorV1, RecordMemberV1,
    RecordSchemaV1, RecordValueV1, make_record_v1, member_v1,
    pack_records_v1, parse_record_v1, plan_record_layout_v1,
    schema_document_v1, schema_from_document_v1, schema_sha256_v1,
    unpack_records_v1, validate_record_v1, validate_schema_v1, zero_record_v1,
)


ALL = '''record Sample:
    signed: i32
    unsigned: u32
    scalar: f32
    pair: vec2
    triple: vec3
    quad: vec4
'''
LAYOUTS = ('DENSE', 'AOS', 'SOA')


def all_records():
    schema = parse_record_v1(ALL)
    records = tuple(make_record_v1(schema, row) for row in (
        dict(signed=-2**31, unsigned=2**32-1, scalar=-0.0,
             pair=(1.0, 2.0), triple=(3.0, 4.0, 5.0), quad=(6.0, 7.0, 8.0, 9.0)),
        dict(signed=2**31-1, unsigned=0, scalar=2**-149,
             pair=(-1.0, -2.0), triple=(-3.0, -4.0, -5.0), quad=(-6.0, -7.0, -8.0, -9.0)),
    ))
    return schema, records


def test_all_types_literal_aos_bytes_and_layout():
    schema, records = all_records()
    plan = plan_record_layout_v1(schema, 2, 'AOS')
    abi = plan.physical.buffers[0].record_layout
    assert abi.stride == 64
    assert [m.offset for m in abi.members] == [0, 4, 8, 16, 32, 48]
    expected = (
        bytes.fromhex('00000080 ffffffff 00000080 00000000')
        + struct.pack('<2f', 1, 2) + bytes(8)
        + struct.pack('<3f', 3, 4, 5) + bytes(4)
        + struct.pack('<4f', 6, 7, 8, 9)
        + bytes.fromhex('ffffff7f 00000000 01000000 00000000')
        + struct.pack('<2f', -1, -2) + bytes(8)
        + struct.pack('<3f', -3, -4, -5) + bytes(4)
        + struct.pack('<4f', -6, -7, -8, -9)
    )
    packed = pack_records_v1(schema, records, 'AOS')
    assert packed.buffers[0][1] == expected
    assert unpack_records_v1(packed) == records


@pytest.mark.parametrize('layout', ['DENSE', 'SOA'])
def test_all_types_literal_column_bytes(layout):
    schema, records = all_records()
    expected = (
        bytes.fromhex('00000080 ffffff7f'), bytes.fromhex('ffffffff 00000000'),
        bytes.fromhex('00000080 01000000'), struct.pack('<4f', 1, 2, -1, -2),
        struct.pack('<3f', 3, 4, 5) + bytes(4) + struct.pack('<3f', -3, -4, -5) + bytes(4),
        struct.pack('<8f', 6, 7, 8, 9, -6, -7, -8, -9),
    )
    packed = pack_records_v1(schema, records, layout)
    assert tuple(data for _, data in packed.buffers) == expected
    assert unpack_records_v1(packed) == records


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('bits', ['00000000', '00000080', '01000000', 'ffff7f00', '00008000', 'ffff7f7f'])
def test_f32_bit_patterns_preserved(layout, bits):
    schema = parse_record_v1('record F:\n    x: f32\n')
    raw = bytes.fromhex(bits)
    value = make_record_v1(schema, {'x': struct.unpack('<f', raw)[0]})
    packed = pack_records_v1(schema, (value,), layout)
    assert packed.buffers[0][1] == raw
    decoded = unpack_records_v1(packed)[0]
    assert struct.pack('<f', member_v1(schema, decoded, 'x')) == raw


@pytest.mark.parametrize('source, expected', [
    (1.0 + 2**-24, '0000803f'),  # ties-to-even, lower mantissa even
    (1.0 + 3 * 2**-24, '0200803f'),  # ties-to-even, upper mantissa even
    (2**-150, '00000000'), (-2**-150, '00000080'),
])
def test_f32_rounding_is_explicit_and_stable(source, expected):
    schema = parse_record_v1('record F:\n    x: f32\n')
    value = make_record_v1(schema, {'x': source})
    assert struct.pack('<f', member_v1(schema, value, 'x')).hex() == expected
    validate_record_v1(schema, value)


@pytest.mark.parametrize('value', [True, 0, math.inf, -math.inf, math.nan, 3.4028236e38, '1.0'])
def test_f32_does_not_coerce_or_admit_nonfinite(value):
    with pytest.raises(RecordErrorV1):
        make_record_v1(parse_record_v1('record F:\n    x: f32\n'), {'x': value})


@pytest.mark.parametrize('value', [-1, 2**32, True, 0.0, 2**100])
def test_u32_range_and_exact_integer_boundaries(value):
    with pytest.raises(RecordErrorV1):
        make_record_v1(parse_record_v1('record U:\n    x: u32\n'), {'x': value})


@pytest.mark.parametrize('value', [[1.0, 2.0], (1.0,), (1.0, 2.0, 3.0), (1.0, 2), (True, 2.0)])
def test_vector_shape_and_component_contract(value):
    with pytest.raises(RecordErrorV1):
        make_record_v1(parse_record_v1('record V:\n    x: vec2\n'), {'x': value})


@pytest.mark.parametrize('layout', LAYOUTS)
def test_shared_immutable_input_records_are_copied_into_valid_layout(layout):
    schema, records = all_records()
    # Shared immutable values are legal at the record API; the layout bridge
    # must still satisfy the lower-level packer's separate ownership rule.
    reused = (records[0], records[0], records[0])
    assert unpack_records_v1(pack_records_v1(schema, reused, layout)) == reused


@pytest.mark.parametrize('attack', ['profile', 'member_type', 'name', 'duplicate', 'mutable', 'too_many'])
def test_schema_validation_fails_closed(attack):
    schema = parse_record_v1('record A:\n    x: i32\n')
    candidates = {
        'profile': replace(schema, numeric_profile='float64'),
        'member_type': replace(schema, members=(RecordMemberV1('x', 'f64'),)),
        'name': replace(schema, name='A\nfield injected: i32[]'),
        'duplicate': replace(schema, members=(schema.members[0], schema.members[0])),
        'mutable': replace(schema, members=list(schema.members)),
        'too_many': replace(schema, members=tuple(RecordMemberV1(f'x{i}', 'i32') for i in range(MAX_MEMBERS + 1))),
    }
    with pytest.raises(RecordErrorV1):
        validate_schema_v1(candidates[attack])


def test_schema_document_is_detached_strict_and_identity_bound():
    schema, _ = all_records()
    doc = schema_document_v1(schema)
    assert schema_from_document_v1(doc) == schema
    original_hash = schema_sha256_v1(schema)
    doc['members'][0]['name'] = 'changed'
    assert schema_sha256_v1(schema) == original_hash
    assert schema_sha256_v1(schema_from_document_v1(doc)) != original_hash
    doc['unexpected'] = True
    with pytest.raises(RecordErrorV1):
        schema_from_document_v1(doc)


@pytest.mark.parametrize('attack', ['wrong_schema', 'mutable', 'unrounded', 'wrong_type'])
def test_forged_record_cannot_bypass_validation(attack):
    schema = parse_record_v1('record F:\n    x: f32\n')
    row = make_record_v1(schema, {'x': 1.0})
    bad = {
        'wrong_schema': replace(row, schema_sha256='0' * 64),
        'mutable': replace(row, values=[1.0]),
        'unrounded': replace(row, values=(1.00000006,)),
        'wrong_type': replace(row, values=(1,)),
    }[attack]
    with pytest.raises(RecordErrorV1):
        pack_records_v1(schema, (bad,), 'AOS')


@pytest.mark.parametrize('extent', [-1, True, MAX_RECORDS + 1, 1.0])
def test_plan_rejects_invalid_bounds_before_allocating(extent):
    with pytest.raises(RecordErrorV1):
        plan_record_layout_v1(parse_record_v1('record A:\n    x: i32\n'), extent, 'AOS')


@pytest.mark.parametrize('attack', ['missing', 'extra', 'duplicate', 'reordered', 'truncated', 'extended', 'mutable_bytes'])
def test_invalid_physical_storage_is_rejected(attack):
    schema, rows = all_records()
    packed = pack_records_v1(schema, rows, 'SOA')
    buffers = packed.buffers
    bad = {
        'missing': buffers[:-1],
        'extra': buffers + (('extra', b''),),
        'duplicate': (buffers[0],) + buffers[:-1],
        'reordered': tuple(reversed(buffers)),
        'truncated': ((buffers[0][0], buffers[0][1][:-1]),) + buffers[1:],
        'extended': ((buffers[0][0], buffers[0][1] + b'\0'),) + buffers[1:],
        'mutable_bytes': ((buffers[0][0], bytearray(buffers[0][1])),) + buffers[1:],
    }[attack]
    with pytest.raises(RecordErrorV1):
        unpack_records_v1(replace(packed, buffers=bad))


@pytest.mark.parametrize('layout, buffer_index, offset', [('AOS', 0, 12), ('AOS', 0, 24), ('AOS', 0, 44), ('SOA', 4, 12), ('DENSE', 4, 12)])
def test_nonzero_padding_rejected(layout, buffer_index, offset):
    schema, rows = all_records()
    packed = pack_records_v1(schema, rows, layout)
    buffers = list(packed.buffers)
    name, payload = buffers[buffer_index]
    buffers[buffer_index] = name, payload[:offset] + b'\1' + payload[offset + 1:]
    with pytest.raises(RecordErrorV1):
        unpack_records_v1(replace(packed, buffers=tuple(buffers)))


@pytest.mark.parametrize('bits', ['0000807f', '000080ff', '0100c07f'])
def test_nonfinite_physical_payload_rejected(bits):
    schema = parse_record_v1('record F:\n    x: f32\n')
    packed = pack_records_v1(schema, (zero_record_v1(schema),), 'AOS')
    with pytest.raises(RecordErrorV1):
        unpack_records_v1(replace(packed, buffers=((packed.buffers[0][0], bytes.fromhex(bits)),)))


def test_record_and_schema_are_immutable_and_member_access_is_checked():
    schema, rows = all_records()
    with pytest.raises(FrozenInstanceError):
        schema.name = 'Changed'
    with pytest.raises(FrozenInstanceError):
        rows[0].values = ()
    with pytest.raises(RecordErrorV1):
        member_v1(schema, rows[0], 'missing')
    other = replace(schema, name='Other')
    with pytest.raises(RecordErrorV1):
        member_v1(other, rows[0], 'signed')
