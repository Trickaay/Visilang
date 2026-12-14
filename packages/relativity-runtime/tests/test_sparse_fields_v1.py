from dataclasses import replace
import hashlib
import json

import pytest

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, make_record_v1, member_v1
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseErrorV1, SparseSpecV1, empty_sparse_v1, activate_v1, deactivate_v1,
    write_v1, read_v1, is_active_v1, active_coordinates_v1, dump_sparse_v1,
    load_sparse_v1, create_replay_v1, replay_sparse_v1,
)


def spec(layout='AOS', max_blocks=4, shape=(5, 3)):
    return SparseSpecV1(parse_record_v1('record Cell:\n    count: i32\n    weight: f32\n'),
                        shape, (2, 2), max_blocks, layout)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_sparse_lifecycle_and_preservation(layout):
    config = spec(layout)
    original = empty_sparse_v1(config)
    field = activate_v1(original, (4, 2))
    assert not is_active_v1(original, (4, 2))
    assert is_active_v1(field, (4, 2))
    assert member_v1(config.record, read_v1(field, (4, 2)), 'count') == 0
    value = make_record_v1(config.record, {'count': 7, 'weight': -0.0})
    field = write_v1(field, (4, 2), value)
    assert read_v1(field, (4, 2)) == value
    assert active_coordinates_v1(field) == ((4, 2),)
    serialized = dump_sparse_v1(field)
    pin = hashlib.sha256(serialized).hexdigest()
    assert dump_sparse_v1(load_sparse_v1(serialized, pin)) == serialized
    assert deactivate_v1(field, (4, 2)) == original


def test_capacity_inactive_writes_and_coordinate_errors_are_atomic():
    config = spec(max_blocks=1)
    field = activate_v1(empty_sparse_v1(config), (0, 0))
    before = dump_sparse_v1(field)
    for coordinate in ((2, 2), (-1, 0), (5, 0), (True, 0), (0,), [0, 0]):
        with pytest.raises(SparseErrorV1):
            activate_v1(field, coordinate)
        assert dump_sparse_v1(field) == before
    with pytest.raises(SparseErrorV1):
        write_v1(field, (0, 1), read_v1(field, (0, 0)))


def test_replay_recomputes_every_checkpoint_and_requires_external_pin():
    config = spec()
    operations = (
        {'op': 'activate', 'coordinate': [1, 2]},
        {'op': 'write', 'coordinate': [1, 2], 'values': {'count': 9, 'weight': 0.5}},
        {'op': 'activate', 'coordinate': [0, 0]},
        {'op': 'deactivate', 'coordinate': [1, 2]},
    )
    data = create_replay_v1(config, operations)
    pin = hashlib.sha256(data).hexdigest()
    field = replay_sparse_v1(data, pin)
    assert active_coordinates_v1(field) == ((0, 0),)
    with pytest.raises(SparseErrorV1):
        replay_sparse_v1(data, '0' * 64)
    changed = json.loads(data)
    changed['steps'][1]['state_sha256'] = '0' * 64
    tampered = (json.dumps(changed, sort_keys=True, separators=(',', ':')) + '\n').encode()
    with pytest.raises(SparseErrorV1):
        replay_sparse_v1(tampered, hashlib.sha256(tampered).hexdigest())


def test_3d_partial_tiles_and_stable_global_iteration():
    config = replace(spec(), shape=(3, 3, 3), tile_shape=(2, 2, 2))
    field = empty_sparse_v1(config)
    for coordinate in ((2, 2, 2), (0, 1, 1), (1, 0, 0)):
        field = activate_v1(field, coordinate)
    assert active_coordinates_v1(field) == ((0, 1, 1), (1, 0, 0), (2, 2, 2))
