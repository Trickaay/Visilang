"""Offline typed records, three layouts, and externally pinned sparse replay."""
import hashlib

from relativity_kernel_dsl.record_fields_v1 import (
    parse_record_v1, make_record_v1, pack_records_v1, unpack_records_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseSpecV1, create_replay_v1, replay_sparse_v1, active_coordinates_v1,
)


def main():
    schema = parse_record_v1('record Cell:\n    count: i32\n    velocity: vec3\n')
    value = make_record_v1(schema, {'count': 7, 'velocity': (1.0, -0.0, 3.0)})
    for layout in ('DENSE', 'AOS', 'SOA'):
        packed = pack_records_v1(schema, (value,), layout)
        assert unpack_records_v1(packed) == (value,)
        print(layout, sum(len(data) for _, data in packed.buffers), 'payload bytes')
    spec = SparseSpecV1(schema, (16, 16), (4, 4), 4, 'AOS')
    replay = create_replay_v1(spec, (
        {'op': 'activate', 'coordinate': [2, 3]},
        {'op': 'write', 'coordinate': [2, 3],
         'values': {'count': 7, 'velocity': [1.0, -0.0, 3.0]}},
    ))
    # Keep this pin independently when saving a real replay. A digest supplied
    # alongside untrusted input is not independent authentication.
    retained_pin = hashlib.sha256(replay).hexdigest()
    field = replay_sparse_v1(replay, retained_pin)
    print('Active coordinates:', active_coordinates_v1(field))


if __name__ == '__main__':
    main()
