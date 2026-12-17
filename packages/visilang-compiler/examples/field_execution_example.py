"""One real checked addition through the unchanged LayoutIR CPU interpreter."""
import hashlib
import json

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, member_v1
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1, empty_sparse_v1, activate_v1, read_v1
from relativity_kernel_dsl.field_execution_v1 import (
    prepare_sparse_v1, add_constant_v1, execute_prepared_v1, replay_execution_v1,
)


def main():
    schema = parse_record_v1('record Cell:\n    count: i32\n    velocity: vec3\n')
    source = activate_v1(empty_sparse_v1(SparseSpecV1(schema, (8, 8), (2, 2), 4, 'AOS')), (1, 2))
    prepared = prepare_sparse_v1(source)
    # In a persisted workflow, retain these pins independently of untrusted input.
    input_pin = prepared.input_sha256
    result = execute_prepared_v1(prepared, add_constant_v1(schema, 'count', 7),
                                 expected_input_sha256=input_pin, max_steps=7)
    replay_pin = hashlib.sha256(result.replay).hexdigest()
    replayed = replay_execution_v1(result.replay, replay_pin)
    if replayed.output_snapshot != result.output_snapshot:
        raise ValueError('replay mismatch')
    print('Original count:', member_v1(schema, read_v1(source, (1, 2)), 'count'))
    print('Executed count:', member_v1(schema, read_v1(result.output, (1, 2)), 'count'))
    print('Interpreter steps:', json.loads(result.receipt)['interpreter']['steps'])
    print('Replay SHA-256:', replay_pin)


if __name__ == '__main__':
    main()
