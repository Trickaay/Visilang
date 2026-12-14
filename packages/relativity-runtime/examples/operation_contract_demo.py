"""Fixture-only host-pinned contract execution; grants no source authority."""
import hashlib
import json

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, make_record_v1, pack_records_v1
from relativity_kernel_dsl.field_execution_v1 import prepare_records_v1, add_constant_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.operation_contract_v1 import (
    CAPABILITY_IDENTITY, catalog_bytes_v1, draft_contract_v1, contract_sha256_v1,
    check_contract_v1, execute_contract_v1, replay_contract_v1,
)


def main():
    schema = parse_record_v1('record Cell:\n    count: i32\n    marker: vec3\n')
    value = make_record_v1(schema, {'count': 4, 'marker': (1.0, -0.0, 3.0)})
    prepared = prepare_records_v1(pack_records_v1(schema, (value,), 'AOS'))
    operation = add_constant_v1(schema, 'count', 3)
    # EXAMPLE ONLY: a real host must supply its own reviewed catalog and pins.
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(CAPABILITY_IDENTITY, HEADLESS_EXECUTABLE,
        None, hashlib.sha256(b'demo fixture only; not production evidence').hexdigest()),))
    contract = draft_contract_v1(prepared, operation, catalog, contract_id='demo/add-count', max_steps=7)
    pins = dict(expected_input_sha256=prepared.input_sha256,
                expected_contract_sha256=contract_sha256_v1(contract),
                expected_catalog_sha256=hashlib.sha256(catalog_bytes_v1(catalog)).hexdigest(), max_steps=7)
    checked = check_contract_v1(prepared, operation, contract, catalog=catalog, **pins)
    result = execute_contract_v1(prepared, operation, contract, checked, catalog=catalog, **pins)
    replayed = replay_contract_v1(result.replay, hashlib.sha256(result.replay).hexdigest(),
                                **{k: v for k, v in pins.items() if k != 'max_steps'})
    if replayed.receipt != result.receipt:
        raise ValueError('replay mismatch')
    print(json.dumps(json.loads(result.receipt), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
