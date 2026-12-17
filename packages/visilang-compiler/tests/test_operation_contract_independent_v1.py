"""Independent contract-boundary checks; fixture catalogs grant no real authority."""
from dataclasses import replace
import hashlib
import json
import struct

import pytest

from relativity_kernel_dsl import field_execution_v1 as executor
from relativity_kernel_dsl import operation_contract_v1 as contract
from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1, parse_record_v1, make_record_v1,
    pack_records_v1, unpack_records_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseSpecV1, empty_sparse_v1, activate_v1, write_v1, read_v1, dump_sparse_v1,
)
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
    HEADLESS_CONTRACT_ONLY, UNSUPPORTED, TARGET_UNSUPPORTED,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def case(layout='AOS', dtype='i32', initial=5, operand=2, mode='RECORDS', *, status=HEADLESS_EXECUTABLE,
         identity=None, empty=False):
    schema = parse_record_v1(f'record Sample:\n    value: {dtype}\n    marker: vec3\n')
    row = make_record_v1(schema, {'value': initial, 'marker': (1.25, -0.0, 4.5)})
    if mode == 'RECORDS':
        value = pack_records_v1(schema, (row, row, row), layout)
        prepared = executor.prepare_records_v1(value, active_indices=() if empty else (0, 2))
    else:
        dims = 2 if mode == 'SPARSE2' else 3
        value = empty_sparse_v1(SparseSpecV1(schema, (3,) * dims, (2,) * dims, 8, layout))
        if not empty:
            for point in [(0,) * dims, (2,) * dims]:
                value = write_v1(activate_v1(value, point), point, row)
        prepared = executor.prepare_sparse_v1(value)
    op = executor.add_constant_v1(schema, 'value', operand)
    entry = CapabilityCatalogEntryV1(identity or contract.CAPABILITY_IDENTITY, status,
        TARGET_UNSUPPORTED if status == UNSUPPORTED else None, sha(b'independent fixture only'))
    catalog = CapabilityCatalogV1((entry,))
    draft = contract.draft_contract_v1(prepared, op, catalog, contract_id='independent/add', max_steps=14)
    pins = dict(expected_input_sha256=prepared.input_sha256,
                expected_contract_sha256=sha(draft.document),
                expected_catalog_sha256=sha(contract.catalog_bytes_v1(catalog)), max_steps=0 if empty else 14)
    return prepared, op, catalog, draft, pins


def checked(case_data):
    prepared, op, catalog, draft, pins = case_data
    return contract.check_contract_v1(prepared, op, draft, catalog=catalog, **pins)


def execute(case_data, plan=None):
    prepared, op, catalog, draft, pins = case_data
    return contract.execute_contract_v1(prepared, op, draft, checked(case_data) if plan is None else plan,
        catalog=catalog, **pins)


def replay(result, pins):
    return contract.replay_contract_v1(result.replay, sha(result.replay),
        **{key: value for key, value in pins.items() if key != 'max_steps'})


def no_dispatch(monkeypatch):
    def prohibited(*args, **kwargs):
        pytest.fail('executor dispatched despite rejected contract')
    monkeypatch.setattr(executor, 'execute_prepared_v1', prohibited)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('mode', ['RECORDS', 'SPARSE2', 'SPARSE3'])
@pytest.mark.parametrize('dtype,initial,operand,expected', [
    ('i32', -9, 4, -5), ('u32', 2**32-3, 2, 2**32-1),
    ('f32', 16777216.0, 1.0, 16777216.0), ('f32', -0.0, -0.0, -0.0),
])
def test_numeric_frame_topology_and_replay(layout, mode, dtype, initial, operand, expected):
    data = case(layout, dtype, initial, operand, mode)
    prepared, _, _, _, pins = data
    original = prepared.input_bytes
    result = execute(data)
    if mode == 'RECORDS':
        rows = unpack_records_v1(result.output)
        targets = (rows[0], rows[2])
        assert rows[1].values[0] == initial
        before = executor.prepare_snapshot_v1('RECORDS', original, sha(original))
        after = executor.prepare_records_v1(result.output, active_indices=(0, 2))
        assert before.topology_sha256 == after.topology_sha256
    else:
        dims = 2 if mode == 'SPARSE2' else 3
        targets = tuple(read_v1(result.output, (i,) * dims) for i in (0, 2))
        assert read_v1(result.output, (1,) * dims).values[0] == 0
        assert prepared.topology_sha256 == executor.prepare_sparse_v1(result.output).topology_sha256
    for row in targets:
        if dtype == 'f32':
            assert struct.pack('<f', row.values[0]) == struct.pack('<f', expected)
        else:
            assert row.values[0] == expected
        assert struct.pack('<3f', *row.values[1]) == struct.pack('<3f', 1.25, -0.0, 4.5)
    repeated = replay(result, pins)
    assert repeated.receipt == result.receipt
    assert repeated.output_snapshot == result.output_snapshot
    assert prepared.input_bytes == original
    receipt = json.loads(result.receipt)
    assert receipt['formal_proof'] == 'NOT_PROVED'
    assert receipt['source_authority'] == 'NOT_GRANTED'
    assert receipt['native_execution'] == 'NOT_RUN'


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('mode', ['RECORDS', 'SPARSE2', 'SPARSE3'])
def test_empty_selection_with_zero_budget(layout, mode):
    data = case(layout=layout, mode=mode, empty=True)
    result = execute(data)
    assert result.output_snapshot == data[0].input_bytes
    assert replay(result, data[4]).receipt == result.receipt


def test_check_is_inert(monkeypatch):
    data = case()
    no_dispatch(monkeypatch)
    info = json.loads(checked(data).document)
    assert info['execution'] == 'NOT_RUN'
    assert info['effects']['validation_reads'] == ['value', 'marker']
    assert info['effects']['compute_reads'] == ['value']
    assert info['effects']['writes'] == ['value']
    assert info['effects']['external_effects'] == []


@pytest.mark.parametrize('field', ['operation_ref', 'capability', 'artifact_route', 'target'])
def test_each_capability_identity_component_required(monkeypatch, field):
    identity = replace(contract.CAPABILITY_IDENTITY, **{field: 'unreviewed/component'})
    data = case(identity=identity)
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='CAPABILITY_DENIED'):
        execute(data)


@pytest.mark.parametrize('status', [HEADLESS_CONTRACT_ONLY, UNSUPPORTED])
def test_nonexecuting_catalog_status_cannot_dispatch(monkeypatch, status):
    data = case(status=status)
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='CAPABILITY_DENIED'):
        execute(data)


@pytest.mark.parametrize('budget', [-1, 0, 13, 15, True, 14.0, 1000001])
def test_exact_budget_cannot_be_exceeded_or_undersupplied(monkeypatch, budget):
    data = case()
    data[4]['max_steps'] = budget
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='BUDGET_DENIED'):
        execute(data)


@pytest.mark.parametrize('pin', ['expected_input_sha256', 'expected_contract_sha256', 'expected_catalog_sha256'])
def test_execute_rechecks_pins_after_plan(monkeypatch, pin):
    data = case()
    plan = checked(data)
    data[4][pin] = 'f' * 64
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='PIN_MISMATCH'):
        execute(data, plan)


@pytest.mark.parametrize('field,value', [('coordinates', ((1,), (2,))), ('locations', ((0, 1), (0, 2))),
    ('layout', 'SOA'), ('schema_sha256', '0' * 64), ('topology_sha256', '0' * 64)])
def test_prepared_metadata_not_trusted(monkeypatch, field, value):
    data = list(case())
    data[0] = replace(data[0], **{field: value})
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='INVALID_INPUT'):
        execute(data)


@pytest.mark.parametrize('path,value', [
    (('effects', 'writes'), ['value', 'marker']),
    (('effects', 'validation_reads'), ['value']),
    (('effects', 'external_effects'), ['network']),
    (('effects', 'coordinates'), [[0], [1], [2]]),
    (('binding', 'topology_sha256'), '0' * 64),
    (('capability', 'identity', 'target'), 'native'),
    (('limits', 'max_invocations'), 3),
])
def test_repinning_does_not_bless_inconsistent_requirements(monkeypatch, path, value):
    data = list(case())
    doc = json.loads(data[3].document)
    part = doc
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    data[3] = contract.OperationContractV1(canonical_json_v1(doc))
    data[4]['expected_contract_sha256'] = sha(data[3].document)
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='CONTRACT_MISMATCH'):
        execute(data)


def test_catalog_evidence_change_invalidates_old_plan(monkeypatch):
    data = list(case())
    plan = checked(data)
    data[2] = CapabilityCatalogV1((replace(data[2].entries[0], evidence_sha256='a' * 64),))
    data[4]['expected_catalog_sha256'] = sha(contract.catalog_bytes_v1(data[2]))
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='CONTRACT_MISMATCH'):
        execute(data, plan)


@pytest.mark.parametrize('field,value', [('status', 'PROVED'), ('max_steps', 15),
    ('effects', {}), ('typed_ir_sha256', '0' * 64), ('source_authority', 'GRANTED')])
def test_forged_checked_plan_cannot_dispatch(monkeypatch, field, value):
    data = case()
    doc = json.loads(checked(data).document)
    doc[field] = value
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='PLAN_MISMATCH'):
        execute(data, contract.CheckedOperationPlanV1(canonical_json_v1(doc)))


@pytest.mark.parametrize('dtype,initial,operand', [
    ('i32', 2**31-1, 1), ('i32', -(2**31), -1), ('u32', 2**32-1, 1),
    ('f32', 3.4028234663852886e38, 3.4028234663852886e38),
])
def test_overflow_returns_no_contract_result(dtype, initial, operand):
    data = case(dtype=dtype, initial=initial, operand=operand)
    before = data[0].input_bytes
    with pytest.raises(contract.ContractErrorV1, match='EXECUTION_FAILED'):
        execute(data)
    assert data[0].input_bytes == before


@pytest.mark.parametrize('mutation', ['selected_arithmetic', 'unselected_value', 'marker_sign', 'selection'])
def test_independent_postconditions_reject_valid_but_incorrect_output(monkeypatch, mutation):
    data = case()
    real = executor.execute_prepared_v1
    def corrupt(*args, **kwargs):
        result = real(*args, **kwargs)
        rows = list(unpack_records_v1(result.output))
        index = 1 if mutation == 'unselected_value' else 0
        if mutation != 'selection':
            values = dict(zip((m.name for m in result.output.schema.members), rows[index].values))
            if mutation == 'marker_sign':
                values['marker'] = (1.25, 0.0, 4.5)
            else:
                values['value'] += 1
            rows[index] = make_record_v1(result.output.schema, values)
        output = pack_records_v1(result.output.schema, tuple(rows), result.output.layout)
        snapshot = executor.prepare_records_v1(output, active_indices=(0, 1, 2) if mutation == 'selection' else (0, 2))
        return replace(result, output=output, output_snapshot=snapshot.input_bytes)
    monkeypatch.setattr(executor, 'execute_prepared_v1', corrupt)
    with pytest.raises(contract.ContractErrorV1, match='POSTCONDITION_FAILED'):
        execute(data)


@pytest.mark.parametrize('field,value', [('steps', 13), ('active_invocations', [0]),
    ('canaries_preserved', False), ('padding_zero_before', False), ('padding_zero_after', False),
    ('typed_ir_sha256', '0' * 64), ('direct_native_executed', True), ('native_execution_verified', True),
    ('schema', 'future/v99'), ('claim', 'FORMALLY_PROVED'), ('extra', 'unreviewed'),
    ('entry_id', 'e1'), ('layout_id', 'SOA'), ('layout_ir_sha256', 'not-a-digest'),
    ('resolution_sha256', 'A' * 64), ('input_sha256', 1), ('output_sha256', ''),
    ('active_invocations', [False, True]), ('input_buffer_sha256', []),
    ('output_buffer_sha256', [['unreviewed/buffer', 'a' * 64]])])
def test_runtime_evidence_contradictions_not_published(monkeypatch, field, value):
    data = case()
    real = executor.execute_prepared_v1
    def corrupt(*args, **kwargs):
        result = real(*args, **kwargs)
        receipt = json.loads(result.receipt)
        receipt['interpreter'][field] = value
        inner = json.loads(result.replay)
        inner['receipt'] = receipt
        return replace(result, receipt=canonical_json_v1(receipt), replay=canonical_json_v1(inner))
    monkeypatch.setattr(executor, 'execute_prepared_v1', corrupt)
    with pytest.raises(contract.ContractErrorV1, match='POSTCONDITION_FAILED'):
        execute(data)


@pytest.mark.parametrize('pin', ['expected_input_sha256', 'expected_contract_sha256', 'expected_catalog_sha256'])
def test_replay_rechecks_external_pins_before_dispatch(monkeypatch, pin):
    data = case()
    result = execute(data)
    data[4][pin] = '0' * 64
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1):
        replay(result, data[4])


@pytest.mark.parametrize('field,value', [('schema', 'future/v999'), ('mode', 'NATIVE'), ('max_steps', 15)])
def test_inner_replay_preflight_before_dispatch(monkeypatch, field, value):
    data = case()
    result = execute(data)
    doc = json.loads(result.replay)
    doc['execution_replay'][field] = value
    altered = replace(result, replay=canonical_json_v1(doc))
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1):
        replay(altered, data[4])


@pytest.mark.parametrize('payload', [b'{}', b'[]\n', b'{"schema":1,"schema":2}\n', b'null\n',
    b'{"value":NaN}\n', b'\xff', b'{' + b' ' * (4 * 1024 * 1024) + b'}'])
def test_malformed_contract_documents_fail_closed(payload):
    with pytest.raises(contract.ContractErrorV1):
        contract.load_contract_v1(payload)


@pytest.mark.parametrize('payload', [b'{}\n', b'{"entries":{},"extra":1}\n', b'{"entries":[{}]}\n'])
def test_malformed_catalog_documents_fail_closed(payload):
    with pytest.raises(contract.ContractErrorV1):
        contract.load_catalog_v1(payload)


def test_signed_zero_operand_is_bound_exactly(monkeypatch):
    data = list(case(dtype='f32', initial=-0.0, operand=-0.0))
    data[1] = replace(data[1], operand=0.0)
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='CONTRACT_MISMATCH'):
        execute(data)


@pytest.mark.parametrize('field,value', [('kind', 'UNREVIEWED_OPERATOR'), ('numeric_profile', 'float64'),
    ('dtype', 'f64'), ('member', 'marker'), ('schema_sha256', 'f' * 64), ('operand', True)])
def test_operation_cannot_expand_runtime_contract(monkeypatch, field, value):
    data = list(case())
    data[1] = replace(data[1], **{field: value})
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1):
        execute(data)


def test_valid_sparse_activation_is_outside_frozen_topology(monkeypatch):
    data = case(mode='SPARSE3')
    real = executor.execute_prepared_v1
    def corrupt(*args, **kwargs):
        result = real(*args, **kwargs)
        output = activate_v1(result.output, (1, 1, 1))
        return replace(result, output=output, output_snapshot=dump_sparse_v1(output))
    monkeypatch.setattr(executor, 'execute_prepared_v1', corrupt)
    with pytest.raises(contract.ContractErrorV1, match='POSTCONDITION_FAILED'):
        execute(data)


def test_replay_outer_pin_is_not_self_authorizing(monkeypatch):
    data = case()
    result = execute(data)
    doc = json.loads(result.replay)
    doc['catalog']['entries'][0]['evidence_sha256'] = 'f' * 64
    altered = replace(result, replay=canonical_json_v1(doc))
    no_dispatch(monkeypatch)
    with pytest.raises(contract.ContractErrorV1, match='PIN_MISMATCH'):
        replay(altered, data[4])
