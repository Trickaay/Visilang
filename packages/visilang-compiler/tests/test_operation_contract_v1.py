from dataclasses import replace
import hashlib
import json

import pytest

from relativity_kernel_dsl import field_execution_v1 as execution
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, make_record_v1, pack_records_v1, unpack_records_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE, HEADLESS_CONTRACT_ONLY,
    hash_capability_catalog_v1,
)
from relativity_kernel_dsl.operation_contract_v1 import (
    ContractErrorV1, OperationContractV1, CheckedOperationPlanV1, CAPABILITY_IDENTITY,
    draft_contract_v1, contract_sha256_v1, check_contract_v1, execute_contract_v1, replay_contract_v1,
)


def fixture(status=HEADLESS_EXECUTABLE, layout='AOS'):
    schema = parse_record_v1('record Cell:\n    count: i32\n    marker: vec3\n')
    packed = pack_records_v1(schema, (make_record_v1(schema, {'count': 4, 'marker': (1.0, -0.0, 3.0)}),), layout)
    prepared = execution.prepare_records_v1(packed)
    operation = execution.add_constant_v1(schema, 'count', 3)
    # Test-only host catalog classification; this hash is fixture evidence.
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(CAPABILITY_IDENTITY, status, None,
        hashlib.sha256(b'fixture-only evidence').hexdigest()),))
    contract = draft_contract_v1(prepared, operation, catalog, contract_id='fixture/add-count', max_steps=7)
    pins = dict(expected_input_sha256=prepared.input_sha256,
                expected_contract_sha256=contract_sha256_v1(contract),
                expected_catalog_sha256=hash_capability_catalog_v1(catalog), max_steps=7)
    return prepared, operation, catalog, contract, pins


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
def test_contract_checked_execution_and_replay(layout):
    p, op, catalog, contract, pins = fixture(layout=layout)
    plan = check_contract_v1(p, op, contract, catalog=catalog, **pins)
    info = json.loads(plan.document)
    assert info['status'] == 'CHECKED_AGAINST_IR'
    assert info['formal_proof'] == 'NOT_PROVED'
    assert info['effects']['validation_reads'] == ['count', 'marker']
    result = execute_contract_v1(p, op, contract, plan, catalog=catalog, **pins)
    assert unpack_records_v1(result.output)[0].values[0] == 7
    saved_pin = hashlib.sha256(result.replay).hexdigest()
    replayed = replay_contract_v1(result.replay, saved_pin,
        **{k: v for k, v in pins.items() if k != 'max_steps'})
    assert replayed.receipt == result.receipt
    assert replayed.output_snapshot == result.output_snapshot
    assert json.loads(result.receipt)['source_authority'] == 'NOT_GRANTED'


@pytest.mark.parametrize('pin', ['expected_input_sha256', 'expected_contract_sha256', 'expected_catalog_sha256'])
def test_independent_pins_required_before_dispatch(monkeypatch, pin):
    p, op, catalog, contract, pins = fixture()
    pins[pin] = '0'*64
    monkeypatch.setattr(execution, 'execute_prepared_v1', lambda *a, **kw: pytest.fail('must not dispatch'))
    with pytest.raises(ContractErrorV1):
        check_contract_v1(p, op, contract, catalog=catalog, **pins)


def test_classification_alone_and_forged_plan_do_not_authorize(monkeypatch):
    p, op, catalog, contract, pins = fixture(HEADLESS_CONTRACT_ONLY)
    monkeypatch.setattr(execution, 'execute_prepared_v1', lambda *a, **kw: pytest.fail('must not dispatch'))
    with pytest.raises(ContractErrorV1, match='CAPABILITY_DENIED'):
        check_contract_v1(p, op, contract, catalog=catalog, **pins)
    p, op, catalog, contract, pins = fixture()
    with pytest.raises(ContractErrorV1):
        execute_contract_v1(p, op, contract, CheckedOperationPlanV1(b'{}\n'), catalog=catalog, **pins)


def test_pin_match_does_not_allow_weakening_laws(monkeypatch):
    p, op, catalog, contract, pins = fixture()
    doc = json.loads(contract.document); doc['laws'] = []
    bad = OperationContractV1((json.dumps(doc, sort_keys=True, separators=(',', ':'))+'\n').encode())
    pins['expected_contract_sha256'] = hashlib.sha256(bad.document).hexdigest()
    monkeypatch.setattr(execution, 'execute_prepared_v1', lambda *a, **kw: pytest.fail('must not dispatch'))
    with pytest.raises(ContractErrorV1):
        check_contract_v1(p, op, bad, catalog=catalog, **pins)


def test_runtime_frame_violation_is_not_published(monkeypatch):
    p, op, catalog, contract, pins = fixture()
    plan = check_contract_v1(p, op, contract, catalog=catalog, **pins)
    real = execution.execute_prepared_v1
    def altered(*args, **kwargs):
        result = real(*args, **kwargs)
        doc = json.loads(result.receipt); doc['interpreter']['typed_ir_sha256'] = '0'*64
        return replace(result, receipt=(json.dumps(doc, sort_keys=True, separators=(',', ':'))+'\n').encode())
    monkeypatch.setattr(execution, 'execute_prepared_v1', altered)
    with pytest.raises(ContractErrorV1, match='POSTCONDITION_FAILED'):
        execute_contract_v1(p, op, contract, plan, catalog=catalog, **pins)
