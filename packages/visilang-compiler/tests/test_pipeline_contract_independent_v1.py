"""Independent bounded composition checks with explicitly frozen fixture snapshots."""
from dataclasses import replace
import hashlib
import json
import struct

import pytest

from relativity_kernel_dsl import pipeline_contract_v1 as P
from relativity_kernel_dsl import operation_contract_v1 as C
from relativity_kernel_dsl import field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import (
    parse_record_v1, make_record_v1, pack_records_v1, unpack_records_v1, canonical_json_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import (
    SparseSpecV1, empty_sparse_v1, activate_v1, write_v1, read_v1,
)
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
    HEADLESS_CONTRACT_ONLY, UNSUPPORTED, TARGET_UNSUPPORTED,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(layout='AOS', dtype='i32', mode='RECORDS', *, values=None, operands=None,
            status=HEADLESS_EXECUTABLE, empty=False):
    schema = parse_record_v1(f'record Cell:\n    value: {dtype}\n    marker: vec3\n')
    if values is None:
        values, operands = {
            'i32': ((5, 7, 4), (2, -3)),
            'u32': ((5, 7, 10), (2, 3)),
            'f32': ((16777216.0, 16777216.0, 16777216.0), (1.0, 1.0)),
        }[dtype]
    prepared = []
    for value in values:
        row = make_record_v1(schema, {'value': value, 'marker': (1.25, -0.0, 2.0**-149)})
        if mode == 'RECORDS':
            # Unselected middle record never changes across frozen snapshots.
            untouched = make_record_v1(schema, {'value': values[0], 'marker': (1.25, -0.0, 2.0**-149)})
            rows = (untouched, untouched, untouched) if empty else (row, untouched, row)
            prepared.append(E.prepare_records_v1(pack_records_v1(schema, rows, layout),
                active_indices=() if empty else (0, 2)))
        else:
            rank = 2 if mode == 'SPARSE2' else 3
            field = empty_sparse_v1(SparseSpecV1(schema, (3,)*rank, (2,)*rank, 8, layout))
            if not empty:
                for coordinate in ((0,)*rank, (2,)*rank):
                    field = write_v1(activate_v1(field, coordinate), coordinate, row)
            prepared.append(E.prepare_sparse_v1(field))
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY, status,
        TARGET_UNSUPPORTED if status == UNSUPPORTED else None, sha(b'pipeline independent fixture only')),))
    budget = 0 if empty else 14
    contracts = tuple(C.draft_contract_v1(prepared[i], E.add_constant_v1(schema, 'value', operand), catalog,
        contract_id=f'independent/stage-{i}', max_steps=budget) for i, operand in enumerate(operands))
    snapshots = tuple(x.input_bytes for x in prepared)
    pipeline = P.draft_pipeline_v1(contracts, snapshots, pipeline_id='independent/sequence',
        max_steps=budget*len(contracts), stage_max_steps=(budget,)*len(contracts), catalog=catalog)
    pins = dict(expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline),
        expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)), expected_input_sha256=sha(snapshots[0]),
        max_steps=budget*len(contracts))
    return pipeline, catalog, pins, contracts, snapshots


def check(data):
    return P.check_pipeline_v1(data[0], catalog=data[1], **data[2])


def execute(data, plan=None):
    return P.execute_pipeline_v1(data[0], check(data) if plan is None else plan,
        catalog=data[1], **data[2])


def replay(result, pins):
    return P.replay_pipeline_v1(result.replay, sha(result.replay),
        **{k:v for k,v in pins.items() if k!='max_steps'})


def no_dispatch(monkeypatch):
    monkeypatch.setattr(C, 'execute_contract_v1', lambda *a, **kw: pytest.fail('rejected pipeline dispatched'))
    monkeypatch.setattr(E, 'execute_prepared_v1', lambda *a, **kw: pytest.fail('rejected pipeline reached executor'))


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('dtype', ['i32', 'u32', 'f32'])
@pytest.mark.parametrize('mode', ['RECORDS', 'SPARSE2', 'SPARSE3'])
def test_frozen_chain_exact_arithmetic_frame_and_replay(layout, dtype, mode):
    data = fixture(layout, dtype, mode)
    result = execute(data)
    assert result.output_snapshot == data[4][-1]
    again = replay(result, data[2])
    assert again.replay == result.replay and again.receipt == result.receipt
    assert again.output_snapshot == result.output_snapshot
    receipt = json.loads(result.receipt)
    assert receipt['status'] == 'PASS'
    assert receipt['formal_proof'] == 'NOT_PROVED'
    assert receipt['source_authority'] == 'NOT_GRANTED'
    assert receipt['native_execution'] == 'NOT_RUN'
    if mode == 'RECORDS':
        rows = unpack_records_v1(result.output)
        expected = {'i32': 4, 'u32': 10, 'f32': 16777216.0}[dtype]
        for row in (rows[0], rows[2]):
            assert row.values[0] == expected
            assert struct.pack('<3f', *row.values[1]) == struct.pack('<3f', 1.25, -0.0, 2.0**-149)
        assert rows[1].values[0] == {'i32': 5, 'u32': 5, 'f32': 16777216.0}[dtype]


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('mode', ['RECORDS', 'SPARSE2', 'SPARSE3'])
def test_empty_selection_zero_budget_preserves_state(layout, mode):
    data = fixture(layout=layout, mode=mode, empty=True)
    result = execute(data)
    assert result.output_snapshot == data[4][0]
    assert replay(result, data[2]).receipt == result.receipt


def test_check_does_not_execute(monkeypatch):
    data = fixture()
    no_dispatch(monkeypatch)
    plan = json.loads(check(data).document)
    assert plan['execution'] == 'NOT_RUN'
    assert plan['formal_proof'] == 'NOT_PROVED'


@pytest.mark.parametrize('pin', ['expected_pipeline_sha256', 'expected_catalog_sha256', 'expected_input_sha256'])
def test_each_external_pin_rechecked_before_dispatch(monkeypatch, pin):
    data = fixture()
    plan = check(data)
    data[2][pin] = '0'*64
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data, plan)


@pytest.mark.parametrize('budget', [-1, 0, 27, 29, True, 28.0, 1000001])
def test_aggregate_budget_denied_before_dispatch(monkeypatch, budget):
    data = fixture()
    data[2]['max_steps'] = budget
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)


@pytest.mark.parametrize('status', [HEADLESS_CONTRACT_ONLY, UNSUPPORTED])
def test_catalog_classification_is_not_promoted(monkeypatch, status):
    data = fixture(status=status)
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)


def test_catalog_evidence_change_invalidates_old_plan(monkeypatch):
    data = list(fixture())
    plan = check(data)
    data[1] = CapabilityCatalogV1((replace(data[1].entries[0], evidence_sha256='b'*64),))
    data[2]['expected_catalog_sha256'] = sha(C.catalog_bytes_v1(data[1]))
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data, plan)


@pytest.mark.parametrize('replacement', [b'{}\n', b'{"status":"PASS"}\n', b'null\n'])
def test_supplied_plan_cannot_self_authorize(monkeypatch, replacement):
    data = fixture()
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data, P.CheckedPipelinePlanV1(replacement))


@pytest.mark.parametrize('payload', [b'{}', b'[]\n', b'null\n', b'{"schema":1,"schema":2}\n',
    b'{"schema":"future/v99"}\n', b'\xff'])
def test_malformed_pipeline_documents_rejected(payload):
    with pytest.raises(P.PipelineErrorV1):
        P.load_pipeline_v1(payload)


@pytest.mark.parametrize('pin', ['expected_pipeline_sha256', 'expected_catalog_sha256', 'expected_input_sha256'])
def test_replay_requires_independent_external_pins(monkeypatch, pin):
    data = fixture()
    result = execute(data)
    data[2][pin] = 'f'*64
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        replay(result, data[2])


def test_replay_outer_pin_required(monkeypatch):
    data = fixture()
    result = execute(data)
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        P.replay_pipeline_v1(result.replay, '0'*64,
            **{k:v for k,v in data[2].items() if k!='max_steps'})


def test_wrong_frozen_output_stops_before_next_stage(monkeypatch):
    # Each contract agrees with its frozen input, but first expected output is wrong.
    data = fixture(values=(5, 99, 96), operands=(2, -3))
    calls = []
    real = C.execute_contract_v1
    def observed(*args, **kwargs):
        calls.append(kwargs['expected_input_sha256'])
        return real(*args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', observed)
    original = data[4]
    with pytest.raises(P.PipelineErrorV1):
        execute(data)
    assert calls == [sha(original[0])]
    assert data[4] == original


def test_later_stage_overflow_returns_no_pipeline_success(monkeypatch):
    data = fixture(values=(2**31-2, 2**31-1, 0), operands=(1, 1))
    calls = []
    real = C.execute_contract_v1
    def observed(*args, **kwargs):
        calls.append(kwargs['expected_input_sha256'])
        return real(*args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', observed)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)
    assert len(calls) == 2


def test_no_float32_fusion_across_contracts(monkeypatch):
    # (2^24 + 1) rounded, then +1 rounded, stays 2^24; fused +2 differs.
    data = fixture(dtype='f32')
    operations = []
    real = C.execute_contract_v1
    def observed(prepared, operation, *args, **kwargs):
        operations.append(operation.operand)
        return real(prepared, operation, *args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', observed)
    result = execute(data)
    assert operations == [1.0, 1.0]
    assert unpack_records_v1(result.output)[0].values[0] == 16777216.0


def test_all_stage_contracts_checked_before_first_execution(monkeypatch):
    data = list(fixture())
    second = json.loads(data[3][1].document)
    second['effects']['writes'] = ['marker']
    contracts = (data[3][0], C.OperationContractV1(canonical_json_v1(second)))
    no_dispatch(monkeypatch)
    with pytest.raises((P.PipelineErrorV1, C.ContractErrorV1)):
        pipeline = P.draft_pipeline_v1(contracts, data[4], pipeline_id='independent/invalid-second',
            max_steps=28, stage_max_steps=(14, 14), catalog=data[1])
        pins = dict(data[2], expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline))
        P.check_pipeline_v1(pipeline, catalog=data[1], **pins)


@pytest.mark.parametrize('count', [0, 9])
def test_pipeline_stage_count_bounded(monkeypatch, count):
    data = fixture()
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        P.draft_pipeline_v1((data[3][0],)*count, (data[4][0],)*(count+1),
            pipeline_id='independent/count', max_steps=14*count,
            stage_max_steps=(14,)*count, catalog=data[1])


def test_stage_contract_reordering_cannot_repin_into_valid_chain(monkeypatch):
    data = fixture()
    no_dispatch(monkeypatch)
    with pytest.raises((P.PipelineErrorV1, C.ContractErrorV1)):
        pipeline = P.draft_pipeline_v1(tuple(reversed(data[3])), data[4],
            pipeline_id='independent/reordered', max_steps=28, stage_max_steps=(14,14),catalog=data[1])
        pins = dict(data[2], expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline))
        P.check_pipeline_v1(pipeline, catalog=data[1], **pins)


@pytest.mark.parametrize('count', [1, 8])
def test_minimum_and_maximum_nonempty_chain_execute(count):
    data = fixture(values=(5,)*(count+1), operands=(0,)*count)
    result = execute(data)
    assert result.output_snapshot == data[4][0]
    assert replay(result, data[2]).replay == result.replay


def test_first_stage_overflow_must_not_be_cancelled_by_later_subtraction(monkeypatch):
    data = fixture(values=(2**31-1, 0, 2**31-1), operands=(1, -1))
    calls = []
    real = C.execute_contract_v1
    def observed(*args, **kwargs):
        calls.append(kwargs['expected_input_sha256'])
        return real(*args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', observed)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)
    assert len(calls) == 1


def test_signed_zero_rounding_boundary_preserved():
    data = fixture(dtype='f32', values=(-0.0, -0.0, -0.0), operands=(-0.0, -0.0))
    result = execute(data)
    assert struct.pack('<f', unpack_records_v1(result.output)[0].values[0]) == b'\0\0\0\x80'


@pytest.mark.parametrize('change', ['selection', 'layout', 'schema', 'mode'])
def test_expected_final_snapshot_must_preserve_metadata_before_dispatch(monkeypatch, change):
    data = fixture()
    if change == 'selection':
        doc = json.loads(data[4][1]); doc['active_indices'] = [0, 1, 2]
        final = canonical_json_v1(doc)
    elif change == 'layout':
        final = fixture(layout='SOA')[4][1]
    elif change == 'schema':
        final = fixture(dtype='u32')[4][1]
    else:
        final = fixture(mode='SPARSE2')[4][1]
    no_dispatch(monkeypatch)
    with pytest.raises((P.PipelineErrorV1, C.ContractErrorV1)):
        pipeline = P.draft_pipeline_v1((data[3][0],), (data[4][0], final),
            pipeline_id='independent/metadata', max_steps=14, stage_max_steps=(14,),catalog=data[1])
        pins = dict(data[2], expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline), max_steps=14)
        P.check_pipeline_v1(pipeline, catalog=data[1], **pins)


@pytest.mark.parametrize('field,value', [('native_execution', 'VERIFIED'), ('performance', 'QUALIFIED'),
    ('checks', 'FORMALLY_PROVED'), ('extra', 'unreviewed')])
def test_stage_evidence_cannot_escalate_claims(monkeypatch, field, value):
    data = fixture()
    real = C.execute_contract_v1
    def corrupt(*args, **kwargs):
        result = real(*args, **kwargs)
        receipt = json.loads(result.receipt); receipt[field] = value
        packet = json.loads(result.replay); packet['receipt'] = receipt
        return replace(result, receipt=canonical_json_v1(receipt), replay=canonical_json_v1(packet))
    monkeypatch.setattr(C, 'execute_contract_v1', corrupt)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)


def test_returned_final_state_must_match_its_snapshot(monkeypatch):
    data = fixture()
    real = C.execute_contract_v1
    def corrupt(*args, **kwargs):
        result = real(*args, **kwargs)
        rows = list(unpack_records_v1(result.output))
        values = {'value': 999, 'marker': rows[0].values[1]}
        rows[0] = make_record_v1(result.output.schema, values)
        wrong = pack_records_v1(result.output.schema, tuple(rows), result.output.layout)
        return replace(result, output=wrong)
    monkeypatch.setattr(C, 'execute_contract_v1', corrupt)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)


@pytest.mark.parametrize('mutation', ['future_schema', 'weakened_laws', 'extra_field', 'broken_link', 'short_stage_budget'])
def test_repinning_cannot_bless_malformed_composition(monkeypatch, mutation):
    data = list(fixture())
    doc = json.loads(data[0].document)
    if mutation == 'future_schema': doc['schema'] = 'future/v99'
    elif mutation == 'weakened_laws': doc['laws'] = []
    elif mutation == 'extra_field': doc['allow_native'] = True
    elif mutation == 'broken_link': doc['stages'][1]['input_sha256'] = sha(data[4][0])
    else: doc['stages'][1]['max_steps'] = 13
    data[0] = P.PipelineContractV1(canonical_json_v1(doc))
    data[2]['expected_pipeline_sha256'] = sha(data[0].document)
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        execute(data)


@pytest.mark.parametrize('mutation', ['stage_schema', 'inner_schema', 'reordered_stages', 'missing_stage', 'plan_budget', 'inner_operation'])
def test_replay_tampering_denied_before_dispatch_even_with_new_outer_pin(monkeypatch, mutation):
    data = fixture()
    result = execute(data)
    packet = json.loads(result.replay)
    if mutation == 'stage_schema': packet['stage_replays'][0]['schema'] = 'future/v99'
    elif mutation == 'inner_schema': packet['stage_replays'][0]['execution_replay']['schema'] = 'future/v99'
    elif mutation == 'reordered_stages': packet['stage_replays'].reverse()
    elif mutation == 'missing_stage': packet['stage_replays'].pop()
    elif mutation == 'plan_budget': packet['checked_plan']['max_steps'] = 29
    else: packet['stage_replays'][0]['execution_replay']['operation']['operand'] = 50
    changed = canonical_json_v1(packet)
    no_dispatch(monkeypatch)
    with pytest.raises(P.PipelineErrorV1):
        P.replay_pipeline_v1(changed, sha(changed),
            **{k:v for k,v in data[2].items() if k!='max_steps'})
