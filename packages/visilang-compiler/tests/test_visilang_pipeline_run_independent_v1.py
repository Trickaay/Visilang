"""Independent tests of the frozen request -> intent -> execution boundary."""
from dataclasses import replace
import hashlib
import json

import pytest

from relativity_kernel_dsl import visilang_pipeline_run_v1 as R
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import pipeline_contract_v1 as P, operation_contract_v1 as C, field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, make_record_v1, pack_records_v1, canonical_json_v1
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1, empty_sparse_v1, activate_v1, write_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(mode='RECORDS', layout='AOS', dtype='i32', values=(4, 7, 9), operands=(3, 2)):
    schema = parse_record_v1(f'record Cell:\n    count: {dtype}\n    marker: vec3\n')
    states = []
    for value in values:
        value = float(value) if dtype == 'f32' else value
        row = make_record_v1(schema, {'count':value, 'marker':(1.0, -0.0, 2.0**-149)})
        if mode == 'RECORDS':
            inactive = make_record_v1(schema, {'count':42.0 if dtype == 'f32' else 42, 'marker':(2.0, 3.0, 4.0)})
            state = E.prepare_records_v1(pack_records_v1(schema, (row, inactive), layout), active_indices=(0,))
        else:
            rank = 2 if mode == 'SPARSE2' else 3
            field = empty_sparse_v1(SparseSpecV1(schema, (2,)*rank, (2,)*rank, 1, layout))
            state = E.prepare_sparse_v1(write_v1(activate_v1(field, (0,)*rank), (0,)*rank, row))
        states.append(state)
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY, HEADLESS_EXECUTABLE,
        None, sha(b'independent run fixture; synthetic evidence only')),))
    bindings = F.make_bindings_v1('run-independent', 'r1', schemas=(('Cell',schema),),
        snapshots=tuple((f'state_{{{i}}}', state) for i,state in enumerate(states)))
    source = {'schema':'visilang.pipeline-source.v1', 'pipeline_id':'independent/run', 'profile':'layout32-v1',
        'bindings':{'id':'run-independent','revision':'r1'}, 'record':'Cell',
        'snapshots':[f'state_{{{i}}}' for i in range(len(states))], 'max_steps':7*len(operands),
        'stages':[{'id':f'add{i}', 'operation':'CHECKED_ADD_CONSTANT_V1', 'member':'count', 'dtype':dtype,
                   'operand':float(value) if dtype == 'f32' else value, 'max_steps':7}
                  for i,value in enumerate(operands)]}
    raw = canonical_json_v1(source)
    hosts = dict(bindings=bindings, catalog=catalog, expected_bindings_sha256=sha(bindings.document),
                 expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    intent = I.draft_intent_v1(raw, **hosts)
    arguments = dict(hosts, intent=intent, expected_intent_sha256=sha(intent.document),
                     request_id='independent/request', max_steps=source['max_steps'])
    return raw, arguments, states


def prohibit_dispatch(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('denied preflight dispatched execution or replay')
    for module, names in ((P, ('execute_pipeline_v1','replay_pipeline_v1')),
                           (C, ('execute_contract_v1','replay_contract_v1')),
                           (E, ('execute_prepared_v1','replay_execution_v1'))):
        for name in names:
            monkeypatch.setattr(module, name, fail)


def build(raw, arguments):
    request = R.draft_run_request_v1(raw, **arguments)
    pin = R.request_sha256_v1(request)
    checked = R.check_run_request_v1(request, expected_request_sha256=pin)
    return request, pin, checked


@pytest.fixture(scope='module')
def baseline():
    raw, arguments, states = fixture()
    request, pin, checked = build(raw, arguments)
    result = R.execute_run_request_v1(request, checked, expected_request_sha256=pin)
    return raw, arguments, states, request, pin, checked, result


@pytest.mark.parametrize('mode,layout,dtype', [('RECORDS','AOS','i32'), ('SPARSE2','DENSE','u32'), ('SPARSE3','SOA','f32')])
def test_direct_receipt_parity_and_complete_linked_replay(mode, layout, dtype):
    raw, arguments, states = fixture(mode, layout, dtype)
    before = tuple(s.input_bytes for s in states)
    request, pin, checked = build(raw, arguments)
    host = {k:v for k,v in arguments.items() if k in ('bindings','catalog','expected_bindings_sha256','expected_catalog_sha256')}
    compiled = F.compile_source_v1(raw, **host)
    pins = dict(catalog=arguments['catalog'], expected_pipeline_sha256=P.pipeline_sha256_v1(compiled.pipeline),
        expected_catalog_sha256=arguments['expected_catalog_sha256'], expected_input_sha256=states[0].input_sha256,
        max_steps=arguments['max_steps'])
    direct = P.execute_pipeline_v1(compiled.pipeline, P.check_pipeline_v1(compiled.pipeline, **pins), **pins)
    result = R.execute_run_request_v1(request, checked, expected_request_sha256=pin)
    assert result.pipeline_receipt == direct.receipt and result.pipeline_replay == direct.replay
    assert result.output_snapshot == direct.output_snapshot == states[-1].input_bytes
    assert tuple(s.input_bytes for s in states) == before
    receipt = json.loads(result.receipt)
    assert receipt['status'] == 'PASS' and receipt['execution'] == 'EXECUTED'
    assert receipt['source_authority'] == 'NOT_GRANTED' and receipt['formal_proof'] == 'NOT_PROVED'
    assert receipt['natural_language_intent'] == 'NOT_ESTABLISHED'
    replay = R.replay_run_v1(result.replay, sha(result.replay), expected_request_sha256=pin)
    assert replay.replay == result.replay and replay.receipt == result.receipt
    assert replay.pipeline_receipt == result.pipeline_receipt and replay.pipeline_replay == result.pipeline_replay


def test_drafting_and_checking_never_dispatch(baseline, monkeypatch):
    raw, arguments, _, request, pin, checked, _ = baseline
    prohibit_dispatch(monkeypatch)
    assert R.draft_run_request_v1(raw, **arguments) == request
    assert R.check_run_request_v1(request, expected_request_sha256=pin) == checked
    info = json.loads(checked.document)
    assert info['status'] == 'RUN_REQUEST_CHECKED' and info['execution'] == 'NOT_RUN'
    assert info['intent_status'] == 'MATCH' and info['source_authority'] == 'NOT_GRANTED'
    assert R.load_run_request_v1(request.document) == request


@pytest.mark.parametrize('bad_pin', [None, '', True, '0'*64, 'A'*64])
def test_host_request_pin_required_before_any_dispatch(baseline, monkeypatch, bad_pin):
    *_, request, pin, checked, result = baseline
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, checked, expected_request_sha256=bad_pin)


@pytest.mark.parametrize('field', ['candidate_source_sha256','ast_sha256','intent_sha256',
    'bindings_sha256','catalog_sha256','pipeline_sha256','input_sha256'])
def test_repinned_request_cannot_forge_embedded_identity(baseline, monkeypatch, field):
    request = baseline[3]
    doc = json.loads(request.document); doc['pins'][field] = '0'*64
    changed = R.PipelineRunRequestV1(canonical_json_v1(doc))
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.check_run_request_v1(changed, expected_request_sha256=sha(changed.document))


@pytest.mark.parametrize('field,value', [('schema','run/v9'), ('policy','TRUST_SAVED_MATCH'),
    ('approved',True), ('max_steps',True), ('max_steps',13), ('max_steps',1000001), ('request_id','')])
def test_repinned_request_rejects_invalid_policy_inventory_or_budget(baseline, monkeypatch, field, value):
    doc = json.loads(baseline[3].document); doc[field] = value
    changed = R.PipelineRunRequestV1(canonical_json_v1(doc))
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.check_run_request_v1(changed, expected_request_sha256=sha(changed.document))


def test_raw_source_reselection_invalidates_old_checked_plan(baseline, monkeypatch):
    raw, arguments, _, request, pin, checked, _ = baseline
    equivalent = b' \n'+raw
    other, other_pin, new_checked = build(equivalent, arguments)
    assert other_pin != pin and new_checked.document != checked.document
    assert json.loads(new_checked.document)['intent_status'] == 'MATCH'
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(other, checked, expected_request_sha256=other_pin)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(other, new_checked, expected_request_sha256=pin)


@pytest.mark.parametrize('mutation', ['execution','extra','noncanonical'])
def test_saved_checked_view_cannot_authorize_changed_claims(baseline, monkeypatch, mutation):
    *_, request, pin, checked, result = baseline
    doc = json.loads(checked.document)
    if mutation == 'execution': doc['execution'] = 'EXECUTED'
    elif mutation == 'extra': doc['approved'] = True
    data = canonical_json_v1(doc) + (b' ' if mutation == 'noncanonical' else b'')
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, R.CheckedPipelineRunV1(data), expected_request_sha256=pin)


@pytest.mark.parametrize('mutation', ['raw','ast','pipeline','receipt'])
def test_fresh_compiler_result_must_bind_its_input_and_claims(baseline, monkeypatch, mutation):
    *_, request, pin, checked, result = baseline
    original = F.compile_source_v1
    def altered(raw, **hosts):
        compiled = original(raw, **hosts)
        if mutation == 'raw': return replace(compiled, raw_source=b'{}')
        if mutation == 'ast': return replace(compiled, ast=F.PipelineSourceV1(b'{}\n'))
        if mutation == 'receipt': return replace(compiled, receipt=b'{"approved":true}\n')
        doc = json.loads(compiled.pipeline.document); doc['pipeline_id'] = 'forged/pipeline'
        return replace(compiled, pipeline=P.PipelineContractV1(canonical_json_v1(doc)))
    monkeypatch.setattr(F, 'compile_source_v1', altered)
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, checked, expected_request_sha256=pin)


@pytest.mark.parametrize('mutation', ['inventory','authority','raw-identity','schema-index','snapshot-index','snapshot-identity','composition-plan'])
def test_draft_rejects_consistently_forged_compile_receipt(baseline, monkeypatch, mutation):
    raw, arguments = baseline[:2]
    original = F.compile_source_v1
    def altered(candidate, **hosts):
        compiled = original(candidate, **hosts)
        doc = json.loads(compiled.receipt)
        if mutation == 'inventory': doc = {'approved':True}
        elif mutation == 'authority': doc['source_authority'] = 'GRANTED'
        elif mutation == 'raw-identity': doc['raw_source_sha256'] = '0'*64
        elif mutation == 'schema-index': doc['schema_binding_index'] = 1
        elif mutation == 'snapshot-index': doc['snapshots'][1]['binding_index'] = 0
        elif mutation == 'snapshot-identity': doc['snapshots'][1]['sha256'] = '0'*64
        else: doc['composition_check_sha256'] = '0'*64
        return replace(compiled, receipt=canonical_json_v1(doc))
    monkeypatch.setattr(F, 'compile_source_v1', altered)
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.draft_run_request_v1(raw, **arguments)


@pytest.mark.parametrize('mutation', ['object','snapshot','receipt','replay'])
def test_adapter_rejects_inconsistent_executor_result(baseline, monkeypatch, mutation):
    _, _, states, request, pin, checked, good = baseline
    pipeline_result = P.PipelineExecutionResultV1(good.output, good.output_snapshot, good.pipeline_receipt, good.pipeline_replay)
    if mutation == 'snapshot': bad = replace(pipeline_result, output_snapshot=states[0].input_bytes)
    elif mutation == 'object':
        schema = good.output.schema
        changed = pack_records_v1(schema, (make_record_v1(schema, {'count':4, 'marker':(1.0,-0.0,2.0**-149)}),
            make_record_v1(schema, {'count':42, 'marker':(2.0,3.0,4.0)})), good.output.layout)
        bad = replace(pipeline_result, output=changed)
    elif mutation == 'receipt':
        doc = json.loads(pipeline_result.receipt); doc['output_sha256'] = '0'*64
        bad = replace(pipeline_result, receipt=canonical_json_v1(doc))
    else:
        doc = json.loads(pipeline_result.replay); doc['receipt']['output_sha256'] = '0'*64
        bad = replace(pipeline_result, replay=canonical_json_v1(doc))
    monkeypatch.setattr(P, 'execute_pipeline_v1', lambda *args, **kwargs:bad)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, checked, expected_request_sha256=pin)


@pytest.mark.parametrize('raw', [None, '{}', bytearray(b'{}'), b'{}', b'[]\n', b'{"schema":1,"schema":2}\n', b'\xff'])
def test_loader_requires_canonical_bounded_exact_bytes(raw):
    with pytest.raises(R.RunErrorV1):
        R.load_run_request_v1(raw)


def test_request_limit_is_enforced_before_dispatch(baseline, monkeypatch):
    *_, request, pin, checked, result = baseline
    monkeypatch.setattr(R, 'MAX_REQUEST_BYTES', len(request.document)-1)
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, checked, expected_request_sha256=pin)


@pytest.mark.parametrize('mutation', ['extra','checked','intent','compile','outer-receipt','pipeline','stage','catalog'])
def test_repinned_replay_still_validates_complete_fresh_chain(baseline, monkeypatch, mutation):
    *_, request, pin, checked, result = baseline
    doc = json.loads(result.replay)
    if mutation == 'extra': doc['approved'] = True
    elif mutation == 'checked': doc['checked_run']['execution'] = 'EXECUTED'
    elif mutation == 'intent': doc['intent_report']['status'] = 'UNCONFIRMED'
    elif mutation == 'compile': doc['compile_receipt']['pipeline_sha256'] = '0'*64
    elif mutation == 'outer-receipt': doc['receipt']['output_sha256'] = '0'*64
    elif mutation == 'pipeline': doc['pipeline_replay']['pipeline']['pipeline_id'] = 'changed/pipeline'
    elif mutation == 'stage': doc['pipeline_replay']['stage_replays'][0]['execution_replay']['max_steps'] = 8
    else: doc['pipeline_replay']['catalog'] = {}
    changed = canonical_json_v1(doc)
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.replay_run_v1(changed, sha(changed), expected_request_sha256=pin)


@pytest.mark.parametrize('bad', ['request','replay'])
def test_replay_requires_both_independent_host_pins(baseline, monkeypatch, bad):
    *_, request, pin, checked, result = baseline
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.replay_run_v1(result.replay, '0'*64 if bad == 'replay' else sha(result.replay),
                        expected_request_sha256='0'*64 if bad == 'request' else pin)


@pytest.mark.parametrize('values,operands,expected_calls', [((4,8,10),(3,2),1), ((4,7,8,10),(3,2,2),2)])
def test_matched_declaration_does_not_prove_arithmetic_or_run_successors(monkeypatch, values, operands, expected_calls):
    raw, arguments, _ = fixture(values=values, operands=operands)
    request, pin, checked = build(raw, arguments)
    assert json.loads(checked.document)['intent_status'] == 'MATCH'
    calls = []
    original = C.execute_contract_v1
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', counted)
    with pytest.raises(R.RunErrorV1) as exc:
        R.execute_run_request_v1(request, checked, expected_request_sha256=pin)
    assert len(calls) == expected_calls and exc.value.__cause__ is not None


def test_existing_integer_overflow_check_is_retained(monkeypatch):
    raw, arguments, _ = fixture(values=(2**31-1,2**31-1,2**31-1), operands=(1,1))
    request, pin, checked = build(raw, arguments)
    calls = []
    original = C.execute_contract_v1
    def counted(*args, **kwargs):
        calls.append(1); return original(*args, **kwargs)
    monkeypatch.setattr(C, 'execute_contract_v1', counted)
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request, checked, expected_request_sha256=pin)
    assert calls == [1]


def test_existing_f32_rounding_boundaries_are_retained():
    raw, arguments, states = fixture(dtype='f32', values=(2**24,2**24,2**24), operands=(1,1))
    request, pin, checked = build(raw, arguments)
    result = R.execute_run_request_v1(request, checked, expected_request_sha256=pin)
    assert result.output_snapshot == states[-1].input_bytes
    assert json.loads(result.pipeline_receipt)['stage_count'] == 2


@pytest.mark.parametrize('change', ['missing-pin','wrong-pin','changed-operand'])
def test_draft_requires_independent_matching_intent(baseline, monkeypatch, change):
    raw, arguments = baseline[:2]
    args = dict(arguments)
    if change == 'missing-pin': args['expected_intent_sha256'] = None
    elif change == 'wrong-pin': args['expected_intent_sha256'] = '0'*64
    else:
        doc = json.loads(raw); doc['stages'][0]['operand'] = 4; raw = canonical_json_v1(doc)
    prohibit_dispatch(monkeypatch)
    with pytest.raises(R.RunErrorV1):
        R.draft_run_request_v1(raw, **args)
