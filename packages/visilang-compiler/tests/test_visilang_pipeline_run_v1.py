import hashlib
import json
import pytest
from relativity_kernel_dsl import visilang_pipeline_run_v1 as R
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I,visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import pipeline_contract_v1 as P,operation_contract_v1 as C,field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1,canonical_json_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE


def fixture():
    sha=lambda data:hashlib.sha256(data).hexdigest()
    schema=parse_record_v1('record Cell:\n    count: i32\n    marker: vec3\n')
    states=tuple(E.prepare_records_v1(pack_records_v1(schema,(make_record_v1(schema,
        {'count':value,'marker':(1.0,-0.0,2.0**-149)}),),'AOS')) for value in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,
        sha(b'run fixture only')),))
    bindings=F.make_bindings_v1('run-fixture','r1',schemas=(('Cell',schema),),snapshots=tuple(
        (f'state_{{{i}}}',value) for i,value in enumerate(states)))
    raw=canonical_json_v1({'schema':F.SOURCE_SCHEMA,'pipeline_id':'fixture/run','profile':'layout32-v1',
        'bindings':{'id':'run-fixture','revision':'r1'},'record':'Cell','snapshots':['state₀','state₁','state₂'],
        'max_steps':14,'stages':[{'id':f'add{i}','operation':'CHECKED_ADD_CONSTANT_V1','member':'count',
        'dtype':'i32','operand':delta,'max_steps':7} for i,delta in enumerate((3,2))]})
    hosts=dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=F.bindings_sha256_v1(bindings),
               expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    intent=I.draft_intent_v1(raw,**hosts)
    args=dict(**hosts,intent=intent,expected_intent_sha256=I.intent_sha256_v1(intent),request_id='fixture/run-01',max_steps=14)
    return raw,args


def test_draft_check_are_inert_and_bad_plan_denies_dispatch(monkeypatch):
    raw,args=fixture()
    for module,names in ((E,('execute_prepared_v1','replay_execution_v1')),
            (C,('execute_contract_v1','replay_contract_v1')),(P,('execute_pipeline_v1','replay_pipeline_v1'))):
        for name in names:monkeypatch.setattr(module,name,lambda *a,**k:pytest.fail('unexpected dispatch'))
    request=R.draft_run_request_v1(raw,**args);pin=R.request_sha256_v1(request)
    checked=R.check_run_request_v1(request,expected_request_sha256=pin)
    assert json.loads(checked.document)['execution']=='NOT_RUN'
    with pytest.raises(R.RunErrorV1):
        R.execute_run_request_v1(request,R.CheckedPipelineRunV1(b'{}\n'),expected_request_sha256=pin)


def test_exact_existing_receipts_and_linked_replay():
    raw,args=fixture();request=R.draft_run_request_v1(raw,**args);pin=R.request_sha256_v1(request)
    checked=R.check_run_request_v1(request,expected_request_sha256=pin)
    result=R.execute_run_request_v1(request,checked,expected_request_sha256=pin)
    host={key:args[key] for key in ('bindings','catalog','expected_bindings_sha256','expected_catalog_sha256')}
    compiled=F.compile_source_v1(raw,**host);doc=json.loads(request.document)
    pins=dict(catalog=args['catalog'],expected_pipeline_sha256=doc['pins']['pipeline_sha256'],
        expected_catalog_sha256=doc['pins']['catalog_sha256'],expected_input_sha256=doc['pins']['input_sha256'],max_steps=14)
    direct=P.execute_pipeline_v1(compiled.pipeline,P.check_pipeline_v1(compiled.pipeline,**pins),**pins)
    assert (result.pipeline_receipt,result.pipeline_replay,result.output_snapshot)==(direct.receipt,direct.replay,direct.output_snapshot)
    again=R.replay_run_v1(result.replay,hashlib.sha256(result.replay).hexdigest(),expected_request_sha256=pin)
    assert again.replay==result.replay and again.receipt==result.receipt
    assert json.loads(result.receipt)['source_authority']=='NOT_GRANTED'


def test_exact_source_selection_rejects_equivalent_substitution(monkeypatch):
    raw,args=fixture();request=R.draft_run_request_v1(raw,**args);pin=R.request_sha256_v1(request)
    doc=json.loads(request.document);doc['candidate_source']=' '+doc['candidate_source']
    altered=R.PipelineRunRequestV1(canonical_json_v1(doc))
    monkeypatch.setattr(P,'execute_pipeline_v1',lambda *a,**k:pytest.fail('unexpected dispatch'))
    with pytest.raises(R.RunErrorV1):R.check_run_request_v1(altered,expected_request_sha256=pin)


def test_smaller_run_budget_preserves_original_compile_ceiling_evidence():
    raw,args=fixture();doc=json.loads(raw);doc['max_steps']=15;raw=canonical_json_v1(doc)
    hosts={key:args[key] for key in ('bindings','catalog','expected_bindings_sha256','expected_catalog_sha256')}
    args['intent']=I.draft_intent_v1(raw,**hosts)
    args['expected_intent_sha256']=I.intent_sha256_v1(args['intent'])
    request=R.draft_run_request_v1(raw,**args);pin=R.request_sha256_v1(request)
    checked=R.check_run_request_v1(request,expected_request_sha256=pin)
    result=R.execute_run_request_v1(request,checked,expected_request_sha256=pin)
    packet=json.loads(result.replay)
    assert packet['request']['max_steps']==14
    assert packet['pipeline_replay']['pipeline']['max_steps']==15
    assert packet['compile_receipt']['composition_check_sha256'] != json.loads(checked.document)['pipeline_plan_sha256']
    assert packet['pipeline_replay']['receipt']['max_steps']==14
    assert R.replay_run_v1(result.replay,hashlib.sha256(result.replay).hexdigest(),expected_request_sha256=pin).replay==result.replay
