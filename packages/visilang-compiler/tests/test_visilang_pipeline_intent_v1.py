import hashlib,json
import pytest
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I,visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import field_execution_v1 as E,operation_contract_v1 as C,pipeline_contract_v1 as P
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1,canonical_json_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE


def fixture():
    schema=parse_record_v1('record Cell:\n    count: i32\n    other: i32\n')
    states=tuple(E.prepare_records_v1(pack_records_v1(schema,(make_record_v1(schema,{'count':v,'other':4}),),'AOS')) for v in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,hashlib.sha256(b'intent fixture only').hexdigest()),))
    bindings=F.make_bindings_v1('fixture','r1',schemas=(('Cell',schema),),snapshots=tuple((f'state_{{{i}}}',p) for i,p in enumerate(states)))
    doc={'schema':'visilang.pipeline-source.v1','pipeline_id':'fixture/intent','profile':'layout32-v1','bindings':{'id':'fixture','revision':'r1'},'record':'Cell','snapshots':['state₀','state₁','state₂'],'max_steps':14,'stages':[{'id':f'add{i}','operation':'CHECKED_ADD_CONSTANT_V1','member':'count','dtype':'i32','operand':d,'max_steps':7} for i,d in enumerate((3,2))]}
    pins=dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=F.bindings_sha256_v1(bindings),expected_catalog_sha256=hashlib.sha256(C.catalog_bytes_v1(catalog)).hexdigest())
    return canonical_json_v1(doc),pins


def test_match_requires_separate_confirmation_without_execution(monkeypatch):
    raw,pins=fixture()
    for module,name in ((E,'execute_prepared_v1'),(C,'execute_contract_v1'),(P,'execute_pipeline_v1')):
        monkeypatch.setattr(module,name,lambda *a,**kw:pytest.fail('must never execute'))
    intent=I.draft_intent_v1(raw,**pins)
    assert json.loads(I.check_intent_v1(raw,intent=intent,**pins).document)['status']=='UNCONFIRMED'
    result=json.loads(I.check_intent_v1(raw,intent=intent,expected_intent_sha256=I.intent_sha256_v1(intent),**pins).document)
    assert result['status']=='MATCH' and result['execution']=='NOT_RUN'
    assert result['source_authority']=='NOT_GRANTED'
    assert result['differences']==[]


def test_valid_changed_operand_is_mismatch_and_readable():
    raw,pins=fixture();intent=I.draft_intent_v1(raw,**pins)
    doc=json.loads(raw);doc['stages'][1]['operand']=3
    report=I.check_intent_v1(canonical_json_v1(doc),intent=intent,expected_intent_sha256=I.intent_sha256_v1(intent),**pins)
    result=json.loads(report.document)
    assert result['status']=='MISMATCH'
    change=next(d for d in result['differences'] if d['path']=='/stages/1/operand')
    assert change['expected']==2 and change['actual']==3
    assert 'Stage 2' in I.render_report_v1(report)


def test_malformed_candidate_is_not_a_semantic_mismatch():
    raw,pins=fixture();intent=I.draft_intent_v1(raw,**pins)
    doc=json.loads(raw);doc['approved']=True
    report=I.check_intent_v1(canonical_json_v1(doc),intent=intent,expected_intent_sha256=I.intent_sha256_v1(intent),**pins)
    assert json.loads(report.document)['status']=='INVALID_CANDIDATE'
