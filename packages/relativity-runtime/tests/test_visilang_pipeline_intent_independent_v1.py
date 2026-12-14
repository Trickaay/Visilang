"""Independent pipeline-intent checks with fixed host fixtures and no dispatch."""
from dataclasses import replace
import hashlib
import json

import pytest

from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import pipeline_contract_v1 as P, operation_contract_v1 as C, field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1,canonical_json_v1
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1,empty_sparse_v1,activate_v1,write_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE,HEADLESS_CONTRACT_ONLY


def sha(data): return hashlib.sha256(data).hexdigest()


def fixture(layout='AOS', dtype='i32', mode='RECORDS'):
    schema=parse_record_v1(f'record Cell:\n    count: {dtype}\n    other: {dtype}\n    marker: vec3\n')
    values=(4.0,5.0,6.0) if dtype=='f32' else (4,7,9)
    operands=(1.00000001,1.0) if dtype=='f32' else (3,2)
    states=[]
    for value in values:
        row=make_record_v1(schema,{'count':value,'other':0.0 if dtype=='f32' else 0,'marker':(1.0,-0.0,2.0**-149)})
        if mode=='RECORDS':
            state=E.prepare_records_v1(pack_records_v1(schema,(row,),layout))
        else:
            rank=2 if mode=='SPARSE2' else 3
            field=empty_sparse_v1(SparseSpecV1(schema,(2,)*rank,(2,)*rank,1,layout))
            field=write_v1(activate_v1(field,(0,)*rank),(0,)*rank,row)
            state=E.prepare_sparse_v1(field)
        states.append(state)
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,sha(b'intent independent fixture only')),))
    bindings=F.make_bindings_v1('intent-fixture','r1',schemas=(('Cell_{1}',schema),('Twin',schema)),
        snapshots=tuple((f'state_{{{i}}}',p) for i,p in enumerate(states))+tuple((f'alias_{{{i}}}',p) for i,p in enumerate(states)))
    source={'schema':'visilang.pipeline-source.v1','pipeline_id':'independent/intent','profile':'layout32-v1',
        'bindings':{'id':'intent-fixture','revision':'r1'},'record':'Cell_{1}',
        'snapshots':['state_{0}','state_{1}','state_{2}'],'max_steps':14,
        'stages':[{'id':f'step-{i}','operation':'CHECKED_ADD_CONSTANT_V1','member':'count','dtype':dtype,'operand':operand,'max_steps':7} for i,operand in enumerate(operands)]}
    pins=dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=F.bindings_sha256_v1(bindings),expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    return source,pins


def no_execution(monkeypatch):
    def forbidden(*a,**kw): pytest.fail('intent checking invoked execution or replay')
    for module,names in ((E,('execute_prepared_v1','replay_execution_v1')),(C,('execute_contract_v1','replay_contract_v1')),(P,('execute_pipeline_v1','replay_pipeline_v1'))):
        for name in names:monkeypatch.setattr(module,name,forbidden)


def draft(source,pins): return I.draft_intent_v1(canonical_json_v1(source),**pins)


def check(source,pins,intent=None,pin=None):
    result=I.check_intent_v1(canonical_json_v1(source) if type(source) is dict else source,**pins,intent=intent,expected_intent_sha256=pin)
    return result,json.loads(result.document)


def confirmed(source,pins):
    intent=draft(source,pins)
    return intent,I.intent_sha256_v1(intent)


@pytest.mark.parametrize('layout',['DENSE','AOS','SOA'])
@pytest.mark.parametrize('dtype',['i32','u32','f32'])
@pytest.mark.parametrize('mode',['RECORDS','SPARSE2','SPARSE3'])
def test_confirmed_exact_intent_across_profiles_without_dispatch(monkeypatch,layout,dtype,mode):
    source,pins=fixture(layout,dtype,mode); no_execution(monkeypatch)
    intent,pin=confirmed(source,pins)
    result,report=check(source,pins,intent,pin)
    assert report['status']=='MATCH'
    assert report['comparison']=={'ast_equal':True,'pipeline_equal':True}
    assert report['differences']==[]
    assert report['execution']=='NOT_RUN' and report['source_authority']=='NOT_GRANTED'
    assert report['formal_proof']=='NOT_PROVED' and report['natural_language_intent']=='NOT_ESTABLISHED'
    assert I.render_report_v1(result)


def test_surface_equivalence_and_deterministic_report(monkeypatch):
    source,pins=fixture(); intent,pin=confirmed(source,pins); no_execution(monkeypatch)
    source['record']='Cell₁'; source['snapshots']=['state₀','state₁','state₂']
    raw=(' \n'+json.dumps(source,ensure_ascii=False,indent=2)+'\n').encode()
    a,info=check(raw,pins,intent,pin);b,_=check(raw,pins,intent,pin)
    assert info['status']=='MATCH' and a.document==b.document
    assert I.load_intent_v1(intent.document)==intent


@pytest.mark.parametrize('use_intent',[False,True])
def test_missing_confirmation_never_matches(monkeypatch,use_intent):
    source,pins=fixture(); intent=draft(source,pins) if use_intent else None; no_execution(monkeypatch)
    _,report=check(source,pins,intent)
    assert report['status']=='UNCONFIRMED' and report['differences']==[]
    assert report['execution']=='NOT_RUN'


@pytest.mark.parametrize('value',['0'*64,'A'*64,'',True,3])
def test_wrong_or_malformed_intent_pin(value):
    source,pins=fixture(); intent=draft(source,pins)
    assert check(source,pins,intent,value)[1]['status']=='INVALID_INTENT'


def test_pin_without_intent_is_invalid():
    source,pins=fixture()
    assert check(source,pins,None,'0'*64)[1]['status']=='INVALID_INTENT'


@pytest.mark.parametrize('field',['expected_bindings_sha256','expected_catalog_sha256'])
def test_bad_host_pin_precedes_candidate_and_intent_errors(monkeypatch,field):
    source,pins=fixture();intent,pin=confirmed(source,pins);pins[field]='0'*64;no_execution(monkeypatch)
    _,report=check(b'{bad',pins,intent,pin)
    assert report['status']=='HOST_INPUT_FAILURE'


@pytest.mark.parametrize('mutation,expected_path',[
    ('operand','/stages/0/operand'),('member','/stages/0/member'),('stage_id','/stages/0/id'),
    ('pipeline_id','/pipeline_id'),('budget','/max_steps'),('record_alias','/record'),
    ('snapshot_alias','/snapshots/1'),('reorder','/stages/0/id'),('snapshot_order','/snapshots/1'),
])
def test_valid_changes_are_mismatches_with_precise_differences(monkeypatch,mutation,expected_path):
    source,pins=fixture();intent,pin=confirmed(source,pins);no_execution(monkeypatch)
    if mutation=='operand':source['stages'][0]['operand']=4
    elif mutation=='member':source['stages'][0]['member']='other'
    elif mutation=='stage_id':source['stages'][0]['id']='replacement'
    elif mutation=='pipeline_id':source['pipeline_id']='another/intent'
    elif mutation=='budget':source['max_steps']=15
    elif mutation=='record_alias':source['record']='Twin'
    elif mutation=='snapshot_alias':source['snapshots'][1]='alias_{1}'
    elif mutation=='reorder':source['stages'].reverse()
    else:source['snapshots'][1],source['snapshots'][2]=source['snapshots'][2],source['snapshots'][1]
    result,report=check(source,pins,intent,pin)
    assert report['status']=='MISMATCH'
    assert expected_path in [row['path'] for row in report['differences']]
    for difference in report['differences']:
        assert {'path','expected','actual','message'} <= set(difference)
        assert difference['message']
    rendered=I.render_report_v1(result)
    assert 'MISMATCH' in rendered and expected_path in rendered
    if mutation in ('record_alias','snapshot_alias'):
        assert report['comparison']['pipeline_equal'] is True


def test_distinct_source_constants_that_round_to_same_f32_still_mismatch(monkeypatch):
    source,pins=fixture(dtype='f32');intent,pin=confirmed(source,pins);no_execution(monkeypatch)
    source['stages'][0]['operand']=1.00000002
    _,report=check(source,pins,intent,pin)
    assert report['status']=='MISMATCH'
    assert report['comparison']=={'ast_equal':False,'pipeline_equal':True}
    difference=next(row for row in report['differences'] if row['path']=='/stages/0/operand')
    assert difference['expected']==1.00000001 and difference['actual']==1.00000002


def test_signed_zero_is_not_python_numeric_equality():
    source,pins=fixture(dtype='f32');source['stages'][0]['operand']=-0.0
    intent,pin=confirmed(source,pins);source['stages'][0]['operand']=0.0
    _,report=check(source,pins,intent,pin)
    assert report['status']=='MISMATCH'
    difference=next(row for row in report['differences'] if row['path']=='/stages/0/operand')
    assert canonical_json_v1(difference['expected'])!=canonical_json_v1(difference['actual'])


@pytest.mark.parametrize('path,value',[
    (('schema',),'visilang.tva-source.v1'),(('profile',),'float64'),(('record',),'Missing'),
    (('bindings','revision'),'r2'),(('stages',0,'operand'),True),
    (('stages',0,'operand'),3.0),(('stages',0,'dtype'),'f32'),
    (('stages',0,'member'),'marker'),(('stages',0,'operation'),'EXECUTE'),
    (('snapshots',1),'Missing'),(('max_steps',),13),
])
def test_invalid_candidates_are_not_semantic_mismatches(monkeypatch,path,value):
    source,pins=fixture();intent,pin=confirmed(source,pins);no_execution(monkeypatch)
    part=source
    for key in path[:-1]:part=part[key]
    part[path[-1]]=value
    _,report=check(source,pins,intent,pin)
    assert report['status']=='INVALID_CANDIDATE'


@pytest.mark.parametrize('raw',[b'{',b'[]',b'{"schema":1,"schema":2}',b'null',b'\xff'])
def test_malformed_candidate_is_classified(raw):
    source,pins=fixture();intent,pin=confirmed(source,pins)
    assert check(raw,pins,intent,pin)[1]['status']=='INVALID_CANDIDATE'


def test_candidate_self_approval_field_rejected():
    source,pins=fixture();intent,pin=confirmed(source,pins);source['confirmed']=True
    assert check(source,pins,intent,pin)[1]['status']=='INVALID_CANDIDATE'


@pytest.mark.parametrize('field,value',[
    ('schema','visilang.tva-intent.v1'),('comparison_policy','PIPELINE_ONLY'),
    ('pipeline_sha256','0'*64),('bindings_sha256','0'*64),('catalog_sha256','0'*64),('approved',True),
])
def test_forged_intent_cannot_bless_itself_even_with_new_pin(field,value):
    source,pins=fixture();intent,_=confirmed(source,pins)
    doc=json.loads(intent.document);doc[field]=value
    bad=I.PipelineIntentV1(canonical_json_v1(doc))
    assert check(source,pins,bad,sha(bad.document))[1]['status']=='INVALID_INTENT'


def test_requirements_source_and_ast_must_agree():
    source,pins=fixture();intent,_=confirmed(source,pins)
    doc=json.loads(intent.document);doc['requirements_ast']['stages'][0]['operand']=6
    bad=I.PipelineIntentV1(canonical_json_v1(doc))
    assert check(source,pins,bad,sha(bad.document))[1]['status']=='INVALID_INTENT'


def test_host_catalog_change_invalidates_frozen_intent():
    source,pins=fixture();intent,pin=confirmed(source,pins)
    pins['catalog']=CapabilityCatalogV1((replace(pins['catalog'].entries[0],evidence_sha256='a'*64),))
    pins['expected_catalog_sha256']=sha(C.catalog_bytes_v1(pins['catalog']))
    assert check(source,pins,intent,pin)[1]['status']=='INVALID_INTENT'


def test_host_binding_change_invalidates_frozen_intent():
    source,pins=fixture();intent,pin=confirmed(source,pins)
    doc=json.loads(pins['bindings'].document);doc['revision']='r2'
    pins['bindings']=F.HostBindingsV1(canonical_json_v1(doc));pins['expected_bindings_sha256']=sha(pins['bindings'].document)
    assert check(source,pins,intent,pin)[1]['status']=='INVALID_INTENT'


def test_corrupt_unused_snapshot_is_host_failure():
    source,pins=fixture();intent,pin=confirmed(source,pins)
    doc=json.loads(pins['bindings'].document);doc['snapshots'][-1]['snapshot']['schema']='bad'
    pins['bindings']=F.HostBindingsV1(canonical_json_v1(doc));pins['expected_bindings_sha256']=sha(pins['bindings'].document)
    assert check(source,pins,intent,pin)[1]['status']=='HOST_INPUT_FAILURE'


@pytest.mark.parametrize('raw',[b'{}',b'{}\n',b'[]\n',b'{"schema":1,"schema":2}\n',b'\xff'])
def test_intent_loader_is_strict(raw):
    with pytest.raises((I.IntentErrorV1,ValueError)):
        I.load_intent_v1(raw)


def test_draft_does_not_execute_or_confirm(monkeypatch):
    source,pins=fixture();no_execution(monkeypatch)
    intent=draft(source,pins)
    assert check(source,pins,intent)[1]['status']=='UNCONFIRMED'
    assert 'confirmed' not in json.loads(intent.document)


def test_match_is_not_a_proof_of_frozen_arithmetic():
    source,pins=fixture();source['stages'][0]['operand']=100
    intent,pin=confirmed(source,pins)
    _,report=check(source,pins,intent,pin)
    assert report['status']=='MATCH'
    assert report['execution']=='NOT_RUN' and report['formal_proof']=='NOT_PROVED'


@pytest.mark.parametrize('raw',[None,'{}',bytearray(b'{}'),b' '*65537,b'{"x":NaN}',b'{"x":"\\ud800"}'])
def test_candidate_boundary_types_bounds_and_unicode_fail_closed(raw):
    source,pins=fixture();intent,pin=confirmed(source,pins)
    assert check(raw,pins,intent,pin)[1]['status']=='INVALID_CANDIDATE'


@pytest.mark.parametrize('raw',[None,'{}',bytearray(b'{}'),b' '*262145,b'{"x":NaN}',b'{"x":"\\ud800"}'])
def test_intent_boundary_types_bounds_and_unicode_fail_closed(raw):
    with pytest.raises(I.IntentErrorV1):I.load_intent_v1(raw)


def test_renderer_escapes_controls_and_rejects_promoted_claims():
    source,pins=fixture();intent,pin=confirmed(source,pins)
    source['stages'][0]['operand']=5
    result,_=check(source,pins,intent,pin)
    doc=json.loads(result.document)
    doc['differences'][0]['actual']='unsafe\ntext\x1b[31m\t\u202e'
    rendered=I.render_report_v1(I.PipelineIntentReportV1(canonical_json_v1(doc)))
    assert '\x1b' not in rendered and '\u202e' not in rendered
    assert '\\n' in rendered and '\\u001b' in rendered and '\\t' in rendered and '\\u202e' in rendered
    assert 'not independently verified evidence' in rendered
    for field,value in [('execution','PASS'),('source_authority','GRANTED'),('formal_proof','PROVED'),('natural_language_intent','ESTABLISHED')]:
        changed=json.loads(result.document);changed[field]=value
        with pytest.raises(I.IntentErrorV1):I.render_report_v1(I.PipelineIntentReportV1(canonical_json_v1(changed)))


def test_renderer_enforces_bound_and_canonical_bytes():
    source,pins=fixture();result,_=check(source,pins)
    for data in (result.document+b' ',b' '*524289,b'[]',b'{"schema":1,"schema":2}\n'):
        with pytest.raises(I.IntentErrorV1):I.render_report_v1(I.PipelineIntentReportV1(data))


def test_unconfirmed_intent_still_requires_fresh_compilation_and_valid_hosts():
    source,pins=fixture();intent=draft(source,pins)
    doc=json.loads(intent.document);doc['pipeline_sha256']='0'*64
    bad=I.PipelineIntentV1(canonical_json_v1(doc))
    assert check(source,pins,bad)[1]['status']=='INVALID_INTENT'
    pins['expected_bindings_sha256']='0'*64
    assert check(source,pins)[1]['status']=='HOST_INPUT_FAILURE'


@pytest.mark.parametrize('mutation',['confirmation','comparison','identities','differences'])
def test_renderer_rejects_internally_inconsistent_recorded_match(mutation):
    source,pins=fixture();intent,pin=confirmed(source,pins)
    result,_=check(source,pins,intent,pin)
    doc=json.loads(result.document)
    if mutation=='confirmation':doc['confirmation']='UNCONFIRMED'
    elif mutation=='comparison':doc['comparison']['ast_equal']=False
    elif mutation=='identities':doc['candidate_pipeline_sha256']='0'*64
    else:doc['differences']=[{'path':'/x','expected':1,'actual':2,'message':'Changed'}]
    with pytest.raises(I.IntentErrorV1):I.render_report_v1(I.PipelineIntentReportV1(canonical_json_v1(doc)))
