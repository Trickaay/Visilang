"""Intent fixtures are independent host requirements, never model authority."""
from dataclasses import replace
import json
import socket
import pytest
from relativity_kernel_dsl import source_registry as sr, visilang_frontend as v
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl._workbench_io import digest, dumps
from relativity_kernel_dsl.visilang_intent import IntentSpec, draft_intent, check_intent

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*a,**kw):raise AssertionError('No network or evaluator allowed')
    monkeypatch.setattr(socket.socket,'connect',blocked);monkeypatch.setattr(socket,'getaddrinfo',blocked)
    from relativity_kernel_dsl import structured_runtime,visilang_workbench
    monkeypatch.setattr(structured_runtime,'evaluate',blocked)
    monkeypatch.setattr(visilang_workbench,'evaluate_registered',blocked)


def fixture(root,*,eligible=True,candidates=(1,),value=-(2**63),allow_empty=False,max_edges=4):
    record=dumps({'schema':sr.SOURCE_SCHEMA,'source_id':'test:one','revision':'r1','value':value})
    (root/'one.json').write_text(record)
    dec=v.Declaration('beam','14','2')
    raw=dumps({'schema':sr.REGISTRY_SCHEMA,'registry_id':'test','revision':'r1',
       'context':{'schema':v.CONTEXT_SCHEMA,'id':'ctx','revision':'r1','destination':7,
           'symbols':[{'declaration':dec.to_dict(),'sources':list(candidates)},
                      {'declaration':v.Declaration('alias').to_dict(),'sources':[1]}]},
       'sources':[{'source':1,'source_id':'test:one','revision':'r1','path':'one.json','sha256':digest(record.encode()),'eligible':eligible}]})
    registry=sr.load_registry(raw,expected_sha256=digest(raw.encode()))
    request=ProposalRequest('Host reviewed requirements.',(dec,v.Declaration('alias')),max_edges=max_edges,allow_empty=allow_empty)
    program=v.SourceProgram(7,'ctx','r1',(v.SourceEdge(8,'beam₁₄²',True,-1),v.SourceEdge(2,'beam_{14}^{2}',True,-1)))
    return registry,request,program

def envelope(program=None):
    return dumps({'schema':'visilang.proposal.v1','decision':'abstain' if program is None else 'propose',
                  'source':'' if program is None else program.to_json(),'explanation':'Fixture claim, not trusted.'})

def check(root,registry,request,program,payload=None,confirmed=True):
    intent=draft_intent(program,request,registry=registry)
    return check_intent(envelope(program) if payload is None else payload,request,registry=registry,source_root=root,
                        intent=intent,expected_intent_sha256=intent.sha256 if confirmed else None)

def test_repeat_and_safe_unicode_match_without_execution(tmp_path):
    reg,req,program=fixture(tmp_path)
    actual=replace(program,edges=tuple(replace(e,source='beam_{14}^{2}') for e in program.edges))
    result=check(tmp_path,reg,req,program,envelope(actual))
    assert result['status']=='MATCH' and result['feasibility']=='SATISFIABLE'
    assert result['execution']=='NOT_RUN' and result['natural_language_intent']=='NOT_ESTABLISHED'
    assert result['explanation_truth']=='NOT_VERIFIED'
    assert result['proposal']['intent']=='NOT_ESTABLISHED' and result['proposal']['execution']=='NOT_RUN'
    assert result['proposal']['compilation']['plan']['edges'][0]['value']==-(2**63)

def test_parsing_does_not_confirm(tmp_path):
    reg,req,p=fixture(tmp_path);i=draft_intent(p,req,registry=reg)
    parsed=IntentSpec.from_json(i.to_json())
    assert parsed==i and parsed.sha256==i.sha256
    r=check(tmp_path,reg,req,p,confirmed=False)
    assert r['status']=='UNCONFIRMED' and r['feasibility']=='NOT_CHECKED'
    r=check_intent(envelope(p),req,registry=reg,source_root=tmp_path)
    assert r['status']=='UNCONFIRMED'

@pytest.mark.parametrize('mutation',['drop','repeat','order','id','source','eligibility','polarity'])
def test_permitted_wrong_program_is_mismatch(tmp_path,mutation):
    reg,req,p=fixture(tmp_path)
    edges=list(p.edges)
    if mutation=='drop':edges=edges[:1]
    if mutation=='repeat':edges.append(replace(edges[0],id=10))
    if mutation=='order':edges.reverse()
    if mutation=='id':edges[0]=replace(edges[0],id=9)
    if mutation=='source':edges[0]=replace(edges[0],source='alias')
    if mutation=='eligibility':edges[0]=replace(edges[0],eligible=False)
    if mutation=='polarity':edges[0]=replace(edges[0],polarity=1)
    r=check(tmp_path,reg,req,p,envelope(replace(p,edges=tuple(edges))))
    assert r['status']=='MISMATCH' and r['proposal']['status']=='CANDIDATE_VALIDATED'
    assert r['differences']

@pytest.mark.parametrize('eligible,polarity,value',[(False,-1,7),(True,0,11),(True,1,0),(False,0,0)])
def test_legal_ineligible_unknown_and_zero_are_satisfiable(tmp_path,eligible,polarity,value):
    reg,req,p=fixture(tmp_path,eligible=eligible,value=value)
    p=replace(p,edges=(replace(p.edges[0],eligible=eligible,polarity=polarity),))
    assert check(tmp_path,reg,req,p)['status']=='MATCH'
    assert check(tmp_path,reg,req,p,envelope())['status']=='UNNECESSARY_ABSTENTION'

@pytest.mark.parametrize('reason',['ceiling','missing','unresolved','budget','empty','context','destination'])
def test_impossible_requirements_have_structured_reasons(tmp_path,reason):
    reg,req,p=fixture(tmp_path,eligible=reason!='ceiling',candidates=() if reason=='unresolved' else (1,),max_edges=1 if reason=='budget' else 4)
    if reason=='missing':p=replace(p,edges=(replace(p.edges[0],source='missing'),))
    if reason=='empty':p=replace(p,edges=())
    if reason=='context':p=replace(p,context_revision='r2')
    if reason=='destination':p=replace(p,destination=9)
    r=check(tmp_path,reg,req,p,envelope())
    assert r['status']=='CORRECT_ABSTENTION' and r['feasibility']=='UNSATISFIABLE' and r['blockers']

def test_lowering_eligibility_and_partial_program_are_not_repairs(tmp_path):
    reg,req,p=fixture(tmp_path,eligible=False)
    lowered=replace(p,edges=tuple(replace(e,eligible=False) for e in p.edges))
    r=check(tmp_path,reg,req,p,envelope(lowered))
    assert r['status']=='MISMATCH' and r['proposal']['status']=='CANDIDATE_VALIDATED'
    assert r['differences'][0]['code']=='REQUIRED_ABSTENTION'

def test_empty_allowed_is_program_not_abstention(tmp_path):
    reg,req,p=fixture(tmp_path,allow_empty=True);p=replace(p,edges=())
    assert check(tmp_path,reg,req,p)['status']=='MATCH'
    assert check(tmp_path,reg,req,p,envelope())['status']=='UNNECESSARY_ABSTENTION'

@pytest.mark.parametrize('mutation',['request','registry','capability','wrongpin','missingintent'])
def test_independent_pin_and_all_bindings(tmp_path,mutation):
    reg,req,p=fixture(tmp_path);intent=draft_intent(p,req,registry=reg);pin=intent.sha256
    if mutation=='request':intent=replace(intent,request_sha256='0'*64);pin=intent.sha256
    if mutation=='registry':intent=replace(intent,registry_sha256='0'*64);pin=intent.sha256
    if mutation=='capability':intent=replace(intent,capability_sha256='0'*64);pin=intent.sha256
    if mutation=='wrongpin':pin='0'*64
    if mutation=='missingintent':intent=None
    r=check_intent(envelope(),req,registry=reg,source_root=tmp_path,intent=intent,expected_intent_sha256=pin)
    assert r['status']=='INVALID_INTENT' and r['confirmation']=='UNCONFIRMED'

@pytest.mark.parametrize('mutation',['extra','float','boolean','duplicate','confirmed','gold'])
def test_intent_schema_rejects_model_authority_fields(tmp_path,mutation):
    reg,req,p=fixture(tmp_path);i=draft_intent(p,req,registry=reg);d=json.loads(i.to_json())
    if mutation in ('extra','confirmed','gold'):d[mutation]=True
    if mutation=='float':d['program']['edges'][0]['id']=1.0
    if mutation=='boolean':d['program']['edges'][0]['id']=True
    data=dumps(d)
    if mutation=='duplicate':data=data[:-1]+',"schema":"'+d['schema']+'"}'
    r=check_intent(envelope(),req,registry=reg,source_root=tmp_path,intent=data,expected_intent_sha256=i.sha256)
    assert r['status']=='INVALID_INTENT'

@pytest.mark.parametrize('damage',['changed','missing'])
def test_source_damage_is_not_semantic_abstention(tmp_path,damage):
    reg,req,p=fixture(tmp_path,eligible=False)
    if damage=='changed':(tmp_path/'one.json').write_text('{}')
    else:(tmp_path/'one.json').unlink()
    r=check(tmp_path,reg,req,p,envelope())
    assert r['status']=='OPERATIONAL_FAILURE' and r['feasibility']=='NOT_CHECKED'

def test_malformed_proposal_does_not_bypass_validator(tmp_path):
    reg,req,p=fixture(tmp_path)
    assert check(tmp_path,reg,req,p,'{}')['status']=='REJECTED'
