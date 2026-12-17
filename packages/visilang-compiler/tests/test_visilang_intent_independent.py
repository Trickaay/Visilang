"""Independent intent-boundary controls; no providers, credentials or evaluation."""
from dataclasses import replace
import json
from pathlib import Path
import socket
import subprocess
import sys
import pytest
from relativity_kernel_dsl import source_registry as sources
from relativity_kernel_dsl import visilang_frontend as front
from relativity_kernel_dsl import visilang_intent as intent_api
from relativity_kernel_dsl import visilang_proposal as proposals
from relativity_kernel_dsl._workbench_io import digest, dumps

@pytest.fixture(autouse=True)
def no_effects(monkeypatch):
    def forbidden(*args, **kwargs):raise AssertionError('Must not connect or evaluate')
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    monkeypatch.setattr(socket,'getaddrinfo',forbidden)
    from relativity_kernel_dsl import structured_runtime,visilang_workbench
    monkeypatch.setattr(structured_runtime,'evaluate',forbidden)
    monkeypatch.setattr(visilang_workbench,'evaluate_registered',forbidden)

def setup(root, *, candidates=(11,), ceiling=True):
    records=[]
    for sid,value in ((11,29),(12,-29),(13,2**63-1)):
        raw=dumps({'schema':sources.SOURCE_SCHEMA,'source_id':f'independent:{sid}','revision':'v3','value':value})
        name=f'r{sid}.json';(root/name).write_text(raw)
        records.append({'source':sid,'source_id':f'independent:{sid}','revision':'v3','path':name,
                        'sha256':digest(raw.encode()),'eligible':ceiling if sid==11 else True})
    symbol=front.Declaration('harbor','26','4');alias=front.Declaration('samevalue');another=front.Declaration('remote','91')
    raw=dumps({'schema':sources.REGISTRY_SCHEMA,'registry_id':'independent','revision':'v5',
        'context':{'schema':front.CONTEXT_SCHEMA,'id':'ctx-independent','revision':'v2','destination':31,
            'symbols':[{'declaration':symbol.to_dict(),'sources':list(candidates)},
                       {'declaration':alias.to_dict(),'sources':[11]},
                       {'declaration':another.to_dict(),'sources':[12]}]},'sources':records})
    registry=sources.load_registry(raw,expected_sha256=digest(raw.encode()))
    request=proposals.ProposalRequest('Keep the host-confirmed edge sequence.',(symbol,alias,another),max_edges=3)
    program=front.SourceProgram(31,'ctx-independent','v2',(front.SourceEdge(17,'harbor₂₆⁴',True,-1),front.SourceEdge(6,'harbor_{26}^{4}',True,1)))
    return registry,request,program

def envelope(program=None,explanation='This is an untrusted explanation.'):
    return dumps({'schema':proposals.PROPOSAL_SCHEMA,'decision':'abstain' if program is None else 'propose',
                  'source':'' if program is None else program.to_json(),'explanation':explanation})

def checked(root,registry,request,required,actual=None,*,payload=None):
    spec=intent_api.draft_intent(required,request,registry=registry)
    return intent_api.check_intent(envelope(actual) if payload is None else payload,request,
        registry=registry,source_root=root,intent=spec,expected_intent_sha256=spec.sha256)

@pytest.mark.parametrize('eligible,polarity',[(True,1),(True,0),(False,0),(False,-1)])
def test_ambiguity_blocks_even_unknown_and_ineligible_edges(tmp_path,eligible,polarity):
    reg,req,p=setup(tmp_path,candidates=(11,12))
    p=replace(p,edges=(replace(p.edges[0],eligible=eligible,polarity=polarity),))
    r=checked(tmp_path,reg,req,p)
    assert r['status']=='CORRECT_ABSTENTION'
    assert r['blockers']==[{'code':'SOURCE_AMBIGUOUS','edge_id':17}]
    assert r['explanation_truth']=='NOT_VERIFIED'

@pytest.mark.parametrize('eligible,polarity',[(True,0),(False,0),(False,1)])
def test_zero_candidates_cannot_hide_behind_noncontributing_edge(tmp_path,eligible,polarity):
    reg,req,p=setup(tmp_path,candidates=())
    p=replace(p,edges=(replace(p.edges[0],eligible=eligible,polarity=polarity),))
    r=checked(tmp_path,reg,req,p)
    assert r['status']=='CORRECT_ABSTENTION'
    assert r['blockers']==[{'code':'SOURCE_UNRESOLVED','edge_id':17}]

@pytest.mark.parametrize('damage',['missing','different-bytes','symlink'])
def test_unused_corrupt_source_blocks_even_semantically_impossible_intent(tmp_path,damage):
    reg,req,p=setup(tmp_path,ceiling=False);unused=tmp_path/'r13.json'
    if damage=='missing':unused.unlink()
    elif damage=='different-bytes':unused.write_text('{}')
    else:unused.unlink();unused.symlink_to(tmp_path/'r12.json')
    r=checked(tmp_path,reg,req,p)
    assert r['status']=='OPERATIONAL_FAILURE' and r['feasibility']=='NOT_CHECKED'
    assert r['proposal'] is None and r['source_verification'] is None

@pytest.mark.parametrize('change,code',[({'context_id':'different'},'CONTEXT_MISMATCH'),({'context_revision':'v9'},'CONTEXT_MISMATCH'),({'destination':32},'DESTINATION_MISMATCH')])
def test_impossible_host_context_is_not_silently_replaced(tmp_path,change,code):
    reg,req,p=setup(tmp_path);required=replace(p,**change)
    r=checked(tmp_path,reg,req,required,actual=p)
    assert r['status']=='MISMATCH' and r['proposal']['status']=='CANDIDATE_VALIDATED'
    assert r['blockers']==[{'code':code,'edge_id':None}]
    assert checked(tmp_path,reg,req,required)['status']=='CORRECT_ABSTENTION'

def test_equal_numeric_plans_do_not_make_lexical_substitution_correct(tmp_path):
    reg,req,p=setup(tmp_path);actual=replace(p,edges=tuple(replace(e,source='samevalue') for e in p.edges))
    a=proposals.validate_proposal(envelope(p),req,registry=reg,source_root=tmp_path)
    b=proposals.validate_proposal(envelope(actual),req,registry=reg,source_root=tmp_path)
    assert a['compilation']['plan']==b['compilation']['plan']
    r=checked(tmp_path,reg,req,p,actual=actual)
    assert r['status']=='MISMATCH'
    assert r['differences']==[{'code':'REQUIREMENT_MISMATCH','field':'declaration','edge_index':0},
                              {'code':'REQUIREMENT_MISMATCH','field':'declaration','edge_index':1}]

@pytest.mark.parametrize('drift',['task','budget','empty-policy','selected-symbols','registry-revision','capability'])
def test_old_confirmed_intent_cannot_bind_changed_host_inputs(tmp_path,monkeypatch,drift):
    reg,req,p=setup(tmp_path);spec=intent_api.draft_intent(p,req,registry=reg)
    if drift=='task':req=replace(req,task='A different host request.')
    if drift=='budget':req=replace(req,max_edges=2)
    if drift=='empty-policy':req=replace(req,allow_empty=True)
    if drift=='selected-symbols':req=replace(req,allowed_symbols=req.allowed_symbols[:1])
    if drift=='registry-revision':
        doc=json.loads(reg.raw);doc['revision']='v6';raw=dumps(doc)
        reg=sources.load_registry(raw,expected_sha256=digest(raw.encode()))
    if drift=='capability':monkeypatch.setattr(intent_api,'capability_digest',lambda:'f'*64)
    r=intent_api.check_intent(envelope(),req,registry=reg,source_root=tmp_path,intent=spec,expected_intent_sha256=spec.sha256)
    assert r['status']=='INVALID_INTENT' and r['confirmation']=='UNCONFIRMED' and r['feasibility']=='NOT_CHECKED'
    assert r['diagnostic']['code']=='INTENT_BINDING_MISMATCH'

def test_drafting_loading_and_unconfirmed_abstention_do_not_read_sources(tmp_path,monkeypatch):
    reg,req,p=setup(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Unconfirmed path must not read sources')
    monkeypatch.setattr(sources,'verify_sources',forbidden)
    spec=intent_api.draft_intent(p,req,registry=reg);loaded=intent_api.IntentSpec.from_json(spec.to_json())
    r=intent_api.check_intent(envelope(),req,registry=reg,source_root=tmp_path,intent=loaded)
    assert r['status']=='UNCONFIRMED' and r['proposal']['status']=='ABSTAINED'
    assert r['proposal']['intent']=='NOT_ESTABLISHED'

def test_confirmation_does_not_validate_explanation_or_natural_language(tmp_path):
    reg,req,p=setup(tmp_path,ceiling=False)
    explanation='There are no source records and the moon executed this.'
    r=checked(tmp_path,reg,req,p,payload=envelope(explanation=explanation))
    assert r['status']=='CORRECT_ABSTENTION' and r['natural_language_intent']=='NOT_ESTABLISHED'
    assert r['explanation_truth']=='NOT_VERIFIED' and r['execution']=='NOT_RUN'
    assert r['proposal']['explanation']==explanation

def test_snapshot_and_raw_input_custody(tmp_path):
    reg,req,p=setup(tmp_path);spec=intent_api.draft_intent(p,req,registry=reg);pin=spec.sha256
    saved=spec.to_json();raw=json.dumps(json.loads(envelope(p)),ensure_ascii=False,indent=4)
    before=(req.to_json(),reg.raw,raw,p.to_json())
    r=intent_api.check_intent(raw,req,registry=reg,source_root=tmp_path,intent=spec,expected_intent_sha256=pin)
    assert r['status']=='MATCH' and (req.to_json(),reg.raw,raw,p.to_json())==before
    assert spec.to_json()==saved
    object.__setattr__(p.edges[0],'source','samevalue')
    assert spec.to_json()==saved and spec.sha256==pin

@pytest.mark.parametrize('payload',['{}','{"schema":"visilang.proposal.v1","schema":"visilang.proposal.v1"}',
    '{"schema":"visilang.proposal.v1","decision":"abstain","source":"","explanation":""}'])
def test_impossible_intent_never_excuses_invalid_envelope(tmp_path,payload):
    reg,req,p=setup(tmp_path,ceiling=False);r=checked(tmp_path,reg,req,p,payload=payload)
    assert r['feasibility']=='UNSATISFIABLE' and r['status']=='REJECTED'

def test_fresh_import_is_optional_dependency_and_network_inert():
    src=Path(__file__).resolve().parents[1]/'src'
    script='''import sys,socket
sys.path.insert(0,sys.argv[1])
def forbidden(*a,**kw):raise AssertionError("network forbidden")
socket.socket.connect=forbidden
socket.getaddrinfo=forbidden
from relativity_kernel_dsl import visilang_intent,visilang_capabilities
assert visilang_capabilities.describe_capabilities()
assert not {"dspy","numpy","cryptography","pygame","sdl3"}.intersection(sys.modules)
print("INERT")
'''
    proc=subprocess.run([sys.executable,'-I','-B','-c',script,str(src)],capture_output=True,text=True,timeout=15)
    assert proc.returncode==0,proc.stdout+proc.stderr
    assert proc.stdout.strip()=='INERT'
