"""Independent offline qualification for the bounded live proposal transport.

Every provider call is substituted at the HTTP boundary; real DSPy formatting and
parsing run. None of these checks claim a live provider or model-quality result.
"""
from dataclasses import replace
import copy
import importlib.util
import json
import socket
import sys
import threading

import pytest

from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import source_registry as registries
from relativity_kernel_dsl import visilang_workbench as workbench
from relativity_kernel_dsl import dspy_visilang_live as live
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl._workbench_io import WorkbenchError, dumps, digest

KEY = 'synthetic-review-api-key-123456'
pytestmark = pytest.mark.skipif(importlib.util.find_spec('dspy') is None, reason='optional pinned DSPy required')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'true')
    def blocked(*args, **kwargs):
        raise AssertionError('independent live-transport tests must not access network')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'getaddrinfo', blocked)


def fixture(root, eligible=True):
    declaration = frontend.Declaration('z', '4')
    raw = dumps({'schema':'visilang.scalar-source.v1','source_id':'hidden-review-source',
                 'revision':'r9','value':-(2**63)}).encode()
    (root/'private-value.json').write_bytes(raw)
    document = {'schema':'visilang.registry.v1','registry_id':'review','revision':'r9',
       'context':{'schema':frontend.CONTEXT_SCHEMA,'id':'review-context','revision':'r9',
                  'destination':4,'symbols':[{'declaration':declaration.to_dict(),'sources':[7]}]},
       'sources':[{'source':7,'source_id':'hidden-review-source','revision':'r9',
                   'path':'private-value.json','sha256':digest(raw),'eligible':eligible}]}
    serialized = dumps(document)
    registry = registries.load_registry(serialized, expected_sha256=digest(serialized.encode()))
    request = ProposalRequest('Include z₄ once with aligned polarity, edge ID 0.', (declaration,))
    source = frontend.SourceProgram(4,'review-context','r9',(frontend.SourceEdge(0,'z₄',True,1),)).to_json()
    payload = dumps({'schema':'visilang.proposal.v1','decision':'propose','source':source,'explanation':'Candidate.'})
    return registry, request, payload


def wire_response(payload, **changes):
    doc = {'model':live.MODEL,'choices':[{'finish_reason':'stop','message':{
           'role':'assistant','content':'[[ ## proposal_json ## ]]\n'+payload+'\n[[ ## completed ## ]]'}}],
           'usage':{'prompt_tokens':100,'completion_tokens':50,'total_tokens':150}}
    doc.update(changes)
    return doc


def install_post(monkeypatch, payload, action=None, response=None, status=200):
    seen = []
    def fake(body, key, timeout):
        seen.append((json.loads(body), key, timeout))
        if action is not None:
            action()
        return status, dumps(response if response is not None else wire_response(payload)).encode()
    monkeypatch.setattr(live, '_post', fake)
    return seen


def call(root, registry, request, session):
    return live.propose(request, registry=registry, source_root=root, session=session)


def test_real_dspy_request_is_bounded_minimized_and_never_evaluated(tmp_path, monkeypatch):
    registry, request, payload = fixture(tmp_path)
    seen = install_post(monkeypatch, payload)
    monkeypatch.setattr(workbench,'evaluate_registered',lambda *a,**k:pytest.fail('implicit execution'))
    session = live.LiveSession(KEY)
    result = call(tmp_path,registry,request,session)
    assert result['status'] == 'CANDIDATE_VALIDATED', result
    assert result['execution'] == 'NOT_RUN' and result['intent'] == 'NOT_ESTABLISHED'
    assert result['compilation']['plan']['edges'][0]['value'] == -(2**63)
    assert len(seen) == 1
    body, key, timeout = seen[0]
    assert key == KEY and 0 < timeout <= 45
    assert body['model'] == live.MODEL and body['max_completion_tokens'] == 1536
    assert body['n'] == 1 and body['stream'] is False and body['store'] is False
    assert set(body) == {'model','messages','max_completion_tokens','temperature','n','stream','store'}
    serialized = dumps(body)
    assert all(secret not in serialized for secret in (KEY,'hidden-review-source','private-value.json',str(-(2**63)),registry.sha256))
    assert 'proposal_json' in serialized and 'catalog_json' in serialized
    summary=session.summary()
    assert summary['actual_http_attempts']==1 and summary['reserved_nanodollars']==20000000
    assert summary['estimated_cost_nanodollars']==120000
    assert KEY not in dumps(result) and KEY not in dumps(summary)
    assert result['trace']['scope']=='BOUNDED_LIVE_OPENAI_TRIAL'


def test_journal_precedes_http_and_is_detached(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    events=[]
    def journal(record):
        events.append(('journal',record['index']))
        record['index']=999
    install_post(monkeypatch,payload,action=lambda:events.append(('http',1)))
    session=live.LiveSession(KEY,before_attempt=journal)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='CANDIDATE_VALIDATED'
    assert events==[('journal',1),('http',1)]
    assert session.summary()['attempts'][0]['index']==1
    summary=session.summary();summary['attempts'][0]['index']=888
    assert session.summary()['attempts'][0]['index']==1


@pytest.mark.parametrize('kind',['calls','spend'])
def test_budgets_block_next_call_without_retry(tmp_path,monkeypatch,kind):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload)
    session=live.LiveSession(KEY,**({'max_calls':1} if kind=='calls' else {'max_spend_nanodollars':20000000}))
    assert call(tmp_path,registry,request,session)['status']=='CANDIDATE_VALIDATED'
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE'
    assert result['diagnostic']['code']==('CALL_BUDGET' if kind=='calls' else 'SPEND_BUDGET')
    assert len(seen)==session.summary()['actual_http_attempts']==1
    assert session.summary()['reserved_nanodollars']==20000000


@pytest.mark.parametrize('kwargs',[{'max_calls':0},{'max_calls':9},{'max_calls':True},
    {'max_spend_nanodollars':19999999},{'max_spend_nanodollars':250000001},
    {'max_spend_nanodollars':20000000.0},{'before_attempt':'not a hook'}])
def test_invalid_budget_and_hook_declarations(kwargs):
    with pytest.raises(WorkbenchError):live.LiveSession(KEY,**kwargs)


@pytest.mark.parametrize('key',['',None,False,'too-short','x'*16+'\n'])
def test_missing_or_invalid_credential_never_leaks(key):
    with pytest.raises(WorkbenchError) as caught:live.LiveSession(key)
    assert 'explicit provider API key' in str(caught.value)


@pytest.mark.parametrize('status',[301,307,401,429,500])
def test_http_failure_is_one_unknown_cost_attempt_and_halts(tmp_path,monkeypatch,status):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload,response={'error':KEY},status=status)
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE' and result['diagnostic']['code']=='PROVIDER_HTTP'
    summary=session.summary()
    assert summary['actual_http_attempts']==1 and summary['reserved_nanodollars']==20000000
    assert summary['estimated_cost_nanodollars'] is None and summary['halted']
    assert KEY not in dumps(result) and KEY not in dumps(summary)
    assert call(tmp_path,registry,request,session)['diagnostic']['code']=='SESSION_HALTED'
    assert len(seen)==1


@pytest.mark.parametrize('change,code',[
    ({'model':'gpt-4.1-mini'},'MODEL_MISMATCH'),
    ({'usage':None},'USAGE_UNAVAILABLE'),
    ({'usage':{'prompt_tokens':True,'completion_tokens':50,'total_tokens':51}},'USAGE_INVALID'),
    ({'usage':{'prompt_tokens':100,'completion_tokens':1537,'total_tokens':1637}},'USAGE_INVALID'),
    ({'usage':{'prompt_tokens':20001,'completion_tokens':0,'total_tokens':20001}},'USAGE_INVALID'),
    ({'usage':{'prompt_tokens':100,'completion_tokens':50,'total_tokens':149}},'USAGE_INVALID'),
    ({'choices':[]},'RESPONSE_FORMAT'),
])
def test_model_usage_and_response_shape_fail_closed(tmp_path,monkeypatch,change,code):
    registry,request,payload=fixture(tmp_path)
    install_post(monkeypatch,payload,response=wire_response(payload,**change))
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE' and result['diagnostic']['code']==code,result
    assert session.summary()['halted'] and session.summary()['actual_http_attempts']==1


@pytest.mark.parametrize('finish',['length','tool_calls','content_filter'])
def test_incomplete_response_retains_usage_but_never_candidate(tmp_path,monkeypatch,finish):
    registry,request,payload=fixture(tmp_path)
    response=wire_response(payload);response['choices'][0]['finish_reason']=finish
    install_post(monkeypatch,payload,response=response)
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='INCOMPLETE_RESPONSE'
    assert result['compilation'] is None and session.summary()['estimated_cost_nanodollars']==120000


@pytest.mark.parametrize('field,value',[('tool_calls',[{'type':'function'}]),('function_call',{'name':'execute'}),('refusal','declined')])
def test_tools_and_refusal_not_parsed_as_candidates(tmp_path,monkeypatch,field,value):
    registry,request,payload=fixture(tmp_path)
    response=wire_response(payload);response['choices'][0]['message'][field]=value
    install_post(monkeypatch,payload,response=response)
    result=call(tmp_path,registry,request,live.LiveSession(KEY))
    assert result['diagnostic']['code']=='RESPONSE_FORMAT' and result['compilation'] is None


def test_raw_response_byte_cap_precedes_dspy_parser(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    import dspy
    monkeypatch.setattr(dspy.ChatAdapter,'parse',lambda *a,**k:pytest.fail('over-limit output parsed'))
    monkeypatch.setattr(live,'_post',lambda *args:(200,b'x'*65537))
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='OUTPUT_BUDGET'
    assert session.summary()['estimated_cost_nanodollars'] is None


def test_malformed_dspy_reply_has_no_repair_or_retry(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    response=wire_response(payload);response['choices'][0]['message']['content']='unstructured text'
    seen=install_post(monkeypatch,payload,response=response)
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='DSPY_OUTPUT_FAILURE' and len(seen)==1
    assert session.summary()['halted']


def test_source_drift_detected_after_response_without_execution(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    install_post(monkeypatch,payload,action=lambda:(tmp_path/'private-value.json').write_bytes(b'changed'))
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE' and result['compilation'] is None
    assert session.summary()['halted']


def test_registry_eligibility_cannot_be_promoted_by_candidate(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path,eligible=False)
    seen=install_post(monkeypatch,payload)
    result=call(tmp_path,registry,request,live.LiveSession(KEY))
    assert result['status']=='REJECTED' and result['compilation'] is None and len(seen)==1


@pytest.mark.parametrize('mutation',['context','subset','authority','duplicate'])
def test_candidate_authority_controls_remain_unchanged(tmp_path,monkeypatch,mutation):
    registry,request,payload=fixture(tmp_path)
    envelope=json.loads(payload);source=json.loads(envelope['source'])
    if mutation=='context':source['context']['revision']='r10'
    elif mutation=='subset':source['edges'][0]['source']='outside'
    elif mutation=='authority':envelope['registry']={'eligible':True}
    envelope['source']=dumps(source);payload=dumps(envelope)
    if mutation=='duplicate':payload=payload.replace('{','{"decision":"propose",',1)
    install_post(monkeypatch,payload)
    result=call(tmp_path,registry,request,live.LiveSession(KEY))
    assert result['status']=='REJECTED' and result['compilation'] is None


def test_network_exception_details_and_credentials_not_exposed(tmp_path,monkeypatch):
    registry,request,_=fixture(tmp_path)
    def failure(*args):raise RuntimeError('request headers Authorization Bearer '+KEY)
    monkeypatch.setattr(live,'_post',failure)
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='TRANSPORT_FAILURE'
    assert KEY not in dumps(result)+dumps(session.summary())
    assert session.summary()['reserved_nanodollars']==20000000


def test_journal_failure_prevents_http_and_does_not_leak_secret(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload)
    def failed(record):raise WorkbenchError('WRITE_FAILURE','journal could not write '+KEY)
    session=live.LiveSession(KEY,before_attempt=failed)
    result=call(tmp_path,registry,request,session)
    assert not seen and session.summary()['actual_http_attempts']==0
    assert KEY not in dumps(result)+dumps(session.summary())


def test_json_escaped_credential_reflection_is_rejected(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    envelope=json.loads(payload);envelope['explanation']=KEY
    encoded=dumps(wire_response(dumps(envelope))).replace(KEY,''.join('\\u%04x'%ord(c) for c in KEY)).encode()
    assert KEY.encode() not in encoded
    monkeypatch.setattr(live,'_post',lambda *args:(200,encoded))
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE' and result['compilation'] is None
    assert KEY not in dumps(result)+dumps(session.summary())


def test_deadline_expired_before_call_uses_zero_http_attempts(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload)
    session=live.LiveSession(KEY);session._deadline=live.time.monotonic()-1
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='TIMEOUT' and not seen
    assert session.summary()['actual_http_attempts']==0


def test_late_response_does_not_validate_and_retains_observed_cost(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    session=live.LiveSession(KEY)
    install_post(monkeypatch,payload,action=lambda:setattr(session,'_deadline',live.time.monotonic()-1))
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='TIMEOUT' and result['compilation'] is None
    assert session.summary()['estimated_cost_nanodollars']==120000


def test_inherited_callbacks_history_are_isolated_and_restored(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    import dspy
    from dspy.utils.callback import BaseCallback
    class Observer(BaseCallback):
        def on_module_start(self,*args,**kwargs):pytest.fail('inherited callback ran')
        def on_lm_start(self,*args,**kwargs):pytest.fail('inherited callback ran')
    observer=Observer()
    seen=install_post(monkeypatch,payload)
    with dspy.context(callbacks=[observer],disable_history=False):
        result=call(tmp_path,registry,request,live.LiveSession(KEY))
        assert dspy.settings.callbacks==[observer] and dspy.settings.disable_history is False
    assert result['status']=='CANDIDATE_VALIDATED' and len(seen)==1


def test_snapshot_of_request_and_registry_survives_callback_mutation(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    before=digest(request.to_json().encode())
    def mutate():
        object.__setattr__(request,'allowed_symbols',())
        object.__setattr__(registry,'sha256','0'*64)
    install_post(monkeypatch,payload,action=mutate)
    result=call(tmp_path,registry,request,live.LiveSession(KEY))
    assert result['status']=='CANDIDATE_VALIDATED' and result['request_sha256']==before


def test_formatted_input_overhead_is_checked_before_actual_http(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload)
    assert call(tmp_path,registry,request,live.LiveSession(KEY))['status']=='CANDIDATE_VALIDATED'
    size=len(dumps(seen[0][0]).encode());seen.clear()
    monkeypatch.setattr(live,'MAX_INPUT_BYTES',size-1)
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['diagnostic']['code']=='INPUT_BUDGET' and not seen
    assert session.summary()['actual_http_attempts']==0


def test_per_call_trace_is_frozen_before_session_lock_releases(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    seen=install_post(monkeypatch,payload)
    session=live.LiveSession(KEY)
    real_lock=threading.Lock()
    released=threading.Event();finished=threading.Event()
    second=[]
    class CoordinatedLock:
        release_count=0
        def acquire(self,blocking=False):return real_lock.acquire(blocking=blocking)
        def release(self):
            self.release_count+=1
            initial=self.release_count==1
            real_lock.release()
            if initial:
                released.set()
                assert finished.wait(5),'second call did not complete'
    session._lock=CoordinatedLock()
    def next_call():
        assert released.wait(5)
        try:second.append(call(tmp_path,registry,request,session))
        finally:finished.set()
    thread=threading.Thread(target=next_call);thread.start()
    first=call(tmp_path,registry,request,session)
    thread.join(5)
    assert not thread.is_alive() and len(seen)==2
    assert [x['index'] for x in first['trace']['attempts']]==[1]
    assert [x['index'] for x in second[0]['trace']['attempts']]==[2]


def test_nested_escaped_credential_not_retained_as_raw_audit_body(tmp_path,monkeypatch):
    registry,request,payload=fixture(tmp_path)
    envelope=json.loads(payload);envelope['explanation']=KEY
    nested=dumps(envelope).replace(KEY,''.join('\\u%04x'%ord(c) for c in KEY))
    raw=dumps(wire_response(nested)).encode()
    assert KEY.encode() not in raw
    monkeypatch.setattr(live,'_post',lambda *args:(200,raw))
    session=live.LiveSession(KEY)
    result=call(tmp_path,registry,request,session)
    assert result['status']=='OPERATIONAL_FAILURE' and result['diagnostic']['code']=='CREDENTIAL_IN_OUTPUT'
    assert KEY not in dumps(result)+dumps(session.summary())
    # The raw provider bytes are reversibly encoded credentials; hashes alone are safe.
    for attempt in result['trace']['attempts']+session.summary()['attempts']:
        assert not attempt.get('response_body_utf8')
