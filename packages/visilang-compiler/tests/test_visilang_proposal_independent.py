"""Independent authority, call-budget and non-execution proposal controls.

Scripted responses exercise real DSPy formatting, not model understanding.
Fixtures are new scalar records; no original experiment data is edited/imported.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import pytest

from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import source_registry as registry_api
from relativity_kernel_dsl import structured_runtime as runtime
from relativity_kernel_dsl import visilang_workbench as workbench
from relativity_kernel_dsl import visilang_proposal as proposal
from relativity_kernel_dsl import dspy_visilang_proposal as bridge
from relativity_kernel_dsl._workbench_io import digest, dumps

requires_dspy = pytest.mark.skipif(importlib.util.find_spec('dspy') is None, reason='optional DSPy fixture dependency absent')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'true')
    def forbidden(*args, **kwargs):
        raise AssertionError('proposal fixture must not access network')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)


def fixture(root, *, eligible=True, ambiguous=False):
    entries=[]
    for index,(base,value) in enumerate((('x',7831749381726331),('y',19)),1):
        raw=dumps({'schema':'visilang.scalar-source.v1','source_id':'hidden-id-'+base,
                   'revision':'source-r1','value':value}).encode()
        path='SECRET_'+base.upper()+'.json';(root/path).write_bytes(raw)
        entries.append({'source':index,'source_id':'hidden-id-'+base,'revision':'source-r1',
                        'path':path,'sha256':digest(raw),'eligible':eligible})
    symbols=[{'declaration':frontend.Declaration('x').to_dict(),'sources':[1,2] if ambiguous else [1]},
             {'declaration':frontend.Declaration('y').to_dict(),'sources':[2]}]
    document={'schema':'visilang.registry.v1','registry_id':'private-registry','revision':'reg-r1',
              'context':{'schema':frontend.CONTEXT_SCHEMA,'id':'context','revision':'context-r1',
                         'destination':7,'symbols':symbols},'sources':entries}
    raw=dumps(document)
    registry=registry_api.load_registry(raw,expected_sha256=digest(raw.encode()))
    request=proposal.ProposalRequest('Use x once with aligned polarity.',(frontend.Declaration('x'),frontend.Declaration('y')))
    return registry, request, document


def source(symbol='x', *, count=1, eligible=True, polarity=1, context='context', revision='context-r1', destination=7):
    return frontend.SourceProgram(destination,context,revision,
        tuple(frontend.SourceEdge(i,symbol,eligible,polarity) for i in range(count))).to_json()


def envelope(text=None, *, decision='propose', explanation='Scripted proposal'):
    return dumps({'schema':'visilang.proposal.v1','decision':decision,
                  'source':source() if text is None else text,'explanation':explanation})


def assert_not_executed(result):
    assert result['execution']=='NOT_RUN'
    assert result['intent']=='NOT_ESTABLISHED'
    assert 'runtime_result' not in result


def validate(root, registry, request, payload):
    return proposal.validate_proposal(payload,request,registry=registry,source_root=root)


class CountedFixture:
    fixture_id='independent-scripted-v1'
    stateful=False
    def __init__(self,payload,*,raw_reply=None,action=None):
        self.fixture=bridge.FixtureProposalEngine(payload,fixture_id=self.fixture_id,raw_reply=raw_reply)
        self.calls=0
        self.requests=[]
        self.action=action
    def complete(self,request):
        self.calls+=1
        self.requests.append(request)
        if self.action is not None:
            self.action()
        return self.fixture.complete(request)


def propose(root,registry,request,engine,**kwargs):
    return bridge.propose(request,registry=registry,source_root=root,engine=engine,**kwargs)


def test_core_validation_is_compile_only_and_task_wrong_is_not_claimed_correct(tmp_path,monkeypatch):
    registry,request,_=fixture(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('proposal validation executed a candidate')
    monkeypatch.setattr(runtime,'evaluate',forbidden)
    monkeypatch.setattr(workbench,'evaluate_registered',forbidden)
    from relativity_kernel_dsl._experimental_v1 import tva_visilang
    monkeypatch.setattr(tva_visilang,'aggregate',forbidden)
    result=validate(tmp_path,registry,request,envelope(source('y')))
    assert result['status']=='CANDIDATE_VALIDATED'
    assert result['compilation']['plan']['edges'][0]['source']==2
    assert_not_executed(result)


def test_host_selected_subset_cannot_be_widened_to_other_registered_symbol(tmp_path):
    registry,_,_=fixture(tmp_path)
    request=proposal.ProposalRequest('Use x.',(frontend.Declaration('x'),))
    result=validate(tmp_path,registry,request,envelope(source('y')))
    assert result['status']=='REJECTED' and result['compilation'] is None
    assert_not_executed(result)


@pytest.mark.parametrize('field,value',[('registry',{}),('bindings',[]),('source_root','/'),
    ('execute',True),('eligible',True),('expected_plan',{}),('schema','other'),('decision','execute')])
def test_proposal_envelope_cannot_smuggle_authority(tmp_path,field,value):
    registry,request,_=fixture(tmp_path)
    payload=json.loads(envelope());payload[field]=value
    result=validate(tmp_path,registry,request,dumps(payload))
    assert result['status']=='REJECTED' and result['compilation'] is None


def test_duplicate_fields_and_source_value_injection_fail(tmp_path):
    registry,request,_=fixture(tmp_path)
    raw=envelope();duplicate='{"decision":"abstain",'+raw[1:]
    assert validate(tmp_path,registry,request,duplicate)['status']=='REJECTED'
    document=json.loads(source());document['edges'][0]['value']=99
    assert validate(tmp_path,registry,request,envelope(dumps(document)))['status']=='REJECTED'


@pytest.mark.parametrize('candidate',[source('unknown'),source(context='other'),source(revision='other'),
                                      source(destination=8),source(count=0),source(count=3)])
def test_invalid_context_symbol_empty_and_edge_budget_fail(tmp_path,candidate):
    registry,request,_=fixture(tmp_path)
    request=replace(request,max_edges=2)
    result=validate(tmp_path,registry,request,envelope(candidate))
    assert result['status']=='REJECTED' and result['compilation'] is None


def test_ambiguity_and_eligibility_cannot_be_promoted_by_proposal(tmp_path):
    registry,request,_=fixture(tmp_path,ambiguous=True)
    assert validate(tmp_path,registry,request,envelope())['status']=='REJECTED'
    registry,request,_=fixture(tmp_path,eligible=False)
    assert validate(tmp_path,registry,request,envelope())['status']=='REJECTED'
    result=validate(tmp_path,registry,request,envelope(source(eligible=False,polarity=0)))
    assert result['status']=='CANDIDATE_VALIDATED'
    (tmp_path/'SECRET_X.json').unlink()
    assert validate(tmp_path,registry,request,envelope(source(eligible=False,polarity=0)))['status']=='OPERATIONAL_FAILURE'


def test_source_drift_is_operational_failure_with_no_candidate_compilation(tmp_path):
    registry,request,_=fixture(tmp_path)
    (tmp_path/'SECRET_X.json').write_text('changed')
    result=validate(tmp_path,registry,request,envelope())
    assert result['status']=='OPERATIONAL_FAILURE' and result['compilation'] is None
    assert_not_executed(result)


def test_abstention_has_no_source_verification_or_execution(tmp_path,monkeypatch):
    registry,request,_=fixture(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('abstention read sources')
    monkeypatch.setattr(registry_api,'verify_sources',forbidden)
    result=validate(tmp_path,registry,request,envelope('',decision='abstain',explanation='Meaning is ambiguous.'))
    assert result['status']=='ABSTAINED' and result['compilation'] is None
    assert_not_executed(result)
    assert validate(tmp_path,registry,request,envelope(source(),decision='abstain'))['status']=='REJECTED'
    assert validate(tmp_path,registry,request,envelope('',decision='abstain',explanation=''))['status']=='REJECTED'


def test_inert_request_and_budget_roundtrip_reject_hidden_authority():
    request=proposal.ProposalRequest('Use x.',(frontend.Declaration('x'),))
    assert proposal.ProposalRequest.from_json(request.to_json()).to_json()==request.to_json()
    budget=bridge.ProposalBudget()
    assert bridge.ProposalBudget.from_json(budget.to_json()).to_json()==budget.to_json()
    for original,loader in ((json.loads(request.to_json()),proposal.ProposalRequest.from_json),
                            (json.loads(budget.to_json()),bridge.ProposalBudget.from_json)):
        for key in ('registry','engine','api_key','expected_plan'):
            altered={**original,key:'not-allowed'}
            with pytest.raises(ValueError):loader(dumps(altered))


@pytest.mark.parametrize('kwargs',[{'max_attempts':2},{'max_attempts':True},{'timeout_ms':0},
    {'timeout_ms':1.0},{'max_input_bytes':262145},{'max_output_bytes':0},{'max_tokens':8193}])
def test_budget_bounds_and_strict_integer_types(kwargs):
    with pytest.raises(ValueError):bridge.ProposalBudget(**kwargs)


@requires_dspy
def test_actual_dspy_prompt_is_minimized_and_attempt_is_observable(tmp_path):
    registry,request,document=fixture(tmp_path)
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='CANDIDATE_VALIDATED',result
    assert engine.calls==len(result['trace']['attempts'])==1
    sent='\n'.join(message.text for message in engine.requests[0].messages)
    for secret in ('7831749381726331','SECRET_X.json','SECRET_Y.json','hidden-id-x','hidden-id-y',str(tmp_path)):
        assert secret not in sent
    for entry in document['sources']:assert entry['sha256'] not in sent
    assert registry.sha256 not in sent
    attempt=result['trace']['attempts'][0]
    assert attempt['request_bytes']>0 and len(attempt['request_sha256'])==64
    assert attempt['response_bytes']>0 and len(attempt['response_sha256'])==64
    assert attempt['input_tokens'] is None and attempt['output_tokens'] is None
    assert type(attempt['elapsed_ms']) is int and attempt['elapsed_ms']>=0
    assert_not_executed(result)


@requires_dspy
@pytest.mark.parametrize('raw_reply',['not structured output','[[ ## proposal_json ## ]]\nnot JSON\n[[ ## completed ## ]]'])
def test_bad_dspy_or_json_output_has_one_attempt_without_repair(tmp_path,raw_reply):
    registry,request,_=fixture(tmp_path)
    engine=CountedFixture(envelope(),raw_reply=raw_reply)
    result=propose(tmp_path,registry,request,engine)
    assert result['status'] in ('REJECTED','OPERATIONAL_FAILURE')
    assert engine.calls==len(result['trace']['attempts'])==1
    assert result['compilation'] is None


@requires_dspy
def test_raw_output_budget_is_checked_before_dspy_parser(tmp_path,monkeypatch):
    import dspy
    registry,request,_=fixture(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('oversized output reached DSPy parse')
    monkeypatch.setattr(dspy.ChatAdapter,'parse',forbidden)
    engine=CountedFixture(envelope(),raw_reply='x'*5000)
    result=propose(tmp_path,registry,request,engine,budget=bridge.ProposalBudget(max_output_bytes=100))
    assert result['status']=='OPERATIONAL_FAILURE'
    assert result['diagnostic']['code']=='OUTPUT_BUDGET'
    assert engine.calls==len(result['trace']['attempts'])==1


@requires_dspy
@pytest.mark.parametrize('budget',[bridge.ProposalBudget(max_attempts=0),bridge.ProposalBudget(max_input_bytes=1)])
def test_pre_call_budgets_record_zero_actual_attempts(tmp_path,budget):
    registry,request,_=fixture(tmp_path)
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine,budget=budget)
    assert result['status']=='OPERATIONAL_FAILURE' and engine.calls==0
    assert result['trace']['attempts']==[]


@requires_dspy
def test_cancellation_before_and_after_engine_return_keeps_actual_attempt_count(tmp_path):
    registry,request,_=fixture(tmp_path)
    cancelled=threading.Event();cancelled.set()
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine,cancellation=cancelled)
    assert result['diagnostic']['code']=='CANCELLED'
    assert engine.calls==0 and result['trace']['attempts']==[]
    cancelled.clear();engine=CountedFixture(envelope(),action=cancelled.set)
    result=propose(tmp_path,registry,request,engine,cancellation=cancelled)
    assert result['diagnostic']['code']=='CANCELLED'
    assert engine.calls==len(result['trace']['attempts'])==1
    assert result['compilation'] is None


@requires_dspy
def test_late_sync_return_is_failure_without_thread_or_retry(tmp_path):
    # Warm real DSPy once so the timeout applies to the scripted late return.
    registry,request,_=fixture(tmp_path)
    assert propose(tmp_path,registry,request,CountedFixture(envelope()))['status']=='CANDIDATE_VALIDATED'
    engine=CountedFixture(envelope(),action=lambda:time.sleep(.15))
    result=propose(tmp_path,registry,request,engine,budget=bridge.ProposalBudget(timeout_ms=100))
    assert result['diagnostic']['code']=='TIMEOUT'
    assert engine.calls==len(result['trace']['attempts'])==1
    assert result['compilation'] is None


@requires_dspy
def test_engine_failure_has_one_attempt_and_no_exception_text_leak(tmp_path):
    registry,request,_=fixture(tmp_path)
    def fail():raise RuntimeError('SECRET_ENGINE_FAILURE_DETAIL')
    engine=CountedFixture(envelope(),action=fail)
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='OPERATIONAL_FAILURE'
    assert engine.calls==len(result['trace']['attempts'])==1
    assert 'SECRET_ENGINE_FAILURE_DETAIL' not in dumps(result)


@requires_dspy
def test_request_registry_and_budget_are_snapshotted_before_fixture_callback(tmp_path):
    registry,request,document=fixture(tmp_path)
    request=replace(request,allowed_symbols=(frontend.Declaration('x'),),max_edges=1)
    budget=bridge.ProposalBudget(max_output_bytes=16384)
    original_request=request.to_json();original_registry=registry.sha256
    altered=json.loads(registry.raw);altered['context']['symbols'][0]['sources']=[2]
    def mutate():
        object.__setattr__(request.allowed_symbols[0],'base','y')
        object.__setattr__(request,'max_edges',256)
        raw=dumps(altered);object.__setattr__(registry,'raw',raw);object.__setattr__(registry,'sha256',digest(raw.encode()))
        object.__setattr__(budget,'max_output_bytes',1)
    engine=CountedFixture(envelope(),action=mutate)
    result=propose(tmp_path,registry,request,engine,budget=budget)
    assert result['status']=='CANDIDATE_VALIDATED',result
    assert result['request_sha256']==digest(original_request.encode())
    assert result['registry_sha256']==original_registry
    assert result['compilation']['plan']['edges'][0]['source']==1


@requires_dspy
def test_source_mutation_during_callback_is_detected_under_original_pin(tmp_path):
    registry,request,_=fixture(tmp_path)
    engine=CountedFixture(envelope(),action=lambda:(tmp_path/'SECRET_X.json').write_text('changed'))
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='OPERATIONAL_FAILURE' and result['compilation'] is None
    assert engine.calls==len(result['trace']['attempts'])==1


@requires_dspy
def test_concurrent_calls_do_not_share_candidate_settings_or_results(tmp_path):
    registry,request,_=fixture(tmp_path)
    def run(index):
        symbol='x' if index%2==0 else 'y'
        engine=CountedFixture(envelope(source(symbol)))
        engine.fixture_id='parallel-'+str(index)
        result=propose(tmp_path,registry,request,engine)
        return index,result,engine.calls
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs=list(pool.map(run,range(4)))
    for index,result,calls in outputs:
        assert result['status']=='CANDIDATE_VALIDATED',result
        assert result['compilation']['plan']['edges'][0]['source']==1+index%2
        assert calls==len(result['trace']['attempts'])==1


def test_imports_and_inert_declarations_do_not_load_optional_runtimes():
    code='''
import sys
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl.dspy_visilang_proposal import ProposalBudget,FixtureProposalEngine
from relativity_kernel_dsl.visilang_frontend import Declaration
r=ProposalRequest('Use x.',(Declaration('x'),))
ProposalRequest.from_json(r.to_json())
b=ProposalBudget();ProposalBudget.from_json(b.to_json())
FixtureProposalEngine('{}')
assert not any(x in sys.modules for x in ('dspy','numpy','cryptography','pygame','sdl3'))
'''
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(Path(__file__).parents[1]/'src')}
    result=subprocess.run([sys.executable,'-B','-c',code],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_pinned_but_malformed_scalar_is_operational_failure(tmp_path):
    registry,request,document=fixture(tmp_path)
    record=json.loads((tmp_path/'SECRET_X.json').read_text())
    record['value']=True
    raw=dumps(record);(tmp_path/'SECRET_X.json').write_text(raw)
    document['sources'][0]['sha256']=digest(raw.encode())
    raw_registry=dumps(document)
    registry=registry_api.load_registry(raw_registry,expected_sha256=digest(raw_registry.encode()))
    result=validate(tmp_path,registry,request,envelope())
    assert result['status']=='OPERATIONAL_FAILURE' and result['compilation'] is None


@requires_dspy
def test_dspy_inherited_callbacks_disabled_without_mutating_caller_settings(tmp_path):
    import dspy
    from dspy.utils.callback import BaseCallback
    registry,request,_=fixture(tmp_path)
    class Observer(BaseCallback):
        calls=0
        def on_lm_start(self,*args,**kwargs):self.calls+=1
    observer=Observer()
    with dspy.context(callbacks=[observer],disable_history=False):
        result=propose(tmp_path,registry,request,CountedFixture(envelope()))
        assert result['status']=='CANDIDATE_VALIDATED',result
        assert observer.calls==0
        assert dspy.settings.callbacks==[observer]
        assert dspy.settings.disable_history is False


@requires_dspy
def test_credentials_are_not_added_to_formatted_request_or_result(tmp_path,monkeypatch):
    registry,request,_=fixture(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY','LOCAL_SECRET_OPENAI_SENTINEL')
    monkeypatch.setenv('ANTHROPIC_API_KEY','LOCAL_SECRET_ANTHROPIC_SENTINEL')
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='CANDIDATE_VALIDATED'
    observed='\n'.join(message.text for message in engine.requests[0].messages)+dumps(result)
    assert 'LOCAL_SECRET_OPENAI_SENTINEL' not in observed
    assert 'LOCAL_SECRET_ANTHROPIC_SENTINEL' not in observed


@requires_dspy
def test_formatted_prompt_budget_includes_dspy_overhead_before_actual_attempt(tmp_path):
    registry,request,_=fixture(tmp_path)
    observed=propose(tmp_path,registry,request,CountedFixture(envelope()))
    application=observed['trace']['application_input_bytes']
    formatted=observed['trace']['attempts'][0]['request_bytes']
    assert formatted>application
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine,budget=bridge.ProposalBudget(max_input_bytes=application))
    assert result['status']=='OPERATIONAL_FAILURE' and result['diagnostic']['code']=='INPUT_BUDGET'
    assert engine.calls==0 and result['trace']['attempts']==[]


@requires_dspy
def test_unexpected_second_boundary_call_cannot_reach_fixture(tmp_path,monkeypatch):
    import dspy
    registry,request,_=fixture(tmp_path)
    real_lm=dspy.LM
    def doubled(*args,**kwargs):
        counted=kwargs['engine']
        class DoubleCall:
            def complete(self,wire):
                counted.complete(wire)
                return counted.complete(wire)
        kwargs['engine']=DoubleCall()
        return real_lm(*args,**kwargs)
    monkeypatch.setattr(dspy,'LM',doubled)
    engine=CountedFixture(envelope())
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='OPERATIONAL_FAILURE' and result['diagnostic']['code']=='CALL_BUDGET'
    assert engine.calls==len(result['trace']['attempts'])==1


@requires_dspy
def test_relative_source_root_is_pinned_before_fixture_changes_cwd(tmp_path,monkeypatch):
    root=tmp_path/'source-root';root.mkdir()
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir()
    registry,request,_=fixture(root)
    monkeypatch.chdir(tmp_path)
    engine=CountedFixture(envelope(),action=lambda:os.chdir(elsewhere))
    result=propose('source-root',registry,request,engine)
    assert result['status']=='CANDIDATE_VALIDATED',result
    assert result['compilation']['plan']['edges'][0]['value']==7831749381726331


@requires_dspy
@pytest.mark.parametrize('kind',['stateful','unlabelled','async'])
def test_ineligible_engine_kinds_never_execute(tmp_path,kind):
    registry,request,_=fixture(tmp_path)
    class Invalid:
        fixture_id='invalid-kind'
        stateful=False
        def complete(self,wire):raise AssertionError('invalid engine was invoked')
    engine=Invalid()
    if kind=='stateful':engine.stateful=True
    if kind=='unlabelled':engine.fixture_id=None
    if kind=='async':
        async def async_complete(wire):raise AssertionError('async engine invoked')
        engine.complete=async_complete
    result=propose(tmp_path,registry,request,engine)
    assert result['status']=='OPERATIONAL_FAILURE'
    assert result['diagnostic']['code']=='INVALID_ENGINE'
    assert result['trace']['attempts']==[]
