from relativity_kernel_dsl.visilang_proposal import ProposalRequest, validate_proposal
from relativity_kernel_dsl.dspy_visilang_proposal import ProposalBudget, FixtureProposalEngine, propose


def test_proposal_stage_seams_exist():
    assert callable(validate_proposal) and callable(propose)
    assert ProposalBudget().max_attempts == 1

from dataclasses import replace
import importlib.util
import json
import socket

import pytest

from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import source_registry as sources
from relativity_kernel_dsl import dspy_visilang_proposal as bridge
from relativity_kernel_dsl._workbench_io import digest, dumps

requires_dspy = pytest.mark.skipif(importlib.util.find_spec('dspy') is None, reason='optional DSPy absent')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP','true')
    def blocked(*args,**kwargs):raise AssertionError('network forbidden in deterministic proposal checks')
    monkeypatch.setattr(socket.socket,'connect',blocked)
    monkeypatch.setattr(socket,'getaddrinfo',blocked)


def fixture(root):
    value=-(2**63)
    record=dumps({'schema':'visilang.scalar-source.v1','source_id':'fixture:scalar','revision':'r1','value':value}).encode()
    (root/'record.json').write_bytes(record)
    registry_doc={'schema':'visilang.registry.v1','registry_id':'fixture','revision':'r1',
      'context':{'schema':frontend.CONTEXT_SCHEMA,'id':'ctx','revision':'r1','destination':7,
                 'symbols':[{'declaration':frontend.Declaration('agent','2').to_dict(),'sources':[1]}]},
      'sources':[{'source':1,'source_id':'fixture:scalar','revision':'r1','path':'record.json',
                  'sha256':digest(record),'eligible':True}]}
    raw=dumps(registry_doc)
    registry=sources.load_registry(raw,expected_sha256=digest(raw.encode()))
    request=ProposalRequest('Oppose the scalar once.',(frontend.Declaration('agent','2'),),max_edges=1)
    source=frontend.SourceProgram(7,'ctx','r1',(frontend.SourceEdge(5,'agent₂',True,-1),)).to_json()
    payload=dumps({'schema':'visilang.proposal.v1','decision':'propose','source':source,'explanation':'Scripted fixture only.'})
    return registry,request,source,payload


def test_pure_validation_keeps_exact_signed64_scalar_without_evaluation(tmp_path):
    registry,request,source,payload=fixture(tmp_path)
    result=validate_proposal(payload,request,registry=registry,source_root=tmp_path)
    assert result['status']=='CANDIDATE_VALIDATED'
    assert result['compilation']['plan']['edges'][0]['value']==-(2**63)
    assert result['compilation']['plan']['edges'][0]['polarity']==-1
    assert result['candidate_source']==source
    assert result['compilation']['execution']=='NOT_RUN'
    assert result['request_sha256']==digest(request.to_json().encode())
    assert result['registry_sha256']==registry.sha256


def test_safe_unicode_aliases_validate_to_the_same_exact_plan(tmp_path):
    registry,request,source,payload=fixture(tmp_path)
    one=validate_proposal(payload,request,registry=registry,source_root=tmp_path)
    doc=json.loads(payload);doc['source']=source.replace('agent₂','agent_{2}')
    two=validate_proposal(dumps(doc),request,registry=registry,source_root=tmp_path)
    assert one['compilation']['plan']==two['compilation']['plan']
    assert one['compilation']['frontend_receipt']['source_sha256']!=two['compilation']['frontend_receipt']['source_sha256']
    assert one['compilation']['frontend_receipt']['ast_sha256']==two['compilation']['frontend_receipt']['ast_sha256']


@pytest.mark.parametrize('change',[{'explanation':'x'*2049},{'source':None},{'explanation':True},
    {'decision':True},{'schema':'visilang.tva-source.v1'},{'source':' '*65537}])
def test_envelope_limits_and_types_reject_without_partial_plan(tmp_path,change):
    registry,request,_,payload=fixture(tmp_path)
    result=validate_proposal(dumps({**json.loads(payload),**change}),request,registry=registry,source_root=tmp_path)
    assert result['status']=='REJECTED' and result['compilation'] is None
    assert result['execution']=='NOT_RUN'


@pytest.mark.parametrize('kwargs',[{'task':''},{'task':'x'*8193},{'task':True},{'max_edges':0},
    {'max_edges':257},{'max_edges':True},{'allow_empty':1},{'allowed_symbols':[]},
    {'allowed_symbols':(frontend.Declaration('x'),frontend.Declaration('x'))}])
def test_host_request_rejects_ambiguous_types_and_limits(kwargs):
    values={'task':'fixture','allowed_symbols':(frontend.Declaration('x'),)}
    with pytest.raises(ValueError):ProposalRequest(**{**values,**kwargs})


def test_explicit_empty_policy_is_separate_from_abstention(tmp_path):
    registry,request,_,payload=fixture(tmp_path)
    source=frontend.SourceProgram(7,'ctx','r1',()).to_json()
    doc={**json.loads(payload),'source':source}
    rejected=validate_proposal(dumps(doc),request,registry=registry,source_root=tmp_path)
    accepted=validate_proposal(dumps(doc),replace(request,allow_empty=True),registry=registry,source_root=tmp_path)
    assert rejected['status']=='REJECTED'
    assert accepted['status']=='CANDIDATE_VALIDATED' and accepted['compilation']['plan']['edges']==[]


@requires_dspy
def test_formatted_prompt_budget_includes_system_and_prevents_actual_call(tmp_path):
    registry,request,_,payload=fixture(tmp_path)
    first=propose(request,registry=registry,source_root=tmp_path,engine=FixtureProposalEngine(payload))
    actual=first['trace']['attempts'][0]['request_bytes']
    application=first['trace']['application_input_bytes']
    assert actual>application
    engine=FixtureProposalEngine(payload)
    result=propose(request,registry=registry,source_root=tmp_path,engine=engine,
                   budget=ProposalBudget(max_input_bytes=application+1))
    assert result['diagnostic']['code']=='INPUT_BUDGET',result
    assert engine.calls==0 and result['trace']['attempts']==[]


@requires_dspy
def test_model_token_setting_and_cache_controls_reach_fixture(tmp_path):
    registry,request,_,payload=fixture(tmp_path)
    class Capture(FixtureProposalEngine):
        def complete(self,wire):
            self.wire=wire
            return super().complete(wire)
    engine=Capture(payload)
    result=propose(request,registry=registry,source_root=tmp_path,engine=engine,budget=ProposalBudget(max_tokens=123))
    assert result['status']=='CANDIDATE_VALIDATED'
    assert engine.wire.config.max_tokens==123
    assert engine.wire.tools==()
    assert result['trace']['settings']['num_retries']==0
    assert result['trace']['settings']['response_cache'] is False
    assert engine.calls==1


@requires_dspy
def test_truncated_response_is_not_admitted_or_repaired(tmp_path):
    registry,request,_,payload=fixture(tmp_path)
    class Truncated(FixtureProposalEngine):
        def complete(self,wire):return replace(super().complete(wire),finish_reason='length')
    engine=Truncated(payload)
    result=propose(request,registry=registry,source_root=tmp_path,engine=engine)
    assert result['status']=='OPERATIONAL_FAILURE'
    assert result['diagnostic']['code']=='INCOMPLETE_RESPONSE'
    assert engine.calls==1 and result['compilation'] is None


def test_no_implicit_live_provider_or_async_engine(tmp_path):
    registry,request,_,payload=fixture(tmp_path)
    class Async:
        fixture_id='async-fixture';stateful=False
        async def complete(self,wire):raise AssertionError('must not run')
    class Stateful:
        fixture_id='stateful';stateful=True
        def complete(self,wire):raise AssertionError('must not run')
    for engine in (None,Async(),Stateful()):
        result=propose(request,registry=registry,source_root=tmp_path,engine=engine)
        assert result['diagnostic']['code']=='INVALID_ENGINE'
        assert result['trace']['attempts']==[]


@pytest.mark.parametrize('version',[None,'0.0.0'])
def test_optional_dependency_absence_or_drift_is_explicit(tmp_path,monkeypatch,version):
    registry,request,_,payload=fixture(tmp_path)
    def metadata(name):
        if version is None:raise bridge.importlib.metadata.PackageNotFoundError(name)
        return version
    monkeypatch.setattr(bridge.importlib.metadata,'version',metadata)
    engine=FixtureProposalEngine(payload)
    result=propose(request,registry=registry,source_root=tmp_path,engine=engine)
    assert result['diagnostic']['code']==('DSPY_UNAVAILABLE' if version is None else 'DSPY_VERSION')
    assert engine.calls==0 and result['trace']['attempts']==[]
