from relativity_kernel_dsl.dspy_visilang_live import LiveSession, propose

def test_live_trial_seams():
    assert callable(propose)
    assert LiveSession('test-key-not-a-secret').summary()['actual_http_attempts'] == 0

import json
import socket
import pytest
from relativity_kernel_dsl import dspy_visilang_live as live
from relativity_kernel_dsl import source_registry as sources, visilang_frontend as frontend
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl._workbench_io import WorkbenchError, dumps, digest

KEY = 'test-key-only-not-a-credential'

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP','true')
    def deny(*args,**kwargs): raise AssertionError('network forbidden')
    monkeypatch.setattr(socket.socket,'connect',deny)
    monkeypatch.setattr(socket,'getaddrinfo',deny)


def host(root):
    scalar=dumps({'schema':'visilang.scalar-source.v1','source_id':'host:private-source','revision':'r1','value':-(2**63)}).encode()
    (root/'secret-scalar.json').write_bytes(scalar)
    symbol=frontend.Declaration('north','3')
    raw=dumps({'schema':'visilang.registry.v1','registry_id':'trial','revision':'r1',
              'context':{'schema':frontend.CONTEXT_SCHEMA,'id':'trial','revision':'r1','destination':9,
                         'symbols':[{'declaration':symbol.to_dict(),'sources':[8]}]},
              'sources':[{'source':8,'source_id':'host:private-source','revision':'r1',
                          'path':'secret-scalar.json','sha256':digest(scalar),'eligible':True}]}).encode()
    registry=sources.load_registry(raw,expected_sha256=digest(raw))
    request=ProposalRequest('Use north₃ twice with opposed polarity, edge IDs 0 and 1.',(symbol,),max_edges=2)
    source=frontend.SourceProgram(9,'trial','r1',(frontend.SourceEdge(0,'north₃',True,-1),frontend.SourceEdge(1,'north_{3}',True,-1))).to_json()
    envelope=dumps({'schema':'visilang.proposal.v1','decision':'propose','source':source,'explanation':'candidate'})
    return request,registry,envelope


def provider_body(envelope):
    return dumps({'model':live.MODEL,'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':
                 '[[ ## proposal_json ## ]]\n'+envelope+'\n[[ ## completed ## ]]'}}],
                 'usage':{'prompt_tokens':1000,'completion_tokens':300,'total_tokens':1300}}).encode()


def mock_http(monkeypatch, handler):
    import httpx
    constructors=[]
    actual_client=httpx.Client
    def transport(**kwargs):
        assert kwargs['retries']==0
        return httpx.MockTransport(handler)
    def client(**kwargs):
        constructors.append(kwargs)
        assert kwargs['trust_env'] is False and kwargs['follow_redirects'] is False
        assert kwargs['timeout'].connect <= 45 and kwargs['timeout'].read <= 45
        return actual_client(**kwargs)
    monkeypatch.setattr(httpx,'HTTPTransport',transport)
    monkeypatch.setattr(httpx,'Client',client)
    return constructors


def test_real_dspy_and_http_serialization_journal_before_send(tmp_path,monkeypatch):
    import httpx
    request,registry,envelope=host(tmp_path)
    events=[];payloads=[]
    def handler(wire):
        events.append('http');payloads.append(wire.content)
        assert events==['journal','http']
        assert str(wire.url)==live.ENDPOINT and wire.method=='POST'
        assert wire.headers['authorization']=='Bearer '+KEY
        return httpx.Response(200,stream=httpx.ByteStream(provider_body(envelope)))
    mock_http(monkeypatch,handler)
    monkeypatch.setenv('HTTPS_PROXY','https://untrusted.invalid')
    def journal(record):
        events.append('journal')
        assert record['index']==1 and record['outcome']=='HTTP_OUTCOME_UNKNOWN'
        assert KEY not in dumps(record)
        record['index']=999
    session=LiveSession(KEY,before_attempt=journal)
    result=propose(request,registry=registry,source_root=tmp_path,session=session)
    assert result['status']=='CANDIDATE_VALIDATED', result
    assert result['execution']=='NOT_RUN' and result['intent']=='NOT_ESTABLISHED'
    assert [x['value'] for x in result['compilation']['plan']['edges']]==[-(2**63),-(2**63)]
    body=json.loads(payloads[0]);assert body['model']==live.MODEL
    assert body['n']==1 and body['max_completion_tokens']==1536 and body['store'] is False
    assert 'tools' not in body and 'source_id' not in payloads[0].decode()
    assert KEY.encode() not in payloads[0] and b'secret-scalar' not in payloads[0] and str(-(2**63)).encode() not in payloads[0]
    summary=session.summary()
    assert summary['actual_http_attempts']==1 and summary['reserved_nanodollars']==20000000
    assert summary['estimated_cost_nanodollars']==880000
    assert summary['attempts'][0]['index']==1
    summary['attempts'][0]['index']=200
    assert session.summary()['attempts'][0]['index']==1


@pytest.mark.parametrize('status',[301,302,307,401,429,500,503])
def test_provider_errors_and_redirects_never_retried_or_logged(tmp_path,monkeypatch,status):
    import httpx
    request,registry,_=host(tmp_path);calls=[]
    def handler(wire):
        calls.append(wire)
        return httpx.Response(status,headers={'Location':'https://untrusted.invalid'},stream=httpx.ByteStream(KEY.encode()))
    mock_http(monkeypatch,handler)
    session=LiveSession(KEY)
    result=propose(request,registry=registry,source_root=tmp_path,session=session)
    assert result['diagnostic']['code']=='PROVIDER_HTTP'
    assert result['diagnostic']['details']['status']==status
    assert session.summary()['estimated_cost_nanodollars'] is None
    again=propose(request,registry=registry,source_root=tmp_path,session=session)
    assert again['diagnostic']['code']=='SESSION_HALTED' and len(calls)==1
    assert KEY not in dumps(result) and KEY not in dumps(session.summary())


def test_response_stream_is_bounded_before_json_or_dspy_parse(tmp_path,monkeypatch):
    import httpx
    request,registry,_=host(tmp_path)
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'x'*32768
            yield b'y'*32768
            yield b'z'
            raise AssertionError('must stop reading oversized response')
    mock_http(monkeypatch,lambda req:httpx.Response(200,stream=Stream()))
    session=LiveSession(KEY)
    result=propose(request,registry=registry,source_root=tmp_path,session=session)
    assert result['diagnostic']['code']=='OUTPUT_BUDGET'
    assert session.summary()['actual_http_attempts']==1


def test_journal_failure_prevents_http_without_releasing_reservation(tmp_path,monkeypatch):
    request,registry,_=host(tmp_path)
    def post(*args):raise AssertionError('must not send')
    def journal(*args):raise OSError('contains '+KEY)
    monkeypatch.setattr(live,'_post',post)
    session=LiveSession(KEY,before_attempt=journal)
    result=propose(request,registry=registry,source_root=tmp_path,session=session)
    assert result['diagnostic']['code']=='JOURNAL_FAILURE'
    assert session.summary()['actual_http_attempts']==0
    assert session.summary()['reserved_nanodollars']==20000000
    assert KEY not in dumps(result)


def test_local_transport_construction_is_inert(monkeypatch):
    def post(*args):raise AssertionError('constructor may not send')
    monkeypatch.setattr(live,'_post',post)
    assert LiveSession(KEY).summary()['attempts']==[]


@pytest.mark.parametrize('kwargs',[{'max_calls':0},{'max_calls':True},{'max_calls':9},
                                    {'max_spend_nanodollars':19999999},{'max_spend_nanodollars':250000001}])
def test_invalid_limits_fail_before_network(kwargs):
    with pytest.raises(WorkbenchError):LiveSession(KEY,**kwargs)
