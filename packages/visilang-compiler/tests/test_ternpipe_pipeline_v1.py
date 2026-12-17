import base64
import json
import pytest
from relativity_kernel_dsl import ternpipe_v1 as T, ternpipe_pipeline_v1 as D, visilang_pipeline_run_v1 as R
from relativity_kernel_dsl.record_fields_v1 import canonical_json_v1
from test_visilang_pipeline_run_v1 import fixture


def pair():
    raw, args = fixture()
    a = R.draft_run_request_v1(raw, **args)
    b = R.draft_run_request_v1(raw, **{**args, 'request_id': 'different-request-id'})
    scope = dict(session='dsl', task='pair', turn='1', revision='r1')
    return (a, b), scope, D.make_plan((a, b), scope)


def test_original_inner_bytes_replay_and_thread_parity():
    requests, scope, plan = pair()
    result = D.execute(plan, requests, expected_plan=T.sha(plan), scope=scope)
    doc = T.decode(result.document)
    assert doc['join']['status'] == 'AGREEMENT'
    for request, rail in zip(requests, doc['rails']):
        pin = R.request_sha256_v1(request)
        direct = R.execute_run_request_v1(request, R.check_run_request_v1(request, expected_request_sha256=pin),
                                          expected_request_sha256=pin)
        for key, data in [('snapshot', direct.output_snapshot), ('receipt', direct.receipt), ('replay', direct.replay)]:
            assert base64.b64decode(rail['payload'][key]) == data
    assert D.replay(result.document, expected_replay=T.sha(result.document), expected_plan=T.sha(plan), scope=scope).document == result.document
    assert D.execute(plan, requests, expected_plan=T.sha(plan), scope=scope, mode='threads').document == result.document


def test_second_invalid_request_zero_dispatch(monkeypatch):
    requests, scope, _ = pair()
    bad = json.loads(requests[1].document); bad['pins']['intent_sha256'] = '0'*64
    requests = (requests[0], R.PipelineRunRequestV1(canonical_json_v1(bad)))
    plan = D.make_plan(requests, scope)
    monkeypatch.setattr(R, 'execute_run_request_v1', lambda *a, **k: pytest.fail('early dispatch'))
    with pytest.raises(ValueError): D.execute(plan, requests, expected_plan=T.sha(plan), scope=scope)


@pytest.mark.parametrize('mutation', ['receipt', 'snapshot', 'replay', 'join', 'missing', 'scope'])
def test_outer_rehashed_tampering(mutation):
    requests, scope, plan = pair()
    data = D.execute(plan, requests, expected_plan=T.sha(plan), scope=scope).document
    doc = T.decode(data)
    if mutation in ('receipt', 'snapshot', 'replay'): doc['rails'][0]['payload'][mutation] = base64.b64encode(b'{}').decode()
    elif mutation == 'join': doc['join']['source_authority'] = 'GRANTED'
    elif mutation == 'missing': doc['rails'].pop()
    elif mutation == 'scope': doc['plan']['scope']['revision'] = 'r2'
    data = T.encode(doc)
    with pytest.raises(ValueError):
        D.replay(data, expected_replay=T.sha(data), expected_plan=T.sha(plan), scope=scope)
