import hashlib
import json
from pathlib import Path
import pytest
from test_visilang_pipeline_run_v1 import fixture
from relativity_kernel_dsl import visilang_pipeline_run_v1 as R
from relativity_kernel_dsl.visilang_pipeline_run_cli import main
from relativity_kernel_dsl.operation_contract_v1 import catalog_bytes_v1


def setup_files(tmp_path):
    raw,args=fixture()
    for name,data in {'source.json':raw,'intent.json':args['intent'].document,'bindings.json':args['bindings'].document,
                      'catalog.json':catalog_bytes_v1(args['catalog'])}.items():
        (tmp_path/name).write_bytes(data)
    command=['draft',str(tmp_path/'source.json'),'--intent',str(tmp_path/'intent.json'),
        '--intent-sha256',args['expected_intent_sha256'],'--bindings',str(tmp_path/'bindings.json'),
        '--bindings-sha256',args['expected_bindings_sha256'],'--catalog',str(tmp_path/'catalog.json'),
        '--catalog-sha256',args['expected_catalog_sha256'],'--request-id','cli/run','--max-steps','14',
        '--output',str(tmp_path/'draft')]
    return command


def test_complete_cli_chain_preserves_receipts_and_manifests(tmp_path,capsys):
    assert main(setup_files(tmp_path))==0
    draft=json.loads(capsys.readouterr().out)
    assert draft['status']=='DRAFT' and draft['execution']=='NOT_RUN'
    request=tmp_path/'draft/request.json';pin=draft['request_sha256']
    common=[str(request),'--request-sha256',pin]
    assert main(['check',*common,'--output',str(tmp_path/'checked')])==0
    assert json.loads(capsys.readouterr().out)['execution']=='NOT_RUN'
    execute=['execute',*common,'--plan',str(tmp_path/'checked/checked-run.json'),'--output',str(tmp_path/'run')]
    assert main(execute)==0
    result=json.loads(capsys.readouterr().out)
    assert result['execution']=='EXECUTED' and result['source_authority']=='NOT_GRANTED'
    assert main(['replay',str(tmp_path/'run/replay.json'),'--request-sha256',pin,
                 '--replay-sha256',result['replay_sha256'],'--output',str(tmp_path/'replayed')])==0
    assert json.loads(capsys.readouterr().out)['status']=='PASS'
    for name in ('receipt.json','replay.json','pipeline-receipt.json','pipeline-replay.json','output.json'):
        assert (tmp_path/'run'/name).read_bytes()==(tmp_path/'replayed'/name).read_bytes()
    for folder in ('draft','checked','run','replayed'):
        root=tmp_path/folder;manifest=json.loads((root/'manifest.json').read_text())
        assert set(manifest)=={p.name for p in root.iterdir()}-{'manifest.json'}
        assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items())
    with pytest.raises(SystemExit) as exc:main(execute)
    assert exc.value.code==2


@pytest.mark.parametrize('case',['pin','plan','oversize'])
def test_cli_preflight_rejection_has_no_success_artifacts(tmp_path,capsys,monkeypatch,case):
    main(setup_files(tmp_path));pin=json.loads(capsys.readouterr().out)['request_sha256']
    request=tmp_path/'draft/request.json'
    checked=R.check_run_request_v1(R.load_run_request_v1(request.read_bytes()),expected_request_sha256=pin)
    (tmp_path/'plan.json').write_bytes(checked.document)
    if case=='pin':pin='0'*64
    elif case=='plan':(tmp_path/'plan.json').write_bytes(b'{}\n')
    else:request.write_bytes(b' '*(R.MAX_REQUEST_BYTES+1))
    from relativity_kernel_dsl import pipeline_contract_v1 as P
    monkeypatch.setattr(P,'execute_pipeline_v1',lambda *a,**kw:pytest.fail('unexpected dispatch'))
    with pytest.raises(SystemExit) as exc:
        main(['execute',str(request),'--request-sha256',pin,'--plan',str(tmp_path/'plan.json'),'--output',str(tmp_path/'bad')])
    assert exc.value.code==2 and not (tmp_path/'bad').exists()
    assert json.loads(capsys.readouterr().err)['status']=='REJECTED'


def test_cli_runtime_failure_does_not_claim_nothing_ran(tmp_path,capsys,monkeypatch):
    main(setup_files(tmp_path));pin=json.loads(capsys.readouterr().out)['request_sha256']
    request=tmp_path/'draft/request.json'
    checked=R.check_run_request_v1(R.load_run_request_v1(request.read_bytes()),expected_request_sha256=pin)
    (tmp_path/'plan.json').write_bytes(checked.document)
    def fail(*args,**kwargs):raise R.RunErrorV1('EXECUTION_FAILED','runner failed')
    monkeypatch.setattr(R,'execute_run_request_v1',fail)
    with pytest.raises(SystemExit):
        main(['execute',str(request),'--request-sha256',pin,'--plan',str(tmp_path/'plan.json'),'--output',str(tmp_path/'bad')])
    assert json.loads(capsys.readouterr().err)['execution']=='ATTEMPTED'
    assert not (tmp_path/'bad').exists()
