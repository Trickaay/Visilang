import json
import pytest
from test_pipeline_contract_v1 import fixture
from relativity_kernel_dsl.pipeline_contract_cli import main
from relativity_kernel_dsl.operation_contract_v1 import catalog_bytes_v1


def test_check_execute_replay_and_refuse_overwrite(tmp_path,capsys):
    pipeline,pins=fixture()
    (tmp_path/'pipeline.json').write_bytes(pipeline.document)
    (tmp_path/'catalog.json').write_bytes(catalog_bytes_v1(pins['catalog']))
    host=['--pipeline-sha256',pins['expected_pipeline_sha256'],'--catalog-sha256',pins['expected_catalog_sha256'],'--input-sha256',pins['expected_input_sha256']]
    common=[str(tmp_path/'pipeline.json'),*host,'--catalog',str(tmp_path/'catalog.json'),'--max-steps','14']
    assert main(['check',*common,'--output',str(tmp_path/'checked')])==0
    assert json.loads(capsys.readouterr().out)['execution']=='NOT_RUN'
    command=['execute',*common,'--plan',str(tmp_path/'checked/checked-plan.json'),'--output',str(tmp_path/'run')]
    assert main(command)==0
    info=json.loads(capsys.readouterr().out)
    assert main(['replay',str(tmp_path/'run/replay.json'),*host,'--replay-sha256',info['replay_sha256'],'--output',str(tmp_path/'replayed')])==0
    for name in ('output.json','receipt.json','replay.json','manifest.json'):
        assert (tmp_path/'run'/name).read_bytes()==(tmp_path/'replayed'/name).read_bytes()
    with pytest.raises(SystemExit) as exc: main(command)
    assert exc.value.code==2


def test_bad_pin_has_no_artifacts(tmp_path):
    pipeline,pins=fixture()
    (tmp_path/'pipeline.json').write_bytes(pipeline.document)
    (tmp_path/'catalog.json').write_bytes(catalog_bytes_v1(pins['catalog']))
    with pytest.raises(SystemExit) as exc:
        main(['check',str(tmp_path/'pipeline.json'),'--pipeline-sha256','0'*64,
          '--catalog-sha256',pins['expected_catalog_sha256'],'--input-sha256',pins['expected_input_sha256'],
          '--catalog',str(tmp_path/'catalog.json'),'--max-steps','14','--output',str(tmp_path/'out')])
    assert exc.value.code==2
    assert not (tmp_path/'out').exists()
