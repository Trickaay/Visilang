import json
import pytest
from test_visilang_pipeline_frontend_v1 import fixture
from relativity_kernel_dsl.visilang_pipeline_cli import main
from relativity_kernel_dsl.operation_contract_v1 import catalog_bytes_v1


def test_inspect_compile_and_no_overwrite(tmp_path,capsys):
    raw,pins,expected=fixture()
    (tmp_path/'source.json').write_bytes(raw)
    (tmp_path/'bindings.json').write_bytes(pins['bindings'].document)
    (tmp_path/'catalog.json').write_bytes(catalog_bytes_v1(pins['catalog']))
    assert main(['inspect',str(tmp_path/'source.json'),'--output',str(tmp_path/'inspect')])==0
    assert json.loads(capsys.readouterr().out)['execution']=='NOT_RUN'
    cmd=['compile',str(tmp_path/'source.json'),'--bindings',str(tmp_path/'bindings.json'),
         '--bindings-sha256',pins['expected_bindings_sha256'],'--catalog',str(tmp_path/'catalog.json'),
         '--catalog-sha256',pins['expected_catalog_sha256'],'--output',str(tmp_path/'compiled')]
    assert main(cmd)==0
    info=json.loads(capsys.readouterr().out)
    assert info['status']=='CANDIDATE' and info['confirmation']=='UNCONFIRMED'
    assert (tmp_path/'compiled/pipeline.json').read_bytes()==expected.document
    assert (tmp_path/'compiled/raw-source.json').read_bytes()==raw
    with pytest.raises(SystemExit) as exc:main(cmd)
    assert exc.value.code==2


def test_cli_diagnostic_and_no_partial_output(tmp_path,capsys):
    (tmp_path/'bad.json').write_bytes(b'{')
    with pytest.raises(SystemExit) as exc:
        main(['inspect',str(tmp_path/'bad.json'),'--output',str(tmp_path/'denied')])
    assert exc.value.code==2
    diagnostic=json.loads(capsys.readouterr().err)['diagnostic']
    assert diagnostic['code']=='INVALID_JSON' and diagnostic['line']==1
    assert not (tmp_path/'denied').exists()
