import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from relativity_kernel_dsl import visilang_pipeline_template_v1 as T
from relativity_kernel_dsl import operation_contract_v1 as C, pipeline_contract_v1 as P
from relativity_kernel_dsl.visilang_pipeline_template_cli import main


def fixture():
    path = Path(__file__).resolve().parents[1]/'examples/visilang_pipeline_template_demo.py'
    spec = importlib.util.spec_from_file_location('template_demo', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fixture()


def setup_files(folder):
    template, arguments, _, host, _ = fixture()
    files = {'template.json':template, 'arguments.json':arguments,
        'bindings.json':host['bindings'].document, 'catalog.json':C.catalog_bytes_v1(host['catalog'])}
    for name, raw in files.items():
        (folder/name).write_bytes(raw)
    command = ['instantiate', str(folder/'template.json'), '--output', str(folder/'instance')]
    for name, raw in files.items():
        kind = name.split('.')[0]
        if kind != 'template':
            command.extend(['--'+kind, str(folder/name)])
        command.extend(['--'+kind+'-sha256', hashlib.sha256(raw).hexdigest()])
    return command


def test_cli_inspect_instantiate_retains_inputs_and_manifest(tmp_path, capsys, monkeypatch):
    command = setup_files(tmp_path)
    monkeypatch.setattr(P, 'execute_pipeline_v1', lambda *a,**k:pytest.fail('unexpected dispatch'))
    assert main(['inspect', str(tmp_path/'template.json'), '--output', str(tmp_path/'inspect')]) == 0
    assert json.loads(capsys.readouterr().out)['execution'] == 'NOT_RUN'
    assert main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['intent'] == 'NOT_CHECKED' and report['source_authority'] == 'NOT_GRANTED'
    for folder in (tmp_path/'inspect', tmp_path/'instance'):
        manifest = json.loads((folder/'manifest.json').read_bytes())
        assert set(manifest) == {p.name for p in folder.iterdir()}-{'manifest.json'}
        assert all(hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest for name,digest in manifest.items())
        assert (folder/'template.json').read_bytes() == (tmp_path/'template.json').read_bytes()
    assert (tmp_path/'instance/arguments.json').read_bytes() == (tmp_path/'arguments.json').read_bytes()
    old = (tmp_path/'instance/manifest.json').read_bytes()
    with pytest.raises(SystemExit) as exc:
        main(command)
    assert exc.value.code == 2 and (tmp_path/'instance/manifest.json').read_bytes() == old


@pytest.mark.parametrize('case', ['pin','bad-json','oversize-template','oversize-arguments','extra-field','malformed-bindings','malformed-catalog'])
def test_cli_rejection_does_not_publish(tmp_path, capsys, case):
    command = setup_files(tmp_path)
    if case == 'pin':
        command[command.index('--template-sha256')+1] = '0'*64
    elif case == 'bad-json':
        (tmp_path/'template.json').write_bytes(b'{')
    elif case.startswith('oversize-'):
        kind = case.split('-')[1]
        limit = T.MAX_TEMPLATE_BYTES if kind == 'template' else T.MAX_ARGUMENTS_BYTES
        (tmp_path/(kind+'.json')).write_bytes(b' '*(limit+1))
    elif case == 'extra-field':
        path = tmp_path/'arguments.json'
        doc = json.loads(path.read_bytes()); doc['approved'] = True
        raw = json.dumps(doc).encode(); path.write_bytes(raw)
        command[command.index('--arguments-sha256')+1] = hashlib.sha256(raw).hexdigest()
    else:
        kind = case.split('-')[1]
        (tmp_path/(kind+'.json')).write_bytes(b'{}')
    with pytest.raises(SystemExit) as exc:
        main(command)
    assert exc.value.code == 2 and not (tmp_path/'instance').exists()
    error = json.loads(capsys.readouterr().err)
    assert error['status'] == 'REJECTED' and error['execution'] == 'NOT_RUN'


def test_cli_output_write_failure_reports_inert_partial_publication(tmp_path, capsys, monkeypatch):
    command = setup_files(tmp_path)
    original = Path.open
    def fail(path, mode='r', *args, **kwargs):
        if mode == 'xb' and path.name == 'source.json':
            raise OSError('fixture publication failure')
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail)
    with pytest.raises(SystemExit):
        main(command)
    assert json.loads(capsys.readouterr().err)['execution'] == 'NOT_RUN'
    assert (tmp_path/'instance').exists() and not (tmp_path/'instance/manifest.json').exists()
