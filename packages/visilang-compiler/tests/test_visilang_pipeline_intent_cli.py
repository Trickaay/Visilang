import hashlib
import json
import pytest

from test_visilang_pipeline_intent_v1 import fixture
from relativity_kernel_dsl.visilang_pipeline_intent_cli import main
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl.operation_contract_v1 import catalog_bytes_v1


@pytest.fixture
def inputs(tmp_path):
    raw, hosts = fixture()
    for name, data in {'source.json':raw, 'bindings.json':hosts['bindings'].document,
                       'catalog.json':catalog_bytes_v1(hosts['catalog'])}.items():
        (tmp_path/name).write_bytes(data)
    args = ['--bindings',str(tmp_path/'bindings.json'),'--bindings-sha256',hosts['expected_bindings_sha256'],
            '--catalog',str(tmp_path/'catalog.json'),'--catalog-sha256',hosts['expected_catalog_sha256']]
    return tmp_path, raw, hosts, args


def test_draft_check_and_manifest_do_not_confirm_by_default(inputs, capsys):
    root, raw, hosts, args = inputs
    assert main(['draft',str(root/'source.json'),*args,'--output',str(root/'draft')]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['status'] == 'DRAFT' and summary['confirmation'] == 'UNCONFIRMED'
    intent = root/'draft/intent.json'
    common = ['check',str(root/'source.json'),*args,'--intent',str(intent)]
    assert main([*common,'--output',str(root/'unconfirmed')]) == 3
    assert json.loads(capsys.readouterr().out)['status'] == 'UNCONFIRMED'
    assert main([*common,'--intent-sha256',summary['intent_sha256'],'--output',str(root/'matched')]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'MATCH'
    for name in ('draft','unconfirmed','matched'):
        folder = root/name
        manifest = json.loads((folder/'manifest.json').read_bytes())
        assert set(manifest) == {p.name for p in folder.iterdir()} - {'manifest.json'}
        assert all(hashlib.sha256((folder/p).read_bytes()).hexdigest() == h for p,h in manifest.items())
    assert (root/'matched/intent.json').read_bytes() == intent.read_bytes()
    assert (root/'matched/candidate-source.json').read_bytes() == raw
    text = (root/'matched/comparison.txt').read_text()
    assert 'NOT_RUN' in text and 'NOT_ESTABLISHED' in text
    with pytest.raises(SystemExit) as exc:
        main([*common,'--output',str(root/'matched')])
    assert exc.value.code == 2


@pytest.mark.parametrize('case,status,exit_code', [
    ('operand','MISMATCH',1), ('malformed','INVALID_CANDIDATE',2),
    ('extra-intent','INVALID_INTENT',2), ('bad-intent-pin','INVALID_INTENT',2),
    ('bad-host-pin','HOST_INPUT_FAILURE',2), ('missing-intent','UNCONFIRMED',3),
    ('missing-intent-with-pin','INVALID_INTENT',2),
])
def test_check_exit_codes_preserve_reports(inputs, capsys, case, status, exit_code):
    root, raw, hosts, args = inputs
    intent = I.draft_intent_v1(raw, **hosts)
    intent_pin = I.intent_sha256_v1(intent)
    intent_raw = intent.document
    if case == 'operand':
        doc = json.loads(raw); doc['stages'][1]['operand'] = 4
        (root/'source.json').write_text(json.dumps(doc))
    elif case == 'malformed':
        (root/'source.json').write_bytes(b'{')
    elif case == 'extra-intent':
        doc = json.loads(intent_raw); doc['approved'] = True
        intent_raw = (json.dumps(doc, sort_keys=True, separators=(',',':'))+'\n').encode()
    elif case == 'bad-intent-pin':
        intent_pin = '0'*64
    elif case == 'bad-host-pin':
        args[args.index('--bindings-sha256')+1] = '0'*64
    (root/'intent.json').write_bytes(intent_raw)
    command = ['check',str(root/'source.json'),*args,'--output',str(root/'result')]
    if not case.startswith('missing-intent'):
        command.extend(['--intent',str(root/'intent.json'),'--intent-sha256',intent_pin])
    elif case == 'missing-intent-with-pin':
        command.extend(['--intent-sha256',intent_pin])
    assert main(command) == exit_code
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == status
    assert report['execution'] == 'NOT_RUN' and report['source_authority'] == 'NOT_GRANTED'
    assert json.loads((root/'result/report.json').read_bytes()) == report


def test_oversized_source_is_rejected_before_output(inputs, capsys):
    root, _, _, args = inputs
    (root/'source.json').write_bytes(b' '*(F.MAX_SOURCE_BYTES+1))
    with pytest.raises(SystemExit) as exc:
        main(['check',str(root/'source.json'),*args,'--output',str(root/'result')])
    assert exc.value.code == 2 and not (root/'result').exists()
    assert json.loads(capsys.readouterr().err)['status'] == 'REJECTED'
