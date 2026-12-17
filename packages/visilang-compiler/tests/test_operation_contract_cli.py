import hashlib
import json

import pytest

from relativity_kernel_dsl.operation_contract_cli import main
from relativity_kernel_dsl.operation_contract_v1 import catalog_bytes_v1
from test_operation_contract_v1 import fixture


def test_explicit_draft_check_execute_replay(tmp_path, capsys):
    p, op, catalog, contract, pins = fixture()
    source, catalog_path = tmp_path / 'input.json', tmp_path / 'catalog.json'
    source.write_bytes(p.input_bytes)
    catalog_path.write_bytes(catalog_bytes_v1(catalog))
    common = [str(source), '--input-sha256', p.input_sha256, '--mode', p.mode,
        '--member', op.member, '--operand', str(op.operand), '--catalog', str(catalog_path), '--max-steps', '7']
    draft = tmp_path / 'draft'
    assert main(['draft', *common, '--contract-id', 'fixture/add-count', '--output', str(draft)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'DRAFT_UNCONFIRMED'
    assert (draft / 'contract.json').read_bytes() == contract.document
    pinned = ['--contract', str(draft / 'contract.json'),
        '--contract-sha256', pins['expected_contract_sha256'], '--catalog-sha256', pins['expected_catalog_sha256']]
    checked = tmp_path / 'check'
    assert main(['check', *common, *pinned, '--output', str(checked)]) == 0
    assert json.loads(capsys.readouterr().out)['execution'] == 'NOT_RUN'
    output = tmp_path / 'run'
    execute = ['execute', *common, *pinned, '--plan', str(checked / 'checked-plan.json'), '--output', str(output)]
    assert main(execute) == 0
    receipt = json.loads(capsys.readouterr().out)
    replay = tmp_path / 'replayed'
    assert main(['replay', str(output / 'replay.json'), '--replay-sha256', receipt['replay_sha256'],
        '--input-sha256', p.input_sha256, '--contract-sha256', pins['expected_contract_sha256'],
        '--catalog-sha256', pins['expected_catalog_sha256'], '--output', str(replay)]) == 0
    capsys.readouterr()
    for name in ('receipt.json', 'output.json', 'replay.json', 'manifest.json'):
        assert (output / name).read_bytes() == (replay / name).read_bytes()
    for name, digest in json.loads((output / 'manifest.json').read_bytes()).items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    with pytest.raises(SystemExit) as error:
        main(execute)
    assert error.value.code == 2


def test_cli_wrong_pin_creates_no_output(tmp_path):
    p, op, catalog, contract, pins = fixture()
    for name, data in [('input.json', p.input_bytes), ('catalog.json', catalog_bytes_v1(catalog)),
                       ('contract.json', contract.document)]:
        (tmp_path / name).write_bytes(data)
    output = tmp_path / 'denied'
    with pytest.raises(SystemExit) as error:
        main(['check', str(tmp_path / 'input.json'), '--input-sha256', p.input_sha256,
            '--mode', p.mode, '--member', op.member, '--operand', str(op.operand),
            '--catalog', str(tmp_path / 'catalog.json'), '--max-steps', '7',
            '--contract', str(tmp_path / 'contract.json'), '--contract-sha256', '0'*64,
            '--catalog-sha256', pins['expected_catalog_sha256'], '--output', str(output)])
    assert error.value.code == 2
    assert not output.exists()
