import hashlib
import json

import pytest

from relativity_kernel_dsl.field_execution_cli import main
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1, empty_sparse_v1, activate_v1, dump_sparse_v1


def test_cli_execute_replay_preserve_input_and_no_overwrite(tmp_path, capsys):
    field = activate_v1(empty_sparse_v1(SparseSpecV1(
        parse_record_v1('record Cell:\n    value: i32\n'), (3, 3), (2, 2), 4)), (2, 2))
    data = dump_sparse_v1(field)
    source = tmp_path / 'input.json'; source.write_bytes(data)
    destination = tmp_path / 'executed'
    args = ['execute', str(source), '--sha256', hashlib.sha256(data).hexdigest(),
            '--member', 'value', '--operand=-3', '--output', str(destination)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['invocations'] == 1 and summary['interpreter_steps'] == 7
    replay_args = ['replay', str(destination/'replay.json'), '--sha256', summary['replay_sha256']]
    assert main(replay_args + ['--output', str(tmp_path/'replayed')]) == 0
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == {
        p.name: p.read_bytes() for p in (tmp_path/'replayed').iterdir()}
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert source.read_bytes() == data
    bad = replay_args[:-1] + ['0' * 64]
    with pytest.raises(SystemExit):
        main(bad)


def test_cli_budget_failure_creates_no_result(tmp_path):
    field = activate_v1(empty_sparse_v1(SparseSpecV1(
        parse_record_v1('record Cell:\n    value: f32\n'), (2, 2), (2, 2), 1)), (0, 0))
    data = dump_sparse_v1(field); path = tmp_path/'input.json'; path.write_bytes(data)
    with pytest.raises(SystemExit):
        main(['execute', str(path), '--sha256', hashlib.sha256(data).hexdigest(),
              '--member', 'value', '--operand=1.0', '--max-steps=6', '--output', str(tmp_path/'out')])
    assert not (tmp_path/'out').exists()
