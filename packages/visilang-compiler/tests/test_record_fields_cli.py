import hashlib
import json

import pytest

from relativity_kernel_dsl.record_fields_cli import main


def test_cli_schema_run_replay_and_no_overwrite(tmp_path, capsys):
    source = tmp_path / 'cell.rfrrecord'
    source.write_text('record Cell:\n    count: i32\n')
    assert main(['schema', str(source)]) == 0
    assert json.loads(capsys.readouterr().out)['record']['numeric_profile'] == 'layout32-v1'
    config, operations, output = tmp_path / 'config.json', tmp_path / 'ops.json', tmp_path / 'run'
    config.write_text(json.dumps(dict(shape=[4, 4], tile_shape=[2, 2], max_blocks=2, layout='SOA')))
    operations.write_text(json.dumps([{'op': 'activate', 'coordinate': [1, 2]},
                                     {'op': 'write', 'coordinate': [1, 2], 'values': {'count': 5}}]))
    args = ['run', str(source), str(config), str(operations), '--output', str(output)]
    assert main(args) == 0
    capsys.readouterr()
    original = {p.name: p.read_bytes() for p in output.iterdir()}
    pin = hashlib.sha256(original['replay.json']).hexdigest()
    assert main(['replay', str(output / 'replay.json'), '--sha256', pin]) == 0
    assert json.loads(capsys.readouterr().out)['active_coordinates'] == [[1, 2]]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert {p.name: p.read_bytes() for p in output.iterdir()} == original
    with pytest.raises(SystemExit) as exc:
        main(['replay', str(output / 'replay.json'), '--sha256', '0' * 64])
    assert exc.value.code == 2


def test_cli_rejects_duplicate_keys_without_outputs(tmp_path):
    source, config, ops = tmp_path / 'source', tmp_path / 'config', tmp_path / 'ops'
    source.write_text('record C:\n    x: f32\n')
    config.write_text('{"shape":[2,2],"shape":[4,4]}')
    ops.write_text('[]')
    with pytest.raises(SystemExit):
        main(['run', str(source), str(config), str(ops), '--output', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()
