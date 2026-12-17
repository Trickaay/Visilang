"""CLI acceptance tests: explicit authority pins, stage separation and replay."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import visilang_cli as cli
from relativity_kernel_dsl import visilang_frontend as frontend


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'records'
    root.mkdir()
    scalar = encoded({'schema': 'visilang.scalar-source.v1', 'source_id': 'fixture:memory',
                      'revision': 'r1', 'value': 2**63 - 1})
    (root / 'memory.json').write_bytes(scalar)
    registry = {'schema': 'visilang.registry.v1', 'registry_id': 'fixture', 'revision': 'r1',
        'context': {'schema': 'visilang.tva-context.v1', 'id': 'fixture', 'revision': 'r1',
                    'destination': 7, 'symbols': [{'declaration': frontend.Declaration('memory', 'ctx', 'verified').to_dict(),
                                                  'sources': [1]}]},
        'sources': [{'source': 1, 'source_id': 'fixture:memory', 'revision': 'r1',
                     'path': 'memory.json', 'sha256': sha(scalar), 'eligible': True}]}
    registry_path = tmp_path / 'registry.json'
    registry_path.write_bytes(encoded(registry))
    source = frontend.SourceProgram(7, 'fixture', 'r1', (
        frontend.SourceEdge(0, 'memory_{ctx}^{verified}', True, 1),
        frontend.SourceEdge(1, 'memory_{ctx}^{verified}', True, 1)))
    source_path = tmp_path / 'source.json'
    source_path.write_text(source.to_json())
    return {'root': root, 'registry': registry_path, 'registry_data': registry,
            'pin': sha(registry_path.read_bytes()), 'source': source_path,
            'bundle': tmp_path / 'replay.json'}


def arguments(fixture, command, *extra):
    args = [command]
    if command != 'verify-sources':
        args.append(str(fixture['source']))
    args += ['--registry', str(fixture['registry']), '--registry-sha256', fixture['pin']]
    if command != 'resolve':
        args += ['--source-root', str(fixture['root'])]
    return args + list(extra)


def invoke(capsys, args):
    code = cli.main(args)
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out else None, json.loads(captured.err) if captured.err else None


def test_inspect_token_requires_no_registry_and_preserves_lexical_structure(capsys):
    code, out, err = invoke(capsys, ['inspect-token', 'agent₂'])
    assert code == 0 and err is None
    assert out['stage'] == 'inspect-token' and out['status'] == 'PARSED'
    assert out['declaration'] == frontend.Declaration('agent', '2').to_dict()
    assert out['safe'] == 'agent_{2}'


def test_inspection_and_resolution_never_evaluate_or_read_scalar_files(fixture, capsys, monkeypatch):
    from relativity_kernel_dsl import structured_runtime
    def forbidden(*args, **kwargs):
        raise AssertionError('inspection/resolution evaluated a plan')
    monkeypatch.setattr(structured_runtime, 'evaluate', forbidden)
    from relativity_kernel_dsl._experimental_v1 import tva_visilang
    monkeypatch.setattr(tva_visilang, 'aggregate', forbidden)
    (fixture['root'] / 'memory.json').unlink()
    code, out, err = invoke(capsys, ['inspect', str(fixture['source'])])
    assert code == 0 and err is None and out['stage'] == 'inspect'
    code, out, err = invoke(capsys, arguments(fixture, 'resolve'))
    assert code == 0 and err is None
    assert out['stage'] == 'resolve' and out['status'] != 'BLOCKED'
    assert 'NOT_CHECKED' in json.dumps(out)


@pytest.mark.parametrize('command', ['resolve', 'verify-sources', 'compile', 'evaluate'])
def test_registry_digest_is_mandatory_and_never_read_from_document(fixture, capsys, command):
    args = arguments(fixture, command)
    index = args.index('--registry-sha256')
    del args[index:index + 2]
    code, out, err = invoke(capsys, args)
    assert code == 2 and out is None and err['diagnostic']['code'] == 'USAGE'
    args = arguments(fixture, command)
    args[args.index('--registry-sha256') + 1] = '0' * 64
    code, out, err = invoke(capsys, args)
    assert code == 2 and out is None and err['status'] == 'ERROR'


def test_blocked_resolution_keeps_diagnostic_report_on_stdout(fixture, capsys):
    registry = fixture['registry_data']
    registry['context']['symbols'][0]['sources'] = []
    fixture['registry'].write_bytes(encoded(registry))
    fixture['pin'] = sha(fixture['registry'].read_bytes())
    code, out, err = invoke(capsys, arguments(fixture, 'resolve'))
    assert code == 2 and err is None and out['status'] == 'BLOCKED'
    assert 'UNRESOLVED' in json.dumps(out)


def test_verify_and_compile_do_not_write_files_or_evaluate(fixture, capsys, monkeypatch):
    from relativity_kernel_dsl import structured_runtime
    def forbidden(*args, **kwargs):
        raise AssertionError('compilation evaluated a plan')
    monkeypatch.setattr(structured_runtime, 'evaluate', forbidden)
    from relativity_kernel_dsl._experimental_v1 import tva_visilang
    monkeypatch.setattr(tva_visilang, 'aggregate', forbidden)
    before = {p: p.read_bytes() for p in fixture['root'].parent.rglob('*') if p.is_file()}
    for command in ('verify-sources', 'compile'):
        code, out, err = invoke(capsys, arguments(fixture, command))
        assert code == 0 and err is None and out['stage'] == command
    assert {p: p.read_bytes() for p in fixture['root'].parent.rglob('*') if p.is_file()} == before


def test_evaluate_without_bundle_creates_no_file(fixture, capsys):
    before = {p: p.read_bytes() for p in fixture['root'].parent.rglob('*') if p.is_file()}
    code, out, err = invoke(capsys, arguments(fixture, 'evaluate'))
    assert code == 0 and err is None
    assert out['stage'] == 'evaluate' and len(out['bundle_sha256']) == 64
    assert '18446744073709551614' in json.dumps(out)
    assert 'bundle_path' not in out
    assert {p: p.read_bytes() for p in fixture['root'].parent.rglob('*') if p.is_file()} == before


def test_saved_bundle_replays_without_original_files_but_checks_current_mode(fixture, capsys):
    code, out, err = invoke(capsys, arguments(fixture, 'evaluate', '--bundle', str(fixture['bundle'])))
    assert code == 0 and err is None
    assert out['bundle_path'] == str(fixture['bundle'])
    bundle_pin = sha(fixture['bundle'].read_bytes())
    assert out['bundle_sha256'] == bundle_pin
    replay = ['replay', str(fixture['bundle']), '--bundle-sha256', bundle_pin,
              '--registry-sha256', fixture['pin']]
    code, current, err = invoke(capsys, replay + ['--source-root', str(fixture['root'])])
    assert code == 0 and err is None and 'CURRENT_SOURCES_MATCH' in json.dumps(current)
    (fixture['root'] / 'memory.json').unlink()
    code, frozen, err = invoke(capsys, replay)
    assert code == 0 and err is None
    assert 'SAVED_SNAPSHOTS_VERIFIED' in json.dumps(frozen) and 'NOT_CHECKED' in json.dumps(frozen)
    code, out, err = invoke(capsys, replay + ['--source-root', str(fixture['root'])])
    assert code == 2 and out is None and err['status'] == 'ERROR'


def test_replay_requires_both_independent_pins(fixture, capsys):
    code, out, err = invoke(capsys, arguments(fixture, 'evaluate', '--bundle', str(fixture['bundle'])))
    assert code == 0
    args = ['replay', str(fixture['bundle'])]
    for extra in ([], ['--bundle-sha256', out['bundle_sha256']], ['--registry-sha256', fixture['pin']]):
        code, result, error = invoke(capsys, args + extra)
        assert code == 2 and result is None and error['diagnostic']['code'] == 'USAGE'


def test_existing_bundle_is_never_replaced(fixture, capsys):
    fixture['bundle'].write_bytes(b'owner-owned original')
    code, out, err = invoke(capsys, arguments(fixture, 'evaluate', '--bundle', str(fixture['bundle'])))
    assert code == 2 and out is None and err['status'] == 'ERROR'
    assert fixture['bundle'].read_bytes() == b'owner-owned original'


@pytest.mark.parametrize('args', [[], ['unknown'], ['inspect-token'], ['inspect-token', 'H₂O'], ['inspect', '/missing/visilang-fixture.json']])
def test_expected_failures_are_structured_without_traceback(capsys, args):
    code, out, err = invoke(capsys, args)
    assert code == 2 and out is None and err['status'] == 'ERROR'
    assert err['diagnostic']['code']
    assert 'Traceback' not in json.dumps(err)


def test_module_entrypoint_is_offline_and_returns_documented_exit_status():
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONPATH': str(Path(__file__).parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-B', '-m', 'relativity_kernel_dsl.visilang_cli', 'inspect-token', '2³'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['declaration'] == frontend.Declaration('2', None, '3').to_dict()


def test_changed_source_fails_before_bundle_publication(fixture, capsys):
    changed = {'schema': 'visilang.scalar-source.v1', 'source_id': 'fixture:memory',
               'revision': 'r1', 'value': 8}
    (fixture['root'] / 'memory.json').write_bytes(encoded(changed))
    for command in ('compile', 'evaluate'):
        extra = ('--bundle', str(fixture['bundle'])) if command == 'evaluate' else ()
        code, out, err = invoke(capsys, arguments(fixture, command, *extra))
        assert code == 2 and out is None
        assert err['stage'] == command and err['status'] == 'ERROR'
        assert not fixture['bundle'].exists()


def test_replay_rejects_byte_drift_and_wrong_host_registry_pin(fixture, capsys):
    code, out, err = invoke(capsys, arguments(fixture, 'evaluate', '--bundle', str(fixture['bundle'])))
    assert code == 0
    original = fixture['bundle'].read_bytes()
    replay = ['replay', str(fixture['bundle']), '--bundle-sha256', out['bundle_sha256'],
              '--registry-sha256', fixture['pin']]
    fixture['bundle'].write_bytes(original + b'\n')
    code, out, err = invoke(capsys, replay)
    assert code == 2 and out is None and err['status'] == 'ERROR'
    fixture['bundle'].write_bytes(original)
    replay[-1] = '0' * 64
    code, out, err = invoke(capsys, replay)
    assert code == 2 and out is None and err['status'] == 'ERROR'


def test_same_evaluation_inputs_produce_same_saved_byte_digest(fixture, capsys):
    first_code, first, first_error = invoke(capsys, arguments(fixture, 'evaluate'))
    second_code, second, second_error = invoke(capsys, arguments(fixture, 'evaluate'))
    assert first_code == second_code == 0
    assert first_error is second_error is None
    assert first == second


def test_cli_import_and_inspection_load_no_optional_runtimes():
    code = '''
import sys
from relativity_kernel_dsl.visilang_cli import main
assert not any(name in sys.modules for name in ('cryptography', 'numpy', 'dspy', 'pygame', 'sdl3'))
assert main(['inspect-token', 'agent₂']) == 0
assert not any(name in sys.modules for name in ('cryptography', 'numpy', 'dspy', 'pygame', 'sdl3'))
'''
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONPATH': str(Path(__file__).parents[1] / 'src')}
    result = subprocess.run([sys.executable, '-B', '-c', code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'PARSED'
