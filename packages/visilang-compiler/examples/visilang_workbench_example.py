"""Synthetic offline workflow. Optional --directory preserves newly created files."""
import argparse
from pathlib import Path
import tempfile

from relativity_kernel_dsl import source_registry as sources
from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import visilang_workbench as workbench
from relativity_kernel_dsl._workbench_io import digest, dumps, write_new


def demonstrate(root):
    # Host-authored synthetic fixture; computing its pins is not approval of any
    # imported or model-authored registry. No real evidence or keys are accessed.
    scalar = dumps({'schema': 'visilang.scalar-source.v1', 'source_id': 'fixture:memory',
                    'revision': 'r1', 'value': 2**63 - 1}).encode('utf-8')
    write_new(root / 'memory.json', scalar)
    document = {'schema': 'visilang.registry.v1', 'registry_id': 'demo', 'revision': 'r1',
                'context': {'schema': 'visilang.tva-context.v1', 'id': 'demo', 'revision': 'r1',
                            'destination': 7, 'symbols': [
                                {'declaration': frontend.Declaration('agent', '2').to_dict(), 'sources': [1]}]},
                'sources': [{'source': 1, 'source_id': 'fixture:memory', 'revision': 'r1',
                             'path': 'memory.json', 'sha256': digest(scalar), 'eligible': True}]}
    registry_bytes = dumps(document).encode('utf-8')
    write_new(root / 'registry.json', registry_bytes)
    pin = digest(registry_bytes)
    registry = sources.load_registry(registry_bytes, expected_sha256=pin)
    source = frontend.SourceProgram(7, 'demo', 'r1', (
        frontend.SourceEdge(0, 'agent₂', True, 1), frontend.SourceEdge(1, 'agent_{2}', True, 1))).to_json()
    write_new(root / 'source.json', source.encode('utf-8'))
    assert workbench.inspect_source(source)['status'] == 'PARSED'
    assert workbench.resolve_source(source, registry=registry)['status'] == 'READY'
    candidate = workbench.compile_registered(source, registry=registry, source_root=root)
    assert candidate['execution'] == 'NOT_RUN'
    bundle = workbench.evaluate_registered(source, registry=registry, source_root=root)
    encoded = dumps(bundle).encode('utf-8')
    write_new(root / 'replay.json', encoded)
    replayed = workbench.replay_bundle(encoded, expected_sha256=digest(encoded),
                                      expected_registry_sha256=pin, source_root=root)
    assert replayed['result']['total'] == 18446744073709551614
    return {'directory': str(root), 'registry_sha256': pin, 'bundle_sha256': digest(encoded),
            'result': replayed['result'], 'replay_mode': replayed['mode']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, help='new directory in which to retain synthetic files')
    args = parser.parse_args()
    if args.directory is not None:
        # Existing directories are not merged, replaced or reused.
        args.directory.mkdir(mode=0o700, parents=False, exist_ok=False)
        result = demonstrate(args.directory)
        result['files_retained'] = True
    else:
        with tempfile.TemporaryDirectory(prefix='visilang-workbench-') as folder:
            result = demonstrate(Path(folder))
        result['files_retained'] = False
    print(dumps(result))


if __name__ == '__main__':
    main()
