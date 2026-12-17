"""Offline checking, execution and replay of independently pinned pipelines."""
import argparse
import hashlib
import json
from pathlib import Path
from . import pipeline_contract_v1 as P, operation_contract_v1 as C
from .record_fields_v1 import canonical_json_v1


def _read(path, limit):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('document exceeds byte limit')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('check', 'execute', 'replay'):
        command = commands.add_parser(name)
        command.add_argument('input', type=Path)
        for pin in ('pipeline', 'catalog', 'input'):
            command.add_argument('--'+pin+'-sha256', required=True, help='independently retained host pin')
        command.add_argument('--output', type=Path, required=True)
        if name == 'replay':
            command.add_argument('--replay-sha256', required=True)
        else:
            command.add_argument('--catalog', type=Path, required=True)
            command.add_argument('--max-steps', type=int, required=True)
        if name == 'execute':
            command.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError('output directory already exists')
        pins = dict(expected_pipeline_sha256=args.pipeline_sha256,
            expected_catalog_sha256=args.catalog_sha256, expected_input_sha256=args.input_sha256)
        if args.command == 'replay':
            result = P.replay_pipeline_v1(_read(args.input, P.MAX_REPLAY_BYTES), args.replay_sha256, **pins)
        else:
            pipeline = P.load_pipeline_v1(_read(args.input, P.MAX_DOCUMENT_BYTES))
            pins.update(catalog=C.load_catalog_v1(_read(args.catalog, C.CATALOG_LIMIT)), max_steps=args.max_steps)
            if args.command == 'check':
                plan = P.check_pipeline_v1(pipeline, **pins)
                files = {'checked-plan.json': plan.document}
                summary = json.loads(plan.document)
            else:
                plan = P.CheckedPipelinePlanV1(_read(args.plan, P.MAX_DOCUMENT_BYTES))
                result = P.execute_pipeline_v1(pipeline, plan, **pins)
        if args.command != 'check':
            files = {'output.json': result.output_snapshot, 'receipt.json': result.receipt, 'replay.json': result.replay}
            summary = json.loads(result.receipt)
            summary['replay_sha256'] = hashlib.sha256(result.replay).hexdigest()
        manifest = canonical_json_v1({n: hashlib.sha256(data).hexdigest() for n, data in files.items()})
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in {**files, 'manifest.json': manifest}.items():
            with (args.output/name).open('xb') as stream:
                stream.write(data)
        print(canonical_json_v1(summary).decode(), end='')
        return 0
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        parser.exit(2, f'relativity-pipeline-contract: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
