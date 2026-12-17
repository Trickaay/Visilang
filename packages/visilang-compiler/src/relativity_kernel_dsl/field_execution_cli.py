"""Offline checked field execution and replay; never grants source authority."""
import argparse
import hashlib
import json
from pathlib import Path

from .record_fields_v1 import canonical_json_v1, schema_from_document_v1
from .field_execution_v1 import (
    MAX_DOCUMENT_BYTES, MAX_STEPS, prepare_snapshot_v1, add_constant_v1,
    execute_prepared_v1, replay_execution_v1,
)


def _read(path):
    with path.open('rb') as stream:
        data = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError('input exceeds document budget')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    execute = commands.add_parser('execute')
    execute.add_argument('input', type=Path)
    execute.add_argument('--sha256', required=True, help='independently retained input digest')
    execute.add_argument('--mode', choices=('SPARSE', 'RECORDS'), default='SPARSE')
    execute.add_argument('--member', required=True)
    execute.add_argument('--operand', required=True, help='JSON number; use a decimal point for f32')
    execute.add_argument('--max-steps', type=int, default=MAX_STEPS)
    execute.add_argument('--output', type=Path, required=True)
    replay = commands.add_parser('replay')
    replay.add_argument('input', type=Path)
    replay.add_argument('--sha256', required=True, help='independently retained replay digest')
    replay.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            raise ValueError('output directory already exists')
        data = _read(args.input)
        if args.command == 'execute':
            prepared = prepare_snapshot_v1(args.mode, data, args.sha256)
            doc = json.loads(prepared.input_bytes)
            schema = schema_from_document_v1(doc['record'] if args.mode == 'RECORDS' else doc['spec']['record'])
            operation = add_constant_v1(schema, args.member, json.loads(args.operand))
            result = execute_prepared_v1(prepared, operation,
                expected_input_sha256=args.sha256, max_steps=args.max_steps)
        else:
            result = replay_execution_v1(data, args.sha256)
        receipt = json.loads(result.receipt)
        summary = {key: receipt[key] for key in ('status', 'backend', 'input_sha256',
            'output_sha256', 'invocations', 'native_execution', 'source_authority')}
        summary['replay_sha256'] = hashlib.sha256(result.replay).hexdigest()
        summary['interpreter_steps'] = receipt['interpreter']['steps']
        if args.output is not None:
            files = {'output.json': result.output_snapshot, 'receipt.json': result.receipt,
                     'replay.json': result.replay}
            files['manifest.json'] = canonical_json_v1({name: hashlib.sha256(value).hexdigest()
                                                        for name, value in files.items()})
            args.output.mkdir(parents=True, exist_ok=False)
            for name, content in files.items():
                with (args.output / name).open('xb') as stream:
                    stream.write(content)
        print(canonical_json_v1(summary).decode(), end='')
        return 0
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        parser.exit(2, f'relativity-field-execution: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
