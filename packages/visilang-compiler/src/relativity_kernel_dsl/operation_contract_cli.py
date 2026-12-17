"""Offline draft/check/execute/replay for host-pinned operation contracts."""
import argparse
import hashlib
import json
from pathlib import Path

from . import field_execution_v1 as E
from . import operation_contract_v1 as C
from .record_fields_v1 import canonical_json_v1, schema_from_document_v1


def _read(path, limit):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('document exceeds byte limit')
    return data


def _write(directory, files):
    manifest = canonical_json_v1({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in {**files, 'manifest.json': manifest}.items():
        with (directory / name).open('xb') as stream:
            stream.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('draft', 'check', 'execute', 'replay'):
        command = commands.add_parser(name)
        command.add_argument('input', type=Path)
        command.add_argument('--input-sha256', required=True, help='independently retained input pin')
        command.add_argument('--output', type=Path, required=True, help='new artifact directory')
        if name != 'replay':
            command.add_argument('--mode', choices=('RECORDS', 'SPARSE'), required=True)
            command.add_argument('--member', required=True)
            command.add_argument('--operand', required=True, help='JSON number; decimal point for f32')
            command.add_argument('--catalog', type=Path, required=True, help='host-supplied classification catalog')
            command.add_argument('--max-steps', type=int, required=True)
        if name == 'draft':
            command.add_argument('--contract-id', required=True)
        else:
            command.add_argument('--contract-sha256', required=True, help='independently retained contract pin')
            command.add_argument('--catalog-sha256', required=True, help='independently retained catalog pin')
            if name != 'replay':
                command.add_argument('--contract', type=Path, required=True)
        if name == 'execute':
            command.add_argument('--plan', type=Path, required=True, help='saved checked plan, rechecked before dispatch')
        if name == 'replay':
            command.add_argument('--replay-sha256', required=True, help='independently retained replay pin')
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError('output directory already exists')
        data = _read(args.input, E.MAX_DOCUMENT_BYTES)
        if args.command != 'draft':
            pins = dict(expected_input_sha256=args.input_sha256,
                        expected_contract_sha256=args.contract_sha256,
                        expected_catalog_sha256=args.catalog_sha256)
        if args.command == 'replay':
            result = C.replay_contract_v1(data, args.replay_sha256, **pins)
        else:
            prepared = E.prepare_snapshot_v1(args.mode, data, args.input_sha256)
            doc = json.loads(prepared.input_bytes)
            schema = schema_from_document_v1(doc['record'] if args.mode == 'RECORDS' else doc['spec']['record'])
            operation = E.add_constant_v1(schema, args.member, json.loads(args.operand))
            catalog = C.load_catalog_v1(_read(args.catalog, C.CATALOG_LIMIT))
            if args.command == 'draft':
                contract = C.draft_contract_v1(prepared, operation, catalog,
                    contract_id=args.contract_id, max_steps=args.max_steps)
                _write(args.output, {'contract.json': contract.document})
                summary = {'status': 'DRAFT_UNCONFIRMED', 'execution': 'NOT_RUN',
                    'contract_sha256': C.contract_sha256_v1(contract), 'source_authority': 'NOT_GRANTED'}
                print(canonical_json_v1(summary).decode(), end='')
                return 0
            contract = C.load_contract_v1(_read(args.contract, C.CONTRACT_LIMIT))
            if args.command == 'check':
                plan = C.check_contract_v1(prepared, operation, contract,
                    catalog=catalog, max_steps=args.max_steps, **pins)
                _write(args.output, {'checked-plan.json': plan.document})
                print(plan.document.decode(), end='')
                return 0
            plan = C.CheckedOperationPlanV1(_read(args.plan, C.CONTRACT_LIMIT))
            result = C.execute_contract_v1(prepared, operation, contract, plan,
                catalog=catalog, max_steps=args.max_steps, **pins)
        _write(args.output, {'output.json': result.output_snapshot,
                            'receipt.json': result.receipt, 'replay.json': result.replay})
        summary = json.loads(result.receipt)
        summary['replay_sha256'] = hashlib.sha256(result.replay).hexdigest()
        print(canonical_json_v1(summary).decode(), end='')
        return 0
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        parser.exit(2, f'relativity-operation-contract: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
