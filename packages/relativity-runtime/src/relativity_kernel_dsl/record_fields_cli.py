"""Offline record declaration inspection and bounded sparse run/replay CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .record_fields_v1 import (
    RecordErrorV1, parse_record_v1, schema_document_v1, schema_sha256_v1, canonical_json_v1,
)
from .sparse_fields_v1 import (
    SparseErrorV1, SparseSpecV1, MAX_DOCUMENT_BYTES, create_replay_v1,
    replay_sparse_v1, dump_sparse_v1, active_coordinates_v1,
)


def _read(path: Path, limit: int = MAX_DOCUMENT_BYTES) -> bytes:
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('input exceeds byte limit')
    return data


def _json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    return json.loads(_read(path), object_pairs_hook=unique)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    schema_parser = sub.add_parser('schema', help='validate one .rfrrecord declaration')
    schema_parser.add_argument('source', type=Path)
    run_parser = sub.add_parser('run', help='run bounded explicit operations and save a new replay bundle')
    run_parser.add_argument('source', type=Path)
    run_parser.add_argument('config', type=Path, help='shape, tile_shape, max_blocks, layout JSON object')
    run_parser.add_argument('operations', type=Path, help='JSON array of activate/deactivate/write operations')
    run_parser.add_argument('--output', type=Path, required=True)
    replay_parser = sub.add_parser('replay', help='check a replay against an independently retained digest')
    replay_parser.add_argument('replay', type=Path)
    replay_parser.add_argument('--sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'schema':
            schema = parse_record_v1(_read(args.source, 8192).decode('utf-8'))
            print(canonical_json_v1({'record': schema_document_v1(schema),
                                    'sha256': schema_sha256_v1(schema)}).decode(), end='')
            return 0
        if args.command == 'run':
            if args.output.exists():
                raise ValueError('output directory already exists')
            schema = parse_record_v1(_read(args.source, 8192).decode('utf-8'))
            config = _json(args.config)
            if (type(config) is not dict or set(config) != {'shape', 'tile_shape', 'max_blocks', 'layout'}
                    or type(config['shape']) is not list or type(config['tile_shape']) is not list):
                raise ValueError('invalid sparse config')
            spec = SparseSpecV1(schema, tuple(config['shape']), tuple(config['tile_shape']),
                                config['max_blocks'], config['layout'])
            ops = _json(args.operations)
            if type(ops) is not list:
                raise ValueError('operations must be an array')
            data = create_replay_v1(spec, tuple(ops))
            pin = hashlib.sha256(data).hexdigest()
        else:
            data, pin = _read(args.replay), args.sha256
        field = replay_sparse_v1(data, pin)
        snapshot = dump_sparse_v1(field)
        report = {'status': 'PASS', 'backend': 'CPU_REFERENCE', 'replay_sha256': pin,
                  'snapshot_sha256': hashlib.sha256(snapshot).hexdigest(),
                  'active_coordinates': active_coordinates_v1(field),
                  'native_execution': 'NOT_RUN', 'performance': 'NOT_QUALIFIED'}
        if args.command == 'run':
            args.output.mkdir(parents=True, exist_ok=False)
            for name, content in (('replay.json', data), ('snapshot.json', snapshot),
                                   ('receipt.json', canonical_json_v1(report))):
                with (args.output / name).open('xb') as stream:
                    stream.write(content)
        print(canonical_json_v1(report).decode(), end='')
        return 0
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        parser.exit(2, f'relativity-fields: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
