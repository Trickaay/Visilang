"""Offline VisiLang workbench command line; no implicit execution or writes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import sys

from . import source_registry as registry_api
from . import visilang_frontend as frontend
from . import visilang_workbench as workbench
from ._workbench_io import WorkbenchError, digest, dumps, read_file, write_new
from .structured_runtime import StructuredRuntimeError


_SOURCE_LIMIT = 1024 * 1024
_BUNDLE_LIMIT = 32 * 1024 * 1024


class _UsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


def _parser():
    parser = _Parser(prog='relativity-visilang', description='Offline VisiLang inspection, exact evaluation and replay')
    commands = parser.add_subparsers(dest='command', required=True, parser_class=_Parser)
    inspect = commands.add_parser('inspect', help='inspect a source document without resolving or evaluating')
    inspect.add_argument('source')
    token = commands.add_parser('inspect-token', help='inspect one declaration without resolving or evaluating')
    token.add_argument('token')
    for command in ('resolve', 'verify-sources', 'compile', 'evaluate'):
        sub = commands.add_parser(command)
        if command != 'verify-sources':
            sub.add_argument('source')
        sub.add_argument('--registry', required=True)
        sub.add_argument('--registry-sha256', required=True,
                         help='expected registry digest retained independently by the host')
        if command != 'resolve':
            sub.add_argument('--source-root', required=True)
        if command == 'evaluate':
            sub.add_argument('--bundle', help='save replay inputs to a new file; never replace an existing path')
    replay = commands.add_parser('replay', help='verify and rerun saved inputs; optionally check current sources')
    replay.add_argument('bundle')
    replay.add_argument('--bundle-sha256', required=True)
    replay.add_argument('--registry-sha256', required=True)
    replay.add_argument('--source-root')
    return parser


def _emit(value, *, error=False):
    stream = sys.stderr if error else sys.stdout
    stream.write(dumps(value) + '\n')


def _run(args):
    command = args.command
    if command == 'inspect-token':
        parsed = frontend.parse_declaration(args.token)
        return {'schema': 'relativity.visilang-token-inspection/v1', 'status': 'PARSED',
                'surface': parsed.surface, 'mode': parsed.mode,
                'declaration': parsed.declaration.to_dict(),
                'safe': frontend.render_declaration(parsed.declaration)}
    if command == 'inspect':
        return workbench.inspect_source(read_file(args.source, _SOURCE_LIMIT))
    if command == 'replay':
        return workbench.replay_bundle(read_file(args.bundle, _BUNDLE_LIMIT),
            expected_sha256=args.bundle_sha256,
            expected_registry_sha256=args.registry_sha256, source_root=args.source_root)
    registry = registry_api.load_registry(read_file(args.registry, _SOURCE_LIMIT),
                                         expected_sha256=args.registry_sha256)
    if command == 'verify-sources':
        return registry_api.verify_sources(registry, args.source_root).report
    source = read_file(args.source, _SOURCE_LIMIT)
    if command == 'resolve':
        return workbench.resolve_source(source, registry=registry)
    if command == 'compile':
        return workbench.compile_registered(source, registry=registry, source_root=args.source_root)
    bundle = workbench.evaluate_registered(source, registry=registry, source_root=args.source_root)
    encoded = dumps(bundle).encode('utf-8')
    result = dict(workbench.evaluation_summary(bundle))
    result['bundle_sha256'] = digest(encoded)
    if args.bundle is not None:
        write_new(args.bundle, encoded)
        result['bundle_path'] = args.bundle
    return result


def main(argv=None):
    """Return 0 on success, 2 for input rejection or blocked resolution."""
    stage = 'cli'
    try:
        args = _parser().parse_args(argv)
        stage = args.command
        result = _run(args)
        _emit({**result, 'stage': stage})
        return 2 if result.get('status') == 'BLOCKED' else 0
    except _UsageError as exc:
        diagnostic = {'code': 'USAGE', 'message': str(exc), 'details': {}}
    except WorkbenchError as exc:
        diagnostic = {'code': exc.code, 'message': exc.message, 'details': exc.details}
    except frontend.FrontendError as exc:
        diagnostic = asdict(exc.diagnostic)
        diagnostic['candidates'] = list(exc.candidates)
    except StructuredRuntimeError as exc:
        diagnostic = asdict(exc.diagnostic)
    except OSError as exc:
        diagnostic = {'code': 'IO_ERROR', 'message': str(exc), 'details': {'errno': exc.errno}}
    _emit({'schema': 'relativity.visilang-cli-error/v1', 'status': 'ERROR',
           'stage': stage, 'diagnostic': diagnostic}, error=True)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
