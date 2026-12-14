"""Inspect or compile inert VisiLang pipeline candidates; never execute."""
import argparse
import hashlib
import json
from pathlib import Path
from . import visilang_pipeline_frontend_v1 as F, operation_contract_v1 as C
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
    for name in ('inspect', 'compile'):
        command = commands.add_parser(name)
        command.add_argument('source', type=Path)
        command.add_argument('--output', type=Path, required=True)
        if name == 'compile':
            for kind in ('bindings', 'catalog'):
                command.add_argument('--'+kind, type=Path, required=True)
                command.add_argument('--'+kind+'-sha256', required=True, help='independently retained host pin')
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError('output directory already exists')
        raw = _read(args.source, F.MAX_SOURCE_BYTES)
        if args.command == 'inspect':
            ast = F.parse_source_v1(raw)
            summary = {'status': 'PARSED', 'execution': 'NOT_RUN', 'confirmation': 'UNCONFIRMED',
                       'source_authority': 'NOT_GRANTED'}
            files = {}
        else:
            bindings = F.load_bindings_v1(_read(args.bindings, F.MAX_BINDINGS_BYTES), args.bindings_sha256)
            catalog = C.load_catalog_v1(_read(args.catalog, C.CATALOG_LIMIT))
            compiled = F.compile_source_v1(raw, bindings=bindings, catalog=catalog,
                expected_bindings_sha256=args.bindings_sha256, expected_catalog_sha256=args.catalog_sha256)
            ast = compiled.ast
            summary = json.loads(compiled.receipt)
            files = {'pipeline.json': compiled.pipeline.document, 'compile-receipt.json': compiled.receipt}
        files.update({'raw-source.json': raw, 'ast.json': ast.document, 'canonical-source.json': F.render_source_v1(ast)})
        manifest = canonical_json_v1({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in {**files, 'manifest.json': manifest}.items():
            with (args.output/name).open('xb') as stream:
                stream.write(data)
        print(canonical_json_v1(summary).decode(), end='')
        return 0
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        diagnostic = exc.diagnostic if isinstance(exc, F.FrontendErrorV1) else {'code': 'INPUT_OR_IO_ERROR', 'message': str(exc)}
        parser.exit(2, canonical_json_v1({'status': 'REJECTED', 'execution': 'NOT_RUN', 'diagnostic': diagnostic}).decode())


if __name__ == '__main__':
    raise SystemExit(main())
