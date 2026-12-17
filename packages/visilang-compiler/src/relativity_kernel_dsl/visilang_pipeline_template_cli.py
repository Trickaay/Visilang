"""Inspect or instantiate typed pipeline templates without execution."""
import argparse
import hashlib
import json
from pathlib import Path

from . import visilang_pipeline_template_v1 as T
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
    for name in ('inspect','instantiate'):
        command = commands.add_parser(name)
        command.add_argument('template', type=Path)
        command.add_argument('--output', type=Path, required=True)
        if name == 'instantiate':
            command.add_argument('--template-sha256', required=True)
            for kind in ('arguments','bindings','catalog'):
                command.add_argument('--'+kind, type=Path, required=True)
                command.add_argument('--'+kind+'-sha256', required=True, help='independently retained content pin')
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError('output already exists')
        template = _read(args.template, T.MAX_TEMPLATE_BYTES)
        if args.command == 'inspect':
            parsed = T.parse_template_v1(template)
            files = {'template.json':template, 'canonical-template.json':parsed.document}
            summary = dict(status='PARSED', execution='NOT_RUN', confirmation='UNCONFIRMED',
                           source_authority='NOT_GRANTED', formal_proof='NOT_PROVED')
        else:
            arguments = _read(args.arguments, T.MAX_ARGUMENTS_BYTES)
            bindings = F.load_bindings_v1(_read(args.bindings, F.MAX_BINDINGS_BYTES), args.bindings_sha256)
            catalog_raw = _read(args.catalog, C.CATALOG_LIMIT)
            result = T.instantiate_template_v1(template, arguments,
                expected_template_sha256=args.template_sha256, expected_arguments_sha256=args.arguments_sha256,
                bindings=bindings, catalog=C.load_catalog_v1(catalog_raw),
                expected_bindings_sha256=args.bindings_sha256, expected_catalog_sha256=args.catalog_sha256)
            files = {'template.json':template, 'arguments.json':arguments,
                'canonical-template.json':result.template.document,
                'canonical-arguments.json':result.arguments.document, 'source.json':result.source,
                'ast.json':result.compiled.ast.document, 'pipeline.json':result.compiled.pipeline.document,
                'compile-receipt.json':result.compiled.receipt, 'instantiation.json':result.manifest,
                'bindings.json':bindings.document, 'catalog.json':catalog_raw}
            summary = json.loads(result.manifest)
        files['manifest.json'] = canonical_json_v1({name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            with (args.output/name).open('xb') as stream:
                stream.write(data)
        print(canonical_json_v1(summary).decode(), end='')
        return 0
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        diagnostic = exc.diagnostic if isinstance(exc, (T.TemplateErrorV1,F.FrontendErrorV1)) else {
            'code':'INPUT_OR_IO_ERROR', 'path':'/', 'message':str(exc)}
        parser.exit(2, canonical_json_v1({'status':'REJECTED', 'execution':'NOT_RUN', 'diagnostic':diagnostic}).decode())


if __name__ == '__main__':
    raise SystemExit(main())
