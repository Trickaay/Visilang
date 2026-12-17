"""Freeze pipeline requirements or compare candidates without executing them."""
import argparse
import hashlib
import json
from pathlib import Path

from . import visilang_pipeline_intent_v1 as I, visilang_pipeline_frontend_v1 as F
from . import operation_contract_v1 as C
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
    for name in ('draft', 'check'):
        command = commands.add_parser(name)
        command.add_argument('source', type=Path)
        command.add_argument('--output', type=Path, required=True, help='new artifact directory')
        for kind in ('bindings', 'catalog'):
            command.add_argument('--'+kind, type=Path, required=True)
            command.add_argument('--'+kind+'-sha256', required=True, help='separately retained host pin')
        if name == 'check':
            command.add_argument('--intent', type=Path)
            command.add_argument('--intent-sha256', help='separately retained requirements pin; not approval')
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError('output directory already exists')
        raw = _read(args.source, F.MAX_SOURCE_BYTES)
        # The checker validates the bindings wrapper, including its separately supplied pin.
        bindings = F.HostBindingsV1(_read(args.bindings, F.MAX_BINDINGS_BYTES))
        catalog = C.load_catalog_v1(_read(args.catalog, C.CATALOG_LIMIT))
        hosts = dict(bindings=bindings, catalog=catalog,
                     expected_bindings_sha256=args.bindings_sha256, expected_catalog_sha256=args.catalog_sha256)
        if args.command == 'draft':
            intent = I.draft_intent_v1(raw, **hosts)
            summary = {'status':'DRAFT', 'confirmation':'UNCONFIRMED', 'execution':'NOT_RUN',
                       'source_authority':'NOT_GRANTED', 'intent_sha256':I.intent_sha256_v1(intent)}
            files = {'requirements-source.json':raw, 'intent.json':intent.document,
                     'draft-receipt.json':canonical_json_v1(summary)}
            exit_code = 0
        else:
            intent = I.PipelineIntentV1(_read(args.intent, I.MAX_INTENT_BYTES)) if args.intent else None
            report = I.check_intent_v1(raw, intent=intent, expected_intent_sha256=args.intent_sha256, **hosts)
            summary = json.loads(report.document)
            files = {'candidate-source.json':raw, 'report.json':report.document,
                     'comparison.txt':I.render_report_v1(report).encode('utf-8')}
            if intent is not None:
                files['intent.json'] = intent.document
            exit_code = {'MATCH':0, 'MISMATCH':1, 'UNCONFIRMED':3}.get(summary['status'], 2)
        files['manifest.json'] = canonical_json_v1({name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            with (args.output/name).open('xb') as stream:
                stream.write(data)
        print(canonical_json_v1(summary).decode('utf-8'), end='')
        return exit_code
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        diagnostic = getattr(exc, 'diagnostic', {'code':'INPUT_OR_IO_ERROR','message':str(exc)})
        parser.exit(2, canonical_json_v1({'status':'REJECTED','execution':'NOT_RUN','diagnostic':diagnostic}).decode('utf-8'))


if __name__ == '__main__':
    raise SystemExit(main())
