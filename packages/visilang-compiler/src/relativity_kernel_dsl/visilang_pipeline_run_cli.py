"""Explicit offline drafting, checking, execution and replay of pinned run requests."""
import argparse
import hashlib
import json
from pathlib import Path

from . import visilang_pipeline_run_v1 as R, visilang_pipeline_frontend_v1 as F
from . import visilang_pipeline_intent_v1 as I, operation_contract_v1 as C
from .record_fields_v1 import canonical_json_v1


def _read(path, limit):
    with path.open('rb') as stream:
        data=stream.read(limit+1)
    if len(data)>limit:
        raise ValueError('document exceeds byte limit')
    return data


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ('draft','check','execute','replay'):
        command=commands.add_parser(name)
        command.add_argument('input',type=Path)
        command.add_argument('--output',type=Path,required=True,help='new artifact directory')
        if name=='draft':
            for kind in ('intent','bindings','catalog'):
                command.add_argument('--'+kind,type=Path,required=True)
                command.add_argument('--'+kind+'-sha256',required=True,help='separately retained host pin')
            command.add_argument('--request-id',required=True)
            command.add_argument('--max-steps',type=int,required=True)
        else:
            command.add_argument('--request-sha256',required=True,help='separately retained host request pin')
        if name=='execute':command.add_argument('--plan',type=Path,required=True)
        if name=='replay':command.add_argument('--replay-sha256',required=True)
    args=parser.parse_args(argv)
    execution='NOT_RUN'
    try:
        if args.output.exists():raise ValueError('output directory already exists')
        if args.command=='draft':
            request=R.draft_run_request_v1(_read(args.input,F.MAX_SOURCE_BYTES),request_id=args.request_id,max_steps=args.max_steps,
                intent=I.PipelineIntentV1(_read(args.intent,I.MAX_INTENT_BYTES)),
                bindings=F.HostBindingsV1(_read(args.bindings,F.MAX_BINDINGS_BYTES)),
                catalog=C.load_catalog_v1(_read(args.catalog,C.CATALOG_LIMIT)),expected_intent_sha256=args.intent_sha256,
                expected_bindings_sha256=args.bindings_sha256,expected_catalog_sha256=args.catalog_sha256)
            summary={'status':'DRAFT','execution':'NOT_RUN','source_authority':'NOT_GRANTED',
                     'request_sha256':R.request_sha256_v1(request)}
            files={'request.json':request.document,'draft-receipt.json':canonical_json_v1(summary)}
        elif args.command=='replay':
            raw=_read(args.input,R.MAX_REPLAY_BYTES)
            execution='ATTEMPTED'
            result=R.replay_run_v1(raw,args.replay_sha256,expected_request_sha256=args.request_sha256)
        else:
            request=R.load_run_request_v1(_read(args.input,R.MAX_REQUEST_BYTES))
            if args.command=='check':
                checked=R.check_run_request_v1(request,expected_request_sha256=args.request_sha256)
                files={'request.json':request.document,'checked-run.json':checked.document}
                summary=json.loads(checked.document)
            else:
                checked=R.CheckedPipelineRunV1(_read(args.plan,R.MAX_CHECKED_BYTES))
                execution='ATTEMPTED'
                result=R.execute_run_request_v1(request,checked,expected_request_sha256=args.request_sha256)
        if args.command in ('execute','replay'):
            execution='EXECUTED'
            files={'output.json':result.output_snapshot,'receipt.json':result.receipt,'replay.json':result.replay,
                   'pipeline-receipt.json':result.pipeline_receipt,'pipeline-replay.json':result.pipeline_replay}
            summary=json.loads(result.receipt)
            summary['replay_sha256']=hashlib.sha256(result.replay).hexdigest()
        files['manifest.json']=canonical_json_v1({name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
        args.output.mkdir(parents=True,exist_ok=False)
        for name,data in files.items():
            with (args.output/name).open('xb') as stream:stream.write(data)
        print(canonical_json_v1(summary).decode('utf-8'),end='')
        return 0
    except (ValueError,TypeError,OSError,RecursionError) as exc:
        diagnostic=getattr(exc,'diagnostic',{'code':'INPUT_OR_IO_ERROR','message':str(exc)})
        parser.exit(2,canonical_json_v1({'status':'REJECTED','execution':execution,
            'source_authority':'NOT_GRANTED','diagnostic':diagnostic}).decode('utf-8'))


if __name__=='__main__':
    raise SystemExit(main())
