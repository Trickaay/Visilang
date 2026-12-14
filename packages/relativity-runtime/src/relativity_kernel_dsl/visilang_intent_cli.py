"""Explicit offline CLI for capabilities, unconfirmed drafts and intent checks."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from . import source_registry as sources, visilang_frontend as frontend
from . import visilang_capabilities as capabilities
from .visilang_proposal import ProposalRequest
from .visilang_intent import IntentSpec, draft_intent, check_intent, MAX_INTENT_BYTES
from ._workbench_io import WorkbenchError, dumps, read_file, write_new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cap = sub.add_parser('capabilities', help='render one versioned capability description')
    cap.add_argument('--format', choices=('json','help','guidance'), default='json')
    draft = sub.add_parser('draft', help='write an UNCONFIRMED requirement record for host review')
    draft.add_argument('--program', type=Path, required=True)
    draft.add_argument('--output', type=Path, required=True)
    check = sub.add_parser('check', help='compare a raw proposal to separately host-pinned requirements')
    check.add_argument('--proposal', type=Path, required=True)
    check.add_argument('--source-root', type=Path, required=True)
    check.add_argument('--intent', type=Path)
    check.add_argument('--intent-sha256', help='independently retained canonical intent digest; never model-supplied')
    check.add_argument('--output', type=Path)
    for command in (draft,check):
        command.add_argument('--request', type=Path, required=True)
        command.add_argument('--registry', type=Path, required=True)
        command.add_argument('--registry-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'capabilities':
            print(dumps(capabilities.describe_capabilities()) if args.format == 'json'
                  else capabilities.render_help() if args.format == 'help' else capabilities.render_guidance())
            return 0
        request = ProposalRequest.from_json(read_file(args.request))
        registry = sources.load_registry(read_file(args.registry), expected_sha256=args.registry_sha256)
        if args.command == 'draft':
            program = frontend.SourceProgram.from_json(read_file(args.program,MAX_INTENT_BYTES))
            intent = draft_intent(program,request,registry=registry)
            write_new(args.output,intent.to_json().encode('utf-8'))
            print(dumps({'status':'DRAFT_WRITTEN','confirmation':'UNCONFIRMED','execution':'NOT_RUN',
                         'intent_sha256':intent.sha256,'output':str(args.output)}))
            return 0
        result = check_intent(read_file(args.proposal,65536),request,registry=registry,source_root=args.source_root,
                             intent=read_file(args.intent,MAX_INTENT_BYTES) if args.intent else None,
                             expected_intent_sha256=args.intent_sha256)
        raw = dumps(result)
        if args.output is not None:
            write_new(args.output,raw.encode('utf-8'))
        print(raw)
        return (0 if result['status'] in ('MATCH','CORRECT_ABSTENTION') else
                3 if result['status'] == 'UNCONFIRMED' else
                2 if result['status'] in ('INVALID_INTENT','OPERATIONAL_FAILURE') else 1)
    except (WorkbenchError,frontend.FrontendError,OSError,TypeError,ValueError) as exc:
        from .visilang_proposal import _diagnostic
        print(dumps({'status':'ERROR','execution':'NOT_RUN','diagnostic':_diagnostic(exc)}),file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
