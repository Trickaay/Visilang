"""Opt-in execution and replay tied to frozen pipeline intent and host selection.

Pins select content; they do not authenticate a person or grant source authority.
Existing v1 checking, execution and replay remain the trusted collaborators.
"""
from dataclasses import dataclass
import hashlib
import json
import re

from . import visilang_pipeline_intent_v1 as I, visilang_pipeline_frontend_v1 as F
from . import pipeline_contract_v1 as P, operation_contract_v1 as C, field_execution_v1 as E
from .record_fields_v1 import canonical_json_v1

REQUEST_SCHEMA = 'visilang.pipeline-run-request.v1'
CHECKED_SCHEMA = 'visilang.checked-pipeline-run.v1'
RECEIPT_SCHEMA = 'visilang.pipeline-run-receipt.v1'
REPLAY_SCHEMA = 'visilang.pipeline-run-replay.v1'
POLICY = 'PINNED_INTENT_AND_PIPELINE_V1'
MAX_REQUEST_BYTES = 48 * 1024 * 1024
MAX_REPLAY_BYTES = 144 * 1024 * 1024
MAX_CHECKED_BYTES = MAX_RECEIPT_BYTES = 32 * 1024
PIN_FIELDS = frozenset(('candidate_source_sha256','ast_sha256','intent_sha256',
    'bindings_sha256','catalog_sha256','pipeline_sha256','input_sha256'))


class RunErrorV1(ValueError):
    def __init__(self, code, message, path='/'):
        self.code, self.path = code, path
        self.diagnostic = {'code':code,'path':path,'message':message}
        super().__init__(f'{code} at {path}: {message}')


@dataclass(frozen=True, slots=True)
class PipelineRunRequestV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class CheckedPipelineRunV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class PipelineRunResultV1:
    output: object
    output_snapshot: bytes
    receipt: bytes
    replay: bytes
    pipeline_receipt: bytes
    pipeline_replay: bytes


def _require(ok, code, message, path='/'):
    if not ok:
        raise RunErrorV1(code, message, path)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _bytes(data, limit):
    _require(type(data) is bytes and len(data) <= limit, 'INVALID_DOCUMENT', 'bounded exact bytes required')
    return data


def _pin(data, expected, name):
    _require(_digest(expected) and _sha(data) == expected, 'PIN_MISMATCH', 'differs from retained host pin', '/'+name)


def _json(data, limit):
    _bytes(data, limit)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'INVALID_DOCUMENT', 'duplicate JSON key')
            result[key] = value
        return result
    try:
        doc = json.loads(data.decode('utf-8'), object_pairs_hook=unique)
        _require(type(doc) is dict and canonical_json_v1(doc) == data,
                 'INVALID_DOCUMENT', 'canonical JSON object required')
        return doc
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('INVALID_DOCUMENT', 'invalid canonical document') from exc


def _fields(doc, keys):
    _require(type(doc) is dict and set(doc) == set(keys), 'INVALID_DOCUMENT', 'exact field inventory required')


def _budget(value):
    _require(type(value) is int and 0 <= value <= E.MAX_STEPS, 'BUDGET_DENIED', 'bounded exact integer budget required')


def load_run_request_v1(data):
    """Load a strict, bounded request. Full semantic checks occur at preflight."""
    doc = _json(data, MAX_REQUEST_BYTES)
    _fields(doc, ('schema','policy','request_id','max_steps','candidate_source','intent','bindings','catalog','pins'))
    _require(doc['schema'] == REQUEST_SCHEMA and doc['policy'] == POLICY,
             'INVALID_REQUEST', 'unsupported request version or policy')
    _require(type(doc['request_id']) is str and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_./-]{0,95}',doc['request_id']) is not None
        and '..' not in doc['request_id'].split('/'), 'INVALID_REQUEST', 'invalid bounded request identity')
    _budget(doc['max_steps'])
    _fields(doc['pins'], PIN_FIELDS)
    _require(all(_digest(pin) for pin in doc['pins'].values()), 'INVALID_REQUEST', 'invalid content identities')
    _require(type(doc['candidate_source']) is str, 'INVALID_REQUEST', 'original source string required')
    try:
        _bytes(doc['candidate_source'].encode('utf-8'), F.MAX_SOURCE_BYTES)
        for key, limit in (('intent',I.MAX_INTENT_BYTES),('bindings',F.MAX_BINDINGS_BYTES),('catalog',C.CATALOG_LIMIT)):
            _require(type(doc[key]) is dict, 'INVALID_REQUEST', 'embedded object required', '/'+key)
            _bytes(canonical_json_v1(doc[key]), limit)
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('INVALID_REQUEST', 'invalid embedded request data') from exc
    return PipelineRunRequestV1(data)


def request_sha256_v1(request):
    _require(type(request) is PipelineRunRequestV1, 'INVALID_REQUEST', 'exact run request required')
    return _sha(load_run_request_v1(request.document).document)


def _compile_evidence(compiled, bindings, identities, pipeline_doc, contexts, plan, runtime_pins):
    """Bind compiler evidence before it can enter a checked request or any run."""
    source = json.loads(compiled.ast.document)
    host = json.loads(bindings.document)
    def index(name, rows):
        matches = [i for i,row in enumerate(rows) if F._ref(row['name'],'/bindings') == name]
        _require(len(matches) == 1,'EVIDENCE_MISMATCH','compile receipt reference is not uniquely bound')
        return matches[0]
    snapshots = []
    for i,name in enumerate(source['snapshots']):
        selected = index(name,host['snapshots'])
        digest = _sha(canonical_json_v1(host['snapshots'][selected]['snapshot']))
        _require(digest == _sha(canonical_json_v1(pipeline_doc['snapshots'][i])),
                 'EVIDENCE_MISMATCH','compiled snapshot differs from selected host binding')
        snapshots.append({'reference':name,'binding_index':selected,'sha256':digest})
    compile_plan = (plan if runtime_pins['max_steps'] == source['max_steps'] else
        P.check_pipeline_v1(compiled.pipeline,**dict(runtime_pins,max_steps=source['max_steps'])))
    expected = canonical_json_v1({'schema':'visilang.pipeline-compile-receipt.v1','frontend_version':'1',
        'status':'CANDIDATE','execution':'NOT_RUN','confirmation':'UNCONFIRMED',
        'source_authority':'NOT_GRANTED','formal_proof':'NOT_PROVED',
        'raw_source_sha256':identities['candidate_source_sha256'],'ast_sha256':identities['ast_sha256'],
        'bindings_sha256':identities['bindings_sha256'],'catalog_sha256':identities['catalog_sha256'],
        'pipeline_sha256':identities['pipeline_sha256'],'composition_check_sha256':_sha(compile_plan.document),
        'schema_sha256':contexts[0][0].schema_sha256,'schema_binding_index':index(source['record'],host['schemas']),
        'snapshots':snapshots,'stage_count':len(contexts),'checks':'COMPOSITION_CHECKED_WITHOUT_EXECUTION'})
    _require(type(compiled.receipt) is bytes and compiled.receipt == expected,
             'EVIDENCE_MISMATCH','compile receipt inventory, identities or qualification differs')


def _resolve(raw, intent, bindings, catalog, *, expected_intent_sha256,
             expected_bindings_sha256, expected_catalog_sha256, max_steps):
    _budget(max_steps)
    _require(type(intent) is I.PipelineIntentV1 and type(bindings) is F.HostBindingsV1,
             'INVALID_REQUEST', 'exact intent and host bindings required')
    _bytes(raw, F.MAX_SOURCE_BYTES)
    _pin(_bytes(intent.document,I.MAX_INTENT_BYTES), expected_intent_sha256, 'intent')
    _pin(_bytes(bindings.document,F.MAX_BINDINGS_BYTES), expected_bindings_sha256, 'bindings')
    catalog_bytes = C.catalog_bytes_v1(catalog)
    _pin(catalog_bytes, expected_catalog_sha256, 'catalog')
    hosts = dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=expected_bindings_sha256,
                 expected_catalog_sha256=expected_catalog_sha256)
    report = I.check_intent_v1(raw, intent=intent, expected_intent_sha256=expected_intent_sha256, **hosts)
    I.render_report_v1(report)  # Validate saved-view shape and qualification flags too.
    report_doc = json.loads(report.document)
    _require(report_doc['status'] == 'MATCH', 'INTENT_DENIED', 'fresh intent result is '+report_doc['status'])
    ast = F.parse_source_v1(raw)
    compiled = F.compile_source_v1(raw, **hosts)
    _require(type(compiled) is F.CompiledPipelineV1 and compiled.raw_source == raw
        and type(compiled.ast) is F.PipelineSourceV1 and compiled.ast.document == ast.document,
        'IDENTITY_MISMATCH', 'compiled source differs from frozen candidate')
    pipeline_pin = P.pipeline_sha256_v1(compiled.pipeline)
    intent_doc = json.loads(I.load_intent_v1(intent.document).document)
    _require(canonical_json_v1(intent_doc['requirements_ast']) == ast.document
        and intent_doc['pipeline_sha256'] == pipeline_pin,
        'IDENTITY_MISMATCH', 'compiled candidate differs from frozen requirements')
    pipeline_doc = json.loads(compiled.pipeline.document)
    identities = dict(candidate_source_sha256=_sha(raw), ast_sha256=_sha(ast.document),
        intent_sha256=expected_intent_sha256,bindings_sha256=expected_bindings_sha256,
        catalog_sha256=expected_catalog_sha256,pipeline_sha256=pipeline_pin,
        input_sha256=pipeline_doc['stages'][0]['input_sha256'])
    for report_key, pin_key in (('candidate_source_sha256','candidate_source_sha256'),('candidate_ast_sha256','ast_sha256'),
        ('candidate_pipeline_sha256','pipeline_sha256'),('intent_sha256','intent_sha256'),
        ('bindings_sha256','bindings_sha256'),('catalog_sha256','catalog_sha256')):
        _require(report_doc[report_key] == identities[pin_key], 'IDENTITY_MISMATCH', 'intent result binds different inputs')
    _require(report_doc['candidate_compile_receipt_sha256'] == _sha(compiled.receipt),
             'IDENTITY_MISMATCH', 'fresh candidate compilation differs from intent check')
    runtime_pins = dict(catalog=catalog,expected_pipeline_sha256=pipeline_pin,
        expected_catalog_sha256=expected_catalog_sha256,expected_input_sha256=identities['input_sha256'],max_steps=max_steps)
    # Reuse the existing versioned non-executing validators and their stage
    # contexts for receipt/replay preflight. No arithmetic is implemented here.
    pipeline_doc, contexts, plan = P._check(compiled.pipeline, **runtime_pins)
    _compile_evidence(compiled,bindings,identities,pipeline_doc,contexts,plan,runtime_pins)
    return identities, compiled, report, pipeline_doc, contexts, plan, runtime_pins


def draft_run_request_v1(candidate, *, request_id, max_steps, intent, bindings, catalog,
                         expected_intent_sha256, expected_bindings_sha256, expected_catalog_sha256):
    """Freeze a matching candidate; drafting is not a request to execute it."""
    try:
        identities, *_ = _resolve(candidate,intent,bindings,catalog,max_steps=max_steps,
            expected_intent_sha256=expected_intent_sha256,expected_bindings_sha256=expected_bindings_sha256,
            expected_catalog_sha256=expected_catalog_sha256)
        return load_run_request_v1(canonical_json_v1({'schema':REQUEST_SCHEMA,'policy':POLICY,
            'request_id':request_id,'max_steps':max_steps,'candidate_source':candidate.decode('utf-8'),
            'intent':json.loads(intent.document),'bindings':json.loads(bindings.document),
            'catalog':json.loads(C.catalog_bytes_v1(catalog)),'pins':identities}))
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('INVALID_REQUEST', 'draft requirements or host inputs rejected') from exc


def _preflight(request, expected_request_sha256):
    _require(type(request) is PipelineRunRequestV1, 'INVALID_REQUEST', 'exact run request required')
    _pin(_bytes(request.document,MAX_REQUEST_BYTES), expected_request_sha256, 'request')
    doc = _json(load_run_request_v1(request.document).document, MAX_REQUEST_BYTES)
    raw, pins = doc['candidate_source'].encode('utf-8'), doc['pins']
    _pin(raw, pins['candidate_source_sha256'], 'candidate_source')
    _pin(F.parse_source_v1(raw).document, pins['ast_sha256'], 'ast')
    resolved = _resolve(raw,I.PipelineIntentV1(canonical_json_v1(doc['intent'])),
        F.HostBindingsV1(canonical_json_v1(doc['bindings'])),C.load_catalog_v1(canonical_json_v1(doc['catalog'])),
        expected_intent_sha256=pins['intent_sha256'],expected_bindings_sha256=pins['bindings_sha256'],
        expected_catalog_sha256=pins['catalog_sha256'],max_steps=doc['max_steps'])
    identities, compiled, report, pipeline_doc, contexts, plan, runtime_pins = resolved
    _require(canonical_json_v1(identities) == canonical_json_v1(pins), 'IDENTITY_MISMATCH', 'request identities differ from fresh lowering')
    checked = CheckedPipelineRunV1(_bytes(canonical_json_v1({'schema':CHECKED_SCHEMA,'status':'RUN_REQUEST_CHECKED',
        'execution':'NOT_RUN','source_authority':'NOT_GRANTED','formal_proof':'NOT_PROVED',
        'natural_language_intent':'NOT_ESTABLISHED','expected_values_correctness':'NOT_ESTABLISHED',
        'intent_status':'MATCH','request_sha256':expected_request_sha256,'pins':identities,
        'max_steps':doc['max_steps'],'intent_report_sha256':_sha(report.document),
        'compile_receipt_sha256':_sha(compiled.receipt),'pipeline_plan_sha256':_sha(plan.document)}),MAX_CHECKED_BYTES))
    return doc, checked, compiled, report, pipeline_doc, contexts, plan, runtime_pins


def check_run_request_v1(request, *, expected_request_sha256):
    try:
        return _preflight(request,expected_request_sha256)[1]
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('INVALID_REQUEST', 'request preflight failed') from exc


def _pipeline_evidence(data, context):
    doc, checked, compiled, report, pipeline_doc, stages, plan, runtime_pins = context
    packet = _json(data,P.MAX_REPLAY_BYTES)
    _fields(packet, ('schema','pipeline','catalog','checked_plan','stage_replays','receipt'))
    _require(packet['schema'] == 'relativity.pipeline-execution-replay/v1'
        and canonical_json_v1(packet['pipeline']) == compiled.pipeline.document
        and canonical_json_v1(packet['catalog']) == C.catalog_bytes_v1(runtime_pins['catalog'])
        and canonical_json_v1(packet['checked_plan']) == plan.document,
        'EVIDENCE_MISMATCH', 'pipeline replay differs from freshly checked request')
    _require(type(packet['stage_replays']) is list and len(packet['stage_replays']) == len(stages),
             'EVIDENCE_MISMATCH', 'ordered stage replay inventory differs')
    links = []
    for i,(stage,stage_packet) in enumerate(zip(stages,packet['stage_replays'])):
        P._stage_packet(stage_packet,stage,pipeline_doc['stages'][i]['output_sha256'],runtime_pins['catalog'])
        links.append({'index':i,'receipt_sha256':_sha(canonical_json_v1(stage_packet['receipt'])),
                      'replay_sha256':_sha(canonical_json_v1(stage_packet))})
    expected = canonical_json_v1({'schema':'relativity.pipeline-execution-receipt/v1','status':'PASS',
        'pipeline_sha256':doc['pins']['pipeline_sha256'],'catalog_sha256':doc['pins']['catalog_sha256'],
        'checked_plan_sha256':_sha(plan.document),'input_sha256':doc['pins']['input_sha256'],
        'output_sha256':pipeline_doc['stages'][-1]['output_sha256'],'stage_count':len(stages),
        'max_steps':doc['max_steps'],'required_steps':json.loads(plan.document)['required_steps'],'stages':links,
        'checks':'COMPOSITION_AND_STAGE_CHECKS_PASSED','formal_proof':'NOT_PROVED','source_authority':'NOT_GRANTED',
        'native_execution':'NOT_RUN','performance':'NOT_QUALIFIED'})
    _require(canonical_json_v1(packet['receipt']) == expected, 'EVIDENCE_MISMATCH', 'pipeline receipt differs from frozen execution bindings')
    return expected,packet


def _receipt(context, pipeline_receipt, pipeline_replay):
    doc, checked, compiled, report, pipeline_doc, stages, plan, runtime_pins = context
    return _bytes(canonical_json_v1({'schema':RECEIPT_SCHEMA,'status':'PASS','execution':'EXECUTED',
        'checks':'INTENT_AND_RUNTIME_CHECKS_PASSED','source_authority':'NOT_GRANTED','formal_proof':'NOT_PROVED',
        'natural_language_intent':'NOT_ESTABLISHED','native_execution':'NOT_RUN','performance':'NOT_QUALIFIED',
        'request_sha256':_sha(canonical_json_v1(doc)),'checked_run_sha256':_sha(checked.document),
        'intent_report_sha256':_sha(report.document),'compile_receipt_sha256':_sha(compiled.receipt),
        'pipeline_receipt_sha256':_sha(pipeline_receipt),'pipeline_replay_sha256':_sha(pipeline_replay),
        'pipeline_sha256':doc['pins']['pipeline_sha256'],'input_sha256':doc['pins']['input_sha256'],
        'output_sha256':pipeline_doc['stages'][-1]['output_sha256'],'max_steps':doc['max_steps']}),MAX_RECEIPT_BYTES)


def _result(context, result):
    doc, checked, compiled, report, pipeline_doc, stages, plan, runtime_pins = context
    _require(type(result) is P.PipelineExecutionResultV1, 'EVIDENCE_MISMATCH', 'exact existing execution result required')
    pipeline_receipt, packet = _pipeline_evidence(result.replay,context)
    _require(type(result.receipt) is bytes and result.receipt == pipeline_receipt,
             'EVIDENCE_MISMATCH', 'returned receipt differs from pipeline replay')
    expected_output = canonical_json_v1(pipeline_doc['snapshots'][-1])
    _require(type(result.output_snapshot) is bytes and result.output_snapshot == expected_output,
             'EVIDENCE_MISMATCH', 'returned output differs from frozen final state')
    returned = (E.prepare_records_v1(result.output,active_indices=tuple(c[0] for c in stages[0][0].coordinates))
                if pipeline_doc['mode'] == 'RECORDS' else E.prepare_sparse_v1(result.output))
    _require(returned.input_bytes == expected_output, 'EVIDENCE_MISMATCH', 'returned object differs from output snapshot')
    receipt = _receipt(context,result.receipt,result.replay)
    replay = _bytes(canonical_json_v1({'schema':REPLAY_SCHEMA,'request':doc,'checked_run':json.loads(checked.document),
        'intent_report':json.loads(report.document),'compile_receipt':json.loads(compiled.receipt),
        'pipeline_replay':packet,'receipt':json.loads(receipt)}),MAX_REPLAY_BYTES)
    return PipelineRunResultV1(result.output,result.output_snapshot,receipt,replay,result.receipt,result.replay)


def execute_run_request_v1(request, checked_run, *, expected_request_sha256):
    """Explicit host action; recheck the exact selected request before dispatch."""
    try:
        context = _preflight(request,expected_request_sha256)
        _require(type(checked_run) is CheckedPipelineRunV1
            and type(checked_run.document) is bytes and checked_run.document == context[1].document,
            'PLAN_MISMATCH', 'checked run differs from fresh preflight')
        result = P.execute_pipeline_v1(context[2].pipeline,context[6],**context[7])
        return _result(context,result)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('EXECUTION_FAILED', 'preflight or execution failed; no run result published') from exc


def replay_run_v1(data, expected_replay_sha256, *, expected_request_sha256):
    """Explicitly re-execute historical frozen inputs after checking every outer link."""
    try:
        _pin(_bytes(data,MAX_REPLAY_BYTES),expected_replay_sha256,'replay')
        packet = _json(data,MAX_REPLAY_BYTES)
        _fields(packet, ('schema','request','checked_run','intent_report','compile_receipt','pipeline_replay','receipt'))
        _require(packet['schema'] == REPLAY_SCHEMA,'INVALID_DOCUMENT','unsupported run replay schema')
        context = _preflight(PipelineRunRequestV1(canonical_json_v1(packet['request'])),expected_request_sha256)
        for key,expected in (('checked_run',context[1].document),('intent_report',context[3].document),('compile_receipt',context[2].receipt)):
            _require(canonical_json_v1(packet[key]) == expected,'EVIDENCE_MISMATCH','saved '+key+' differs from fresh checking')
        inner = canonical_json_v1(packet['pipeline_replay'])
        pipeline_receipt, _ = _pipeline_evidence(inner,context)
        _require(canonical_json_v1(packet['receipt']) == _receipt(context,pipeline_receipt,inner),
                 'EVIDENCE_MISMATCH','saved outer receipt does not bind the fresh chain')
        pins = {k:v for k,v in context[7].items() if k not in ('catalog','max_steps')}
        result = P.replay_pipeline_v1(inner,_sha(inner),**pins)
        _require(type(result) is P.PipelineExecutionResultV1 and result.replay == inner,
                 'EVIDENCE_MISMATCH','existing replay result differs from selected packet')
        wrapped = _result(context,result)
        _require(wrapped.replay == data,'EVIDENCE_MISMATCH','complete regenerated run replay differs')
        return wrapped
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, RunErrorV1):
            raise
        raise RunErrorV1('REPLAY_FAILED','run replay failed; no success result published') from exc
