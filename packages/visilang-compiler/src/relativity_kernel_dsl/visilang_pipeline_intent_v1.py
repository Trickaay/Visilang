"""Non-executing comparison of pipeline candidates to host-pinned requirements."""
from dataclasses import dataclass
import hashlib
import json
import re

from . import visilang_pipeline_frontend_v1 as F, operation_contract_v1 as C, pipeline_contract_v1 as P
from .record_fields_v1 import canonical_json_v1

INTENT_SCHEMA = 'visilang.pipeline-intent.v1'
REPORT_SCHEMA = 'visilang.pipeline-intent-report.v1'
COMPARISON_POLICY = 'EXACT_CANONICAL_AST_AND_PIPELINE_V1'
MAX_INTENT_BYTES = 256 * 1024
MAX_REPORT_BYTES = 512 * 1024
MAX_DIFFERENCES = 128
STATUSES = ('MATCH','MISMATCH','UNCONFIRMED','INVALID_INTENT','INVALID_CANDIDATE','HOST_INPUT_FAILURE')


class IntentErrorV1(ValueError):
    def __init__(self, code, message, path='/'):
        self.code, self.path = code, path
        self.diagnostic = {'code': code, 'path': path, 'message': message}
        super().__init__(f'{code} at {path}: {message}')


@dataclass(frozen=True, slots=True)
class PipelineIntentV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class PipelineIntentReportV1:
    document: bytes


def _require(ok, code, message, path='/'):
    if not ok:
        raise IntentErrorV1(code, message, path)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pin(data, expected, path):
    _require(_digest(expected) and _sha(data) == expected, 'PIN_MISMATCH', 'differs from separately retained pin', path)


def _json(data, limit):
    _require(type(data) is bytes and len(data) <= limit, 'INVALID_DOCUMENT', 'bounded canonical bytes required')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'DUPLICATE_KEY', 'duplicate JSON key')
            result[key] = value
        return result
    try:
        doc = json.loads(data.decode('utf-8'), object_pairs_hook=unique)
        _require(type(doc) is dict and canonical_json_v1(doc) == data, 'INVALID_DOCUMENT', 'canonical JSON object required')
        return doc
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, IntentErrorV1):
            raise
        raise IntentErrorV1('INVALID_DOCUMENT', 'invalid canonical document') from exc


def load_intent_v1(data):
    doc = _json(data, MAX_INTENT_BYTES)
    _require(set(doc) == {'schema','comparison_policy','requirements_source','requirements_ast',
        'bindings_sha256','catalog_sha256','pipeline_sha256'}, 'INVALID_INTENT', 'intent inventory differs')
    _require(doc['schema'] == INTENT_SCHEMA and doc['comparison_policy'] == COMPARISON_POLICY,
             'INVALID_INTENT', 'unsupported intent version or comparison policy')
    _require(all(_digest(doc[k]) for k in ('bindings_sha256','catalog_sha256','pipeline_sha256')),
             'INVALID_INTENT', 'invalid required identity')
    _require(type(doc['requirements_source']) is str, 'INVALID_INTENT', 'raw requirements source required')
    try:
        raw = doc['requirements_source'].encode('utf-8')
        ast = F.parse_source_v1(raw)
        _require(ast.document == canonical_json_v1(doc['requirements_ast']),
                 'INVALID_INTENT', 'requirements AST differs from original source', '/requirements_ast')
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, IntentErrorV1):
            raise
        raise IntentErrorV1('INVALID_INTENT', 'invalid requirements source', '/requirements_source') from exc
    return PipelineIntentV1(data)


def intent_sha256_v1(intent):
    _require(type(intent) is PipelineIntentV1, 'INVALID_INTENT', 'exact intent required')
    return _sha(load_intent_v1(intent.document).document)


def _hosts(bindings, catalog, expected_bindings_sha256, expected_catalog_sha256):
    _require(type(bindings) is F.HostBindingsV1, 'INVALID_BINDINGS', 'exact pipeline host bindings required', '/bindings')
    F.load_bindings_v1(bindings.document, expected_bindings_sha256)
    data = C.catalog_bytes_v1(catalog)
    _pin(data, expected_catalog_sha256, '/catalog')
    return dict(bindings=bindings, catalog=catalog, expected_bindings_sha256=expected_bindings_sha256,
                expected_catalog_sha256=expected_catalog_sha256)


def _compile(raw, hosts):
    compiled = F.compile_source_v1(raw, **hosts)
    _require(type(compiled) is F.CompiledPipelineV1 and compiled.raw_source == raw
        and type(compiled.ast) is F.PipelineSourceV1
        and compiled.ast.document == F.parse_source_v1(raw).document,
        'COMPILE_INCONSISTENCY', 'compiler result does not bind the supplied source')
    P.pipeline_sha256_v1(compiled.pipeline)
    return compiled


def draft_intent_v1(requirements, *, bindings, catalog, expected_bindings_sha256, expected_catalog_sha256):
    """Freeze independently prepared requirements; this does not confirm them."""
    try:
        hosts = _hosts(bindings, catalog, expected_bindings_sha256, expected_catalog_sha256)
        compiled = _compile(requirements, hosts)
        return load_intent_v1(canonical_json_v1({'schema': INTENT_SCHEMA,
            'comparison_policy': COMPARISON_POLICY, 'requirements_source': requirements.decode('utf-8'),
            'requirements_ast': json.loads(compiled.ast.document),
            'bindings_sha256': expected_bindings_sha256, 'catalog_sha256': expected_catalog_sha256,
            'pipeline_sha256': P.pipeline_sha256_v1(compiled.pipeline)}))
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, IntentErrorV1):
            raise
        raise IntentErrorV1('DRAFT_REJECTED', 'requirements or host inputs cannot be checked') from exc


def _message(path):
    pieces = path.strip('/').split('/')
    if len(pieces) >= 3 and pieces[0] == 'stages' and pieces[1].isdigit():
        return f'Stage {int(pieces[1])+1}: {pieces[2]} changed'
    if len(pieces) >= 2 and pieces[0] == 'snapshots' and pieces[1].isdigit():
        return f'Snapshot reference {int(pieces[1])+1} changed'
    return {'max_steps':'Pipeline step budget changed','record':'Record reference changed',
            'pipeline_id':'Pipeline identity changed','stages':'Ordered stage list changed',
            'snapshots':'Snapshot reference list changed'}.get(pieces[0], 'Requirement changed')


def _differences(expected, actual):
    result = []
    def visit(left, right, path):
        # Canonical byte equality preserves numeric kinds and signed zero.
        if canonical_json_v1(left) == canonical_json_v1(right):
            return
        if type(left) is dict and type(right) is dict and set(left) == set(right):
            for key in sorted(left):
                visit(left[key], right[key], path+'/'+key.replace('~','~0').replace('/','~1'))
        elif type(left) is list and type(right) is list and len(left) == len(right):
            for i, (a,b) in enumerate(zip(left,right)):
                visit(a,b,path+'/'+str(i))
        else:
            _require(len(result) < MAX_DIFFERENCES, 'DIFFERENCE_LIMIT', 'comparison exceeds bounded difference inventory')
            result.append({'path':path or '/', 'expected':left, 'actual':right, 'message':_message(path)})
    visit(expected,actual,'')
    return result


def _base(candidate, binding_pin, catalog_pin):
    return {'schema':REPORT_SCHEMA, 'comparison_policy':COMPARISON_POLICY, 'status':'UNCONFIRMED',
        'confirmation':'UNCONFIRMED', 'execution':'NOT_RUN', 'source_authority':'NOT_GRANTED',
        'formal_proof':'NOT_PROVED', 'natural_language_intent':'NOT_ESTABLISHED',
        'expected_values_correctness':'NOT_ESTABLISHED',
        'bindings_sha256':binding_pin if _digest(binding_pin) else None,
        'catalog_sha256':catalog_pin if _digest(catalog_pin) else None,
        'intent_sha256':None, 'expected_source_sha256':None,
        'candidate_source_sha256':_sha(candidate) if type(candidate) is bytes and len(candidate)<=F.MAX_SOURCE_BYTES else None,
        'expected_ast_sha256':None, 'candidate_ast_sha256':None,
        'expected_pipeline_sha256':None, 'candidate_pipeline_sha256':None,
        'expected_compile_receipt_sha256':None, 'candidate_compile_receipt_sha256':None,
        'comparison':{'ast_equal':None,'pipeline_equal':None}, 'differences':[], 'diagnostics':[]}


def _finish(report):
    data = canonical_json_v1(report)
    _require(len(data) <= MAX_REPORT_BYTES, 'REPORT_LIMIT', 'comparison report exceeds byte budget')
    return PipelineIntentReportV1(data)


def _failure(report, status, phase, exc):
    report['status'] = status
    diagnostic = getattr(exc, 'diagnostic', None)
    report['diagnostics'] = [{'phase':phase, 'code':diagnostic['code'] if type(diagnostic) is dict else 'INPUT_REJECTED',
        'path':diagnostic.get('path','/') if type(diagnostic) is dict else '/',
        'message':diagnostic['message'] if type(diagnostic) is dict else 'input cannot be validated'}]
    return _finish(report)


def check_intent_v1(candidate, *, bindings, catalog, expected_bindings_sha256, expected_catalog_sha256,
                    intent=None, expected_intent_sha256=None):
    """Compare declarations only; MATCH neither authorizes nor executes a pipeline."""
    report = _base(candidate, expected_bindings_sha256, expected_catalog_sha256)
    try:
        hosts = _hosts(bindings, catalog, expected_bindings_sha256, expected_catalog_sha256)
    except (ValueError, TypeError, RecursionError) as exc:
        return _failure(report, 'HOST_INPUT_FAILURE', 'host_inputs', exc)
    expected = None
    try:
        if intent is None:
            _require(expected_intent_sha256 is None, 'MISSING_INTENT', 'pin supplied without requirements')
        else:
            _require(type(intent) is PipelineIntentV1, 'INVALID_INTENT', 'exact intent required')
            doc = _json(load_intent_v1(intent.document).document, MAX_INTENT_BYTES)
            if expected_intent_sha256 is not None:
                _pin(intent.document, expected_intent_sha256, '/intent')
            _require(doc['bindings_sha256'] == expected_bindings_sha256
                and doc['catalog_sha256'] == expected_catalog_sha256,
                'STALE_INTENT', 'requirements bind different host inputs')
            expected = _compile(doc['requirements_source'].encode('utf-8'), hosts)
            _require(expected.ast.document == canonical_json_v1(doc['requirements_ast'])
                and P.pipeline_sha256_v1(expected.pipeline) == doc['pipeline_sha256'],
                'INTENT_RECOMPILE_MISMATCH', 'fresh requirements lowering differs from frozen intent')
            report.update(intent_sha256=_sha(intent.document), expected_source_sha256=_sha(expected.raw_source),
                expected_ast_sha256=_sha(expected.ast.document), expected_pipeline_sha256=doc['pipeline_sha256'],
                expected_compile_receipt_sha256=_sha(expected.receipt))
            if expected_intent_sha256 is not None:
                report['confirmation'] = 'HOST_PIN_MATCHED'
    except (ValueError, TypeError, RecursionError) as exc:
        return _failure(report, 'INVALID_INTENT', 'requirements', exc)
    try:
        actual = _compile(candidate, hosts)
        report.update(candidate_ast_sha256=_sha(actual.ast.document),
            candidate_pipeline_sha256=P.pipeline_sha256_v1(actual.pipeline),
            candidate_compile_receipt_sha256=_sha(actual.receipt))
    except (ValueError, TypeError, RecursionError) as exc:
        return _failure(report, 'INVALID_CANDIDATE', 'candidate', exc)
    if report['confirmation'] != 'HOST_PIN_MATCHED':
        return _finish(report)
    report['comparison'] = {'ast_equal': expected.ast.document == actual.ast.document,
                            'pipeline_equal': expected.pipeline.document == actual.pipeline.document}
    report['differences'] = _differences(json.loads(expected.ast.document), json.loads(actual.ast.document))
    if not report['comparison']['pipeline_equal']:
        report['differences'].append({'path':'/lowered_pipeline_sha256',
            'expected':P.pipeline_sha256_v1(expected.pipeline), 'actual':P.pipeline_sha256_v1(actual.pipeline),
            'message':'Lowered pipeline identity changed'})
    report['status'] = 'MATCH' if all(report['comparison'].values()) else 'MISMATCH'
    return _finish(report)


def render_report_v1(report):
    """Render a saved report as a view, never as proof or execution permission."""
    _require(type(report) is PipelineIntentReportV1, 'INVALID_REPORT', 'exact report required')
    doc = _json(report.document, MAX_REPORT_BYTES)
    _require(set(doc) == set(_base(b'',None,None)) and doc['schema'] == REPORT_SCHEMA
        and doc['comparison_policy'] == COMPARISON_POLICY and doc['status'] in STATUSES
        and doc['confirmation'] in ('UNCONFIRMED','HOST_PIN_MATCHED')
        and doc['execution'] == 'NOT_RUN' and doc['source_authority'] == 'NOT_GRANTED'
        and doc['formal_proof'] == 'NOT_PROVED' and doc['natural_language_intent'] == 'NOT_ESTABLISHED'
        and doc['expected_values_correctness'] == 'NOT_ESTABLISHED',
        'INVALID_REPORT', 'report inventory or qualification differs')
    _require(type(doc['comparison']) is dict and set(doc['comparison']) == {'ast_equal','pipeline_equal'}
        and all(value is None or type(value) is bool for value in doc['comparison'].values())
        and type(doc['differences']) is list and len(doc['differences']) <= MAX_DIFFERENCES+1
        and type(doc['diagnostics']) is list and len(doc['diagnostics']) <= 1,
        'INVALID_REPORT', 'invalid bounded comparison details')
    for key in (k for k in doc if k.endswith('_sha256')):
        _require(doc[key] is None or _digest(doc[key]), 'INVALID_REPORT', 'invalid identity')
    compared = doc['status'] in ('MATCH','MISMATCH')
    if compared:
        _require(doc['confirmation'] == 'HOST_PIN_MATCHED' and not doc['diagnostics']
            and all(type(value) is bool for value in doc['comparison'].values())
            and all(doc[key] is not None for key in doc if key.endswith('_sha256')),
            'INVALID_REPORT', 'compared report lacks required identities or confirmation')
        _require(doc['comparison']['ast_equal'] == (doc['expected_ast_sha256'] == doc['candidate_ast_sha256'])
            and doc['comparison']['pipeline_equal'] == (doc['expected_pipeline_sha256'] == doc['candidate_pipeline_sha256']),
            'INVALID_REPORT', 'comparison differs from recorded identities')
        _require((doc['status'] == 'MATCH') == all(doc['comparison'].values())
            and (doc['status'] == 'MATCH') == (not doc['differences']),
            'INVALID_REPORT', 'comparison status is inconsistent')
    else:
        _require(all(value is None for value in doc['comparison'].values()) and not doc['differences'],
            'INVALID_REPORT', 'uncompared report contains comparison results')
        _require((doc['status'] == 'UNCONFIRMED') == (not doc['diagnostics']),
            'INVALID_REPORT', 'diagnostic status is inconsistent')
        if doc['status'] != 'INVALID_CANDIDATE':
            _require(doc['confirmation'] == 'UNCONFIRMED', 'INVALID_REPORT', 'unexpected confirmation')
    quote = lambda value: json.dumps(value,ensure_ascii=True,sort_keys=True,allow_nan=False,separators=(',',':'))
    lines = [f"Recorded pipeline intent result: {doc['status']}",
             'This saved report is a view, not independently verified evidence or execution authorization.',
             f"Requirement confirmation: {doc['confirmation']}",
             'Execution: NOT_RUN; source authority: NOT_GRANTED.',
             'Formal proof: NOT_PROVED; natural language intent: NOT_ESTABLISHED.',
             'Expected values correctness: NOT_ESTABLISHED.',
             'Comparison: '+quote(doc['comparison'])]
    for change in doc['differences']:
        _require(type(change) is dict and set(change) == {'path','expected','actual','message'}
            and type(change['path']) is str and type(change['message']) is str,
            'INVALID_REPORT', 'invalid difference record')
        # JSON quoting escapes terminal controls; this renderer returns plain text.
        lines.extend([quote(change['message'])+' at '+quote(change['path']),
                      '  expected: '+quote(change['expected']), '  actual:   '+quote(change['actual'])])
    for diagnostic in doc['diagnostics']:
        _require(type(diagnostic) is dict and set(diagnostic) == {'phase','code','path','message'}
            and all(type(x) is str for x in diagnostic.values()), 'INVALID_REPORT', 'invalid diagnostic record')
        lines.append('Diagnostic: '+quote(diagnostic))
    return '\n'.join(lines)+'\n'
