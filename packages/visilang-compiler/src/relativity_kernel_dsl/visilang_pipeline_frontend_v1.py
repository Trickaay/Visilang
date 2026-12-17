"""Inert declaration frontend for the separate layout32 pipeline profile.

Host-pinned bindings are data, never TVA source admission or execution approval.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re

from . import visilang_frontend as V, field_execution_v1 as E
from . import operation_contract_v1 as C, pipeline_contract_v1 as P
from .record_fields_v1 import (RecordSchemaV1, canonical_json_v1,
    schema_document_v1, schema_from_document_v1, schema_sha256_v1)

SOURCE_SCHEMA = 'visilang.pipeline-source.v1'
AST_SCHEMA = 'visilang.pipeline-ast.v1'
BINDINGS_SCHEMA = 'visilang.pipeline-bindings.v1'
MAX_SOURCE_BYTES = 64 * 1024
MAX_BINDINGS_BYTES = 40 * 1024 * 1024
MAX_BINDINGS = 32


class FrontendErrorV1(ValueError):
    def __init__(self, code, message, path='/', *, line=None, column=None):
        self.code, self.path = code, path
        self.diagnostic = {'code': code, 'path': path, 'message': message, 'line': line, 'column': column}
        super().__init__(f'{code} at {path}: {message}')


@dataclass(frozen=True, slots=True)
class HostBindingsV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class PipelineSourceV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class CompiledPipelineV1:
    raw_source: bytes
    ast: PipelineSourceV1
    pipeline: P.PipelineContractV1
    receipt: bytes


def _require(ok, code, message, path='/'):
    if not ok:
        raise FrontendErrorV1(code, message, path)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _pin(data, expected, path):
    _require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected) is not None
        and _sha(data) == expected, 'PIN_MISMATCH', 'differs from independently retained host pin', path)


def _json(data, limit, *, canonical=False):
    _require(type(data) is bytes and len(data) <= limit, 'INVALID_DOCUMENT', 'bounded exact UTF-8 bytes required')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'DUPLICATE_KEY', 'duplicate JSON object key')
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError('nonfinite JSON number')
    try:
        doc = json.loads(data.decode('utf-8'), object_pairs_hook=unique, parse_constant=nonfinite)
        _require(type(doc) is dict, 'INVALID_DOCUMENT', 'JSON object required')
        encoded = canonical_json_v1(doc)
        _require(len(encoded) <= limit and (not canonical or encoded == data),
                 'INVALID_DOCUMENT', 'document exceeds bounds or is not canonical')
        return doc
    except json.JSONDecodeError as exc:
        raise FrontendErrorV1('INVALID_JSON', 'invalid JSON syntax', line=exc.lineno, column=exc.colno) from exc
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, FrontendErrorV1):
            raise
        raise FrontendErrorV1('INVALID_DOCUMENT', 'invalid bounded JSON document') from exc


def _fields(doc, expected, path):
    _require(type(doc) is dict and set(doc) == set(expected), 'INVALID_FIELDS', 'exact field inventory required', path)


def _label(value, path):
    _require(type(value) is str and value and value.isprintable() and len(value.encode('utf-8')) <= 128,
             'INVALID_LABEL', 'nonempty printable host identity required', path)


def _ref(value, path):
    _require(type(value) is str, 'INVALID_REFERENCE', 'lexical name must be a string', path)
    try:
        return V.render_declaration(V.parse_declaration(value).declaration, mode='safe')
    except (ValueError, TypeError) as exc:
        raise FrontendErrorV1('INVALID_REFERENCE', 'invalid VisiLang lexical declaration', path) from exc


def _budget(value, path):
    _require(type(value) is int and 0 <= value <= E.MAX_STEPS, 'INVALID_BUDGET', 'bounded exact integer required', path)


def _source(doc):
    _fields(doc, ('schema','pipeline_id','profile','bindings','record','snapshots','max_steps','stages'), '/')
    _require(doc['schema'] == SOURCE_SCHEMA, 'UNSUPPORTED_PROFILE', 'expected pipeline source v1', '/schema')
    _require(doc['profile'] == 'layout32-v1', 'UNSUPPORTED_PROFILE', 'only layout32-v1 is supported', '/profile')
    _require(type(doc['pipeline_id']) is str and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_./-]{0,95}', doc['pipeline_id']) is not None
        and '..' not in doc['pipeline_id'].split('/'), 'INVALID_ID', 'invalid bounded pipeline identity', '/pipeline_id')
    _fields(doc['bindings'], ('id','revision'), '/bindings')
    for key, value in doc['bindings'].items():
        _label(value, '/bindings/'+key)
    _budget(doc['max_steps'], '/max_steps')
    stages = doc['stages']
    _require(type(stages) is list and 1 <= len(stages) <= P.MAX_STAGES,
             'STAGE_LIMIT', 'one to eight ordered stages required', '/stages')
    _require(type(doc['snapshots']) is list and len(doc['snapshots']) == len(stages)+1,
             'SNAPSHOT_COUNT', 'N+1 frozen snapshot references required', '/snapshots')
    ids = set()
    for i, stage in enumerate(stages):
        path = f'/stages/{i}'
        _fields(stage, ('id','operation','member','dtype','operand','max_steps'), path)
        name = stage['id']
        _require(type(name) is str and re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,31}', name) is not None
            and name not in ids and len(doc['pipeline_id']+'/'+name) <= 128,
            'INVALID_STAGE_ID', 'unique bounded stage identity required', path+'/id')
        ids.add(name)
        _require(stage['operation'] == 'CHECKED_ADD_CONSTANT_V1', 'UNSUPPORTED_OPERATION', 'only checked scalar addition is supported', path+'/operation')
        _require(type(stage['member']) is str and re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,63}', stage['member']) is not None,
                 'INVALID_MEMBER', 'exact bounded record member name required', path+'/member')
        _require(stage['dtype'] in ('i32','u32','f32'), 'UNSUPPORTED_TYPE', 'only i32/u32/f32 scalar operands are supported', path+'/dtype')
        value, dtype = stage['operand'], stage['dtype']
        _require((type(value) is float and math.isfinite(value)) if dtype == 'f32' else type(value) is int,
                 'INVALID_OPERAND', 'operand must have the declared exact numeric kind', path+'/operand')
        if dtype != 'f32':
            low, high = (-2**31, 2**31-1) if dtype == 'i32' else (0, 2**32-1)
            _require(low <= value <= high, 'INVALID_OPERAND', 'integer operand outside declared width', path+'/operand')
        _budget(stage['max_steps'], path+'/max_steps')
    _require(sum(stage['max_steps'] for stage in stages) <= doc['max_steps'],
             'AGGREGATE_BUDGET', 'stage allocations exceed pipeline ceiling', '/max_steps')
    return dict(doc, schema=AST_SCHEMA, record=_ref(doc['record'], '/record'),
                snapshots=[_ref(name, f'/snapshots/{i}') for i, name in enumerate(doc['snapshots'])])


def parse_source_v1(raw):
    return PipelineSourceV1(canonical_json_v1(_source(_json(raw, MAX_SOURCE_BYTES))))


def render_source_v1(ast):
    _require(type(ast) is PipelineSourceV1, 'INVALID_AST', 'exact pipeline AST required')
    doc = _json(ast.document, MAX_SOURCE_BYTES, canonical=True)
    _require(doc.get('schema') == AST_SCHEMA, 'INVALID_AST', 'unsupported AST schema')
    source = canonical_json_v1(dict(doc, schema=SOURCE_SCHEMA))
    _require(parse_source_v1(source).document == ast.document, 'INVALID_AST', 'AST is not canonical or valid')
    return source


def _bindings(data):
    doc = _json(data, MAX_BINDINGS_BYTES, canonical=True)
    _fields(doc, ('schema','id','revision','schemas','snapshots'), '/')
    _require(doc['schema'] == BINDINGS_SCHEMA, 'INVALID_BINDINGS', 'expected separate pipeline host bindings', '/schema')
    _label(doc['id'], '/id'); _label(doc['revision'], '/revision')
    for key in ('schemas', 'snapshots'):
        _require(type(doc[key]) is list and 1 <= len(doc[key]) <= MAX_BINDINGS,
                 'BINDING_LIMIT', 'one to 32 entries required per binding kind', '/'+key)
    schemas, snapshots = [], []
    for key, rows in (('schemas', doc['schemas']), ('snapshots', doc['snapshots'])):
        for i, row in enumerate(rows):
            path = f'/{key}/{i}'
            _fields(row, ('name','record') if key == 'schemas' else ('name','mode','snapshot'), path)
            name = _ref(row['name'], path+'/name')
            try:
                if key == 'schemas':
                    schemas.append((name, schema_from_document_v1(row['record'])))
                else:
                    data = canonical_json_v1(row['snapshot'])
                    snapshots.append((name, E.prepare_snapshot_v1(row['mode'], data, _sha(data))))
            except (ValueError, TypeError, KeyError, RecursionError) as exc:
                raise FrontendErrorV1('INVALID_BINDINGS', 'invalid host schema or frozen snapshot', path) from exc
    return doc, schemas, snapshots


def make_bindings_v1(binding_id, revision, *, schemas, snapshots):
    _require(type(schemas) is tuple and type(snapshots) is tuple and 1 <= len(schemas) <= MAX_BINDINGS
        and 1 <= len(snapshots) <= MAX_BINDINGS, 'BINDING_LIMIT', 'bounded immutable tuples required')
    records, states, total = [], [], 0
    try:
        for item in schemas:
            _require(type(item) is tuple and len(item) == 2 and type(item[1]) is RecordSchemaV1,
                     'INVALID_BINDINGS', 'exact schema binding pair required')
            name, schema = item
            records.append({'name': name, 'record': schema_document_v1(schema)})
        for item in snapshots:
            _require(type(item) is tuple and len(item) == 2 and type(item[1]) is E.PreparedFieldV1,
                     'INVALID_BINDINGS', 'exact snapshot binding pair required')
            name, p = item
            _require(type(p.input_bytes) is bytes, 'INVALID_BINDINGS', 'snapshot bytes required')
            total += len(p.input_bytes)
            _require(total <= MAX_BINDINGS_BYTES, 'BINDING_LIMIT', 'total snapshot budget exceeded')
            fresh = E.prepare_snapshot_v1(p.mode, p.input_bytes, p.input_sha256)
            metadata = lambda value: canonical_json_v1({k: v for k, v in asdict(value).items() if k != 'input_bytes'})
            _require(metadata(p) == metadata(fresh), 'INVALID_BINDINGS', 'prepared metadata differs from frozen bytes')
            states.append({'name': name, 'mode': p.mode, 'snapshot': json.loads(p.input_bytes)})
        data = canonical_json_v1({'schema': BINDINGS_SCHEMA, 'id': binding_id, 'revision': revision,
                                 'schemas': records, 'snapshots': states})
        _bindings(data)
        return HostBindingsV1(data)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        if isinstance(exc, FrontendErrorV1):
            raise
        raise FrontendErrorV1('INVALID_BINDINGS', 'invalid host binding construction') from exc


def load_bindings_v1(data, expected_sha256):
    _require(type(data) is bytes and len(data) <= MAX_BINDINGS_BYTES, 'INVALID_BINDINGS', 'bounded host bytes required')
    _pin(data, expected_sha256, '/bindings')
    _bindings(data)
    return HostBindingsV1(data)


def bindings_sha256_v1(bindings):
    _require(type(bindings) is HostBindingsV1, 'INVALID_BINDINGS', 'exact host bindings required')
    _bindings(bindings.document)
    return _sha(bindings.document)


def _resolve(name, entries, path):
    matches = [(i, value) for i, (key, value) in enumerate(entries) if key == name]
    _require(matches, 'UNRESOLVED_REFERENCE', 'no host binding for lexical name', path)
    _require(len(matches) == 1, 'AMBIGUOUS_REFERENCE', 'multiple host bindings for lexical name', path)
    return matches[0]


def compile_source_v1(raw, *, bindings, catalog, expected_bindings_sha256, expected_catalog_sha256):
    ast = parse_source_v1(raw)
    source = json.loads(ast.document)
    _require(type(bindings) is HostBindingsV1, 'INVALID_BINDINGS', 'exact host bindings required', '/bindings')
    load_bindings_v1(bindings.document, expected_bindings_sha256)
    host, schemas, snapshots = _bindings(bindings.document)
    _require(source['bindings'] == {'id': host['id'], 'revision': host['revision']},
             'BINDING_REVISION_MISMATCH', 'source requests another host binding revision', '/bindings')
    try:
        _pin(C.catalog_bytes_v1(catalog), expected_catalog_sha256, '/catalog')
    except (ValueError, TypeError) as exc:
        if isinstance(exc, FrontendErrorV1):
            raise
        raise FrontendErrorV1('INVALID_CATALOG', 'invalid host capability catalog', '/catalog') from exc
    schema_index, schema = _resolve(source['record'], schemas, '/record')
    resolved = [_resolve(name, snapshots, f'/snapshots/{i}') for i, name in enumerate(source['snapshots'])]
    prepared = tuple(p for _, p in resolved)
    for i, p in enumerate(prepared):
        _require(p.schema_sha256 == schema_sha256_v1(schema), 'SCHEMA_MISMATCH', 'snapshot differs from named host record schema', f'/snapshots/{i}')
    contracts = []
    for i, stage in enumerate(source['stages']):
        path = f'/stages/{i}'
        member = next((m for m in schema.members if m.name == stage['member']), None)
        _require(member is not None and member.type == stage['dtype'], 'MEMBER_TYPE_MISMATCH', 'member or declared type differs from host schema', path+'/member')
        try:
            operation = E.add_constant_v1(schema, stage['member'], stage['operand'])
            contract = C.draft_contract_v1(prepared[i], operation, catalog,
                contract_id=source['pipeline_id']+'/'+stage['id'], max_steps=stage['max_steps'])
            C.check_contract_v1(prepared[i], operation, contract, catalog=catalog,
                expected_input_sha256=prepared[i].input_sha256, expected_contract_sha256=C.contract_sha256_v1(contract),
                expected_catalog_sha256=expected_catalog_sha256, max_steps=stage['max_steps'])
            contracts.append(contract)
        except (ValueError, TypeError) as exc:
            raise FrontendErrorV1('STAGE_REJECTED', 'operation contract cannot be formed or checked', path) from exc
    try:
        pipeline = P.draft_pipeline_v1(tuple(contracts), tuple(p.input_bytes for p in prepared),
            pipeline_id=source['pipeline_id'], max_steps=source['max_steps'],
            stage_max_steps=tuple(s['max_steps'] for s in source['stages']), catalog=catalog)
        # Candidate digest is used for consistency checking only. It is never
        # passed to an executor and does not establish host confirmation.
        plan = P.check_pipeline_v1(pipeline, catalog=catalog, expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline),
            expected_catalog_sha256=expected_catalog_sha256, expected_input_sha256=prepared[0].input_sha256,
            max_steps=source['max_steps'])
    except (ValueError, TypeError) as exc:
        raise FrontendErrorV1('COMPOSITION_REJECTED', 'frozen states or aggregate budget are incompatible', '/snapshots') from exc
    receipt = canonical_json_v1({'schema': 'visilang.pipeline-compile-receipt.v1', 'frontend_version': '1',
        'status': 'CANDIDATE', 'execution': 'NOT_RUN', 'confirmation': 'UNCONFIRMED',
        'source_authority': 'NOT_GRANTED', 'formal_proof': 'NOT_PROVED',
        'raw_source_sha256': _sha(raw), 'ast_sha256': _sha(ast.document),
        'bindings_sha256': expected_bindings_sha256, 'catalog_sha256': expected_catalog_sha256,
        'pipeline_sha256': P.pipeline_sha256_v1(pipeline), 'composition_check_sha256': _sha(plan.document),
        'schema_sha256': schema_sha256_v1(schema), 'schema_binding_index': schema_index,
        'snapshots': [{'reference': name, 'binding_index': index, 'sha256': p.input_sha256}
                      for name, (index, p) in zip(source['snapshots'], resolved)],
        'stage_count': len(contracts), 'checks': 'COMPOSITION_CHECKED_WITHOUT_EXECUTION'})
    return CompiledPipelineV1(raw, ast, pipeline, receipt)
