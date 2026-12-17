"""Bounded, inert typed templates over the unchanged layout32 pipeline frontend.

Raw input pins select content, not approval. Expansion never creates intent or
expected states and never executes. The existing frontend is a trusted compiler.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re

from . import visilang_pipeline_frontend_v1 as F
from . import field_execution_v1 as E
from .record_fields_v1 import canonical_json_v1

TEMPLATE_SCHEMA = 'visilang.pipeline-template.v1'
ARGUMENTS_SCHEMA = 'visilang.pipeline-template-arguments.v1'
MANIFEST_SCHEMA = 'visilang.pipeline-instantiation.v1'
MAX_TEMPLATE_BYTES = 128 * 1024
MAX_ARGUMENTS_BYTES = MAX_MANIFEST_BYTES = 16 * 1024
MAX_PARAMETERS = 8
MAX_SLOTS = 9


class TemplateErrorV1(ValueError):
    def __init__(self, code, message, path='/', *, line=None, column=None):
        self.code, self.path = code, path
        self.diagnostic = dict(code=code, path=path, message=message, line=line, column=column)
        super().__init__(f'{code} at {path}: {message}')


@dataclass(frozen=True, slots=True)
class PipelineTemplateV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class TemplateArgumentsV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class InstantiatedPipelineV1:
    raw_template: bytes
    raw_arguments: bytes
    template: PipelineTemplateV1
    arguments: TemplateArgumentsV1
    compiled: F.CompiledPipelineV1
    manifest: bytes

    @property
    def source(self):
        return self.compiled.raw_source


def _require(ok, code, message, path='/'):
    if not ok:
        raise TemplateErrorV1(code, message, path)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _json(raw, limit, path):
    try:
        return F._json(raw, limit)
    except F.FrontendErrorV1 as exc:
        raise TemplateErrorV1(exc.code, exc.diagnostic['message'], path,
            line=exc.diagnostic.get('line'), column=exc.diagnostic.get('column')) from exc


def _fields(doc, names, path):
    _require(type(doc) is dict and set(doc) == set(names), 'INVALID_FIELDS',
             'exact field inventory required', path)


def _name(value, path):
    _require(type(value) is str and re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,31}', value) is not None,
             'INVALID_NAME', 'bounded ASCII identifier required', path)


def _value(value, dtype, path):
    if dtype == 'f32':
        valid = type(value) is float and math.isfinite(value)
    else:
        low, high = (-2**31, 2**31-1) if dtype == 'i32' else (0, 2**32-1)
        valid = type(value) is int and low <= value <= high
    _require(valid, 'INVALID_ARGUMENT', 'exact declared numeric kind and range required', path)


def _frontend(call, path):
    try:
        return call()
    except F.FrontendErrorV1 as exc:
        suffix = '' if exc.path == '/' else exc.path
        raise TemplateErrorV1(exc.code, exc.diagnostic['message'], path + suffix,
            line=exc.diagnostic.get('line'), column=exc.diagnostic.get('column')) from exc


def parse_template_v1(raw):
    """Validate a template without host resolution or execution."""
    doc = _json(raw, MAX_TEMPLATE_BYTES, '/template')
    _fields(doc, ('schema','template_id','profile','parameters','snapshot_slots','field','source'), '/template')
    _require(doc['schema'] == TEMPLATE_SCHEMA and doc['profile'] == 'layout32-v1',
             'UNSUPPORTED_PROFILE', 'expected layout32 template v1', '/template/schema')
    ident = doc['template_id']
    _require(type(ident) is str and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_./-]{0,95}', ident) is not None
             and '..' not in ident.split('/'), 'INVALID_ID', 'invalid bounded template identity', '/template/template_id')
    _fields(doc['field'], ('schema_sha256','mode','layout'), '/template/field')
    _require(_digest(doc['field']['schema_sha256']), 'INVALID_FIELD', 'record schema digest required', '/template/field/schema_sha256')
    _require(doc['field']['mode'] in ('RECORDS','SPARSE2D','SPARSE3D'), 'INVALID_FIELD', 'unsupported field mode', '/template/field/mode')
    _require(doc['field']['layout'] in ('DENSE','AOS','SOA'), 'INVALID_FIELD', 'unsupported field layout', '/template/field/layout')
    _require(type(doc['parameters']) is list and len(doc['parameters']) <= MAX_PARAMETERS,
             'PARAMETER_LIMIT', 'zero to eight parameter declarations required', '/template/parameters')
    parameters = {}
    for i, row in enumerate(doc['parameters']):
        path = f'/template/parameters/{i}'
        _fields(row, ('name','dtype'), path)
        _name(row['name'], path+'/name')
        _require(row['name'] not in parameters, 'DUPLICATE_PARAMETER', 'parameter declared twice', path+'/name')
        _require(row['dtype'] in ('i32','u32','f32'), 'UNSUPPORTED_TYPE', 'only i32/u32/f32 parameters supported', path+'/dtype')
        parameters[row['name']] = row['dtype']
    slots = doc['snapshot_slots']
    _require(type(slots) is list and 1 <= len(slots) <= MAX_SLOTS,
             'SLOT_LIMIT', 'one to nine snapshot slots required', '/template/snapshot_slots')
    for i, slot in enumerate(slots):
        _name(slot, f'/template/snapshot_slots/{i}')
    _require(len(set(slots)) == len(slots), 'DUPLICATE_SLOT', 'slot declared twice', '/template/snapshot_slots')
    source = doc['source']
    _fields(source, ('schema','pipeline_id','profile','bindings','record','snapshots','max_steps','stages'), '/template/source')
    # A neutral concrete document delegates the fixed language structure and
    # literal operand rules to the original parser. Only two named positions vary.
    probe = json.loads(canonical_json_v1(source))
    _require(type(source['snapshots']) is list, 'INVALID_SLOTS', 'ordered snapshot slot references required', '/template/source/snapshots')
    used_slots, used_parameters = set(), set()
    for i, ref in enumerate(source['snapshots']):
        path = f'/template/source/snapshots/{i}'
        _fields(ref, ('slot',), path)
        _name(ref['slot'], path+'/slot')
        _require(ref['slot'] in slots, 'UNDECLARED_SLOT', 'snapshot slot was not declared', path)
        used_slots.add(ref['slot'])
        probe['snapshots'][i] = 'state'
    _require(type(source['stages']) is list and 1 <= len(source['stages']) <= 8,
             'STAGE_LIMIT', 'one to eight ordered stages required', '/template/source/stages')
    for i, stage in enumerate(source['stages']):
        path = f'/template/source/stages/{i}'
        _fields(stage, ('id','operation','member','dtype','operand','max_steps'), path)
        if type(stage['operand']) is dict:
            _fields(stage['operand'], ('parameter',), path+'/operand')
            name = stage['operand']['parameter']
            _name(name, path+'/operand/parameter')
            _require(name in parameters, 'UNDECLARED_PARAMETER', 'operand parameter was not declared', path+'/operand')
            _require(parameters[name] == stage['dtype'], 'PARAMETER_TYPE_MISMATCH', 'parameter and stage types differ', path+'/dtype')
            used_parameters.add(name)
            probe['stages'][i]['operand'] = 0.0 if parameters[name] == 'f32' else 0
    _require(used_parameters == set(parameters), 'UNUSED_PARAMETER', 'all parameters must occur in operands', '/template/parameters')
    _require(used_slots == set(slots), 'UNUSED_SLOT', 'all slots must occur in snapshots', '/template/snapshot_slots')
    _frontend(lambda: F.parse_source_v1(canonical_json_v1(probe)), '/template/source')
    return PipelineTemplateV1(canonical_json_v1(doc))


def parse_arguments_v1(raw, template):
    """Validate exact inventories and numeric kinds; do not resolve host names."""
    _require(type(template) is PipelineTemplateV1, 'INVALID_TEMPLATE', 'exact template object required', '/template')
    fresh = parse_template_v1(template.document)
    _require(fresh.document == template.document, 'INVALID_TEMPLATE', 'canonical template object required', '/template')
    spec = json.loads(fresh.document)
    doc = _json(raw, MAX_ARGUMENTS_BYTES, '/arguments')
    _fields(doc, ('schema','template_id','values','snapshots'), '/arguments')
    _require(doc['schema'] == ARGUMENTS_SCHEMA and doc['template_id'] == spec['template_id'],
             'INVALID_ARGUMENTS', 'argument version or template identity differs', '/arguments/template_id')
    _fields(doc['values'], (row['name'] for row in spec['parameters']), '/arguments/values')
    _fields(doc['snapshots'], spec['snapshot_slots'], '/arguments/snapshots')
    for row in spec['parameters']:
        _value(doc['values'][row['name']], row['dtype'], '/arguments/values/'+row['name'])
    for name, ref in doc['snapshots'].items():
        _frontend(lambda ref=ref: F._ref(ref, '/'+name), '/arguments/snapshots')
    return TemplateArgumentsV1(canonical_json_v1(doc))


def _pin(raw, expected, limit, path):
    _require(type(raw) is bytes and len(raw) <= limit, 'INVALID_DOCUMENT', 'bounded exact bytes required', path)
    _require(_digest(expected) and _sha(raw) == expected, 'PIN_MISMATCH', 'differs from independently retained input pin', path)


def instantiate_template_v1(template, arguments, *, expected_template_sha256,
        expected_arguments_sha256, bindings, catalog, expected_bindings_sha256,
        expected_catalog_sha256):
    """Produce one complete inert candidate and reproducible identity manifest."""
    _pin(template, expected_template_sha256, MAX_TEMPLATE_BYTES, '/template')
    _pin(arguments, expected_arguments_sha256, MAX_ARGUMENTS_BYTES, '/arguments')
    parsed = parse_template_v1(template)
    args = parse_arguments_v1(arguments, parsed)
    spec, values = json.loads(parsed.document), json.loads(args.document)
    source = spec['source']
    source['snapshots'] = [values['snapshots'][ref['slot']] for ref in source['snapshots']]
    for stage in source['stages']:
        if type(stage['operand']) is dict:
            stage['operand'] = values['values'][stage['operand']['parameter']]
    raw = _frontend(lambda: F.render_source_v1(F.parse_source_v1(canonical_json_v1(source))), '/source')
    compiled = _frontend(lambda: F.compile_source_v1(raw, bindings=bindings, catalog=catalog,
        expected_bindings_sha256=expected_bindings_sha256, expected_catalog_sha256=expected_catalog_sha256), '/source')
    receipt = json.loads(compiled.receipt)
    field = spec['field']
    _require(receipt['schema_sha256'] == field['schema_sha256'], 'FIELD_MISMATCH',
             'selected schema differs from template', '/template/field/schema_sha256')
    host = json.loads(bindings.document)
    for i, selected in enumerate(receipt['snapshots']):
        row = host['snapshots'][selected['binding_index']]
        data = canonical_json_v1(row['snapshot'])
        prepared = E.prepare_snapshot_v1(row['mode'], data, _sha(data))
        # Empty sparse fields still have a rank: derive it from the validated
        # specification, never from the first selected coordinate.
        mode = 'RECORDS' if prepared.mode == 'RECORDS' else f"SPARSE{len(row['snapshot']['spec']['shape'])}D"
        _require(prepared.schema_sha256 == field['schema_sha256'] and mode == field['mode']
                 and prepared.layout == field['layout'], 'FIELD_MISMATCH',
                 'selected snapshot differs from template schema, mode or layout', f'/source/snapshots/{i}')
    manifest = canonical_json_v1({'schema': MANIFEST_SCHEMA, 'template_id': spec['template_id'],
        'status': 'CANDIDATE', 'execution': 'NOT_RUN', 'confirmation': 'UNCONFIRMED',
        'source_authority': 'NOT_GRANTED', 'formal_proof': 'NOT_PROVED',
        'natural_language_intent': 'NOT_ESTABLISHED', 'expected_values_correctness': 'NOT_ESTABLISHED',
        'intent': 'NOT_CHECKED', 'checks': 'INSTANTIATED_AND_COMPOSITION_CHECKED_WITHOUT_EXECUTION',
        'template_sha256': _sha(template), 'canonical_template_sha256': _sha(parsed.document),
        'arguments_sha256': _sha(arguments), 'canonical_arguments_sha256': _sha(args.document),
        'source_sha256': _sha(raw), 'ast_sha256': _sha(compiled.ast.document),
        'pipeline_sha256': _sha(compiled.pipeline.document), 'compile_receipt_sha256': _sha(compiled.receipt),
        'bindings_sha256': expected_bindings_sha256, 'catalog_sha256': expected_catalog_sha256,
        'field': field, 'stage_count': len(source['stages'])})
    _require(len(manifest) <= MAX_MANIFEST_BYTES, 'INVALID_DOCUMENT', 'manifest exceeds bounds')
    return InstantiatedPipelineV1(template, arguments, parsed, args, compiled, manifest)


def verify_instantiation_v1(manifest, *, template, arguments, **inputs):
    """Freshly expand selected inputs and compare the complete saved manifest."""
    doc = _json(manifest, MAX_MANIFEST_BYTES, '/manifest')
    _require(canonical_json_v1(doc) == manifest, 'INVALID_MANIFEST', 'canonical manifest required', '/manifest')
    result = instantiate_template_v1(template, arguments, **inputs)
    _require(result.manifest == manifest, 'MANIFEST_MISMATCH', 'saved evidence differs from fresh instantiation', '/manifest')
    return result
