"""Independent frontend/authority tests with frozen non-executed expectations."""
from dataclasses import replace
import hashlib
import json
import struct

import pytest

from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import pipeline_contract_v1 as P, operation_contract_v1 as C, field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import (
    parse_record_v1, make_record_v1, pack_records_v1, canonical_json_v1, unpack_records_v1,
)
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1, empty_sparse_v1, activate_v1, write_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE, HEADLESS_CONTRACT_ONLY,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(layout='AOS', dtype='i32', mode='RECORDS', *, status=HEADLESS_EXECUTABLE,
            values=None, operands=None, schema_names=None, snapshot_names=None):
    schema = parse_record_v1(f'record Cell:\n    count: {dtype}\n    marker: vec3\n')
    if values is None:
        values, operands = {'i32': ((4, 7, 9), (3, 2)), 'u32': ((4, 7, 9), (3, 2)),
                            'f32': ((16777216.0, 16777216.0, 16777216.0), (1.0, 1.0))}[dtype]
    prepared = []
    for value in values:
        row = make_record_v1(schema, {'count': value, 'marker': (1.0, -0.0, 2.0**-149)})
        fixed = make_record_v1(schema, {'count': values[0], 'marker': (1.0, -0.0, 2.0**-149)})
        if mode == 'RECORDS':
            prepared.append(E.prepare_records_v1(pack_records_v1(schema, (row, fixed, row), layout), active_indices=(0, 2)))
        else:
            rank = 2 if mode == 'SPARSE2' else 3
            field = empty_sparse_v1(SparseSpecV1(schema, (3,)*rank, (2,)*rank, 8, layout))
            for point in ((0,)*rank, (2,)*rank):
                field = write_v1(activate_v1(field, point), point, row)
            prepared.append(E.prepare_sparse_v1(field))
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY, status, None,
        sha(b'frontend independent fixture only')),))
    names = snapshot_names or tuple(f'state_{{{i}}}' for i in range(3))
    bindings = F.make_bindings_v1('fixture-bindings', 'r1', schemas=schema_names or (('Cell_{1}', schema),),
        snapshots=tuple(zip(names, prepared)))
    doc = {'schema': 'visilang.pipeline-source.v1', 'pipeline_id': 'independent/frontend',
        'profile': 'layout32-v1', 'bindings': {'id': 'fixture-bindings', 'revision': 'r1'},
        'record': 'Cell_{1}', 'snapshots': list(names), 'max_steps': 28,
        'stages': [{'id': f'stage-{i}', 'operation': 'CHECKED_ADD_CONSTANT_V1', 'member': 'count',
            'dtype': dtype, 'operand': operand, 'max_steps': 14} for i, operand in enumerate(operands)]}
    pins = dict(bindings=bindings, catalog=catalog,
        expected_bindings_sha256=F.bindings_sha256_v1(bindings), expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    contracts = tuple(C.draft_contract_v1(p, E.add_constant_v1(schema, 'count', operand), catalog,
        contract_id=f'independent/frontend/stage-{i}', max_steps=14)
        for i, (p, operand) in enumerate(zip(prepared, operands)))
    manual = P.draft_pipeline_v1(contracts, tuple(p.input_bytes for p in prepared),
        pipeline_id=doc['pipeline_id'], max_steps=28, stage_max_steps=(14, 14), catalog=catalog)
    return doc, pins, manual, tuple(prepared), schema


def compile_fixture(data):
    return F.compile_source_v1(canonical_json_v1(data[0]), **data[1])


def no_execution(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('frontend invoked execution or replay')
    for module, names in ((P, ('execute_pipeline_v1', 'replay_pipeline_v1')),
                           (C, ('execute_contract_v1', 'replay_contract_v1')),
                           (E, ('execute_prepared_v1', 'replay_execution_v1'))):
        for name in names:
            monkeypatch.setattr(module, name, fail)


@pytest.mark.parametrize('layout', ['DENSE', 'AOS', 'SOA'])
@pytest.mark.parametrize('dtype', ['i32', 'u32', 'f32'])
@pytest.mark.parametrize('mode', ['RECORDS', 'SPARSE2', 'SPARSE3'])
def test_compile_matches_independent_pipeline_without_dispatch(monkeypatch, layout, dtype, mode):
    data = fixture(layout, dtype, mode)
    no_execution(monkeypatch)
    compiled = compile_fixture(data)
    assert compiled.pipeline.document == data[2].document
    assert compiled.raw_source == canonical_json_v1(data[0])
    info = json.loads(compiled.receipt)
    assert info['status'] == 'CANDIDATE'
    assert info['execution'] == 'NOT_RUN'
    assert info['confirmation'] == 'UNCONFIRMED'
    assert info['source_authority'] == 'NOT_GRANTED'


def test_raw_spelling_preserved_and_ast_render_roundtrips(monkeypatch):
    doc, pins, manual, _, _ = fixture()
    doc['record'] = 'Cell₁'
    doc['snapshots'] = ['state₀', 'state₁', 'state₂']
    raw = ('  \n' + json.dumps(doc, ensure_ascii=False, indent=2) + '\n\n').encode()
    no_execution(monkeypatch)
    compiled = F.compile_source_v1(raw, **pins)
    assert compiled.raw_source == raw
    assert compiled.pipeline.document == manual.document
    rendered = F.render_source_v1(compiled.ast)
    assert F.parse_source_v1(rendered).document == compiled.ast.document
    assert F.compile_source_v1(rendered, **pins).pipeline.document == manual.document
    assert rendered != raw


@pytest.mark.parametrize('pin', ['expected_bindings_sha256', 'expected_catalog_sha256'])
def test_retained_host_pins_required(monkeypatch, pin):
    data = fixture(); data[1][pin] = '0'*64
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


@pytest.mark.parametrize('value', [None, True, '', '0'*63, 'F'*64])
def test_malformed_bindings_pin_not_confirmation(value):
    data = fixture(); data[1]['expected_bindings_sha256'] = value
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_external_binding_document_loader_requires_pin():
    data = fixture(); bindings = data[1]['bindings']
    loaded = F.load_bindings_v1(bindings.document, sha(bindings.document))
    assert loaded.document == bindings.document
    with pytest.raises(F.FrontendErrorV1): F.load_bindings_v1(bindings.document, '0'*64)


@pytest.mark.parametrize('path,value', [
    (('schema',), 'visilang.tva-source.v1'), (('profile',), 'float64'),
    (('record',), 'Missing'), (('bindings','revision'), 'r2'), (('bindings','id'), 'other'),
    (('max_steps',), 27), (('max_steps',), True), (('max_steps',), 28.0),
    (('stages',0,'operation'), 'CALLBACK'), (('stages',0,'member'), 'missing'),
    (('stages',0,'member'), 'marker'), (('stages',0,'dtype'), 'f32'),
    (('stages',0,'operand'), True), (('stages',0,'operand'), 3.0),
    (('stages',0,'max_steps'), 13), (('stages',0,'max_steps'), True),
    (('stages',0,'id'), 'stage-1'), (('stages',0,'id'), '../escape'),
    (('snapshots',1), 'Missing'),
])
def test_invalid_source_and_semantic_requirements_fail_closed(monkeypatch, path, value):
    data = fixture(); target = data[0]
    for key in path[:-1]: target = target[key]
    target[path[-1]] = value
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1) as error: compile_fixture(data)
    assert error.value.code
    assert isinstance(error.value.path, str)


@pytest.mark.parametrize('location', ['root', 'bindings', 'stage'])
def test_source_cannot_supply_approval_or_capability_grants(monkeypatch, location):
    data = fixture()
    obj = data[0] if location == 'root' else data[0]['bindings'] if location == 'bindings' else data[0]['stages'][0]
    obj['approved'] = True
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


@pytest.mark.parametrize('raw', [b'[]', b'null', b'{', b'{"schema":1,"schema":2}', b'\xff', b'{"x":NaN}', b'{}'])
def test_malformed_source_documents_rejected(raw):
    with pytest.raises(F.FrontendErrorV1): F.parse_source_v1(raw)


@pytest.mark.parametrize('raw', [b'{}\n', b'[]\n', b'{"schema":"visilang.registry.v1"}\n'])
def test_old_registry_or_arbitrary_document_is_not_pipeline_bindings(raw):
    with pytest.raises(F.FrontendErrorV1): F.load_bindings_v1(raw, sha(raw))


def test_ambiguous_schema_lexical_alias_is_not_first_match(monkeypatch):
    base = fixture()
    data = fixture(schema_names=(('Cell₁', base[4]), ('Cell_{1}', base[4])))
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_ambiguous_snapshot_lexical_alias_is_not_first_match(monkeypatch):
    data = fixture(); names = (('state_{0}', data[3][0]), ('state₀', data[3][0]),
        ('state_{1}', data[3][1]), ('state_{2}', data[3][2]))
    bindings = F.make_bindings_v1('fixture-bindings', 'r1', schemas=(('Cell_{1}',data[4]),), snapshots=names)
    data[1].update(bindings=bindings, expected_bindings_sha256=F.bindings_sha256_v1(bindings))
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_host_record_schema_must_match_snapshot_schema(monkeypatch):
    data = fixture()
    other = parse_record_v1('record Other:\n    count: i32\n')
    bindings = F.make_bindings_v1('fixture-bindings', 'r1', schemas=(('Cell_{1}',other),),
        snapshots=tuple((f'state_{{{i}}}',p) for i,p in enumerate(data[3])))
    data[1].update(bindings=bindings, expected_bindings_sha256=F.bindings_sha256_v1(bindings))
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_nonexecuting_capability_cannot_compile_as_executable(monkeypatch):
    data = fixture(status=HEADLESS_CONTRACT_ONLY)
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_f32_integer_operand_rejected_and_signed_zero_retained():
    data = fixture(dtype='f32', values=(-0.0,-0.0,-0.0), operands=(-0.0,-0.0))
    compiled = compile_fixture(data)
    assert compiled.pipeline.document == data[2].document
    operand = json.loads(compiled.pipeline.document)['stages'][0]['contract']['operation']['operand']
    assert struct.pack('<f', operand) == struct.pack('<f', -0.0)
    data[0]['stages'][0]['operand'] = 0
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_explicit_execution_and_replay_after_separate_host_selection():
    data = fixture(dtype='f32')
    compiled = compile_fixture(data)
    pins = dict(catalog=data[1]['catalog'], expected_pipeline_sha256=sha(compiled.pipeline.document),
        expected_catalog_sha256=data[1]['expected_catalog_sha256'], expected_input_sha256=data[3][0].input_sha256,
        max_steps=28)
    plan = P.check_pipeline_v1(compiled.pipeline, **pins)
    result = P.execute_pipeline_v1(compiled.pipeline, plan, **pins)
    assert result.output_snapshot == data[3][-1].input_bytes
    assert unpack_records_v1(result.output)[0].values[0] == 16777216.0
    replayed = P.replay_pipeline_v1(result.replay, sha(result.replay), **{k:v for k,v in pins.items() if k not in ('catalog','max_steps')})
    assert replayed.replay == result.replay


def test_forged_prepared_metadata_is_not_trusted_by_binding_factory():
    data = fixture()
    malformed = replace(data[3][0], layout='SOA')
    with pytest.raises(F.FrontendErrorV1):
        F.make_bindings_v1('bad','r1',schemas=(('Cell_{1}',data[4]),),snapshots=(('state_{0}',malformed),))


@pytest.mark.parametrize('count', [0,9])
def test_zero_or_excess_stage_count_rejected_before_dispatch(monkeypatch, count):
    data = fixture()
    stage = data[0]['stages'][0]
    data[0]['stages'] = [dict(stage,id=f'stage-{i}',operand=0) for i in range(count)]
    data[0]['snapshots'] = ['state_{0}']*(count+1)
    data[0]['max_steps'] = 14*count
    no_execution(monkeypatch)
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


@pytest.mark.parametrize('count', [1,8])
def test_minimum_and_maximum_stage_count_compile_without_execution(monkeypatch, count):
    data = fixture()
    stage = data[0]['stages'][0]
    data[0]['stages'] = [dict(stage,id=f'stage-{i}',operand=0) for i in range(count)]
    data[0]['snapshots'] = ['state_{0}']*(count+1)
    data[0]['max_steps'] = 14*count
    no_execution(monkeypatch)
    compiled = compile_fixture(data)
    assert len(json.loads(compiled.pipeline.document)['stages']) == count


@pytest.mark.parametrize('operand', [2**31, -(2**31)-1, '3', None])
def test_invalid_i32_constants_are_not_coerced(operand):
    data = fixture(); data[0]['stages'][0]['operand'] = operand
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


@pytest.mark.parametrize('literal', ['NaN','Infinity','-Infinity','1e999'])
def test_nonfinite_f32_source_is_rejected(literal):
    data = fixture(dtype='f32')
    raw = canonical_json_v1(data[0]).replace(b'"operand":1.0', b'"operand":'+literal.encode(), 1)
    with pytest.raises(F.FrontendErrorV1): F.compile_source_v1(raw, **data[1])


def test_source_document_bound_prevents_unbounded_whitespace():
    data = fixture()
    raw = b' '*(64*1024) + canonical_json_v1(data[0])
    with pytest.raises(F.FrontendErrorV1): F.compile_source_v1(raw, **data[1])


@pytest.mark.parametrize('document', [b'{}\n', b'[]\n', b'{"schema":"visilang.pipeline-source.v1"}\n'])
def test_forged_ast_is_rechecked_by_renderer(document):
    with pytest.raises(F.FrontendErrorV1): F.render_source_v1(F.PipelineSourceV1(document))


@pytest.mark.parametrize('field', ['id','revision'])
def test_surrogate_host_identity_has_structured_source_diagnostic(field):
    data = fixture(); data[0]['bindings'][field] = '\ud800'
    with pytest.raises(F.FrontendErrorV1) as error: compile_fixture(data)
    assert error.value.path == '/bindings/'+field


@pytest.mark.parametrize('field', ['id','revision'])
def test_surrogate_binding_identity_has_structured_load_diagnostic(field):
    data = fixture(); doc = json.loads(data[1]['bindings'].document); doc[field] = '\ud800'
    raw = canonical_json_v1(doc)
    with pytest.raises(F.FrontendErrorV1) as error: F.load_bindings_v1(raw, sha(raw))
    assert error.value.path == '/'+field


@pytest.mark.parametrize('field', ['approved','source_authority','sources','capability_grant'])
def test_binding_documents_cannot_add_authority_fields(field):
    data = fixture(); doc = json.loads(data[1]['bindings'].document); doc[field] = True
    raw = canonical_json_v1(doc)
    with pytest.raises(F.FrontendErrorV1): F.load_bindings_v1(raw, sha(raw))


def test_unused_corrupt_host_snapshot_is_not_silently_ignored():
    data = fixture(); doc = json.loads(data[1]['bindings'].document)
    doc['snapshots'].append({'name':'unused','mode':'RECORDS','snapshot':{}})
    raw = canonical_json_v1(doc)
    data[1].update(bindings=F.HostBindingsV1(raw), expected_bindings_sha256=sha(raw))
    with pytest.raises(F.FrontendErrorV1): compile_fixture(data)


def test_compile_receipt_binds_source_ast_host_and_candidate():
    data = fixture(); compiled = compile_fixture(data)
    receipt = json.loads(compiled.receipt)
    assert receipt['raw_source_sha256'] == sha(compiled.raw_source)
    assert receipt['ast_sha256'] == sha(compiled.ast.document)
    assert receipt['bindings_sha256'] == data[1]['expected_bindings_sha256']
    assert receipt['catalog_sha256'] == data[1]['expected_catalog_sha256']
    assert receipt['pipeline_sha256'] == sha(data[2].document)
    assert [entry['sha256'] for entry in receipt['snapshots']] == [p.input_sha256 for p in data[3]]
    assert receipt['formal_proof'] == 'NOT_PROVED'
    assert receipt['stage_count'] == 2


def test_semantic_error_points_to_specific_stage():
    data = fixture(); data[0]['stages'][1]['member'] = 'missing'
    with pytest.raises(F.FrontendErrorV1) as error: compile_fixture(data)
    assert error.value.path == '/stages/1/member'


def test_json_syntax_error_retains_line_and_column():
    with pytest.raises(F.FrontendErrorV1) as error: F.parse_source_v1(b'{\n "schema": }')
    assert error.value.diagnostic['line'] == 2
    assert error.value.diagnostic['column'] > 0
