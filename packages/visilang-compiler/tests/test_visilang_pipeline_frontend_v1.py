import hashlib,json
import pytest
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F, pipeline_contract_v1 as P, operation_contract_v1 as C, field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1,canonical_json_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE


def fixture(layout='AOS'):
    schema=parse_record_v1('record Cell:\n    count: i32\n')
    states=tuple(E.prepare_records_v1(pack_records_v1(schema,(make_record_v1(schema,{'count':v}),),layout)) for v in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,hashlib.sha256(b'frontend fixture only').hexdigest()),))
    bindings=F.make_bindings_v1('fixture','r1',schemas=(('Cell',schema),),snapshots=tuple((f'state_{{{i}}}',p) for i,p in enumerate(states)))
    source={'schema':'visilang.pipeline-source.v1','pipeline_id':'fixture/compiler','profile':'layout32-v1','bindings':{'id':'fixture','revision':'r1'},'record':'Cell','snapshots':['state₀','state₁','state₂'],'max_steps':14,'stages':[{'id':f'add{i}','operation':'CHECKED_ADD_CONSTANT_V1','member':'count','dtype':'i32','operand':d,'max_steps':7} for i,d in enumerate((3,2))]}
    contracts=tuple(C.draft_contract_v1(states[i],E.add_constant_v1(schema,'count',d),catalog,contract_id=f'fixture/compiler/add{i}',max_steps=7) for i,d in enumerate((3,2)))
    expected=P.draft_pipeline_v1(contracts,tuple(p.input_bytes for p in states),pipeline_id='fixture/compiler',max_steps=14,stage_max_steps=(7,7),catalog=catalog)
    pins=dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=F.bindings_sha256_v1(bindings),expected_catalog_sha256=hashlib.sha256(C.catalog_bytes_v1(catalog)).hexdigest())
    return canonical_json_v1(source),pins,expected


@pytest.mark.parametrize('layout',['DENSE','AOS','SOA'])
def test_manual_pipeline_parity_and_inert_compile(monkeypatch,layout):
    raw,pins,expected=fixture(layout)
    for module,name in ((E,'execute_prepared_v1'),(C,'execute_contract_v1'),(P,'execute_pipeline_v1')):
        monkeypatch.setattr(module,name,lambda *a,**k:pytest.fail('compile dispatched'))
    compiled=F.compile_source_v1(raw,**pins)
    assert compiled.raw_source==raw
    assert compiled.pipeline.document==expected.document
    receipt=json.loads(compiled.receipt)
    assert receipt['execution']=='NOT_RUN' and receipt['status']=='CANDIDATE'
    assert receipt['confirmation']=='UNCONFIRMED' and receipt['source_authority']=='NOT_GRANTED'
    assert F.parse_source_v1(F.render_source_v1(compiled.ast)).document==compiled.ast.document


def test_original_spelling_preserved_separately():
    raw,pins,_=fixture()
    pretty=json.dumps(json.loads(raw),ensure_ascii=False,indent=3).encode()
    a,b=(F.compile_source_v1(x,**pins) for x in (raw,pretty))
    assert a.ast==b.ast and a.pipeline==b.pipeline and a.raw_source!=b.raw_source
    assert a.receipt!=b.receipt


def test_aggregate_budget_diagnostic_points_to_ceiling():
    raw,pins,_=fixture()
    doc=json.loads(raw);doc['max_steps']=13
    with pytest.raises(F.FrontendErrorV1) as error:
        F.compile_source_v1(canonical_json_v1(doc),**pins)
    assert error.value.path=='/max_steps'
