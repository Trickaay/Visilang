import hashlib
import json
import pytest
from relativity_kernel_dsl import pipeline_contract_v1 as P
from relativity_kernel_dsl import operation_contract_v1 as C, field_execution_v1 as E
from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1,unpack_records_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE


def fixture(layout='AOS'):
    schema=parse_record_v1('record Cell:\n    count: i32\n    marker: vec3\n')
    snapshots=tuple(E.prepare_records_v1(pack_records_v1(schema,(make_record_v1(schema,{'count':n,'marker':(1.0,-0.0,3.0)}),),layout)).input_bytes for n in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,hashlib.sha256(b'pipeline fixture only').hexdigest()),))
    contracts=tuple(C.draft_contract_v1(E.prepare_snapshot_v1('RECORDS',snapshots[i],hashlib.sha256(snapshots[i]).hexdigest()),E.add_constant_v1(schema,'count',delta),catalog,contract_id=f'fixture/stage-{i}',max_steps=7) for i,delta in enumerate((3,2)))
    pipeline=P.draft_pipeline_v1(contracts,snapshots,pipeline_id='fixture/two-adds',max_steps=14,stage_max_steps=(7,7),catalog=catalog)
    pins=dict(catalog=catalog,expected_pipeline_sha256=P.pipeline_sha256_v1(pipeline),expected_catalog_sha256=hashlib.sha256(C.catalog_bytes_v1(catalog)).hexdigest(),expected_input_sha256=hashlib.sha256(snapshots[0]).hexdigest(),max_steps=14)
    return pipeline,pins

@pytest.mark.parametrize('layout',['DENSE','AOS','SOA'])
def test_frozen_chain_and_replay(layout):
    pipeline,pins=fixture(layout)
    plan=P.check_pipeline_v1(pipeline,**pins)
    assert json.loads(plan.document)['execution']=='NOT_RUN'
    result=P.execute_pipeline_v1(pipeline,plan,**pins)
    assert unpack_records_v1(result.output)[0].values[0]==9
    replay=P.replay_pipeline_v1(result.replay,hashlib.sha256(result.replay).hexdigest(),**{k:v for k,v in pins.items() if k not in ('catalog','max_steps')})
    assert replay.replay==result.replay


def test_wrong_pin_no_dispatch(monkeypatch):
    pipeline,pins=fixture(); plan=P.check_pipeline_v1(pipeline,**pins)
    pins['expected_pipeline_sha256']='0'*64
    monkeypatch.setattr(C,'execute_contract_v1',lambda *a,**k:pytest.fail('dispatch'))
    with pytest.raises(P.PipelineErrorV1): P.execute_pipeline_v1(pipeline,plan,**pins)
