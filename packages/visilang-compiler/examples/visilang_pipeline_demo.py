"""Compile an inert declaration, compare a manual fixture, then explicitly execute."""
import hashlib
import json

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1
from relativity_kernel_dsl.field_execution_v1 import prepare_records_v1,add_constant_v1
from relativity_kernel_dsl.operation_contract_v1 import CAPABILITY_IDENTITY,catalog_bytes_v1,draft_contract_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE
from relativity_kernel_dsl.pipeline_contract_v1 import draft_pipeline_v1,pipeline_sha256_v1,check_pipeline_v1,execute_pipeline_v1,replay_pipeline_v1
from relativity_kernel_dsl.visilang_pipeline_frontend_v1 import make_bindings_v1,bindings_sha256_v1,compile_source_v1


def main():
    sha=lambda data:hashlib.sha256(data).hexdigest()
    schema=parse_record_v1('record Cell:\n    count: i32\n')
    states=tuple(prepare_records_v1(pack_records_v1(schema,
        (make_record_v1(schema,{'count':value}),),'AOS')) for value in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,
        sha(b'frontend demo fixture only; not production qualification')),))
    names=('start','middle','finish')
    bindings=make_bindings_v1('demo-bindings','r1',schemas=(('Cell',schema),),snapshots=tuple(zip(names,states)))
    stages=[{'id':name,'operation':'CHECKED_ADD_CONSTANT_V1','member':'count','dtype':'i32','operand':delta,'max_steps':7}
        for name,delta in (('first',3),('second',2))]
    source={'schema':'visilang.pipeline-source.v1','pipeline_id':'demo/two-adds','profile':'layout32-v1',
        'bindings':{'id':'demo-bindings','revision':'r1'},'record':'Cell','snapshots':list(names),'max_steps':14,'stages':stages}
    raw=(json.dumps(source,indent=2)+'\n').encode()
    compiled=compile_source_v1(raw,bindings=bindings,catalog=catalog,
        expected_bindings_sha256=bindings_sha256_v1(bindings),expected_catalog_sha256=sha(catalog_bytes_v1(catalog)))
    manual_contracts=tuple(draft_contract_v1(states[i],add_constant_v1(schema,'count',stage['operand']),catalog,
        contract_id='demo/two-adds/'+stage['id'],max_steps=7) for i,stage in enumerate(stages))
    manual=draft_pipeline_v1(manual_contracts,tuple(p.input_bytes for p in states),pipeline_id='demo/two-adds',
        max_steps=14,stage_max_steps=(7,7),catalog=catalog)
    if compiled.pipeline.document!=manual.document:raise ValueError('compiled and manual contracts differ')
    pins=dict(expected_pipeline_sha256=pipeline_sha256_v1(manual),expected_catalog_sha256=sha(catalog_bytes_v1(catalog)),
        expected_input_sha256=states[0].input_sha256,max_steps=14)
    plan=check_pipeline_v1(compiled.pipeline,catalog=catalog,**pins)
    result=execute_pipeline_v1(compiled.pipeline,plan,catalog=catalog,**pins)
    replay=replay_pipeline_v1(result.replay,sha(result.replay),**{k:v for k,v in pins.items() if k!='max_steps'})
    if result.output_snapshot!=states[-1].input_bytes or replay.replay!=result.replay:raise ValueError('result or replay differs')
    print(json.dumps({'compile':json.loads(compiled.receipt),'explicit_execution':json.loads(result.receipt)},indent=2,sort_keys=True))


if __name__=='__main__':main()
