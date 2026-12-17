"""Two frozen sequential stages; fixture-only catalog and host pins."""
import hashlib
import json

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1,make_record_v1,pack_records_v1
from relativity_kernel_dsl.field_execution_v1 import prepare_records_v1,add_constant_v1
from relativity_kernel_dsl.operation_contract_v1 import CAPABILITY_IDENTITY,catalog_bytes_v1,draft_contract_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import CapabilityCatalogV1,CapabilityCatalogEntryV1,HEADLESS_EXECUTABLE
from relativity_kernel_dsl.pipeline_contract_v1 import (
    draft_pipeline_v1,pipeline_sha256_v1,check_pipeline_v1,execute_pipeline_v1,replay_pipeline_v1,
)


def main():
    sha=lambda data:hashlib.sha256(data).hexdigest()
    schema=parse_record_v1('record Cell:\n    count: i32\n')
    # Independent expected states are chosen before any execution.
    prepared=tuple(prepare_records_v1(pack_records_v1(schema,
        (make_record_v1(schema,{'count':value}),),'AOS')) for value in (4,7,9))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,
        sha(b'demo fixture only; not production qualification')),))
    contracts=tuple(draft_contract_v1(prepared[i],add_constant_v1(schema,'count',delta),catalog,
        contract_id=f'demo/stage-{i}',max_steps=7) for i,delta in enumerate((3,2)))
    pipeline=draft_pipeline_v1(contracts,tuple(p.input_bytes for p in prepared),pipeline_id='demo/two-stages',
        max_steps=14,stage_max_steps=(7,7),catalog=catalog)
    pins=dict(expected_pipeline_sha256=pipeline_sha256_v1(pipeline),expected_catalog_sha256=sha(catalog_bytes_v1(catalog)),
        expected_input_sha256=prepared[0].input_sha256,max_steps=14)
    plan=check_pipeline_v1(pipeline,catalog=catalog,**pins)
    result=execute_pipeline_v1(pipeline,plan,catalog=catalog,**pins)
    repeated=replay_pipeline_v1(result.replay,sha(result.replay),**{k:v for k,v in pins.items() if k!='max_steps'})
    if result.output_snapshot!=prepared[-1].input_bytes or result.receipt!=repeated.receipt:
        raise ValueError('frozen output or replay mismatch')
    print(json.dumps(json.loads(result.receipt),indent=2,sort_keys=True))


if __name__=='__main__':main()
