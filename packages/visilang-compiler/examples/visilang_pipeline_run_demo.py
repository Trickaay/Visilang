"""Explicit offline fixture workflow: freeze requirements, select a request, run, replay."""
import hashlib
import json

from relativity_kernel_dsl import field_execution_v1 as E, operation_contract_v1 as C
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I, visilang_pipeline_run_v1 as R
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.record_fields_v1 import canonical_json_v1, parse_record_v1, make_record_v1, pack_records_v1


def main():
    sha=lambda data:hashlib.sha256(data).hexdigest()
    schema=parse_record_v1('record Cell:\n    value: i32\n')
    # Independent frozen expected states; no execution constructs the oracle.
    states=tuple(E.prepare_records_v1(pack_records_v1(schema,
        (make_record_v1(schema,{'value':n}),),'AOS')) for n in (4,7))
    catalog=CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,HEADLESS_EXECUTABLE,None,
        sha(b'pipeline run demo synthetic fixture only')),))
    bindings=F.make_bindings_v1('demo','r1',schemas=(('Cell',schema),),
        snapshots=tuple(zip(('start','finish'),states)))
    requirements=canonical_json_v1({'schema':'visilang.pipeline-source.v1','pipeline_id':'demo/add-three',
        'profile':'layout32-v1','bindings':{'id':'demo','revision':'r1'},'record':'Cell',
        'snapshots':['start','finish'],'max_steps':7,
        'stages':[{'id':'add','operation':'CHECKED_ADD_CONSTANT_V1','member':'value','dtype':'i32','operand':3,'max_steps':7}]})
    host=dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=F.bindings_sha256_v1(bindings),
        expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    intent=I.draft_intent_v1(requirements,**host)
    host_intent_pin=I.intent_sha256_v1(intent)
    request=R.draft_run_request_v1(requirements,request_id='demo/run-add-three',max_steps=7,
        intent=intent,expected_intent_sha256=host_intent_pin,**host)
    # The demonstration host explicitly selects this frozen request. A digest
    # is content identity, not authentication or a source-admission decision.
    host_request_pin=R.request_sha256_v1(request)
    checked=R.check_run_request_v1(request,expected_request_sha256=host_request_pin)
    result=R.execute_run_request_v1(request,checked,expected_request_sha256=host_request_pin)
    replayed=R.replay_run_v1(result.replay,sha(result.replay),expected_request_sha256=host_request_pin)
    if result.replay!=replayed.replay or result.output_snapshot!=states[-1].input_bytes:
        raise ValueError('run/replay differs from frozen requirements')
    print(json.dumps({'status':'PASS','source_authority':'NOT_GRANTED','formal_proof':'NOT_PROVED',
        'request_sha256':host_request_pin,'receipt_sha256':sha(result.receipt),
        'replay_sha256':sha(result.replay),'replay_identical':True},sort_keys=True))


if __name__=='__main__':
    main()
