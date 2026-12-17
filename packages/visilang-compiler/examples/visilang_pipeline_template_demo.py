"""Offline template example with independent requirements and explicit run/replay."""
import hashlib
import json

from relativity_kernel_dsl import field_execution_v1 as E, operation_contract_v1 as C
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import visilang_pipeline_template_v1 as T
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I, visilang_pipeline_run_v1 as R
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1, parse_record_v1, make_record_v1, pack_records_v1, schema_sha256_v1,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture():
    schema = parse_record_v1('record Cell:\n    value: i32\n')
    # Frozen expected values are independently supplied before expansion.
    states = tuple(E.prepare_records_v1(pack_records_v1(schema,
        (make_record_v1(schema, {'value':n}),), 'AOS')) for n in (4,7,9))
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,
        HEADLESS_EXECUTABLE, None, sha(b'template demo fixture only')),))
    bindings = F.make_bindings_v1('demo', 'r1', schemas=(('Cell',schema),),
        snapshots=tuple(zip(('start','middle','finish'), states)))
    requirements = canonical_json_v1({'schema':F.SOURCE_SCHEMA, 'pipeline_id':'demo/two-adds',
        'profile':'layout32-v1', 'bindings':{'id':'demo','revision':'r1'}, 'record':'Cell',
        'snapshots':['start','middle','finish'], 'max_steps':14,
        'stages':[{'id':name, 'operation':'CHECKED_ADD_CONSTANT_V1', 'member':'value',
            'dtype':'i32', 'operand':operand, 'max_steps':7} for name,operand in (('first',3),('second',2))]})
    host = dict(bindings=bindings, catalog=catalog, expected_bindings_sha256=F.bindings_sha256_v1(bindings),
        expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    body = json.loads(requirements)
    names = ('first_increment','second_increment')
    for stage, name in zip(body['stages'], names):
        stage['operand'] = {'parameter':name}
    body['snapshots'] = [{'slot':name} for name in ('before','between','after')]
    template = canonical_json_v1({'schema':T.TEMPLATE_SCHEMA, 'template_id':'demo/two-adds-template',
        'profile':'layout32-v1', 'parameters':[{'name':name,'dtype':'i32'} for name in names],
        'snapshot_slots':['before','between','after'],
        'field':{'schema_sha256':schema_sha256_v1(schema),'mode':'RECORDS','layout':'AOS'}, 'source':body})
    arguments = canonical_json_v1({'schema':T.ARGUMENTS_SCHEMA, 'template_id':'demo/two-adds-template',
        'values':{'first_increment':3,'second_increment':2},
        'snapshots':{'before':'start','between':'middle','after':'finish'}})
    return template, arguments, requirements, host, states


def main():
    template, arguments, requirements, host, states = fixture()
    # Fixture host freezes its independently authored intent before expansion.
    intent = I.draft_intent_v1(requirements, **host)
    intent_pin = I.intent_sha256_v1(intent)
    inputs = dict(expected_template_sha256=sha(template), expected_arguments_sha256=sha(arguments), **host)
    instance = T.instantiate_template_v1(template, arguments, **inputs)
    repeated = T.verify_instantiation_v1(instance.manifest, template=template, arguments=arguments, **inputs)
    if repeated != instance:
        raise ValueError('instantiation did not reproduce')
    request = R.draft_run_request_v1(instance.source, intent=intent, expected_intent_sha256=intent_pin,
        request_id='demo/template-run', max_steps=14, **host)
    # Explicit synthetic host selection: these hashes are not authentication.
    request_pin = R.request_sha256_v1(request)
    checked = R.check_run_request_v1(request, expected_request_sha256=request_pin)
    result = R.execute_run_request_v1(request, checked, expected_request_sha256=request_pin)
    replayed = R.replay_run_v1(result.replay, sha(result.replay), expected_request_sha256=request_pin)
    if result.replay != replayed.replay or result.output_snapshot != states[-1].input_bytes:
        raise ValueError('explicit run/replay differs from independent expected states')
    print(json.dumps({'status':'PASS', 'instantiation_reproducible':True, 'linked_replay_identical':True,
        'source_authority':'NOT_GRANTED', 'formal_proof':'NOT_PROVED',
        'instantiation_sha256':sha(instance.manifest), 'request_sha256':request_pin}, sort_keys=True))


if __name__ == '__main__':
    main()
