"""Freeze independent requirements, then explain a changed candidate without execution."""
import hashlib
import json

from relativity_kernel_dsl.record_fields_v1 import parse_record_v1, make_record_v1, pack_records_v1
from relativity_kernel_dsl.field_execution_v1 import prepare_records_v1
from relativity_kernel_dsl.operation_contract_v1 import CAPABILITY_IDENTITY, catalog_bytes_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.visilang_pipeline_frontend_v1 import make_bindings_v1, bindings_sha256_v1
from relativity_kernel_dsl.visilang_pipeline_intent_v1 import (
    draft_intent_v1, intent_sha256_v1, check_intent_v1, render_report_v1,
)


def main():
    sha = lambda data: hashlib.sha256(data).hexdigest()
    schema = parse_record_v1('record Cell:\n    count: i32\n')
    # Fixed host snapshots; their bytes are not obtained by executing a candidate.
    states = tuple(prepare_records_v1(pack_records_v1(schema,
        (make_record_v1(schema, {'count': value}),), 'AOS')) for value in (4, 7))
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(CAPABILITY_IDENTITY,
        HEADLESS_EXECUTABLE, None, sha(b'intent demo fixture only; no production qualification')),))
    bindings = make_bindings_v1('demo-bindings', 'r1', schemas=(('Cell', schema),),
        snapshots=tuple(zip(('start', 'finish'), states)))
    source = {'schema': 'visilang.pipeline-source.v1', 'pipeline_id': 'demo/add-three',
        'profile': 'layout32-v1', 'bindings': {'id': 'demo-bindings', 'revision': 'r1'},
        'record': 'Cell', 'snapshots': ['start', 'finish'], 'max_steps': 7,
        'stages': [{'id': 'add', 'operation': 'CHECKED_ADD_CONSTANT_V1', 'member': 'count',
                    'dtype': 'i32', 'operand': 3, 'max_steps': 7}]}
    requirements = (json.dumps(source, indent=2)+'\n').encode()
    host = dict(bindings=bindings, catalog=catalog, expected_bindings_sha256=bindings_sha256_v1(bindings),
        expected_catalog_sha256=sha(catalog_bytes_v1(catalog)))
    intent = draft_intent_v1(requirements, **host)
    # Retain this host pin before accepting or generating a candidate. The
    # candidate never supplies its own approval or requirement identity.
    host_intent_pin = intent_sha256_v1(intent)
    source['stages'][0]['operand'] = 4
    candidate = (json.dumps(source, indent=2)+'\n').encode()
    report = check_intent_v1(candidate, **host, intent=intent, expected_intent_sha256=host_intent_pin)
    if json.loads(report.document)['status'] != 'MISMATCH':
        raise ValueError('changed operand unexpectedly matched frozen requirements')
    print(render_report_v1(report))


if __name__ == '__main__':
    main()
