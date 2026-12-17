"""Opt-in host-pinned contracts for the unchanged bounded field executor.

Declarations and checked plans are inert. Pins are a trusted-caller custody
contract, not authentication, source admission, a sandbox, or mathematical proof.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import re
import struct

from . import ast_nodes as A, _ir_model as M, field_execution_v1 as E
from .typed_ir import lower_module, dump_module, validate_module
from .record_fields_v1 import (
    MAX_RECORDS, PackedRecordsV1, canonical_json_v1, schema_from_document_v1,
    unpack_records_v1,
)
from .sparse_fields_v1 import load_sparse_v1
from .layout_interpreter_v1 import ExecutionEvidenceV1
from .execution_graph_capabilities_v1 import (
    CapabilityIdentityV1, CapabilityCatalogEntryV1, CapabilityCatalogV1,
    HEADLESS_EXECUTABLE, dump_capability_catalog_v1,
)

CAPABILITY_IDENTITY = CapabilityIdentityV1('field/checked-add-constant/v1',
    'field.pointwise.checked-add/v1', 'field_execution_v1.execute_prepared_v1', 'layout-ir-cpu-reference')
LAWS = ('PINNED_INPUT_AND_SCHEMA', 'NO_CAPABILITY_ESCALATION', 'SCALAR_MEMBER_ONLY',
        'FROZEN_TOPOLOGY', 'FRAME_PRESERVATION', 'CHECKED_ARITHMETIC',
        'NO_PARTIAL_RESULT_ON_FAILURE', 'DETERMINISTIC_REPLAY', 'BOUNDED_INTERPRETER_STEPS')
CONTRACT_LIMIT = 4 * 1024 * 1024
CATALOG_LIMIT = 1024 * 1024
NUMERIC_POLICY = 'layout32-v1.checked-add-v1'


class ContractErrorV1(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


@dataclass(frozen=True, slots=True)
class OperationContractV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class CheckedOperationPlanV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class ContractExecutionResultV1:
    output: object
    output_snapshot: bytes
    receipt: bytes
    replay: bytes


def _require(ok, code, message):
    if not ok:
        raise ContractErrorV1(code, message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _pin(data, expected, name):
    _require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected) is not None
             and _sha(data) == expected, 'PIN_MISMATCH', f'{name} differs from the independently retained pin')


def _json(data, limit=CONTRACT_LIMIT):
    _require(type(data) is bytes and len(data) <= limit, 'INVALID_DOCUMENT', 'document exceeds bounds')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'INVALID_DOCUMENT', 'duplicate JSON key')
            result[key] = value
        return result
    try:
        doc = json.loads(data, object_pairs_hook=unique)
        _require(type(doc) is dict and canonical_json_v1(doc) == data,
                 'INVALID_DOCUMENT', 'canonical JSON object required')
        return doc
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ContractErrorV1('INVALID_DOCUMENT', 'invalid canonical document') from exc


def load_contract_v1(data: bytes) -> OperationContractV1:
    doc = _json(data)
    _require(set(doc) == {'schema', 'contract_id', 'binding', 'operation', 'capability', 'effects',
                         'limits', 'laws', 'numeric_policy'}, 'INVALID_CONTRACT', 'contract inventory differs')
    _require(doc['schema'] == 'relativity.operation-contract/v1'
        and type(doc['contract_id']) is str
        and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_./-]{0,127}', doc['contract_id']) is not None
        and '..' not in doc['contract_id'].split('/')
        and doc['laws'] == list(LAWS) and doc['numeric_policy'] == NUMERIC_POLICY,
        'INVALID_CONTRACT', 'unsupported schema, identity, law set or numeric policy')
    limits = doc['limits']
    _require(type(limits) is dict and set(limits) == {'max_steps', 'max_invocations'}
        and type(limits['max_steps']) is int and 0 <= limits['max_steps'] <= E.MAX_STEPS
        and type(limits['max_invocations']) is int and 0 <= limits['max_invocations'] <= MAX_RECORDS,
        'INVALID_CONTRACT', 'invalid contract limits')
    return OperationContractV1(data)


def contract_sha256_v1(contract: OperationContractV1) -> str:
    _require(type(contract) is OperationContractV1, 'INVALID_CONTRACT', 'exact contract required')
    return _sha(load_contract_v1(contract.document).document)


def catalog_bytes_v1(catalog: CapabilityCatalogV1) -> bytes:
    _require(type(catalog) is CapabilityCatalogV1 and type(catalog.entries) is tuple
             and len(catalog.entries) <= 256, 'INVALID_CATALOG', 'bounded exact catalog required')
    try:
        data = dump_capability_catalog_v1(catalog).encode('ascii')
        _require(len(data) <= CATALOG_LIMIT, 'INVALID_CATALOG', 'catalog exceeds byte limit')
        return data
    except (TypeError, ValueError) as exc:
        raise ContractErrorV1('INVALID_CATALOG', 'invalid host catalog') from exc


def load_catalog_v1(data: bytes) -> CapabilityCatalogV1:
    doc = _json(data, CATALOG_LIMIT)
    _require(set(doc) == {'entries'} and type(doc['entries']) is list and len(doc['entries']) <= 256,
             'INVALID_CATALOG', 'catalog inventory differs')
    entries = []
    try:
        for row in doc['entries']:
            _require(type(row) is dict and set(row) == {'identity', 'status', 'unsupported_reason', 'evidence_sha256'}
                and type(row['identity']) is dict and set(row['identity']) == {
                    'operation_ref', 'capability', 'artifact_route', 'target'}, 'INVALID_CATALOG', 'invalid catalog entry')
            entries.append(CapabilityCatalogEntryV1(CapabilityIdentityV1(**row['identity']),
                row['status'], row['unsupported_reason'], row['evidence_sha256']))
        catalog = CapabilityCatalogV1(tuple(entries))
        _require(catalog_bytes_v1(catalog) == data, 'INVALID_CATALOG', 'catalog is not canonical')
        return catalog
    except (TypeError, ValueError) as exc:
        raise ContractErrorV1('INVALID_CATALOG', 'invalid catalog record') from exc


def _metadata(p):
    _require(type(p) is E.PreparedFieldV1 and type(p.input_bytes) is bytes
        and len(p.input_bytes) <= E.MAX_DOCUMENT_BYTES and type(p.coordinates) is tuple
        and len(p.coordinates) <= MAX_RECORDS and type(p.locations) is tuple
        and len(p.locations) == len(p.coordinates), 'INVALID_INPUT', 'invalid prepared snapshot')
    for key in ('mode', 'layout', 'input_sha256', 'schema_sha256', 'topology_sha256'):
        _require(type(getattr(p, key)) is str and len(getattr(p, key)) <= 64,
                 'INVALID_INPUT', 'invalid prepared identity')
    for coordinate, location in zip(p.coordinates, p.locations):
        _require(type(coordinate) is tuple and 1 <= len(coordinate) <= 3
            and type(location) is tuple and len(location) == 2
            and all(type(x) is int and 0 <= x < MAX_RECORDS for x in coordinate + location),
            'INVALID_INPUT', 'invalid bounded coordinate/location table')
    return {'input_sha256': p.input_sha256, 'schema_sha256': p.schema_sha256,
        'topology_sha256': p.topology_sha256, 'mode': p.mode, 'layout': p.layout,
        'coordinates': p.coordinates, 'locations': p.locations}


def _context(p, op, expected_input_sha256):
    supplied = canonical_json_v1(_metadata(p))
    _pin(p.input_bytes, expected_input_sha256, 'input')
    try:
        fresh = E.prepare_snapshot_v1(p.mode, p.input_bytes, expected_input_sha256)
        _require(supplied == canonical_json_v1(_metadata(fresh)), 'INVALID_INPUT', 'prepared table differs from input')
        doc = json.loads(fresh.input_bytes)
        schema = schema_from_document_v1(doc['record'] if fresh.mode == 'RECORDS' else doc['spec']['record'])
        _require(type(op) is E.AddConstantV1 and all(type(x) is str and len(x) <= 128 for x in (
            op.schema_sha256, op.member, op.dtype, op.kind, op.numeric_profile)), 'INVALID_OPERATION', 'exact operation required')
        normalized = E.add_constant_v1(schema, op.member, op.operand)
        _require(canonical_json_v1(asdict(op)) == canonical_json_v1(asdict(normalized)),
                 'INVALID_OPERATION', 'operation differs from admitted normalized operation')
        return fresh, schema, normalized
    except (ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, ContractErrorV1):
            raise
        raise ContractErrorV1('INVALID_INPUT', 'invalid prepared input or operation') from exc


def _derive_ir(op, schema, coordinates):
    # Independently construct the sole admitted program. No supplied effect list
    # or supplied arbitrary IR is trusted. Its hash must match execution later.
    ast = A.Module([A.FieldDecl('src', op.dtype), A.FieldDecl('dst', op.dtype)], [], [
        A.KernelDecl('checked_add', [A.Param('n', 'i32')], [A.ForRange('i', A.Name('n'), [
            A.Assign(A.Index(A.Name('dst'), A.Name('i')), A.BinOp('+',
                A.Index(A.Name('src'), A.Name('i')), A.Literal(op.operand, op.dtype == 'u32')))
        ])])])
    module = lower_module(ast, source_id='field-operation:' + _sha(canonical_json_v1(asdict(op))))
    _require(not validate_module(module) and not module.functions and len(module.entries) == 1,
             'EFFECT_MISMATCH', 'invalid admitted TypedIR')
    entry = module.entries[0]
    _require(len(module.resources) == 2 and len(entry.body) == 1 and type(entry.body[0]) is M.ParallelFor,
             'EFFECT_MISMATCH', 'unexpected resources or control flow')
    loop = entry.body[0]
    _require(len(loop.body) == 1 and type(loop.body[0]) is M.Store, 'EFFECT_MISMATCH', 'one store required')
    store = loop.body[0]
    _require(type(store.value) is M.Binary and store.value.operator == '+'
        and type(store.value.left) is M.Load and type(store.value.right) is M.Constant,
        'EFFECT_MISMATCH', 'unexpected arithmetic or effectful expression')
    load = store.value.left
    _require(store.operator is None and store.resource == module.resources[1].id
        and load.resource == module.resources[0].id
        and all(type(index) is M.ValueRef and index.symbol == loop.index.id for index in (load.index, store.index))
        and tuple((e.resource, e.mode) for e in entry.effects) == (
            (module.resources[1].id, M.AccessMode.WRITE), (module.resources[0].id, M.AccessMode.READ)),
        'EFFECT_MISMATCH', 'actual TypedIR reads/writes differ from the admitted projection')
    effects = {'validation_scope': 'ENTIRE_PINNED_INPUT', 'validation_reads': [m.name for m in schema.members],
        'compute_reads': [op.member], 'writes': [op.member], 'coordinates': [list(c) for c in coordinates],
        'external_effects': []}
    return _sha(dump_module(module).encode()), effects


def _contract_document(p, schema, op, catalog_data, contract_id, max_steps):
    _, effects = _derive_ir(op, schema, p.coordinates)
    binding = _metadata(p)
    del binding['coordinates']; del binding['locations']
    return {'schema': 'relativity.operation-contract/v1', 'contract_id': contract_id,
        'binding': binding, 'operation': asdict(op),
        'capability': {'identity': asdict(CAPABILITY_IDENTITY), 'catalog_sha256': _sha(catalog_data)},
        'effects': effects, 'limits': {'max_steps': max_steps, 'max_invocations': len(p.coordinates)},
        'laws': list(LAWS), 'numeric_policy': NUMERIC_POLICY}


def draft_contract_v1(prepared, operation, catalog, *, contract_id, max_steps=E.MAX_STEPS):
    """Create inert requirements for host review. Drafting grants no permission."""
    _metadata(prepared)
    p, schema, op = _context(prepared, operation, prepared.input_sha256)
    return load_contract_v1(canonical_json_v1(_contract_document(p, schema, op,
        catalog_bytes_v1(catalog), contract_id, max_steps)))


def check_contract_v1(prepared, operation, contract, *, catalog, expected_input_sha256,
                      expected_contract_sha256, expected_catalog_sha256, max_steps):
    _require(type(contract) is OperationContractV1, 'INVALID_CONTRACT', 'exact contract required')
    doc = _json(load_contract_v1(contract.document).document)
    _pin(contract.document, expected_contract_sha256, 'contract')
    catalog_data = catalog_bytes_v1(catalog)
    _pin(catalog_data, expected_catalog_sha256, 'catalog')
    p, schema, op = _context(prepared, operation, expected_input_sha256)
    expected = _contract_document(p, schema, op, catalog_data, doc['contract_id'], doc['limits']['max_steps'])
    _require(canonical_json_v1(expected) == contract.document, 'CONTRACT_MISMATCH', 'requirements differ from input, operation or effects')
    candidates = [entry for entry in catalog.entries if entry.identity == CAPABILITY_IDENTITY]
    _require(len(candidates) == 1 and candidates[0].status == HEADLESS_EXECUTABLE,
             'CAPABILITY_DENIED', 'host catalog does not classify this exact route and target as executable')
    _require(type(max_steps) is int and 0 <= max_steps <= doc['limits']['max_steps']
             and 7 * len(p.coordinates) <= max_steps, 'BUDGET_DENIED', 'requested budget exceeds contract or cannot complete the bounded operation')
    typed_sha, effects = _derive_ir(op, schema, p.coordinates)
    return CheckedOperationPlanV1(canonical_json_v1({'schema': 'relativity.checked-operation-plan/v1',
        'status': 'CHECKED_AGAINST_IR', 'formal_proof': 'NOT_PROVED', 'execution': 'NOT_RUN',
        'contract_sha256': expected_contract_sha256, 'catalog_sha256': expected_catalog_sha256,
        'input_sha256': expected_input_sha256, 'capability_entry_sha256': _sha(canonical_json_v1(asdict(candidates[0]))),
        'binding': _metadata(p), 'typed_ir_sha256': typed_sha, 'effects': effects,
        'max_steps': max_steps, 'required_steps': 7 * len(p.coordinates), 'source_authority': 'NOT_GRANTED'}))


def _rows(p):
    """Decode validated full storage, including preserved/inactive slots."""
    doc = json.loads(p.input_bytes)
    if p.mode == 'RECORDS':
        schema = schema_from_document_v1(doc['record'])
        packed = PackedRecordsV1(schema, doc['extent'], doc['layout'],
            tuple((name, bytes.fromhex(data)) for name, data in doc['buffers']))
        return schema, (unpack_records_v1(packed),)
    field = load_sparse_v1(p.input_bytes, p.input_sha256)
    return field.spec.record, tuple(unpack_records_v1(b.storage) for b in field.blocks)


def _postconditions(p, op, checked, result, max_steps):
    _require(type(result) is E.FieldExecutionResultV1, 'POSTCONDITION_FAILED', 'unexpected executor result')
    try:
        out = E.prepare_snapshot_v1(p.mode, result.output_snapshot, _sha(result.output_snapshot))
        returned = (E.prepare_records_v1(result.output, active_indices=tuple(c[0] for c in p.coordinates))
                    if p.mode == 'RECORDS' else E.prepare_sparse_v1(result.output))
        _require(returned.input_bytes == out.input_bytes, 'POSTCONDITION_FAILED', 'returned state differs from snapshot')
        before_meta, after_meta = _metadata(p), _metadata(out)
        del before_meta['input_sha256']; del after_meta['input_sha256']
        _require(canonical_json_v1(before_meta) == canonical_json_v1(after_meta),
                 'POSTCONDITION_FAILED', 'topology, schema, layout or selection changed')
        schema, before_rows = _rows(p)
        _, after_rows = _rows(out)
        member = next(i for i, m in enumerate(schema.members) if m.name == op.member)
        selected = set(p.locations)
        _require(tuple(map(len, before_rows)) == tuple(map(len, after_rows)), 'POSTCONDITION_FAILED', 'storage shape changed')
        for b, (left, right) in enumerate(zip(before_rows, after_rows)):
            for s, (before, after) in enumerate(zip(left, right)):
                expected = list(before.values)
                if (b, s) in selected:
                    value = expected[member] + op.operand
                    if op.dtype == 'f32':
                        value = struct.unpack('<f', struct.pack('<f', value))[0]
                        _require(math.isfinite(value), 'POSTCONDITION_FAILED', 'nonfinite arithmetic')
                    else:
                        lower, upper = (-2**31, 2**31-1) if op.dtype == 'i32' else (0, 2**32-1)
                        _require(lower <= value <= upper, 'POSTCONDITION_FAILED', 'overflowed arithmetic')
                    expected[member] = value
                _require(canonical_json_v1(expected) == canonical_json_v1(after.values),
                         'POSTCONDITION_FAILED', 'arithmetic or frame-preservation law failed')
        receipt = _json(result.receipt)
        required = {'schema': 'relativity.field-execution-receipt/v1', 'status': 'PASS',
            'backend': 'LAYOUT_IR_CPU_REFERENCE', 'operation': asdict(op),
            'operation_sha256': _sha(canonical_json_v1(asdict(op))),
            'input_sha256': p.input_sha256, 'output_sha256': out.input_sha256,
            'schema_sha256': p.schema_sha256, 'topology_sha256': p.topology_sha256,
            'mode': p.mode, 'layout': p.layout, 'visited_coordinates': p.coordinates,
            'locations': p.locations, 'max_steps': max_steps, 'invocations': len(p.coordinates),
            'source_authority': 'NOT_GRANTED', 'native_execution': 'NOT_RUN', 'performance': 'NOT_QUALIFIED'}
        _require(set(receipt) == set(required) | {'interpreter'} and
            canonical_json_v1({k: receipt[k] for k in required}) == canonical_json_v1(required),
            'POSTCONDITION_FAILED', 'executor receipt binding differs')
        evidence = receipt['interpreter']
        _require(type(evidence) is dict and set(evidence) == {f.name for f in fields(ExecutionEvidenceV1)}
            and evidence.get('schema') == 'relativity.layout-execution-evidence/v1'
            and evidence.get('claim') == 'headless LayoutIR interpreter parity only'
            and evidence.get('entry_id') == 'e0' and evidence.get('layout_id') == p.layout
            and evidence.get('typed_ir_sha256') == checked['typed_ir_sha256']
            and type(evidence.get('steps')) is int and evidence['steps'] == checked['required_steps']
            and canonical_json_v1(evidence.get('active_invocations')) == canonical_json_v1(list(range(len(p.coordinates))))
            and evidence.get('canaries_preserved') is True and evidence.get('padding_zero_before') is True
            and evidence.get('padding_zero_after') is True and evidence.get('direct_native_executed') is False
            and evidence.get('native_execution_verified') is False,
            'POSTCONDITION_FAILED', 'executed IR, work trace or memory checks differ')
        for key in ('layout_ir_sha256', 'resolution_sha256', 'input_sha256', 'output_sha256'):
            _require(type(evidence[key]) is str and re.fullmatch('[0-9a-f]{64}', evidence[key]) is not None,
                     'POSTCONDITION_FAILED', 'invalid interpreter digest')
        buffer_names = {
            'DENSE': [f'physical:resource:r{i}:dense' for i in range(2)],
            'SOA': [f'physical:bundle:projection:member:r{i}:soa' for i in range(2)],
            'AOS': ['physical:bundle:projection:aos'],
        }[p.layout]
        for key in ('input_buffer_sha256', 'output_buffer_sha256'):
            rows = evidence[key]
            _require(type(rows) is list and len(rows) == len(buffer_names)
                and all(type(row) is list and len(row) == 2 and row[0] == name
                    and type(row[1]) is str and re.fullmatch('[0-9a-f]{64}', row[1]) is not None
                    for row, name in zip(rows, buffer_names)),
                'POSTCONDITION_FAILED', 'invalid interpreter buffer identity or digest')
        replay = _json(result.replay, E.MAX_DOCUMENT_BYTES)
        _require(canonical_json_v1(replay) == canonical_json_v1({
            'schema': 'relativity.field-execution-replay/v1', 'mode': p.mode,
            'input': json.loads(p.input_bytes), 'operation': asdict(op), 'max_steps': max_steps, 'receipt': receipt}),
            'POSTCONDITION_FAILED', 'executor replay differs from input and receipt')
        return out
    except (ValueError, TypeError, KeyError, OverflowError, struct.error) as exc:
        if isinstance(exc, ContractErrorV1) and exc.code == 'POSTCONDITION_FAILED':
            raise
        raise ContractErrorV1('POSTCONDITION_FAILED', 'invalid returned execution artifact') from exc


def execute_contract_v1(prepared, operation, contract, checked_plan, *, catalog,
                         expected_input_sha256, expected_contract_sha256, expected_catalog_sha256, max_steps):
    plan = check_contract_v1(prepared, operation, contract, catalog=catalog,
        expected_input_sha256=expected_input_sha256, expected_contract_sha256=expected_contract_sha256,
        expected_catalog_sha256=expected_catalog_sha256, max_steps=max_steps)
    _require(type(checked_plan) is CheckedOperationPlanV1 and type(checked_plan.document) is bytes
        and checked_plan.document == plan.document, 'PLAN_MISMATCH', 'checked plan must be freshly reconstructible')
    p, _, op = _context(prepared, operation, expected_input_sha256)
    try:
        executed = E.execute_prepared_v1(p, op, expected_input_sha256=expected_input_sha256, max_steps=max_steps)
    except ValueError as exc:
        raise ContractErrorV1('EXECUTION_FAILED', 'executor rejected the operation; no result published') from exc
    out = _postconditions(p, op, _json(plan.document), executed, max_steps)
    receipt = canonical_json_v1({'schema': 'relativity.contract-execution-receipt/v1', 'status': 'PASS',
        'contract_sha256': expected_contract_sha256, 'catalog_sha256': expected_catalog_sha256,
        'checked_plan_sha256': _sha(plan.document), 'input_sha256': expected_input_sha256,
        'output_sha256': out.input_sha256, 'execution_receipt_sha256': _sha(executed.receipt),
        'execution_replay_sha256': _sha(executed.replay), 'checks': 'IR_AND_RUNTIME_CHECKS_PASSED',
        'formal_proof': 'NOT_PROVED', 'source_authority': 'NOT_GRANTED', 'native_execution': 'NOT_RUN',
        'performance': 'NOT_QUALIFIED'})
    replay = canonical_json_v1({'schema': 'relativity.contract-execution-replay/v1',
        'contract': json.loads(contract.document), 'catalog': json.loads(catalog_bytes_v1(catalog)),
        'checked_plan': json.loads(plan.document), 'execution_replay': json.loads(executed.replay),
        'receipt': json.loads(receipt)})
    _require(len(replay) <= E.MAX_DOCUMENT_BYTES, 'LIMIT_EXCEEDED', 'contract replay exceeds document limit')
    return ContractExecutionResultV1(executed.output, executed.output_snapshot, receipt, replay)


def replay_contract_v1(data, expected_replay_sha256, *, expected_contract_sha256,
                        expected_catalog_sha256, expected_input_sha256):
    doc = _json(data, E.MAX_DOCUMENT_BYTES)
    _pin(data, expected_replay_sha256, 'replay')
    _require(set(doc) == {'schema', 'contract', 'catalog', 'checked_plan', 'execution_replay', 'receipt'}
        and doc['schema'] == 'relativity.contract-execution-replay/v1', 'INVALID_DOCUMENT', 'invalid replay envelope')
    contract = load_contract_v1(canonical_json_v1(doc['contract']))
    catalog = load_catalog_v1(canonical_json_v1(doc['catalog']))
    # Recheck host pins and capability status before any arithmetic dispatch.
    _pin(contract.document, expected_contract_sha256, 'contract')
    _pin(catalog_bytes_v1(catalog), expected_catalog_sha256, 'catalog')
    inner = doc['execution_replay']
    _require(type(inner) is dict and set(inner) == {'schema', 'mode', 'input', 'operation', 'max_steps', 'receipt'}
        and inner['schema'] == 'relativity.field-execution-replay/v1',
             'INVALID_DOCUMENT', 'invalid inner replay')
    try:
        p = E.prepare_snapshot_v1(inner['mode'], canonical_json_v1(inner['input']), expected_input_sha256)
        _require(type(inner['operation']) is dict and set(inner['operation']) == {
            'schema_sha256', 'member', 'dtype', 'operand', 'kind', 'numeric_profile'},
            'INVALID_OPERATION', 'invalid replay operation')
        op = E.AddConstantV1(**inner['operation'])
        plan = CheckedOperationPlanV1(canonical_json_v1(doc['checked_plan']))
        result = execute_contract_v1(p, op, contract, plan, catalog=catalog,
            expected_input_sha256=expected_input_sha256, expected_contract_sha256=expected_contract_sha256,
            expected_catalog_sha256=expected_catalog_sha256, max_steps=inner['max_steps'])
    except (ValueError, TypeError) as exc:
        if isinstance(exc, ContractErrorV1):
            raise
        raise ContractErrorV1('INVALID_DOCUMENT', 'invalid replay input') from exc
    _require(result.replay == data, 'REPLAY_MISMATCH', 'recomputed contract execution differs from saved replay')
    return result
