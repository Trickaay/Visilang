"""Bounded sequential composition of frozen operation contracts.

Host-retained pins bind intent; they are not authentication or source admission.
The unchanged operation-contract executor remains the trusted execution seam.
"""
from dataclasses import dataclass
import hashlib
import json
import re

from . import operation_contract_v1 as C, field_execution_v1 as E
from .record_fields_v1 import canonical_json_v1

MAX_STAGES = 8
MAX_DOCUMENT_BYTES = 40 * 1024 * 1024
MAX_REPLAY_BYTES = 80 * 1024 * 1024
LAWS = ('ORDERED_STAGES', 'FROZEN_INTERMEDIATE_STATES', 'COMPATIBLE_STATE_DOMAIN',
        'ALL_STAGES_CHECKED_BEFORE_DISPATCH', 'AGGREGATE_STEP_BUDGET',
        'NO_PIPELINE_SUCCESS_ON_FAILURE', 'DETERMINISTIC_PIPELINE_REPLAY')


class PipelineErrorV1(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


@dataclass(frozen=True, slots=True)
class PipelineContractV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class CheckedPipelinePlanV1:
    document: bytes


@dataclass(frozen=True, slots=True)
class PipelineExecutionResultV1:
    output: object
    output_snapshot: bytes
    receipt: bytes
    replay: bytes


def _require(condition, code, message):
    if not condition:
        raise PipelineErrorV1(code, message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pin(data, expected, label):
    _require(_digest(expected) and _sha(data) == expected, 'PIN_MISMATCH', f'{label} differs from retained pin')


def _json(data, limit=MAX_DOCUMENT_BYTES):
    _require(type(data) is bytes and len(data) <= limit, 'INVALID_DOCUMENT', 'bounded exact bytes required')
    def unique(pairs):
        doc = {}
        for key, value in pairs:
            _require(key not in doc, 'INVALID_DOCUMENT', 'duplicate JSON key')
            doc[key] = value
        return doc
    try:
        doc = json.loads(data, object_pairs_hook=unique)
        _require(type(doc) is dict and canonical_json_v1(doc) == data,
                 'INVALID_DOCUMENT', 'canonical JSON object required')
        return doc
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        raise PipelineErrorV1('INVALID_DOCUMENT', 'invalid canonical document') from exc


def _schema(doc):
    _require(set(doc) == {'schema', 'pipeline_id', 'mode', 'catalog_sha256', 'snapshots', 'stages', 'max_steps', 'laws'},
             'INVALID_PIPELINE', 'pipeline inventory differs')
    _require(doc['schema'] == 'relativity.pipeline-contract/v1'
        and type(doc['pipeline_id']) is str
        and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_./-]{0,127}', doc['pipeline_id']) is not None
        and '..' not in doc['pipeline_id'].split('/') and doc['mode'] in ('RECORDS', 'SPARSE')
        and _digest(doc['catalog_sha256']) and doc['laws'] == list(LAWS),
        'INVALID_PIPELINE', 'unsupported identity, version, mode or laws')
    stages, snapshots = doc['stages'], doc['snapshots']
    _require(type(stages) is list and 1 <= len(stages) <= MAX_STAGES
        and type(snapshots) is list and len(snapshots) == len(stages) + 1
        and all(type(s) is dict for s in snapshots), 'INVALID_PIPELINE', 'bounded nonempty chain required')
    _require(type(doc['max_steps']) is int and 0 <= doc['max_steps'] <= E.MAX_STEPS,
             'BUDGET_DENIED', 'invalid pipeline ceiling')
    for stage in stages:
        _require(type(stage) is dict and set(stage) == {'contract', 'input_sha256', 'output_sha256', 'max_steps'}
            and type(stage['contract']) is dict and _digest(stage['input_sha256']) and _digest(stage['output_sha256'])
            and type(stage['max_steps']) is int and 0 <= stage['max_steps'] <= E.MAX_STEPS,
            'INVALID_PIPELINE', 'invalid stage declaration')


def load_pipeline_v1(data):
    doc = _json(data)
    _schema(doc)
    return PipelineContractV1(data)


def pipeline_sha256_v1(pipeline):
    _require(type(pipeline) is PipelineContractV1, 'INVALID_PIPELINE', 'exact pipeline required')
    return _sha(load_pipeline_v1(pipeline.document).document)


def draft_pipeline_v1(contracts, snapshots, *, pipeline_id, max_steps, stage_max_steps, catalog):
    """Assemble inert requirements from separately supplied frozen snapshots."""
    _require(type(contracts) is tuple and 1 <= len(contracts) <= MAX_STAGES
        and type(snapshots) is tuple and len(snapshots) == len(contracts) + 1
        and type(stage_max_steps) is tuple and len(stage_max_steps) == len(contracts),
        'INVALID_PIPELINE', 'bounded immutable stage/snapshot tuples required')
    _require(all(type(s) is bytes for s in snapshots) and sum(map(len, snapshots)) <= MAX_DOCUMENT_BYTES,
             'INVALID_DOCUMENT', 'snapshot budget exceeded')
    try:
        documents = []
        for contract in contracts:
            _require(type(contract) is C.OperationContractV1, 'INVALID_PIPELINE', 'exact operation contracts required')
            documents.append(json.loads(C.load_contract_v1(contract.document).document))
        mode = documents[0]['binding']['mode']
        doc = {'schema': 'relativity.pipeline-contract/v1', 'pipeline_id': pipeline_id, 'mode': mode,
            'catalog_sha256': _sha(C.catalog_bytes_v1(catalog)), 'snapshots': [_json(s) for s in snapshots],
            'stages': [{'contract': c, 'input_sha256': _sha(snapshots[i]), 'output_sha256': _sha(snapshots[i+1]),
                        'max_steps': stage_max_steps[i]} for i, c in enumerate(documents)],
            'max_steps': max_steps, 'laws': list(LAWS)}
        return load_pipeline_v1(canonical_json_v1(doc))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        if isinstance(exc, PipelineErrorV1):
            raise
        raise PipelineErrorV1('INVALID_PIPELINE', 'invalid draft requirements') from exc


def _domain(p):
    return {'mode': p.mode, 'schema_sha256': p.schema_sha256, 'topology_sha256': p.topology_sha256,
            'layout': p.layout, 'coordinates': p.coordinates, 'locations': p.locations}


def _check(pipeline, *, catalog, expected_pipeline_sha256, expected_catalog_sha256, expected_input_sha256, max_steps):
    _require(type(pipeline) is PipelineContractV1, 'INVALID_PIPELINE', 'exact pipeline required')
    doc = _json(load_pipeline_v1(pipeline.document).document)
    _pin(pipeline.document, expected_pipeline_sha256, 'pipeline')
    try:
        catalog_data = C.catalog_bytes_v1(catalog)
        _pin(catalog_data, expected_catalog_sha256, 'catalog')
        _require(doc['catalog_sha256'] == expected_catalog_sha256, 'CONTRACT_MISMATCH', 'catalog binding differs')
        snapshots = tuple(canonical_json_v1(s) for s in doc['snapshots'])
        _pin(snapshots[0], expected_input_sha256, 'initial input')
        _require(type(max_steps) is int and 0 <= max_steps <= doc['max_steps']
            and sum(s['max_steps'] for s in doc['stages']) <= max_steps,
            'BUDGET_DENIED', 'allocated stage budgets exceed requested/pinned ceiling')
        prepared = tuple(E.prepare_snapshot_v1(doc['mode'], s, _sha(s)) for s in snapshots)
        domain = canonical_json_v1(_domain(prepared[0]))
        _require(all(canonical_json_v1(_domain(p)) == domain for p in prepared),
                 'DOMAIN_MISMATCH', 'schema, layout, topology or selection changes across chain')
        contexts, summaries, effects = [], [], []
        for i, stage in enumerate(doc['stages']):
            _require(stage['input_sha256'] == prepared[i].input_sha256
                and stage['output_sha256'] == prepared[i+1].input_sha256,
                'LINK_MISMATCH', 'stage does not bind frozen adjacent snapshots')
            contract = C.load_contract_v1(canonical_json_v1(stage['contract']))
            operation = E.AddConstantV1(**stage['contract']['operation'])
            pins = dict(catalog=catalog, expected_input_sha256=stage['input_sha256'],
                expected_contract_sha256=_sha(contract.document), expected_catalog_sha256=expected_catalog_sha256,
                max_steps=stage['max_steps'])
            plan = C.check_contract_v1(prepared[i], operation, contract, **pins)
            info = json.loads(plan.document)
            contexts.append((prepared[i], operation, contract, plan, pins))
            effects.append(info['effects'])
            summaries.append({'index': i, 'contract_sha256': _sha(contract.document),
                'checked_plan_sha256': _sha(plan.document), 'input_sha256': stage['input_sha256'],
                'output_sha256': stage['output_sha256'], 'max_steps': stage['max_steps'],
                'required_steps': info['required_steps']})
        plan = CheckedPipelinePlanV1(canonical_json_v1({'schema': 'relativity.checked-pipeline-plan/v1',
            'status': 'COMPOSITION_CHECKED', 'execution': 'NOT_RUN', 'formal_proof': 'NOT_PROVED',
            'source_authority': 'NOT_GRANTED', 'pipeline_sha256': expected_pipeline_sha256,
            'catalog_sha256': expected_catalog_sha256, 'input_sha256': expected_input_sha256,
            'output_sha256': prepared[-1].input_sha256, 'domain': _domain(prepared[0]),
            'stage_count': len(contexts), 'stages': summaries, 'ordered_effects': effects,
            'effects': {key: sorted(set(value for effect in effects for value in effect[key]))
                        for key in ('validation_reads', 'compute_reads', 'writes', 'external_effects')},
            'max_steps': max_steps, 'allocated_steps': sum(s['max_steps'] for s in doc['stages']),
            'required_steps': sum(s['required_steps'] for s in summaries)}))
        return doc, contexts, plan
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        if isinstance(exc, PipelineErrorV1):
            raise
        raise PipelineErrorV1('COMPOSITION_DENIED', 'snapshot or operation contract failed checking') from exc


def check_pipeline_v1(pipeline, *, catalog, expected_pipeline_sha256, expected_catalog_sha256, expected_input_sha256, max_steps):
    """Check every stage and every link without invoking the executor."""
    return _check(pipeline, catalog=catalog, expected_pipeline_sha256=expected_pipeline_sha256,
        expected_catalog_sha256=expected_catalog_sha256, expected_input_sha256=expected_input_sha256,
        max_steps=max_steps)[2]


def _stage_packet(packet, context, expected_output, catalog):
    p, op, c, cp, pins = context
    _require(type(packet) is dict and set(packet) == {'schema', 'contract', 'catalog', 'checked_plan', 'execution_replay', 'receipt'}
        and packet['schema'] == 'relativity.contract-execution-replay/v1'
        and canonical_json_v1(packet['contract']) == c.document
        and canonical_json_v1(packet['catalog']) == C.catalog_bytes_v1(catalog)
        and canonical_json_v1(packet['checked_plan']) == cp.document,
        'STAGE_EVIDENCE_MISMATCH', 'stage replay requirements differ')
    inner = packet['execution_replay']
    _require(type(inner) is dict and set(inner) == {'schema', 'mode', 'input', 'operation', 'max_steps', 'receipt'}
        and inner['schema'] == 'relativity.field-execution-replay/v1' and inner['mode'] == p.mode
        and canonical_json_v1(inner['input']) == p.input_bytes
        and canonical_json_v1(inner['operation']) == canonical_json_v1(json.loads(c.document)['operation'])
        and type(inner['max_steps']) is int and inner['max_steps'] == pins['max_steps']
        and type(inner['receipt']) is dict,
        'STAGE_EVIDENCE_MISMATCH', 'inner stage replay differs')
    expected = {'schema': 'relativity.contract-execution-receipt/v1', 'status': 'PASS',
        'contract_sha256': pins['expected_contract_sha256'], 'catalog_sha256': pins['expected_catalog_sha256'],
        'checked_plan_sha256': _sha(cp.document), 'input_sha256': p.input_sha256,
        'output_sha256': expected_output, 'execution_receipt_sha256': _sha(canonical_json_v1(inner['receipt'])),
        'execution_replay_sha256': _sha(canonical_json_v1(inner)), 'checks': 'IR_AND_RUNTIME_CHECKS_PASSED',
        'formal_proof': 'NOT_PROVED', 'source_authority': 'NOT_GRANTED', 'native_execution': 'NOT_RUN',
        'performance': 'NOT_QUALIFIED'}
    _require(canonical_json_v1(packet['receipt']) == canonical_json_v1(expected),
             'STAGE_EVIDENCE_MISMATCH', 'stage receipt inventory, bindings or qualification differs')


def execute_pipeline_v1(pipeline, checked_plan, *, catalog, expected_pipeline_sha256, expected_catalog_sha256, expected_input_sha256, max_steps):
    doc, contexts, fresh = _check(pipeline, catalog=catalog, expected_pipeline_sha256=expected_pipeline_sha256,
        expected_catalog_sha256=expected_catalog_sha256, expected_input_sha256=expected_input_sha256, max_steps=max_steps)
    _require(type(checked_plan) is CheckedPipelinePlanV1 and type(checked_plan.document) is bytes
        and checked_plan.document == fresh.document, 'PLAN_MISMATCH', 'plan is not freshly reconstructible')
    replays, receipts = [], []
    for i, (p, op, contract, plan, pins) in enumerate(contexts):
        try:
            result = C.execute_contract_v1(p, op, contract, plan, **pins)
            _require(type(result) is C.ContractExecutionResultV1
                and result.output_snapshot == canonical_json_v1(doc['snapshots'][i+1]),
                'OUTPUT_MISMATCH', 'stage output differs from frozen next state; successors not dispatched')
            returned = (E.prepare_records_v1(result.output, active_indices=tuple(c[0] for c in p.coordinates))
                        if p.mode == 'RECORDS' else E.prepare_sparse_v1(result.output))
            _require(returned.input_bytes == result.output_snapshot,
                     'OUTPUT_MISMATCH', 'returned object differs from frozen snapshot')
            replay = _json(result.replay, E.MAX_DOCUMENT_BYTES)
            receipt = _json(result.receipt, C.CONTRACT_LIMIT)
            _stage_packet(replay, contexts[i], doc['stages'][i]['output_sha256'], catalog)
            _require(canonical_json_v1(replay['receipt']) == result.receipt,
                     'STAGE_EVIDENCE_MISMATCH', 'returned receipt differs from stage replay')
            replays.append(replay)
            receipts.append({'index': i, 'receipt_sha256': _sha(result.receipt), 'replay_sha256': _sha(result.replay)})
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise PipelineErrorV1('STAGE_FAILED', f'stage {i} failed; no pipeline result published') from exc
    receipt = canonical_json_v1({'schema': 'relativity.pipeline-execution-receipt/v1', 'status': 'PASS',
        'pipeline_sha256': expected_pipeline_sha256, 'catalog_sha256': expected_catalog_sha256,
        'checked_plan_sha256': _sha(fresh.document), 'input_sha256': expected_input_sha256,
        'output_sha256': doc['stages'][-1]['output_sha256'], 'stage_count': len(contexts),
        'max_steps': max_steps, 'required_steps': json.loads(fresh.document)['required_steps'], 'stages': receipts,
        'checks': 'COMPOSITION_AND_STAGE_CHECKS_PASSED', 'formal_proof': 'NOT_PROVED',
        'source_authority': 'NOT_GRANTED', 'native_execution': 'NOT_RUN', 'performance': 'NOT_QUALIFIED'})
    replay = canonical_json_v1({'schema': 'relativity.pipeline-execution-replay/v1', 'pipeline': doc,
        'catalog': json.loads(C.catalog_bytes_v1(catalog)), 'checked_plan': json.loads(fresh.document),
        'stage_replays': replays, 'receipt': json.loads(receipt)})
    _require(len(replay) <= MAX_REPLAY_BYTES, 'LIMIT_EXCEEDED', 'pipeline replay exceeds envelope budget')
    return PipelineExecutionResultV1(result.output, result.output_snapshot, receipt, replay)


def replay_pipeline_v1(data, expected_replay_sha256, *, expected_pipeline_sha256, expected_catalog_sha256, expected_input_sha256):
    doc = _json(data, MAX_REPLAY_BYTES)
    _pin(data, expected_replay_sha256, 'replay')
    _require(set(doc) == {'schema', 'pipeline', 'catalog', 'checked_plan', 'stage_replays', 'receipt'}
        and doc['schema'] == 'relativity.pipeline-execution-replay/v1', 'INVALID_DOCUMENT', 'unsupported replay envelope')
    try:
        pipeline = load_pipeline_v1(canonical_json_v1(doc['pipeline']))
        catalog = C.load_catalog_v1(canonical_json_v1(doc['catalog']))
        _require(type(doc['checked_plan']) is dict, 'INVALID_DOCUMENT', 'saved plan must be an object')
        pins = dict(catalog=catalog, expected_pipeline_sha256=expected_pipeline_sha256,
            expected_catalog_sha256=expected_catalog_sha256, expected_input_sha256=expected_input_sha256,
            max_steps=doc['checked_plan']['max_steps'])
        _, contexts, plan = _check(pipeline, **pins)
        _require(plan.document == canonical_json_v1(doc['checked_plan']), 'PLAN_MISMATCH', 'saved plan differs')
        saved = doc['stage_replays']
        _require(type(saved) is list and len(saved) == len(contexts), 'INVALID_DOCUMENT', 'stage replay count differs')
        pipeline_doc = json.loads(pipeline.document)
        for i, (packet, context) in enumerate(zip(saved, contexts)):
            _stage_packet(packet, context, pipeline_doc['stages'][i]['output_sha256'], catalog)
        result = execute_pipeline_v1(pipeline, plan, **pins)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        if isinstance(exc, PipelineErrorV1):
            raise
        raise PipelineErrorV1('INVALID_DOCUMENT', 'invalid pipeline replay') from exc
    _require(result.replay == data, 'REPLAY_MISMATCH', 'complete recomputed pipeline differs')
    return result
