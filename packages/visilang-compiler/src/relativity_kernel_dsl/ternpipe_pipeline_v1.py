"""Additive TernPipe wrapper around two unchanged v1 pipeline run requests."""
import base64
from dataclasses import dataclass
from . import ternpipe_v1 as T, visilang_pipeline_run_v1 as R

OPERATION = 'visilang.pipeline-run.v1'
OUTPUT_TYPE = 'visilang.pipeline-output-snapshot.v1'
REQUEST_LIMIT = 2 * 1024 * 1024
REPLAY_LIMIT = 4 * 1024 * 1024


def make_plan(requests, scope, reconciliation='EXACT_BYTES_V1'):
    T.require(type(requests) is tuple and len(requests) == 2, 'two run requests required')
    rails = []
    for index, request in enumerate(requests):
        T.require(type(request) is R.PipelineRunRequestV1, 'exact run request required')
        rails.append({'id': ('A', 'B')[index], 'operation': OPERATION,
                      'input_sha256': R.request_sha256_v1(request), 'output_type': OUTPUT_TYPE,
                      'effects': 'READ_ONLY'})
    return T.make_plan(scope, rails, reconciliation)


def _preflight(plan, requests, expected_plan, scope):
    doc = T.check_plan(plan, expected_plan=expected_plan, scope=scope)
    T.require(type(requests) is tuple and len(requests) == 2, 'two run requests required')
    checked, total = [], 0
    for request, rail in zip(requests, doc['rails']):
        T.require(type(request) is R.PipelineRunRequestV1 and type(request.document) is bytes
                  and len(request.document) <= REQUEST_LIMIT, 'bounded run request required')
        T.require(rail['operation'] == OPERATION and rail['output_type'] == OUTPUT_TYPE, 'unsupported pipeline rail')
        T.pin(request.document, rail['input_sha256'])
        checked.append(R.check_run_request_v1(request, expected_request_sha256=rail['input_sha256']))
        # Existing strict loader/checker establishes exact integer type and bound.
        import json
        total += json.loads(request.document)['max_steps']
    T.require(total <= 1_000_000, 'combined step budget exceeded')
    return doc, tuple(checked)


@dataclass(frozen=True, slots=True)
class PipelinePairResult:
    document: bytes
    rails: tuple


def execute(plan, requests, *, expected_plan, scope, mode='serial'):
    doc, checked = _preflight(plan, requests, expected_plan, scope)
    # Both checks completed before either existing executor is called.
    # Distinct request bytes may be identical; thread work uses no mutable runtime
    # registry and R rechecks on every dispatch. Each callback returns immutable data.
    def worker(operation, data):
        index = 0 if data == requests[0].document else 1
        result = R.execute_run_request_v1(R.PipelineRunRequestV1(data), checked[index],
                                         expected_request_sha256=T.sha(data))
        T.require(len(result.replay) <= REPLAY_LIMIT, 'pair replay size limit')
        return 'OK', T.encode({'snapshot': base64.b64encode(result.output_snapshot).decode('ascii'),
                               'receipt': base64.b64encode(result.receipt).decode('ascii'),
                               'replay': base64.b64encode(result.replay).decode('ascii')})
    # Worker packages are retained in full. Reconciliation compares the original
    # snapshot bytes only, not request-specific receipt IDs or scheduling traces.
    packaged, _ = T.execute(plan, tuple(r.document for r in requests), worker,
                            expected_plan=expected_plan, scope=scope, mode=mode)
    outputs, saved = [], []
    for rail in packaged:
        payload = T.decode(rail.output)
        snapshot = base64.b64decode(payload['snapshot'], validate=True) if rail.status == 'OK' else rail.output
        outputs.append(T.RailResult(rail.rail_id, rail.plan_sha256, rail.input_sha256,
                                    rail.output_type, rail.status, snapshot))
        saved.append({'id': rail.rail_id, 'status': rail.status, 'payload': payload})
    join = T.reconcile(plan, tuple(outputs), expected_plan=expected_plan, scope=scope)
    document = T.encode({'schema': 'visilang.ternpipe-replay.v1', 'plan': T.decode(plan),
                          'requests': [base64.b64encode(r.document).decode('ascii') for r in requests],
                          'rails': saved, 'join': T.decode(join), 'source_authority': 'NOT_GRANTED'})
    return PipelinePairResult(document, tuple(outputs))


def replay(data, *, expected_replay, expected_plan, scope):
    T.pin(data, expected_replay)
    doc = T.decode(data)
    T.fields(doc, 'schema plan requests rails join source_authority')
    T.require(doc['schema'] == 'visilang.ternpipe-replay.v1', 'unknown pair replay')
    T.require(type(doc['requests']) is list and len(doc['requests']) == 2, 'two saved requests required')
    plan = T.encode(doc['plan'])
    T.check_plan(plan, expected_plan=expected_plan, scope=scope)
    try:
        requests = tuple(R.load_run_request_v1(base64.b64decode(s, validate=True)) for s in doc['requests'])
    except (ValueError, TypeError) as exc:
        raise T.TernPipeError('invalid saved requests') from exc
    fresh = execute(plan, requests, expected_plan=expected_plan, scope=scope)
    T.require(fresh.document == data, 'linked pair replay mismatch')
    return fresh
