"""Two immutable computation rails and an explicit, non-authoritative join.

This is a bounded CPU reference, not DeepSeek DualPipe training execution.
Callbacks are trusted host collaborators, never loaded from input documents.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import re

MAX_BYTES = 16 * 1024 * 1024
SCHEMA = 'relativity.ternpipe-plan.v1'
POLICIES = ('EXACT_BYTES_V1', 'COLLECT_PAIR_V1')


class TernPipeError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise TernPipeError(message)


def encode(value):
    try:
        data = json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                          separators=(',', ':')).encode('ascii')
    except (ValueError, TypeError, RecursionError) as exc:
        raise TernPipeError('invalid canonical data') from exc
    require(len(data) <= MAX_BYTES, 'document byte limit')
    return data


def decode(data):
    require(type(data) is bytes and len(data) <= MAX_BYTES, 'bounded exact bytes required')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate key')
            result[key] = value
        return result
    try:
        value = json.loads(data, object_pairs_hook=unique)
        require(encode(value) == data, 'noncanonical document')
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise TernPipeError('invalid canonical document') from exc


def sha(data):
    require(type(data) is bytes, 'exact bytes required')
    return hashlib.sha256(data).hexdigest()


def pin(data, expected):
    require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected)
            and sha(data) == expected, 'host pin mismatch')


def fields(value, names):
    require(type(value) is dict and set(value) == set(names.split()), 'exact field inventory required')


def identifier(value):
    require(type(value) is str and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.:/-]{0,95}', value),
            'invalid bounded identity')


def check_scope(scope):
    fields(scope, 'session task turn revision')
    for value in scope.values():
        identifier(value)


def check_plan(data, *, expected_plan, scope):
    pin(data, expected_plan)
    doc = decode(data)
    fields(doc, 'schema scope rails reconciliation')
    check_scope(doc['scope']); check_scope(scope)
    require(doc['scope'] == scope, 'stale or wrong scope')
    require(doc['schema'] == SCHEMA and doc['reconciliation'] in POLICIES, 'unsupported plan')
    require(type(doc['rails']) is list and len(doc['rails']) == 2, 'exactly two rails required')
    for index, rail in enumerate(doc['rails']):
        fields(rail, 'id operation input_sha256 output_type effects')
        require(rail['id'] == ('A', 'B')[index], 'ordered unique rails required')
        identifier(rail['operation']); identifier(rail['output_type'])
        require(type(rail['input_sha256']) is str and re.fullmatch('[0-9a-f]{64}', rail['input_sha256']),
                'invalid input pin')
        require(rail['effects'] == 'READ_ONLY', 'shared writes unsupported')
    if doc['reconciliation'] == 'EXACT_BYTES_V1':
        require(doc['rails'][0]['output_type'] == doc['rails'][1]['output_type'], 'incompatible output types')
    return doc


def make_plan(scope, rails, reconciliation):
    data = encode({'schema': SCHEMA, 'scope': scope, 'rails': rails, 'reconciliation': reconciliation})
    check_plan(data, expected_plan=sha(data), scope=scope)
    return data


@dataclass(frozen=True, slots=True)
class RailResult:
    rail_id: str
    plan_sha256: str
    input_sha256: str
    output_type: str
    status: str
    output: bytes


def reconcile(plan, results, *, expected_plan, scope):
    doc = check_plan(plan, expected_plan=expected_plan, scope=scope)
    require(type(results) is tuple and len(results) == 2, 'two completed rail results required')
    records = []
    for spec, result in zip(doc['rails'], results):
        require(type(result) is RailResult, 'typed rail result required')
        require((result.rail_id, result.plan_sha256, result.input_sha256, result.output_type) ==
                (spec['id'], expected_plan, spec['input_sha256'], spec['output_type']), 'mismatched rail provenance')
        require(result.status in ('OK', 'UNSUPPORTED', 'FAILED'), 'unknown completion status')
        require(type(result.output) is bytes and len(result.output) <= MAX_BYTES, 'invalid output bytes')
        records.append({'id': result.rail_id, 'input_sha256': result.input_sha256,
                        'output_type': result.output_type, 'status': result.status,
                        'output_sha256': sha(result.output)})
    status = ('INCOMPLETE' if any(r.status != 'OK' for r in results) else
              'PAIRED' if doc['reconciliation'] == 'COLLECT_PAIR_V1' else
              'AGREEMENT' if results[0].output == results[1].output else 'CONFLICT')
    return encode({'schema': 'relativity.ternpipe-join.v1', 'plan_sha256': expected_plan,
                   'scope': doc['scope'], 'status': status, 'rails': records,
                   'source_authority': 'NOT_GRANTED', 'semantic_truth': 'NOT_ESTABLISHED'})


def execute(plan, inputs, worker, *, expected_plan, scope, mode='serial', order=(0, 1)):
    """Preflight both immutable inputs, then dispatch trusted read-only workers.

    No retries; at most two calls. Threads have no forced cancellation or hard
    time limit. Domain adapters must bound their work and perform authorization.
    """
    doc = check_plan(plan, expected_plan=expected_plan, scope=scope)
    require(type(inputs) is tuple and len(inputs) == 2, 'two immutable inputs required')
    require(mode in ('serial', 'threads'), 'unknown execution mode')
    require(type(order) is tuple and all(type(i) is int for i in order)
            and order in ((0, 1), (1, 0)), 'invalid dispatch order')
    for spec, data in zip(doc['rails'], inputs):
        require(type(data) is bytes and len(data) <= MAX_BYTES, 'invalid input bytes')
        pin(data, spec['input_sha256'])
    def one(index):
        spec = doc['rails'][index]
        try:
            status, output = worker(spec['operation'], inputs[index])
            require(status in ('OK', 'UNSUPPORTED', 'FAILED') and type(output) is bytes
                    and len(output) <= MAX_BYTES, 'invalid worker result')
        except Exception:
            status, output = 'FAILED', encode({'error': 'WORKER_FAILED'})
        return RailResult(spec['id'], expected_plan, spec['input_sha256'], spec['output_type'], status, output)
    if mode == 'threads':
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='ternpipe-v1') as pool:
            futures = {i: pool.submit(one, i) for i in order}
            results = tuple(futures[i].result() for i in range(2))
    else:
        by_index = {i: one(i) for i in order}
        results = tuple(by_index[i] for i in range(2))
    return results, reconcile(plan, results, expected_plan=expected_plan, scope=scope)
