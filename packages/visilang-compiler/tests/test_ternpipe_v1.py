from dataclasses import replace
import threading
import pytest
from relativity_kernel_dsl import ternpipe_v1 as T


def fixture():
    scope = dict(session='s', task='t', turn='1', revision='r1')
    inputs = (b'left', b'right')
    rails = [dict(id=i, operation='test.compute.v1', input_sha256=T.sha(data), output_type='test.value.v1',
                  effects='READ_ONLY') for i, data in zip(('A', 'B'), inputs)]
    return scope, inputs, T.make_plan(scope, rails, 'EXACT_BYTES_V1')


def test_actual_overlap_and_canonical_join():
    scope, inputs, plan = fixture(); barrier = threading.Barrier(2)
    def worker(*args):
        barrier.wait(timeout=3)
        return 'OK', b'exact result'
    results, join = T.execute(plan, inputs, worker, expected_plan=T.sha(plan), scope=scope, mode='threads')
    assert T.decode(join)['status'] == 'AGREEMENT'
    assert [r.rail_id for r in results] == ['A', 'B']


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'stale', 'input', 'type', 'status', 'reversed'])
def test_bad_result_never_joins(mutation):
    scope, inputs, plan = fixture()
    results, _ = T.execute(plan, inputs, lambda *a: ('OK', b'value'), expected_plan=T.sha(plan), scope=scope)
    if mutation == 'missing': results = results[:1]
    elif mutation == 'duplicate': results = (results[0], results[0])
    elif mutation == 'stale': results = (replace(results[0], plan_sha256='0'*64), results[1])
    elif mutation == 'input': results = (replace(results[0], input_sha256='0'*64), results[1])
    elif mutation == 'type': results = (replace(results[0], output_type='other'), results[1])
    elif mutation == 'status': results = (replace(results[0], status='PENDING'), results[1])
    elif mutation == 'reversed': results = results[::-1]
    with pytest.raises(ValueError): T.reconcile(plan, results, expected_plan=T.sha(plan), scope=scope)


def test_failed_rail_retained_and_no_retry():
    scope, inputs, plan = fixture(); calls = []
    def worker(op, data):
        calls.append(data)
        if data == inputs[0]: raise RuntimeError('not published')
        return 'OK', b'ok'
    results, join = T.execute(plan, inputs, worker, expected_plan=T.sha(plan), scope=scope)
    assert calls == list(inputs) and T.decode(join)['status'] == 'INCOMPLETE'
    assert results[0].status == 'FAILED' and b'not published' not in results[0].output


def test_wrong_second_input_and_writes_zero_dispatch():
    scope, inputs, plan = fixture()
    with pytest.raises(ValueError):
        T.execute(plan, (inputs[0], b'wrong'), lambda *a: pytest.fail('dispatch'), expected_plan=T.sha(plan), scope=scope)
    doc = T.decode(plan); doc['rails'][1]['effects'] = 'WRITE'
    changed = T.encode(doc)
    with pytest.raises(ValueError):
        T.execute(changed, inputs, lambda *a: pytest.fail('dispatch'), expected_plan=T.sha(changed), scope=scope)


@pytest.mark.parametrize('raw', [b'{"x":1,"x":2}', b'{"x":NaN}', b' {} ', b'{"x":Infinity}'])
def test_invalid_json(raw):
    with pytest.raises(ValueError): T.decode(raw)
