"""Synchronization Contract Slice 3: static lane/stripe/phase/convergence proof."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import json

import pytest

from relativity_kernel_dsl.synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    parse_synchronization_contract_v1,
)
from relativity_kernel_dsl.synchronization_contract_ir_v1 import (
    OrdinaryScratchLoadU32V1,
    OrdinaryScratchStoreU32V1,
    SerialForV1,
    UniqueExternalStoreU32V1,
    WorkgroupAtomicAddU32V1,
    WorkgroupBarrierV1,
    lower_synchronization_module_v1,
)
from relativity_kernel_dsl.synchronization_static_proof_v1 import (
    SynchronizationStaticProofErrorV1,
    SynchronizationStaticProofV1,
    dump_synchronization_static_proof_v1,
    prove_synchronization_static_v1,
)

SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"
ERROR = "invalid Synchronization-v1 static proof candidate"


def _canonical():
    syntax = parse_synchronization_contract_v1(
        CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=SOURCE_ID
    )
    return lower_synchronization_module_v1(syntax)


def _dispatch(module):
    return module.entries[0].body[0]


def _with_dispatch(module, dispatch):
    entry = replace(module.entries[0], body=(dispatch,))
    return replace(module, entries=(entry,))


def _with_body(module, body):
    return _with_dispatch(module, replace(_dispatch(module), body=body))


def _assert_rejected(candidate):
    with pytest.raises(SynchronizationStaticProofErrorV1, match=ERROR):
        prove_synchronization_static_v1(candidate)
    with pytest.raises(SynchronizationStaticProofErrorV1, match=ERROR):
        dump_synchronization_static_proof_v1(candidate)


def _walk(value):
    if type(value) is tuple:
        for item in value:
            yield from _walk(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk(getattr(value, field.name))


def test_exact_static_proof_symbolic_facts_and_bounded_enumerations():
    proof = prove_synchronization_static_v1(_canonical())
    assert type(proof) is SynchronizationStaticProofV1
    assert proof.profile == ("poc0", "synchronization_static_proof_u32x256_v1")
    assert proof.source_id == SOURCE_ID

    mapping = proof.mapping
    assert (mapping.lane_min, mapping.lane_max, mapping.stripe_min, mapping.stripe_max) == (0, 63, 0, 3)
    assert (mapping.expression, mapping.extent, mapping.symbolic_inverse) == (
        "lane+64*stripe", 256, "lane=bin%64;stripe=bin//64"
    )
    assert mapping.symbolic_injective and mapping.symbolic_surjective
    assert mapping.enumerated_pairs == 256
    assert mapping.enumerated_bins == tuple(range(256))
    assert mapping.init_hit_counts == (1,) * 256
    assert mapping.publish_hit_counts == (1,) * 256

    items = proof.items
    assert (items.expression, items.guard, items.n_min, items.n_max) == (
        "lane+64*stripe", "item<n", 0, 256
    )
    assert len(items.coverage_by_n) == 257
    for n, coverage in enumerate(items.coverage_by_n):
        assert coverage.n == n
        assert coverage.covered_items == tuple(range(n))
        assert coverage.hit_counts == (1,) * n
    assert items.coverage_by_n[0].covered_items == ()
    assert items.coverage_by_n[65].covered_items == tuple(range(65))
    assert items.coverage_by_n[65].covered_items[-1] == 64
    assert items.coverage_by_n[256].covered_items == tuple(range(256))

    keys = proof.keys
    assert (keys.expression, keys.mask, keys.minimum, keys.maximum) == (
        "(morton[item]>>shift)&0xFFu", 0xFF, 0, 255
    )
    assert keys.enumerated_mask_domain == tuple(range(256))


def test_atomic_phase_and_convergence_evidence_is_exact_and_sufficient():
    proof = prove_synchronization_static_v1(_canonical())
    atomic = proof.atomic
    assert (atomic.phase_id, atomic.operation_count, atomic.target, atomic.delta,
            atomic.result_used, atomic.all_count_scratch_accesses_atomic,
            atomic.no_atomic_outside_count) == (
        "p1_count", 1, "t0[key]", 1, False, True, True
    )
    phases = proof.phases
    assert phases.graph == ("p0_init", "B0", "p1_count", "B1", "p2_publish")
    assert phases.barriers == ("B0", "B1")
    assert phases.direct_unconditional
    assert phases.participants == tuple(range(64))
    assert phases.participant_hits_b0 == (1,) * 64
    assert phases.participant_hits_b1 == (1,) * 64
    assert phases.no_early_exit_or_trap
    assert phases.no_divergent_bypass
    assert phases.ordinary_access_phases == ("p0_init", "p2_publish")
    assert phases.atomic_access_phases == ("p1_count",)
    assert phases.two_barriers_sufficient
    assert phases.no_third_barrier_needed
    assert phases.no_later_scratch_consumer


def test_resource_capacity_preconditions_and_exact_dispatch_are_proved():
    resources = prove_synchronization_static_v1(_canonical()).resources
    assert (resources.lanes_required, resources.n_min, resources.n_max,
            resources.shift_values, resources.morton_minimum, resources.hist_minimum) == (
        64, 0, 256, (0, 8, 16, 24), "n", 256
    )
    assert (resources.scratch_extent, resources.scratch_bytes,
            resources.scratch_alignment, resources.local_size, resources.workgroups) == (
        256, 1024, 4, (64, 1, 1), (1, 1, 1)
    )
    assert resources.preconditions == (
        "lanes==64", "0<=n<=256", "shift in {0,8,16,24}",
        "len(morton)>=n", "len(hist)>=256",
    )


def test_proof_records_are_recursively_frozen_slotted_tuple_only():
    proof = prove_synchronization_static_v1(_canonical())
    records = tuple(_walk(proof))
    assert records and all(not hasattr(record, "__dict__") for record in records)
    assert all(type(getattr(record, field.name)) not in {list, dict, set}
               for record in records for field in fields(record))
    with pytest.raises(FrozenInstanceError):
        proof.source_id = "changed.rfrk"


def test_proof_recomputation_and_dump_are_deterministic_concurrent_and_validate_first():
    module = _canonical()
    first = prove_synchronization_static_v1(module)
    assert prove_synchronization_static_v1(module) == first
    expected = dump_synchronization_static_proof_v1(module)
    with ThreadPoolExecutor(max_workers=8) as pool:
        proofs = tuple(pool.map(lambda _: prove_synchronization_static_v1(module), range(32)))
        dumps = tuple(pool.map(lambda _: dump_synchronization_static_proof_v1(module), range(32)))
    assert proofs == (first,) * 32
    assert dumps == (expected,) * 32
    assert expected.endswith("\n") and "NaN" not in expected and "Infinity" not in expected
    document = json.loads(expected)
    assert document["schema"] == "relativity.synchronization-static-proof/v1"
    assert document["source_id"] == SOURCE_ID
    assert document["phases"]["graph"] == ["p0_init", "B0", "p1_count", "B1", "p2_publish"]


@pytest.mark.parametrize("phase_index,count", ((0, 3), (0, 5), (1, 3), (1, 5), (2, 3), (2, 5)))
def test_rejects_three_or_five_stripes_in_every_phase(phase_index, count):
    module = _canonical()
    body = list(_dispatch(module).body)
    node_index = (0, 2, 4)[phase_index]
    serial = body[node_index]
    body[node_index] = replace(serial, count=replace(serial.count, value=count, spelling=str(count)))
    _assert_rejected(_with_body(module, tuple(body)))


@pytest.mark.parametrize("mutation", ("lane63", "overlap", "guard", "mask", "one_stripe_65"))
def test_rejects_lane_mapping_item_coverage_guard_and_key_mutations(mutation):
    module = _canonical()
    dispatch = _dispatch(module)
    body = list(dispatch.body)
    init, count, publish = body[0], body[2], body[4]
    if mutation == "lane63":
        candidate = _with_dispatch(module, replace(dispatch, required_count=63, local_size=(63, 1, 1)))
    elif mutation == "overlap":
        body[0] = replace(init, body=(replace(init.body[0], index_expression="lane+stripe*63"),))
        candidate = _with_body(module, tuple(body))
    elif mutation == "guard":
        body[2] = replace(count, body=(replace(count.body[0], guard="item<=n"), *count.body[1:]))
        candidate = _with_body(module, tuple(body))
    elif mutation == "mask":
        body[2] = replace(count, body=(count.body[0], replace(count.body[1], key_expression="(morton[item]>>shift)&0x1FFu"), count.body[2]))
        candidate = _with_body(module, tuple(body))
    else:
        body[2] = replace(count, count=replace(count.count, value=1, spelling="1"))
        candidate = _with_body(module, tuple(body))
    _assert_rejected(candidate)


@pytest.mark.parametrize("phase,expression", (
    ("init", "lane"), ("init", "lane+stripe*32"),
    ("publish", "lane"), ("publish", "lane+stripe*32"),
))
def test_rejects_incomplete_or_overlapping_init_and_publish(phase, expression):
    module = _canonical()
    body = list(_dispatch(module).body)
    index = 0 if phase == "init" else 4
    serial = body[index]
    operations = list(serial.body)
    if phase == "init":
        operations[0] = replace(operations[0], index_expression=expression)
    else:
        operations[0] = replace(operations[0], index_expression=expression)
        operations[1] = replace(operations[1], index_expression=expression)
    body[index] = replace(serial, body=tuple(operations))
    _assert_rejected(_with_body(module, tuple(body)))


@pytest.mark.parametrize("mutation", ("conditional", "missing", "extra", "reordered", "lane_return"))
def test_rejects_conditional_missing_extra_reordered_barriers_and_lane_selective_exit(mutation):
    module = _canonical()
    body = list(_dispatch(module).body)
    if mutation == "conditional":
        body[1] = replace(body[1], participants=tuple(range(0, 64, 2)))
    elif mutation == "missing":
        del body[1]
    elif mutation == "extra":
        body.insert(2, body[1])
    elif mutation == "reordered":
        body[1], body[3] = body[3], body[1]
    else:
        body.insert(1, "return lane if lane==0")
    _assert_rejected(_with_body(module, tuple(body)))


@pytest.mark.parametrize("mutation", ("count_before_b0", "publish_before_b1", "ordinary_count", "atomic_init", "old_value"))
def test_rejects_bad_phase_order_mixed_access_atomic_outside_and_old_value_use(mutation):
    module = _canonical()
    body = list(_dispatch(module).body)
    init, count, publish = body[0], body[2], body[4]
    if mutation == "count_before_b0":
        body = [count, body[1], init, body[3], publish]
    elif mutation == "publish_before_b1":
        body = [init, body[1], publish, body[3], count]
    elif mutation == "ordinary_count":
        ordinary = OrdinaryScratchLoadU32V1(
            "evil", "q3", "t0", "key", "old", "ordinary", count.origin
        )
        body[2] = replace(count, body=(*count.body, ordinary))
    elif mutation == "atomic_init":
        atomic = WorkgroupAtomicAddU32V1(
            "evil", "q2", "t0", "key", 1, False,
            count.body[2].memory_order, "modulo_u32", count.body[2].pointer_scope, init.origin
        )
        body[0] = replace(init, body=(atomic,))
    else:
        body[2] = replace(count, body=(count.body[0], count.body[1], replace(count.body[2], result_used=True)))
    _assert_rejected(_with_body(module, tuple(body)))


def test_rejects_second_workgroup_and_boolean_or_overflow_integer_laundering():
    module = _canonical()
    dispatch = _dispatch(module)
    candidates = (
        _with_dispatch(module, replace(dispatch, workgroups=(2, 1, 1))),
        _with_dispatch(module, replace(dispatch, required_count=True)),
        _with_dispatch(module, replace(dispatch, required_count=2**32)),
        replace(module, scratch=(replace(module.scratch[0], extent=True),)),
        replace(module, scratch=(replace(module.scratch[0], byte_length=2**32),)),
    )
    for candidate in candidates:
        _assert_rejected(candidate)
