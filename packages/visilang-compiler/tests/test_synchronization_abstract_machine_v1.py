"""Synchronization Contract Slice 4: cooperative abstract interleaving machine."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import random

import pytest

from relativity_kernel_dsl.synchronization_abstract_machine_v1 import (
    AbstractMachineErrorV1,
    BarrierEpochV1,
    CounterexampleV1,
    ExecutionEvidenceV1,
    MachineEventV1,
    MachineStateV1,
    WeakeningModeV1,
    generate_weakened_counterexample_v1,
    run_synchronization_abstract_machine_v1,
    validate_execution_evidence_v1,
    validate_weakened_counterexample_v1,
)

PROFILE = ("poc0", "synchronization_abstract_machine_u32x256_v1")
ERROR = "invalid Synchronization-v1 abstract machine candidate"
U32_MASK = 0xFFFFFFFF


def _reference(morton, n, shift):
    result = [0] * 256
    for value in morton[:n]:
        key = (value >> shift) & 0xFF
        result[key] = (result[key] + 1) & U32_MASK
    return tuple(result)


def _walk(value):
    if type(value) is tuple:
        for item in value:
            yield from _walk(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk(getattr(value, field.name))


def _assert_frozen_tuple_graph(value):
    records = tuple(_walk(value))
    assert records
    assert all(not hasattr(record, "__dict__") for record in records)
    assert all(
        type(getattr(record, field.name)) not in {list, dict, set}
        for record in records
        for field in fields(record)
    )


@pytest.mark.parametrize("n", (0, 1, 63, 64, 65, 255, 256))
@pytest.mark.parametrize("shift", (0, 8, 16, 24))
def test_canonical_boundaries_have_exact_histogram_events_epochs_and_unique_writes(n, shift):
    morton = tuple(((index * 0x9E3779B1) ^ (index << 17) ^ 0xA5A5A5A5) & U32_MASK for index in range(256))
    evidence = run_synchronization_abstract_machine_v1(morton, n, shift)

    assert type(evidence) is ExecutionEvidenceV1
    assert evidence.profile == PROFILE
    assert evidence.morton == morton
    assert evidence.n == n and evidence.shift == shift
    assert evidence.schedule == tuple(range(64))
    assert evidence.seed is None
    assert evidence.histogram == _reference(morton, n, shift)
    assert len(evidence.events) == 1154 + 3 * n
    assert tuple(event.sequence for event in evidence.events) == tuple(range(len(evidence.events)))
    assert tuple(epoch.barrier for epoch in evidence.epochs) == ("B0", "B1")
    assert tuple((epoch.before, epoch.after) for epoch in evidence.epochs) == ((0, 1), (1, 2))
    assert all(type(epoch) is BarrierEpochV1 for epoch in evidence.epochs)
    assert all(len(epoch.arrivals) == 64 and tuple(sorted(epoch.arriving_lanes)) == tuple(range(64)) for epoch in evidence.epochs)

    state = evidence.final_state
    assert type(state) is MachineStateV1
    assert state.epoch == 2
    assert state.scratch == evidence.histogram
    assert state.visible_scratch == evidence.histogram
    assert len(state.lanes) == 64 and all(lane.complete for lane in state.lanes)
    assert tuple(write.index for write in state.external_writes) == tuple(range(256))
    assert len({write.index for write in state.external_writes}) == 256
    assert tuple(write.value for write in state.external_writes) == evidence.histogram
    assert evidence.claim == "abstract_protocol_only"
    validate_execution_evidence_v1(evidence)


def test_exact_per_lane_ir_operations_barrier_blocking_visibility_and_linearization():
    evidence = run_synchronization_abstract_machine_v1((7,) * 256, 256, 0, schedule=tuple(reversed(range(64))))
    events = evidence.events

    for lane in range(64):
        lane_events = tuple(event for event in events if event.lane == lane)
        assert tuple(event.operation for event in lane_events[:4]) == ("init_store",) * 4
        assert lane_events[4].operation == "barrier_arrive" and lane_events[4].barrier == "B0"
        assert tuple(event.operation for event in lane_events[5:21]) == (
            "count_guard", "morton_read", "key_compute", "atomic_add",
        ) * 4
        assert lane_events[21].operation == "barrier_arrive" and lane_events[21].barrier == "B1"
        assert tuple(event.operation for event in lane_events[22:]) == ("publish_load", "external_write") * 4

    b0_release = next(event for event in events if event.operation == "barrier_release" and event.barrier == "B0")
    b1_release = next(event for event in events if event.operation == "barrier_release" and event.barrier == "B1")
    assert all(event.sequence > b0_release.sequence for event in events if event.phase == "COUNT")
    assert all(event.sequence > b1_release.sequence for event in events if event.phase == "PUBLISH")
    assert evidence.epochs[0].visible_scratch == (0,) * 256
    assert evidence.epochs[1].visible_scratch == evidence.histogram

    atomics = tuple(event for event in events if event.operation == "atomic_add")
    assert len(atomics) == 256
    assert tuple(event.linearization for event in atomics) == tuple(range(256))
    assert tuple(event.old_value for event in atomics) == tuple(range(256))
    assert tuple(event.new_value for event in atomics) == tuple(range(1, 257))
    assert evidence.histogram[7] == 256


def test_arbitrary_schedule_permutations_and_seeds_are_deterministic_and_schedule_independent():
    morton = tuple((index * 0x01010101) & U32_MASK for index in range(256))
    expected = _reference(morton, 255, 8)
    permutations = []
    for seed in (0, 1, 7, 63, 0xFFFFFFFF):
        order = list(range(64))
        random.Random(seed).shuffle(order)
        permutations.append(tuple(order))

    observed = []
    for order in permutations:
        first = run_synchronization_abstract_machine_v1(morton, 255, 8, schedule=order)
        second = run_synchronization_abstract_machine_v1(morton, 255, 8, schedule=order)
        assert first == second and first.histogram == expected and first.schedule == order
        observed.append(first.histogram)
    for seed in (0, 1, 7, 63, 0xFFFFFFFF):
        first = run_synchronization_abstract_machine_v1(morton, 255, 8, seed=seed)
        second = run_synchronization_abstract_machine_v1(morton, 255, 8, seed=seed)
        assert first == second and first.histogram == expected and first.seed == seed
        observed.append(first.histogram)
    assert tuple(observed) == (expected,) * 10


def test_equal_contention_and_modulo_u32_linearizable_add_semantics_are_exact():
    evidence = run_synchronization_abstract_machine_v1((0xAB,) * 256, 256, 0, seed=12345)
    atomics = tuple(event for event in evidence.events if event.operation == "atomic_add")
    assert evidence.histogram[0xAB] == 256
    assert sum(evidence.histogram) == 256
    assert sorted((event.old_value, event.new_value) for event in atomics) == [(i, i + 1) for i in range(256)]
    assert all(event.arithmetic == "modulo_u32" and event.memory_order == "relaxed" for event in atomics)


@pytest.mark.parametrize(
    "mode,violation,minimal_lanes,deadlocked,race",
    (
        (WeakeningModeV1.MISSING_B0, "count_before_init_lost_update", (0, 1), False, False),
        (WeakeningModeV1.MISSING_B1, "publish_before_count_stale_value", (0, 1), False, False),
        (WeakeningModeV1.NON_ATOMIC_RMW, "non_atomic_rmw_lost_increment", (0, 1), False, False),
        (WeakeningModeV1.FENCE_ONLY, "fence_has_no_rendezvous", (0, 1), False, False),
        (WeakeningModeV1.LANE_EARLY_EXIT, "barrier_participation_deadlock", tuple(range(64)), True, False),
        (WeakeningModeV1.OVERLAPPING_ACCESS, "ordinary_atomic_overlap_race", (0, 1), False, True),
    ),
)
def test_weakened_protocols_have_deterministic_minimal_explicit_counterexamples(mode, violation, minimal_lanes, deadlocked, race):
    first = generate_weakened_counterexample_v1(mode)
    second = generate_weakened_counterexample_v1(mode)
    assert type(first) is CounterexampleV1 and first == second
    assert first.mode is mode
    assert first.violation == violation
    assert first.minimal_lanes == minimal_lanes
    assert first.deadlocked is deadlocked and first.race is race
    assert first.valid_execution is False
    assert first.claim == "counterexample_only"
    assert all(type(event) is MachineEventV1 for event in first.events)
    validate_weakened_counterexample_v1(first)


def test_weakened_modes_are_not_an_execution_option_and_fence_only_does_not_advance_epoch():
    with pytest.raises(TypeError):
        run_synchronization_abstract_machine_v1((0,), 1, 0, mode=WeakeningModeV1.MISSING_B0)
    fence = generate_weakened_counterexample_v1(WeakeningModeV1.FENCE_ONLY)
    assert all(event.operation != "barrier_release" for event in fence.events)
    assert all(event.epoch == 0 for event in fence.events)


def test_execution_and_counterexample_records_are_recursively_frozen_slotted_and_tuple_only():
    evidence = run_synchronization_abstract_machine_v1((1,), 1, 0)
    counterexample = generate_weakened_counterexample_v1(WeakeningModeV1.NON_ATOMIC_RMW)
    _assert_frozen_tuple_graph(evidence)
    _assert_frozen_tuple_graph(counterexample)
    with pytest.raises(FrozenInstanceError):
        evidence.n = 0
    with pytest.raises(FrozenInstanceError):
        counterexample.race = True


@pytest.mark.parametrize(
    "morton,n,shift,schedule,seed",
    (
        ([1], 1, 0, None, None),
        ((1,), True, 0, None, None),
        ((1,), -1, 0, None, None),
        ((1,), 257, 0, None, None),
        ((), 1, 0, None, None),
        ((1,), 1, True, None, None),
        ((1,), 1, 1, None, None),
        ((-1,), 1, 0, None, None),
        ((2**32,), 1, 0, None, None),
        ((1,), 1, 0, list(range(64)), None),
        ((1,), 1, 0, tuple(range(63)), None),
        ((1,), 1, 0, tuple(range(63)) + (62,), None),
        ((1,), 1, 0, tuple(range(63)) + (64,), None),
        ((1,), 1, 0, tuple(range(64)), 0),
        ((1,), 1, 0, None, True),
        ((1,), 1, 0, None, -1),
        ((1,), 1, 0, None, 2**32),
    ),
)
def test_invalid_input_schedule_lane_and_exact_type_bool_cases_fail_closed(morton, n, shift, schedule, seed):
    with pytest.raises(AbstractMachineErrorV1, match=ERROR):
        run_synchronization_abstract_machine_v1(morton, n, shift, schedule=schedule, seed=seed)


def test_invalid_mode_event_state_type_mutable_and_forged_evidence_fail_closed():
    evidence = run_synchronization_abstract_machine_v1((3, 4), 2, 0, seed=9)
    counterexample = generate_weakened_counterexample_v1(WeakeningModeV1.MISSING_B1)
    bad_event = replace(evidence.events[0], lane=64)
    bad_state = replace(evidence.final_state, epoch=True)
    forged_histogram = replace(evidence, histogram=(1,) + evidence.histogram[1:])
    forged_event = replace(evidence, events=(bad_event, *evidence.events[1:]))
    forged_state = replace(evidence, final_state=bad_state)
    for candidate in (object(), forged_histogram, forged_event, forged_state, replace(evidence, events=list(evidence.events))):
        with pytest.raises(AbstractMachineErrorV1, match=ERROR):
            validate_execution_evidence_v1(candidate)

    for mode in ("missing_b0", True, object()):
        with pytest.raises(AbstractMachineErrorV1, match=ERROR):
            generate_weakened_counterexample_v1(mode)
    for candidate in (
        object(),
        replace(counterexample, valid_execution=True),
        replace(counterexample, events=list(counterexample.events)),
        replace(counterexample, violation="forged"),
    ):
        with pytest.raises(AbstractMachineErrorV1, match=ERROR):
            validate_weakened_counterexample_v1(candidate)


def test_scope_is_abstract_protocol_only_not_model_checker_compiler_backend_hardware_or_oracle():
    evidence = run_synchronization_abstract_machine_v1((), 0, 24)
    assert evidence.claim == "abstract_protocol_only"
    assert not hasattr(evidence, "model_checked")
    assert not hasattr(evidence, "compiler")
    assert not hasattr(evidence, "backend")
    assert not hasattr(evidence, "hardware")
    assert not hasattr(evidence, "oracle")
