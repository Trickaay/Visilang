"""ChannelV1 recording contract Slice 4: producer submit only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from relativity_kernel_dsl.channel_v1_state_v1 import ChannelLifecycleV1, SlotStateV1
from relativity_kernel_dsl.channel_v1_transitions_v1 import ProducerLeaseV1
from relativity_kernel_dsl.channel_v1_recording_v1 import (
    CHANNEL_SUBMIT_DIAGNOSTIC_CODES_V1,
    ChannelProducerSubmissionV1,
    ChannelRecordingMachineV1,
    ChannelSubmitFactV1,
    ChannelSubmitResultV1,
    ChannelSubmitValidationErrorV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    AccessIntentV1,
    ArenaStatusV1,
    ByteRangeV1,
    CompletionStatusV1,
    CompletionTokenV1,
    GpuAccessModeV1,
    MapModeV1,
    RecordingResourceArenaV1,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import AllocationSyncSnapshotV1, SyncStatusV1
from relativity_kernel_dsl.resource_model_v1 import LifetimeV1, ResourceModelValidationErrorV1
from test_channel_v1_descriptor import ThrowingValue, _binding_set, _logical


def _counter(start=1000):
    value = start
    def next_id():
        nonlocal value
        value += 1
        return value
    return next_id


def _channel(*, arena_failure=None, channel_failure=None):
    base = _binding_set()
    logical = tuple(
        _logical(resource_id, lifetime=LifetimeV1.GRAPH)
        for resource_id in base.descriptor.slot_resource_ids
    )
    binding = _binding_set(logical_descriptors=logical)
    syncs = tuple(
        AllocationSyncSnapshotV1(
            physical.allocation_id, physical.generation, physical.requested_capacity_bytes,
            SyncStatusV1.IDLE, (), (), None, (), (), 0,
        )
        for physical in binding.physical_snapshots
    )
    arena = RecordingResourceArenaV1(
        binding.arena_id, binding.logical_descriptors, binding.physical_snapshots,
        syncs, _counter(), failure_injector=arena_failure,
    )
    return ChannelRecordingMachineV1(binding, arena, failure_injector=channel_failure), arena


def _assert_code(code, call):
    with pytest.raises(ChannelSubmitValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def _reserve(machine):
    result = machine.producer_reserve()
    assert result.lease is not None
    return result.lease


def _succeeded_dependency(arena, resource_id):
    submitted = arena.submit_gpu_use(
        "dependency", (AccessIntentV1(
            arena.handle_for(resource_id), ByteRangeV1(0, 4), GpuAccessModeV1.WRITE,
        ),),
    )
    arena.complete(submitted.token, CompletionStatusV1.SUCCEEDED, False)
    return submitted.token


def test_slice4_wished_records_are_exact_frozen_slotted_and_diagnostics_closed():
    assert CHANNEL_SUBMIT_DIAGNOSTIC_CODES_V1 == ("CH004", "CH006", "CH007", "CH008", "CH014")
    expected = {
        ChannelProducerSubmissionV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "lease_id",
            "lease_digest", "completion_token", "token_digest", "submission_digest",
        ),
        ChannelSubmitFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "allocation_generation",
            "slot_epoch", "frame_sequence", "lease_id", "operation_id", "token_digest",
            "submission_digest",
        ),
        ChannelSubmitResultV1: ("snapshot", "submission", "token", "facts"),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    machine, _ = _channel()
    result = machine.producer_submit(_reserve(machine), ())
    for value, name in ((result.submission, "submission_digest"), (result.facts[0], "kind"), (result, "token")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, None)


def test_submit_uses_full_range_gpu_write_and_binds_exact_live_resource_model_token_without_publication():
    machine, arena = _channel()
    lease = _reserve(machine)
    before_sync = arena.snapshot_for(arena.handle_for(lease.resource_id)).sync_snapshot
    result = machine.producer_submit(lease, ())
    token = result.token
    submission = result.submission
    assert token is submission.completion_token is machine.cleanup_tokens[0]
    assert arena.poll(token) is CompletionStatusV1.PENDING
    assert submission.token_digest == token.digest
    assert (
        submission.channel_id, submission.channel_epoch, submission.slot_index,
        submission.resource_id, submission.allocation_id, submission.allocation_generation,
        submission.slot_epoch, submission.frame_sequence, submission.lease_id, submission.lease_digest,
    ) == (
        lease.channel_id, lease.channel_epoch, lease.slot_index, lease.resource_id,
        lease.allocation_id, lease.allocation_generation, lease.slot_epoch,
        lease.frame_sequence, lease.lease_id, lease.lease_digest,
    )
    pending = arena.snapshot_for(arena.handle_for(lease.resource_id))
    operation = pending.pending_ops[0]
    assert operation.accesses == (AccessIntentV1(
        arena.handle_for(lease.resource_id), ByteRangeV1(0, 24), GpuAccessModeV1.WRITE,
    ),)
    assert pending.status is ArenaStatusV1.IN_FLIGHT
    assert pending.sync_snapshot is before_sync
    assert pending.sync_snapshot.publication_sequence == 0
    assert result.snapshot.slots[lease.slot_index].state is SlotStateV1.IN_FLIGHT
    assert result.snapshot.active_producer_slot_index is None
    assert result.snapshot.completion_watermark == result.snapshot.publication_watermark == 0
    assert machine.submissions == (submission,)
    assert machine.ledger[-1] is result.facts[0]
    assert result.facts[0].kind == "SUBMIT"


def test_three_reserve_submit_cycles_preserve_three_distinct_inflight_slots_and_exact_tokens():
    machine, arena = _channel()
    results = []
    for expected_slot in range(3):
        lease = _reserve(machine)
        assert lease.slot_index == expected_slot
        results.append(machine.producer_submit(lease, ()))
    assert tuple(slot.state for slot in machine.snapshot.slots) == (SlotStateV1.IN_FLIGHT,) * 3
    assert machine.snapshot.active_producer_slot_index is None
    assert len(machine.submissions) == len(machine.cleanup_tokens) == 3
    assert len({id(result.token) for result in results}) == 3
    assert all(arena.poll(result.token) is CompletionStatusV1.PENDING for result in results)
    blocked = machine.producer_reserve()
    assert blocked.lease is None


def test_draining_closed_failed_reject_submit_and_draining_reserved_may_only_abort():
    draining, _ = _channel()
    draining_lease = _reserve(draining)
    draining._set_lifecycle_for_testing(ChannelLifecycleV1.DRAINING)
    _assert_code("CH004", lambda: draining.producer_submit(draining_lease, ()))
    aborted = draining.producer_abort(draining_lease)
    assert aborted.snapshot.lifecycle is ChannelLifecycleV1.DRAINING
    assert aborted.snapshot.slots[draining_lease.slot_index].state is SlotStateV1.FREE
    assert draining.active_lease is None

    for lifecycle in (ChannelLifecycleV1.CLOSED, ChannelLifecycleV1.FAILED):
        machine, _ = _channel()
        lease = _reserve(machine)
        machine._set_lifecycle_for_testing(lifecycle)
        _assert_code("CH004", lambda machine=machine, lease=lease: machine.producer_submit(lease, ()))
        assert machine.active_lease is lease


def test_submit_rejects_copied_subclass_foreign_stale_and_mutated_leases_ch006_without_arena_effect():
    machine, arena = _channel()
    lease = _reserve(machine)
    foreign, _ = _channel()
    foreign_lease = _reserve(foreign)

    class LeaseSubclass(ProducerLeaseV1):
        pass
    subclass = object.__new__(LeaseSubclass)
    for field in fields(lease):
        object.__setattr__(subclass, field.name, getattr(lease, field.name))
    attacks = (
        replace(lease), subclass, foreign_lease,
        object.__new__(ProducerLeaseV1),
    )
    for attack in attacks:
        _assert_code("CH006", lambda attack=attack: machine.producer_submit(attack, ()))
    for name, value in (
        ("channel_epoch", lease.channel_epoch + 1),
        ("allocation_generation", lease.allocation_generation + 1),
        ("slot_epoch", lease.slot_epoch + 1),
        ("frame_sequence", lease.frame_sequence + 1),
        ("lease_digest", "0" * 64),
    ):
        forged = object.__new__(ProducerLeaseV1)
        for field in fields(lease):
            object.__setattr__(forged, field.name, value if field.name == name else getattr(lease, field.name))
        _assert_code("CH006", lambda forged=forged: machine.producer_submit(forged, ()))
    assert machine.active_lease is lease
    assert arena.snapshot_for(arena.handle_for(lease.resource_id)).pending_ops == ()


def test_dependencies_require_exact_tuple_unique_succeeded_live_tokens_from_same_arena_ch008():
    machine, arena = _channel()
    lease = _reserve(machine)
    dependency = _succeeded_dependency(arena, machine.binding_set.descriptor.slot_resource_ids[2])
    foreign_machine, foreign_arena = _channel()
    foreign_token = _succeeded_dependency(foreign_arena, foreign_machine.binding_set.descriptor.slot_resource_ids[2])
    pending = arena.submit_gpu_use(
        "pending-dependency", (AccessIntentV1(
            arena.handle_for(machine.binding_set.descriptor.slot_resource_ids[1]),
            ByteRangeV1(0, 4), GpuAccessModeV1.WRITE,
        ),),
    ).token
    attacks = (
        [dependency], (replace(dependency),), (dependency, dependency),
        (pending,), (foreign_token,), (ThrowingValue(),),
    )
    before = machine.snapshot
    for attack in attacks:
        _assert_code("CH008", lambda attack=attack: machine.producer_submit(lease, attack))
        assert machine.snapshot is before and machine.active_lease is lease
        assert arena.snapshot_for(arena.handle_for(lease.resource_id)).pending_ops == ()
    arena.complete(pending, CompletionStatusV1.FAILED, False)
    result = machine.producer_submit(lease, (dependency,))
    assert result.token is machine.cleanup_tokens[-1]


def test_resource_model_map_or_pending_conflict_leaves_channel_reserved_retryable_and_no_token_or_fact_leak():
    machine, arena = _channel()
    lease = _reserve(machine)
    handle = arena.handle_for(lease.resource_id)
    mapped = arena.map(handle, ByteRangeV1(0, 4), MapModeV1.WRITE)
    before_snapshot, before_ledger = machine.snapshot, machine.ledger
    with pytest.raises(ResourceModelValidationErrorV1):
        machine.producer_submit(lease, ())
    assert machine.snapshot is before_snapshot and machine.ledger is before_ledger
    assert machine.active_lease is lease and machine.submissions == machine.cleanup_tokens == ()
    arena.unmap(mapped.lease)
    submitted = machine.producer_submit(lease, ())
    assert arena.poll(submitted.token) is CompletionStatusV1.PENDING


def test_arena_failure_before_observation_leaves_reserved_retryable_and_channel_ids_ledger_unchanged():
    fail = True
    def arena_failure(phase, _context):
        if fail and phase == "submit_before_observation":
            raise RuntimeError("arena pre-observation failure")
    machine, arena = _channel(arena_failure=arena_failure)
    lease = _reserve(machine)
    before = (machine.snapshot, machine.ledger, machine.submissions, machine.cleanup_tokens)
    with pytest.raises(RuntimeError, match="pre-observation"):
        machine.producer_submit(lease, ())
    assert (machine.snapshot, machine.ledger, machine.submissions, machine.cleanup_tokens) == before
    assert machine.active_lease is lease
    assert arena.snapshot_for(arena.handle_for(lease.resource_id)).pending_ops == ()
    fail = False
    assert machine.producer_submit(lease, ()).token is machine.cleanup_tokens[0]


@pytest.mark.parametrize("phase", (
    "submit_before_intent", "submit_before_arena", "submit_after_arena",
    "submit_before_submission", "submit_before_snapshot", "submit_before_fact",
    "submit_before_commit",
))
def test_channel_construction_failure_is_atomic_before_arena_and_failed_with_exact_cleanup_after_arena(phase):
    def channel_failure(observed, _context):
        if observed == phase:
            raise RuntimeError(phase)
    machine, arena = _channel(channel_failure=channel_failure)
    lease = _reserve(machine)
    before_snapshot, before_ledger = machine.snapshot, machine.ledger
    with pytest.raises(RuntimeError, match=phase):
        machine.producer_submit(lease, ())
    if phase in {"submit_before_intent", "submit_before_arena"}:
        assert machine.snapshot is before_snapshot
        assert machine.lifecycle is ChannelLifecycleV1.OPEN
        assert machine.active_lease is lease
        assert machine.cleanup_tokens == machine.submissions == ()
        assert arena.snapshot_for(arena.handle_for(lease.resource_id)).pending_ops == ()
    else:
        assert machine.lifecycle is ChannelLifecycleV1.FAILED
        assert machine.active_lease is None
        assert len(machine.cleanup_tokens) == 1
        token = machine.cleanup_tokens[0]
        assert type(token) is CompletionTokenV1
        assert arena.poll(token) is CompletionStatusV1.PENDING
        assert machine.snapshot.slots[lease.slot_index].state is SlotStateV1.IN_FLIGHT
        assert machine.submissions == ()
    assert machine.ledger is before_ledger


def test_wrong_or_mutated_arena_submission_token_fails_ch007_and_binding_drift_fails_ch014(monkeypatch):
    machine, _ = _channel()
    lease = _reserve(machine)
    foreign_machine, foreign_arena = _channel()
    foreign_result = foreign_arena.submit_gpu_use(
        "foreign", (AccessIntentV1(
            foreign_arena.handle_for(foreign_machine.binding_set.descriptor.slot_resource_ids[0]),
            ByteRangeV1(0, 24), GpuAccessModeV1.WRITE,
        ),),
    )
    def wrong_token(_self, _node_id, _accesses, _dependencies=()):
        return foreign_result
    monkeypatch.setattr(RecordingResourceArenaV1, "submit_gpu_use", wrong_token)
    _assert_code("CH007", lambda: machine.producer_submit(lease, ()))
    assert machine.lifecycle is ChannelLifecycleV1.FAILED
    assert machine.cleanup_tokens == ()

    other, _ = _channel()
    other_lease = _reserve(other)
    object.__setattr__(other.binding_set.physical_snapshots[0], "generation", 99)
    _assert_code("CH014", lambda: other.producer_submit(other_lease, ()))


def test_submission_and_token_signature_mutation_are_detected_ch007_without_early_publication():
    machine, arena = _channel()
    result = machine.producer_submit(_reserve(machine), ())
    object.__setattr__(result.token, "digest", "0" * 64)
    _assert_code("CH007", lambda: machine.validate_submission(result.submission))
    assert machine.snapshot.publication_watermark == machine.snapshot.completion_watermark == 0

    machine2, _ = _channel()
    result2 = machine2.producer_submit(_reserve(machine2), ())
    object.__setattr__(result2.submission, "submission_digest", "0" * 64)
    _assert_code("CH007", lambda: machine2.validate_submission(result2.submission))
