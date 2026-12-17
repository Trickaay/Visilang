"""ChannelV1 recording contract Slice 10: uniformly zero-size semantic path."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    CHANNEL_ZERO_DIAGNOSTIC_CODES_V1,
    ChannelConsumerAcquireFactV1,
    ChannelCursorSkippedPublicationFactV1,
    ChannelPollStatusV1,
    ChannelProducerCompletedFactV1,
    ChannelPublicationDroppedFactV1,
    ChannelPublicationFactV1,
    ChannelRecordingMachineV1,
    ChannelSubmitValidationErrorV1,
    ChannelZeroCompletedFactV1,
    ConsumerAcquireCategoryV1,
    ConsumerLeaseV1,
    EmptyPayloadV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import SlotStateV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ByteRangeV1,
    CompletionStatusV1,
    MapModeV1,
    RecordingResourceArenaV1,
    ZeroResourceOperationKindV1,
    ZeroResourceTransitionFactV1,
)
from relativity_kernel_dsl.resource_model_v1 import ResourceModelValidationErrorV1
from test_channel_v1_descriptor import ThrowingValue, _binding_set
from test_channel_v1_submit_v1 import _channel


class ThrowingObservation:
    def __call__(self, *_args, **_kwargs):
        raise AssertionError("runtime seam was observed")

    def __eq__(self, _other):
        raise AssertionError("runtime identity equality was observed")

    def __hash__(self):
        raise AssertionError("runtime identity hash was observed")

    def __repr__(self):
        raise AssertionError("runtime identity repr was observed")


class CounterSentinel:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        raise AssertionError("runtime operation counter advanced")


def _zero_channel():
    binding = _binding_set(zero=True)
    counter = CounterSentinel()
    arena = RecordingResourceArenaV1(
        "zero-channel-arena", binding.logical_descriptors, binding.physical_snapshots,
        (), counter, failure_injector=ThrowingObservation(),
    )
    return ChannelRecordingMachineV1(binding, arena), arena, counter


def _reserve(machine):
    result = machine.producer_reserve()
    assert result.lease is not None
    return result.lease


def _submit_zero(machine):
    return machine.producer_submit(_reserve(machine), ())


def _assert_code(code, call):
    with pytest.raises(ChannelSubmitValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _arena_identity(arena):
    return (
        arena.runtime_operation_count_for_testing(), arena.staging_ids_for_testing(),
        dict(arena._tokens), dict(arena._copy_tokens), dict(arena._allocations),
        tuple(arena._zero_resources),
    )


def test_zero_records_are_exact_frozen_slotted_and_runtime_identity_free():
    assert CHANNEL_ZERO_DIAGNOSTIC_CODES_V1 == ("CH017",)
    assert tuple(field.name for field in fields(EmptyPayloadV1)) == (
        "resource_id", "byte_count",
    )
    assert tuple(field.name for field in fields(ChannelZeroCompletedFactV1)) == (
        "kind", "channel_id", "channel_epoch", "slot_index", "slot_epoch",
        "frame_sequence", "completion_sequence", "disposition",
    )
    payload = EmptyPayloadV1("scan.slot0", 0)
    assert not hasattr(payload, "__dict__")
    with pytest.raises(FrozenInstanceError):
        payload.byte_count = 1  # type: ignore[misc]
    forbidden = {
        "allocation_id", "allocation_generation", "adapter_id", "arena_id", "handle",
        "token", "operation_id", "map_lease_id", "copy", "wait", "handoff",
        "writer", "version", "duration_ns",
    }
    assert forbidden.isdisjoint(field.name for field in fields(ChannelZeroCompletedFactV1))


def test_uniform_empty_init_and_reserve_are_cyclic_with_exact_none_allocation_identity():
    machine, arena, counter = _zero_channel()
    assert machine.binding_set.arena_id is machine.binding_set.adapter_id is None
    assert all(item.logical_byte_length == 0 for item in machine.binding_set.logical_descriptors)
    assert all(
        physical.allocation_id is physical.generation is physical.adapter_id
        is physical.adapter_kind is physical.storage_mode is physical.visibility
        is physical.release_ownership is physical.handle_reference is None
        and physical.requested_capacity_bytes == 0
        and physical.bindings[0].offset_bytes == physical.bindings[0].length_bytes == 0
        for physical in machine.binding_set.physical_snapshots
    )
    assert all(
        slot.allocation_id is slot.allocation_generation is None
        for slot in machine.snapshot.slots
    )
    observed = []
    for _ in range(6):
        lease = _reserve(machine)
        observed.append(lease.slot_index)
        assert lease.allocation_id is lease.allocation_generation is None
        assert lease.slot_epoch >= 1 and lease.frame_sequence >= 1
        machine.producer_abort(lease)
    assert observed == [0, 1, 2, 0, 1, 2]
    assert counter.calls == 0 and _arena_identity(arena)[:5] == (0, (), {}, {}, {})


def test_zero_submit_plans_exact_zero_noop_and_atomically_completes_and_publishes_without_runtime_work():
    machine, arena, counter = _zero_channel()
    lease = _reserve(machine)
    before_arena = _arena_identity(arena)
    result = machine.producer_submit(lease, ())

    assert result.submission is result.token is None
    assert tuple(type(fact) for fact in result.facts) == (
        ZeroResourceTransitionFactV1, ChannelZeroCompletedFactV1,
        ChannelPublicationFactV1,
    )
    assert result.facts[0] == ZeroResourceTransitionFactV1(
        "ZERO_NOOP", lease.resource_id, 0, ZeroResourceOperationKindV1.SUBMIT,
    )
    completed = result.facts[1]
    assert completed.kind == "ZERO_COMPLETED"
    assert completed.disposition.value == "PUBLISHED"
    slot = result.snapshot.slots[lease.slot_index]
    assert slot.state is SlotStateV1.CURRENT
    assert (slot.frame_sequence, slot.completion_sequence, slot.publication_sequence) == (1, 1, 1)
    assert result.snapshot.active_producer_slot_index is None
    assert machine.latest_successful_frame == 1
    assert machine.submissions == machine.cleanup_tokens == ()
    assert _arena_identity(arena) == before_arena and counter.calls == 0
    assert not any(type(fact) is ChannelProducerCompletedFactV1 for fact in machine.ledger)
    assert not any(
        word in field.name
        for fact in result.facts[1:] for field in fields(type(fact))
        for word in ("operation_id", "token", "allocation", "map", "copy", "wait", "handoff")
    )


def test_zero_submit_rejects_dependencies_and_callback_without_observing_token_or_mutating():
    machine, arena, counter = _zero_channel()
    lease = _reserve(machine)
    before = (machine.snapshot, machine.ledger, _arena_identity(arena))
    _assert_code("CH008", lambda: machine.producer_submit(lease, (ThrowingValue(),)))
    assert (machine.snapshot, machine.ledger, _arena_identity(arena)) == before

    result = machine.producer_submit(lease, ())
    settled = (machine.snapshot, machine.ledger, _arena_identity(arena))
    _assert_code("CH008", lambda: machine.complete_producer(
        result.submission, CompletionStatusV1.SUCCEEDED,
    ))
    assert (machine.snapshot, machine.ledger, _arena_identity(arena)) == settled
    assert counter.calls == 0


def test_zero_poll_acquire_and_release_are_semantic_only_with_empty_payload_and_none_map_identity():
    machine, arena, counter = _zero_channel()
    assert machine.poll_latest(0).status is ChannelPollStatusV1.EMPTY
    submitted = _submit_zero(machine)
    available = machine.poll_latest(0)
    assert available.status is ChannelPollStatusV1.AVAILABLE
    assert available.metadata.allocation_id is available.metadata.allocation_generation is None
    assert machine.poll_latest(1).status is ChannelPollStatusV1.UNCHANGED

    before_arena = _arena_identity(arena)
    acquired = machine.consumer_acquire()
    assert acquired.category is ConsumerAcquireCategoryV1.READY
    assert type(acquired.payload) is EmptyPayloadV1
    assert acquired.payload == EmptyPayloadV1(submitted.snapshot.slots[0].resource_id, 0)
    assert acquired.view is acquired.payload
    assert acquired.map_lease is acquired.map_result is None
    assert type(acquired.lease) is ConsumerLeaseV1
    assert acquired.lease.allocation_id is acquired.lease.allocation_generation is None
    assert acquired.lease.map_lease_id is acquired.lease.map_lease_digest is None
    assert type(acquired.facts[-1]) is ChannelConsumerAcquireFactV1
    assert acquired.facts[-1].allocation_generation is acquired.facts[-1].map_lease_id is None
    released = machine.consumer_release(acquired.lease)
    assert released.backing_result is None
    assert released.facts[0].allocation_generation is released.facts[0].map_lease_id is None
    assert released.snapshot.slots[0].state is SlotStateV1.CURRENT
    assert machine.consumer_acquire().category is ConsumerAcquireCategoryV1.NOT_READY
    assert _arena_identity(arena) == before_arena and counter.calls == 0


def test_zero_cycles_preserve_held_supersession_drop_skip_and_cyclic_reuse_rules():
    machine, arena, counter = _zero_channel()
    first = _submit_zero(machine)
    held = machine.consumer_acquire()
    second = _submit_zero(machine)
    assert second.snapshot.slots[first.snapshot.current_slot_index].state is SlotStateV1.CONSUMER_HELD_SUPERSEDED
    assert not any(type(fact) is ChannelPublicationDroppedFactV1 for fact in machine.ledger)
    machine.consumer_release(held.lease)

    third = _submit_zero(machine)
    fourth = _submit_zero(machine)
    assert tuple(entry.slot_index for entry in machine.publication_history) == (0, 1, 2, 0)
    drops = tuple(fact for fact in machine.ledger if type(fact) is ChannelPublicationDroppedFactV1)
    assert tuple(fact.publication_sequence for fact in drops) == (2, 3)
    acquired = machine.consumer_acquire()
    skips = tuple(fact for fact in acquired.facts if type(fact) is ChannelCursorSkippedPublicationFactV1)
    assert tuple(fact.publication_sequence for fact in skips) == (2, 3)
    assert acquired.lease.publication_sequence == fourth.snapshot.publication_watermark == 4
    assert machine.snapshot.dropped_count == machine.snapshot.skipped_count == 2
    assert counter.calls == 0 and _arena_identity(arena)[:5] == (0, (), {}, {}, {})


def test_zero_copied_and_stale_producer_and_consumer_leases_fail_closed_without_runtime_observation():
    machine, arena, counter = _zero_channel()
    producer = _reserve(machine)
    before = (machine.snapshot, machine.ledger, _arena_identity(arena))
    _assert_code("CH006", lambda: machine.producer_submit(replace(producer), ()))
    assert (machine.snapshot, machine.ledger, _arena_identity(arena)) == before
    machine.producer_submit(producer, ())
    acquired = machine.consumer_acquire()
    held = (machine.snapshot, machine.ledger, _arena_identity(arena))
    _assert_code("CH011", lambda: machine.consumer_release(replace(acquired.lease)))
    assert (machine.snapshot, machine.ledger, _arena_identity(arena)) == held
    machine.consumer_release(acquired.lease)
    _assert_code("CH011", lambda: machine.consumer_release(acquired.lease))
    assert counter.calls == 0


def test_hostile_empty_binding_drift_is_ch017_atomic_and_unobserved():
    machine, arena, counter = _zero_channel()
    lease = _reserve(machine)
    physical = machine.binding_set.physical_snapshots[lease.slot_index]
    object.__setattr__(physical, "handle_reference", ThrowingObservation())
    before = (machine.snapshot, machine.ledger, _arena_identity(arena))
    error = _assert_code("CH017", lambda: machine.producer_submit(lease, ()))
    assert error.diagnostic.path == "binding.handle_reference"
    assert (machine.snapshot, machine.ledger, _arena_identity(arena)) == before
    assert counter.calls == 0


def test_nonzero_zero_length_request_remains_invalid_existing_behavior():
    _machine, arena = _channel()
    handle = arena.handle_for("scan.slot0")
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        arena.map(handle, ByteRangeV1(0, 0), MapModeV1.READ)
    assert caught.value.diagnostic.code == "RM008"
