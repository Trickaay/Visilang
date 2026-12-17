"""ChannelV1 recording contract Slice 7: consumer poll/acquire/release."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    CHANNEL_CONSUMER_DIAGNOSTIC_CODES_V1,
    ChannelAcquireNotReadyFactV1,
    ChannelConsumerAcquireFactV1,
    ChannelConsumerAcquireResultV1,
    ChannelConsumerReleaseFactV1,
    ChannelConsumerReleaseResultV1,
    ChannelCurrentMetadataV1,
    ChannelPollResultV1,
    ChannelPollStatusV1,
    ChannelRecordingMachineV1,
    ChannelSubmitValidationErrorV1,
    ConsumerAcquireCategoryV1,
    ConsumerLeaseV1,
    ConsumerWaitPredicateV1,
    ConsumerWaitTicketV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import (
    ChannelLifecycleV1, SlotStateV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ArenaStatusV1, ByteRangeV1, CompletionStatusV1, MapModeV1,
    MapReadinessV1, MapResultV1, RecordingResourceArenaV1, UnmapResultV1,
)
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _publish(machine: ChannelRecordingMachineV1):
    issued = _submit(machine)
    machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED)
    return issued


def _assert_code(code, call):
    with pytest.raises(ChannelSubmitValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _seed_slot_zero(arena, resource_id, payload):
    mapped = arena.map(arena.handle_for(resource_id), ByteRangeV1(0, len(payload)), MapModeV1.WRITE)
    mapped.view[:] = payload
    arena.unmap(mapped.lease)


def _revision(snapshot):
    payload = tuple(getattr(snapshot, field.name) for field in fields(type(snapshot)))
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def test_poll_latest_is_pure_and_distinguishes_empty_unchanged_available_unavailable():
    machine, arena = _channel()
    before = (machine.snapshot, machine.ledger)
    arena_before = tuple(arena.snapshot_for(arena.handle_for(r)) for r in machine.binding_set.descriptor.slot_resource_ids)

    empty = machine.poll_latest(0)
    assert empty == ChannelPollResultV1(ChannelPollStatusV1.EMPTY, None)
    assert (machine.snapshot, machine.ledger) == before

    issued = _publish(machine)
    metadata = ChannelCurrentMetadataV1(
        machine.snapshot.descriptor_sha256, machine.snapshot.channel_epoch,
        issued.submission.slot_index, issued.submission.resource_id,
        issued.submission.allocation_id, issued.submission.allocation_generation,
        issued.submission.slot_epoch, issued.submission.frame_sequence, 1, 1,
    )
    available = machine.poll_latest(0)
    unchanged = machine.poll_latest(1)
    assert available == ChannelPollResultV1(ChannelPollStatusV1.AVAILABLE, metadata)
    assert unchanged == ChannelPollResultV1(ChannelPollStatusV1.UNCHANGED, metadata)
    stable = (machine.snapshot, machine.ledger)
    assert machine.poll_latest(0) == available
    assert (machine.snapshot, machine.ledger) == stable
    assert all(arena.snapshot_for(arena.handle_for(r)).active_lease_id is None for r in machine.binding_set.descriptor.slot_resource_ids)

    current = machine.snapshot.current_slot_index
    slots = list(machine.snapshot.slots)
    slots[current] = replace(
        slots[current], state=SlotStateV1.FREE, frame_sequence=None,
        completion_sequence=None, publication_sequence=None, acquired_once=False,
    )
    machine._snapshot = replace(machine.snapshot, slots=tuple(slots), current_slot_index=None)
    unavailable = machine.poll_latest(0)
    assert unavailable == ChannelPollResultV1(ChannelPollStatusV1.UNAVAILABLE, None)
    assert machine.ledger is stable[1]
    assert arena_before[1:] == tuple(
        arena.snapshot_for(arena.handle_for(r)) for r in machine.binding_set.descriptor.slot_resource_ids[1:]
    )


@pytest.mark.parametrize("after", [-1, True, 1.0, U64_MAX + 1])
def test_poll_latest_requires_exact_u64(after):
    machine, _ = _channel()
    _assert_code("CH013", lambda: machine.poll_latest(after))


def test_consumer_acquire_maps_full_range_read_before_committing_hold_cursor_and_fact():
    machine, arena = _channel()
    resource_id = machine.binding_set.descriptor.slot_resource_ids[0]
    payload = b"consumer-bytes-exact!!!"  # 23 bytes
    payload += b"!"
    assert len(payload) == 24
    _seed_slot_zero(arena, resource_id, payload)
    issued = _publish(machine)
    before_ledger = machine.ledger

    result = machine.consumer_acquire()

    assert type(result) is ChannelConsumerAcquireResultV1
    assert result.category is ConsumerAcquireCategoryV1.READY
    assert type(result.lease) is ConsumerLeaseV1 and result.wait_ticket is None
    assert result.view.tobytes() == payload
    slot = result.snapshot.slots[issued.submission.slot_index]
    assert slot.state is SlotStateV1.CONSUMER_HELD_CURRENT
    assert slot.acquired_once is True
    assert result.snapshot.active_consumer_slot_index == issued.submission.slot_index
    assert result.snapshot.consumer_cursor == slot.publication_sequence == 1
    assert result.lease.map_lease_id == result.map_lease.lease_id
    assert result.lease.map_lease_digest == result.map_lease.handle_digest
    backing = arena.snapshot_for(arena.handle_for(resource_id))
    assert backing.status is ArenaStatusV1.MAPPED
    assert result.map_result.readiness is MapReadinessV1.READY
    assert result.map_lease.start == 0 and result.map_lease.length == 24
    assert result.map_lease.mode is MapModeV1.READ
    assert machine.active_consumer_lease is result.lease
    assert machine.ledger == before_ledger + result.facts
    assert machine.ledger[-1] is result.facts[0]


def test_acquire_not_ready_for_no_current_appends_exact_observation_fact_only():
    machine, _ = _channel()
    before_snapshot = machine.snapshot
    before_ledger = machine.ledger
    none = machine.consumer_acquire()
    assert none.category is ConsumerAcquireCategoryV1.NOT_READY
    assert none.lease is none.map_lease is none.view is None
    assert type(none.wait_ticket) is ConsumerWaitTicketV1
    assert none.wait_ticket.predicate is ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION
    assert none.wait_ticket.diagnostic_code == "CH010"
    expected = ChannelAcquireNotReadyFactV1(
        "ACQUIRE_NOT_READY", machine.snapshot.descriptor_sha256,
        machine.snapshot.channel_epoch, ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION,
        _revision(before_snapshot), 0, 0, none.wait_ticket.attempt_id, "CH010",
        "NO_CURRENT_PUBLICATION",
    )
    assert none.facts == (expected,)
    assert machine.snapshot is before_snapshot
    assert machine.ledger == before_ledger + (expected,)
    assert machine.ledger[-1] is none.facts[0]


def test_acquire_not_ready_for_active_hold_or_already_acquired_appends_observation_fact_only():
    machine, _ = _channel()

    _publish(machine)
    acquired = machine.consumer_acquire()
    held_snapshot = machine.snapshot
    held_ledger = machine.ledger
    held_lease = machine.active_consumer_lease
    blocked = machine.consumer_acquire()
    assert blocked.category is ConsumerAcquireCategoryV1.NOT_READY
    assert blocked.wait_ticket.diagnostic_code == "CH010"
    assert len(blocked.facts) == 1 and blocked.facts[0].reason == "ACTIVE_CONSUMER_HOLD"
    assert machine.snapshot is held_snapshot and machine.active_consumer_lease is held_lease
    assert machine.ledger == held_ledger + blocked.facts
    machine.consumer_release(acquired.lease)
    stable_snapshot = machine.snapshot
    stable_ledger = machine.ledger
    redelivery = machine.consumer_acquire()
    assert redelivery.category is ConsumerAcquireCategoryV1.NOT_READY
    assert len(redelivery.facts) == 1 and redelivery.facts[0].reason == "CURRENT_ALREADY_ACQUIRED"
    assert machine.snapshot is stable_snapshot
    assert machine.ledger == stable_ledger + redelivery.facts


def test_map_conflict_poison_and_adapter_failure_return_not_ready_without_channel_commit_or_cursor_change():
    for case in ("conflict", "poison", "adapter_failure"):
        fail_map = False
        fail_unmap = False
        def fail(phase, _context):
            if fail_map and phase == "map_before_view":
                raise RuntimeError("map exposure failed")
            if fail_unmap and phase == "unmap_after_write":
                raise RuntimeError("external unmap failed")
        machine, arena = _channel(arena_failure=fail)
        issued = _publish(machine)
        handle = arena.handle_for(issued.submission.resource_id)
        external = None
        if case in {"conflict", "poison"}:
            external = arena.map(handle, ByteRangeV1(0, 24), MapModeV1.READ)
        if case == "poison":
            fail_unmap = True
            with pytest.raises(RuntimeError, match="external unmap failed"):
                arena.unmap(external.lease)
            fail_unmap = False
            assert arena.snapshot_for(handle).status is ArenaStatusV1.POISONED
        elif case == "adapter_failure":
            fail_map = True
        before_snapshot = machine.snapshot
        before_ledger = machine.ledger
        before_lease = machine.active_consumer_lease
        result = machine.consumer_acquire()
        assert result.category is ConsumerAcquireCategoryV1.NOT_READY
        assert result.wait_ticket.diagnostic_code == "CH010"
        assert len(result.facts) == 1 and result.facts[0].reason == "MAP_NOT_READY"
        assert machine.snapshot is before_snapshot and machine.active_consumer_lease is before_lease
        assert machine.ledger == before_ledger + result.facts
        assert machine.snapshot.current_slot_index == issued.submission.slot_index
        if case == "conflict":
            arena.unmap(external.lease)


def test_release_held_current_unmaps_first_restores_current_and_never_redelivers():
    machine, arena = _channel()
    issued = _publish(machine)
    acquired = machine.consumer_acquire()
    result = machine.consumer_release(acquired.lease)

    assert type(result) is ChannelConsumerReleaseResultV1
    slot = result.snapshot.slots[issued.submission.slot_index]
    assert slot.state is SlotStateV1.CURRENT and slot.acquired_once is True
    assert result.snapshot.current_slot_index == issued.submission.slot_index
    assert result.snapshot.active_consumer_slot_index is None
    assert result.snapshot.consumer_cursor == 1
    assert machine.active_consumer_lease is None
    assert type(result.backing_result) is UnmapResultV1
    assert result.backing_result.transition_fact is None
    assert arena.snapshot_for(arena.handle_for(issued.submission.resource_id)).status is ArenaStatusV1.IDLE
    with pytest.raises(BufferError):
        acquired.view.tobytes()
    assert machine.consumer_acquire().category is ConsumerAcquireCategoryV1.NOT_READY


def test_new_publication_while_held_supersedes_without_reuse_then_release_frees_old():
    machine, _ = _channel()
    first = _publish(machine)
    held = machine.consumer_acquire()
    second = _submit(machine)
    completed = machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    assert completed.snapshot.slots[first.submission.slot_index].state is SlotStateV1.CONSUMER_HELD_SUPERSEDED
    assert completed.snapshot.current_slot_index == second.submission.slot_index
    assert completed.snapshot.active_consumer_slot_index == first.submission.slot_index
    assert machine.producer_reserve().lease.slot_index != first.submission.slot_index

    released = machine.consumer_release(held.lease)
    old = released.snapshot.slots[first.submission.slot_index]
    assert (old.state, old.frame_sequence, old.completion_sequence, old.publication_sequence) == (
        SlotStateV1.FREE, None, None, None,
    )
    assert released.snapshot.current_slot_index == second.submission.slot_index
    assert released.snapshot.slots[second.submission.slot_index].state is SlotStateV1.CURRENT
    acquired_second = machine.consumer_acquire()
    assert acquired_second.lease.publication_sequence == 2


def test_equal_copy_foreign_stale_and_forged_consumer_leases_are_ch011_without_unmap():
    machine, arena = _channel()
    _publish(machine)
    acquired = machine.consumer_acquire()
    foreign, _ = _channel()
    _publish(foreign)
    foreign_lease = foreign.consumer_acquire().lease
    before = (machine.snapshot, machine.ledger, machine.active_consumer_lease)
    attacks = (replace(acquired.lease), foreign_lease, object.__new__(ConsumerLeaseV1))
    for attack in attacks:
        _assert_code("CH011", lambda attack=attack: machine.consumer_release(attack))
        assert (machine.snapshot, machine.ledger, machine.active_consumer_lease) == before
        assert arena.snapshot_for(arena.handle_for(acquired.lease.resource_id)).status is ArenaStatusV1.MAPPED

    original_digest = acquired.lease.lease_digest
    object.__setattr__(acquired.lease, "map_lease_id", "forged-map")
    _assert_code("CH011", lambda: machine.consumer_release(acquired.lease))
    object.__setattr__(acquired.lease, "map_lease_id", acquired.map_lease.lease_id)
    object.__setattr__(acquired.lease, "lease_digest", original_digest)
    machine.consumer_release(acquired.lease)
    _assert_code("CH011", lambda: machine.consumer_release(acquired.lease))


def test_unmap_failure_invalidates_hold_poisons_held_current_and_preserves_history_without_data_result():
    fail_release = False
    def fail(phase, _context):
        if fail_release and phase == "unmap_after_write":
            raise RuntimeError("consumer read unmap failed")
    machine, arena = _channel(arena_failure=fail)
    issued = _publish(machine)
    acquired = machine.consumer_acquire()
    fail_release = True
    with pytest.raises(RuntimeError, match="consumer read unmap failed"):
        machine.consumer_release(acquired.lease)

    slot = machine.snapshot.slots[issued.submission.slot_index]
    assert slot.state is SlotStateV1.POISONED
    assert (slot.frame_sequence, slot.completion_sequence, slot.publication_sequence) == (None, None, None)
    assert machine.snapshot.current_slot_index is None
    assert machine.snapshot.active_consumer_slot_index is None
    assert machine.snapshot.publication_watermark == machine.snapshot.consumer_cursor == 1
    assert machine.active_consumer_lease is None
    assert arena.snapshot_for(arena.handle_for(issued.submission.resource_id)).status is ArenaStatusV1.POISONED
    with pytest.raises(BufferError):
        acquired.view.tobytes()
    _assert_code("CH011", lambda: machine.consumer_release(acquired.lease))
    assert machine.poll_latest(0).status is ChannelPollStatusV1.UNAVAILABLE


def test_unmap_failure_of_held_superseded_preserves_newer_current_and_cursor():
    fail_release = False
    def fail(phase, _context):
        if fail_release and phase == "unmap_after_write":
            raise RuntimeError("release failed")
    machine, _ = _channel(arena_failure=fail)
    first = _publish(machine)
    held = machine.consumer_acquire()
    second = _submit(machine)
    machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    fail_release = True
    with pytest.raises(RuntimeError, match="release failed"):
        machine.consumer_release(held.lease)
    assert machine.snapshot.slots[first.submission.slot_index].state is SlotStateV1.POISONED
    assert machine.snapshot.current_slot_index == second.submission.slot_index
    assert machine.snapshot.slots[second.submission.slot_index].state is SlotStateV1.CURRENT
    assert machine.snapshot.consumer_cursor == 1 and machine.snapshot.publication_watermark == 2
    assert machine.consumer_acquire().lease.publication_sequence == 2


def test_resource_model_not_ready_result_is_channel_not_ready_without_commit(monkeypatch):
    machine, arena = _channel()
    issued = _publish(machine)
    handle = arena.handle_for(issued.submission.resource_id)
    backing = arena.snapshot_for(handle)
    def not_ready(self, *args, **kwargs):
        return MapResultV1(MapReadinessV1.NOT_READY, None, None, None, backing, None)
    monkeypatch.setattr(RecordingResourceArenaV1, "map", not_ready)
    before_snapshot = machine.snapshot
    before_ledger = machine.ledger
    result = machine.consumer_acquire()
    assert result.category is ConsumerAcquireCategoryV1.NOT_READY
    assert result.wait_ticket.diagnostic_code == "CH010"
    assert len(result.facts) == 1 and result.facts[0].reason == "MAP_NOT_READY"
    assert machine.snapshot is before_snapshot
    assert machine.ledger == before_ledger + result.facts
    assert arena.snapshot_for(handle) is backing


def test_resource_model_result_identity_mismatch_is_ch014_and_fail_closed(monkeypatch):
    machine, arena = _channel()
    _publish(machine)
    original_map = RecordingResourceArenaV1.map
    def copied_map(self, *args, **kwargs):
        result = original_map(self, *args, **kwargs)
        return replace(result, lease=replace(result.lease))
    monkeypatch.setattr(RecordingResourceArenaV1, "map", copied_map)
    before = machine.snapshot
    _assert_code("CH014", machine.consumer_acquire)
    assert machine.snapshot is before and machine.active_consumer_lease is None


def test_draining_allows_poll_acquire_release_but_closed_rejects_consumer_transitions():
    machine, _ = _channel()
    _publish(machine)
    machine._set_lifecycle_for_testing(ChannelLifecycleV1.DRAINING)
    assert machine.poll_latest(0).status is ChannelPollStatusV1.AVAILABLE
    held = machine.consumer_acquire()
    assert held.snapshot.lifecycle is ChannelLifecycleV1.DRAINING
    assert machine.consumer_release(held.lease).snapshot.lifecycle is ChannelLifecycleV1.DRAINING

    closed, _ = _channel()
    closed._set_lifecycle_for_testing(ChannelLifecycleV1.CLOSED)
    assert closed.poll_latest(0).status is ChannelPollStatusV1.EMPTY
    _assert_code("CH004", closed.consumer_acquire)

    held_closed, _ = _channel()
    _publish(held_closed)
    held = held_closed.consumer_acquire()
    held_closed._set_lifecycle_for_testing(ChannelLifecycleV1.CLOSED)
    _assert_code("CH004", lambda: held_closed.consumer_release(held.lease))
    assert held_closed.active_consumer_lease is held.lease
    held_closed._set_lifecycle_for_testing(ChannelLifecycleV1.OPEN)
    held_closed.consumer_release(held.lease)


def test_consumer_records_are_exact_frozen_slotted_and_facts_bind_ledger():
    assert CHANNEL_CONSUMER_DIAGNOSTIC_CODES_V1 == ("CH004", "CH010", "CH011", "CH013", "CH014")
    expected = {
        ChannelCurrentMetadataV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
            "publication_sequence",
        ),
        ChannelPollResultV1: ("status", "metadata"),
        ConsumerWaitTicketV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
            "publication_sequence", "predicate", "after_publication_sequence", "attempt_id",
            "diagnostic_code",
        ),
        ConsumerLeaseV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
            "publication_sequence", "map_lease_id", "map_lease_digest", "lease_id", "lease_digest",
        ),
        ChannelConsumerAcquireFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "allocation_generation",
            "slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence",
            "map_lease_id", "lease_id", "lease_digest",
        ),
        ChannelAcquireNotReadyFactV1: (
            "kind", "channel_id", "channel_epoch", "predicate",
            "observed_state_revision", "after_publication_sequence",
            "observed_publication_sequence", "attempt_id", "diagnostic_code", "reason",
        ),
        ChannelConsumerReleaseFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "allocation_generation",
            "slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence",
            "map_lease_id", "lease_id", "released_state",
        ),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    machine, _ = _channel()
    _publish(machine)
    acquired = machine.consumer_acquire()
    released = machine.consumer_release(acquired.lease)
    for value in (acquired.lease, acquired.facts[0], released.facts[0], acquired, released):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(type(value))[0].name, None)
    assert acquired.facts[0].kind == "CONSUMER_ACQUIRE"
    assert released.facts[0].kind == "CONSUMER_RELEASE"
    assert machine.ledger[-2] is acquired.facts[0]
    assert machine.ledger[-1] is released.facts[0]
