"""ChannelV1 recording contract Slice 9: ABA/epoch/live identity closure."""
from __future__ import annotations

from dataclasses import replace
from itertools import count

import pytest

from relativity_kernel_dsl.channel_v1 import ChannelValidationErrorV1
from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelCurrentMetadataV1,
    ChannelRecordingMachineV1,
    ChannelSubmitValidationErrorV1,
)
from relativity_kernel_dsl.channel_v1_transitions_v1 import ProducerTransitionValidationErrorV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    CompletionStatusV1,
    RecordingResourceArenaV1,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import AllocationSyncSnapshotV1, SyncStatusV1
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _publish(machine: ChannelRecordingMachineV1):
    submitted = _submit(machine)
    machine.complete_producer(submitted.submission, CompletionStatusV1.SUCCEEDED)
    return submitted


def _new_epoch_machine(
    previous: ChannelRecordingMachineV1,
    *,
    epoch: int | None = None,
) -> ChannelRecordingMachineV1:
    next_epoch = previous.snapshot.channel_epoch + 1 if epoch is None else epoch
    binding = replace(previous.binding_set, channel_epoch=next_epoch)
    syncs = tuple(
        AllocationSyncSnapshotV1(
            physical.allocation_id, physical.generation, physical.requested_capacity_bytes,
            SyncStatusV1.IDLE, (), (), None, (), (), 0,
        )
        for physical in binding.physical_snapshots
    )
    identifiers = count(5000)
    arena = RecordingResourceArenaV1(
        binding.arena_id, binding.logical_descriptors, binding.physical_snapshots,
        syncs, lambda: next(identifiers),
    )
    return ChannelRecordingMachineV1(binding, arena)


def _assert_code(code: str, call):
    with pytest.raises((ChannelSubmitValidationErrorV1, ProducerTransitionValidationErrorV1)) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def test_publication_metadata_binds_channel_epoch_and_requires_identical_issued_object():
    machine, _ = _channel()
    _publish(machine)
    metadata = machine.poll_latest(0).metadata
    assert type(metadata) is ChannelCurrentMetadataV1
    assert (metadata.channel_id, metadata.channel_epoch) == (
        machine.snapshot.descriptor_sha256, machine.snapshot.channel_epoch,
    )
    assert machine.validate_current_metadata(metadata) is metadata

    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    _assert_code("CH012", lambda: machine.validate_current_metadata(replace(metadata)))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before


def test_wait_tickets_are_exact_issued_snapshot_bound_capabilities():
    producer, _ = _channel()
    for _ in range(3):
        _submit(producer)
    blocked = producer.producer_reserve()
    ticket = blocked.wait_ticket
    assert (
        ticket.slot_index, ticket.resource_id, ticket.allocation_id,
        ticket.allocation_generation, ticket.slot_epoch,
    ) == (None, None, None, None, None)
    assert ticket.frame_sequence == producer.snapshot.producer_frame_watermark + 1
    assert producer.validate_producer_wait_ticket(ticket) is ticket
    before = (producer.snapshot, producer.ledger, producer.cleanup_tokens)
    _assert_code("CH012", lambda: producer.validate_producer_wait_ticket(replace(ticket)))
    assert (producer.snapshot, producer.ledger, producer.cleanup_tokens) == before

    consumer, _ = _channel()
    waiting = consumer.consumer_acquire()
    consumer_ticket = waiting.wait_ticket
    assert (
        consumer_ticket.slot_index, consumer_ticket.resource_id,
        consumer_ticket.allocation_id, consumer_ticket.allocation_generation,
        consumer_ticket.slot_epoch, consumer_ticket.frame_sequence,
        consumer_ticket.completion_sequence, consumer_ticket.publication_sequence,
    ) == (None,) * 8
    assert consumer.validate_consumer_wait_ticket(consumer_ticket) is consumer_ticket
    stable = (consumer.snapshot, consumer.ledger, consumer.cleanup_tokens)
    _assert_code("CH012", lambda: consumer.validate_consumer_wait_ticket(replace(consumer_ticket)))
    assert (consumer.snapshot, consumer.ledger, consumer.cleanup_tokens) == stable


def test_slot_epoch_closes_many_wraps_and_is_distinct_from_allocation_generation():
    machine, _ = _channel()
    stale = None
    observed = []
    for _frame in range(1, 16):
        lease = _reserve(machine)
        if stale is None:
            stale = lease
        observed.append((lease.slot_index, lease.slot_epoch, lease.allocation_generation))
        machine.producer_abort(lease)
    assert [slot for slot, _, _ in observed] == [0, 1, 2] * 5
    assert [epoch for slot, epoch, _ in observed if slot == 0] == [1, 2, 3, 4, 5]
    assert len({generation for _, _, generation in observed}) == 1
    assert len({epoch for _, epoch, _ in observed}) == 5

    active = _reserve(machine)
    before = (machine.snapshot, machine.ledger, machine.active_lease)
    _assert_code("CH006", lambda: machine.producer_abort(stale))
    assert (machine.snapshot, machine.ledger, machine.active_lease) == before
    machine.producer_abort(active)


def test_old_channel_epoch_capabilities_fail_before_observation_or_mutation():
    old_reserved, _ = _channel()
    old_lease = _reserve(old_reserved)
    new_reserved = _new_epoch_machine(old_reserved)
    new_lease = _reserve(new_reserved)
    before = (new_reserved.snapshot, new_reserved.ledger, new_reserved.active_lease)
    _assert_code("CH006", lambda: new_reserved.producer_abort(old_lease))
    assert (new_reserved.snapshot, new_reserved.ledger, new_reserved.active_lease) == before
    new_reserved.producer_abort(new_lease)

    old_submitted, _ = _channel()
    old_submission = _submit(old_submitted).submission
    new_submitted = _new_epoch_machine(old_submitted)
    pending = _submit(new_submitted)
    stable = (new_submitted.snapshot, new_submitted.ledger, new_submitted.cleanup_tokens)
    _assert_code(
        "CH008",
        lambda: new_submitted.complete_producer(old_submission, CompletionStatusV1.SUCCEEDED),
    )
    assert (new_submitted.snapshot, new_submitted.ledger, new_submitted.cleanup_tokens) == stable
    new_submitted.complete_producer(pending.submission, CompletionStatusV1.SUCCEEDED)

    old_published, _ = _channel()
    _publish(old_published)
    old_metadata = old_published.poll_latest(0).metadata
    new_published = _new_epoch_machine(old_published)
    _publish(new_published)
    current = new_published.poll_latest(0).metadata
    unchanged = (new_published.snapshot, new_published.ledger, new_published.cleanup_tokens)
    _assert_code("CH012", lambda: new_published.validate_current_metadata(old_metadata))
    assert new_published.validate_current_metadata(current) is current
    assert (new_published.snapshot, new_published.ledger, new_published.cleanup_tokens) == unchanged


def test_mutated_live_metadata_and_hostile_values_fail_closed_without_field_access():
    machine, _ = _channel()
    _publish(machine)
    metadata = machine.poll_latest(0).metadata
    original = metadata.frame_sequence
    object.__setattr__(metadata, "frame_sequence", original + 1)
    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    _assert_code("CH014", lambda: machine.validate_current_metadata(metadata))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before
    object.__setattr__(metadata, "frame_sequence", original)
    assert machine.validate_current_metadata(metadata) is metadata

    class Throwing:
        def __getattribute__(self, _name):
            raise AssertionError("hostile value was observed")

    _assert_code("CH012", lambda: machine.validate_current_metadata(Throwing()))
    _assert_code("CH012", lambda: machine.validate_current_metadata(True))


def test_channel_epoch_accepts_u64_max_and_refuses_wrap_without_production_reopen():
    base, _ = _channel()
    maximum = _new_epoch_machine(base, epoch=U64_MAX)
    assert maximum.snapshot.channel_epoch == U64_MAX
    with pytest.raises(ChannelValidationErrorV1) as caught:
        _new_epoch_machine(maximum)
    assert caught.value.diagnostic.code == "CH002"
    assert maximum.snapshot.channel_epoch == U64_MAX
