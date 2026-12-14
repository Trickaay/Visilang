"""ChannelV1 recording contract Slice 8: exact drop/skip accounting."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelConsumerAcquireFactV1,
    ChannelCursorSkippedPublicationFactV1,
    ChannelPublicationDroppedFactV1,
    ChannelPublicationHistoryEntryV1,
    ChannelRecordingMachineV1,
    ChannelSubmitValidationErrorV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import ChannelLifecycleV1, ChannelSnapshotV1, SlotStateV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import CompletionStatusV1
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _publish(machine: ChannelRecordingMachineV1):
    issued = _submit(machine)
    completed = machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED)
    return issued, completed


def _assert_code(code, call):
    with pytest.raises(ChannelSubmitValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _forge_snapshot(snapshot: ChannelSnapshotV1, **changes):
    forged = object.__new__(ChannelSnapshotV1)
    for field in fields(ChannelSnapshotV1):
        object.__setattr__(forged, field.name, changes.get(field.name, getattr(snapshot, field.name)))
    return forged


def _drop_facts(machine):
    return tuple(fact for fact in machine.ledger if type(fact) is ChannelPublicationDroppedFactV1)


def _skip_facts(machine):
    return tuple(fact for fact in machine.ledger if type(fact) is ChannelCursorSkippedPublicationFactV1)


def test_publication_history_is_exact_immutable_and_contains_only_real_publications():
    machine, _ = _channel()
    aborted = machine.producer_reserve()
    machine.producer_abort(aborted.lease)
    failed = _submit(machine)
    machine.complete_producer(failed.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    older, newer = _submit(machine), _submit(machine)
    machine.complete_producer(newer.submission, CompletionStatusV1.SUCCEEDED)
    machine.complete_producer(older.submission, CompletionStatusV1.SUCCEEDED)  # stale success
    final, _ = _publish(machine)

    history = machine.publication_history
    assert type(history) is tuple and tuple(item.publication_sequence for item in history) == (1, 2)
    assert tuple(item.frame_sequence for item in history) == (newer.submission.frame_sequence, final.submission.frame_sequence)
    assert tuple(item.slot_index for item in history) == (newer.submission.slot_index, final.submission.slot_index)
    assert tuple(field.name for field in fields(ChannelPublicationHistoryEntryV1)) == (
        "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
        "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
        "publication_sequence",
    )
    for item in history:
        assert type(item) is ChannelPublicationHistoryEntryV1 and not hasattr(item, "__dict__")
        with pytest.raises(FrozenInstanceError):
            item.frame_sequence = 999


def test_replacement_drop_is_exact_once_only_for_unheld_never_acquired_publication():
    machine, _ = _channel()
    first, _ = _publish(machine)
    second, completed = _publish(machine)
    drops = _drop_facts(machine)
    assert len(drops) == machine.snapshot.dropped_count == 1
    drop = drops[0]
    old = machine.publication_history[0]
    assert (drop.publication_sequence, drop.frame_sequence, drop.slot_index) == (
        old.publication_sequence, old.frame_sequence, old.slot_index,
    )
    assert (drop.superseding_publication_sequence, drop.superseding_frame_sequence) == (
        2, second.submission.frame_sequence,
    )
    assert completed.snapshot.slots[first.submission.slot_index].state is SlotStateV1.FREE

    acquired = machine.consumer_acquire()
    machine.consumer_release(acquired.lease)
    _publish(machine)
    assert len(_drop_facts(machine)) == 1  # acquired-once unheld current frees without a drop


def test_held_supersession_and_release_never_drop_the_held_publication():
    machine, _ = _channel()
    first, _ = _publish(machine)
    held = machine.consumer_acquire()
    second, replaced = _publish(machine)
    assert replaced.snapshot.slots[first.submission.slot_index].state is SlotStateV1.CONSUMER_HELD_SUPERSEDED
    assert _drop_facts(machine) == ()
    released = machine.consumer_release(held.lease)
    assert released.snapshot.slots[first.submission.slot_index].state is SlotStateV1.FREE
    assert released.snapshot.current_slot_index == second.submission.slot_index
    assert _drop_facts(machine) == ()


def test_directed_trace_drops_frames_three_four_and_skips_publications_two_three():
    machine, _ = _channel()
    frame1 = _submit(machine)
    machine.complete_producer(frame1.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    frame2, _ = _publish(machine)
    acquired1 = machine.consumer_acquire()
    machine.consumer_release(acquired1.lease)
    frame3, _ = _publish(machine)
    frame4, _ = _publish(machine)
    frame5, _ = _publish(machine)

    acquired4 = machine.consumer_acquire()
    assert acquired4.lease.publication_sequence == 4
    drops = _drop_facts(machine)
    skips = _skip_facts(machine)
    assert [(fact.publication_sequence, fact.frame_sequence) for fact in drops] == [(2, 3), (3, 4)]
    assert [(fact.publication_sequence, fact.frame_sequence) for fact in skips] == [(2, 3), (3, 4)]
    assert all(fact.previous_consumer_cursor == 1 and fact.acquired_publication_sequence == 4 for fact in skips)
    assert tuple(type(fact) for fact in acquired4.facts) == (
        ChannelCursorSkippedPublicationFactV1,
        ChannelCursorSkippedPublicationFactV1,
        ChannelConsumerAcquireFactV1,
    )
    assert machine.snapshot.dropped_count == 2 and machine.snapshot.skipped_count == 2
    assert [frame3.submission.frame_sequence, frame4.submission.frame_sequence, frame5.submission.frame_sequence] == [3, 4, 5]
    assert len({fact.publication_sequence for fact in drops}) == len(drops)
    assert len({fact.publication_sequence for fact in skips}) == len(skips)


def test_cursor_zero_acquires_first_publication_without_skip_and_frame_gaps_are_not_inferred():
    machine, _ = _channel()
    failed = _submit(machine)
    machine.complete_producer(failed.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    published, _ = _publish(machine)
    acquired = machine.consumer_acquire()
    assert published.submission.frame_sequence == 2
    assert acquired.lease.publication_sequence == 1
    assert acquired.facts == (acquired.facts[-1],)
    assert type(acquired.facts[0]) is ChannelConsumerAcquireFactV1
    assert machine.snapshot.skipped_count == 0 and _skip_facts(machine) == ()


def test_fail_abort_stale_backpressure_and_lifecycle_changes_never_create_drop_or_history():
    machine, _ = _channel()
    reserved = machine.producer_reserve()
    machine.producer_abort(reserved.lease)
    submissions = tuple(_submit(machine) for _ in range(3))
    before_backpressure = (machine.publication_history, machine.snapshot.dropped_count)
    assert machine.producer_reserve().lease is None
    assert (machine.publication_history, machine.snapshot.dropped_count) == before_backpressure
    machine.complete_producer(submissions[2].submission, CompletionStatusV1.SUCCEEDED)
    machine.complete_producer(submissions[0].submission, CompletionStatusV1.FAILED, mutation_possible=False)
    machine.complete_producer(submissions[1].submission, CompletionStatusV1.SUCCEEDED)
    assert tuple(item.frame_sequence for item in machine.publication_history) == (submissions[2].submission.frame_sequence,)
    assert _drop_facts(machine) == ()
    before_shutdown = (machine.publication_history, machine.ledger, machine.snapshot.dropped_count)
    machine._set_lifecycle_for_testing(ChannelLifecycleV1.DRAINING)
    assert (machine.publication_history, machine.ledger, machine.snapshot.dropped_count) == before_shutdown


def test_drop_and_skip_sets_recompute_exactly_from_history_and_ledger():
    machine, _ = _channel()
    _publish(machine)
    first = machine.consumer_acquire()
    machine.consumer_release(first.lease)
    for _ in range(3):
        _publish(machine)
    machine.consumer_acquire()

    history = {item.publication_sequence: item for item in machine.publication_history}
    acquires = tuple(f for f in machine.ledger if type(f) is ChannelConsumerAcquireFactV1)
    acquired_sequences = {fact.publication_sequence for fact in acquires}
    expected_drop = {
        sequence for sequence in history
        if sequence < machine.snapshot.publication_watermark and sequence not in acquired_sequences
    }
    expected_skip = set()
    cursor = 0
    acquired_so_far = set()
    for fact in acquires:
        expected_skip.update(
            sequence for sequence in history
            if cursor < sequence < fact.publication_sequence and sequence not in acquired_so_far
        )
        acquired_so_far.add(fact.publication_sequence)
        cursor = fact.publication_sequence
    observed_drop = [fact.publication_sequence for fact in _drop_facts(machine)]
    observed_skip = [fact.publication_sequence for fact in _skip_facts(machine)]
    assert set(observed_drop) == expected_drop and len(observed_drop) == len(expected_drop)
    assert set(observed_skip) == expected_skip and len(observed_skip) == len(expected_skip)
    assert machine.snapshot.dropped_count == len(expected_drop)
    assert machine.snapshot.skipped_count == len(expected_skip)


def test_history_invariants_fail_ch015_and_drop_skip_overflow_fail_ch013():
    for mutation in ("duplicate", "missing", "wrong_identity"):
        corrupt, _ = _channel()
        _publish(corrupt)
        _publish(corrupt)
        if mutation == "duplicate":
            corrupt._publication_history = corrupt.publication_history + (corrupt.publication_history[-1],)
        elif mutation == "missing":
            corrupt._publication_history = corrupt.publication_history[:-1]
        else:
            corrupt._publication_history = (
                replace(
                    corrupt.publication_history[0],
                    frame_sequence=corrupt.publication_history[0].frame_sequence + 100,
                ),
                corrupt.publication_history[1],
            )
        caught = _assert_code("CH015", corrupt.consumer_acquire)
        assert caught.diagnostic.path == "publication_history"

    drop_overflow, _ = _channel()
    _publish(drop_overflow)
    pending = _submit(drop_overflow)
    drop_overflow._snapshot = _forge_snapshot(drop_overflow.snapshot, dropped_count=U64_MAX)
    _assert_code("CH013", lambda: drop_overflow.complete_producer(
        pending.submission, CompletionStatusV1.SUCCEEDED,
    ))

    skip_overflow, _ = _channel()
    _publish(skip_overflow)
    _publish(skip_overflow)
    skip_overflow._snapshot = _forge_snapshot(skip_overflow.snapshot, skipped_count=U64_MAX)
    _assert_code("CH013", skip_overflow.consumer_acquire)
