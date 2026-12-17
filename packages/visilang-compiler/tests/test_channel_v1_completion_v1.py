"""ChannelV1 recording contract Slice 5: successful completion freshness/publication."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from itertools import permutations

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelCompletionDispositionV1,
    ChannelCompletionResultV1,
    ChannelProducerCompletedFactV1,
    ChannelProducerSubmissionV1,
    ChannelPublicationDropReasonV1,
    ChannelPublicationDroppedFactV1,
    ChannelPublicationFactV1,
    ChannelRecordingMachineV1,
    ChannelSubmitValidationErrorV1,
    ChannelSucceededStaleFactV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import (
    ChannelLifecycleV1, ChannelSnapshotV1, SlotStateV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ByteRangeV1, CompletionStatusV1, RecordingResourceArenaV1,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import WriterVersionStampV1
from relativity_kernel_dsl.resource_model_v1 import MemoryDomainV1, U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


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


def test_slice5_wished_success_callback_publishes_only_after_authoritative_backing_completion():
    machine, arena = _channel()
    submitted = _submit(machine)
    before = machine.snapshot

    result = machine.complete_producer(submitted.submission, CompletionStatusV1.SUCCEEDED)

    assert type(result) is ChannelCompletionResultV1
    slot = result.snapshot.slots[submitted.submission.slot_index]
    assert before.slots[submitted.submission.slot_index].state is SlotStateV1.IN_FLIGHT
    assert slot.state is SlotStateV1.CURRENT
    assert slot.frame_sequence == submitted.submission.frame_sequence == 1
    assert slot.completion_sequence == 1 and slot.publication_sequence == 1
    assert result.snapshot.completion_watermark == result.snapshot.publication_watermark == 1
    assert result.snapshot.current_slot_index == submitted.submission.slot_index
    assert machine.latest_successful_frame == 1
    assert arena.poll(submitted.token) is CompletionStatusV1.SUCCEEDED
    assert machine.cleanup_tokens == ()


def test_frame_two_completes_before_one_so_callback_order_never_substitutes_for_frame_freshness():
    machine, arena = _channel()
    first, second = _submit(machine), _submit(machine)

    fresh = machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    stale = machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)

    assert fresh.snapshot.slots[second.submission.slot_index].publication_sequence == 1
    assert stale.snapshot.current_slot_index == second.submission.slot_index
    assert stale.snapshot.slots[second.submission.slot_index].state is SlotStateV1.CURRENT
    recycled = stale.snapshot.slots[first.submission.slot_index]
    assert (recycled.state, recycled.frame_sequence, recycled.completion_sequence,
            recycled.publication_sequence) == (SlotStateV1.FREE, None, None, None)
    assert stale.snapshot.completion_watermark == 2
    assert stale.snapshot.publication_watermark == 1
    assert machine.latest_successful_frame == 2
    assert tuple(fact.kind for fact in stale.facts) == ("PRODUCER_COMPLETED", "SUCCEEDED_STALE")
    assert arena.poll(first.token) is CompletionStatusV1.SUCCEEDED


def test_frame_one_then_two_is_normal_and_unacquired_current_is_atomically_dropped_and_freed():
    machine, _ = _channel()
    first, second = _submit(machine), _submit(machine)
    one = machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    two = machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)

    assert one.snapshot.current_slot_index == first.submission.slot_index
    assert two.snapshot.current_slot_index == second.submission.slot_index
    old = two.snapshot.slots[first.submission.slot_index]
    assert (old.state, old.frame_sequence, old.completion_sequence, old.publication_sequence) == (
        SlotStateV1.FREE, None, None, None,
    )
    assert two.snapshot.dropped_count == 1
    assert tuple(fact.kind for fact in two.facts) == (
        "PRODUCER_COMPLETED", "PUBLICATION_DROPPED", "PUBLICATION",
    )
    drop = two.facts[1]
    assert type(drop) is ChannelPublicationDroppedFactV1
    assert drop.reason is ChannelPublicationDropReasonV1.SUPERSEDED_UNACQUIRED
    assert (drop.frame_sequence, drop.publication_sequence,
            drop.superseding_frame_sequence, drop.superseding_publication_sequence) == (1, 1, 2, 2)


@pytest.mark.parametrize("order", tuple(permutations((0, 1, 2))))
def test_three_inflight_completion_permutations_publish_only_callback_record_high_frames(order):
    machine, _ = _channel()
    submitted = tuple(_submit(machine) for _ in range(3))
    latest = 0
    publications = 0
    for callback_index, item_index in enumerate(order, 1):
        frame = submitted[item_index].submission.frame_sequence
        result = machine.complete_producer(submitted[item_index].submission, CompletionStatusV1.SUCCEEDED)
        if frame > latest:
            latest = frame
            publications += 1
            assert result.facts[0].disposition is ChannelCompletionDispositionV1.PUBLISHED
        else:
            assert result.facts[0].disposition is ChannelCompletionDispositionV1.SUCCEEDED_STALE
        assert result.snapshot.completion_watermark == callback_index
        assert result.snapshot.publication_watermark == publications
        assert machine.latest_successful_frame == latest
    assert machine.snapshot.slots[machine.snapshot.current_slot_index].frame_sequence == 3


def test_acquired_once_unheld_current_frees_without_drop_and_held_current_becomes_held_superseded():
    unheld, _ = _channel()
    first, second = _submit(unheld), _submit(unheld)
    unheld.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    index = first.submission.slot_index
    slots = list(unheld.snapshot.slots)
    slots[index] = replace(slots[index], acquired_once=True)
    unheld._snapshot = replace(unheld.snapshot, slots=tuple(slots))
    replaced = unheld.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    assert replaced.snapshot.slots[index].state is SlotStateV1.FREE
    assert replaced.snapshot.dropped_count == 0
    assert all(type(fact) is not ChannelPublicationDroppedFactV1 for fact in replaced.facts)

    held, _ = _channel()
    first, second = _submit(held), _submit(held)
    held.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    index = first.submission.slot_index
    slots = list(held.snapshot.slots)
    slots[index] = replace(slots[index], state=SlotStateV1.CONSUMER_HELD_CURRENT, acquired_once=True)
    held._snapshot = replace(
        held.snapshot, slots=tuple(slots), active_consumer_slot_index=index, consumer_cursor=1,
    )
    replaced = held.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    assert replaced.snapshot.slots[index].state is SlotStateV1.CONSUMER_HELD_SUPERSEDED
    assert replaced.snapshot.active_consumer_slot_index == index
    assert replaced.snapshot.current_slot_index == second.submission.slot_index
    assert replaced.snapshot.dropped_count == 0


def test_completion_publication_drop_and_stale_facts_are_exact_frozen_slotted_and_ledger_identical():
    expected = {
        ChannelProducerCompletedFactV1: (
            "kind", "disposition", "channel_id", "channel_epoch", "slot_index",
            "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
            "submission_digest", "token_digest", "backing_publication_sequence",
        ),
        ChannelPublicationFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "frame_sequence",
            "completion_sequence", "publication_sequence",
        ),
        ChannelPublicationDroppedFactV1: (
            "kind", "reason", "channel_id", "channel_epoch", "slot_index", "frame_sequence",
            "completion_sequence", "publication_sequence", "superseding_frame_sequence",
            "superseding_publication_sequence",
        ),
        ChannelSucceededStaleFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "frame_sequence",
            "completion_sequence",
        ),
        ChannelCompletionResultV1: ("snapshot", "backing_result", "facts"),
    }
    assert tuple(ChannelCompletionDispositionV1) == (
        ChannelCompletionDispositionV1.PUBLISHED,
        ChannelCompletionDispositionV1.SUCCEEDED_STALE,
        ChannelCompletionDispositionV1.FAILED_CLEAN,
        ChannelCompletionDispositionV1.FAILED_POISONED,
    )
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names

    machine, _ = _channel()
    first, second = _submit(machine), _submit(machine)
    fresh = machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    stale = machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    for value in fresh.facts + stale.facts + (fresh,):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(type(value))[0].name, None)
    assert machine.ledger[-4:] == fresh.facts + stale.facts
    assert all(machine.ledger[-4 + index] is fact for index, fact in enumerate(fresh.facts + stale.facts))


def test_backing_resource_model_writer_version_success_is_required_and_cross_checked():
    machine, arena = _channel()
    submitted = _submit(machine)
    handle = arena.handle_for(submitted.submission.resource_id)
    before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 24))
    result = machine.complete_producer(submitted.submission, CompletionStatusV1.SUCCEEDED)
    sync = result.backing_result.snapshots[0].sync_snapshot
    assert sync.writer_versions == (WriterVersionStampV1(
        0, 24, MemoryDomainV1.GPU,
        f"channel-submit:{submitted.submission.lease_id}", 1, 1,
    ),)
    assert result.facts[0].backing_publication_sequence == 1
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 24)) == before_bytes == b"\x00" * 24


def test_duplicate_copied_foreign_and_stale_submission_callbacks_are_ch008_without_mutation():
    machine, arena = _channel()
    issued = _submit(machine)
    foreign, _ = _channel()
    foreign_issued = _submit(foreign)
    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    for attack in (replace(issued.submission), foreign_issued.submission):
        _assert_code("CH008", lambda attack=attack: machine.complete_producer(attack, CompletionStatusV1.SUCCEEDED))
        assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before
        assert arena.poll(issued.token) is CompletionStatusV1.PENDING

    stale_slots = list(machine.snapshot.slots)
    stale_slots[issued.submission.slot_index] = replace(
        stale_slots[issued.submission.slot_index], state=SlotStateV1.FREE,
        frame_sequence=None, completion_sequence=None, publication_sequence=None,
    )
    original = machine._snapshot
    machine._snapshot = replace(machine.snapshot, slots=tuple(stale_slots))
    _assert_code("CH008", lambda: machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED))
    machine._snapshot = original
    machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED)
    stable = machine.snapshot
    _assert_code("CH008", lambda: machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED))
    assert machine.snapshot is stable


@pytest.mark.parametrize("field_name,new_value", (
    ("submission_digest", "0" * 64),
    ("allocation_generation", 999),
    ("channel_epoch", 999),
    ("frame_sequence", 999),
))
def test_altered_issued_submission_digest_generation_epoch_or_frame_is_ch014_no_mutation(field_name, new_value):
    machine, arena = _channel()
    issued = _submit(machine)
    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    object.__setattr__(issued.submission, field_name, new_value)
    _assert_code("CH014", lambda: machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before
    assert arena.poll(issued.token) is CompletionStatusV1.PENDING


def test_copied_or_altered_exact_token_is_ch014_without_mutation():
    machine, arena = _channel()
    issued = _submit(machine)
    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    object.__setattr__(issued.submission, "completion_token", replace(issued.token))
    _assert_code("CH014", lambda: machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before
    assert arena.poll(issued.token) is CompletionStatusV1.PENDING

def test_completion_and_publication_overflow_preflight_prevents_backing_complete_observation(monkeypatch):
    calls = 0
    original_complete = RecordingResourceArenaV1.complete
    def observed_complete(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_complete(self, *args, **kwargs)
    monkeypatch.setattr(RecordingResourceArenaV1, "complete", observed_complete)

    for changes, path in (
        ({"completion_watermark": U64_MAX}, "completion_watermark"),
        ({"completion_watermark": U64_MAX - 1, "publication_watermark": U64_MAX,
          "producer_frame_watermark": U64_MAX}, "publication_watermark"),
    ):
        machine, arena = _channel()
        issued = _submit(machine)
        machine._snapshot = _forge_snapshot(machine.snapshot, **changes)
        caught = _assert_code("CH013", lambda: machine.complete_producer(
            issued.submission, CompletionStatusV1.SUCCEEDED,
        ))
        assert caught.diagnostic.path == path
        assert calls == 0
        assert arena.poll(issued.token) is CompletionStatusV1.PENDING


def test_current_is_never_overwritten_before_new_backing_success(monkeypatch):
    machine, arena = _channel()
    first, second = _submit(machine), _submit(machine)
    machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    before = machine.snapshot
    original_complete = RecordingResourceArenaV1.complete
    def fail_before_backing(self, token, outcome, possible):
        if token is second.token:
            raise RuntimeError("backing did not complete")
        return original_complete(self, token, outcome, possible)
    monkeypatch.setattr(RecordingResourceArenaV1, "complete", fail_before_backing)
    with pytest.raises(RuntimeError, match="did not complete"):
        machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    assert machine.snapshot is before
    assert machine.snapshot.current_slot_index == first.submission.slot_index
    assert machine.snapshot.slots[second.submission.slot_index].state is SlotStateV1.IN_FLIGHT
    assert arena.poll(second.token) is CompletionStatusV1.PENDING


def test_impossible_backing_result_mismatch_after_success_enters_failed_and_retains_cleanup_evidence(monkeypatch):
    machine, arena = _channel()
    issued = _submit(machine)
    before_ledger = machine.ledger
    original_complete = RecordingResourceArenaV1.complete
    def mismatch(self, token, outcome, possible):
        original_complete(self, token, outcome, possible)
        return object()
    monkeypatch.setattr(RecordingResourceArenaV1, "complete", mismatch)
    _assert_code("CH014", lambda: machine.complete_producer(issued.submission, CompletionStatusV1.SUCCEEDED))
    assert machine.lifecycle is ChannelLifecycleV1.FAILED
    assert machine.snapshot.slots[issued.submission.slot_index].state is SlotStateV1.IN_FLIGHT
    assert machine.cleanup_tokens == (issued.token,)
    assert machine.ledger is before_ledger
    assert arena.poll(issued.token) is CompletionStatusV1.SUCCEEDED
