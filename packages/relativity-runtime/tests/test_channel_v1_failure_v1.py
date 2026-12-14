"""ChannelV1 recording contract Slice 6: failed completion fallback and poison."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelCompletionDispositionV1,
    ChannelCompletionResultV1,
    ChannelProducerFailedFactV1,
    ChannelRecordingMachineV1,
    ChannelSlotPoisonedFactV1,
    ChannelSubmitValidationErrorV1,
    ChannelTerminalFailureEvidenceV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import (
    ChannelLifecycleV1, ChannelSnapshotV1, SlotStateV1,
)
from relativity_kernel_dsl.channel_v1_transitions_v1 import ProducerTransitionCategoryV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ArenaStatusV1, ByteRangeV1, CompletionStatusV1, GpuCompletionResultV1,
    GpuTransitionKindV1, PoisonedIntervalV1, RecordingResourceArenaV1,
)
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _fail(machine, issued, possible=False, known=False):
    return machine.complete_producer(
        issued.submission,
        CompletionStatusV1.FAILED,
        mutation_possible=possible,
        mutation_known=known,
    )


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


def test_failed_clean_without_current_allocates_only_completion_and_recycles_slot():
    machine, arena = _channel()
    issued = _submit(machine)
    before = machine.snapshot

    result = _fail(machine, issued, possible=False, known=False)

    slot = result.snapshot.slots[issued.submission.slot_index]
    assert type(result) is ChannelCompletionResultV1
    assert (slot.state, slot.frame_sequence, slot.completion_sequence, slot.publication_sequence) == (
        SlotStateV1.FREE, None, None, None,
    )
    assert result.snapshot.completion_watermark == before.completion_watermark + 1 == 1
    assert result.snapshot.publication_watermark == 0
    assert result.snapshot.current_slot_index is None
    assert result.snapshot.producer_cursor == before.producer_cursor
    assert result.snapshot.dropped_count == result.snapshot.skipped_count == 0
    assert machine.latest_successful_frame == 0
    assert machine.cleanup_tokens == ()
    assert arena.poll(issued.token) is CompletionStatusV1.FAILED
    backing = arena.snapshot_for(arena.handle_for(issued.submission.resource_id))
    assert backing.status is ArenaStatusV1.IDLE
    assert backing.poisoned_intervals == ()


def test_failed_possible_or_unknown_poison_full_slot_without_publication():
    for possible in (True, None):
        machine, arena = _channel()
        issued = _submit(machine)
        result = _fail(machine, issued, possible=possible, known=False)
        slot = result.snapshot.slots[issued.submission.slot_index]
        assert (slot.state, slot.frame_sequence, slot.completion_sequence, slot.publication_sequence) == (
            SlotStateV1.POISONED, None, None, None,
        )
        assert result.snapshot.completion_watermark == 1
        assert result.snapshot.publication_watermark == 0
        backing = arena.snapshot_for(arena.handle_for(issued.submission.resource_id))
        assert backing.status is ArenaStatusV1.POISONED
        assert backing.poisoned_intervals == (
            PoisonedIntervalV1(0, 24, "GPU_COMPLETION_FAILURE"),
        )


def test_known_mutation_overrides_false_hint_and_emits_exact_rm_bound_poison_evidence():
    machine, arena = _channel()
    issued = _submit(machine)
    result = _fail(machine, issued, possible=False, known=True)

    assert tuple(fact.kind for fact in result.facts) == ("PRODUCER_FAILED", "SLOT_POISONED")
    failed, poisoned = result.facts
    assert type(failed) is ChannelProducerFailedFactV1
    assert failed.disposition is ChannelCompletionDispositionV1.FAILED_POISONED
    assert failed.evidence == ChannelTerminalFailureEvidenceV1(
        "CH009", False, True, CompletionStatusV1.FAILED,
        ArenaStatusV1.POISONED, 0, 24, "GPU_COMPLETION_FAILURE",
    )
    assert type(poisoned) is ChannelSlotPoisonedFactV1
    assert (poisoned.start, poisoned.end, poisoned.reason, poisoned.backing_status) == (
        0, 24, "GPU_COMPLETION_FAILURE", ArenaStatusV1.POISONED,
    )
    backing = arena.snapshot_for(arena.handle_for(issued.submission.resource_id))
    assert poisoned.start == backing.poisoned_intervals[0].start
    assert poisoned.end == backing.poisoned_intervals[0].end
    assert poisoned.reason == backing.poisoned_intervals[0].reason
    assert result.backing_result.status is CompletionStatusV1.FAILED
    assert result.backing_result.fact.kind is GpuTransitionKindV1.COMPLETED_FAILED
    assert result.backing_result.transition_facts == ()
    assert result.backing_result.snapshots[0].sync_snapshot.writer_versions == ()
    assert result.backing_result.snapshots[0].sync_snapshot.publication_sequence == 0


def test_clean_failure_emits_structured_ch009_terminal_result_not_exception():
    machine, _ = _channel()
    issued = _submit(machine)
    result = _fail(machine, issued, possible=False, known=False)
    assert tuple(fact.kind for fact in result.facts) == ("PRODUCER_FAILED",)
    fact = result.facts[0]
    assert type(fact) is ChannelProducerFailedFactV1
    assert fact.disposition is ChannelCompletionDispositionV1.FAILED_CLEAN
    assert fact.evidence == ChannelTerminalFailureEvidenceV1(
        "CH009", False, False, CompletionStatusV1.FAILED,
        ArenaStatusV1.IDLE, None, None, None,
    )
    assert machine.ledger[-1] is fact


def test_failed_newer_and_older_frames_leave_old_current_exactly_visible():
    for fail_newer in (True, False):
        machine, _ = _channel()
        first, second = _submit(machine), _submit(machine)
        if fail_newer:
            machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
            before = machine.snapshot
            failed = _fail(machine, second, possible=True)
            current_submission = first.submission
        else:
            machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
            before = machine.snapshot
            failed = _fail(machine, first, possible=True)
            current_submission = second.submission
        assert failed.snapshot.current_slot_index == current_submission.slot_index
        assert failed.snapshot.slots[current_submission.slot_index] is before.slots[current_submission.slot_index]
        assert failed.snapshot.publication_watermark == before.publication_watermark
        assert failed.snapshot.dropped_count == before.dropped_count
        assert failed.snapshot.skipped_count == before.skipped_count
        assert machine.latest_successful_frame == current_submission.frame_sequence
        assert all(fact.kind not in {"PUBLICATION", "PUBLICATION_DROPPED"} for fact in failed.facts)


def test_protected_current_bytes_and_hash_are_unchanged_by_different_slot_failure():
    machine, arena = _channel()
    current, failing = _submit(machine), _submit(machine)
    machine.complete_producer(current.submission, CompletionStatusV1.SUCCEEDED)
    handle = arena.handle_for(current.submission.resource_id)
    before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 24))
    before_hash = hashlib.sha256(before_bytes).hexdigest()
    before_slot = machine.snapshot.slots[current.submission.slot_index]

    _fail(machine, failing, possible=True)

    after_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 24))
    assert after_bytes == before_bytes
    assert hashlib.sha256(after_bytes).hexdigest() == before_hash
    assert machine.snapshot.slots[current.submission.slot_index] is before_slot


def test_multiple_poisoned_slots_degrade_capacity_and_current_plus_poison_exhausts_it():
    machine, _ = _channel()
    first, second = _submit(machine), _submit(machine)
    _fail(machine, first, possible=True)
    _fail(machine, second, possible=False, known=True)
    remaining = _submit(machine)
    machine.complete_producer(remaining.submission, CompletionStatusV1.SUCCEEDED)

    before = machine.snapshot
    blocked = machine.producer_reserve()
    assert blocked.category is ProducerTransitionCategoryV1.NOT_READY
    assert blocked.lease is None
    assert machine.snapshot is before
    assert tuple(slot.state for slot in machine.snapshot.slots).count(SlotStateV1.POISONED) == 2
    assert machine.snapshot.slots[machine.snapshot.current_slot_index].state is SlotStateV1.CURRENT


def test_reserve_scans_past_poison_and_later_success_after_failure_publishes_normally():
    machine, _ = _channel()
    poisoned = _submit(machine)
    _fail(machine, poisoned, possible=True)
    next_lease = _reserve(machine)
    assert next_lease.slot_index != poisoned.submission.slot_index
    succeeded = machine.producer_submit(next_lease, ())
    result = machine.complete_producer(succeeded.submission, CompletionStatusV1.SUCCEEDED)
    assert result.snapshot.current_slot_index == succeeded.submission.slot_index
    assert result.snapshot.publication_watermark == 1
    assert result.snapshot.completion_watermark == 2
    assert machine.latest_successful_frame == succeeded.submission.frame_sequence
    assert machine.snapshot.slots[poisoned.submission.slot_index].state is SlotStateV1.POISONED


def test_failure_callback_order_allocates_completion_order_only():
    machine, _ = _channel()
    issued = tuple(_submit(machine) for _ in range(3))
    results = (
        _fail(machine, issued[2], possible=False),
        _fail(machine, issued[0], possible=True),
        _fail(machine, issued[1], possible=False),
    )
    assert tuple(result.facts[0].completion_sequence for result in results) == (1, 2, 3)
    assert machine.snapshot.completion_watermark == 3
    assert machine.snapshot.publication_watermark == 0
    assert machine.latest_successful_frame == 0


def test_duplicate_copied_and_stale_failed_callbacks_are_ch008_without_mutation():
    machine, _ = _channel()
    issued = _submit(machine)
    before = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    copied = replace(issued.submission)
    _assert_code("CH008", lambda: _fail(machine, type("I", (), {"submission": copied})()))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == before

    _fail(machine, issued, possible=False)
    stable = (machine.snapshot, machine.ledger, machine.cleanup_tokens)
    _assert_code("CH008", lambda: _fail(machine, issued, possible=False))
    assert (machine.snapshot, machine.ledger, machine.cleanup_tokens) == stable


def test_failed_completion_overflow_preflight_prevents_backing_observation(monkeypatch):
    calls = 0
    original = RecordingResourceArenaV1.complete
    def observed(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original(self, *args, **kwargs)
    monkeypatch.setattr(RecordingResourceArenaV1, "complete", observed)
    machine, arena = _channel()
    issued = _submit(machine)
    machine._snapshot = _forge_snapshot(machine.snapshot, completion_watermark=U64_MAX)
    caught = _assert_code("CH013", lambda: _fail(machine, issued, possible=True))
    assert caught.diagnostic.path == "completion_watermark"
    assert calls == 0
    assert arena.poll(issued.token) is CompletionStatusV1.PENDING


def test_expected_failed_completion_has_no_tentative_writer_version_or_channel_publication():
    machine, arena = _channel()
    issued = _submit(machine)
    before_sync = arena.snapshot_for(arena.handle_for(issued.submission.resource_id)).sync_snapshot
    result = _fail(machine, issued, possible=True)
    after_sync = result.backing_result.snapshots[0].sync_snapshot
    assert after_sync is before_sync
    assert after_sync.writer_versions == ()
    assert after_sync.publication_sequence == 0
    assert result.snapshot.publication_watermark == 0
    assert result.snapshot.current_slot_index is None
    assert result.snapshot.dropped_count == result.snapshot.skipped_count == 0


def test_impossible_failed_backing_result_mismatch_enters_failed_and_retains_cleanup(monkeypatch):
    machine, arena = _channel()
    issued = _submit(machine)
    original = RecordingResourceArenaV1.complete
    def mismatch(self, token, outcome, possible):
        original(self, token, outcome, possible)
        return object()
    monkeypatch.setattr(RecordingResourceArenaV1, "complete", mismatch)

    caught = _assert_code("CH014", lambda: _fail(machine, issued, possible=True))
    assert caught.diagnostic.path == "backing_result"
    assert machine.lifecycle is ChannelLifecycleV1.FAILED
    assert machine.cleanup_tokens == (issued.token,)
    assert machine.snapshot.slots[issued.submission.slot_index].state is SlotStateV1.IN_FLIGHT
    assert arena.poll(issued.token) is CompletionStatusV1.FAILED


def test_failure_records_are_exact_frozen_slotted_and_poison_has_no_repair_api():
    expected = {
        ChannelTerminalFailureEvidenceV1: (
            "diagnostic_code", "mutation_possible", "mutation_known", "backing_status",
            "allocation_status", "poison_start", "poison_end", "poison_reason",
        ),
        ChannelProducerFailedFactV1: (
            "kind", "disposition", "channel_id", "channel_epoch", "slot_index",
            "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
            "submission_digest", "token_digest", "evidence",
        ),
        ChannelSlotPoisonedFactV1: (
            "kind", "channel_id", "channel_epoch", "slot_index", "allocation_generation",
            "slot_epoch", "frame_sequence", "completion_sequence", "start", "end",
            "reason", "backing_status",
        ),
    }
    assert tuple(ChannelCompletionDispositionV1) == (
        ChannelCompletionDispositionV1.PUBLISHED,
        ChannelCompletionDispositionV1.SUCCEEDED_STALE,
        ChannelCompletionDispositionV1.FAILED_CLEAN,
        ChannelCompletionDispositionV1.FAILED_POISONED,
    )
    machine, _ = _channel()
    result = _fail(machine, _submit(machine), possible=True)
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    for value in result.facts + (result.facts[0].evidence,):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(type(value))[0].name, None)
    assert not hasattr(machine, "repair_poison")
    assert not hasattr(machine, "reuse_poisoned")
