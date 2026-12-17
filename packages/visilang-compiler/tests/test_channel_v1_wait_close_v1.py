"""ChannelV1 recording contract Slice 11: injected waits and close lifecycle."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib

import pytest

from relativity_kernel_dsl.channel_v1_recording_v1 import (
    CHANNEL_WAIT_CLOSE_DIAGNOSTIC_CODES_V1,
    ChannelCloseCategoryV1,
    ChannelCloseResultV1,
    ChannelLifecycleFactV1,
    ChannelRecordingMachineV1,
    ChannelShutdownDroppedFactV1,
    ChannelSubmitValidationErrorV1,
    ChannelWaitOutcomeV1,
    ChannelWaitPredicateV1,
    ChannelWaitResolvedFactV1,
    ChannelWaitResolutionV1,
    CloseWaitTicketV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import (
    ChannelLifecycleV1,
    SlotStateV1,
    validate_channel_snapshot_payload_v1,
)
from relativity_kernel_dsl.channel_v1_transitions_v1 import ProducerTransitionValidationErrorV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import CompletionStatusV1
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve
from test_channel_v1_zero_size_v1 import _zero_channel


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _publish(machine: ChannelRecordingMachineV1):
    submitted = _submit(machine)
    if submitted.submission is not None:
        machine.complete_producer(submitted.submission, CompletionStatusV1.SUCCEEDED)
    return submitted


def _assert_code(code: str, call):
    with pytest.raises((ChannelSubmitValidationErrorV1, ProducerTransitionValidationErrorV1)) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _identity(machine):
    return (
        machine.snapshot, machine.ledger, machine.submissions, machine.cleanup_tokens,
        machine.publication_history, machine.active_lease, machine.active_consumer_lease,
    )


def _semantic_identity(machine):
    return (
        machine.snapshot, machine.submissions, machine.cleanup_tokens,
        machine.publication_history, machine.active_lease, machine.active_consumer_lease,
    )


def _revision(snapshot):
    payload = tuple(getattr(snapshot, field.name) for field in fields(type(snapshot)))
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _ticket_digest(ticket):
    signature = tuple(getattr(ticket, field.name) for field in fields(type(ticket)))
    return hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()


def test_slice11_records_are_exact_frozen_slotted_and_duration_is_unavailable():
    assert CHANNEL_WAIT_CLOSE_DIAGNOSTIC_CODES_V1 == ("CH004", "CH012", "CH013", "CH016")
    assert tuple(item.value for item in ChannelWaitPredicateV1) == (
        "FREE_SLOT", "NEW_PUBLICATION", "DRAINED",
    )
    assert tuple(item.value for item in ChannelWaitOutcomeV1) == (
        "READY", "NOT_READY", "TIMED_OUT",
    )
    assert tuple(field.name for field in fields(ChannelWaitResolvedFactV1)) == (
        "kind", "channel_id", "channel_epoch", "ticket_type", "ticket_id",
        "ticket_digest", "predicate", "observed_state_revision", "result",
        "duration_ns", "duration_unavailable_reason",
    )
    assert tuple(field.name for field in fields(ChannelWaitResolutionV1)) == (
        "outcome", "predicate", "duration_ns", "duration_unavailable_reason", "facts",
    )
    machine, _ = _channel()
    for _ in range(3):
        _submit(machine)
    ticket = machine.producer_reserve().wait_ticket
    before_snapshot = machine.snapshot
    before_ledger = machine.ledger
    resolved = machine.resolve_wait(ticket, ChannelWaitOutcomeV1.TIMED_OUT)
    assert type(resolved) is ChannelWaitResolutionV1
    assert resolved.outcome is ChannelWaitOutcomeV1.TIMED_OUT
    assert resolved.predicate is ChannelWaitPredicateV1.FREE_SLOT
    assert resolved.duration_ns is None
    assert resolved.duration_unavailable_reason == "INJECTED_OUTCOME_NO_CLOCK"
    expected = ChannelWaitResolvedFactV1(
        "WAIT_RESOLVED", machine.snapshot.descriptor_sha256, machine.snapshot.channel_epoch,
        type(ticket).__name__, ticket.attempt_id, _ticket_digest(ticket),
        ChannelWaitPredicateV1.FREE_SLOT, _revision(before_snapshot),
        ChannelWaitOutcomeV1.TIMED_OUT, None, "INJECTED_OUTCOME_NO_CLOCK",
    )
    assert resolved.facts == (expected,)
    assert machine.snapshot is before_snapshot
    assert machine.ledger == before_ledger + (expected,)
    assert machine.ledger[-1] is resolved.facts[0]
    assert not hasattr(resolved, "__dict__")
    with pytest.raises(FrozenInstanceError):
        resolved.duration_ns = 0  # type: ignore[misc]


def test_injected_wait_outcomes_are_one_use_and_have_no_machine_effect():
    for outcome in (ChannelWaitOutcomeV1.NOT_READY, ChannelWaitOutcomeV1.TIMED_OUT):
        machine, _ = _channel()
        for _ in range(3):
            _submit(machine)
        ticket = machine.producer_reserve().wait_ticket
        before = _semantic_identity(machine)
        before_ledger = machine.ledger
        result = machine.resolve_wait(ticket, outcome)
        assert result.outcome is outcome and result.predicate is ChannelWaitPredicateV1.FREE_SLOT
        assert result.facts[0].result is outcome
        assert _semantic_identity(machine) == before
        assert machine.ledger == before_ledger + result.facts
        after = _identity(machine)
        _assert_code("CH012", lambda: machine.resolve_wait(ticket, outcome))
        assert _identity(machine) == after


def test_ready_rechecks_predicate_and_not_ready_may_be_spurious():
    machine, _ = _channel()
    pending = [_submit(machine) for _ in range(3)]
    ticket = machine.producer_reserve().wait_ticket
    before = _identity(machine)
    _assert_code("CH016", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.READY))
    assert _identity(machine) == before
    machine.complete_producer(pending[0].submission, CompletionStatusV1.FAILED, mutation_possible=False)
    changed = _semantic_identity(machine)
    before_ledger = machine.ledger
    resolved = machine.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY)
    assert resolved.outcome is ChannelWaitOutcomeV1.NOT_READY
    assert _semantic_identity(machine) == changed
    assert machine.ledger == before_ledger + resolved.facts


def test_consumer_new_publication_wait_rechecks_without_acquiring_or_advancing_cursor():
    machine, _ = _channel()
    ticket = machine.consumer_acquire().wait_ticket
    before = _identity(machine)
    _assert_code("CH016", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.READY))
    assert _identity(machine) == before
    _publish(machine)
    published = _semantic_identity(machine)
    before_ledger = machine.ledger
    resolved = machine.resolve_wait(ticket, ChannelWaitOutcomeV1.READY)
    assert resolved.predicate is ChannelWaitPredicateV1.NEW_PUBLICATION
    assert _semantic_identity(machine) == published
    assert machine.ledger == before_ledger + resolved.facts
    assert machine.snapshot.consumer_cursor == 0 and machine.active_consumer_lease is None


def test_copied_foreign_stale_wrong_predicate_revision_and_hostile_tickets_are_ch012_atomic():
    first, _ = _channel()
    second, _ = _channel()
    for machine in (first, second):
        for _ in range(3):
            _submit(machine)
    ticket = first.producer_reserve().wait_ticket
    foreign = second.producer_reserve().wait_ticket
    stable = _identity(first)
    for hostile in (replace(ticket), foreign, True, object()):
        _assert_code("CH012", lambda hostile=hostile: first.resolve_wait(hostile, ChannelWaitOutcomeV1.NOT_READY))
        assert _identity(first) == stable
    original = ticket.predicate
    object.__setattr__(ticket, "predicate", object())
    _assert_code("CH012", lambda: first.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY))
    object.__setattr__(ticket, "predicate", original)
    assert _identity(first) == stable

    # A newer machine issue makes the older equal-purpose capability stale.
    second_ticket = first.producer_reserve().wait_ticket
    revised = _identity(first)
    _assert_code("CH012", lambda: first.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY))
    assert _identity(first) == revised
    before = _semantic_identity(first)
    before_ledger = first.ledger
    resolved = first.resolve_wait(second_ticket, ChannelWaitOutcomeV1.NOT_READY)
    assert resolved.outcome is ChannelWaitOutcomeV1.NOT_READY
    assert _semantic_identity(first) == before
    assert first.ledger == before_ledger + resolved.facts


def test_hostile_outcome_and_counter_overflow_fail_before_mutation():
    machine, _ = _channel()
    for _ in range(3):
        _submit(machine)
    ticket = machine.producer_reserve().wait_ticket
    stable = _identity(machine)
    _assert_code("CH016", lambda: machine.resolve_wait(ticket, True))
    assert _identity(machine) == stable
    object.__setattr__(machine._snapshot, "publication_watermark", U64_MAX + 1)
    _assert_code("CH013", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY))


def test_begin_close_is_one_way_fact_and_rejects_reserve_and_submit_but_allows_abort():
    machine, _ = _channel()
    lease = _reserve(machine)
    result = machine.begin_close()
    assert result.snapshot.lifecycle is ChannelLifecycleV1.DRAINING
    assert validate_channel_snapshot_payload_v1(result.snapshot) is result.snapshot
    assert result.facts == (ChannelLifecycleFactV1(
        "BEGIN_CLOSE", machine.snapshot.descriptor_sha256, machine.snapshot.channel_epoch,
        ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING,
    ),)
    before = _identity(machine)
    _assert_code("CH004", machine.begin_close)
    _assert_code("CH004", machine.producer_reserve)
    _assert_code("CH004", lambda: machine.producer_submit(lease, ()))
    assert _identity(machine) == before
    machine.producer_abort(lease)
    assert machine.snapshot.lifecycle is ChannelLifecycleV1.DRAINING


def test_finish_close_is_nonblocking_for_reserved_inflight_and_held_then_succeeds_after_drain():
    reserved, _ = _channel()
    lease = _reserve(reserved)
    reserved.begin_close()
    blocked = reserved.try_finish_close()
    assert blocked.category is ChannelCloseCategoryV1.NOT_READY
    assert blocked.wait_ticket.predicate is ChannelWaitPredicateV1.DRAINED
    reserved.producer_abort(lease)
    assert reserved.try_finish_close().category is ChannelCloseCategoryV1.CLOSED

    inflight, _ = _channel()
    submitted = _submit(inflight)
    inflight.begin_close()
    assert inflight.try_finish_close().category is ChannelCloseCategoryV1.NOT_READY
    inflight.complete_producer(submitted.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    assert inflight.try_finish_close().category is ChannelCloseCategoryV1.CLOSED

    held, _ = _channel()
    _publish(held)
    acquired = held.consumer_acquire()
    held.begin_close()
    assert held.try_finish_close(discard_unacquired=True).category is ChannelCloseCategoryV1.NOT_READY
    assert held.snapshot.slots[acquired.lease.slot_index].state is SlotStateV1.CONSUMER_HELD_CURRENT
    held.consumer_release(acquired.lease)
    assert held.try_finish_close().category is ChannelCloseCategoryV1.CLOSED

    held_superseded, _ = _channel()
    _publish(held_superseded)
    old = held_superseded.consumer_acquire()
    _publish(held_superseded)
    assert held_superseded.snapshot.slots[old.lease.slot_index].state is SlotStateV1.CONSUMER_HELD_SUPERSEDED
    held_superseded.begin_close()
    assert held_superseded.try_finish_close(discard_unacquired=True).category is ChannelCloseCategoryV1.NOT_READY
    held_superseded.consumer_release(old.lease)
    assert held_superseded.try_finish_close(discard_unacquired=True).category is ChannelCloseCategoryV1.CLOSED


def test_unacquired_current_requires_discard_and_emits_only_shutdown_drop():
    machine, arena = _channel()
    _publish(machine)
    machine.begin_close()
    before_arena = (dict(arena._allocations), dict(arena._tokens), arena.staging_ids_for_testing())
    blocked = machine.try_finish_close()
    assert blocked.category is ChannelCloseCategoryV1.NOT_READY
    assert type(blocked.wait_ticket) is CloseWaitTicketV1
    closed = machine.try_finish_close(discard_unacquired=True)
    assert closed.category is ChannelCloseCategoryV1.CLOSED
    drops = tuple(f for f in closed.facts if type(f) is ChannelShutdownDroppedFactV1)
    assert len(drops) == 1 and drops[0].reason == "SHUTDOWN_DROPPED"
    assert machine.snapshot.dropped_count == 0
    assert all(slot.state is SlotStateV1.RETIRED for slot in machine.snapshot.slots)
    assert (dict(arena._allocations), dict(arena._tokens), arena.staging_ids_for_testing()) == before_arena


def test_acquired_once_current_retires_without_shutdown_drop_and_poison_retires():
    acquired_once, _ = _channel()
    _publish(acquired_once)
    acquired = acquired_once.consumer_acquire()
    acquired_once.consumer_release(acquired.lease)
    acquired_once.begin_close()
    closed = acquired_once.try_finish_close()
    assert closed.category is ChannelCloseCategoryV1.CLOSED
    assert not any(type(f) is ChannelShutdownDroppedFactV1 for f in closed.facts)

    poisoned, _ = _channel()
    submitted = _submit(poisoned)
    poisoned.complete_producer(submitted.submission, CompletionStatusV1.FAILED, mutation_possible=True)
    assert any(slot.state is SlotStateV1.POISONED for slot in poisoned.snapshot.slots)
    poisoned.begin_close()
    assert poisoned.try_finish_close().category is ChannelCloseCategoryV1.CLOSED


def test_close_wait_ticket_revision_digest_copy_reuse_and_ready_recheck_are_exact():
    machine, _ = _channel()
    submitted = _submit(machine)
    machine.begin_close()
    ticket = machine.try_finish_close().wait_ticket
    stable = _identity(machine)
    _assert_code("CH012", lambda: machine.resolve_wait(replace(ticket), ChannelWaitOutcomeV1.NOT_READY))
    original = ticket.observed_state_revision
    object.__setattr__(ticket, "observed_state_revision", "0" * 64)
    _assert_code("CH012", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY))
    object.__setattr__(ticket, "observed_state_revision", original)
    _assert_code("CH016", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.READY))
    assert _identity(machine) == stable
    machine.complete_producer(submitted.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    before = _semantic_identity(machine)
    before_ledger = machine.ledger
    resolved = machine.resolve_wait(ticket, ChannelWaitOutcomeV1.READY)
    assert resolved.predicate is ChannelWaitPredicateV1.DRAINED
    assert _semantic_identity(machine) == before
    assert machine.ledger == before_ledger + resolved.facts
    stable = _identity(machine)
    _assert_code("CH012", lambda: machine.resolve_wait(ticket, ChannelWaitOutcomeV1.NOT_READY))
    assert _identity(machine) == stable


def test_finish_close_counter_overflow_preflight_is_atomic():
    machine, _ = _channel()
    machine.begin_close()
    object.__setattr__(machine._snapshot, "consumer_cursor", U64_MAX + 1)
    before = _identity(machine)
    _assert_code("CH013", machine.try_finish_close)
    assert _identity(machine) == before


def test_draining_completions_may_publish_newer_and_replace_current_before_close():
    machine, _ = _channel()
    first = _submit(machine)
    second = _submit(machine)
    machine.complete_producer(first.submission, CompletionStatusV1.SUCCEEDED)
    machine.begin_close()
    machine.complete_producer(second.submission, CompletionStatusV1.SUCCEEDED)
    assert machine.snapshot.lifecycle is ChannelLifecycleV1.DRAINING
    assert machine.snapshot.slots[machine.snapshot.current_slot_index].frame_sequence == 2
    assert machine.try_finish_close(discard_unacquired=True).category is ChannelCloseCategoryV1.CLOSED


def test_zero_channel_closes_identically_without_runtime_observation():
    machine, arena, counter = _zero_channel()
    _publish(machine)
    machine.begin_close()
    closed = machine.try_finish_close(discard_unacquired=True)
    assert closed.category is ChannelCloseCategoryV1.CLOSED
    assert counter.calls == 0
    assert arena.runtime_operation_count_for_testing() == 0


def test_closed_machine_rejects_all_normal_operations_and_forced_failed_close_is_unsupported():
    machine, _ = _channel()
    machine.begin_close()
    machine.try_finish_close()
    stable = _identity(machine)
    for call in (
        machine.producer_reserve, machine.consumer_acquire,
        lambda: machine.poll_latest(0), machine.begin_close, machine.try_finish_close,
    ):
        _assert_code("CH004", call)
        assert _identity(machine) == stable
    assert not hasattr(machine, "force_close")

    failed, _ = _channel()
    failed._set_lifecycle_for_testing(ChannelLifecycleV1.FAILED)
    _assert_code("CH004", failed.begin_close)
    _assert_code("CH004", failed.try_finish_close)
