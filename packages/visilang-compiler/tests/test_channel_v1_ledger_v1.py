"""ChannelV1 recording contract Slice 12: immutable replay ledger and telemetry."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import json

import pytest

from relativity_kernel_dsl.channel_v1_ledger_v1 import (
    CHANNEL_LEDGER_DIAGNOSTIC_CODES_V1,
    ChannelLedgerValidationErrorV1,
    ChannelTelemetryLedgerV1,
    SCHEMA_CHANNEL_TELEMETRY_V1,
    aggregate_channel_telemetry_v1,
    build_channel_telemetry_evidence_v1,
    build_channel_telemetry_ledger_v1,
    dump_channel_telemetry_v1,
    empty_channel_telemetry_v1,
    replay_channel_telemetry_ledger_v1,
    validate_channel_telemetry_ledger_v1,
)
from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelRecordingMachineV1,
    ChannelWaitOutcomeV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import ChannelLifecycleV1, SlotStateV1
from relativity_kernel_dsl.resource_model_recording_arena_v1 import CompletionStatusV1
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_submit_v1 import _channel, _reserve
from test_channel_v1_zero_size_v1 import _zero_channel


def _assert_ch018(call):
    with pytest.raises(ChannelLedgerValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == "CH018"


def _submit(machine: ChannelRecordingMachineV1):
    return machine.producer_submit(_reserve(machine), ())


def _publish(machine: ChannelRecordingMachineV1):
    submitted = _submit(machine)
    if submitted.submission is not None:
        machine.complete_producer(submitted.submission, CompletionStatusV1.SUCCEEDED)
    return submitted


def _ledger(machine: ChannelRecordingMachineV1) -> ChannelTelemetryLedgerV1:
    return build_channel_telemetry_ledger_v1(machine)


def test_slice12_records_are_frozen_slotted_closed_and_replay_exact_machine_state():
    assert CHANNEL_LEDGER_DIAGNOSTIC_CODES_V1 == ("CH018",)
    machine, _ = _channel()
    aborted = machine.producer_reserve()
    machine.producer_abort(aborted.lease)
    published = _publish(machine)
    acquired = machine.consumer_acquire()
    machine.consumer_release(acquired.lease)
    ledger = _ledger(machine)
    assert type(ledger) is ChannelTelemetryLedgerV1
    assert tuple(f.fact_id for f in ledger.facts) == tuple(range(1, len(ledger.facts) + 1))
    assert replay_channel_telemetry_ledger_v1(ledger) == machine.snapshot
    assert validate_channel_telemetry_ledger_v1(ledger) is ledger
    assert ledger.final_snapshot == machine.snapshot
    assert ledger.publication_history == machine.publication_history
    assert ledger.current_publication == machine.publication_history[-1]
    assert ledger.producer_cursor == machine.snapshot.producer_cursor
    assert ledger.consumer_cursor == machine.snapshot.consumer_cursor
    submit = next(f for f in ledger.facts if f.kind == "SUBMIT")
    assert dict(submit.references)["operation_id"] == published.token.operation_id
    assert dict(submit.references)["token_digest"] == published.token.digest
    with pytest.raises(FrozenInstanceError):
        ledger.consumer_cursor = 0  # type: ignore[misc]
    assert not hasattr(ledger, "__dict__")


def test_hand_computed_nonzero_drop_skip_overlap_totals_and_peaks_are_fact_derived():
    machine, _ = _channel()
    _publish(machine)                       # publication 1
    first = machine.consumer_acquire()
    machine.consumer_release(first.lease)
    _publish(machine)                       # publication 2, acquired-once old is not dropped
    _publish(machine)                       # publication 3, drop publication 2
    latest = machine.consumer_acquire()     # skip publication 2
    machine.consumer_release(latest.lease)
    telemetry = aggregate_channel_telemetry_v1(_ledger(machine))
    assert telemetry.schema == SCHEMA_CHANNEL_TELEMETRY_V1
    assert (telemetry.frames_reserved, telemetry.frames_aborted) == (3, 0)
    assert (telemetry.submissions, telemetry.completions) == (3, 3)
    assert (telemetry.publications, telemetry.deliveries) == (3, 2)
    assert (telemetry.drops_supersession, telemetry.drops_shutdown, telemetry.skips) == (1, 0, 1)
    assert telemetry.peak_occupied_slots == 2
    assert telemetry.peak_inflight_slots == 1
    assert telemetry.peak_held_slots == 1
    assert telemetry.final_slot_states == tuple(slot.state.value for slot in machine.snapshot.slots)
    assert telemetry.final_counter_watermarks == (3, 3, 3, 3, 1, 1)


def test_zero_noop_is_semantic_only_and_close_retirement_is_replayed():
    machine, arena, counter = _zero_channel()
    _publish(machine)
    acquired = machine.consumer_acquire()
    machine.consumer_release(acquired.lease)
    machine.begin_close()
    machine.try_finish_close()
    telemetry = aggregate_channel_telemetry_v1(_ledger(machine))
    assert telemetry.semantic_zero_noops == 1
    assert telemetry.semantic_submissions == 1
    assert telemetry.semantic_completions == 1
    assert telemetry.runtime_operations == 0
    assert telemetry.runtime_copy_legs == 0
    assert telemetry.runtime_handoffs == 0
    assert telemetry.lifecycle_transitions == 2
    assert telemetry.retired_slots == 3
    assert replay_channel_telemetry_ledger_v1(_ledger(machine)).lifecycle is ChannelLifecycleV1.CLOSED
    assert all(state == SlotStateV1.RETIRED.value for state in telemetry.final_slot_states)
    assert counter.calls == 0 and arena.runtime_operation_count_for_testing() == 0


def test_failure_clean_poison_stale_and_shutdown_drop_are_independent_exact_totals():
    machine, _ = _channel()
    clean = _submit(machine)
    machine.complete_producer(clean.submission, CompletionStatusV1.FAILED, mutation_possible=False)
    poisoned = _submit(machine)
    machine.complete_producer(poisoned.submission, CompletionStatusV1.FAILED, mutation_possible=True)
    _publish(machine)
    machine.begin_close()
    machine.try_finish_close(discard_unacquired=True)
    telemetry = aggregate_channel_telemetry_v1(_ledger(machine))
    assert (telemetry.frames_failed_clean, telemetry.frames_failed_poisoned) == (1, 1)
    assert telemetry.poison_events == 1
    assert telemetry.drops_shutdown == 1
    assert telemetry.retired_slots == 3


def test_complete_ledger_rejects_drop_duplicate_reorder_gap_foreign_forge_and_final_mismatch():
    machine, _ = _channel()
    _publish(machine)
    valid = _ledger(machine)
    facts = valid.facts
    variants = (
        replace(valid, facts=facts[1:]),
        replace(valid, facts=facts + (facts[-1],)),
        replace(valid, facts=(facts[1], facts[0]) + facts[2:]),
        replace(valid, facts=(replace(facts[0], fact_id=2),) + facts[1:]),
        replace(valid, facts=(replace(facts[0], channel_id="foreign"),) + facts[1:]),
        replace(valid, facts=(replace(facts[0], kind="FORGED"),) + facts[1:]),
        replace(valid, final_snapshot=replace(valid.final_snapshot, producer_cursor=(valid.producer_cursor + 1) % 3)),
    )
    for value in variants:
        _assert_ch018(lambda value=value: validate_channel_telemetry_ledger_v1(value))


def test_bool_subclass_mutable_hostile_and_overflow_fail_closed_ch018():
    class IntSubclass(int):
        pass
    class TupleSubclass(tuple):
        pass
    class Throwing:
        def __getattribute__(self, name):
            raise RuntimeError("hostile")
    machine, _ = _channel()
    _publish(machine)
    valid = _ledger(machine)
    cases = (
        replace(valid, channel_epoch=True),
        replace(valid, facts=TupleSubclass(valid.facts)),
        replace(valid, facts=(replace(valid.facts[0], fact_id=IntSubclass(1)),) + valid.facts[1:]),
        replace(valid, consumer_cursor=U64_MAX + 1),
        Throwing(),
    )
    for value in cases:
        _assert_ch018(lambda value=value: validate_channel_telemetry_ledger_v1(value))


def test_wait_and_not_ready_counts_come_only_from_retained_machine_facts():
    machine, _ = _channel()
    # Consumer NOT_READY issues a machine wait ticket but appends no machine fact.
    assert machine.consumer_acquire().wait_ticket is not None
    for _ in range(3):
        _submit(machine)
    ticket = machine.producer_reserve().wait_ticket
    machine.resolve_wait(ticket, ChannelWaitOutcomeV1.TIMED_OUT)
    telemetry = aggregate_channel_telemetry_v1(_ledger(machine))
    assert telemetry.reserve_not_ready == 1
    assert telemetry.acquire_not_ready == 1
    assert telemetry.waits_timed_out == 1
    assert telemetry.timing_duration_ns is None
    assert telemetry.timing_unavailable_reason == "INJECTED_OUTCOME_NO_CLOCK"


@pytest.mark.parametrize(
    ("outcome", "expected"),
    (
        (ChannelWaitOutcomeV1.READY, (1, 0, 0)),
        (ChannelWaitOutcomeV1.NOT_READY, (0, 1, 0)),
        (ChannelWaitOutcomeV1.TIMED_OUT, (0, 0, 1)),
    ),
)
def test_every_accepted_wait_outcome_is_fact_derived_without_semantic_transition(outcome, expected):
    machine, _ = _channel()
    pending = [_submit(machine) for _ in range(3)]
    ticket = machine.producer_reserve().wait_ticket
    if outcome is ChannelWaitOutcomeV1.READY:
        machine.complete_producer(
            pending[0].submission, CompletionStatusV1.FAILED, mutation_possible=False,
        )
    before_snapshot = machine.snapshot
    before_ledger = machine.ledger
    resolved = machine.resolve_wait(ticket, outcome)
    assert machine.snapshot is before_snapshot
    assert machine.ledger == before_ledger + resolved.facts
    assert resolved.facts[0].kind == "WAIT_RESOLVED"
    telemetry = aggregate_channel_telemetry_v1(_ledger(machine))
    assert (telemetry.waits_ready, telemetry.waits_not_ready, telemetry.waits_timed_out) == expected


def test_enabled_false_is_exact_empty_without_observing_ledger():
    class Throwing:
        def __getattribute__(self, name):
            raise AssertionError("disabled telemetry observed ledger")
    expected = empty_channel_telemetry_v1()
    assert aggregate_channel_telemetry_v1(Throwing(), enabled=False) is expected  # type: ignore[arg-type]
    assert expected.enabled is False
    assert expected.channel_id is None
    assert expected.final_slot_states == ()
    assert expected.timing_duration_ns is None
    assert expected.timing_unavailable_reason is None
    _assert_ch018(lambda: aggregate_channel_telemetry_v1(_ledger(_channel()[0]), enabled=1))  # type: ignore[arg-type]


def test_serializer_validates_before_dump_and_json_hash_seed_concurrency_are_deterministic():
    machine, _ = _channel()
    _publish(machine)
    ledger = _ledger(machine)
    telemetry = aggregate_channel_telemetry_v1(ledger)
    encoded = dump_channel_telemetry_v1(telemetry)
    assert encoded == json.dumps(json.loads(encoded), ensure_ascii=True, allow_nan=False,
                                 sort_keys=True, separators=(",", ":")) + "\n"
    with ThreadPoolExecutor(max_workers=16) as pool:
        reduced = tuple(pool.map(lambda _: aggregate_channel_telemetry_v1(ledger), range(128)))
        dumped = tuple(pool.map(lambda _: dump_channel_telemetry_v1(telemetry), range(128)))
    assert all(item == telemetry for item in reduced)
    assert all(item == encoded for item in dumped)
    forged = replace(telemetry, publications=True)
    _assert_ch018(lambda: dump_channel_telemetry_v1(forged))


def test_evidence_binds_exact_validated_ledger_telemetry_and_canonical_hash():
    machine, _ = _channel()
    _publish(machine)
    evidence = build_channel_telemetry_evidence_v1(machine)
    assert evidence.ledger == _ledger(machine)
    assert evidence.telemetry == aggregate_channel_telemetry_v1(evidence.ledger)
    assert len(evidence.canonical_sha256) == 64
    assert tuple(field.name for field in fields(type(evidence))) == (
        "ledger", "telemetry", "canonical_sha256",
    )
