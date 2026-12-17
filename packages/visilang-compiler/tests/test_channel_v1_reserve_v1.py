"""ChannelV1 recording contract Slice 3: cyclic producer reserve and reserved abort only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json

import pytest

from relativity_kernel_dsl.channel_v1_state_v1 import (
    ChannelLifecycleV1,
    ChannelSnapshotV1,
    ChannelStateValidationErrorV1,
    SlotSnapshotV1,
    SlotStateV1,
    initial_channel_snapshot_v1,
)
from relativity_kernel_dsl.channel_v1_transitions_v1 import (
    CHANNEL_TRANSITION_DIAGNOSTIC_CODES_V1,
    ProducerAbortResultV1,
    ProducerIssuedLeaseRegistryV1,
    ProducerLeaseV1,
    ProducerReserveResultV1,
    ProducerTransitionCategoryV1,
    ProducerTransitionFactV1,
    ProducerTransitionValidationErrorV1,
    ProducerWaitPredicateV1,
    ProducerWaitTicketV1,
    producer_abort_v1,
    producer_reserve_v1,
)
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_descriptor import ThrowingValue, _binding_set


def _forge(record, **changes):
    forged = object.__new__(type(record))
    for field in fields(record):
        object.__setattr__(forged, field.name, changes.get(field.name, getattr(record, field.name)))
    return forged


def _assert_code(code, call):
    with pytest.raises((ChannelStateValidationErrorV1, ProducerTransitionValidationErrorV1)) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _slot(base: SlotSnapshotV1, state: SlotStateV1, frame: int | None = None, epoch: int = 1):
    return SlotSnapshotV1(
        slot_index=base.slot_index,
        resource_id=base.resource_id,
        allocation_id=base.allocation_id,
        allocation_generation=base.allocation_generation,
        state=state,
        slot_epoch=epoch,
        frame_sequence=frame,
        completion_sequence=None,
        publication_sequence=None,
        acquired_once=False,
        producer_lease=None,
        consumer_lease=None,
        completion_token=None,
        mapped_view=None,
    )


def _replace_snapshot(base: ChannelSnapshotV1, **changes) -> ChannelSnapshotV1:
    values = {field.name: getattr(base, field.name) for field in fields(base)}
    values.update(changes)
    return ChannelSnapshotV1(**values)


def _closed_snapshot(base: ChannelSnapshotV1) -> ChannelSnapshotV1:
    slots = tuple(_forge(slot, state=SlotStateV1.RETIRED, slot_epoch=1) for slot in base.slots)
    return _replace_snapshot(base, slots=slots, lifecycle=ChannelLifecycleV1.CLOSED)


def test_slice3_records_enums_and_diagnostics_are_exact_frozen_slotted():
    assert CHANNEL_TRANSITION_DIAGNOSTIC_CODES_V1 == ("CH004", "CH006", "CH013", "CH015")
    assert tuple(item.value for item in ProducerTransitionCategoryV1) == ("READY", "NOT_READY")
    assert ProducerTransitionCategoryV1.READY.diagnostic_code is None
    assert ProducerTransitionCategoryV1.NOT_READY.diagnostic_code == "CH005"
    assert tuple(item.value for item in ProducerWaitPredicateV1) == ("FREE_SLOT",)
    expected = {
        ProducerLeaseV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "lease_id", "lease_digest",
        ),
        ProducerIssuedLeaseRegistryV1: ("issued_lease", "terminal_aborted_frames"),
        ProducerWaitTicketV1: (
            "channel_id", "channel_epoch", "slot_index", "resource_id", "allocation_id",
            "allocation_generation", "slot_epoch", "frame_sequence", "predicate", "cursor",
            "attempt_id",
        ),
        ProducerTransitionFactV1: (
            "kind", "category", "channel_id", "channel_epoch", "slot_index", "slot_epoch",
            "frame_sequence", "lease_id", "attempt_id",
        ),
        ProducerReserveResultV1: ("category", "snapshot", "lease", "wait_ticket", "registry", "facts"),
        ProducerAbortResultV1: ("snapshot", "registry", "facts"),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    result = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
    for value, name in ((result, "category"), (result.lease, "lease_id"), (result.facts[0], "kind")):
        assert value is not None and not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, None)


def test_reserve_cycles_zero_one_two_then_wraps_after_abort():
    snapshot = initial_channel_snapshot_v1(_binding_set())
    observed = []
    terminal = []
    for expected_frame in range(1, 5):
        reserved = producer_reserve_v1(snapshot)
        assert reserved.category is ProducerTransitionCategoryV1.READY
        assert reserved.wait_ticket is None and reserved.lease is reserved.registry.issued_lease
        observed.append(reserved.lease.slot_index)
        assert reserved.lease.frame_sequence == expected_frame
        aborted = producer_abort_v1(reserved.snapshot, reserved.lease, reserved.registry)
        terminal.append(expected_frame)
        assert aborted.registry.issued_lease is None
        assert aborted.registry.terminal_aborted_frames == (expected_frame,)
        snapshot = aborted.snapshot
    assert observed == [0, 1, 2, 0]
    assert terminal == [1, 2, 3, 4]
    assert snapshot.producer_frame_watermark == 4


def test_reserve_scans_cyclically_over_existing_in_flight_slots():
    base = initial_channel_snapshot_v1(_binding_set())
    slots = (
        _slot(base.slots[0], SlotStateV1.IN_FLIGHT, 1),
        base.slots[1],
        _slot(base.slots[2], SlotStateV1.IN_FLIGHT, 2),
    )
    snapshot = _replace_snapshot(base, slots=slots, producer_cursor=2, producer_frame_watermark=2)
    result = producer_reserve_v1(snapshot)
    assert result.lease is not None and result.lease.slot_index == 1
    assert result.snapshot.active_producer_slot_index == 1
    assert tuple(slot.state for slot in result.snapshot.slots) == (
        SlotStateV1.IN_FLIGHT, SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT,
    )


def test_success_binds_exact_identity_advances_only_chosen_counters_and_appends_reserve_fact():
    before = initial_channel_snapshot_v1(_binding_set())
    result = producer_reserve_v1(before)
    after, lease = result.snapshot, result.lease
    assert lease is not None
    assert (lease.channel_id, lease.channel_epoch) == (before.descriptor_sha256, before.channel_epoch)
    assert (lease.slot_index, lease.resource_id) == (0, before.slots[0].resource_id)
    assert (lease.allocation_id, lease.allocation_generation) == (
        before.slots[0].allocation_id, before.slots[0].allocation_generation,
    )
    assert (lease.slot_epoch, lease.frame_sequence) == (1, 1)
    canonical = json.dumps({
        "allocation_generation": lease.allocation_generation,
        "allocation_id": lease.allocation_id,
        "channel_epoch": lease.channel_epoch,
        "channel_id": lease.channel_id,
        "frame_sequence": lease.frame_sequence,
        "lease_id": lease.lease_id,
        "resource_id": lease.resource_id,
        "slot_epoch": lease.slot_epoch,
        "slot_index": lease.slot_index,
    }, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert lease.lease_digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert after.producer_cursor == after.active_producer_slot_index == 0
    assert after.producer_frame_watermark == 1
    assert after.slots[0].state is SlotStateV1.PRODUCER_RESERVED
    assert after.slots[0].slot_epoch == 1 and after.slots[0].frame_sequence == 1
    assert after.slots[1:] == before.slots[1:]
    assert result.facts == (ProducerTransitionFactV1(
        "RESERVE", ProducerTransitionCategoryV1.READY, before.descriptor_sha256, before.channel_epoch,
        0, 1, 1, lease.lease_id, None,
    ),)
    assert before == initial_channel_snapshot_v1(_binding_set())


def test_no_free_is_not_ready_ch005_category_with_frozen_wait_and_only_backpressure_fact():
    base = initial_channel_snapshot_v1(_binding_set())
    slots = tuple(_slot(base.slots[i], SlotStateV1.IN_FLIGHT, i + 1) for i in range(3))
    before = _replace_snapshot(base, slots=slots, producer_frame_watermark=3, producer_cursor=1)
    result = producer_reserve_v1(before)
    assert result.category is ProducerTransitionCategoryV1.NOT_READY
    assert result.snapshot is before
    assert result.lease is None and result.registry.issued_lease is None
    expected_attempt = f"attempt:{before.descriptor_sha256}:9:cursor:1:frame:4"
    assert result.wait_ticket == ProducerWaitTicketV1(
        before.descriptor_sha256, before.channel_epoch,
        None, None, None, None, None, 4,
        ProducerWaitPredicateV1.FREE_SLOT, 1, expected_attempt,
    )
    assert result.facts == (ProducerTransitionFactV1(
        "BACKPRESSURE", ProducerTransitionCategoryV1.NOT_READY, before.descriptor_sha256, before.channel_epoch,
        None, None, None, None, result.wait_ticket.attempt_id,
    ),)
    assert result.snapshot.producer_cursor == 1
    assert result.snapshot.producer_frame_watermark == 3
    assert tuple(slot.slot_epoch for slot in result.snapshot.slots) == (1, 1, 1)


def test_existing_active_reservation_is_malformed_ch015_not_backpressure():
    first = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
    _assert_code("CH015", lambda: producer_reserve_v1(first.snapshot))


def test_abort_reserved_unsubmitted_frees_slot_clears_active_and_preserves_terminal_frame():
    reserved = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
    lease = reserved.lease
    assert lease is not None
    result = producer_abort_v1(reserved.snapshot, lease, reserved.registry)
    slot = result.snapshot.slots[lease.slot_index]
    assert slot.state is SlotStateV1.FREE
    assert slot.slot_epoch == lease.slot_epoch
    assert slot.frame_sequence is slot.completion_sequence is slot.publication_sequence is None
    assert result.snapshot.active_producer_slot_index is None
    assert result.snapshot.producer_cursor == lease.slot_index
    assert result.snapshot.producer_frame_watermark == lease.frame_sequence
    assert result.registry == ProducerIssuedLeaseRegistryV1(None, (lease.frame_sequence,))
    assert result.facts == (ProducerTransitionFactV1(
        "ABORT", ProducerTransitionCategoryV1.READY, lease.channel_id, lease.channel_epoch,
        lease.slot_index, lease.slot_epoch, lease.frame_sequence, lease.lease_id, None,
    ),)
    retried = producer_reserve_v1(result.snapshot)
    assert retried.lease is not None and retried.lease.frame_sequence == lease.frame_sequence + 1


def test_draining_rejects_reserve_but_allows_exact_abort_while_closed_failed_are_bounded():
    base = initial_channel_snapshot_v1(_binding_set())
    for snapshot in (
        _replace_snapshot(base, lifecycle=ChannelLifecycleV1.DRAINING),
        _closed_snapshot(base),
        _replace_snapshot(base, lifecycle=ChannelLifecycleV1.FAILED),
    ):
        _assert_code("CH004", lambda snapshot=snapshot: producer_reserve_v1(snapshot))

    reserved = producer_reserve_v1(base)
    draining_reserved = _forge(reserved.snapshot, lifecycle=ChannelLifecycleV1.DRAINING)
    aborted = producer_abort_v1(draining_reserved, reserved.lease, reserved.registry)
    assert aborted.snapshot.lifecycle is ChannelLifecycleV1.DRAINING
    assert aborted.snapshot.active_producer_slot_index is None

    for lifecycle in (ChannelLifecycleV1.CLOSED, ChannelLifecycleV1.FAILED):
        hostile = _forge(reserved.snapshot, lifecycle=lifecycle)
        _assert_code("CH004", lambda hostile=hostile: producer_abort_v1(hostile, reserved.lease, reserved.registry))


def test_abort_rejects_equal_copy_subclass_forged_stale_and_hostile_lease_ch006_without_mutation():
    reserved = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
    lease = reserved.lease
    assert lease is not None

    class LeaseSubclass(ProducerLeaseV1):
        pass

    subclass = object.__new__(LeaseSubclass)
    for field in fields(lease):
        object.__setattr__(subclass, field.name, getattr(lease, field.name))
    attacks = [
        replace(lease),
        subclass,
        _forge(lease, channel_epoch=lease.channel_epoch + 1),
        _forge(lease, allocation_generation=lease.allocation_generation + 1),
        _forge(lease, slot_epoch=lease.slot_epoch + 1),
        _forge(lease, frame_sequence=lease.frame_sequence + 1),
        _forge(lease, lease_digest="0" * 64),
        ThrowingValue(),
    ]
    before_snapshot = reserved.snapshot
    before_registry = reserved.registry
    for attack in attacks:
        _assert_code("CH006", lambda attack=attack: producer_abort_v1(before_snapshot, attack, before_registry))
        assert reserved.snapshot is before_snapshot and reserved.registry is before_registry
        assert reserved.registry.issued_lease is lease

    copied_registry = ProducerIssuedLeaseRegistryV1(replace(lease), ())
    _assert_code("CH006", lambda: producer_abort_v1(before_snapshot, lease, copied_registry))


def test_abort_rejects_wrong_state_or_missing_active_as_ch006_without_mutation():
    reserved = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
    lease = reserved.lease
    assert lease is not None
    in_flight = _forge(reserved.snapshot,
        slots=(_forge(reserved.snapshot.slots[0], state=SlotStateV1.IN_FLIGHT),) + reserved.snapshot.slots[1:],
        active_producer_slot_index=None,
    )
    _assert_code("CH006", lambda: producer_abort_v1(in_flight, lease, reserved.registry))


def test_counter_overflow_is_ch013_pre_mutation_for_frame_and_chosen_slot_epoch():
    base = initial_channel_snapshot_v1(_binding_set())
    frame_max = _forge(base, producer_frame_watermark=U64_MAX)
    _assert_code("CH013", lambda: producer_reserve_v1(frame_max))
    slot_max = _replace_snapshot(base, slots=(_forge(base.slots[0], slot_epoch=U64_MAX), base.slots[1], base.slots[2]))
    _assert_code("CH013", lambda: producer_reserve_v1(slot_max))
    assert base.producer_frame_watermark == 0 and base.slots[0].slot_epoch == 0


def test_malformed_snapshot_and_hostile_registry_fail_closed_without_coercion():
    base = initial_channel_snapshot_v1(_binding_set())
    malformed = _forge(base, active_producer_slot_index=ThrowingValue())
    _assert_code("CH015", lambda: producer_reserve_v1(malformed))
    reserved = producer_reserve_v1(base)
    _assert_code("CH006", lambda: producer_abort_v1(reserved.snapshot, reserved.lease, ThrowingValue()))
    hostile_lifecycle = _forge(reserved.snapshot, lifecycle=ThrowingValue())
    _assert_code("CH015", lambda: producer_abort_v1(hostile_lifecycle, reserved.lease, reserved.registry))
    malformed_registry = _forge(reserved.registry, terminal_aborted_frames=ThrowingValue())
    _assert_code("CH006", lambda: producer_abort_v1(reserved.snapshot, reserved.lease, malformed_registry))


def test_independent_snapshot_reservations_are_concurrently_deterministic_without_shared_machine_state():
    def run(_):
        result = producer_reserve_v1(initial_channel_snapshot_v1(_binding_set()))
        lease = result.lease
        assert lease is not None
        return lease, result.facts

    with ThreadPoolExecutor(max_workers=16) as pool:
        outputs = list(pool.map(run, range(256)))
    identities = {tuple(getattr(lease, field.name) for field in fields(lease)) for lease, _ in outputs}
    facts = {fact for _, fact in outputs}
    assert len(identities) == 1 and len(facts) == 1
