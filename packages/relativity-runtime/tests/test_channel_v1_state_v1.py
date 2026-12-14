"""ChannelV1 recording contract Slice 2: immutable state and invariants only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.channel_v1 import dump_channel_binding_set_v1, dump_channel_descriptor_v1
from relativity_kernel_dsl.channel_v1_state_v1 import (
    CHANNEL_STATE_DIAGNOSTIC_CODES_V1,
    ChannelLifecycleV1,
    ChannelSnapshotV1,
    ChannelStateValidationErrorV1,
    SlotSnapshotV1,
    SlotStateV1,
    dump_channel_snapshot_v1,
    initial_channel_snapshot_v1,
    validate_channel_snapshot_history_v1,
    validate_channel_snapshot_payload_v1,
    validate_channel_snapshot_v1,
)
from relativity_kernel_dsl.resource_model_v1 import U64_MAX
from test_channel_v1_descriptor import IntSubclass, ThrowingValue, _binding_set


def _forge(record, **changes):
    forged = object.__new__(type(record))
    for field in fields(record):
        object.__setattr__(forged, field.name, changes.get(field.name, getattr(record, field.name)))
    return forged


def _assert_code(code, call):
    with pytest.raises(ChannelStateValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def _slot(index, state=SlotStateV1.FREE, **changes):
    joined = _binding_set()
    physical = joined.physical_snapshots[index]
    values = dict(
        slot_index=index,
        resource_id=joined.descriptor.slot_resource_ids[index],
        allocation_id=physical.allocation_id,
        allocation_generation=physical.generation,
        state=state,
        slot_epoch=0,
        frame_sequence=None,
        completion_sequence=None,
        publication_sequence=None,
        acquired_once=False,
        producer_lease=None,
        consumer_lease=None,
        completion_token=None,
        mapped_view=None,
    )
    values.update(changes)
    return SlotSnapshotV1(**values)


def _snapshot(slots=None, **changes):
    joined = _binding_set()
    initial = initial_channel_snapshot_v1(joined)
    values = {field.name: getattr(initial, field.name) for field in fields(initial)}
    if slots is not None:
        values["slots"] = slots
    values.update(changes)
    return ChannelSnapshotV1(**values)


def test_slice2_records_enums_and_diagnostics_are_exact_frozen_slotted():
    assert CHANNEL_STATE_DIAGNOSTIC_CODES_V1 == ("CH003", "CH004", "CH013", "CH014", "CH015")
    assert tuple(item.value for item in ChannelLifecycleV1) == ("OPEN", "DRAINING", "CLOSED", "FAILED")
    assert tuple(item.value for item in SlotStateV1) == (
        "FREE", "PRODUCER_RESERVED", "IN_FLIGHT", "CURRENT",
        "CONSUMER_HELD_CURRENT", "CONSUMER_HELD_SUPERSEDED", "POISONED", "RETIRED",
    )
    assert tuple(field.name for field in fields(SlotSnapshotV1)) == (
        "slot_index", "resource_id", "allocation_id", "allocation_generation", "state",
        "slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence",
        "acquired_once", "producer_lease", "consumer_lease", "completion_token", "mapped_view",
    )
    assert tuple(field.name for field in fields(ChannelSnapshotV1)) == (
        "descriptor_sha256", "binding_set_sha256", "channel_epoch", "slots", "producer_cursor",
        "producer_frame_watermark", "completion_watermark", "publication_watermark",
        "consumer_cursor", "dropped_count", "skipped_count", "current_slot_index",
        "active_producer_slot_index", "active_consumer_slot_index", "lifecycle",
    )
    snapshot = initial_channel_snapshot_v1(_binding_set())
    for value, name in ((snapshot, "producer_cursor"), (snapshot.slots[0], "slot_epoch")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, 1)


def test_canonical_initial_snapshot_binds_exact_nonzero_and_empty_slots():
    for zero in (False, True):
        joined = _binding_set(zero=zero)
        snapshot = initial_channel_snapshot_v1(joined)
        assert snapshot.descriptor_sha256 == hashlib.sha256(dump_channel_descriptor_v1(joined.descriptor).encode()).hexdigest()
        assert snapshot.binding_set_sha256 == hashlib.sha256(dump_channel_binding_set_v1(joined).encode()).hexdigest()
        assert snapshot.channel_epoch == joined.channel_epoch
        assert snapshot.producer_cursor == 2
        assert snapshot.producer_frame_watermark == snapshot.completion_watermark == 0
        assert snapshot.publication_watermark == snapshot.consumer_cursor == 0
        assert snapshot.dropped_count == snapshot.skipped_count == 0
        assert snapshot.current_slot_index is snapshot.active_producer_slot_index is snapshot.active_consumer_slot_index is None
        assert snapshot.lifecycle is ChannelLifecycleV1.OPEN
        for index, slot in enumerate(snapshot.slots):
            physical = joined.physical_snapshots[index]
            assert slot.slot_index == index and slot.resource_id == joined.descriptor.slot_resource_ids[index]
            assert (slot.allocation_id, slot.allocation_generation) == (physical.allocation_id, physical.generation)
            assert slot.state is SlotStateV1.FREE and slot.slot_epoch == 0
            assert slot.frame_sequence is slot.completion_sequence is slot.publication_sequence is None
            assert slot.acquired_once is False
            assert slot.producer_lease is slot.consumer_lease is slot.completion_token is slot.mapped_view is None
        assert validate_channel_snapshot_v1(snapshot, joined) is snapshot


@pytest.mark.parametrize("field,value,code", [
    ("slot_index", True, "CH015"), ("slot_index", IntSubclass(0), "CH015"),
    ("resource_id", [], "CH014"), ("allocation_id", ThrowingValue(), "CH014"),
    ("allocation_generation", True, "CH014"), ("state", "FREE", "CH003"),
    ("slot_epoch", True, "CH013"), ("slot_epoch", U64_MAX + 1, "CH013"),
    ("frame_sequence", True, "CH013"), ("completion_sequence", -1, "CH013"),
    ("publication_sequence", IntSubclass(1), "CH013"), ("acquired_once", 0, "CH003"),
    ("producer_lease", object(), "CH003"), ("consumer_lease", [], "CH003"),
    ("completion_token", object(), "CH003"), ("mapped_view", {}, "CH003"),
])
def test_slot_payload_rejects_bool_subclass_mutable_custom_or_live_placeholders(field, value, code):
    sample = _slot(0)
    bad = _forge(sample, **{field: value})
    _assert_code(code, lambda: validate_channel_snapshot_payload_v1(_forge(_snapshot(), slots=(bad, _slot(1), _slot(2)))))


def test_ch014_physical_binding_is_fixed_including_empty_identity():
    for zero in (False, True):
        joined = _binding_set(zero=zero)
        snapshot = initial_channel_snapshot_v1(joined)
        for index, field, value in (
            (0, "slot_index", 1), (1, "resource_id", "wrong"),
            (2, "allocation_id", "other"), (0, "allocation_generation", 99),
        ):
            slots = list(snapshot.slots)
            slots[index] = _forge(slots[index], **{field: value})
            bad = _forge(snapshot, slots=tuple(slots))
            _assert_code("CH014", lambda bad=bad: validate_channel_snapshot_v1(bad, joined))
    joined = _binding_set()
    snapshot = initial_channel_snapshot_v1(joined)
    _assert_code("CH014", lambda: validate_channel_snapshot_v1(snapshot, _binding_set(zero=True)))


@pytest.mark.parametrize("state,valid", [
    (SlotStateV1.FREE, dict(slot_epoch=0)),
    (SlotStateV1.PRODUCER_RESERVED, dict(slot_epoch=1, frame_sequence=1)),
    (SlotStateV1.IN_FLIGHT, dict(slot_epoch=1, frame_sequence=1)),
    (SlotStateV1.CURRENT, dict(slot_epoch=1, frame_sequence=1, completion_sequence=1, publication_sequence=1)),
    (SlotStateV1.CONSUMER_HELD_CURRENT, dict(slot_epoch=1, frame_sequence=1, completion_sequence=1, publication_sequence=1, acquired_once=True)),
    (SlotStateV1.CONSUMER_HELD_SUPERSEDED, dict(slot_epoch=1, frame_sequence=1, completion_sequence=1, publication_sequence=1, acquired_once=True)),
    (SlotStateV1.POISONED, dict(slot_epoch=1)),
    (SlotStateV1.RETIRED, dict(slot_epoch=1)),
])
def test_each_slot_state_has_one_exact_payload_shape(state, valid):
    slot = _slot(0, state, **valid)
    lifecycle = ChannelLifecycleV1.CLOSED if state is SlotStateV1.RETIRED else ChannelLifecycleV1.OPEN
    if state is SlotStateV1.RETIRED:
        slots = tuple(_slot(i, state, slot_epoch=1) for i in range(3))
        snapshot = _snapshot(slots, lifecycle=lifecycle)
    else:
        slots = (slot, _slot(1), _slot(2))
        changes = dict(lifecycle=lifecycle)
        if state is SlotStateV1.PRODUCER_RESERVED:
            changes.update(active_producer_slot_index=0, producer_frame_watermark=1)
        elif state is SlotStateV1.IN_FLIGHT:
            changes.update(producer_frame_watermark=1)
        elif state in (SlotStateV1.CURRENT, SlotStateV1.CONSUMER_HELD_CURRENT):
            changes.update(producer_frame_watermark=1, completion_watermark=1, publication_watermark=1, current_slot_index=0)
            if state is SlotStateV1.CONSUMER_HELD_CURRENT:
                changes.update(active_consumer_slot_index=0, consumer_cursor=1)
        elif state is SlotStateV1.CONSUMER_HELD_SUPERSEDED:
            newer = _slot(1, SlotStateV1.CURRENT, slot_epoch=1, frame_sequence=2,
                          completion_sequence=2, publication_sequence=2)
            slots = (slot, newer, _slot(2))
            changes.update(producer_frame_watermark=2, completion_watermark=2, publication_watermark=2,
                           current_slot_index=1, active_consumer_slot_index=0, consumer_cursor=1)
        snapshot = _snapshot(slots, **changes)
    assert validate_channel_snapshot_v1(snapshot, _binding_set()) is snapshot


def test_ch003_lifecycle_and_lease_state_combinations_are_bounded_exhaustively():
    base = initial_channel_snapshot_v1(_binding_set())
    states = tuple(SlotStateV1)
    accepted = 0
    for a in states:
        for b in states:
            for c in states:
                slots = tuple(_forge(base.slots[i], state=state, slot_epoch=0 if state is SlotStateV1.FREE else 1)
                              for i, state in enumerate((a, b, c)))
                candidate = _forge(base, slots=slots)
                try:
                    validate_channel_snapshot_payload_v1(candidate)
                except ChannelStateValidationErrorV1 as error:
                    assert error.diagnostic.code in {"CH003", "CH004", "CH015"}
                else:
                    accepted += 1
    assert 0 < accepted < len(states) ** 3

    attacks = []
    reserved = _slot(0, SlotStateV1.PRODUCER_RESERVED, slot_epoch=1, frame_sequence=1)
    attacks.append(_forge(base, slots=(reserved, _forge(reserved, slot_index=1, resource_id="scan.slot1", allocation_id="alloc-1"), base.slots[2]),
                          producer_frame_watermark=1, active_producer_slot_index=0))
    held0 = _slot(0, SlotStateV1.CONSUMER_HELD_SUPERSEDED, slot_epoch=1, frame_sequence=1,
                  completion_sequence=1, publication_sequence=1, acquired_once=True)
    held1 = _slot(1, SlotStateV1.CONSUMER_HELD_SUPERSEDED, slot_epoch=1, frame_sequence=1,
                  completion_sequence=1, publication_sequence=1, acquired_once=True)
    attacks.append(_forge(base, slots=(held0, held1, base.slots[2]), producer_frame_watermark=1,
                          completion_watermark=1, publication_watermark=1, consumer_cursor=1,
                          active_consumer_slot_index=0))
    for bad in attacks:
        _assert_code("CH003", lambda bad=bad: validate_channel_snapshot_payload_v1(bad))


def test_ch004_lifecycle_requires_no_retired_before_closed_and_all_retired_when_closed():
    base = initial_channel_snapshot_v1(_binding_set())
    retired = _forge(base.slots[0], state=SlotStateV1.RETIRED, slot_epoch=1)
    for lifecycle in (ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING, ChannelLifecycleV1.FAILED):
        _assert_code("CH004", lambda lifecycle=lifecycle: validate_channel_snapshot_payload_v1(
            _forge(base, slots=(retired, base.slots[1], base.slots[2]), lifecycle=lifecycle)))
    _assert_code("CH004", lambda: validate_channel_snapshot_payload_v1(_forge(base, lifecycle=ChannelLifecycleV1.CLOSED)))
    draining = _forge(base, lifecycle=ChannelLifecycleV1.DRAINING)
    failed = _forge(base, lifecycle=ChannelLifecycleV1.FAILED)
    assert validate_channel_snapshot_payload_v1(draining) is draining
    assert validate_channel_snapshot_payload_v1(failed) is failed


def test_ch015_current_held_identity_and_watermark_consistency_mutants():
    current = _slot(0, SlotStateV1.CURRENT, slot_epoch=2, frame_sequence=4,
                    completion_sequence=3, publication_sequence=2)
    valid = _snapshot((current, _slot(1), _slot(2)), producer_frame_watermark=4,
                      completion_watermark=3, publication_watermark=2, current_slot_index=0)
    assert validate_channel_snapshot_payload_v1(valid) is valid
    mutants = (
        _forge(valid, current_slot_index=None),
        _forge(valid, current_slot_index=1),
        _forge(valid, publication_watermark=3),
        _forge(valid, completion_watermark=2),
        _forge(valid, producer_frame_watermark=3),
        _forge(valid, active_consumer_slot_index=0),
        _forge(valid, active_producer_slot_index=0),
        _forge(valid, slots=(_forge(current, publication_sequence=None), valid.slots[1], valid.slots[2])),
    )
    for mutant in mutants:
        _assert_code("CH015", lambda mutant=mutant: validate_channel_snapshot_payload_v1(mutant))

    held = _slot(0, SlotStateV1.CONSUMER_HELD_SUPERSEDED, slot_epoch=1, frame_sequence=1,
                 completion_sequence=1, publication_sequence=1, acquired_once=True)
    base = initial_channel_snapshot_v1(_binding_set())
    orphaned = _forge(base, slots=(held, base.slots[1], base.slots[2]), producer_frame_watermark=1,
                      completion_watermark=1, publication_watermark=1, consumer_cursor=1,
                      active_consumer_slot_index=0)
    _assert_code("CH015", lambda: validate_channel_snapshot_payload_v1(orphaned))


def test_ch004_history_accepts_only_declared_lifecycle_progression_and_ch014_fixes_binding_identity():
    initial = initial_channel_snapshot_v1(_binding_set())
    draining = _forge(initial, lifecycle=ChannelLifecycleV1.DRAINING)
    closed_slots = tuple(_forge(slot, state=SlotStateV1.RETIRED) for slot in initial.slots)
    closed = _forge(draining, slots=closed_slots, lifecycle=ChannelLifecycleV1.CLOSED)
    failed = _forge(initial, lifecycle=ChannelLifecycleV1.FAILED)
    assert validate_channel_snapshot_history_v1(initial, draining) is draining
    assert validate_channel_snapshot_history_v1(draining, closed) is closed
    assert validate_channel_snapshot_history_v1(initial, failed) is failed
    for previous, current in ((draining, initial), (closed, initial), (failed, draining), (initial, closed)):
        _assert_code("CH004", lambda previous=previous, current=current: validate_channel_snapshot_history_v1(previous, current))
    _assert_code("CH014", lambda: validate_channel_snapshot_history_v1(
        initial, _forge(initial, binding_set_sha256="0" * 64)))
    hostile = _forge(initial, descriptor_sha256=ThrowingValue())
    _assert_code("CH014", lambda: validate_channel_snapshot_history_v1(hostile, hostile))


def test_ch013_u64_counter_order_and_monotonic_history_are_separate():
    initial = initial_channel_snapshot_v1(_binding_set())
    for field, value in (
        ("channel_epoch", True), ("producer_cursor", -1), ("producer_cursor", 3),
        ("producer_frame_watermark", U64_MAX + 1), ("completion_watermark", True),
        ("publication_watermark", IntSubclass(0)), ("consumer_cursor", -1),
        ("dropped_count", True), ("skipped_count", U64_MAX + 1),
    ):
        _assert_code("CH013", lambda field=field, value=value: validate_channel_snapshot_payload_v1(_forge(initial, **{field: value})))
    for changes in (
        dict(completion_watermark=1), dict(publication_watermark=1), dict(consumer_cursor=1),
        dict(dropped_count=1), dict(skipped_count=1),
    ):
        _assert_code("CH013", lambda changes=changes: validate_channel_snapshot_payload_v1(_forge(initial, **changes)))

    later = _forge(initial, producer_cursor=0, producer_frame_watermark=2, completion_watermark=1)
    assert validate_channel_snapshot_payload_v1(later) is later
    assert validate_channel_snapshot_history_v1(initial, later) is later
    for field in ("producer_frame_watermark", "completion_watermark", "publication_watermark",
                  "consumer_cursor", "dropped_count", "skipped_count"):
        previous = _forge(later, **{field: 1}) if getattr(later, field) == 0 else later
        current = _forge(previous, **{field: getattr(previous, field) - 1})
        _assert_code("CH013", lambda previous=previous, current=current: validate_channel_snapshot_history_v1(previous, current))
    _assert_code("CH013", lambda: validate_channel_snapshot_history_v1(initial, _forge(initial, channel_epoch=initial.channel_epoch + 1)))


def test_exact_record_type_tuple_no_alias_and_no_throwing_or_cycles():
    base = initial_channel_snapshot_v1(_binding_set())
    class SnapshotSubclass(ChannelSnapshotV1):
        pass
    subclass = object.__new__(SnapshotSubclass)
    for field in fields(base):
        object.__setattr__(subclass, field.name, getattr(base, field.name))
    _assert_code("CH015", lambda: validate_channel_snapshot_payload_v1(subclass))
    _assert_code("CH015", lambda: validate_channel_snapshot_payload_v1(_forge(base, slots=list(base.slots))))
    _assert_code("CH015", lambda: validate_channel_snapshot_payload_v1(_forge(base, slots=(base.slots[0], base.slots[0], base.slots[2]))))
    _assert_code("CH003", lambda: validate_channel_snapshot_payload_v1(_forge(base, lifecycle=ThrowingValue())))


def test_snapshot_dump_is_canonical_concurrent_and_hash_seed_deterministic():
    joined = _binding_set()
    expected = dump_channel_snapshot_v1(initial_channel_snapshot_v1(joined), joined)
    payload = json.loads(expected)
    assert expected == json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    assert payload["schema"] == "relativity.channel.snapshot/v1"
    assert all(slot["producer_lease"] is slot["consumer_lease"] is slot["completion_token"] is slot["mapped_view"] is None
               for slot in payload["slots"])
    with ThreadPoolExecutor(max_workers=12) as pool:
        outputs = set(pool.map(lambda _: dump_channel_snapshot_v1(initial_channel_snapshot_v1(_binding_set()), _binding_set()), range(200)))
    assert outputs == {expected}
    root = Path(__file__).resolve().parents[1]
    code = (
        f"import sys; sys.path.insert(0,{str(root / 'src')!r}); sys.path.insert(0,{str(root / 'tests')!r}); "
        "from test_channel_v1_descriptor import _binding_set; "
        "from relativity_kernel_dsl.channel_v1_state_v1 import initial_channel_snapshot_v1,dump_channel_snapshot_v1; "
        "b=_binding_set(); sys.stdout.write(dump_channel_snapshot_v1(initial_channel_snapshot_v1(b),b))"
    )
    outputs = []
    for seed in ("1", "77", "999"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed
        outputs.append(subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env, text=True))
    assert outputs == [expected, expected, expected]
