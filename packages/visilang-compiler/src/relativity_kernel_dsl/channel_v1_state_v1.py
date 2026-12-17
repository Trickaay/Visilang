"""Private ChannelV1 Slice 2 frozen state records and pure invariant validation.

There are deliberately no state transitions, leases, tokens, maps, arena calls,
waits, clocks, native handles, or thread-safety claims in this slice.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from enum import Enum
import hashlib
import json

from .channel_v1 import (
    ChannelBindingSetV1,
    ChannelValidationErrorV1,
    _validate_channel_binding_set,
    dump_channel_binding_set_v1,
    dump_channel_descriptor_v1,
)
from .resource_model_v1 import U64_MAX

SCHEMA_CHANNEL_SNAPSHOT_V1 = "relativity.channel.snapshot/v1"
CHANNEL_STATE_DIAGNOSTIC_CODES_V1 = ("CH003", "CH004", "CH013", "CH014", "CH015")


class ChannelLifecycleV1(Enum):
    OPEN = "OPEN"
    DRAINING = "DRAINING"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class SlotStateV1(Enum):
    FREE = "FREE"
    PRODUCER_RESERVED = "PRODUCER_RESERVED"
    IN_FLIGHT = "IN_FLIGHT"
    CURRENT = "CURRENT"
    CONSUMER_HELD_CURRENT = "CONSUMER_HELD_CURRENT"
    CONSUMER_HELD_SUPERSEDED = "CONSUMER_HELD_SUPERSEDED"
    POISONED = "POISONED"
    RETIRED = "RETIRED"


@dataclass(frozen=True, slots=True)
class ChannelStateDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in CHANNEL_STATE_DIAGNOSTIC_CODES_V1:
            raise TypeError("diagnostic code must be an exact ChannelV1 Slice 2 code")
        if type(self.path) is not str or not self.path:
            raise TypeError("diagnostic path must be an exact nonempty string")
        if type(self.message) is not str or not self.message:
            raise TypeError("diagnostic message must be an exact nonempty string")


class ChannelStateValidationErrorV1(ValueError):
    """Frozen carrier for one closed ChannelV1 Slice 2 diagnostic."""

    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ChannelStateDiagnosticV1) -> None:
        if type(diagnostic) is not ChannelStateDiagnosticV1:
            raise TypeError("diagnostic must be an exact ChannelStateDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class SlotSnapshotV1:
    slot_index: int
    resource_id: str
    allocation_id: str | None
    allocation_generation: int | None
    state: SlotStateV1
    slot_epoch: int
    frame_sequence: int | None
    completion_sequence: int | None
    publication_sequence: int | None
    acquired_once: bool
    producer_lease: None
    consumer_lease: None
    completion_token: None
    mapped_view: None

    def __post_init__(self) -> None:
        _validate_slot(self, f"slot[{self.slot_index}]" if type(self.slot_index) is int else "slot")


@dataclass(frozen=True, slots=True)
class ChannelSnapshotV1:
    descriptor_sha256: str
    binding_set_sha256: str
    channel_epoch: int
    slots: tuple[SlotSnapshotV1, SlotSnapshotV1, SlotSnapshotV1]
    producer_cursor: int
    producer_frame_watermark: int
    completion_watermark: int
    publication_watermark: int
    consumer_cursor: int
    dropped_count: int
    skipped_count: int
    current_slot_index: int | None
    active_producer_slot_index: int | None
    active_consumer_slot_index: int | None
    lifecycle: ChannelLifecycleV1

    def __post_init__(self) -> None:
        validate_channel_snapshot_payload_v1(self)


def _fail(code: str, path: str, message: str) -> None:
    raise ChannelStateValidationErrorV1(ChannelStateDiagnosticV1(code, path, message))


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int or not (1 if positive else 0) <= value <= U64_MAX:
        qualifier = "positive " if positive else ""
        _fail("CH013", path, f"must be an exact {qualifier}u64 integer")
    return value


def _optional_u64(value: object, path: str, *, positive: bool = False) -> int | None:
    if value is None:
        return None
    return _u64(value, path, positive=positive)


def _slot_index(value: object, path: str, *, optional: bool = False) -> int | None:
    if optional and value is None:
        return None
    if type(value) is not int or not 0 <= value < 3:
        _fail("CH015", path, "must be None or an exact slot index in [0,2]" if optional else "must be an exact slot index in [0,2]")
    return value


def _sha256(value: object, path: str) -> str:
    if type(value) is not str or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        _fail("CH014", path, "must be an exact lowercase SHA-256 identity")
    return value


def _validate_slot(value: object, path: str) -> SlotSnapshotV1:
    if type(value) is not SlotSnapshotV1:
        _fail("CH015", path, "must be an exact SlotSnapshotV1")
    slot = value
    _slot_index(slot.slot_index, f"{path}.slot_index")
    if type(slot.resource_id) is not str or not slot.resource_id or "\x00" in slot.resource_id:
        _fail("CH014", f"{path}.resource_id", "must be an exact nonempty NUL-free string")
    if slot.allocation_id is not None and (
        type(slot.allocation_id) is not str or not slot.allocation_id or "\x00" in slot.allocation_id
    ):
        _fail("CH014", f"{path}.allocation_id", "must be None or an exact nonempty NUL-free string")
    if slot.allocation_generation is not None:
        try:
            _u64(slot.allocation_generation, f"{path}.allocation_generation", positive=True)
        except ChannelStateValidationErrorV1:
            _fail("CH014", f"{path}.allocation_generation", "must be None or an exact positive u64 integer")
    if (slot.allocation_id is None) != (slot.allocation_generation is None):
        _fail("CH014", path, "allocation identity and generation must both be present or both EMPTY")
    if type(slot.state) is not SlotStateV1:
        _fail("CH003", f"{path}.state", "must be an exact SlotStateV1")
    _u64(slot.slot_epoch, f"{path}.slot_epoch")
    frame = _optional_u64(slot.frame_sequence, f"{path}.frame_sequence", positive=True)
    completion = _optional_u64(slot.completion_sequence, f"{path}.completion_sequence", positive=True)
    publication = _optional_u64(slot.publication_sequence, f"{path}.publication_sequence", positive=True)
    if type(slot.acquired_once) is not bool:
        _fail("CH003", f"{path}.acquired_once", "must be an exact bool")
    for name in ("producer_lease", "consumer_lease", "completion_token", "mapped_view"):
        if getattr(slot, name) is not None:
            _fail("CH003", f"{path}.{name}", "must be exact None in recording Slice 2")

    state = slot.state
    reserved_states = {
        SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT, SlotStateV1.CURRENT,
        SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED,
        SlotStateV1.POISONED,
    }
    if state in reserved_states and slot.slot_epoch == 0:
        _fail("CH013", f"{path}.slot_epoch", "must be positive after a slot has been reserved")
    readable = {SlotStateV1.CURRENT, SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED}
    if state in readable:
        if frame is None or completion is None or publication is None:
            _fail("CH015", path, "readable state requires frame, completion and publication identities")
    elif state in {SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT}:
        if frame is None or completion is not None or publication is not None:
            _fail("CH015", path, "producer-owned state requires only a frame identity")
    elif frame is not None or completion is not None or publication is not None:
        _fail("CH015", path, "non-readable/non-producer state cannot carry frame identities")
    if state in {SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED}:
        if slot.acquired_once is not True:
            _fail("CH003", f"{path}.acquired_once", "held consumer state must have been acquired")
    elif state in {SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT, SlotStateV1.POISONED} and slot.acquired_once:
        _fail("CH003", f"{path}.acquired_once", "producer-owned or poisoned state cannot be acquired")
    return slot


def validate_channel_snapshot_payload_v1(value: object) -> ChannelSnapshotV1:
    """Validate one snapshot without consulting bindings or prior history."""
    if type(value) is not ChannelSnapshotV1:
        _fail("CH015", "snapshot", "must be an exact ChannelSnapshotV1")
    snapshot = value
    _sha256(snapshot.descriptor_sha256, "descriptor_sha256")
    _sha256(snapshot.binding_set_sha256, "binding_set_sha256")
    _u64(snapshot.channel_epoch, "channel_epoch", positive=True)
    if type(snapshot.slots) is not tuple or len(snapshot.slots) != 3:
        _fail("CH015", "slots", "must be an exact tuple of three slots")
    if len({id(slot) for slot in snapshot.slots}) != 3:
        _fail("CH015", "slots", "slot record alias is not allowed")
    for index, slot in enumerate(snapshot.slots):
        _validate_slot(slot, f"slots[{index}]")
        if slot.slot_index != index:
            _fail("CH014", f"slots[{index}].slot_index", "must match canonical physical slot position")

    if type(snapshot.producer_cursor) is not int or not 0 <= snapshot.producer_cursor < 3:
        _fail("CH013", "producer_cursor", "must be an exact slot cursor in [0,2]")
    frame_watermark = _u64(snapshot.producer_frame_watermark, "producer_frame_watermark")
    completion_watermark = _u64(snapshot.completion_watermark, "completion_watermark")
    publication_watermark = _u64(snapshot.publication_watermark, "publication_watermark")
    consumer_cursor = _u64(snapshot.consumer_cursor, "consumer_cursor")
    dropped = _u64(snapshot.dropped_count, "dropped_count")
    skipped = _u64(snapshot.skipped_count, "skipped_count")
    current_index = _slot_index(snapshot.current_slot_index, "current_slot_index", optional=True)
    producer_index = _slot_index(snapshot.active_producer_slot_index, "active_producer_slot_index", optional=True)
    consumer_index = _slot_index(snapshot.active_consumer_slot_index, "active_consumer_slot_index", optional=True)
    if type(snapshot.lifecycle) is not ChannelLifecycleV1:
        _fail("CH003", "lifecycle", "must be an exact ChannelLifecycleV1")

    if publication_watermark > completion_watermark or completion_watermark > frame_watermark:
        _fail("CH013", "watermarks", "must satisfy publication <= completion <= producer frame")
    if consumer_cursor > publication_watermark:
        _fail("CH013", "consumer_cursor", "cannot exceed publication watermark")
    if dropped > publication_watermark or skipped > publication_watermark:
        _fail("CH013", "counters", "each drop/skip counter cannot exceed published history")

    states = tuple(slot.state for slot in snapshot.slots)
    reserved = tuple(i for i, state in enumerate(states) if state is SlotStateV1.PRODUCER_RESERVED)
    held = tuple(i for i, state in enumerate(states) if state in {SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED})
    current = tuple(i for i, state in enumerate(states) if state in {SlotStateV1.CURRENT, SlotStateV1.CONSUMER_HELD_CURRENT})
    if len(reserved) > 1:
        _fail("CH003", "slots", "at most one slot may be producer-reserved")
    if len(held) > 1:
        _fail("CH003", "slots", "at most one slot may be consumer-held")
    if len(current) > 1:
        _fail("CH003", "slots", "at most one slot may be CURRENT or HELD_CURRENT")
    if producer_index != (reserved[0] if reserved else None):
        _fail("CH015", "active_producer_slot_index", "must identify the unique producer-reserved slot")
    if consumer_index != (held[0] if held else None):
        _fail("CH015", "active_consumer_slot_index", "must identify the unique held consumer slot")
    if current_index != (current[0] if current else None):
        _fail("CH015", "current_slot_index", "must identify the unique current publication slot")

    positive_fields = (
        ("frame_sequence", frame_watermark),
        ("completion_sequence", completion_watermark),
        ("publication_sequence", publication_watermark),
    )
    for name, watermark in positive_fields:
        identities = tuple(getattr(slot, name) for slot in snapshot.slots if getattr(slot, name) is not None)
        if len(identities) != len(set(identities)):
            _fail("CH015", f"slots.{name}", "live slot identities must be unique")
        if any(identity > watermark for identity in identities):
            _fail("CH015", f"slots.{name}", "live identity cannot exceed its watermark")
    if current:
        slot = snapshot.slots[current[0]]
        if slot.publication_sequence != publication_watermark:
            _fail("CH015", "current_slot_index", "current publication must equal the publication watermark")
    if held:
        slot = snapshot.slots[held[0]]
        if slot.publication_sequence != consumer_cursor:
            _fail("CH015", "consumer_cursor", "held publication identity must equal the consumer cursor")
        if slot.state is SlotStateV1.CONSUMER_HELD_SUPERSEDED:
            if not current or slot.publication_sequence >= publication_watermark:
                _fail("CH015", "active_consumer_slot_index", "held superseded requires a distinct newer current publication")

    lifecycle = snapshot.lifecycle
    retired_count = states.count(SlotStateV1.RETIRED)
    if lifecycle is ChannelLifecycleV1.CLOSED:
        if retired_count != 3 or any(index is not None for index in (current_index, producer_index, consumer_index)):
            _fail("CH004", "lifecycle", "CLOSED requires all slots retired and no active slot")
    elif retired_count:
        _fail("CH004", "lifecycle", "RETIRED slots are permitted only in CLOSED")
    if lifecycle is ChannelLifecycleV1.FAILED and reserved:
        _fail("CH004", "lifecycle", "FAILED cannot retain a producer reservation")
    return snapshot


def validate_channel_snapshot_history_v1(previous: object, current: object) -> ChannelSnapshotV1:
    """Validate only immutable identity and monotonic history across two payload-valid snapshots."""
    if type(previous) is not ChannelSnapshotV1 or type(current) is not ChannelSnapshotV1:
        _fail("CH015", "history", "history endpoints must be exact ChannelSnapshotV1 records")
    for name in ("descriptor_sha256", "binding_set_sha256"):
        before_identity = getattr(previous, name)
        after_identity = getattr(current, name)
        _sha256(before_identity, f"previous.{name}")
        _sha256(after_identity, f"current.{name}")
        if before_identity != after_identity:
            _fail("CH014", name, "binding identity must remain fixed across snapshot history")
    before_channel_epoch = _u64(previous.channel_epoch, "previous.channel_epoch", positive=True)
    after_channel_epoch = _u64(current.channel_epoch, "current.channel_epoch", positive=True)
    if before_channel_epoch != after_channel_epoch:
        _fail("CH013", "channel_epoch", "must remain fixed across snapshot history")
    if type(previous.lifecycle) is not ChannelLifecycleV1 or type(current.lifecycle) is not ChannelLifecycleV1:
        _fail("CH004", "lifecycle", "history lifecycle values must be exact ChannelLifecycleV1")
    allowed_lifecycle = {
        ChannelLifecycleV1.OPEN: {ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING, ChannelLifecycleV1.FAILED},
        ChannelLifecycleV1.DRAINING: {ChannelLifecycleV1.DRAINING, ChannelLifecycleV1.CLOSED, ChannelLifecycleV1.FAILED},
        ChannelLifecycleV1.CLOSED: {ChannelLifecycleV1.CLOSED},
        ChannelLifecycleV1.FAILED: {ChannelLifecycleV1.FAILED},
    }
    if current.lifecycle not in allowed_lifecycle[previous.lifecycle]:
        _fail("CH004", "lifecycle", "transition is not in the exact OPEN-DRAINING-CLOSED/FAILED lifecycle")
    monotonic_fields = (
        "producer_frame_watermark", "completion_watermark", "publication_watermark",
        "consumer_cursor", "dropped_count", "skipped_count",
    )
    for name in monotonic_fields:
        before = _u64(getattr(previous, name), f"previous.{name}")
        after = _u64(getattr(current, name), f"current.{name}")
        if after < before:
            _fail("CH013", name, "must be monotonic across snapshot history")
    if type(previous.slots) is not tuple or type(current.slots) is not tuple or len(previous.slots) != 3 or len(current.slots) != 3:
        _fail("CH015", "slots", "history endpoints require exact three-slot tuples")
    for index in range(3):
        before = previous.slots[index]
        after = current.slots[index]
        if type(before) is not SlotSnapshotV1 or type(after) is not SlotSnapshotV1:
            _fail("CH015", f"slots[{index}]", "history slots must be exact SlotSnapshotV1 records")
        for name in ("slot_index", "resource_id", "allocation_id", "allocation_generation"):
            before_value = getattr(before, name)
            after_value = getattr(after, name)
            if name == "slot_index":
                if type(before_value) is not int or type(after_value) is not int:
                    _fail("CH014", f"slots[{index}].{name}", "physical slot index must remain exact")
            elif name == "resource_id":
                if type(before_value) is not str or type(after_value) is not str:
                    _fail("CH014", f"slots[{index}].{name}", "physical resource identity must remain exact")
            elif name == "allocation_id":
                if (before_value is not None and type(before_value) is not str) or (after_value is not None and type(after_value) is not str):
                    _fail("CH014", f"slots[{index}].{name}", "physical allocation identity must remain exact")
            elif (before_value is not None and type(before_value) is not int) or (after_value is not None and type(after_value) is not int):
                _fail("CH014", f"slots[{index}].{name}", "physical allocation generation must remain exact")
            if before_value != after_value:
                _fail("CH014", f"slots[{index}].{name}", "physical slot identity must remain fixed across history")
        before_epoch = _u64(before.slot_epoch, f"previous.slots[{index}].slot_epoch")
        after_epoch = _u64(after.slot_epoch, f"current.slots[{index}].slot_epoch")
        if after_epoch < before_epoch:
            _fail("CH013", f"slots[{index}].slot_epoch", "must be monotonic across snapshot history")
    return current


def validate_channel_snapshot_v1(
    value: object,
    binding_set: object,
    previous: ChannelSnapshotV1 | None = None,
) -> ChannelSnapshotV1:
    """Complete Slice 2 validation: payload/current, fixed binding, then optional history."""
    snapshot = validate_channel_snapshot_payload_v1(value)
    if type(binding_set) is not ChannelBindingSetV1:
        _fail("CH014", "binding_set", "must be an exact ChannelBindingSetV1")
    try:
        joined = _validate_channel_binding_set(binding_set)
    except (ChannelValidationErrorV1, AttributeError, TypeError):
        _fail("CH014", "binding_set", "must satisfy the exact ChannelV1 binding contract")
    descriptor_hash = hashlib.sha256(dump_channel_descriptor_v1(joined.descriptor).encode("utf-8")).hexdigest()
    binding_hash = hashlib.sha256(dump_channel_binding_set_v1(joined).encode("utf-8")).hexdigest()
    if snapshot.descriptor_sha256 != descriptor_hash:
        _fail("CH014", "descriptor_sha256", "must bind the exact descriptor bytes")
    if snapshot.binding_set_sha256 != binding_hash:
        _fail("CH014", "binding_set_sha256", "must bind the exact binding-set bytes")
    if snapshot.channel_epoch != joined.channel_epoch:
        _fail("CH014", "channel_epoch", "must match the fixed binding-set channel epoch")
    for index, slot in enumerate(snapshot.slots):
        physical = joined.physical_snapshots[index]
        expected = (
            index,
            joined.descriptor.slot_resource_ids[index],
            physical.allocation_id,
            physical.generation,
        )
        observed = (slot.slot_index, slot.resource_id, slot.allocation_id, slot.allocation_generation)
        if observed != expected:
            _fail("CH014", f"slots[{index}]", "physical slot binding must remain exact and fixed")
    if previous is not None:
        validate_channel_snapshot_history_v1(previous, snapshot)
    return snapshot


def initial_channel_snapshot_v1(binding_set: object) -> ChannelSnapshotV1:
    """Construct the unique canonical OPEN/FREE snapshot for a valid binding set."""
    if type(binding_set) is not ChannelBindingSetV1:
        _fail("CH014", "binding_set", "must be an exact ChannelBindingSetV1")
    try:
        joined = _validate_channel_binding_set(binding_set)
    except (ChannelValidationErrorV1, AttributeError, TypeError):
        _fail("CH014", "binding_set", "must satisfy the exact ChannelV1 binding contract")
    slots = tuple(
        SlotSnapshotV1(
            slot_index=index,
            resource_id=joined.descriptor.slot_resource_ids[index],
            allocation_id=physical.allocation_id,
            allocation_generation=physical.generation,
            state=SlotStateV1.FREE,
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
        for index, physical in enumerate(joined.physical_snapshots)
    )
    snapshot = ChannelSnapshotV1(
        descriptor_sha256=hashlib.sha256(dump_channel_descriptor_v1(joined.descriptor).encode("utf-8")).hexdigest(),
        binding_set_sha256=hashlib.sha256(dump_channel_binding_set_v1(joined).encode("utf-8")).hexdigest(),
        channel_epoch=joined.channel_epoch,
        slots=slots,  # type: ignore[arg-type]
        producer_cursor=2,
        producer_frame_watermark=0,
        completion_watermark=0,
        publication_watermark=0,
        consumer_cursor=0,
        dropped_count=0,
        skipped_count=0,
        current_slot_index=None,
        active_producer_slot_index=None,
        active_consumer_slot_index=None,
        lifecycle=ChannelLifecycleV1.OPEN,
    )
    return validate_channel_snapshot_v1(snapshot, joined)


def dump_channel_snapshot_v1(value: object, binding_set: object) -> str:
    snapshot = validate_channel_snapshot_v1(value, binding_set)
    payload = {
        "schema": SCHEMA_CHANNEL_SNAPSHOT_V1,
        "descriptor_sha256": snapshot.descriptor_sha256,
        "binding_set_sha256": snapshot.binding_set_sha256,
        "channel_epoch": snapshot.channel_epoch,
        "slots": [
            {
                "slot_index": slot.slot_index,
                "resource_id": slot.resource_id,
                "allocation_id": slot.allocation_id,
                "allocation_generation": slot.allocation_generation,
                "state": slot.state.value,
                "slot_epoch": slot.slot_epoch,
                "frame_sequence": slot.frame_sequence,
                "completion_sequence": slot.completion_sequence,
                "publication_sequence": slot.publication_sequence,
                "acquired_once": slot.acquired_once,
                "producer_lease": None,
                "consumer_lease": None,
                "completion_token": None,
                "mapped_view": None,
            }
            for slot in snapshot.slots
        ],
        "producer_cursor": snapshot.producer_cursor,
        "producer_frame_watermark": snapshot.producer_frame_watermark,
        "completion_watermark": snapshot.completion_watermark,
        "publication_watermark": snapshot.publication_watermark,
        "consumer_cursor": snapshot.consumer_cursor,
        "dropped_count": snapshot.dropped_count,
        "skipped_count": snapshot.skipped_count,
        "current_slot_index": snapshot.current_slot_index,
        "active_producer_slot_index": snapshot.active_producer_slot_index,
        "active_consumer_slot_index": snapshot.active_consumer_slot_index,
        "lifecycle": snapshot.lifecycle.value,
    }
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


__all__ = (
    "CHANNEL_STATE_DIAGNOSTIC_CODES_V1",
    "SCHEMA_CHANNEL_SNAPSHOT_V1",
    "ChannelLifecycleV1",
    "ChannelSnapshotV1",
    "ChannelStateDiagnosticV1",
    "ChannelStateValidationErrorV1",
    "SlotSnapshotV1",
    "SlotStateV1",
    "dump_channel_snapshot_v1",
    "initial_channel_snapshot_v1",
    "validate_channel_snapshot_history_v1",
    "validate_channel_snapshot_payload_v1",
    "validate_channel_snapshot_v1",
)
