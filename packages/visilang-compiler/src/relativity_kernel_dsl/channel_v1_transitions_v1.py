"""ChannelV1 Slice 3 pure cyclic producer reserve and reserved abort transitions.

This recording-only module has no submit/completion, ResourceArena operation, clock,
wait, native-handle, process-global registry, or thread-safety claim. Issued lease
authenticity is explicit evidence: abort accepts only the identical lease object held
by the separately returned frozen registry.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, fields
from enum import Enum
import hashlib
import json

from .channel_v1_state_v1 import (
    ChannelLifecycleV1,
    ChannelSnapshotV1,
    ChannelStateValidationErrorV1,
    SlotSnapshotV1,
    SlotStateV1,
    validate_channel_snapshot_payload_v1,
)
from .resource_model_v1 import U64_MAX

CHANNEL_TRANSITION_DIAGNOSTIC_CODES_V1 = ("CH004", "CH006", "CH013", "CH015")


class ProducerTransitionCategoryV1(Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"

    @property
    def diagnostic_code(self) -> str | None:
        return "CH005" if self is ProducerTransitionCategoryV1.NOT_READY else None


class ProducerWaitPredicateV1(Enum):
    FREE_SLOT = "FREE_SLOT"


@dataclass(frozen=True, slots=True)
class ProducerTransitionDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in CHANNEL_TRANSITION_DIAGNOSTIC_CODES_V1:
            raise TypeError("diagnostic code must be an exact ChannelV1 Slice 3 code")
        if type(self.path) is not str or not self.path:
            raise TypeError("diagnostic path must be an exact nonempty string")
        if type(self.message) is not str or not self.message:
            raise TypeError("diagnostic message must be an exact nonempty string")


class ProducerTransitionValidationErrorV1(ValueError):
    """Frozen carrier for one closed ChannelV1 Slice 3 transition diagnostic."""

    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ProducerTransitionDiagnosticV1) -> None:
        if type(diagnostic) is not ProducerTransitionDiagnosticV1:
            raise TypeError("diagnostic must be an exact ProducerTransitionDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen transition validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class ProducerLeaseV1:
    channel_id: str
    channel_epoch: int
    slot_index: int
    resource_id: str
    allocation_id: str | None
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    lease_id: str
    lease_digest: str

    def __post_init__(self) -> None:
        _validate_lease_shape(self)


@dataclass(frozen=True, slots=True)
class ProducerIssuedLeaseRegistryV1:
    issued_lease: ProducerLeaseV1 | None
    terminal_aborted_frames: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.issued_lease is not None and type(self.issued_lease) is not ProducerLeaseV1:
            raise TypeError("issued_lease must be None or an exact ProducerLeaseV1")
        if type(self.terminal_aborted_frames) is not tuple:
            raise TypeError("terminal_aborted_frames must be an exact tuple")
        previous = 0
        for frame in self.terminal_aborted_frames:
            if type(frame) is not int or not 1 <= frame <= U64_MAX or frame <= previous:
                raise TypeError("terminal aborted frames must be strictly increasing positive u64 integers")
            previous = frame


@dataclass(frozen=True, slots=True)
class ProducerWaitTicketV1:
    channel_id: str
    channel_epoch: int
    slot_index: None
    resource_id: None
    allocation_id: None
    allocation_generation: None
    slot_epoch: None
    frame_sequence: int
    predicate: ProducerWaitPredicateV1
    cursor: int
    attempt_id: str

    def __post_init__(self) -> None:
        _exact_text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        if any(getattr(self, name) is not None for name in (
            "slot_index", "resource_id", "allocation_id", "allocation_generation", "slot_epoch",
        )):
            raise TypeError("unselected producer wait slot identity must be exact EMPTY")
        _positive_u64(self.frame_sequence, "frame_sequence")
        if type(self.predicate) is not ProducerWaitPredicateV1:
            raise TypeError("predicate must be an exact ProducerWaitPredicateV1")
        if type(self.cursor) is not int or not 0 <= self.cursor < 3:
            raise TypeError("cursor must be an exact slot index")
        _exact_text(self.attempt_id, "attempt_id")


@dataclass(frozen=True, slots=True)
class ProducerTransitionFactV1:
    kind: str
    category: ProducerTransitionCategoryV1
    channel_id: str
    channel_epoch: int
    slot_index: int | None
    slot_epoch: int | None
    frame_sequence: int | None
    lease_id: str | None
    attempt_id: str | None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in {"RESERVE", "BACKPRESSURE", "ABORT"}:
            raise TypeError("kind must be an exact Slice 3 fact kind")
        if type(self.category) is not ProducerTransitionCategoryV1:
            raise TypeError("category must be an exact transition category")
        _exact_text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        if self.slot_index is not None and (type(self.slot_index) is not int or not 0 <= self.slot_index < 3):
            raise TypeError("slot_index must be None or an exact slot index")
        for name in ("slot_epoch", "frame_sequence"):
            value = getattr(self, name)
            if value is not None:
                _positive_u64(value, name)
        for name in ("lease_id", "attempt_id"):
            value = getattr(self, name)
            if value is not None:
                _exact_text(value, name)
        if self.kind == "BACKPRESSURE":
            if self.category is not ProducerTransitionCategoryV1.NOT_READY or any(
                value is not None for value in (self.slot_index, self.slot_epoch, self.frame_sequence, self.lease_id)
            ) or self.attempt_id is None:
                raise TypeError("BACKPRESSURE fact has one exact shape")
        elif self.category is not ProducerTransitionCategoryV1.READY or any(
            value is None for value in (self.slot_index, self.slot_epoch, self.frame_sequence, self.lease_id)
        ) or self.attempt_id is not None:
            raise TypeError("RESERVE/ABORT fact has one exact shape")


@dataclass(frozen=True, slots=True)
class ProducerReserveResultV1:
    category: ProducerTransitionCategoryV1
    snapshot: ChannelSnapshotV1
    lease: ProducerLeaseV1 | None
    wait_ticket: ProducerWaitTicketV1 | None
    registry: ProducerIssuedLeaseRegistryV1
    facts: tuple[ProducerTransitionFactV1, ...]

    def __post_init__(self) -> None:
        if type(self.category) is not ProducerTransitionCategoryV1:
            raise TypeError("category must be exact")
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be exact")
        if self.lease is not None and type(self.lease) is not ProducerLeaseV1:
            raise TypeError("lease must be None or exact")
        if self.wait_ticket is not None and type(self.wait_ticket) is not ProducerWaitTicketV1:
            raise TypeError("wait ticket must be None or exact")
        if type(self.registry) is not ProducerIssuedLeaseRegistryV1:
            raise TypeError("registry must be exact")
        _facts(self.facts)


@dataclass(frozen=True, slots=True)
class ProducerAbortResultV1:
    snapshot: ChannelSnapshotV1
    registry: ProducerIssuedLeaseRegistryV1
    facts: tuple[ProducerTransitionFactV1, ...]

    def __post_init__(self) -> None:
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be exact")
        if type(self.registry) is not ProducerIssuedLeaseRegistryV1:
            raise TypeError("registry must be exact")
        _facts(self.facts)


def _fail(code: str, path: str, message: str) -> None:
    raise ProducerTransitionValidationErrorV1(ProducerTransitionDiagnosticV1(code, path, message))


def _exact_text(value: object, path: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise TypeError(f"{path} must be an exact nonempty NUL-free string")
    return value


def _positive_u64(value: object, path: str) -> int:
    if type(value) is not int or not 1 <= value <= U64_MAX:
        raise TypeError(f"{path} must be an exact positive u64 integer")
    return value


def _facts(value: object) -> tuple[ProducerTransitionFactV1, ...]:
    if type(value) is not tuple or len(value) != 1 or type(value[0]) is not ProducerTransitionFactV1:
        raise TypeError("facts must be an exact one-fact tuple")
    return value


def _lease_payload(lease: ProducerLeaseV1) -> dict[str, object]:
    return {
        "allocation_generation": lease.allocation_generation,
        "allocation_id": lease.allocation_id,
        "channel_epoch": lease.channel_epoch,
        "channel_id": lease.channel_id,
        "frame_sequence": lease.frame_sequence,
        "lease_id": lease.lease_id,
        "resource_id": lease.resource_id,
        "slot_epoch": lease.slot_epoch,
        "slot_index": lease.slot_index,
    }


def _lease_digest(lease: ProducerLeaseV1) -> str:
    canonical = json.dumps(
        _lease_payload(lease), ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_lease_shape(value: object) -> ProducerLeaseV1:
    if type(value) is not ProducerLeaseV1:
        raise TypeError("lease must be an exact ProducerLeaseV1")
    lease = value
    _exact_text(lease.channel_id, "channel_id")
    _positive_u64(lease.channel_epoch, "channel_epoch")
    if type(lease.slot_index) is not int or not 0 <= lease.slot_index < 3:
        raise TypeError("slot_index must be an exact slot index")
    _exact_text(lease.resource_id, "resource_id")
    if lease.allocation_id is not None:
        _exact_text(lease.allocation_id, "allocation_id")
    if lease.allocation_generation is not None:
        _positive_u64(lease.allocation_generation, "allocation_generation")
    if (lease.allocation_id is None) != (lease.allocation_generation is None):
        raise TypeError("allocation identity and generation must both be present or absent")
    _positive_u64(lease.slot_epoch, "slot_epoch")
    _positive_u64(lease.frame_sequence, "frame_sequence")
    _exact_text(lease.lease_id, "lease_id")
    if type(lease.lease_digest) is not str or len(lease.lease_digest) != 64 or any(
        character not in "0123456789abcdef" for character in lease.lease_digest
    ):
        raise TypeError("lease_digest must be an exact lowercase SHA-256")
    return lease


def _snapshot_copy(snapshot: ChannelSnapshotV1, **changes: object) -> ChannelSnapshotV1:
    values = {field.name: getattr(snapshot, field.name) for field in fields(ChannelSnapshotV1)}
    values.update(changes)
    return ChannelSnapshotV1(**values)


def _slot_copy(slot: SlotSnapshotV1, **changes: object) -> SlotSnapshotV1:
    values = {field.name: getattr(slot, field.name) for field in fields(SlotSnapshotV1)}
    values.update(changes)
    return SlotSnapshotV1(**values)


def _unchecked_snapshot_copy(snapshot: ChannelSnapshotV1, **changes: object) -> ChannelSnapshotV1:
    copied = object.__new__(ChannelSnapshotV1)
    for field in fields(ChannelSnapshotV1):
        object.__setattr__(copied, field.name, changes.get(field.name, getattr(snapshot, field.name)))
    return copied


def _validate_transition_snapshot(value: object, *, allow_draining_reserved: bool = False) -> ChannelSnapshotV1:
    if type(value) is not ChannelSnapshotV1:
        _fail("CH015", "snapshot", "must be an exact ChannelSnapshotV1")
    snapshot = value
    candidate = snapshot
    if allow_draining_reserved and snapshot.lifecycle is ChannelLifecycleV1.DRAINING:
        candidate = _unchecked_snapshot_copy(snapshot, lifecycle=ChannelLifecycleV1.OPEN)
    try:
        validate_channel_snapshot_payload_v1(candidate)
    except ChannelStateValidationErrorV1 as error:
        if error.diagnostic.code == "CH013":
            _fail("CH013", error.diagnostic.path, error.diagnostic.message)
        _fail("CH015", error.diagnostic.path, "snapshot is malformed for a Slice 3 transition")
    return snapshot


def _validate_registry_shape(value: object) -> ProducerIssuedLeaseRegistryV1:
    if type(value) is not ProducerIssuedLeaseRegistryV1:
        _fail("CH006", "registry", "must be the exact issued lease evidence registry")
    if value.issued_lease is not None and type(value.issued_lease) is not ProducerLeaseV1:
        _fail("CH006", "registry.issued_lease", "must be None or an exact ProducerLeaseV1")
    if type(value.terminal_aborted_frames) is not tuple:
        _fail("CH006", "registry.terminal_aborted_frames", "must be an exact tuple")
    previous = 0
    for frame in value.terminal_aborted_frames:
        if type(frame) is not int or not 1 <= frame <= U64_MAX or frame <= previous:
            _fail("CH006", "registry.terminal_aborted_frames", "must be strictly increasing positive u64 identities")
        previous = frame
    return value


def _channel_identity(snapshot: ChannelSnapshotV1) -> str:
    """Use the snapshot's exact descriptor identity; no unavailable descriptor lookup/global map."""
    return snapshot.descriptor_sha256


def producer_reserve_v1(snapshot: object) -> ProducerReserveResultV1:
    """Purely reserve the first FREE slot in cursor+1 modulo-three order."""
    current = _validate_transition_snapshot(snapshot)
    if current.lifecycle is not ChannelLifecycleV1.OPEN:
        _fail("CH004", "lifecycle", "producer reserve is permitted only while OPEN")
    if current.active_producer_slot_index is not None or any(
        slot.state is SlotStateV1.PRODUCER_RESERVED for slot in current.slots
    ):
        _fail("CH015", "active_producer_slot_index", "an active producer reservation already exists")

    chosen = next(
        (index for index in ((current.producer_cursor + step) % 3 for step in (1, 2, 3))
         if current.slots[index].state is SlotStateV1.FREE),
        None,
    )
    channel_id = _channel_identity(current)
    if chosen is None:
        if current.producer_frame_watermark == U64_MAX:
            _fail("CH013", "producer_frame_watermark", "producer frame counter would overflow u64")
        next_frame = current.producer_frame_watermark + 1
        attempt_id = (
            f"attempt:{channel_id}:{current.channel_epoch}:cursor:{current.producer_cursor}:"
            f"frame:{next_frame}"
        )
        wait = ProducerWaitTicketV1(
            channel_id, current.channel_epoch, None, None, None, None, None,
            next_frame, ProducerWaitPredicateV1.FREE_SLOT,
            current.producer_cursor, attempt_id,
        )
        fact = ProducerTransitionFactV1(
            "BACKPRESSURE", ProducerTransitionCategoryV1.NOT_READY,
            channel_id, current.channel_epoch, None, None, None, None, attempt_id,
        )
        return ProducerReserveResultV1(
            ProducerTransitionCategoryV1.NOT_READY, current, None, wait,
            ProducerIssuedLeaseRegistryV1(None, ()), (fact,),
        )

    slot = current.slots[chosen]
    if current.producer_frame_watermark == U64_MAX:
        _fail("CH013", "producer_frame_watermark", "producer frame counter would overflow u64")
    if slot.slot_epoch == U64_MAX:
        _fail("CH013", f"slots[{chosen}].slot_epoch", "slot epoch counter would overflow u64")
    frame_sequence = current.producer_frame_watermark + 1
    slot_epoch = slot.slot_epoch + 1
    lease_id = (
        f"lease:{channel_id}:{current.channel_epoch}:slot:{chosen}:"
        f"epoch:{slot_epoch}:frame:{frame_sequence}"
    )
    provisional = ProducerLeaseV1(
        channel_id, current.channel_epoch, chosen, slot.resource_id,
        slot.allocation_id, slot.allocation_generation, slot_epoch,
        frame_sequence, lease_id, "0" * 64,
    )
    lease = ProducerLeaseV1(
        provisional.channel_id, provisional.channel_epoch, provisional.slot_index,
        provisional.resource_id, provisional.allocation_id, provisional.allocation_generation,
        provisional.slot_epoch, provisional.frame_sequence, provisional.lease_id,
        _lease_digest(provisional),
    )
    slots = list(current.slots)
    slots[chosen] = _slot_copy(
        slot, state=SlotStateV1.PRODUCER_RESERVED, slot_epoch=slot_epoch,
        frame_sequence=frame_sequence, completion_sequence=None,
        publication_sequence=None, acquired_once=False,
    )
    updated = _snapshot_copy(
        current, slots=tuple(slots), producer_cursor=chosen,
        producer_frame_watermark=frame_sequence, active_producer_slot_index=chosen,
    )
    fact = ProducerTransitionFactV1(
        "RESERVE", ProducerTransitionCategoryV1.READY, channel_id,
        current.channel_epoch, chosen, slot_epoch, frame_sequence, lease_id, None,
    )
    return ProducerReserveResultV1(
        ProducerTransitionCategoryV1.READY, updated, lease, None,
        ProducerIssuedLeaseRegistryV1(lease, ()), (fact,),
    )


def producer_abort_v1(
    snapshot: object,
    lease: object,
    registry: object,
) -> ProducerAbortResultV1:
    """Purely abort one exact issued, still-reserved and unsubmitted producer lease."""
    if type(snapshot) is not ChannelSnapshotV1:
        _fail("CH015", "snapshot", "must be an exact ChannelSnapshotV1")
    if type(snapshot.lifecycle) is not ChannelLifecycleV1:
        _fail("CH015", "lifecycle", "must be an exact ChannelLifecycleV1")
    if snapshot.lifecycle is ChannelLifecycleV1.CLOSED or snapshot.lifecycle is ChannelLifecycleV1.FAILED:
        _fail("CH004", "lifecycle", "producer abort is not permitted after CLOSED or FAILED")
    current = _validate_transition_snapshot(snapshot, allow_draining_reserved=True)
    if current.lifecycle not in {ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING}:
        _fail("CH004", "lifecycle", "producer abort requires OPEN or DRAINING")

    issued_registry = _validate_registry_shape(registry)
    if type(lease) is not ProducerLeaseV1 or issued_registry.issued_lease is not lease:
        _fail("CH006", "lease", "must be the identical issued ProducerLeaseV1 object")
    try:
        _validate_lease_shape(lease)
    except (TypeError, AttributeError):
        _fail("CH006", "lease", "issued lease shape is invalid")
    if lease.lease_digest != _lease_digest(lease):
        _fail("CH006", "lease_digest", "issued lease digest does not match exact bound fields")
    index = lease.slot_index
    slot = current.slots[index]
    expected = (
        _channel_identity(current), current.channel_epoch, index, slot.resource_id,
        slot.allocation_id, slot.allocation_generation, slot.slot_epoch,
        slot.frame_sequence, current.active_producer_slot_index,
    )
    observed = (
        lease.channel_id, lease.channel_epoch, lease.slot_index, lease.resource_id,
        lease.allocation_id, lease.allocation_generation, lease.slot_epoch,
        lease.frame_sequence, lease.slot_index,
    )
    if slot.state is not SlotStateV1.PRODUCER_RESERVED or expected != observed:
        _fail("CH006", "lease", "issued lease is stale or does not bind the active reserved slot")

    freed = _slot_copy(
        slot, state=SlotStateV1.FREE, frame_sequence=None,
        completion_sequence=None, publication_sequence=None, acquired_once=False,
    )
    slots = list(current.slots)
    slots[index] = freed
    updated = _snapshot_copy(current, slots=tuple(slots), active_producer_slot_index=None)
    ended = ProducerIssuedLeaseRegistryV1(
        None, issued_registry.terminal_aborted_frames + (lease.frame_sequence,)
    )
    fact = ProducerTransitionFactV1(
        "ABORT", ProducerTransitionCategoryV1.READY, lease.channel_id,
        lease.channel_epoch, lease.slot_index, lease.slot_epoch,
        lease.frame_sequence, lease.lease_id, None,
    )
    return ProducerAbortResultV1(updated, ended, (fact,))


__all__ = (
    "CHANNEL_TRANSITION_DIAGNOSTIC_CODES_V1",
    "ProducerAbortResultV1",
    "ProducerIssuedLeaseRegistryV1",
    "ProducerLeaseV1",
    "ProducerReserveResultV1",
    "ProducerTransitionCategoryV1",
    "ProducerTransitionDiagnosticV1",
    "ProducerTransitionFactV1",
    "ProducerTransitionValidationErrorV1",
    "ProducerWaitPredicateV1",
    "ProducerWaitTicketV1",
    "producer_abort_v1",
    "producer_reserve_v1",
)
