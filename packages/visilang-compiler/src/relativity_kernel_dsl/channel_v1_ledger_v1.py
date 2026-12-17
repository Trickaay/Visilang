"""ChannelV1 Slice 12 immutable replay ledger and fact-derived telemetry.

This module is a pure recording reducer.  It observes no adapter, clock, mutable
counter, or transient operation result.  Its only enabled input is the complete
ordered immutable fact/history/snapshot evidence retained by one recording
machine.  Physical timing, overlap, residency, hidden copies, and performance
remain explicit nonclaims.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, fields, replace
from enum import Enum
import hashlib
import json

from .channel_v1 import ChannelBindingSetV1
from .channel_v1_recording_v1 import (
    ChannelAcquireNotReadyFactV1,
    ChannelCompletionDispositionV1,
    ChannelConsumerAcquireFactV1,
    ChannelConsumerReleaseFactV1,
    ChannelCursorSkippedPublicationFactV1,
    ChannelLifecycleFactV1,
    ChannelProducerCompletedFactV1,
    ChannelProducerFailedFactV1,
    ChannelPublicationDroppedFactV1,
    ChannelPublicationFactV1,
    ChannelPublicationHistoryEntryV1,
    ChannelRecordingMachineV1,
    ChannelShutdownDroppedFactV1,
    ChannelSlotPoisonedFactV1,
    ChannelSubmitFactV1,
    ChannelSucceededStaleFactV1,
    ChannelWaitResolvedFactV1,
    ChannelZeroCompletedFactV1,
)
from .channel_v1_state_v1 import (
    ChannelLifecycleV1,
    ChannelSnapshotV1,
    SlotSnapshotV1,
    SlotStateV1,
    initial_channel_snapshot_v1,
    validate_channel_snapshot_v1,
)
from .channel_v1_transitions_v1 import (
    ProducerTransitionCategoryV1,
    ProducerTransitionFactV1,
)
from .resource_model_recording_arena_v1 import ZeroResourceTransitionFactV1
from .resource_model_v1 import U64_MAX

SCHEMA_CHANNEL_TELEMETRY_V1 = "relativity.channel.telemetry/v1"
CHANNEL_LEDGER_DIAGNOSTIC_CODES_V1 = ("CH018",)
_TIMING_REASON = "NO_RETAINED_TIMING_FACTS"


@dataclass(frozen=True, slots=True)
class ChannelLedgerDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code != "CH018":
            raise TypeError("ledger diagnostic code must be exact CH018")
        if type(self.path) is not str or not self.path or type(self.message) is not str or not self.message:
            raise TypeError("ledger diagnostic path/message must be exact nonempty strings")


class ChannelLedgerValidationErrorV1(ValueError):
    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ChannelLedgerDiagnosticV1) -> None:
        if type(diagnostic) is not ChannelLedgerDiagnosticV1:
            raise TypeError("diagnostic must be exact ChannelLedgerDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen ledger validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class ChannelLedgerFactV1:
    fact_id: int
    kind: str
    source_type: str
    channel_id: str
    channel_epoch: int
    payload: tuple[tuple[str, object], ...]
    references: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class ChannelTelemetryLedgerV1:
    channel_id: str
    channel_epoch: int
    binding_set: ChannelBindingSetV1
    facts: tuple[ChannelLedgerFactV1, ...]
    final_snapshot: ChannelSnapshotV1
    publication_history: tuple[ChannelPublicationHistoryEntryV1, ...]
    current_publication: ChannelPublicationHistoryEntryV1 | None
    producer_cursor: int
    consumer_cursor: int


@dataclass(frozen=True, slots=True)
class ChannelTelemetryV1:
    schema: str
    enabled: bool
    channel_id: str | None
    channel_epoch: int | None
    frames_reserved: int
    frames_aborted: int
    frames_failed_clean: int
    frames_failed_poisoned: int
    frames_stale: int
    submissions: int
    completions: int
    publications: int
    deliveries: int
    drops_supersession: int
    drops_shutdown: int
    skips: int
    reserve_not_ready: int
    acquire_not_ready: int
    waits_ready: int
    waits_not_ready: int
    waits_timed_out: int
    poison_events: int
    lifecycle_transitions: int
    retired_slots: int
    peak_occupied_slots: int | None
    peak_inflight_slots: int | None
    peak_held_slots: int | None
    final_slot_states: tuple[str, ...]
    final_counter_watermarks: tuple[int, int, int, int, int, int]
    semantic_zero_noops: int
    semantic_submissions: int
    semantic_completions: int
    runtime_operations: int
    runtime_copy_legs: int
    runtime_handoffs: int
    timing_duration_ns: None
    timing_unavailable_reason: str | None


@dataclass(frozen=True, slots=True)
class ChannelTelemetryEvidenceV1:
    ledger: ChannelTelemetryLedgerV1
    telemetry: ChannelTelemetryV1
    canonical_sha256: str


def _fail(path: str, message: str) -> None:
    raise ChannelLedgerValidationErrorV1(ChannelLedgerDiagnosticV1("CH018", path, message))


def _guard(path: str, call):
    try:
        return call()
    except ChannelLedgerValidationErrorV1:
        raise
    except Exception:
        _fail(path, "malformed, mutable, forged, or throwing ChannelV1 ledger evidence")


def _text(value: object, path: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        _fail(path, "must be an exact nonempty NUL-free string")
    return value


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int or not (1 if positive else 0) <= value <= U64_MAX:
        _fail(path, "must be an exact u64 integer")
    return value


def _add(value: int, amount: int, path: str) -> int:
    if value > U64_MAX - amount:
        _fail(path, "u64 telemetry total overflow")
    return value + amount


def _frozen(value: object, path: str) -> object:
    if value is None or type(value) in {str, int, bool}:
        return value
    if isinstance(value, Enum):
        if type(value).__module__.startswith("relativity_kernel_dsl"):
            return value.value
        _fail(path, "foreign enum in fact payload")
    if type(value) is tuple:
        return tuple(_frozen(item, f"{path}[]") for item in value)
    if hasattr(type(value), "__dataclass_fields__"):
        params = getattr(type(value), "__dataclass_params__", None)
        slots = getattr(type(value), "__slots__", None)
        if params is None or not params.frozen or slots is None or hasattr(value, "__dict__"):
            _fail(path, "nested evidence must be frozen and slotted")
        return tuple((field.name, _frozen(getattr(value, field.name), f"{path}.{field.name}")) for field in fields(type(value)))
    _fail(path, "fact payload contains a noncanonical mutable or foreign value")


_FACT_TYPES = {
    ProducerTransitionFactV1,
    ChannelSubmitFactV1,
    ZeroResourceTransitionFactV1,
    ChannelZeroCompletedFactV1,
    ChannelProducerCompletedFactV1,
    ChannelProducerFailedFactV1,
    ChannelSlotPoisonedFactV1,
    ChannelPublicationDroppedFactV1,
    ChannelPublicationFactV1,
    ChannelSucceededStaleFactV1,
    ChannelCursorSkippedPublicationFactV1,
    ChannelConsumerAcquireFactV1,
    ChannelConsumerReleaseFactV1,
    ChannelLifecycleFactV1,
    ChannelShutdownDroppedFactV1,
    ChannelAcquireNotReadyFactV1,
    ChannelWaitResolvedFactV1,
}
_REFERENCE_NAMES = {
    "allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence",
    "publication_sequence", "superseding_frame_sequence", "superseding_publication_sequence",
    "previous_consumer_cursor", "acquired_publication_sequence", "lease_id", "map_lease_id",
    "operation_id", "token_digest", "submission_digest", "lease_digest", "start", "end",
    "reason", "backing_publication_sequence", "attempt_id", "resource_id",
    "observed_state_revision", "after_publication_sequence", "observed_publication_sequence",
    "ticket_type", "ticket_id", "ticket_digest", "result", "diagnostic_code",
}


def _normalize_fact(source: object, fact_id: int, channel_id: str, channel_epoch: int) -> ChannelLedgerFactV1:
    path = f"facts[{fact_id - 1}]"
    if type(source) not in _FACT_TYPES:
        _fail(path, "must be one exact closed ChannelV1 machine fact class")
    raw = tuple((field.name, _frozen(getattr(source, field.name), f"{path}.{field.name}")) for field in fields(type(source)))
    values = dict(raw)
    kind = values.get("kind")
    if type(kind) is not str or not kind:
        _fail(f"{path}.kind", "must be an exact nonempty fact kind")
    observed_id = values.get("channel_id", channel_id)
    observed_epoch = values.get("channel_epoch", channel_epoch)
    if observed_id != channel_id or observed_epoch != channel_epoch:
        _fail(path, "fact belongs to a foreign channel id or epoch")
    refs = tuple((name, value) for name, value in raw if name in _REFERENCE_NAMES and value is not None)
    return ChannelLedgerFactV1(fact_id, kind, type(source).__name__, channel_id, channel_epoch, raw, refs)


def _slot_copy(slot: SlotSnapshotV1, **changes: object) -> SlotSnapshotV1:
    values = {field.name: getattr(slot, field.name) for field in fields(SlotSnapshotV1)}
    values.update(changes)
    return SlotSnapshotV1(**values)


def _snapshot_copy(snapshot: ChannelSnapshotV1, **changes: object) -> ChannelSnapshotV1:
    values = {field.name: getattr(snapshot, field.name) for field in fields(ChannelSnapshotV1)}
    values.update(changes)
    return ChannelSnapshotV1(**values)


def _payload(fact: ChannelLedgerFactV1) -> dict[str, object]:
    if type(fact.payload) is not tuple:
        _fail("fact.payload", "must be an exact immutable tuple")
    result: dict[str, object] = {}
    for item in fact.payload:
        if type(item) is not tuple or len(item) != 2 or type(item[0]) is not str or item[0] in result:
            _fail("fact.payload", "must contain unique exact name/value pairs")
        result[item[0]] = item[1]
    return result


def _clear_slot(slot: SlotSnapshotV1, state: SlotStateV1 = SlotStateV1.FREE) -> SlotSnapshotV1:
    return _slot_copy(slot, state=state, frame_sequence=None, completion_sequence=None,
                      publication_sequence=None, acquired_once=False)


def _state_revision(snapshot: ChannelSnapshotV1) -> str:
    payload = tuple(getattr(snapshot, field.name) for field in fields(ChannelSnapshotV1))
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _digest(value: object, path: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        _fail(path, "must be one exact lowercase SHA-256 digest")
    return value


def _replay(ledger: ChannelTelemetryLedgerV1, *, trace: bool = False):
    state = initial_channel_snapshot_v1(ledger.binding_set)
    snapshots: list[ChannelSnapshotV1] = [state]
    pending_completion: dict[int, tuple[int, int, str]] = {}
    completed_stale: set[tuple[int, int, int]] = set()
    zero_pending = False
    publication_ids: set[int] = set()
    acquired_ids: set[int] = set()
    dropped_ids: set[int] = set()
    skipped_ids: set[int] = set()
    shutdown_ids: set[int] = set()

    for index, fact in enumerate(ledger.facts):
        path = f"ledger.facts[{index}]"
        if type(fact) is not ChannelLedgerFactV1:
            _fail(path, "must be an exact ChannelLedgerFactV1")
        if _u64(fact.fact_id, f"{path}.fact_id", positive=True) != index + 1:
            _fail(f"{path}.fact_id", "fact ids must be contiguous, unique, and ordered from one")
        if _text(fact.channel_id, f"{path}.channel_id") != ledger.channel_id or _u64(
            fact.channel_epoch, f"{path}.channel_epoch", positive=True
        ) != ledger.channel_epoch:
            _fail(path, "fact is foreign to the ledger channel epoch")
        if type(fact.source_type) is not str or type(fact.kind) is not str:
            _fail(path, "fact type/kind must be exact strings")
        values = _payload(fact)
        kind = fact.kind
        slot_value = values.get("slot_index")
        slot_index = slot_value if type(slot_value) is int and 0 <= slot_value < 3 else None

        if kind == "RESERVE":
            if values.get("category") != ProducerTransitionCategoryV1.READY.value or slot_index is None:
                _fail(path, "RESERVE has malformed category or slot")
            slot = state.slots[slot_index]
            frame = _u64(values.get("frame_sequence"), f"{path}.frame_sequence", positive=True)
            epoch = _u64(values.get("slot_epoch"), f"{path}.slot_epoch", positive=True)
            expected = next((i for i in ((state.producer_cursor + n) % 3 for n in (1, 2, 3))
                             if state.slots[i].state is SlotStateV1.FREE), None)
            if state.lifecycle is not ChannelLifecycleV1.OPEN or expected != slot_index or frame != state.producer_frame_watermark + 1 or epoch != slot.slot_epoch + 1:
                _fail(path, "RESERVE contradicts replay state")
            slots = list(state.slots)
            slots[slot_index] = _slot_copy(slot, state=SlotStateV1.PRODUCER_RESERVED,
                slot_epoch=epoch, frame_sequence=frame, completion_sequence=None,
                publication_sequence=None, acquired_once=False)
            state = _snapshot_copy(state, slots=tuple(slots), producer_cursor=slot_index,
                producer_frame_watermark=frame, active_producer_slot_index=slot_index)
        elif kind == "BACKPRESSURE":
            if values.get("category") != ProducerTransitionCategoryV1.NOT_READY.value or any(
                slot.state is SlotStateV1.FREE for slot in state.slots
            ) or state.active_producer_slot_index is not None:
                _fail(path, "BACKPRESSURE contradicts replay availability")
        elif kind == "ABORT":
            if slot_index is None or state.active_producer_slot_index != slot_index or state.slots[slot_index].state is not SlotStateV1.PRODUCER_RESERVED:
                _fail(path, "ABORT does not bind the active reservation")
            slot = state.slots[slot_index]
            if (values.get("slot_epoch"), values.get("frame_sequence")) != (slot.slot_epoch, slot.frame_sequence):
                _fail(path, "ABORT identity disagrees with reserved slot")
            slots = list(state.slots); slots[slot_index] = _clear_slot(slot)
            state = _snapshot_copy(state, slots=tuple(slots), active_producer_slot_index=None)
        elif kind == "SUBMIT":
            if slot_index is None or state.active_producer_slot_index != slot_index or state.slots[slot_index].state is not SlotStateV1.PRODUCER_RESERVED:
                _fail(path, "SUBMIT does not bind the active reservation")
            slot = state.slots[slot_index]
            if (values.get("slot_epoch"), values.get("frame_sequence"), values.get("allocation_generation")) != (slot.slot_epoch, slot.frame_sequence, slot.allocation_generation):
                _fail(path, "SUBMIT generation/epoch/frame disagrees with slot")
            for name in ("operation_id", "token_digest", "submission_digest", "lease_id"):
                _text(values.get(name), f"{path}.{name}")
            slots = list(state.slots); slots[slot_index] = _slot_copy(slot, state=SlotStateV1.IN_FLIGHT)
            state = _snapshot_copy(state, slots=tuple(slots), active_producer_slot_index=None)
        elif kind == "ZERO_NOOP":
            if state.active_producer_slot_index is None or values.get("operation_kind") != "SUBMIT" or values.get("byte_count") != 0:
                _fail(path, "ZERO_NOOP must settle one active semantic reservation")
            zero_pending = True
        elif kind in {"ZERO_COMPLETED", "PRODUCER_COMPLETED", "PRODUCER_FAILED"}:
            if slot_index is None:
                _fail(path, "completion requires one exact slot")
            slot = state.slots[slot_index]
            expected_state = SlotStateV1.PRODUCER_RESERVED if kind == "ZERO_COMPLETED" else SlotStateV1.IN_FLIGHT
            if slot.state is not expected_state or values.get("frame_sequence") != slot.frame_sequence or values.get("slot_epoch") != slot.slot_epoch:
                _fail(path, "completion does not bind one active producer frame")
            completion = _u64(values.get("completion_sequence"), f"{path}.completion_sequence", positive=True)
            if completion != state.completion_watermark + 1:
                _fail(path, "completion sequence is not callback-contiguous")
            disposition = values.get("disposition")
            if kind == "ZERO_COMPLETED":
                if not zero_pending:
                    _fail(path, "ZERO_COMPLETED is missing its ZERO_NOOP evidence")
                zero_pending = False
                if disposition == ChannelCompletionDispositionV1.SUCCEEDED_STALE.value:
                    slots = list(state.slots); slots[slot_index] = _clear_slot(slot)
                    state = _snapshot_copy(state, slots=tuple(slots), active_producer_slot_index=None,
                                           completion_watermark=completion)
                    completed_stale.add((slot_index, slot.frame_sequence, completion))
                elif disposition == ChannelCompletionDispositionV1.PUBLISHED.value:
                    # The machine commits ZERO_COMPLETED and PUBLICATION atomically.
                    # Replay uses IN_FLIGHT only as a valid internal bridge; telemetry
                    # still classifies this as semantic and never as a runtime submit.
                    slots = list(state.slots)
                    slots[slot_index] = _slot_copy(slot, state=SlotStateV1.IN_FLIGHT)
                    state = _snapshot_copy(state, slots=tuple(slots),
                                           active_producer_slot_index=None,
                                           completion_watermark=completion)
                    pending_completion[slot_index] = (slot.frame_sequence, completion, disposition)
                else:
                    _fail(path, "zero completion disposition is invalid")
            elif kind == "PRODUCER_COMPLETED":
                for name in ("token_digest", "submission_digest"):
                    _text(values.get(name), f"{path}.{name}")
                if disposition == ChannelCompletionDispositionV1.SUCCEEDED_STALE.value:
                    slots = list(state.slots); slots[slot_index] = _clear_slot(slot)
                    state = _snapshot_copy(state, slots=tuple(slots), completion_watermark=completion)
                    completed_stale.add((slot_index, slot.frame_sequence, completion))
                elif disposition == ChannelCompletionDispositionV1.PUBLISHED.value:
                    state = _snapshot_copy(state, completion_watermark=completion)
                    pending_completion[slot_index] = (slot.frame_sequence, completion, disposition)
                else:
                    _fail(path, "successful completion disposition is invalid")
            else:
                poisoned = disposition == ChannelCompletionDispositionV1.FAILED_POISONED.value
                clean = disposition == ChannelCompletionDispositionV1.FAILED_CLEAN.value
                if not (poisoned or clean):
                    _fail(path, "failure disposition is invalid")
                state = _snapshot_copy(state, completion_watermark=completion)
                if clean:
                    slots = list(state.slots); slots[slot_index] = _clear_slot(slot)
                    state = _snapshot_copy(state, slots=tuple(slots))
                else:
                    pending_completion[slot_index] = (slot.frame_sequence, completion, disposition)
        elif kind == "SLOT_POISONED":
            if slot_index is None or slot_index not in pending_completion or state.slots[slot_index].state is not SlotStateV1.IN_FLIGHT:
                _fail(path, "poison does not follow one poisoned terminal completion")
            frame, completion, disposition = pending_completion.pop(slot_index)
            if disposition != ChannelCompletionDispositionV1.FAILED_POISONED.value or (values.get("frame_sequence"), values.get("completion_sequence")) != (frame, completion):
                _fail(path, "poison identity disagrees with terminal failure")
            if values.get("start") != 0 or type(values.get("end")) is not int or values.get("end") <= 0 or values.get("reason") != "GPU_COMPLETION_FAILURE":
                _fail(path, "poison range/reason is malformed")
            slots = list(state.slots); slots[slot_index] = _clear_slot(state.slots[slot_index], SlotStateV1.POISONED)
            state = _snapshot_copy(state, slots=tuple(slots))
        elif kind == "SUCCEEDED_STALE":
            key = (slot_index, values.get("frame_sequence"), values.get("completion_sequence"))
            if key not in completed_stale:
                _fail(path, "stale classifier lacks its exact successful completion")
            completed_stale.remove(key)
        elif kind == "PUBLICATION_DROPPED":
            publication = _u64(values.get("publication_sequence"), f"{path}.publication_sequence", positive=True)
            if publication in dropped_ids or slot_index is None:
                _fail(path, "drop publication identity is duplicate or malformed")
            slot = state.slots[slot_index]
            if slot.state is not SlotStateV1.CURRENT or slot.publication_sequence != publication or slot.acquired_once:
                _fail(path, "drop does not classify current unacquired publication")
            if values.get("superseding_publication_sequence") != state.publication_watermark + 1:
                _fail(path, "drop superseding identity is not the next publication")
            dropped_ids.add(publication)
            state = _snapshot_copy(state, dropped_count=_add(state.dropped_count, 1, "dropped_count"))
        elif kind == "PUBLICATION":
            if slot_index is None or slot_index not in pending_completion:
                _fail(path, "publication lacks its exact terminal success")
            frame, completion, disposition = pending_completion.pop(slot_index)
            publication = _u64(values.get("publication_sequence"), f"{path}.publication_sequence", positive=True)
            if disposition != ChannelCompletionDispositionV1.PUBLISHED.value or publication != state.publication_watermark + 1 or (values.get("frame_sequence"), values.get("completion_sequence")) != (frame, completion):
                _fail(path, "publication sequence/frame/completion is inconsistent")
            slots = list(state.slots)
            old_index = state.current_slot_index
            if old_index is not None and old_index != slot_index:
                old = slots[old_index]
                if old.state is SlotStateV1.CURRENT:
                    slots[old_index] = _clear_slot(old)
                elif old.state is SlotStateV1.CONSUMER_HELD_CURRENT:
                    slots[old_index] = _slot_copy(old, state=SlotStateV1.CONSUMER_HELD_SUPERSEDED)
                else:
                    _fail(path, "publication found an impossible previous current state")
            target = slots[slot_index]
            slots[slot_index] = _slot_copy(target, state=SlotStateV1.CURRENT,
                completion_sequence=completion, publication_sequence=publication, acquired_once=False)
            state = _snapshot_copy(state, slots=tuple(slots), publication_watermark=publication,
                                   current_slot_index=slot_index)
            publication_ids.add(publication)
        elif kind == "CURSOR_SKIPPED_PUBLICATION":
            publication = _u64(values.get("publication_sequence"), f"{path}.publication_sequence", positive=True)
            if publication not in publication_ids or publication in skipped_ids or values.get("previous_consumer_cursor") != state.consumer_cursor or not state.consumer_cursor < publication < values.get("acquired_publication_sequence", -1):
                _fail(path, "skip does not describe an exact unclassified cursor gap")
            skipped_ids.add(publication)
            state = _snapshot_copy(state, skipped_count=_add(state.skipped_count, 1, "skipped_count"))
        elif kind == "CONSUMER_ACQUIRE":
            publication = _u64(values.get("publication_sequence"), f"{path}.publication_sequence", positive=True)
            if publication not in publication_ids or publication in acquired_ids or slot_index is None or state.active_consumer_slot_index is not None:
                _fail(path, "acquire publication is duplicate, foreign, or conflicts with a hold")
            slot = state.slots[slot_index]
            if slot.state is not SlotStateV1.CURRENT or slot.publication_sequence != publication or slot.acquired_once or publication <= state.consumer_cursor:
                _fail(path, "acquire contradicts current publication/cursor state")
            expected_skips = {p for p in publication_ids if state.consumer_cursor < p < publication and p not in acquired_ids}
            if not expected_skips.issubset(skipped_ids):
                _fail(path, "acquire is missing cursor-skip evidence")
            slots = list(state.slots); slots[slot_index] = _slot_copy(slot, state=SlotStateV1.CONSUMER_HELD_CURRENT, acquired_once=True)
            state = _snapshot_copy(state, slots=tuple(slots), active_consumer_slot_index=slot_index,
                                   consumer_cursor=publication)
            acquired_ids.add(publication)
        elif kind == "CONSUMER_RELEASE":
            publication = values.get("publication_sequence")
            if slot_index is None or state.active_consumer_slot_index != slot_index:
                _fail(path, "release lacks the active consumer hold")
            slot = state.slots[slot_index]
            released = values.get("released_state")
            if slot.publication_sequence != publication or released not in {SlotStateV1.CURRENT.value, SlotStateV1.FREE.value}:
                _fail(path, "release identity/state is malformed")
            expected = SlotStateV1.CURRENT.value if slot.state is SlotStateV1.CONSUMER_HELD_CURRENT else SlotStateV1.FREE.value
            if released != expected:
                _fail(path, "release state contradicts held current/superseded state")
            slots = list(state.slots)
            slots[slot_index] = (_slot_copy(slot, state=SlotStateV1.CURRENT, acquired_once=True)
                                 if released == SlotStateV1.CURRENT.value else _clear_slot(slot))
            state = _snapshot_copy(state, slots=tuple(slots), active_consumer_slot_index=None)
        elif kind == "ACQUIRE_NOT_READY":
            if (
                values.get("predicate") != "NEW_CURRENT_PUBLICATION"
                or values.get("after_publication_sequence") != state.consumer_cursor
                or values.get("observed_publication_sequence") != state.publication_watermark
                or values.get("diagnostic_code") != "CH010"
                or values.get("reason") not in {
                    "NO_CURRENT_PUBLICATION", "ACTIVE_CONSUMER_HOLD",
                    "CURRENT_ALREADY_ACQUIRED", "MAP_NOT_READY",
                }
            ):
                _fail(path, "acquire-not-ready observation contradicts replay state")
            _digest(values.get("observed_state_revision"), f"{path}.observed_state_revision")
            if values.get("observed_state_revision") != _state_revision(state):
                _fail(path, "acquire-not-ready revision does not bind replay state")
            _text(values.get("attempt_id"), f"{path}.attempt_id")
        elif kind == "WAIT_RESOLVED":
            if (
                values.get("predicate") not in {"FREE_SLOT", "NEW_PUBLICATION", "DRAINED"}
                or values.get("result") not in {"READY", "NOT_READY", "TIMED_OUT"}
                or values.get("duration_ns") is not None
                or values.get("duration_unavailable_reason") != "INJECTED_OUTCOME_NO_CLOCK"
            ):
                _fail(path, "wait observation has malformed predicate/result/duration evidence")
            for name in ("ticket_type", "ticket_id"):
                _text(values.get(name), f"{path}.{name}")
            _digest(values.get("ticket_digest"), f"{path}.ticket_digest")
            _digest(values.get("observed_state_revision"), f"{path}.observed_state_revision")
            if values.get("observed_state_revision") != _state_revision(state):
                _fail(path, "wait observation revision does not bind replay state")
        elif kind == "BEGIN_CLOSE":
            if state.lifecycle is not ChannelLifecycleV1.OPEN or values.get("previous") != "OPEN" or values.get("current") != "DRAINING":
                _fail(path, "BEGIN_CLOSE contradicts lifecycle state")
            state = _snapshot_copy(state, lifecycle=ChannelLifecycleV1.DRAINING)
        elif kind == "SHUTDOWN_DROPPED":
            publication = _u64(values.get("publication_sequence"), f"{path}.publication_sequence", positive=True)
            if publication not in publication_ids or publication in shutdown_ids or slot_index != state.current_slot_index or state.slots[slot_index].acquired_once:
                _fail(path, "shutdown drop does not bind current unacquired publication")
            shutdown_ids.add(publication)
        elif kind == "CLOSED":
            if state.lifecycle is not ChannelLifecycleV1.DRAINING or values.get("previous") != "DRAINING" or values.get("current") != "CLOSED":
                _fail(path, "CLOSED contradicts lifecycle state")
            if any(slot.state in {SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT,
                SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED} for slot in state.slots):
                _fail(path, "CLOSED cannot retire busy slots")
            if state.current_slot_index is not None:
                current = state.slots[state.current_slot_index]
                if not current.acquired_once and current.publication_sequence not in shutdown_ids:
                    _fail(path, "unacquired current publication lacks shutdown-drop evidence")
            slots = tuple(_clear_slot(slot, SlotStateV1.RETIRED) for slot in state.slots)
            state = _snapshot_copy(state, slots=slots, current_slot_index=None,
                active_producer_slot_index=None, active_consumer_slot_index=None,
                lifecycle=ChannelLifecycleV1.CLOSED)
        else:
            _fail(path, "fact kind is not in the closed ChannelV1 ledger vocabulary")
        snapshots.append(state)

    if pending_completion or completed_stale or zero_pending:
        _fail("ledger.facts", "ledger ends with an unterminated completion classification")
    return (state, tuple(snapshots)) if trace else state


def _validate_ledger(value: object) -> ChannelTelemetryLedgerV1:
    if type(value) is not ChannelTelemetryLedgerV1:
        _fail("ledger", "must be an exact ChannelTelemetryLedgerV1")
    ledger = value
    _text(ledger.channel_id, "ledger.channel_id")
    _u64(ledger.channel_epoch, "ledger.channel_epoch", positive=True)
    if type(ledger.binding_set) is not ChannelBindingSetV1:
        _fail("ledger.binding_set", "must be an exact ChannelBindingSetV1")
    if ledger.channel_id != ledger.final_snapshot.descriptor_sha256 or ledger.channel_epoch != ledger.final_snapshot.channel_epoch:
        _fail("ledger", "channel id/epoch must exactly bind the final snapshot")
    if type(ledger.facts) is not tuple or type(ledger.publication_history) is not tuple:
        _fail("ledger", "facts/history must be exact immutable tuples")
    validate_channel_snapshot_v1(ledger.final_snapshot, ledger.binding_set)
    replayed = _replay(ledger)
    if replayed != ledger.final_snapshot:
        _fail("ledger.final_snapshot", "must exactly equal independent replay from canonical initial snapshot")
    if ledger.producer_cursor != replayed.producer_cursor or ledger.consumer_cursor != replayed.consumer_cursor:
        _fail("ledger.cursors", "must exactly equal replayed final cursors")
    publications = tuple(f for f in ledger.facts if f.kind == "PUBLICATION")
    if len(ledger.publication_history) != replayed.publication_watermark or len(publications) != len(ledger.publication_history):
        _fail("ledger.publication_history", "must completely cover every publication fact")
    for index, entry in enumerate(ledger.publication_history):
        if type(entry) is not ChannelPublicationHistoryEntryV1:
            _fail(f"ledger.publication_history[{index}]", "must be exact immutable publication evidence")
        fact = _payload(publications[index])
        if (entry.channel_id, entry.channel_epoch, entry.slot_index, entry.frame_sequence,
            entry.completion_sequence, entry.publication_sequence) != (
            ledger.channel_id, ledger.channel_epoch, fact.get("slot_index"), fact.get("frame_sequence"),
            fact.get("completion_sequence"), fact.get("publication_sequence")):
            _fail(f"ledger.publication_history[{index}]", "history identity disagrees with publication fact")
    expected_current = None if replayed.current_slot_index is None else ledger.publication_history[-1]
    if ledger.current_publication != expected_current:
        _fail("ledger.current_publication", "must exactly identify replayed current publication")
    return ledger


def validate_channel_telemetry_ledger_v1(value: object) -> ChannelTelemetryLedgerV1:
    return _guard("ledger", lambda: _validate_ledger(value))


def replay_channel_telemetry_ledger_v1(value: object) -> ChannelSnapshotV1:
    ledger = validate_channel_telemetry_ledger_v1(value)
    return _replay(ledger)


def build_channel_telemetry_ledger_v1(machine: object) -> ChannelTelemetryLedgerV1:
    def build() -> ChannelTelemetryLedgerV1:
        if type(machine) is not ChannelRecordingMachineV1:
            _fail("machine", "must be an exact ChannelRecordingMachineV1")
        channel_id = machine.snapshot.descriptor_sha256
        epoch = machine.snapshot.channel_epoch
        facts = tuple(_normalize_fact(item, index + 1, channel_id, epoch)
                      for index, item in enumerate(machine.ledger))
        history = machine.publication_history
        current = None if machine.snapshot.current_slot_index is None else history[-1]
        ledger = ChannelTelemetryLedgerV1(
            channel_id, epoch, machine.binding_set, facts, machine.snapshot, history,
            current, machine.snapshot.producer_cursor, machine.snapshot.consumer_cursor,
        )
        return _validate_ledger(ledger)
    return _guard("machine", build)


_EMPTY = ChannelTelemetryV1(
    SCHEMA_CHANNEL_TELEMETRY_V1, False, None, None,
    *([0] * 20), None, None, None, (), (0, 0, 0, 0, 0, 0),
    0, 0, 0, 0, 0, 0, None, None,
)


def empty_channel_telemetry_v1() -> ChannelTelemetryV1:
    return _EMPTY


def aggregate_channel_telemetry_v1(ledger: object, *, enabled: bool = True) -> ChannelTelemetryV1:
    if type(enabled) is not bool:
        _fail("enabled", "must be an exact bool")
    if not enabled:
        return _EMPTY
    return _guard("ledger", lambda: _aggregate(validate_channel_telemetry_ledger_v1(ledger)))


def _aggregate(ledger: ChannelTelemetryLedgerV1) -> ChannelTelemetryV1:
    final, snapshots = _replay(ledger, trace=True)
    counts = {
        "reserved": 0, "aborted": 0, "failed_clean": 0, "failed_poisoned": 0,
        "stale": 0, "submissions": 0, "completions": 0, "publications": 0,
        "deliveries": 0, "drop_super": 0, "drop_shutdown": 0, "skips": 0,
        "reserve_nr": 0, "acquire_nr": 0, "wait_ready": 0, "wait_nr": 0,
        "wait_to": 0, "poison": 0, "lifecycle": 0, "zero": 0,
    }
    for fact in ledger.facts:
        values = _payload(fact)
        kind = fact.kind
        key = None
        if kind == "RESERVE": key = "reserved"
        elif kind == "ABORT": key = "aborted"
        elif kind == "BACKPRESSURE": key = "reserve_nr"
        elif kind == "SUBMIT": key = "submissions"
        elif kind == "ZERO_NOOP": key = "zero"
        elif kind == "ZERO_COMPLETED": key = "completions"
        elif kind == "PRODUCER_COMPLETED": key = "completions"
        elif kind == "PRODUCER_FAILED":
            key = "completions"
            failed = "failed_poisoned" if values.get("disposition") == "FAILED_POISONED" else "failed_clean"
            counts[failed] = _add(counts[failed], 1, failed)
        elif kind == "SUCCEEDED_STALE": key = "stale"
        elif kind == "PUBLICATION": key = "publications"
        elif kind == "CONSUMER_ACQUIRE": key = "deliveries"
        elif kind == "PUBLICATION_DROPPED": key = "drop_super"
        elif kind == "SHUTDOWN_DROPPED": key = "drop_shutdown"
        elif kind == "CURSOR_SKIPPED_PUBLICATION": key = "skips"
        elif kind == "SLOT_POISONED": key = "poison"
        elif kind in {"BEGIN_CLOSE", "CLOSED"}: key = "lifecycle"
        elif kind == "ACQUIRE_NOT_READY": key = "acquire_nr"
        elif kind == "WAIT_RESOLVED":
            key = {
                "READY": "wait_ready", "NOT_READY": "wait_nr", "TIMED_OUT": "wait_to",
            }.get(values.get("result"))
        if key is not None:
            counts[key] = _add(counts[key], 1, key)
    occupied = [sum(slot.state not in {SlotStateV1.FREE, SlotStateV1.POISONED, SlotStateV1.RETIRED}
                    for slot in snapshot.slots) for snapshot in snapshots]
    inflight = [sum(slot.state is SlotStateV1.IN_FLIGHT for slot in snapshot.slots) for snapshot in snapshots]
    held = [sum(slot.state in {SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED}
                for slot in snapshot.slots) for snapshot in snapshots]
    zero = counts["zero"]
    wait_count = counts["wait_ready"] + counts["wait_nr"] + counts["wait_to"]
    timing_reason = "INJECTED_OUTCOME_NO_CLOCK" if wait_count else _TIMING_REASON
    telemetry = ChannelTelemetryV1(
        SCHEMA_CHANNEL_TELEMETRY_V1, True, ledger.channel_id, ledger.channel_epoch,
        counts["reserved"], counts["aborted"], counts["failed_clean"], counts["failed_poisoned"],
        counts["stale"], counts["submissions"], counts["completions"], counts["publications"],
        counts["deliveries"], counts["drop_super"], counts["drop_shutdown"], counts["skips"],
        counts["reserve_nr"], counts["acquire_nr"], counts["wait_ready"], counts["wait_nr"],
        counts["wait_to"], counts["poison"], counts["lifecycle"],
        sum(slot.state is SlotStateV1.RETIRED for slot in final.slots),
        max(occupied), max(inflight), max(held), tuple(slot.state.value for slot in final.slots),
        (final.producer_frame_watermark, final.completion_watermark, final.publication_watermark,
         final.consumer_cursor, final.dropped_count, final.skipped_count),
        zero, zero, sum(f.kind == "ZERO_COMPLETED" for f in ledger.facts),
        counts["submissions"] + (counts["completions"] - sum(f.kind == "ZERO_COMPLETED" for f in ledger.facts)),
        0, 0, None, timing_reason,
    )
    return validate_channel_telemetry_v1(telemetry)


def validate_channel_telemetry_v1(value: object) -> ChannelTelemetryV1:
    return _guard("telemetry", lambda: _validate_telemetry(value))


def _validate_telemetry(value: object) -> ChannelTelemetryV1:
    if type(value) is not ChannelTelemetryV1:
        _fail("telemetry", "must be an exact ChannelTelemetryV1")
    telemetry = value
    if telemetry.schema != SCHEMA_CHANNEL_TELEMETRY_V1 or type(telemetry.enabled) is not bool:
        _fail("telemetry", "schema/enabled fields are malformed")
    if not telemetry.enabled:
        if telemetry != _EMPTY:
            _fail("telemetry", "disabled telemetry must equal the exact empty singleton value")
        return telemetry
    _text(telemetry.channel_id, "telemetry.channel_id")
    _u64(telemetry.channel_epoch, "telemetry.channel_epoch", positive=True)
    integer_fields = tuple(field.name for field in fields(ChannelTelemetryV1) if field.name not in {
        "schema", "enabled", "channel_id", "channel_epoch", "peak_occupied_slots",
        "peak_inflight_slots", "peak_held_slots", "final_slot_states", "final_counter_watermarks",
        "timing_duration_ns", "timing_unavailable_reason",
    })
    for name in integer_fields:
        _u64(getattr(telemetry, name), f"telemetry.{name}")
    for name in ("peak_occupied_slots", "peak_inflight_slots", "peak_held_slots"):
        peak = _u64(getattr(telemetry, name), f"telemetry.{name}")
        if peak > 3:
            _fail(f"telemetry.{name}", "slot peak cannot exceed three")
    if type(telemetry.final_slot_states) is not tuple or len(telemetry.final_slot_states) != 3 or any(
        type(item) is not str or item not in {state.value for state in SlotStateV1}
        for item in telemetry.final_slot_states
    ):
        _fail("telemetry.final_slot_states", "must contain exactly three canonical slot states")
    if type(telemetry.final_counter_watermarks) is not tuple or len(telemetry.final_counter_watermarks) != 6:
        _fail("telemetry.final_counter_watermarks", "must contain six exact counters")
    for index, counter in enumerate(telemetry.final_counter_watermarks):
        _u64(counter, f"telemetry.final_counter_watermarks[{index}]")
    if telemetry.timing_duration_ns is not None or telemetry.timing_unavailable_reason not in {
        _TIMING_REASON, "INJECTED_OUTCOME_NO_CLOCK",
    }:
        _fail("telemetry.timing", "unobserved timing must be null with the exact unavailable reason")
    return telemetry


def _telemetry_payload(value: ChannelTelemetryV1) -> dict[str, object]:
    return {field.name: getattr(value, field.name) for field in fields(ChannelTelemetryV1)}


def dump_channel_telemetry_v1(value: object) -> str:
    telemetry = validate_channel_telemetry_v1(value)
    return json.dumps(_telemetry_payload(telemetry), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")) + "\n"


def _ledger_payload(ledger: ChannelTelemetryLedgerV1) -> dict[str, object]:
    return {
        "channel_id": ledger.channel_id,
        "channel_epoch": ledger.channel_epoch,
        "facts": [{field.name: _frozen(getattr(fact, field.name), "fact")
                   for field in fields(ChannelLedgerFactV1)} for fact in ledger.facts],
        "final_snapshot": _frozen(ledger.final_snapshot, "final_snapshot"),
        "publication_history": _frozen(ledger.publication_history, "publication_history"),
        "current_publication": _frozen(ledger.current_publication, "current_publication"),
        "producer_cursor": ledger.producer_cursor,
        "consumer_cursor": ledger.consumer_cursor,
    }


def build_channel_telemetry_evidence_v1(machine: object, *, enabled: bool = True) -> ChannelTelemetryEvidenceV1:
    if type(enabled) is not bool:
        _fail("enabled", "must be an exact bool")
    ledger = build_channel_telemetry_ledger_v1(machine)
    telemetry = aggregate_channel_telemetry_v1(ledger, enabled=enabled)
    payload = {"ledger": _ledger_payload(ledger), "telemetry": _telemetry_payload(telemetry)}
    canonical = json.dumps(payload, ensure_ascii=True, allow_nan=False,
                           sort_keys=True, separators=(",", ":"))
    return ChannelTelemetryEvidenceV1(ledger, telemetry, hashlib.sha256(canonical.encode("utf-8")).hexdigest())


__all__ = (
    "CHANNEL_LEDGER_DIAGNOSTIC_CODES_V1", "SCHEMA_CHANNEL_TELEMETRY_V1",
    "ChannelLedgerDiagnosticV1", "ChannelLedgerFactV1", "ChannelLedgerValidationErrorV1",
    "ChannelTelemetryEvidenceV1", "ChannelTelemetryLedgerV1", "ChannelTelemetryV1",
    "aggregate_channel_telemetry_v1", "build_channel_telemetry_evidence_v1",
    "build_channel_telemetry_ledger_v1", "dump_channel_telemetry_v1",
    "empty_channel_telemetry_v1", "replay_channel_telemetry_ledger_v1",
    "validate_channel_telemetry_ledger_v1", "validate_channel_telemetry_v1",
)
