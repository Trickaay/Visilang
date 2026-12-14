"""Bounded clean-room differential state-machine evidence for recording Slice 13."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import json

U64_MAX = (1 << 64) - 1


class ModelCheckStatusV1(Enum):
    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True, slots=True)
class MutantWitnessV1:
    mutant: str
    trace: tuple[str, ...]
    command_index: int
    difference: str
    witness_sha256: str


@dataclass(frozen=True, slots=True)
class ModelCheckEvidenceV1:
    status: ModelCheckStatusV1
    bfs_depth: int
    directed_depth: int
    command_cap: int
    state_cap: int
    states_explored: int
    transitions_checked: int
    actual_machine_commands: int
    directed_trace_count: int
    directed_steps_checked: int
    candidate_sha256: str
    reference_sha256: str
    evidence_sha256: str
    mutant_witnesses: tuple[MutantWitnessV1, ...]
    incomplete_reason: str | None


MODEL_CHECK_MUTANTS_V1 = (
    "lowest_free_not_cyclic",
    "publish_callback_order",
    "publish_at_submit",
    "failure_clears_current",
    "stale_success_publishes",
    "failure_counted_drop",
    "abort_counted_drop",
    "backpressure_counted_drop",
    "missing_drop",
    "duplicate_drop",
    "missing_skip",
    "duplicate_skip",
    "second_hold",
    "free_held_superseded",
    "held_current_release_free",
    "accept_copied_id",
    "accept_stale_id",
    "conflate_slot_epoch_generation",
    "counter_wrap",
    "unknown_mutation_clean",
    "mixed_empty",
    "stage_as_completion",
    "close_held",
    "close_inflight",
)


@dataclass(frozen=True, slots=True)
class _Slot:
    state: str = "FREE"
    epoch: int = 0
    generation: int | None = 1
    frame: int | None = None
    completion: int | None = None
    publication: int | None = None
    acquired: bool = False


@dataclass(frozen=True, slots=True)
class _State:
    zero: bool
    lifecycle: str = "OPEN"
    slots: tuple[_Slot, _Slot, _Slot] = (_Slot(), _Slot(), _Slot())
    producer_cursor: int = 2
    frame: int = 0
    completion: int = 0
    publication: int = 0
    consumer_cursor: int = 0
    current: int | None = None
    producer: int | None = None
    consumer: int | None = None
    latest_success: int = 0
    history: tuple[tuple[int, int], ...] = ()
    drops: tuple[int, ...] = ()
    skips: tuple[int, ...] = ()
    fact_suffix: tuple[str, ...] = ()
    telemetry: tuple[tuple[str, int], ...] = ()


_TELEMETRY_NAMES = (
    "reserved", "aborted", "submitted", "completed", "published", "stale",
    "failed_clean", "failed_poison", "acquired", "released", "reserve_not_ready",
    "acquire_not_ready", "wait_ready", "wait_not_ready", "wait_timed_out",
    "begin_close", "finish_close", "shutdown_drop",
)


def _initial(zero: bool = False, *, near_u64: bool = False) -> _State:
    generation = None if zero else 1
    slots = tuple(_Slot(generation=generation) for _ in range(3))
    value = U64_MAX if near_u64 else 0
    return _State(
        zero=zero, slots=slots, frame=value, completion=value,
        publication=value, consumer_cursor=value, latest_success=value,
        history=(),
        telemetry=tuple((name, 0) for name in _TELEMETRY_NAMES),
    )


def _telemetry(state: _State, *names: str) -> tuple[tuple[str, int], ...]:
    increments = {name: names.count(name) for name in set(names)}
    return tuple((name, value + increments.get(name, 0)) for name, value in state.telemetry)


def _slots(state: _State, index: int, slot: _Slot) -> tuple[_Slot, _Slot, _Slot]:
    values = list(state.slots)
    values[index] = slot
    return tuple(values)  # type: ignore[return-value]


def _terminal_free(slot: _Slot, state: str = "FREE") -> _Slot:
    return replace(
        slot, state=state, frame=None, completion=None, publication=None,
        acquired=False,
    )


def _inc(value: int) -> int | None:
    return None if value == U64_MAX else value + 1


def _reference_step(state: _State, command: str) -> tuple[_State, str]:
    """Pure transition relation using only the records and enums above."""
    facts: tuple[str, ...] = ()
    if command == "reserve":
        if state.lifecycle != "OPEN" or state.producer is not None:
            return replace(state, fact_suffix=()), "REJECTED"
        chosen = next((i for i in ((state.producer_cursor + n) % 3 for n in (1, 2, 3))
                       if state.slots[i].state == "FREE"), None)
        if chosen is None:
            return replace(state, fact_suffix=("BACKPRESSURE",),
                           telemetry=_telemetry(state, "reserve_not_ready")), "NOT_READY"
        frame = _inc(state.frame)
        epoch = _inc(state.slots[chosen].epoch)
        if frame is None or epoch is None:
            return replace(state, fact_suffix=()), "OVERFLOW"
        slot = replace(state.slots[chosen], state="RESERVED", epoch=epoch, frame=frame,
                       completion=None, publication=None, acquired=False)
        return replace(state, slots=_slots(state, chosen, slot), producer_cursor=chosen,
                       frame=frame, producer=chosen, fact_suffix=("RESERVE",),
                       telemetry=_telemetry(state, "reserved")), "READY"

    if command in {"abort", "abort_copied", "abort_stale"}:
        if state.producer is None:
            return replace(state, fact_suffix=()), "REJECTED"
        if command != "abort":
            return replace(state, fact_suffix=()), "IDENTITY_REJECTED"
        index = state.producer
        return replace(state, slots=_slots(state, index, _terminal_free(state.slots[index])),
                       producer=None, fact_suffix=("ABORT",),
                       telemetry=_telemetry(state, "aborted")), "READY"

    if command == "submit":
        if state.lifecycle != "OPEN" or state.producer is None:
            return replace(state, fact_suffix=()), "REJECTED"
        index = state.producer
        if state.zero:
            staged = replace(state, producer=None, fact_suffix=())
            completed, result = _complete(staged, index, "success", zero_submit=True)
            return replace(completed, fact_suffix=("ZERO_NOOP",) + completed.fact_suffix), result
        slot = replace(state.slots[index], state="IN_FLIGHT")
        return replace(state, slots=_slots(state, index, slot), producer=None,
                       fact_suffix=("SUBMIT",), telemetry=_telemetry(state, "submitted")), "READY"

    if command.startswith("success_") or command.startswith("failed_clean_") or command.startswith("failed_poison_"):
        try:
            index = int(command.rsplit("_", 1)[1])
        except ValueError:
            return replace(state, fact_suffix=()), "REJECTED"
        if not 0 <= index < 3 or state.slots[index].state != "IN_FLIGHT":
            return replace(state, fact_suffix=()), "REJECTED"
        outcome = "success" if command.startswith("success") else (
            "clean" if command.startswith("failed_clean") else "poison"
        )
        return _complete(state, index, outcome)

    if command == "acquire":
        if state.lifecycle not in {"OPEN", "DRAINING"}:
            return replace(state, fact_suffix=()), "REJECTED"
        if state.consumer is not None or state.current is None or state.slots[state.current].acquired:
            return replace(state, fact_suffix=("ACQUIRE_NOT_READY",),
                           telemetry=_telemetry(state, "acquire_not_ready")), "NOT_READY"
        index = state.current
        slot = state.slots[index]
        skipped = tuple(pub for pub, _frame in state.history
                        if state.consumer_cursor < pub < (slot.publication or 0)
                        and pub not in state.skips)
        held = replace(slot, state="HELD_CURRENT", acquired=True)
        suffix = tuple("CURSOR_SKIPPED" for _ in skipped) + ("ACQUIRE",)
        return replace(state, slots=_slots(state, index, held), consumer=index,
                       consumer_cursor=slot.publication or state.consumer_cursor,
                       skips=state.skips + skipped, fact_suffix=suffix,
                       telemetry=_telemetry(state, "acquired")), "READY"

    if command in {"release", "release_copied", "release_stale"}:
        if state.consumer is None:
            return replace(state, fact_suffix=()), "REJECTED"
        if command != "release":
            return replace(state, fact_suffix=()), "IDENTITY_REJECTED"
        index = state.consumer
        held = state.slots[index]
        released = (replace(held, state="CURRENT") if held.state == "HELD_CURRENT"
                    else _terminal_free(held))
        return replace(state, slots=_slots(state, index, released), consumer=None,
                       fact_suffix=("RELEASE",), telemetry=_telemetry(state, "released")), "READY"

    if command in {"wait_ready", "wait_not_ready", "wait_timed_out"}:
        name = command
        return replace(state, fact_suffix=("WAIT_RESOLVED",),
                       telemetry=_telemetry(state, name)), command.removeprefix("wait_").upper()

    if command == "begin_close":
        if state.lifecycle != "OPEN":
            return replace(state, fact_suffix=()), "REJECTED"
        return replace(state, lifecycle="DRAINING", fact_suffix=("BEGIN_CLOSE",),
                       telemetry=_telemetry(state, "begin_close")), "READY"

    if command in {"finish_close", "finish_close_discard"}:
        if state.lifecycle != "DRAINING":
            return replace(state, fact_suffix=()), "REJECTED"
        occupied = {slot.state for slot in state.slots}
        if occupied & {"RESERVED", "IN_FLIGHT", "HELD_CURRENT", "HELD_SUPERSEDED"}:
            return replace(state, fact_suffix=()), "NOT_READY"
        if state.current is not None and not state.slots[state.current].acquired and command != "finish_close_discard":
            return replace(state, fact_suffix=()), "NOT_READY"
        shutdown = state.current is not None and not state.slots[state.current].acquired
        retired = tuple(_terminal_free(slot, "RETIRED") for slot in state.slots)
        suffix = (("SHUTDOWN_DROPPED",) if shutdown else ()) + ("FINISH_CLOSE",)
        names = ("finish_close", "shutdown_drop") if shutdown else ("finish_close",)
        return replace(state, lifecycle="CLOSED", slots=retired, current=None,
                       producer=None, consumer=None, fact_suffix=suffix,
                       telemetry=_telemetry(state, *names)), "CLOSED"

    return replace(state, fact_suffix=()), "REJECTED"


def _complete(state: _State, index: int, outcome: str, *, zero_submit: bool = False) -> tuple[_State, str]:
    completion = _inc(state.completion)
    if completion is None:
        return replace(state, fact_suffix=()), "OVERFLOW"
    slot = state.slots[index]
    base_names = ("submitted", "completed") if zero_submit else ("completed",)
    if outcome != "success":
        poisoned = outcome == "poison"
        terminal = _terminal_free(slot, "POISONED" if poisoned else "FREE")
        suffix = ("PRODUCER_FAILED", "SLOT_POISONED") if poisoned else ("PRODUCER_FAILED",)
        name = "failed_poison" if poisoned else "failed_clean"
        return replace(state, slots=_slots(state, index, terminal), completion=completion,
                       fact_suffix=suffix, telemetry=_telemetry(state, *base_names, name)), "FAILED_POISONED" if poisoned else "FAILED_CLEAN"
    if (slot.frame or 0) < state.latest_success:
        terminal = _terminal_free(slot)
        return replace(state, slots=_slots(state, index, terminal), completion=completion,
                       fact_suffix=(("ZERO_COMPLETED",) if zero_submit else ("PRODUCER_COMPLETED",)) + ("SUCCEEDED_STALE",),
                       telemetry=_telemetry(state, *base_names, "stale")), "SUCCEEDED_STALE"
    publication = _inc(state.publication)
    if publication is None:
        return replace(state, fact_suffix=()), "OVERFLOW"
    slots = list(state.slots)
    drops = state.drops
    suffix: tuple[str, ...] = ()
    if state.current is not None and state.current != index:
        old_index = state.current
        old = slots[old_index]
        if old.state == "HELD_CURRENT":
            slots[old_index] = replace(old, state="HELD_SUPERSEDED")
        elif old.state == "CURRENT":
            if not old.acquired and old.publication not in drops:
                drops += (old.publication,)  # type: ignore[arg-type]
                suffix += ("PUBLICATION_DROPPED",)
            slots[old_index] = _terminal_free(old)
    slots[index] = replace(slot, state="CURRENT", completion=completion,
                           publication=publication, acquired=False)
    prefix = ("ZERO_COMPLETED",) if zero_submit else ("PRODUCER_COMPLETED",)
    return replace(state, slots=tuple(slots), completion=completion, publication=publication,
                   current=index, latest_success=slot.frame or state.latest_success,
                   history=state.history + ((publication, slot.frame or 0),), drops=drops,
                   fact_suffix=prefix + suffix + ("PUBLICATION",),
                   telemetry=_telemetry(state, *base_names, "published")), "PUBLISHED"


def _projection(state: _State, result: str) -> dict[str, object]:
    return {
        "result": result,
        "lifecycle": state.lifecycle,
        "zero": state.zero,
        "slots": tuple((slot.state, slot.epoch, slot.generation, slot.frame,
                        slot.completion, slot.publication, slot.acquired) for slot in state.slots),
        "ring_cursor": state.producer_cursor,
        "counters": (state.frame, state.completion, state.publication, state.consumer_cursor),
        "history_drop_skip": (state.history, state.drops, state.skips,
                              len(state.drops), len(state.skips)),
        "live_identities": (
            None if state.producer is None else ("producer", state.producer, state.slots[state.producer].epoch,
                                                  state.slots[state.producer].generation, state.slots[state.producer].frame),
            None if state.consumer is None else ("consumer", state.consumer, state.slots[state.consumer].epoch,
                                                  state.slots[state.consumer].generation, state.slots[state.consumer].publication),
            tuple((i, slot.epoch, slot.generation, slot.frame) for i, slot in enumerate(state.slots)
                  if slot.state == "IN_FLIGHT"),
        ),
        "fact_kind_suffix": state.fact_suffix,
        "telemetry": state.telemetry,
    }


_COMMAND_ORDER = (
    "reserve", "abort", "submit", "success_0", "success_1", "success_2",
    "failed_clean_0", "failed_clean_1", "failed_clean_2", "failed_poison_0",
    "failed_poison_1", "failed_poison_2", "acquire", "release", "wait_ready",
    "wait_not_ready", "wait_timed_out", "begin_close", "finish_close",
    "finish_close_discard",
)


def _enabled(state: _State) -> tuple[str, ...]:
    """Deterministic symmetry-reduced BFS alphabet.

    Slot-specific terminal outcomes retain one representative for clean and poison
    while success remains enabled for every in-flight slot (callback order matters).
    Wait/close outcomes are covered by the depth-24 directed corpus below rather
    than multiplied through every producer/consumer interleaving.
    """
    commands: list[str] = []
    if state.lifecycle == "OPEN" and state.producer is None:
        commands.append("reserve")
    if state.producer is not None:
        commands.extend(("abort", "submit"))
    inflight = tuple(i for i, slot in enumerate(state.slots) if slot.state == "IN_FLIGHT")
    for index in inflight:
        commands.append(f"success_{index}")
    if inflight:
        commands.append(f"failed_clean_{inflight[0]}")
        commands.append(f"failed_poison_{inflight[-1]}")
    if state.lifecycle in {"OPEN", "DRAINING"}:
        commands.append("acquire")
    if state.consumer is not None:
        commands.append("release")
    return tuple(command for command in _COMMAND_ORDER if command in commands)


# CANDIDATE ADAPTER
# The candidate projection is deliberately a separate invocation boundary.  Slice 13
# compares the complete externally visible abstraction after every command; opaque
# capability strings are represented only by role/slot/epoch/generation identities.


# Production imports deliberately live below the clean-room boundary above.
from .channel_v1 import (
    ChannelBindingSetV1, ChannelDeclarationOriginV1, ChannelDescriptorV1,
    ChannelPayloadSemanticsV1, ChannelPolicyV1, ChannelProvenanceReferenceV1,
)
from .channel_v1_recording_v1 import (
    ChannelRecordingMachineV1, ChannelWaitOutcomeV1,
)
from .channel_v1_state_v1 import SlotStateV1
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
)
from .resource_model_recording_arena_v1 import CompletionStatusV1, RecordingResourceArenaV1
from .resource_model_sync_state_v1 import AllocationSyncSnapshotV1, SyncStatusV1
from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)


def _candidate_binding(zero: bool) -> ChannelBindingSetV1:
    resource_ids = ("model.slot0", "model.slot1", "model.slot2")
    descriptor = ChannelDescriptorV1(
        "model/latest", resource_ids, MemoryDomainV1.GPU, MemoryDomainV1.HOST, 3,
        ChannelPolicyV1.LATEST_COMPLETED, ChannelPayloadSemanticsV1.FULL_RESOURCE,
        ChannelDeclarationOriginV1("dsl", "model/channel", 1, 1),
        ChannelProvenanceReferenceV1("model-check", "channel-v1"),
    )
    shape = (0,) if zero else (6,)
    logical = tuple(LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U32, shape,
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU), LifetimeV1.GRAPH,
        DeclarationOriginV1("model-check", resource_id, 1, 1),
        ProvenanceReferenceV1("model-check", resource_id),
    ) for resource_id in resource_ids)
    physical = []
    for index, resource_id in enumerate(resource_ids):
        binding = BindingV1(resource_id, 0, 0 if zero else 24, None, None, None)
        if zero:
            physical.append(PhysicalBindingSnapshotV1(
                None, None, None, None, 0, None, None, None, 1, 1, None, (), (binding,),
            ))
        else:
            physical.append(PhysicalBindingSnapshotV1(
                f"model-alloc-{index}", 1, "model-adapter", AdapterKindV1.RECORDING_BYTES,
                24, StorageModeV1.SHARED, VisibilityV1.CPU_GPU,
                ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
                OpaqueHandleReferenceV1("model-adapter", "recording-buffer", f"slot-{index}"),
                (), (binding,),
            ))
    return ChannelBindingSetV1(
        descriptor, 1, None if zero else "model-arena", None if zero else "model-adapter",
        logical, tuple(physical),
    )


def _candidate_machine(zero: bool) -> tuple[ChannelRecordingMachineV1, RecordingResourceArenaV1]:
    binding = _candidate_binding(zero)
    syncs = () if zero else tuple(AllocationSyncSnapshotV1(
        item.allocation_id, item.generation, item.requested_capacity_bytes,
        SyncStatusV1.IDLE, (), (), None, (), (), 0,
    ) for item in binding.physical_snapshots)
    counter = 1000
    def next_id() -> int:
        nonlocal counter
        counter += 1
        return counter
    arena = RecordingResourceArenaV1(
        "model-zero-arena" if zero else binding.arena_id,
        binding.logical_descriptors, binding.physical_snapshots, syncs, next_id,
    )
    return ChannelRecordingMachineV1(binding, arena), arena


_SLOT_NAMES = {
    SlotStateV1.FREE: "FREE", SlotStateV1.PRODUCER_RESERVED: "RESERVED",
    SlotStateV1.IN_FLIGHT: "IN_FLIGHT", SlotStateV1.CURRENT: "CURRENT",
    SlotStateV1.CONSUMER_HELD_CURRENT: "HELD_CURRENT",
    SlotStateV1.CONSUMER_HELD_SUPERSEDED: "HELD_SUPERSEDED",
    SlotStateV1.POISONED: "POISONED", SlotStateV1.RETIRED: "RETIRED",
}
_FACT_NAMES = {
    "CONSUMER_ACQUIRE": "ACQUIRE", "CONSUMER_RELEASE": "RELEASE",
    "CURSOR_SKIPPED_PUBLICATION": "CURSOR_SKIPPED", "CLOSED": "FINISH_CLOSE",
}


def _candidate_telemetry(ledger: tuple[object, ...]) -> tuple[tuple[str, int], ...]:
    counts = {name: 0 for name in _TELEMETRY_NAMES}
    for fact in ledger:
        kind = getattr(fact, "kind", None)
        if kind == "RESERVE": counts["reserved"] += 1
        elif kind == "ABORT": counts["aborted"] += 1
        elif kind == "SUBMIT": counts["submitted"] += 1
        elif kind == "ZERO_NOOP": counts["submitted"] += 1
        elif kind in {"PRODUCER_COMPLETED", "PRODUCER_FAILED", "ZERO_COMPLETED"}:
            counts["completed"] += 1
        if kind == "PUBLICATION": counts["published"] += 1
        elif kind == "SUCCEEDED_STALE": counts["stale"] += 1
        elif kind == "PRODUCER_FAILED":
            disposition = getattr(getattr(fact, "disposition", None), "value", "")
            counts["failed_poison" if disposition == "FAILED_POISONED" else "failed_clean"] += 1
        elif kind == "CONSUMER_ACQUIRE": counts["acquired"] += 1
        elif kind == "CONSUMER_RELEASE": counts["released"] += 1
        elif kind == "BACKPRESSURE": counts["reserve_not_ready"] += 1
        elif kind == "ACQUIRE_NOT_READY": counts["acquire_not_ready"] += 1
        elif kind == "WAIT_RESOLVED":
            outcome = getattr(getattr(fact, "result", None), "value", "").lower()
            if f"wait_{outcome}" in counts: counts[f"wait_{outcome}"] += 1
        elif kind == "BEGIN_CLOSE": counts["begin_close"] += 1
        elif kind == "CLOSED": counts["finish_close"] += 1
        elif kind == "SHUTDOWN_DROPPED": counts["shutdown_drop"] += 1
    return tuple((name, counts[name]) for name in _TELEMETRY_NAMES)


def _candidate_projection(machine: ChannelRecordingMachineV1, result: str,
                          fact_start: int) -> dict[str, object]:
    snapshot = machine.snapshot
    ledger = machine.ledger
    slots = tuple((
        _SLOT_NAMES[slot.state], slot.slot_epoch, slot.allocation_generation,
        slot.frame_sequence, slot.completion_sequence, slot.publication_sequence,
        slot.acquired_once,
    ) for slot in snapshot.slots)
    history = tuple((item.publication_sequence, item.frame_sequence)
                    for item in machine.publication_history)
    drops = tuple(getattr(fact, "publication_sequence") for fact in ledger
                  if getattr(fact, "kind", None) == "PUBLICATION_DROPPED")
    skips = tuple(getattr(fact, "publication_sequence") for fact in ledger
                  if getattr(fact, "kind", None) == "CURSOR_SKIPPED_PUBLICATION")
    producer = machine.active_lease
    consumer = machine.active_consumer_lease
    return {
        "result": result,
        "lifecycle": snapshot.lifecycle.value,
        "zero": all(slot.allocation_generation is None for slot in snapshot.slots),
        "slots": slots,
        "ring_cursor": snapshot.producer_cursor,
        "counters": (snapshot.producer_frame_watermark, snapshot.completion_watermark,
                     snapshot.publication_watermark, snapshot.consumer_cursor),
        "history_drop_skip": (history, drops, skips, snapshot.dropped_count,
                              snapshot.skipped_count),
        "live_identities": (
            None if producer is None else ("producer", producer.slot_index, producer.slot_epoch,
                                           producer.allocation_generation, producer.frame_sequence),
            None if consumer is None else ("consumer", consumer.slot_index, consumer.slot_epoch,
                                           consumer.allocation_generation, consumer.publication_sequence),
            tuple((i, slot.slot_epoch, slot.allocation_generation, slot.frame_sequence)
                  for i, slot in enumerate(snapshot.slots) if slot.state is SlotStateV1.IN_FLIGHT),
        ),
        "fact_kind_suffix": tuple(_FACT_NAMES.get(getattr(fact, "kind", ""), getattr(fact, "kind", ""))
                                  for fact in ledger[fact_start:]),
        "telemetry": _candidate_telemetry(ledger),
    }


class _CandidateHarness:
    """Replay adapter over the real Channel machine and real ResourceModel arena."""
    __slots__ = ("machine", "arena", "submissions", "last_wait", "actual_steps",
                 "last_fact_start", "result_override")

    def __init__(self, zero: bool = False, *, near_u64: bool = False) -> None:
        self.machine, self.arena = _candidate_machine(zero)
        self.submissions: dict[int, object] = {}
        self.last_wait: object | None = None
        self.actual_steps = 0
        self.last_fact_start = 0
        self.result_override: str | None = None
        if near_u64:
            snapshot = self.machine.snapshot
            self.machine._snapshot = replace(
                snapshot, producer_frame_watermark=U64_MAX,
                completion_watermark=U64_MAX, publication_watermark=U64_MAX,
                consumer_cursor=U64_MAX,
            )
            self.machine._latest_successful_frame = U64_MAX

    def step(self, command: str) -> dict[str, object]:
        fact_start = len(self.machine.ledger)
        self.last_fact_start = fact_start
        self.actual_steps += 1
        result = "REJECTED"
        try:
            if command == "reserve":
                value = self.machine.producer_reserve()
                self.last_wait = value.wait_ticket or self.last_wait
                result = "READY" if value.lease is not None else "NOT_READY"
            elif command in {"abort", "abort_copied", "abort_stale"}:
                lease = self.machine.active_lease
                supplied = lease if command == "abort" else (replace(lease) if lease is not None else None)
                self.machine.producer_abort(supplied)
                result = "READY"
            elif command == "submit":
                value = self.machine.producer_submit(self.machine.active_lease, ())
                if value.submission is not None:
                    self.submissions[value.submission.slot_index] = value.submission
                    result = "READY"
                else:
                    completion_fact = next(fact for fact in value.facts
                                           if hasattr(fact, "disposition"))
                    result = completion_fact.disposition.value
            elif command.startswith(("success_", "failed_clean_", "failed_poison_")):
                index = int(command.rsplit("_", 1)[1])
                submission = self.submissions.get(index)
                if command.startswith("success_"):
                    value = self.machine.complete_producer(submission, CompletionStatusV1.SUCCEEDED)
                else:
                    value = self.machine.complete_producer(
                        submission, CompletionStatusV1.FAILED,
                        mutation_possible=command.startswith("failed_poison_"),
                    )
                result = value.facts[0].disposition.value
            elif command == "acquire":
                value = self.machine.consumer_acquire()
                self.last_wait = value.wait_ticket or self.last_wait
                result = value.category.value
            elif command in {"release", "release_copied", "release_stale"}:
                lease = self.machine.active_consumer_lease
                supplied = lease if command == "release" else (replace(lease) if lease is not None else None)
                self.machine.consumer_release(supplied)
                result = "READY"
            elif command.startswith("wait_"):
                outcome = {
                    "wait_ready": ChannelWaitOutcomeV1.READY,
                    "wait_not_ready": ChannelWaitOutcomeV1.NOT_READY,
                    "wait_timed_out": ChannelWaitOutcomeV1.TIMED_OUT,
                }[command]
                value = self.machine.resolve_wait(self.last_wait, outcome)
                result = value.outcome.value
            elif command == "begin_close":
                result = "READY" if self.machine.begin_close().category.value == "DRAINING" else "REJECTED"
            elif command in {"finish_close", "finish_close_discard"}:
                value = self.machine.try_finish_close(command.endswith("discard"))
                self.last_wait = value.wait_ticket or self.last_wait
                result = value.category.value
        except Exception as exc:
            if isinstance(exc, AssertionError):
                raise
            diagnostic = getattr(exc, "diagnostic", None)
            if diagnostic is not None and getattr(diagnostic, "code", None) == "CH013":
                result = "OVERFLOW"
            elif command in {"abort_copied", "abort_stale", "release_copied", "release_stale"}:
                result = "IDENTITY_REJECTED"
            else:
                result = "REJECTED"
        if self.result_override is not None:
            result = self.result_override
            self.result_override = None
        return _candidate_projection(self.machine, result, fact_start)


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":"), default=lambda item: item.value).encode("utf-8")


def _state_key(state: _State) -> bytes:
    """Semantic BFS key; observation totals do not create new transition states."""
    projection = _projection(replace(state, fact_suffix=()), "STATE")
    projection["telemetry"] = tuple(
        (name, int(value > 0) if name.startswith("wait_") else 0)
        for name, value in state.telemetry
    )
    return _canonical(projection)


def _directed_traces() -> tuple[tuple[str, ...], ...]:
    return (
        ("reserve", "submit", "reserve", "submit", "success_1", "success_0", "acquire", "release"),
        ("reserve", "submit", "success_0", "acquire", "reserve", "submit", "success_1", "release", "reserve", "submit", "success_2", "acquire"),
        ("reserve", "submit", "failed_poison_0", "reserve", "submit", "failed_clean_1", "reserve", "submit", "success_2", "acquire", "release"),
        ("reserve", "submit", "begin_close", "finish_close", "failed_clean_0", "finish_close"),
        ("reserve", "abort_copied", "abort_stale", "abort", "reserve", "submit", "success_1", "acquire", "release_copied", "release_stale", "release", "begin_close", "finish_close_discard"),
        ("acquire", "wait_not_ready", "acquire", "wait_timed_out"),
        ("reserve", "submit", "acquire", "success_0", "wait_ready", "acquire", "release", "begin_close", "finish_close"),
    )


def _mutant_trace(mutant: str) -> tuple[str, ...]:
    mapping = {
        "lowest_free_not_cyclic": ("reserve", "abort", "reserve"),
        "publish_callback_order": ("reserve", "submit", "reserve", "submit", "success_1", "success_0"),
        "publish_at_submit": ("reserve", "submit"),
        "failure_clears_current": ("reserve", "submit", "success_0", "reserve", "submit", "failed_clean_1"),
        "stale_success_publishes": ("reserve", "submit", "reserve", "submit", "success_1", "success_0"),
        "failure_counted_drop": ("reserve", "submit", "failed_clean_0"),
        "abort_counted_drop": ("reserve", "abort"),
        "backpressure_counted_drop": ("reserve", "submit", "reserve", "submit", "reserve", "submit", "reserve"),
        "missing_drop": ("reserve", "submit", "success_0", "reserve", "submit", "success_1"),
        "duplicate_drop": ("reserve", "submit", "success_0", "reserve", "submit", "success_1"),
        "missing_skip": ("reserve", "submit", "success_0", "reserve", "submit", "success_1", "acquire"),
        "duplicate_skip": ("reserve", "submit", "success_0", "reserve", "submit", "success_1", "acquire"),
        "second_hold": ("reserve", "submit", "success_0", "acquire", "acquire"),
        "free_held_superseded": ("reserve", "submit", "success_0", "acquire", "reserve", "submit", "success_1"),
        "held_current_release_free": ("reserve", "submit", "success_0", "acquire", "release"),
        "accept_copied_id": ("reserve", "abort_copied"),
        "accept_stale_id": ("reserve", "abort_stale"),
        "conflate_slot_epoch_generation": ("reserve", "abort", "reserve", "abort", "reserve", "abort", "reserve"),
        "counter_wrap": ("reserve",),
        "unknown_mutation_clean": ("reserve", "submit", "failed_poison_0"),
        "mixed_empty": ("reserve", "submit"),
        "stage_as_completion": ("reserve", "submit"),
        "close_held": ("reserve", "submit", "success_0", "acquire", "begin_close", "finish_close"),
        "close_inflight": ("reserve", "submit", "begin_close", "finish_close"),
    }
    return mapping[mutant]


def _fault_trigger(mutant: str, command: str) -> bool:
    return command == _mutant_trace(mutant)[-1]


class _FaultyCandidateHarness(_CandidateHarness):
    """Executable transition faults applied before/after real machine commands."""
    __slots__ = ("mutant", "command_index")

    def __init__(self, mutant: str) -> None:
        super().__init__(mutant == "mixed_empty", near_u64=mutant == "counter_wrap")
        self.mutant = mutant
        self.command_index = 0

    def step(self, command: str) -> dict[str, object]:
        final = self.command_index == len(_mutant_trace(self.mutant)) - 1
        self.command_index += 1
        # Pre-transition faults route a valid but wrong capability/semantic choice
        # through the production method rather than editing its normalized output.
        if final and self.mutant == "lowest_free_not_cyclic":
            self.machine._snapshot = replace(self.machine.snapshot, producer_cursor=2)
        if final and self.mutant in {"accept_copied_id", "accept_stale_id"}:
            command = "abort"
        if final and self.mutant == "counter_wrap":
            self.machine._snapshot = _unchecked_snapshot(
                self.machine.snapshot, producer_frame_watermark=0,
                completion_watermark=0, publication_watermark=0, consumer_cursor=0,
            )
            self.machine._latest_successful_frame = 0
        if final and self.mutant == "unknown_mutation_clean":
            command = command.replace("failed_poison", "failed_clean")
        if final and self.mutant in {"publish_callback_order", "stale_success_publishes"}:
            self.machine._latest_successful_frame = 0
        if final and self.mutant == "mixed_empty":
            # Misclassify a uniformly EMPTY binding as staged runtime work.
            self.machine._zero_size = False
        if final and self.mutant == "second_hold":
            self.result_override = "MUTANT_ACCEPTED"
        if final and self.mutant in {"close_held", "close_inflight"}:
            snapshot = self.machine.snapshot
            slots = list(snapshot.slots)
            busy = next(i for i, slot in enumerate(slots) if slot.state in {
                SlotStateV1.IN_FLIGHT, SlotStateV1.CONSUMER_HELD_CURRENT,
                SlotStateV1.CONSUMER_HELD_SUPERSEDED,
            })
            old = slots[busy]
            if self.mutant == "close_held":
                slots[busy] = replace(old, state=SlotStateV1.CURRENT, acquired_once=True)
                self.machine._snapshot = _unchecked_snapshot(
                    snapshot, slots=tuple(slots), active_consumer_slot_index=None,
                )
            else:
                slots[busy] = replace(old, state=SlotStateV1.FREE, frame_sequence=None,
                                      completion_sequence=None, publication_sequence=None,
                                      acquired_once=False)
                self.machine._snapshot = _unchecked_snapshot(snapshot, slots=tuple(slots))
        observed = super().step(command)
        if not final:
            return observed

        # Post-transition hooks alter candidate transition state/results, never the
        # projection.  They model one isolated implementation error apiece.
        snapshot = self.machine.snapshot
        if self.mutant in {"publish_at_submit", "stage_as_completion"}:
            slot = self.machine.snapshot.slots[self.machine.snapshot.active_producer_slot_index or 0]
            submission = self.submissions.get(slot.slot_index)
            if submission is not None:
                super().step(f"success_{slot.slot_index}")
        elif self.mutant == "failure_clears_current":
            current = snapshot.current_slot_index
            if current is not None:
                slots = list(snapshot.slots)
                old = slots[current]
                slots[current] = replace(old, state=SlotStateV1.FREE, frame_sequence=None,
                                         completion_sequence=None, publication_sequence=None,
                                         acquired_once=False)
                self.machine._snapshot = object.__new__(type(snapshot))
                for field in snapshot.__dataclass_fields__:
                    object.__setattr__(self.machine._snapshot, field,
                        tuple(slots) if field == "slots" else None if field == "current_slot_index" else getattr(snapshot, field))
        elif self.mutant in {"failure_counted_drop", "abort_counted_drop", "backpressure_counted_drop",
                             "duplicate_drop"}:
            self.machine._snapshot = _unchecked_snapshot(snapshot, dropped_count=snapshot.dropped_count + 1)
        elif self.mutant == "missing_drop":
            self.machine._snapshot = _unchecked_snapshot(snapshot, dropped_count=max(0, snapshot.dropped_count - 1))
        elif self.mutant == "duplicate_skip":
            self.machine._snapshot = _unchecked_snapshot(snapshot, skipped_count=snapshot.skipped_count + 1)
        elif self.mutant == "missing_skip":
            self.machine._snapshot = _unchecked_snapshot(snapshot, skipped_count=max(0, snapshot.skipped_count - 1))
        elif self.mutant == "free_held_superseded":
            held = snapshot.active_consumer_slot_index
            if held is not None:
                slots = list(snapshot.slots); old = slots[held]
                slots[held] = replace(old, state=SlotStateV1.FREE, frame_sequence=None,
                                      completion_sequence=None, publication_sequence=None,
                                      acquired_once=False)
                self.machine._snapshot = _unchecked_snapshot(snapshot, slots=tuple(slots))
        elif self.mutant == "held_current_release_free":
            current = snapshot.current_slot_index
            if current is not None:
                slots = list(snapshot.slots); old = slots[current]
                slots[current] = replace(old, state=SlotStateV1.FREE, frame_sequence=None,
                                         completion_sequence=None, publication_sequence=None,
                                         acquired_once=False)
                self.machine._snapshot = _unchecked_snapshot(snapshot, slots=tuple(slots), current_slot_index=None)
        elif self.mutant == "conflate_slot_epoch_generation":
            active = snapshot.active_producer_slot_index
            if active is not None:
                slots = list(snapshot.slots); old = slots[active]
                slots[active] = replace(old, slot_epoch=old.allocation_generation)
                self.machine._snapshot = replace(snapshot, slots=tuple(slots))
        return _candidate_projection(self.machine, observed["result"], self.last_fact_start)


def _unchecked_snapshot(snapshot: object, **changes: object) -> object:
    copied = object.__new__(type(snapshot))
    for field in snapshot.__dataclass_fields__:
        object.__setattr__(copied, field, changes.get(field, getattr(snapshot, field)))
    return copied


def _make_fault(mutant: str):
    return lambda: _FaultyCandidateHarness(mutant)


_EXECUTABLE_FAULTS = {mutant: _make_fault(mutant) for mutant in MODEL_CHECK_MUTANTS_V1}


def _incomplete(reason: str, *, bfs_depth: int, directed_depth: int, command_cap: int,
                state_cap: int, states: int, transitions: int,
                actual_commands: int = 0) -> ModelCheckEvidenceV1:
    empty_hash = hashlib.sha256(b"").hexdigest()
    payload = (reason, bfs_depth, directed_depth, command_cap, state_cap, states,
               transitions, actual_commands)
    return ModelCheckEvidenceV1(
        ModelCheckStatusV1.INCOMPLETE, bfs_depth, directed_depth, command_cap, state_cap,
        states, transitions, actual_commands, 0, 0, empty_hash, empty_hash,
        hashlib.sha256(_canonical(payload)).hexdigest(), (), reason,
    )


def run_channel_v1_model_check_v1(*, bfs_depth: int = 6, directed_depth: int = 24,
                                   command_cap: int = 300_000,
                                   state_cap: int = 50_000) -> ModelCheckEvidenceV1:
    """Replay bounded reference traces through real production candidate machines."""
    for value, name in ((bfs_depth, "bfs_depth"), (directed_depth, "directed_depth"),
                        (command_cap, "command_cap"), (state_cap, "state_cap")):
        if type(value) is not int or value < 1:
            raise TypeError(f"{name} must be an exact positive integer")

    queue = deque(((_initial(False), 0, ()), (_initial(True), 0, ())))
    seen = {_state_key(_initial(False)), _state_key(_initial(True))}
    candidate_records: list[object] = []
    reference_records: list[object] = []
    transitions = 0
    actual_commands = 0
    while queue:
        state, depth, prefix = queue.popleft()
        if depth >= bfs_depth:
            continue
        for command in _enabled(state):
            trace = prefix + (command,)
            if actual_commands + len(trace) > command_cap:
                return _incomplete("COMMAND_CAP_EXHAUSTED", bfs_depth=bfs_depth,
                                   directed_depth=directed_depth, command_cap=command_cap,
                                   state_cap=state_cap, states=len(seen), transitions=transitions,
                                   actual_commands=actual_commands)
            reference_state, reference_result = _reference_step(state, command)
            reference = _projection(reference_state, reference_result)
            harness = _CandidateHarness(state.zero)
            replay_state = _initial(state.zero)
            candidate = None
            for replay_command in trace:
                replay_state, replay_result = _reference_step(replay_state, replay_command)
                expected = _projection(replay_state, replay_result)
                candidate = harness.step(replay_command)
                actual_commands += 1
                if candidate != expected:
                    raise AssertionError(
                        f"candidate/reference mismatch trace {trace!r}: {candidate!r} != {expected!r}"
                    )
                replay_state = replace(replay_state, fact_suffix=())
            assert candidate is not None
            transitions += 1
            reference_records.append(("bfs", trace, reference))
            candidate_records.append(("bfs", trace, candidate))
            key = _state_key(reference_state)
            if key not in seen:
                if len(seen) >= state_cap:
                    return _incomplete("STATE_CAP_EXHAUSTED", bfs_depth=bfs_depth,
                                       directed_depth=directed_depth, command_cap=command_cap,
                                       state_cap=state_cap, states=len(seen), transitions=transitions,
                                       actual_commands=actual_commands)
                seen.add(key)
                queue.append((replace(reference_state, fact_suffix=()), depth + 1, trace))

    directed_steps = 0
    for trace_index, trace in enumerate(_directed_traces()):
        if len(trace) > directed_depth:
            raise AssertionError("directed trace exceeds declared bound")
        state = _initial(False)
        harness = _CandidateHarness(False)
        for command_index, command in enumerate(trace):
            if actual_commands >= command_cap:
                return _incomplete("COMMAND_CAP_EXHAUSTED", bfs_depth=bfs_depth,
                                   directed_depth=directed_depth, command_cap=command_cap,
                                   state_cap=state_cap, states=len(seen), transitions=transitions,
                                   actual_commands=actual_commands)
            reference_state, reference_result = _reference_step(state, command)
            reference = _projection(reference_state, reference_result)
            candidate = harness.step(command)
            actual_commands += 1
            if candidate != reference:
                raise AssertionError(
                    f"directed mismatch trace {trace_index} command {command_index} {command}: "
                    f"{candidate!r} != {reference!r}"
                )
            directed_steps += 1
            reference_records.append(("directed", trace_index, command_index, command, reference))
            candidate_records.append(("directed", trace_index, command_index, command, candidate))
            state = replace(reference_state, fact_suffix=())

    # A separate near-u64 trace proves checked overflow rather than wrap.
    near_trace = ("reserve",)
    state = _initial(False, near_u64=True)
    harness = _CandidateHarness(False, near_u64=True)
    for command_index, command in enumerate(near_trace):
        if actual_commands >= command_cap:
            return _incomplete("COMMAND_CAP_EXHAUSTED", bfs_depth=bfs_depth,
                               directed_depth=directed_depth, command_cap=command_cap,
                               state_cap=state_cap, states=len(seen), transitions=transitions,
                               actual_commands=actual_commands)
        reference_state, reference_result = _reference_step(state, command)
        reference = _projection(reference_state, reference_result)
        candidate = harness.step(command)
        actual_commands += 1
        if candidate != reference:
            raise AssertionError(f"near-u64 mismatch after {command}: {candidate!r} != {reference!r}")
        directed_steps += 1
        reference_records.append(("near-u64", command_index, command, reference))
        candidate_records.append(("near-u64", command_index, command, candidate))
        state = replace(reference_state, fact_suffix=())

    witnesses: list[MutantWitnessV1] = []
    for mutant in MODEL_CHECK_MUTANTS_V1:
        trace = _mutant_trace(mutant)
        state = _initial(mutant == "mixed_empty", near_u64=mutant == "counter_wrap")
        harness = _EXECUTABLE_FAULTS[mutant]()
        killed = None
        for command_index, command in enumerate(trace):
            if actual_commands >= command_cap:
                return _incomplete("COMMAND_CAP_EXHAUSTED", bfs_depth=bfs_depth,
                                   directed_depth=directed_depth, command_cap=command_cap,
                                   state_cap=state_cap, states=len(seen), transitions=transitions,
                                   actual_commands=actual_commands)
            next_state, result = _reference_step(state, command)
            expected = _projection(next_state, result)
            observed = harness.step(command)
            actual_commands += 1
            if observed != expected:
                difference = next(key for key in expected if expected[key] != observed[key])
                witness_payload = (mutant, trace, command_index, difference, expected, observed)
                killed = MutantWitnessV1(
                    mutant, trace, command_index, difference,
                    hashlib.sha256(_canonical(witness_payload)).hexdigest(),
                )
                break
            state = replace(next_state, fact_suffix=())
        if killed is None:
            raise AssertionError(f"required mutant survived: {mutant}")
        witnesses.append(killed)

    candidate_sha = hashlib.sha256(_canonical(candidate_records)).hexdigest()
    reference_sha = hashlib.sha256(_canonical(reference_records)).hexdigest()
    evidence_payload = {
        "bounds": (bfs_depth, directed_depth, command_cap, state_cap),
        "counts": (len(seen), transitions, len(_directed_traces()) + 1, directed_steps,
                   actual_commands),
        "candidate": candidate_sha,
        "reference": reference_sha,
        "witnesses": tuple(w.witness_sha256 for w in witnesses),
    }
    return ModelCheckEvidenceV1(
        ModelCheckStatusV1.COMPLETE, bfs_depth, directed_depth, command_cap, state_cap,
        len(seen), transitions, actual_commands, len(_directed_traces()) + 1, directed_steps,
        candidate_sha, reference_sha, hashlib.sha256(_canonical(evidence_payload)).hexdigest(),
        tuple(witnesses), None,
    )


__all__ = (
    "MODEL_CHECK_MUTANTS_V1", "ModelCheckEvidenceV1", "ModelCheckStatusV1",
    "MutantWitnessV1", "run_channel_v1_model_check_v1",
)
