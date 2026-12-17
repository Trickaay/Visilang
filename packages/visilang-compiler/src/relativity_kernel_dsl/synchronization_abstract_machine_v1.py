"""Abstract cooperative interleaving semantics for ADR-0020 Slice 4.

This module models the frozen 64-lane protocol at individual IR-operation
boundaries.  It is an abstract protocol proof witness only: it is not a model
checker, compiler/backend model, hardware claim, or histogram oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import random

_PROFILE = ("poc0", "synchronization_abstract_machine_u32x256_v1")
_ERROR = "invalid Synchronization-v1 abstract machine candidate"
_U32_MASK = 0xFFFFFFFF
_LANES = 64
_BINS = 256


class WeakeningModeV1(str, Enum):
    MISSING_B0 = "missing_b0"
    MISSING_B1 = "missing_b1"
    NON_ATOMIC_RMW = "non_atomic_rmw"
    FENCE_ONLY = "fence_only"
    LANE_EARLY_EXIT = "lane_early_exit"
    OVERLAPPING_ACCESS = "overlapping_access"


@dataclass(frozen=True, slots=True)
class MachineEventV1:
    sequence: int
    lane: int | None
    phase: str
    operation: str
    epoch: int
    stripe: int | None = None
    barrier: str | None = None
    bin_index: int | None = None
    item: int | None = None
    key: int | None = None
    value: int | None = None
    old_value: int | None = None
    new_value: int | None = None
    linearization: int | None = None
    memory_order: str | None = None
    arithmetic: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalWriteV1:
    sequence: int
    lane: int
    index: int
    value: int


@dataclass(frozen=True, slots=True)
class BarrierEpochV1:
    barrier: str
    before: int
    after: int
    arrivals: tuple[int, ...]
    arriving_lanes: tuple[int, ...]
    release: int
    visible_scratch: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LaneStateV1:
    lane: int
    phase: str
    init_index: int
    count_index: int
    publish_index: int
    waiting_barrier: str | None
    complete: bool


@dataclass(frozen=True, slots=True)
class MachineStateV1:
    epoch: int
    scratch: tuple[int, ...]
    visible_scratch: tuple[int, ...]
    lanes: tuple[LaneStateV1, ...]
    external_writes: tuple[ExternalWriteV1, ...]


@dataclass(frozen=True, slots=True)
class ExecutionEvidenceV1:
    profile: tuple[str, str]
    morton: tuple[int, ...]
    n: int
    shift: int
    schedule: tuple[int, ...]
    seed: int | None
    histogram: tuple[int, ...]
    events: tuple[MachineEventV1, ...]
    epochs: tuple[BarrierEpochV1, ...]
    final_state: MachineStateV1
    claim: str


@dataclass(frozen=True, slots=True)
class CounterexampleV1:
    mode: WeakeningModeV1
    minimal_lanes: tuple[int, ...]
    events: tuple[MachineEventV1, ...]
    expected: tuple[int, ...]
    observed: tuple[int, ...]
    violation: str
    deadlocked: bool
    race: bool
    valid_execution: bool
    claim: str


class AbstractMachineErrorV1(ValueError):
    pass


@dataclass(slots=True)
class _Lane:
    lane: int
    phase: str = "INIT"
    index: int = 0
    substep: str = "store"
    waiting: str | None = None
    item: int | None = None
    value: int | None = None
    key: int | None = None


class _Machine:
    def __init__(self, morton: tuple[int, ...], n: int, shift: int) -> None:
        self.morton = morton
        self.n = n
        self.shift = shift
        self.lanes = [_Lane(lane) for lane in range(_LANES)]
        self.scratch = [0] * _BINS
        self.visible = [0] * _BINS
        self.events: list[MachineEventV1] = []
        self.epochs: list[BarrierEpochV1] = []
        self.arrivals: dict[str, list[tuple[int, int]]] = {"B0": [], "B1": []}
        self.external: list[ExternalWriteV1] = []
        self.epoch = 0
        self.linearization = 0

    def emit(self, lane: int | None, phase: str, operation: str, **values: object) -> MachineEventV1:
        event = MachineEventV1(
            sequence=len(self.events), lane=lane, phase=phase,
            operation=operation, epoch=self.epoch, **values,
        )
        self.events.append(event)
        return event

    def enabled(self) -> tuple[int, ...]:
        return tuple(lane.lane for lane in self.lanes if not lane.waiting and lane.phase != "DONE")

    def step(self, lane_number: int) -> None:
        lane = self.lanes[lane_number]
        if lane.waiting is not None or lane.phase == "DONE":
            raise AbstractMachineErrorV1(_ERROR)
        if lane.phase == "INIT":
            bin_index = lane.lane + 64 * lane.index
            self.scratch[bin_index] = 0
            self.emit(lane.lane, "INIT", "init_store", stripe=lane.index,
                      bin_index=bin_index, value=0)
            lane.index += 1
            if lane.index == 4:
                lane.phase, lane.index, lane.substep = "B0", 0, "arrive"
            return
        if lane.phase in {"B0", "B1"}:
            self._arrive(lane, lane.phase)
            return
        if lane.phase == "COUNT":
            self._count_step(lane)
            return
        if lane.phase == "PUBLISH":
            self._publish_step(lane)
            return
        raise AbstractMachineErrorV1(_ERROR)

    def _arrive(self, lane: _Lane, barrier: str) -> None:
        arrival = self.emit(lane.lane, "BARRIER", "barrier_arrive", barrier=barrier)
        lane.waiting = barrier
        self.arrivals[barrier].append((lane.lane, arrival.sequence))
        if len(self.arrivals[barrier]) != _LANES:
            return
        before = self.epoch
        self.visible = self.scratch.copy()
        self.epoch += 1
        release = self.emit(None, "BARRIER", "barrier_release", barrier=barrier)
        arrivals = tuple(sequence for _lane, sequence in self.arrivals[barrier])
        arriving_lanes = tuple(lane_id for lane_id, _sequence in self.arrivals[barrier])
        self.epochs.append(BarrierEpochV1(
            barrier, before, self.epoch, arrivals, arriving_lanes,
            release.sequence, tuple(self.visible),
        ))
        next_phase = "COUNT" if barrier == "B0" else "PUBLISH"
        for participant in self.lanes:
            if participant.waiting != barrier:
                raise AbstractMachineErrorV1(_ERROR)
            participant.waiting = None
            participant.phase = next_phase
            participant.index = 0
            participant.substep = "guard" if next_phase == "COUNT" else "load"

    def _count_step(self, lane: _Lane) -> None:
        item = lane.lane + 64 * lane.index
        if lane.substep == "guard":
            self.emit(lane.lane, "COUNT", "count_guard", stripe=lane.index,
                      item=item, value=int(item < self.n))
            if item < self.n:
                lane.item = item
                lane.substep = "read"
            else:
                self._advance_count(lane)
            return
        if lane.substep == "read":
            assert lane.item is not None
            lane.value = self.morton[lane.item]
            self.emit(lane.lane, "COUNT", "morton_read", stripe=lane.index,
                      item=lane.item, value=lane.value)
            lane.substep = "key"
            return
        if lane.substep == "key":
            assert lane.item is not None and lane.value is not None
            lane.key = (lane.value >> self.shift) & 0xFF
            self.emit(lane.lane, "COUNT", "key_compute", stripe=lane.index,
                      item=lane.item, value=lane.value, key=lane.key)
            lane.substep = "atomic"
            return
        if lane.substep == "atomic":
            assert lane.item is not None and lane.key is not None
            old = self.scratch[lane.key]
            new = (old + 1) & _U32_MASK
            self.scratch[lane.key] = new
            self.emit(
                lane.lane, "COUNT", "atomic_add", stripe=lane.index,
                item=lane.item, key=lane.key, old_value=old, new_value=new,
                linearization=self.linearization, memory_order="relaxed",
                arithmetic="modulo_u32",
            )
            self.linearization += 1
            self._advance_count(lane)
            return
        raise AbstractMachineErrorV1(_ERROR)

    @staticmethod
    def _clear_temporaries(lane: _Lane) -> None:
        lane.item = lane.value = lane.key = None

    def _advance_count(self, lane: _Lane) -> None:
        self._clear_temporaries(lane)
        lane.index += 1
        lane.substep = "guard"
        if lane.index == 4:
            lane.phase, lane.index, lane.substep = "B1", 0, "arrive"

    def _publish_step(self, lane: _Lane) -> None:
        bin_index = lane.lane + 64 * lane.index
        if lane.substep == "load":
            lane.value = self.visible[bin_index]
            self.emit(lane.lane, "PUBLISH", "publish_load", stripe=lane.index,
                      bin_index=bin_index, value=lane.value)
            lane.substep = "write"
            return
        if lane.substep == "write":
            assert lane.value is not None
            event = self.emit(lane.lane, "PUBLISH", "external_write", stripe=lane.index,
                              bin_index=bin_index, value=lane.value)
            self.external.append(ExternalWriteV1(event.sequence, lane.lane, bin_index, lane.value))
            lane.value = None
            lane.index += 1
            lane.substep = "load"
            if lane.index == 4:
                lane.phase, lane.index, lane.substep = "DONE", 4, "done"
            return
        raise AbstractMachineErrorV1(_ERROR)

    def finish(self) -> MachineStateV1:
        if any(lane.phase != "DONE" for lane in self.lanes):
            raise AbstractMachineErrorV1(_ERROR)
        writes = tuple(sorted(self.external, key=lambda write: write.index))
        if tuple(write.index for write in writes) != tuple(range(_BINS)):
            raise AbstractMachineErrorV1(_ERROR)
        lanes = tuple(LaneStateV1(
            lane.lane, lane.phase, 4, 4, lane.index, lane.waiting,
            lane.phase == "DONE",
        ) for lane in self.lanes)
        return MachineStateV1(
            self.epoch, tuple(self.scratch), tuple(self.visible), lanes, writes
        )


def _check_inputs(
    morton: object, n: object, shift: object,
    schedule: object, seed: object,
) -> tuple[tuple[int, ...], int, int, tuple[int, ...], int | None]:
    if type(morton) is not tuple:
        raise AbstractMachineErrorV1(_ERROR)
    if any(type(value) is not int or not 0 <= value <= _U32_MASK for value in morton):
        raise AbstractMachineErrorV1(_ERROR)
    if type(n) is not int or not 0 <= n <= 256 or len(morton) < n:
        raise AbstractMachineErrorV1(_ERROR)
    if type(shift) is not int or shift not in {0, 8, 16, 24}:
        raise AbstractMachineErrorV1(_ERROR)
    if schedule is not None and seed is not None:
        raise AbstractMachineErrorV1(_ERROR)
    if schedule is None:
        lane_order = tuple(range(_LANES))
    else:
        if type(schedule) is not tuple or len(schedule) != _LANES:
            raise AbstractMachineErrorV1(_ERROR)
        if any(type(lane) is not int for lane in schedule) or tuple(sorted(schedule)) != tuple(range(_LANES)):
            raise AbstractMachineErrorV1(_ERROR)
        lane_order = schedule
    if seed is not None and (type(seed) is not int or not 0 <= seed <= _U32_MASK):
        raise AbstractMachineErrorV1(_ERROR)
    return morton, n, shift, lane_order, seed


def run_synchronization_abstract_machine_v1(
    morton: tuple[int, ...],
    n: int,
    shift: int,
    *,
    schedule: tuple[int, ...] | None = None,
    seed: int | None = None,
) -> ExecutionEvidenceV1:
    """Run one deterministic operation-level interleaving of the exact protocol."""
    checked_morton, checked_n, checked_shift, lane_order, checked_seed = _check_inputs(
        morton, n, shift, schedule, seed
    )
    machine = _Machine(checked_morton, checked_n, checked_shift)
    rng = random.Random(checked_seed) if checked_seed is not None else None
    cursor = 0
    while True:
        enabled = machine.enabled()
        if not enabled:
            break
        if rng is not None:
            lane = rng.choice(enabled)
        else:
            for _ in range(_LANES):
                candidate = lane_order[cursor % _LANES]
                cursor += 1
                if candidate in enabled:
                    lane = candidate
                    break
            else:
                raise AbstractMachineErrorV1(_ERROR)
        machine.step(lane)
    state = machine.finish()
    if machine.epoch != 2 or len(machine.epochs) != 2:
        raise AbstractMachineErrorV1(_ERROR)
    return ExecutionEvidenceV1(
        _PROFILE, checked_morton, checked_n, checked_shift, lane_order,
        checked_seed, tuple(state.external_writes[index].value for index in range(_BINS)),
        tuple(machine.events), tuple(machine.epochs), state,
        "abstract_protocol_only",
    )


def _exact_graph_equal(candidate: object, expected: object) -> bool:
    if type(candidate) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(candidate) == len(expected) and all(
            _exact_graph_equal(left, right) for left, right in zip(candidate, expected)
        )
    if is_dataclass(expected):
        return all(
            _exact_graph_equal(getattr(candidate, field.name), getattr(expected, field.name))
            for field in fields(expected)
        )
    if isinstance(expected, Enum):
        return candidate is expected
    if type(expected) in {str, int, bool, type(None)}:
        return candidate == expected
    return False


def validate_execution_evidence_v1(candidate: object) -> None:
    """Reject mutable, mistyped, stale, or forged execution evidence."""
    try:
        if type(candidate) is not ExecutionEvidenceV1:
            raise AbstractMachineErrorV1(_ERROR)
        expected = run_synchronization_abstract_machine_v1(
            candidate.morton, candidate.n, candidate.shift,
            schedule=None if candidate.seed is not None else candidate.schedule,
            seed=candidate.seed,
        )
        if not _exact_graph_equal(candidate, expected):
            raise AbstractMachineErrorV1(_ERROR)
    except AbstractMachineErrorV1:
        raise
    except Exception as exc:
        raise AbstractMachineErrorV1(_ERROR) from exc


def _ce_event(sequence: int, lane: int | None, phase: str, operation: str,
              *, epoch: int = 0, **values: object) -> MachineEventV1:
    return MachineEventV1(sequence, lane, phase, operation, epoch, **values)


def _expected_counterexample(mode: WeakeningModeV1) -> CounterexampleV1:
    if mode is WeakeningModeV1.MISSING_B0:
        # Lane 0 may count key 1 while lane 1 has not yet initialized the
        # uniquely-owned bin 1; removing B0 lets lane 1 erase that increment.
        events = (
            _ce_event(0, 0, "COUNT", "atomic_add", key=1, old_value=0, new_value=1,
                      linearization=0, memory_order="relaxed", arithmetic="modulo_u32"),
            _ce_event(1, 1, "INIT", "init_store", bin_index=1, value=0),
        )
        return CounterexampleV1(mode, (0, 1), events, (1,), (0,),
                                "count_before_init_lost_update", False, False, False,
                                "counterexample_only")
    if mode is WeakeningModeV1.MISSING_B1:
        events = (
            _ce_event(0, 0, "PUBLISH", "publish_load", bin_index=0, value=0),
            _ce_event(1, 0, "PUBLISH", "external_write", bin_index=0, value=0),
            _ce_event(2, 1, "COUNT", "atomic_add", key=0, old_value=0, new_value=1,
                      linearization=0, memory_order="relaxed", arithmetic="modulo_u32"),
        )
        return CounterexampleV1(mode, (0, 1), events, (1,), (0,),
                                "publish_before_count_stale_value", False, False, False,
                                "counterexample_only")
    if mode is WeakeningModeV1.NON_ATOMIC_RMW:
        events = (
            _ce_event(0, 0, "COUNT", "ordinary_rmw_read", bin_index=0, value=0),
            _ce_event(1, 1, "COUNT", "ordinary_rmw_read", bin_index=0, value=0),
            _ce_event(2, 0, "COUNT", "ordinary_rmw_write", bin_index=0, value=1),
            _ce_event(3, 1, "COUNT", "ordinary_rmw_write", bin_index=0, value=1),
        )
        return CounterexampleV1(mode, (0, 1), events, (2,), (1,),
                                "non_atomic_rmw_lost_increment", False, False, False,
                                "counterexample_only")
    if mode is WeakeningModeV1.FENCE_ONLY:
        events = (
            _ce_event(0, 0, "INIT", "fence", bin_index=0),
            _ce_event(1, 0, "COUNT", "atomic_add", key=0, old_value=0, new_value=1,
                      linearization=0, memory_order="relaxed", arithmetic="modulo_u32"),
            _ce_event(2, 1, "INIT", "init_store", bin_index=0, value=0),
        )
        return CounterexampleV1(mode, (0, 1), events, (1,), (0,),
                                "fence_has_no_rendezvous", False, False, False,
                                "counterexample_only")
    if mode is WeakeningModeV1.LANE_EARLY_EXIT:
        arrivals = tuple(
            _ce_event(index, lane, "BARRIER", "barrier_arrive", barrier="B0")
            for index, lane in enumerate(range(1, 64))
        )
        events = (_ce_event(0, 0, "INIT", "lane_exit"),) + tuple(
            MachineEventV1(
                event.sequence + 1, event.lane, event.phase, event.operation,
                event.epoch, event.stripe, event.barrier, event.bin_index,
                event.item, event.key, event.value, event.old_value,
                event.new_value, event.linearization, event.memory_order,
                event.arithmetic,
            ) for event in arrivals
        )
        return CounterexampleV1(mode, tuple(range(64)), events, (), (),
                                "barrier_participation_deadlock", True, False, False,
                                "counterexample_only")
    if mode is WeakeningModeV1.OVERLAPPING_ACCESS:
        events = (
            _ce_event(0, 0, "INIT", "ordinary_store_open", bin_index=0, value=0),
            _ce_event(1, 1, "COUNT", "atomic_add", key=0, old_value=0, new_value=1,
                      linearization=0, memory_order="relaxed", arithmetic="modulo_u32"),
            _ce_event(2, 0, "INIT", "ordinary_store_close", bin_index=0, value=0),
        )
        return CounterexampleV1(mode, (0, 1), events, (1,), (0,),
                                "ordinary_atomic_overlap_race", False, True, False,
                                "counterexample_only")
    raise AbstractMachineErrorV1(_ERROR)


def generate_weakened_counterexample_v1(mode: WeakeningModeV1) -> CounterexampleV1:
    """Generate a frozen minimal witness for one explicitly weakened protocol."""
    if type(mode) is not WeakeningModeV1:
        raise AbstractMachineErrorV1(_ERROR)
    return _expected_counterexample(mode)


def validate_weakened_counterexample_v1(candidate: object) -> None:
    """Reject any forged witness or any attempt to mark a weakening valid."""
    try:
        if type(candidate) is not CounterexampleV1 or type(candidate.mode) is not WeakeningModeV1:
            raise AbstractMachineErrorV1(_ERROR)
        expected = _expected_counterexample(candidate.mode)
        if not _exact_graph_equal(candidate, expected):
            raise AbstractMachineErrorV1(_ERROR)
    except AbstractMachineErrorV1:
        raise
    except Exception as exc:
        raise AbstractMachineErrorV1(_ERROR) from exc
