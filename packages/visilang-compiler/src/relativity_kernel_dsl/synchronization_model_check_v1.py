"""Bounded model checking and calibrated POR for ADR-0020 Slice 5.

The checker is deliberately finite: it exhaustively enumerates only the reduced
configurations recorded in its evidence.  It makes no compiler, driver,
hardware, oracle, or full-size exhaustive correctness claim.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import json
import random

from .synchronization_abstract_machine_v1 import (
    WeakeningModeV1,
    run_synchronization_abstract_machine_v1,
)

_ERROR = "invalid Synchronization-v1 model-check candidate"
_CLAIM = "enumerated_reduced_models_only"


class CheckStatusV1(str, Enum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


class TerminalOutcomeV1(str, Enum):
    CORRECT = "correct"
    WRONG_OUTPUT = "wrong_output"
    DEADLOCK = "deadlock"
    RACE = "race"


@dataclass(frozen=True, slots=True)
class ReducedProtocolConfigV1:
    lanes: int
    bins: int
    stripes: int
    items: int
    keys: tuple[int, ...]
    weakening: WeakeningModeV1 | None
    state_cap: int


@dataclass(frozen=True, slots=True)
class LaneModelStateV1:
    phase: str
    index: int
    pending: int | None = None


@dataclass(frozen=True, slots=True)
class ModelStateV1:
    scratch: tuple[int, ...]
    visible: tuple[int, ...]
    outputs: tuple[int | None, ...]
    lanes: tuple[LaneModelStateV1, ...]
    race: bool


@dataclass(frozen=True, slots=True)
class ModelActionV1:
    sequence: int
    lane: int
    operation: str
    index: int | None
    resource: str
    access: str


@dataclass(frozen=True, slots=True)
class ModelCounterexampleV1:
    weakening: WeakeningModeV1
    schedule: tuple[ModelActionV1, ...]
    outcome: TerminalOutcomeV1
    minimal_steps: int
    claim: str


@dataclass(frozen=True, slots=True)
class BoundedCheckEvidenceV1:
    config: ReducedProtocolConfigV1
    strategy: str
    status: CheckStatusV1
    states_reached: int
    transitions_explored: int
    transitions_pruned: int
    dependent_pairs_seen: int
    dependent_pairs_pruned: int
    outcomes: tuple[TerminalOutcomeV1, ...]
    counterexample: ModelCounterexampleV1 | None
    state_hash: str
    cap_exceeded: bool
    claim: str


@dataclass(frozen=True, slots=True)
class PORCalibrationEvidenceV1:
    config: ReducedProtocolConfigV1
    policy: str
    full: BoundedCheckEvidenceV1
    reduced: BoundedCheckEvidenceV1
    outcome_classes_equal: bool
    counterexample_presence_equal: bool
    calibrated: bool
    status: CheckStatusV1
    claim: str


@dataclass(frozen=True, slots=True)
class AdversarialScheduleEvidenceV1:
    lanes: int
    items: int
    schedule_count: int
    schedule_hashes: tuple[str, ...]
    histogram_hashes: tuple[str, ...]
    all_correct: bool
    exhaustive: bool
    claim: str


class ModelCheckErrorV1(ValueError):
    pass


def _validate_config(config: object) -> ReducedProtocolConfigV1:
    if type(config) is not ReducedProtocolConfigV1:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.lanes) is not int or not 2 <= config.lanes <= 4:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.stripes) is not int or not 1 <= config.stripes <= 2:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.bins) is not int or config.bins != config.lanes * config.stripes:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.items) is not int or not 0 <= config.items <= config.bins:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.keys) is not tuple or len(config.keys) != config.items:
        raise ModelCheckErrorV1(_ERROR)
    if any(type(key) is not int or not 0 <= key < config.bins for key in config.keys):
        raise ModelCheckErrorV1(_ERROR)
    if config.weakening is not None and type(config.weakening) is not WeakeningModeV1:
        raise ModelCheckErrorV1(_ERROR)
    if type(config.state_cap) is not int or config.state_cap < 1:
        raise ModelCheckErrorV1(_ERROR)
    return config


def canonical_reduced_configs_v1() -> tuple[ReducedProtocolConfigV1, ...]:
    """Frozen exhaustive bounded set; every cap exceed is an incomplete result."""
    return (
        ReducedProtocolConfigV1(2, 2, 1, 2, (0, 1), None, 200_000),
        ReducedProtocolConfigV1(2, 4, 2, 4, (0, 1, 2, 3), None, 200_000),
        ReducedProtocolConfigV1(3, 3, 1, 2, (0, 1), None, 200_000),
        ReducedProtocolConfigV1(3, 6, 2, 6, (0, 1, 2, 3, 4, 5), None, 200_000),
        ReducedProtocolConfigV1(4, 4, 1, 2, (0, 1), None, 200_000),
        ReducedProtocolConfigV1(4, 8, 2, 8, (0, 1, 2, 3, 4, 5, 6, 7), None, 200_000),
    )


def _initial(config: ReducedProtocolConfigV1) -> ModelStateV1:
    return ModelStateV1(
        (0,) * config.bins,
        (0,) * config.bins,
        (None,) * config.bins,
        tuple(LaneModelStateV1("INIT", 0) for _ in range(config.lanes)),
        False,
    )


def _action(lane: int, operation: str, index: int | None, resource: str, access: str) -> ModelActionV1:
    return ModelActionV1(0, lane, operation, index, resource, access)


def _enabled(config: ReducedProtocolConfigV1, state: ModelStateV1) -> tuple[ModelActionV1, ...]:
    actions: list[ModelActionV1] = []
    for lane_id, lane in enumerate(state.lanes):
        if lane.phase == "INIT":
            if config.weakening is WeakeningModeV1.LANE_EARLY_EXIT and lane_id == 0 and lane.index == 0:
                actions.append(_action(lane_id, "lane_exit", None, "control", "global"))
            else:
                index = lane_id + config.lanes * lane.index
                actions.append(_action(lane_id, "init_store", index, f"scratch:{index}", "ordinary_write"))
        elif lane.phase == "B0":
            actions.append(_action(lane_id, "barrier_arrive_b0", None, "barrier:B0", "global"))
        elif lane.phase == "F0":
            actions.append(_action(lane_id, "fence_b0", None, f"lane:{lane_id}", "local"))
        elif lane.phase == "COUNT":
            item = lane_id + config.lanes * lane.index
            if item >= config.items:
                actions.append(_action(lane_id, "count_guard_false", item, f"lane:{lane_id}", "local"))
            elif config.weakening is WeakeningModeV1.NON_ATOMIC_RMW:
                key = config.keys[item]
                actions.append(_action(lane_id, "rmw_read", key, f"scratch:{key}", "ordinary_read"))
            else:
                key = config.keys[item]
                actions.append(_action(lane_id, "atomic_add", key, f"scratch:{key}", "atomic_write"))
        elif lane.phase == "RMW_WRITE":
            item = lane_id + config.lanes * lane.index
            key = config.keys[item]
            actions.append(_action(lane_id, "rmw_write", key, f"scratch:{key}", "ordinary_write"))
        elif lane.phase == "B1":
            actions.append(_action(lane_id, "barrier_arrive_b1", None, "barrier:B1", "global"))
        elif lane.phase == "F1":
            actions.append(_action(lane_id, "fence_b1", None, f"lane:{lane_id}", "local"))
        elif lane.phase == "PUBLISH":
            index = lane_id + config.lanes * lane.index
            actions.append(_action(lane_id, "publish", index, f"output:{index}", "ordinary_write"))
    return tuple(actions)


def _replace_lane(state: ModelStateV1, lane_id: int, lane: LaneModelStateV1, **changes: object) -> ModelStateV1:
    lanes = list(state.lanes)
    lanes[lane_id] = lane
    values = {
        "scratch": state.scratch,
        "visible": state.visible,
        "outputs": state.outputs,
        "lanes": tuple(lanes),
        "race": state.race,
    }
    values.update(changes)
    return ModelStateV1(**values)


def _after_init(config: ReducedProtocolConfigV1) -> str:
    if config.weakening is WeakeningModeV1.FENCE_ONLY:
        return "F0"
    if config.weakening in {
        WeakeningModeV1.MISSING_B0,
        WeakeningModeV1.OVERLAPPING_ACCESS,
    }:
        return "COUNT"
    return "B0"


def _after_count(config: ReducedProtocolConfigV1) -> str:
    if config.weakening is WeakeningModeV1.FENCE_ONLY:
        return "F1"
    if config.weakening is WeakeningModeV1.MISSING_B1:
        return "PUBLISH"
    return "B1"


def _advance_index(config: ReducedProtocolConfigV1, lane: LaneModelStateV1, final_phase: str) -> LaneModelStateV1:
    next_index = lane.index + 1
    return LaneModelStateV1(final_phase if next_index == config.stripes else lane.phase, 0 if next_index == config.stripes else next_index)


def _step(config: ReducedProtocolConfigV1, state: ModelStateV1, action: ModelActionV1) -> ModelStateV1:
    lane = state.lanes[action.lane]
    scratch = list(state.scratch)
    if action.operation == "lane_exit":
        return _replace_lane(state, action.lane, LaneModelStateV1("DONE", 0))
    if action.operation == "fence_b0":
        return _replace_lane(state, action.lane, LaneModelStateV1("COUNT", 0))
    if action.operation == "fence_b1":
        return _replace_lane(state, action.lane, LaneModelStateV1("PUBLISH", 0))
    if action.operation == "init_store":
        assert action.index is not None
        overlap = config.weakening is WeakeningModeV1.OVERLAPPING_ACCESS and scratch[action.index] != 0
        scratch[action.index] = 0
        advanced = _advance_index(config, lane, _after_init(config))
        return _replace_lane(state, action.lane, advanced, scratch=tuple(scratch), race=state.race or overlap)
    if action.operation.startswith("barrier_arrive_"):
        barrier = "B0_WAIT" if action.operation.endswith("b0") else "B1_WAIT"
        waiting = _replace_lane(state, action.lane, LaneModelStateV1(barrier, 0))
        if all(participant.phase == barrier for participant in waiting.lanes):
            next_phase = "COUNT" if barrier == "B0_WAIT" else "PUBLISH"
            lanes = tuple(LaneModelStateV1(next_phase, 0) for _ in waiting.lanes)
            visible = waiting.scratch if next_phase == "PUBLISH" else waiting.visible
            return ModelStateV1(waiting.scratch, visible, waiting.outputs, lanes, waiting.race)
        return waiting
    if action.operation == "count_guard_false":
        advanced = _advance_index(config, lane, _after_count(config))
        return _replace_lane(state, action.lane, advanced)
    if action.operation == "atomic_add":
        assert action.index is not None
        scratch[action.index] += 1
        advanced = _advance_index(config, lane, _after_count(config))
        unordered_ordinary_atomic = (
            config.weakening is WeakeningModeV1.OVERLAPPING_ACCESS
            and action.index % config.lanes != action.lane
        )
        return _replace_lane(
            state, action.lane, advanced, scratch=tuple(scratch),
            race=state.race or unordered_ordinary_atomic,
        )
    if action.operation == "rmw_read":
        assert action.index is not None
        return _replace_lane(state, action.lane, LaneModelStateV1("RMW_WRITE", lane.index, scratch[action.index]))
    if action.operation == "rmw_write":
        assert action.index is not None and lane.pending is not None
        scratch[action.index] = lane.pending + 1
        advanced = LaneModelStateV1("COUNT", lane.index)
        advanced = _advance_index(config, advanced, _after_count(config))
        return _replace_lane(state, action.lane, advanced, scratch=tuple(scratch))
    if action.operation == "publish":
        assert action.index is not None
        outputs = list(state.outputs)
        source = state.scratch if config.weakening in {
            WeakeningModeV1.MISSING_B1, WeakeningModeV1.FENCE_ONLY,
        } else state.visible
        outputs[action.index] = source[action.index]
        advanced = _advance_index(config, lane, "DONE")
        return _replace_lane(state, action.lane, advanced, outputs=tuple(outputs))
    raise ModelCheckErrorV1(_ERROR)


def _expected(config: ReducedProtocolConfigV1) -> tuple[int, ...]:
    result = [0] * config.bins
    for key in config.keys:
        result[key] += 1
    return tuple(result)


def _classification(config: ReducedProtocolConfigV1, state: ModelStateV1) -> TerminalOutcomeV1 | None:
    enabled = _enabled(config, state)
    if state.race:
        return TerminalOutcomeV1.RACE
    if all(lane.phase == "DONE" for lane in state.lanes):
        observed = tuple(value if value is not None else -1 for value in state.outputs)
        return TerminalOutcomeV1.CORRECT if observed == _expected(config) else TerminalOutcomeV1.WRONG_OUTPUT
    if not enabled:
        return TerminalOutcomeV1.DEADLOCK
    return None


def _independent(left: ModelActionV1, right: ModelActionV1) -> bool:
    if left.lane == right.lane:
        return False
    if left.access == "global" or right.access == "global":
        return False
    if left.resource != right.resource:
        return True
    return left.access in {"local", "ordinary_read"} and right.access in {"local", "ordinary_read"}


def _renumber(path: tuple[ModelActionV1, ...], action: ModelActionV1) -> tuple[ModelActionV1, ...]:
    return path + (ModelActionV1(len(path), action.lane, action.operation, action.index, action.resource, action.access),)


def _jsonable(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_jsonable(item) for item in value]
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if type(value) in {str, int, bool, type(None)}:
        return value
    raise ModelCheckErrorV1(_ERROR)


def _state_hash(states: set[ModelStateV1]) -> str:
    encoded = [json.dumps(_jsonable(state), sort_keys=True, separators=(",", ":")) for state in states]
    payload = "\n".join(sorted(encoded)).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _explore(config: ReducedProtocolConfigV1, strategy: str, policy: str = "sound_v1") -> BoundedCheckEvidenceV1:
    config = _validate_config(config)
    initial = _initial(config)
    queue = deque([(initial, ())])
    seen = {initial}
    outcomes: set[TerminalOutcomeV1] = set()
    counterexample: ModelCounterexampleV1 | None = None
    transitions = pruned = dependent_seen = dependent_pruned = 0
    while queue:
        state, path = queue.popleft()
        outcome = _classification(config, state)
        if outcome is not None:
            outcomes.add(outcome)
            if outcome is not TerminalOutcomeV1.CORRECT and counterexample is None:
                if config.weakening is None:
                    raise ModelCheckErrorV1(_ERROR)
                counterexample = ModelCounterexampleV1(config.weakening, path, outcome, len(path), "minimal_replayable_counterexample")
            continue
        enabled = _enabled(config, state)
        pairs = tuple((left, right) for index, left in enumerate(enabled) for right in enabled[index + 1:])
        dependent_seen += sum(not _independent(left, right) for left, right in pairs)
        selected = enabled
        if strategy == "por" and len(enabled) > 1:
            if policy == "unsound_first_enabled":
                selected = enabled[:1]
            elif (
                policy == "sound_v1"
                and config.weakening is None
                and all(_independent(left, right) for left, right in pairs)
            ):
                # The ample-set proof is intentionally confined to the exact
                # protocol.  Weakenings change future enablement/dependencies;
                # their reduced checks remain unpruned and are still calibrated.
                selected = enabled[:1]
            elif policy != "sound_v1":
                raise ModelCheckErrorV1(_ERROR)
            pruned += len(enabled) - len(selected)
            # Sound POR only omits actions proven independent.  This field is a
            # direct calibration invariant, not a post-hoc assertion.
            dependent_pruned += sum(
                any(not _independent(omitted, kept) for kept in selected)
                for omitted in enabled[len(selected):]
            )
        for action in selected:
            transitions += 1
            successor = _step(config, state, action)
            if successor in seen:
                continue
            if len(seen) >= config.state_cap:
                return BoundedCheckEvidenceV1(
                    config, "full_unpruned" if strategy == "full" else f"por:{policy}",
                    CheckStatusV1.INCOMPLETE, len(seen), transitions, pruned,
                    dependent_seen, dependent_pruned, (), None, _state_hash(seen), True, _CLAIM,
                )
            seen.add(successor)
            queue.append((successor, _renumber(path, action)))
    ordered = tuple(sorted(outcomes, key=lambda item: item.value))
    return BoundedCheckEvidenceV1(
        config, "full_unpruned" if strategy == "full" else f"por:{policy}",
        CheckStatusV1.COMPLETE, len(seen), transitions, pruned,
        dependent_seen, dependent_pruned, ordered, counterexample,
        _state_hash(seen), False, _CLAIM,
    )


def explore_full_v1(config: ReducedProtocolConfigV1) -> BoundedCheckEvidenceV1:
    return _explore(config, "full")


def explore_por_v1(config: ReducedProtocolConfigV1, *, policy: str = "sound_v1") -> BoundedCheckEvidenceV1:
    if type(policy) is not str:
        raise ModelCheckErrorV1(_ERROR)
    return _explore(config, "por", policy)


def calibrate_por_v1(config: ReducedProtocolConfigV1, *, policy: str = "sound_v1") -> PORCalibrationEvidenceV1:
    full = explore_full_v1(config)
    reduced = explore_por_v1(config, policy=policy)
    outcome_equal = full.outcomes == reduced.outcomes
    presence_equal = (full.counterexample is None) == (reduced.counterexample is None)
    calibrated = (
        full.status is CheckStatusV1.COMPLETE
        and reduced.status is CheckStatusV1.COMPLETE
        and outcome_equal and presence_equal
        and reduced.dependent_pairs_pruned == 0
    )
    status = CheckStatusV1.COMPLETE if calibrated else CheckStatusV1.INCOMPLETE
    return PORCalibrationEvidenceV1(
        _validate_config(config), policy, full, reduced, outcome_equal,
        presence_equal, calibrated, status, _CLAIM,
    )


def replay_counterexample_v1(
    config: ReducedProtocolConfigV1,
    counterexample: ModelCounterexampleV1,
    *,
    require_terminal: bool = True,
) -> TerminalOutcomeV1 | None:
    config = _validate_config(config)
    if type(counterexample) is not ModelCounterexampleV1 or type(require_terminal) is not bool:
        raise ModelCheckErrorV1(_ERROR)
    state = _initial(config)
    for sequence, recorded in enumerate(counterexample.schedule):
        enabled = _enabled(config, state)
        matches = tuple(action for action in enabled if (
            action.lane, action.operation, action.index, action.resource, action.access
        ) == (
            recorded.lane, recorded.operation, recorded.index, recorded.resource, recorded.access
        ))
        if recorded.sequence != sequence or len(matches) != 1:
            raise ModelCheckErrorV1(_ERROR)
        state = _step(config, state, matches[0])
    outcome = _classification(config, state)
    if require_terminal and outcome is None:
        raise ModelCheckErrorV1(_ERROR)
    return outcome


def _exact_graph_equal(candidate: object, expected: object, active: set[int] | None = None) -> bool:
    if active is None:
        active = set()
    if type(candidate) is not type(expected):
        return False
    if type(expected) is tuple:
        marker = id(candidate)
        if marker in active:
            return False
        active.add(marker)
        try:
            return len(candidate) == len(expected) and all(
                _exact_graph_equal(left, right, active) for left, right in zip(candidate, expected)
            )
        finally:
            active.remove(marker)
    if is_dataclass(expected):
        marker = id(candidate)
        if marker in active:
            return False
        active.add(marker)
        try:
            return all(_exact_graph_equal(getattr(candidate, field.name), getattr(expected, field.name), active) for field in fields(expected))
        finally:
            active.remove(marker)
    if isinstance(expected, Enum):
        return candidate is expected
    return type(expected) in {str, int, bool, type(None)} and candidate == expected


def validate_bounded_check_evidence_v1(candidate: object) -> None:
    try:
        if type(candidate) is not BoundedCheckEvidenceV1 or candidate.status is not CheckStatusV1.COMPLETE or candidate.cap_exceeded is not False:
            raise ModelCheckErrorV1(_ERROR)
        expected = explore_full_v1(candidate.config) if candidate.strategy == "full_unpruned" else None
        if candidate.strategy.startswith("por:"):
            expected = explore_por_v1(candidate.config, policy=candidate.strategy.split(":", 1)[1])
        if expected is None or not _exact_graph_equal(candidate, expected):
            raise ModelCheckErrorV1(_ERROR)
    except ModelCheckErrorV1:
        raise
    except Exception as exc:
        raise ModelCheckErrorV1(_ERROR) from exc


def validate_por_calibration_v1(candidate: object) -> None:
    try:
        if type(candidate) is not PORCalibrationEvidenceV1 or candidate.calibrated is not True or candidate.status is not CheckStatusV1.COMPLETE:
            raise ModelCheckErrorV1(_ERROR)
        expected = calibrate_por_v1(candidate.config, policy=candidate.policy)
        if not _exact_graph_equal(candidate, expected):
            raise ModelCheckErrorV1(_ERROR)
    except ModelCheckErrorV1:
        raise
    except Exception as exc:
        raise ModelCheckErrorV1(_ERROR) from exc


def run_adversarial_slice4_v1(*, schedule_count: int = 256) -> AdversarialScheduleEvidenceV1:
    if type(schedule_count) is not int or not 1 <= schedule_count <= 256:
        raise ModelCheckErrorV1(_ERROR)
    morton = tuple(((index * 0x9E3779B1) ^ (index << 13)) & 0xFFFFFFFF for index in range(256))
    expected = [0] * 256
    for value in morton:
        expected[value & 0xFF] += 1
    expected_tuple = tuple(expected)
    schedule_hashes: list[str] = []
    histogram_hashes: list[str] = []
    correct = True
    for seed in range(schedule_count):
        schedule = list(range(64))
        random.Random(seed ^ 0xA5A5A5A5).shuffle(schedule)
        schedule_tuple = tuple(schedule)
        evidence = run_synchronization_abstract_machine_v1(morton, 256, 0, schedule=schedule_tuple)
        correct = correct and evidence.histogram == expected_tuple
        schedule_hashes.append(hashlib.sha256(bytes(schedule_tuple)).hexdigest())
        histogram_hashes.append(hashlib.sha256(json.dumps(evidence.histogram, separators=(",", ":")).encode("ascii")).hexdigest())
    return AdversarialScheduleEvidenceV1(
        64, 256, schedule_count, tuple(schedule_hashes), tuple(histogram_hashes),
        correct, False, "adversarial_non_exhaustive_slice4_only",
    )


def validate_adversarial_evidence_v1(candidate: object) -> None:
    try:
        if type(candidate) is not AdversarialScheduleEvidenceV1 or candidate.exhaustive is not False or candidate.all_correct is not True:
            raise ModelCheckErrorV1(_ERROR)
        expected = run_adversarial_slice4_v1(schedule_count=candidate.schedule_count)
        if not _exact_graph_equal(candidate, expected):
            raise ModelCheckErrorV1(_ERROR)
    except ModelCheckErrorV1:
        raise
    except Exception as exc:
        raise ModelCheckErrorV1(_ERROR) from exc
