"""Independent ResourceModel-v1 telemetry from immutable recording evidence.

Slice 10 is a pure reducer.  It does not instrument an adapter or runtime and it
makes no physical-residency, driver-byte, hidden-copy, overlap, contention, or
performance claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json

from .resource_model_v1 import (
    ResourceModelDiagnosticV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
)

SCHEMA_RESOURCE_MODEL_TELEMETRY_V1 = "relativity.resource-model.telemetry/v1"
_UNSUPPORTED_CLAIMS = (
    "contention", "driver_bytes", "hidden_copies", "overlap", "performance",
    "physical_residency",
)


class OutcomeV1(Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    NOT_READY = "NOT_READY"
    TIMED_OUT = "TIMED_OUT"


class AllocationStatusV1(Enum):
    LIVE = "LIVE"
    MAPPED = "MAPPED"
    IN_FLIGHT = "IN_FLIGHT"
    POISONED = "POISONED"
    RELEASED = "RELEASED"


class OperationKindV1(Enum):
    MAP = "MAP"
    UNMAP = "UNMAP"
    SUBMIT = "SUBMIT"
    COMPLETE = "COMPLETE"
    WAIT = "WAIT"
    COPY = "COPY"
    UPLOAD = "UPLOAD"
    DOWNLOAD = "DOWNLOAD"
    HANDOFF = "HANDOFF"
    PUBLICATION = "PUBLICATION"
    POISON = "POISON"
    RELEASE = "RELEASE"
    ZERO_NOOP = "ZERO_NOOP"


class CopyLegKindV1(Enum):
    HOST_MATERIALIZE = "HOST_MATERIALIZE"
    HOST_MAP_WRITE = "HOST_MAP_WRITE"
    BUFFER_TO_BUFFER = "BUFFER_TO_BUFFER"
    BUFFER_TO_HOST_STAGING = "BUFFER_TO_HOST_STAGING"
    HOST_OWNED_BYTES_COPY = "HOST_OWNED_BYTES_COPY"


@dataclass(frozen=True, slots=True)
class DurationEvidenceV1:
    duration_ns: int | None
    unavailable_reason: str | None


@dataclass(frozen=True, slots=True)
class AllocationFactV1:
    transition_id: int
    arena_id: str
    adapter_id: str
    allocation_id: str
    generation: int
    requested_capacity_bytes: int
    outcome: OutcomeV1
    duration: DurationEvidenceV1


@dataclass(frozen=True, slots=True)
class OperationFactV1:
    transition_id: int
    arena_id: str
    adapter_id: str
    operation_id: str
    kind: OperationKindV1
    outcome: OutcomeV1
    allocation_keys: tuple[tuple[str, int], ...]
    before_statuses: tuple[AllocationStatusV1, ...]
    after_statuses: tuple[AllocationStatusV1, ...]
    declared_copy_legs: tuple[CopyLegKindV1, ...]
    duration: DurationEvidenceV1


@dataclass(frozen=True, slots=True)
class CopyLegEvidenceV1:
    transition_id: int
    arena_id: str
    adapter_id: str
    operation_id: str
    kind: CopyLegKindV1
    byte_count: int
    outcome: OutcomeV1
    duration: DurationEvidenceV1


@dataclass(frozen=True, slots=True)
class AllocationSnapshotEvidenceV1:
    arena_id: str
    adapter_id: str
    allocation_id: str
    generation: int
    requested_capacity_bytes: int
    status: AllocationStatusV1


@dataclass(frozen=True, slots=True)
class TelemetryLedgerV1:
    arena_id: str
    adapter_id: str
    facts: tuple[AllocationFactV1 | OperationFactV1 | CopyLegEvidenceV1, ...]
    final_allocation_snapshots: tuple[AllocationSnapshotEvidenceV1, ...]


@dataclass(frozen=True, slots=True)
class CopyLegTelemetryV1:
    kind: CopyLegKindV1
    succeeded_count: int
    succeeded_bytes: int
    failed_count: int
    failed_bytes: int


@dataclass(frozen=True, slots=True)
class DurationTelemetryV1:
    measured_count: int
    total_duration_ns: int | None
    unavailable_count: int
    unavailable_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResourceModelTelemetryV1:
    schema: str
    enabled: bool
    arena_id: str | None
    adapter_id: str | None
    requested_bytes_allocated: int
    operation_counts: tuple[tuple[str, int], ...]
    zero_noop_count: int
    adapter_payload_copy_legs: tuple[CopyLegTelemetryV1, ...]
    host_materialization: CopyLegTelemetryV1
    transition_outcomes: tuple[int, int, int, int]
    map_count: int
    unmap_count: int
    submission_count: int
    completion_count: int
    wait_count: int
    handoff_count: int
    publication_count: int
    poison_count: int
    release_count: int
    allocation_statuses: tuple[AllocationSnapshotEvidenceV1, ...]
    peak_live_requested_capacity: int | None
    durations: DurationTelemetryV1


def _rm016(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM016", path, message))


def _guard(path: str, function):
    try:
        return function()
    except ResourceModelValidationErrorV1:
        raise
    except Exception:
        _rm016(path, "malformed or throwing telemetry evidence")


def _exact_id(value: object, path: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        _rm016(path, "must be an exact nonempty NUL-free string")
    return value


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        _rm016(path, "must be an exact u64 integer")
    lower = 1 if positive else 0
    if not lower <= value <= U64_MAX:
        _rm016(path, "must be in u64 range")
    return value


def _checked_add(left: int, right: int, path: str) -> int:
    if left > U64_MAX - right:
        _rm016(path, "u64 telemetry total overflow")
    return left + right


def _exact_tuple(value: object, path: str) -> tuple:
    if type(value) is not tuple:
        _rm016(path, "must be an exact immutable tuple")
    return value


def _validate_duration(value: object, path: str) -> DurationEvidenceV1:
    if type(value) is not DurationEvidenceV1:
        _rm016(path, "must be an exact DurationEvidenceV1")
    duration = value
    if duration.duration_ns is None:
        reason = _exact_id(duration.unavailable_reason, f"{path}.unavailable_reason")
        if reason.lower() in {"0", "timing0"}:
            _rm016(f"{path}.unavailable_reason", "unavailable timing cannot be encoded as zero")
    else:
        _u64(duration.duration_ns, f"{path}.duration_ns")
        if duration.unavailable_reason is not None:
            _rm016(f"{path}.unavailable_reason", "measured duration cannot have an unavailable reason")
    return duration


def _validate_identity(arena_id: object, adapter_id: object, ledger: TelemetryLedgerV1,
                       path: str) -> None:
    if _exact_id(arena_id, f"{path}.arena_id") != ledger.arena_id:
        _rm016(f"{path}.arena_id", "foreign arena identity")
    if _exact_id(adapter_id, f"{path}.adapter_id") != ledger.adapter_id:
        _rm016(f"{path}.adapter_id", "foreign adapter identity")


def _validate_key(value: object, path: str) -> tuple[str, int]:
    if type(value) is not tuple or len(value) != 2:
        _rm016(path, "allocation key must be an exact pair")
    return _exact_id(value[0], f"{path}[0]"), _u64(value[1], f"{path}[1]", positive=True)


def _validate_operation_shape(fact: OperationFactV1, path: str) -> None:
    _exact_id(fact.operation_id, f"{path}.operation_id")
    if type(fact.kind) is not OperationKindV1:
        _rm016(f"{path}.kind", "must be an exact OperationKindV1")
    if type(fact.outcome) is not OutcomeV1:
        _rm016(f"{path}.outcome", "must be an exact OutcomeV1")
    keys = _exact_tuple(fact.allocation_keys, f"{path}.allocation_keys")
    before = _exact_tuple(fact.before_statuses, f"{path}.before_statuses")
    after = _exact_tuple(fact.after_statuses, f"{path}.after_statuses")
    legs = _exact_tuple(fact.declared_copy_legs, f"{path}.declared_copy_legs")
    if not (len(keys) == len(before) == len(after)):
        _rm016(path, "allocation keys and before/after states must have equal length")
    seen: set[tuple[str, int]] = set()
    for index, value in enumerate(keys):
        key = _validate_key(value, f"{path}.allocation_keys[{index}]")
        if key in seen:
            _rm016(f"{path}.allocation_keys", "duplicate allocation key")
        seen.add(key)
    for field_name, statuses in (("before_statuses", before), ("after_statuses", after)):
        for index, status in enumerate(statuses):
            if type(status) is not AllocationStatusV1:
                _rm016(f"{path}.{field_name}[{index}]", "must be an exact AllocationStatusV1")
    for index, leg in enumerate(legs):
        if type(leg) is not CopyLegKindV1:
            _rm016(f"{path}.declared_copy_legs[{index}]", "must be an exact CopyLegKindV1")
    copy_kind = fact.kind in {OperationKindV1.COPY, OperationKindV1.UPLOAD, OperationKindV1.DOWNLOAD}
    if copy_kind != bool(legs):
        _rm016(f"{path}.declared_copy_legs", "copy operations must declare every leg and only copy operations may declare legs")
    if fact.kind is OperationKindV1.ZERO_NOOP:
        if keys or legs or fact.outcome is not OutcomeV1.SUCCEEDED:
            _rm016(path, "ZERO_NOOP must be successful and carry no runtime allocation or copy evidence")
    elif not keys:
        _rm016(f"{path}.allocation_keys", "runtime operation requires allocation evidence")
    _validate_duration(fact.duration, f"{path}.duration")


def _allowed_transition(kind: OperationKindV1, outcome: OutcomeV1,
                        before: AllocationStatusV1, after: AllocationStatusV1) -> bool:
    if kind is OperationKindV1.MAP:
        return (
            outcome is OutcomeV1.SUCCEEDED and before is AllocationStatusV1.LIVE and after is AllocationStatusV1.MAPPED
        ) or (
            outcome in {OutcomeV1.FAILED, OutcomeV1.NOT_READY} and before is after and before is AllocationStatusV1.LIVE
        )
    if kind is OperationKindV1.UNMAP:
        return (
            outcome is OutcomeV1.SUCCEEDED and before is AllocationStatusV1.MAPPED and after is AllocationStatusV1.LIVE
        ) or (
            outcome is OutcomeV1.FAILED and before is AllocationStatusV1.MAPPED
            and after is AllocationStatusV1.POISONED
        )
    if kind is OperationKindV1.SUBMIT:
        return (
            outcome is OutcomeV1.SUCCEEDED and before is AllocationStatusV1.LIVE and after is AllocationStatusV1.IN_FLIGHT
        ) or (
            outcome in {OutcomeV1.FAILED, OutcomeV1.NOT_READY} and before is after and before is AllocationStatusV1.LIVE
        )
    if kind is OperationKindV1.COMPLETE:
        return before is AllocationStatusV1.IN_FLIGHT and after is AllocationStatusV1.LIVE and outcome in {
            OutcomeV1.SUCCEEDED, OutcomeV1.FAILED,
        }
    if kind is OperationKindV1.WAIT:
        if outcome is OutcomeV1.TIMED_OUT:
            return before is after and before is AllocationStatusV1.IN_FLIGHT
        return before is AllocationStatusV1.IN_FLIGHT and after is AllocationStatusV1.LIVE and outcome in {
            OutcomeV1.SUCCEEDED, OutcomeV1.FAILED,
        }
    if kind is OperationKindV1.POISON:
        return outcome is OutcomeV1.SUCCEEDED and before in {
            AllocationStatusV1.LIVE, AllocationStatusV1.IN_FLIGHT,
        } and after is AllocationStatusV1.POISONED
    if kind is OperationKindV1.RELEASE:
        if outcome is OutcomeV1.SUCCEEDED:
            return before in {AllocationStatusV1.LIVE, AllocationStatusV1.POISONED} and after is AllocationStatusV1.RELEASED
        return outcome is OutcomeV1.FAILED and before is after and before in {
            AllocationStatusV1.LIVE, AllocationStatusV1.POISONED,
        }
    return before is after and before in {AllocationStatusV1.LIVE, AllocationStatusV1.POISONED}


def _copy_zero(kind: CopyLegKindV1) -> CopyLegTelemetryV1:
    return CopyLegTelemetryV1(kind, 0, 0, 0, 0)


_EMPTY = ResourceModelTelemetryV1(
    SCHEMA_RESOURCE_MODEL_TELEMETRY_V1, False, None, None, 0, (), 0, (),
    _copy_zero(CopyLegKindV1.HOST_MATERIALIZE), (0, 0, 0, 0),
    0, 0, 0, 0, 0, 0, 0, 0, 0, (), None,
    DurationTelemetryV1(0, None, 0, ()),
)


def empty_resource_model_telemetry_v1() -> ResourceModelTelemetryV1:
    """Return the exact immutable disabled telemetry value."""
    return _EMPTY


def aggregate_resource_model_telemetry_v1(
    ledger: TelemetryLedgerV1,
    *,
    enabled: bool = True,
) -> ResourceModelTelemetryV1:
    """Validate a complete ordered ledger and independently reduce exact facts."""
    if type(enabled) is not bool:
        _rm016("enabled", "must be an exact bool")
    if not enabled:
        return _EMPTY
    return _guard("ledger", lambda: _aggregate(ledger))


def _aggregate(value: object) -> ResourceModelTelemetryV1:
    if type(value) is not TelemetryLedgerV1:
        _rm016("ledger", "must be an exact TelemetryLedgerV1")
    ledger = value
    _exact_id(ledger.arena_id, "ledger.arena_id")
    _exact_id(ledger.adapter_id, "ledger.adapter_id")
    facts = _exact_tuple(ledger.facts, "ledger.facts")
    snapshots = _exact_tuple(ledger.final_allocation_snapshots, "ledger.final_allocation_snapshots")

    states: dict[tuple[str, int], AllocationStatusV1] = {}
    capacities: dict[tuple[str, int], int] = {}
    allocation_attempts: set[tuple[str, int]] = set()
    operation_ids: set[str] = set()
    requested_total = 0
    live_capacity = 0
    peak_capacity: int | None = None
    operation_counts: dict[str, int] = {}
    zero_noops = 0
    outcomes = {item: 0 for item in OutcomeV1}
    count_kinds = {item: 0 for item in OperationKindV1}
    copy_rows = {item: [0, 0, 0, 0] for item in CopyLegKindV1}
    measured_count = 0
    measured_total = 0
    unavailable_count = 0
    unavailable_reasons: set[str] = set()
    expected_legs: tuple[CopyLegKindV1, ...] = ()
    expected_leg_index = 0
    expected_leg_operation: str | None = None

    def add_duration(duration: DurationEvidenceV1) -> None:
        nonlocal measured_count, measured_total, unavailable_count
        exact = _validate_duration(duration, "fact.duration")
        if exact.duration_ns is None:
            unavailable_count = _checked_add(unavailable_count, 1, "durations.unavailable_count")
            assert exact.unavailable_reason is not None
            unavailable_reasons.add(exact.unavailable_reason)
        else:
            measured_count = _checked_add(measured_count, 1, "durations.measured_count")
            measured_total = _checked_add(measured_total, exact.duration_ns, "durations.total_duration_ns")

    for index, fact in enumerate(facts):
        path = f"ledger.facts[{index}]"
        expected_id = index + 1
        if type(fact) not in {AllocationFactV1, OperationFactV1, CopyLegEvidenceV1}:
            _rm016(path, "must be an exact telemetry fact record")
        transition_id = _u64(fact.transition_id, f"{path}.transition_id", positive=True)
        if transition_id != expected_id:
            _rm016(f"{path}.transition_id", "transition ids must be unique, contiguous, and strictly monotonic from one")
        _validate_identity(fact.arena_id, fact.adapter_id, ledger, path)

        if type(fact) is CopyLegEvidenceV1:
            if expected_leg_operation is None or expected_leg_index >= len(expected_legs):
                _rm016(path, "undeclared hidden copy leg")
            _exact_id(fact.operation_id, f"{path}.operation_id")
            if fact.operation_id != expected_leg_operation:
                _rm016(f"{path}.operation_id", "copy leg belongs to a foreign operation")
            if type(fact.kind) is not CopyLegKindV1 or fact.kind is not expected_legs[expected_leg_index]:
                _rm016(f"{path}.kind", "copy legs must exactly match declared kind and order")
            count = _u64(fact.byte_count, f"{path}.byte_count")
            if type(fact.outcome) is not OutcomeV1 or fact.outcome not in {OutcomeV1.SUCCEEDED, OutcomeV1.FAILED}:
                _rm016(f"{path}.outcome", "copy leg outcome must be SUCCEEDED or FAILED")
            add_duration(fact.duration)
            row = copy_rows[fact.kind]
            slot = 0 if fact.outcome is OutcomeV1.SUCCEEDED else 2
            row[slot] = _checked_add(row[slot], 1, f"copy_legs.{fact.kind.value}.count")
            row[slot + 1] = _checked_add(row[slot + 1], count, f"copy_legs.{fact.kind.value}.bytes")
            expected_leg_index += 1
            if expected_leg_index == len(expected_legs):
                expected_legs = ()
                expected_leg_index = 0
                expected_leg_operation = None
            continue

        if expected_leg_operation is not None:
            _rm016(path, "declared copy legs are missing before the next transition")

        if type(fact) is AllocationFactV1:
            allocation_id = _exact_id(fact.allocation_id, f"{path}.allocation_id")
            generation = _u64(fact.generation, f"{path}.generation", positive=True)
            capacity = _u64(fact.requested_capacity_bytes, f"{path}.requested_capacity_bytes")
            if type(fact.outcome) is not OutcomeV1 or fact.outcome not in {OutcomeV1.SUCCEEDED, OutcomeV1.FAILED}:
                _rm016(f"{path}.outcome", "allocation outcome must be SUCCEEDED or FAILED")
            key = (allocation_id, generation)
            if key in allocation_attempts:
                _rm016(path, "duplicate allocation-generation fact")
            allocation_attempts.add(key)
            add_duration(fact.duration)
            if fact.outcome is OutcomeV1.SUCCEEDED:
                if capacity == 0:
                    _rm016(f"{path}.requested_capacity_bytes", "zero resources cannot create physical allocation facts")
                states[key] = AllocationStatusV1.LIVE
                capacities[key] = capacity
                requested_total = _checked_add(requested_total, capacity, "requested_bytes_allocated")
                live_capacity = _checked_add(live_capacity, capacity, "live_requested_capacity")
                peak_capacity = live_capacity if peak_capacity is None else max(peak_capacity, live_capacity)
            continue

        assert type(fact) is OperationFactV1
        _validate_operation_shape(fact, path)
        if fact.operation_id in operation_ids:
            _rm016(f"{path}.operation_id", "duplicate operation id")
        operation_ids.add(fact.operation_id)
        add_duration(fact.duration)
        if fact.kind is OperationKindV1.ZERO_NOOP:
            zero_noops = _checked_add(zero_noops, 1, "zero_noop_count")
            continue
        operation_counts[fact.kind.value] = _checked_add(
            operation_counts.get(fact.kind.value, 0), 1, f"operation_counts.{fact.kind.value}"
        )
        count_kinds[fact.kind] = _checked_add(count_kinds[fact.kind], 1, f"counts.{fact.kind.value}")
        outcomes[fact.outcome] = _checked_add(outcomes[fact.outcome], 1, f"outcomes.{fact.outcome.value}")
        for key_value, before, after in zip(fact.allocation_keys, fact.before_statuses, fact.after_statuses):
            key = _validate_key(key_value, f"{path}.allocation_keys")
            current = states.get(key)
            if current is None:
                _rm016(f"{path}.allocation_keys", "operation references absent or failed allocation")
            if current is not before:
                _rm016(f"{path}.before_statuses", "ordered fact does not match current allocation state")
            if not _allowed_transition(fact.kind, fact.outcome, before, after):
                _rm016(path, "impossible operation state transition")
            states[key] = after
            if fact.kind is OperationKindV1.RELEASE and fact.outcome is OutcomeV1.SUCCEEDED:
                capacity = capacities[key]
                if capacity > live_capacity:
                    _rm016(path, "release exceeds live requested capacity")
                live_capacity -= capacity
        if fact.declared_copy_legs:
            expected_legs = fact.declared_copy_legs
            expected_leg_operation = fact.operation_id

    if expected_leg_operation is not None:
        _rm016("ledger.facts", "ledger ended before every declared copy leg was recorded")

    validated_snapshots: list[AllocationSnapshotEvidenceV1] = []
    previous_key: tuple[str, int] | None = None
    snapshot_keys: set[tuple[str, int]] = set()
    for index, snapshot in enumerate(snapshots):
        path = f"ledger.final_allocation_snapshots[{index}]"
        if type(snapshot) is not AllocationSnapshotEvidenceV1:
            _rm016(path, "must be an exact AllocationSnapshotEvidenceV1")
        _validate_identity(snapshot.arena_id, snapshot.adapter_id, ledger, path)
        key = (_exact_id(snapshot.allocation_id, f"{path}.allocation_id"),
               _u64(snapshot.generation, f"{path}.generation", positive=True))
        capacity = _u64(snapshot.requested_capacity_bytes, f"{path}.requested_capacity_bytes", positive=True)
        if type(snapshot.status) is not AllocationStatusV1:
            _rm016(f"{path}.status", "must be an exact AllocationStatusV1")
        if previous_key is not None and key <= previous_key:
            _rm016(path, "final snapshots must be unique and canonically ordered")
        previous_key = key
        snapshot_keys.add(key)
        if key not in states or states[key] is not snapshot.status or capacities[key] != capacity:
            _rm016(path, "final snapshot does not exactly match ordered allocation facts")
        validated_snapshots.append(snapshot)
    if snapshot_keys != set(states):
        _rm016("ledger.final_allocation_snapshots", "must completely cover successful allocation facts")

    host_values = copy_rows[CopyLegKindV1.HOST_MATERIALIZE]
    host = CopyLegTelemetryV1(CopyLegKindV1.HOST_MATERIALIZE, *host_values)
    payload_rows = tuple(
        CopyLegTelemetryV1(kind, *copy_rows[kind])
        for kind in CopyLegKindV1
        if kind is not CopyLegKindV1.HOST_MATERIALIZE and any(copy_rows[kind])
    )
    return ResourceModelTelemetryV1(
        SCHEMA_RESOURCE_MODEL_TELEMETRY_V1,
        True,
        ledger.arena_id,
        ledger.adapter_id,
        requested_total,
        tuple(sorted(operation_counts.items())),
        zero_noops,
        payload_rows,
        host,
        (outcomes[OutcomeV1.SUCCEEDED], outcomes[OutcomeV1.FAILED],
         outcomes[OutcomeV1.NOT_READY], outcomes[OutcomeV1.TIMED_OUT]),
        count_kinds[OperationKindV1.MAP],
        count_kinds[OperationKindV1.UNMAP],
        count_kinds[OperationKindV1.SUBMIT],
        count_kinds[OperationKindV1.COMPLETE],
        count_kinds[OperationKindV1.WAIT],
        count_kinds[OperationKindV1.HANDOFF],
        count_kinds[OperationKindV1.PUBLICATION],
        count_kinds[OperationKindV1.POISON],
        count_kinds[OperationKindV1.RELEASE],
        tuple(validated_snapshots),
        peak_capacity,
        DurationTelemetryV1(
            measured_count,
            measured_total if measured_count else None,
            unavailable_count,
            tuple(sorted(unavailable_reasons)),
        ),
    )


def _copy_payload(row: CopyLegTelemetryV1) -> dict[str, object]:
    return {
        "kind": row.kind.value,
        "succeeded_count": row.succeeded_count,
        "succeeded_bytes": row.succeeded_bytes,
        "failed_count": row.failed_count,
        "failed_bytes": row.failed_bytes,
    }


def _validate_copy_telemetry(
    value: object, path: str, *, expected_kind: CopyLegKindV1 | None = None,
) -> CopyLegTelemetryV1:
    if type(value) is not CopyLegTelemetryV1:
        _rm016(path, "must be an exact CopyLegTelemetryV1")
    row = value
    if type(row.kind) is not CopyLegKindV1:
        _rm016(f"{path}.kind", "must be an exact CopyLegKindV1")
    if expected_kind is not None and row.kind is not expected_kind:
        _rm016(f"{path}.kind", "unexpected copy-leg telemetry kind")
    for name in ("succeeded_count", "succeeded_bytes", "failed_count", "failed_bytes"):
        _u64(getattr(row, name), f"{path}.{name}")
    return row


def validate_resource_model_telemetry_v1(
    value: ResourceModelTelemetryV1,
) -> ResourceModelTelemetryV1:
    """Independently validate the exact aggregate shape before serialization."""
    return _guard("telemetry", lambda: _validate_telemetry(value))


def _validate_telemetry(value: object) -> ResourceModelTelemetryV1:
    if type(value) is not ResourceModelTelemetryV1:
        _rm016("telemetry", "must be an exact ResourceModelTelemetryV1")
    telemetry = value
    if type(telemetry.schema) is not str or telemetry.schema != SCHEMA_RESOURCE_MODEL_TELEMETRY_V1:
        _rm016("telemetry.schema", "must be the exact ResourceModel telemetry schema")
    if type(telemetry.enabled) is not bool:
        _rm016("telemetry.enabled", "must be an exact bool")
    if not telemetry.enabled:
        if telemetry != _EMPTY:
            _rm016("telemetry", "disabled telemetry must be the exact empty value")
        return telemetry

    arena_id = _exact_id(telemetry.arena_id, "telemetry.arena_id")
    adapter_id = _exact_id(telemetry.adapter_id, "telemetry.adapter_id")
    requested = _u64(telemetry.requested_bytes_allocated, "telemetry.requested_bytes_allocated")

    operation_counts = _exact_tuple(telemetry.operation_counts, "telemetry.operation_counts")
    allowed_names = {kind.value for kind in OperationKindV1 if kind is not OperationKindV1.ZERO_NOOP}
    previous_name: str | None = None
    counts: dict[str, int] = {}
    for index, item in enumerate(operation_counts):
        path = f"telemetry.operation_counts[{index}]"
        if type(item) is not tuple or len(item) != 2:
            _rm016(path, "must be an exact kind/count pair")
        name = item[0]
        if type(name) is not str or name not in allowed_names:
            _rm016(f"{path}[0]", "must name an exact runtime OperationKindV1")
        count = _u64(item[1], f"{path}[1]", positive=True)
        if previous_name is not None and name <= previous_name:
            _rm016(path, "operation counts must be unique and canonically ordered")
        previous_name = name
        counts[name] = count
    _u64(telemetry.zero_noop_count, "telemetry.zero_noop_count")

    rows = _exact_tuple(
        telemetry.adapter_payload_copy_legs, "telemetry.adapter_payload_copy_legs",
    )
    previous_kind = -1
    kind_order = {kind: index for index, kind in enumerate(CopyLegKindV1)}
    for index, item in enumerate(rows):
        row = _validate_copy_telemetry(item, f"telemetry.adapter_payload_copy_legs[{index}]")
        if row.kind is CopyLegKindV1.HOST_MATERIALIZE:
            _rm016(f"telemetry.adapter_payload_copy_legs[{index}].kind", "host materialization has a dedicated field")
        order = kind_order[row.kind]
        if order <= previous_kind:
            _rm016("telemetry.adapter_payload_copy_legs", "copy rows must be unique and canonically ordered")
        if not any((row.succeeded_count, row.succeeded_bytes, row.failed_count, row.failed_bytes)):
            _rm016(f"telemetry.adapter_payload_copy_legs[{index}]", "empty copy rows must be omitted")
        previous_kind = order
    _validate_copy_telemetry(
        telemetry.host_materialization, "telemetry.host_materialization",
        expected_kind=CopyLegKindV1.HOST_MATERIALIZE,
    )

    outcomes = _exact_tuple(telemetry.transition_outcomes, "telemetry.transition_outcomes")
    if len(outcomes) != 4:
        _rm016("telemetry.transition_outcomes", "must contain four exact outcome counts")
    outcome_total = 0
    for index, count in enumerate(outcomes):
        outcome_total = _checked_add(
            outcome_total, _u64(count, f"telemetry.transition_outcomes[{index}]"),
            "telemetry.transition_outcomes",
        )
    operation_total = 0
    for count in counts.values():
        operation_total = _checked_add(operation_total, count, "telemetry.operation_counts")
    if outcome_total != operation_total:
        _rm016("telemetry.transition_outcomes", "must exactly total runtime operations")

    named_counts = {
        OperationKindV1.MAP: telemetry.map_count,
        OperationKindV1.UNMAP: telemetry.unmap_count,
        OperationKindV1.SUBMIT: telemetry.submission_count,
        OperationKindV1.COMPLETE: telemetry.completion_count,
        OperationKindV1.WAIT: telemetry.wait_count,
        OperationKindV1.HANDOFF: telemetry.handoff_count,
        OperationKindV1.PUBLICATION: telemetry.publication_count,
        OperationKindV1.POISON: telemetry.poison_count,
        OperationKindV1.RELEASE: telemetry.release_count,
    }
    for kind, value_count in named_counts.items():
        count = _u64(value_count, f"telemetry.{kind.value.lower()}_count")
        if count != counts.get(kind.value, 0):
            _rm016(f"telemetry.{kind.value.lower()}_count", "must match operation_counts")

    snapshots = _exact_tuple(telemetry.allocation_statuses, "telemetry.allocation_statuses")
    previous_key: tuple[str, int] | None = None
    capacity_total = 0
    maximum_capacity = 0
    for index, item in enumerate(snapshots):
        path = f"telemetry.allocation_statuses[{index}]"
        if type(item) is not AllocationSnapshotEvidenceV1:
            _rm016(path, "must be an exact AllocationSnapshotEvidenceV1")
        if _exact_id(item.arena_id, f"{path}.arena_id") != arena_id:
            _rm016(f"{path}.arena_id", "foreign arena identity")
        if _exact_id(item.adapter_id, f"{path}.adapter_id") != adapter_id:
            _rm016(f"{path}.adapter_id", "foreign adapter identity")
        key = (_exact_id(item.allocation_id, f"{path}.allocation_id"),
               _u64(item.generation, f"{path}.generation", positive=True))
        capacity = _u64(item.requested_capacity_bytes, f"{path}.requested_capacity_bytes", positive=True)
        if type(item.status) is not AllocationStatusV1:
            _rm016(f"{path}.status", "must be an exact AllocationStatusV1")
        if previous_key is not None and key <= previous_key:
            _rm016(path, "allocation statuses must be unique and canonically ordered")
        previous_key = key
        capacity_total = _checked_add(capacity_total, capacity, "telemetry.allocation_statuses")
        maximum_capacity = max(maximum_capacity, capacity)
    if capacity_total != requested:
        _rm016("telemetry.requested_bytes_allocated", "must equal retained allocation capacities")
    peak = telemetry.peak_live_requested_capacity
    if snapshots:
        peak_value = _u64(peak, "telemetry.peak_live_requested_capacity", positive=True)
        if peak_value < maximum_capacity or peak_value > requested:
            _rm016("telemetry.peak_live_requested_capacity", "must be bounded by retained capacities")
    elif peak is not None:
        _rm016("telemetry.peak_live_requested_capacity", "must be None without allocations")

    duration = telemetry.durations
    if type(duration) is not DurationTelemetryV1:
        _rm016("telemetry.durations", "must be an exact DurationTelemetryV1")
    measured = _u64(duration.measured_count, "telemetry.durations.measured_count")
    if measured == 0:
        if duration.total_duration_ns is not None:
            _rm016("telemetry.durations.total_duration_ns", "must be None without measurements")
    else:
        _u64(duration.total_duration_ns, "telemetry.durations.total_duration_ns")
    unavailable = _u64(duration.unavailable_count, "telemetry.durations.unavailable_count")
    reasons = _exact_tuple(duration.unavailable_reasons, "telemetry.durations.unavailable_reasons")
    previous_reason: str | None = None
    for index, reason_value in enumerate(reasons):
        reason = _exact_id(reason_value, f"telemetry.durations.unavailable_reasons[{index}]")
        if previous_reason is not None and reason <= previous_reason:
            _rm016("telemetry.durations.unavailable_reasons", "reasons must be unique and canonically ordered")
        previous_reason = reason
    if bool(unavailable) != bool(reasons):
        _rm016("telemetry.durations.unavailable_reasons", "must exactly represent unavailable durations")
    return telemetry


def dump_resource_model_telemetry_v1(value: ResourceModelTelemetryV1) -> str:
    """Serialize exact validated telemetry as compact canonical ASCII JSON."""
    value = validate_resource_model_telemetry_v1(value)
    payload = {
        "schema": value.schema,
        "enabled": value.enabled,
        "arena_id": value.arena_id,
        "adapter_id": value.adapter_id,
        "requested_bytes_allocated": value.requested_bytes_allocated,
        "operation_counts": [{"kind": kind, "count": count} for kind, count in value.operation_counts],
        "zero_noop_count": value.zero_noop_count,
        "adapter_payload_copy_legs": [_copy_payload(row) for row in value.adapter_payload_copy_legs],
        "host_materialization": _copy_payload(value.host_materialization),
        "transition_outcomes": {
            "succeeded": value.transition_outcomes[0],
            "failed": value.transition_outcomes[1],
            "not_ready": value.transition_outcomes[2],
            "timed_out": value.transition_outcomes[3],
        },
        "map_count": value.map_count,
        "unmap_count": value.unmap_count,
        "submission_count": value.submission_count,
        "completion_count": value.completion_count,
        "wait_count": value.wait_count,
        "handoff_count": value.handoff_count,
        "publication_count": value.publication_count,
        "poison_count": value.poison_count,
        "release_count": value.release_count,
        "allocation_statuses": [
            {
                "arena_id": item.arena_id,
                "adapter_id": item.adapter_id,
                "allocation_id": item.allocation_id,
                "generation": item.generation,
                "requested_capacity_bytes": item.requested_capacity_bytes,
                "status": item.status.value,
            }
            for item in value.allocation_statuses
        ],
        "peak_live_requested_capacity": value.peak_live_requested_capacity,
        "durations": {
            "measured_count": value.durations.measured_count,
            "total_duration_ns": value.durations.total_duration_ns,
            "unavailable_count": value.durations.unavailable_count,
            "unavailable_reasons": list(value.durations.unavailable_reasons),
        },
        "unsupported_claims": list(_UNSUPPORTED_CLAIMS),
    }
    return json.dumps(
        payload, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


__all__ = (
    "AllocationFactV1",
    "AllocationSnapshotEvidenceV1",
    "AllocationStatusV1",
    "CopyLegEvidenceV1",
    "CopyLegKindV1",
    "CopyLegTelemetryV1",
    "DurationEvidenceV1",
    "DurationTelemetryV1",
    "OperationFactV1",
    "OperationKindV1",
    "OutcomeV1",
    "ResourceModelTelemetryV1",
    "SCHEMA_RESOURCE_MODEL_TELEMETRY_V1",
    "TelemetryLedgerV1",
    "aggregate_resource_model_telemetry_v1",
    "dump_resource_model_telemetry_v1",
    "empty_resource_model_telemetry_v1",
    "validate_resource_model_telemetry_v1",
)
