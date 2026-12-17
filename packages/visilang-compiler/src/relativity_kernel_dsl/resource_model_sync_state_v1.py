"""Private ResourceModel-v1 allocation interval synchronization state.

Slice 4 is an immutable, pure recording model.  It contains no adapter bytes,
map behavior, pending operations, completion behavior, arena, or native runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json

from .resource_model_v1 import MemoryDomainV1, U64_MAX, _fail


SCHEMA_ALLOCATION_SYNC_SNAPSHOT_V1 = (
    "relativity.resource-model.allocation-sync-snapshot/v1"
)


class SyncStatusV1(Enum):
    IDLE = "IDLE"


class TransitionKindV1(Enum):
    READ_VALIDATED = "READ_VALIDATED"
    WRITE_PUBLISHED = "WRITE_PUBLISHED"


@dataclass(frozen=True, slots=True)
class InitializedIntervalV1:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class WriterVersionStampV1:
    start: int
    end: int
    last_writer_domain: MemoryDomainV1
    writer_node_id: str
    version: int
    publication_sequence: int


@dataclass(frozen=True, slots=True)
class TransitionFactV1:
    """Bounded append-only fact shape; no telemetry sink exists in Slice 4."""

    allocation_id: str
    generation: int
    start: int
    end: int
    kind: TransitionKindV1
    domain: MemoryDomainV1 | None
    node_id: str | None
    version: int | None
    publication_sequence: int

    def __post_init__(self) -> None:
        _validate_transition_fact(self)


@dataclass(frozen=True, slots=True)
class AllocationSyncSnapshotV1:
    allocation_id: str
    generation: int
    capacity_bytes: int
    status: SyncStatusV1
    initialized_intervals: tuple[InitializedIntervalV1, ...]
    writer_versions: tuple[WriterVersionStampV1, ...]
    active_map: None
    pending_ops: tuple[()]
    completed_tokens: tuple[()]
    publication_sequence: int

    def __post_init__(self) -> None:
        _validate_snapshot(self)


def _sync_fail(path: str, message: str, *, uninitialized: bool = False) -> None:
    _fail("RM009" if uninitialized else "RM008", path, message)


def _exact_id(value: object, path: str) -> str:
    if type(value) is not str:
        _sync_fail(path, "must be an exact string")
    if not value:
        _sync_fail(path, "must be nonempty")
    if "\x00" in value:
        _sync_fail(path, "must be NUL-free")
    return value


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        _sync_fail(path, "must be an exact u64 integer")
    lower = 1 if positive else 0
    if not lower <= value <= U64_MAX:
        qualifier = "positive " if positive else ""
        _sync_fail(path, f"must be a {qualifier}u64 integer")
    return value


def _range(start: object, length: object, capacity: int) -> tuple[int, int]:
    exact_start = _u64(start, "operation.start")
    exact_length = _u64(length, "operation.length", positive=True)
    if exact_start > U64_MAX - exact_length:
        _sync_fail("operation", "interval end exceeds u64")
    end = exact_start + exact_length
    if end > capacity:
        _sync_fail("operation", "interval exceeds allocation capacity")
    return exact_start, end


def _validate_initialized(value: object, path: str, capacity: int) -> InitializedIntervalV1:
    if type(value) is not InitializedIntervalV1:
        _sync_fail(path, "must be an exact InitializedIntervalV1")
    interval = value
    start = _u64(interval.start, f"{path}.start")
    end = _u64(interval.end, f"{path}.end", positive=True)
    if start >= end:
        _sync_fail(path, "initialized interval must be nonempty")
    if end > capacity:
        _sync_fail(path, "initialized interval exceeds capacity")
    return interval


def _validate_stamp(
    value: object,
    path: str,
    capacity: int,
    publication_sequence: int,
) -> WriterVersionStampV1:
    if type(value) is not WriterVersionStampV1:
        _sync_fail(path, "must be an exact WriterVersionStampV1")
    stamp = value
    start = _u64(stamp.start, f"{path}.start")
    end = _u64(stamp.end, f"{path}.end", positive=True)
    if start >= end:
        _sync_fail(path, "writer interval must be nonempty")
    if end > capacity:
        _sync_fail(path, "writer interval exceeds capacity")
    if type(stamp.last_writer_domain) is not MemoryDomainV1:
        _sync_fail(f"{path}.last_writer_domain", "must be an exact MemoryDomainV1 member")
    _exact_id(stamp.writer_node_id, f"{path}.writer_node_id")
    _u64(stamp.version, f"{path}.version", positive=True)
    sequence = _u64(
        stamp.publication_sequence, f"{path}.publication_sequence", positive=True
    )
    if sequence > publication_sequence:
        _sync_fail(f"{path}.publication_sequence", "cannot exceed snapshot publication sequence")
    return stamp


def _coverage(intervals: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not intervals:
        return ()
    result: list[tuple[int, int]] = []
    for start, end in intervals:
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return tuple(result)


def _validate_snapshot(value: object) -> AllocationSyncSnapshotV1:
    if type(value) is not AllocationSyncSnapshotV1:
        _sync_fail("snapshot", "must be an exact AllocationSyncSnapshotV1")
    snapshot = value
    _exact_id(snapshot.allocation_id, "snapshot.allocation_id")
    _u64(snapshot.generation, "snapshot.generation", positive=True)
    capacity = _u64(snapshot.capacity_bytes, "snapshot.capacity_bytes", positive=True)
    if type(snapshot.status) is not SyncStatusV1 or snapshot.status is not SyncStatusV1.IDLE:
        _sync_fail("snapshot.status", "Slice 4 status must be exact IDLE")
    if type(snapshot.initialized_intervals) is not tuple:
        _sync_fail("snapshot.initialized_intervals", "must be an exact tuple")
    if type(snapshot.writer_versions) is not tuple:
        _sync_fail("snapshot.writer_versions", "must be an exact tuple")
    if snapshot.active_map is not None:
        _sync_fail("snapshot.active_map", "must remain None until the map slice")
    if type(snapshot.pending_ops) is not tuple or snapshot.pending_ops:
        _sync_fail("snapshot.pending_ops", "must remain the exact empty tuple")
    if type(snapshot.completed_tokens) is not tuple or snapshot.completed_tokens:
        _sync_fail("snapshot.completed_tokens", "must remain the exact empty tuple")
    sequence = _u64(snapshot.publication_sequence, "snapshot.publication_sequence")

    initialized: list[InitializedIntervalV1] = []
    previous_end = -1
    for index, item in enumerate(snapshot.initialized_intervals):
        interval = _validate_initialized(
            item, f"snapshot.initialized_intervals[{index}]", capacity
        )
        if interval.start <= previous_end:
            _sync_fail(
                "snapshot.initialized_intervals",
                "must be sorted, disjoint, and maximally merged",
            )
        initialized.append(interval)
        previous_end = interval.end

    stamps: list[WriterVersionStampV1] = []
    previous: WriterVersionStampV1 | None = None
    for index, item in enumerate(snapshot.writer_versions):
        stamp = _validate_stamp(
            item, f"snapshot.writer_versions[{index}]", capacity, sequence
        )
        if previous is not None:
            if stamp.start < previous.end:
                _sync_fail("snapshot.writer_versions", "writer partitions cannot overlap")
            if stamp.start == previous.end and _same_stamp_metadata(previous, stamp):
                _sync_fail("snapshot.writer_versions", "equal adjacent writer partitions must merge")
        stamps.append(stamp)
        previous = stamp

    initialized_coverage = tuple((item.start, item.end) for item in initialized)
    writer_coverage = _coverage(tuple((item.start, item.end) for item in stamps))
    if writer_coverage != initialized_coverage:
        _sync_fail(
            "snapshot.writer_versions",
            "writer partitions must exactly cover initialized intervals",
        )
    if sequence == 0 and (initialized or stamps):
        _sync_fail("snapshot.publication_sequence", "zero sequence cannot carry publications")
    return snapshot


def _validate_transition_fact(value: object) -> TransitionFactV1:
    if type(value) is not TransitionFactV1:
        _sync_fail("transition_fact", "must be an exact TransitionFactV1")
    fact = value
    _exact_id(fact.allocation_id, "transition_fact.allocation_id")
    _u64(fact.generation, "transition_fact.generation", positive=True)
    start = _u64(fact.start, "transition_fact.start")
    end = _u64(fact.end, "transition_fact.end", positive=True)
    if start >= end:
        _sync_fail("transition_fact", "fact interval must be nonempty")
    if type(fact.kind) is not TransitionKindV1:
        _sync_fail("transition_fact.kind", "must be an exact TransitionKindV1 member")
    _u64(fact.publication_sequence, "transition_fact.publication_sequence")
    if fact.kind is TransitionKindV1.READ_VALIDATED:
        if fact.domain is not None or fact.node_id is not None or fact.version is not None:
            _sync_fail("transition_fact", "read fact writer fields must be None")
    elif fact.kind is TransitionKindV1.WRITE_PUBLISHED:
        if type(fact.domain) is not MemoryDomainV1:
            _sync_fail("transition_fact.domain", "write fact requires an exact domain")
        _exact_id(fact.node_id, "transition_fact.node_id")
        _u64(fact.version, "transition_fact.version", positive=True)
        if fact.publication_sequence == 0:
            _sync_fail("transition_fact.publication_sequence", "write fact sequence must be positive")
    return fact


def validate_allocation_sync_snapshot_key_v1(
    snapshot: AllocationSyncSnapshotV1,
    allocation_id: str,
    generation: int,
    capacity_bytes: int,
) -> AllocationSyncSnapshotV1:
    """Reject a foreign/stale sync snapshot before a binding uses it."""

    exact = _validate_snapshot(snapshot)
    expected_id = _exact_id(allocation_id, "allocation_id")
    expected_generation = _u64(generation, "generation", positive=True)
    expected_capacity = _u64(capacity_bytes, "capacity_bytes", positive=True)
    if exact.allocation_id != expected_id:
        _sync_fail("allocation_id", "foreign allocation synchronization snapshot")
    if exact.generation != expected_generation:
        _sync_fail("generation", "stale allocation synchronization generation")
    if exact.capacity_bytes != expected_capacity:
        _sync_fail("capacity_bytes", "synchronization capacity does not match allocation")
    return exact


def _is_initialized(snapshot: AllocationSyncSnapshotV1, start: int, end: int) -> bool:
    cursor = start
    for interval in snapshot.initialized_intervals:
        if interval.end <= cursor:
            continue
        if interval.start > cursor:
            return False
        cursor = max(cursor, interval.end)
        if cursor >= end:
            return True
    return False


def require_initialized(
    snapshot: AllocationSyncSnapshotV1,
    start: int,
    length: int,
) -> tuple[AllocationSyncSnapshotV1, TransitionFactV1]:
    """Purely validate that every byte in a nonempty interval was published."""

    exact = _validate_snapshot(snapshot)
    checked_start, checked_end = _range(start, length, exact.capacity_bytes)
    if not _is_initialized(exact, checked_start, checked_end):
        _sync_fail(
            "operation",
            "read interval contains uninitialized bytes",
            uninitialized=True,
        )
    fact = TransitionFactV1(
        exact.allocation_id,
        exact.generation,
        checked_start,
        checked_end,
        TransitionKindV1.READ_VALIDATED,
        None,
        None,
        None,
        exact.publication_sequence,
    )
    return exact, fact


def _same_stamp_metadata(left: WriterVersionStampV1, right: WriterVersionStampV1) -> bool:
    return (
        left.last_writer_domain is right.last_writer_domain
        and left.writer_node_id == right.writer_node_id
        and left.version == right.version
        and left.publication_sequence == right.publication_sequence
    )


def _stamp_covering(
    stamps: tuple[WriterVersionStampV1, ...], start: int, end: int
) -> WriterVersionStampV1 | None:
    for stamp in stamps:
        if stamp.start <= start and end <= stamp.end:
            return stamp
        if stamp.start > start:
            break
    return None


def _merge_initialized(
    intervals: tuple[InitializedIntervalV1, ...], start: int, end: int
) -> tuple[InitializedIntervalV1, ...]:
    candidates = sorted(
        (*((item.start, item.end) for item in intervals), (start, end))
    )
    merged: list[InitializedIntervalV1] = []
    for item_start, item_end in candidates:
        if merged and item_start <= merged[-1].end:
            previous = merged[-1]
            merged[-1] = InitializedIntervalV1(previous.start, max(previous.end, item_end))
        else:
            merged.append(InitializedIntervalV1(item_start, item_end))
    return tuple(merged)


def _merge_stamps(stamps: list[WriterVersionStampV1]) -> tuple[WriterVersionStampV1, ...]:
    merged: list[WriterVersionStampV1] = []
    for stamp in stamps:
        if merged and merged[-1].end == stamp.start and _same_stamp_metadata(merged[-1], stamp):
            previous = merged[-1]
            merged[-1] = WriterVersionStampV1(
                previous.start,
                stamp.end,
                previous.last_writer_domain,
                previous.writer_node_id,
                previous.version,
                previous.publication_sequence,
            )
        else:
            merged.append(stamp)
    return tuple(merged)


def publish_write_v1(
    snapshot: AllocationSyncSnapshotV1,
    start: int,
    length: int,
    domain: MemoryDomainV1,
    node_id: str,
) -> tuple[AllocationSyncSnapshotV1, TransitionFactV1]:
    """Return a new canonical snapshot after publishing one nonempty write."""

    exact = _validate_snapshot(snapshot)
    checked_start, checked_end = _range(start, length, exact.capacity_bytes)
    if type(domain) is not MemoryDomainV1:
        _sync_fail("domain", "must be an exact MemoryDomainV1 member")
    exact_node = _exact_id(node_id, "node_id")
    if exact.publication_sequence == U64_MAX:
        _sync_fail("snapshot.publication_sequence", "publication sequence overflow")
    new_sequence = exact.publication_sequence + 1

    boundaries = {checked_start, checked_end}
    for stamp in exact.writer_versions:
        boundaries.add(stamp.start)
        boundaries.add(stamp.end)
    ordered = sorted(boundaries)
    result: list[WriterVersionStampV1] = []
    affected_versions: list[int] = []
    for left, right in zip(ordered, ordered[1:]):
        old = _stamp_covering(exact.writer_versions, left, right)
        affected = left < checked_end and checked_start < right
        if not affected and old is None:
            continue
        if affected:
            version = 1 if old is None else old.version + 1
            if version > U64_MAX:
                _sync_fail("writer_versions.version", "writer version overflow")
            stamp = WriterVersionStampV1(
                left, right, domain, exact_node, version, new_sequence
            )
            affected_versions.append(version)
        elif old is not None and left == old.start and right == old.end:
            stamp = old
        else:
            assert old is not None
            stamp = WriterVersionStampV1(
                left,
                right,
                old.last_writer_domain,
                old.writer_node_id,
                old.version,
                old.publication_sequence,
            )
        result.append(stamp)

    updated = AllocationSyncSnapshotV1(
        exact.allocation_id,
        exact.generation,
        exact.capacity_bytes,
        exact.status,
        _merge_initialized(exact.initialized_intervals, checked_start, checked_end),
        _merge_stamps(result),
        None,
        (),
        (),
        new_sequence,
    )
    fact = TransitionFactV1(
        exact.allocation_id,
        exact.generation,
        checked_start,
        checked_end,
        TransitionKindV1.WRITE_PUBLISHED,
        domain,
        exact_node,
        max(affected_versions),
        new_sequence,
    )
    return updated, fact


def dump_allocation_sync_snapshot_v1(snapshot: AllocationSyncSnapshotV1) -> str:
    """Return deterministic canonical JSON containing synchronization facts only."""

    exact = _validate_snapshot(snapshot)
    payload = {
        "schema": SCHEMA_ALLOCATION_SYNC_SNAPSHOT_V1,
        "allocation_id": exact.allocation_id,
        "generation": exact.generation,
        "capacity_bytes": exact.capacity_bytes,
        "status": exact.status.value,
        "initialized_intervals": [
            {"start": interval.start, "end": interval.end}
            for interval in exact.initialized_intervals
        ],
        "writer_versions": [
            {
                "start": stamp.start,
                "end": stamp.end,
                "last_writer_domain": stamp.last_writer_domain.value,
                "writer_node_id": stamp.writer_node_id,
                "version": stamp.version,
                "publication_sequence": stamp.publication_sequence,
            }
            for stamp in exact.writer_versions
        ],
        "active_map": None,
        "pending_ops": [],
        "completed_tokens": [],
        "publication_sequence": exact.publication_sequence,
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


__all__ = (
    "AllocationSyncSnapshotV1",
    "InitializedIntervalV1",
    "SCHEMA_ALLOCATION_SYNC_SNAPSHOT_V1",
    "SyncStatusV1",
    "TransitionFactV1",
    "TransitionKindV1",
    "WriterVersionStampV1",
    "dump_allocation_sync_snapshot_v1",
    "publish_write_v1",
    "require_initialized",
    "validate_allocation_sync_snapshot_key_v1",
)
