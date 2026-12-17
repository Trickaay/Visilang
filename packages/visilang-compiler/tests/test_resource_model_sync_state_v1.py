"""ResourceModel-v1 recording contract Slice 4: pure allocation interval state."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import json

import pytest

from relativity_kernel_dsl.resource_model_v1 import (
    MemoryDomainV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import (
    AllocationSyncSnapshotV1,
    InitializedIntervalV1,
    SyncStatusV1,
    TransitionFactV1,
    TransitionKindV1,
    WriterVersionStampV1,
    dump_allocation_sync_snapshot_v1,
    publish_write_v1,
    require_initialized,
    validate_allocation_sync_snapshot_key_v1,
)


def _snapshot(**changes: object) -> AllocationSyncSnapshotV1:
    values: dict[str, object] = dict(
        allocation_id="alloc", generation=3, capacity_bytes=32,
        status=SyncStatusV1.IDLE, initialized_intervals=(), writer_versions=(),
        active_map=None, pending_ops=(), completed_tokens=(), publication_sequence=0,
    )
    values.update(changes)
    return AllocationSyncSnapshotV1(**values)  # type: ignore[arg-type]


def _assert_code(code: str, call) -> ResourceModelValidationErrorV1:
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def _write(snapshot: AllocationSyncSnapshotV1, start: int, length: int,
           domain: MemoryDomainV1 = MemoryDomainV1.HOST, node: str = "node"):
    return publish_write_v1(snapshot, start, length, domain, node)


def test_wished_exact_records_are_frozen_slotted_and_slice4_bounded():
    expected = {
        InitializedIntervalV1: ("start", "end"),
        WriterVersionStampV1: (
            "start", "end", "last_writer_domain", "writer_node_id", "version",
            "publication_sequence",
        ),
        TransitionFactV1: (
            "allocation_id", "generation", "start", "end", "kind", "domain",
            "node_id", "version", "publication_sequence",
        ),
        AllocationSyncSnapshotV1: (
            "allocation_id", "generation", "capacity_bytes", "status",
            "initialized_intervals", "writer_versions", "active_map", "pending_ops",
            "completed_tokens", "publication_sequence",
        ),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    snapshot = _snapshot()
    for value, name in ((snapshot, "generation"),
                        (InitializedIntervalV1(0, 1), "end"),
                        (TransitionFactV1("a", 1, 0, 1, TransitionKindV1.READ_VALIDATED,
                                          None, None, None, 0), "end")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, 7)
    assert tuple(SyncStatusV1) == (SyncStatusV1.IDLE,)
    assert tuple(TransitionKindV1) == (
        TransitionKindV1.READ_VALIDATED, TransitionKindV1.WRITE_PUBLISHED,
    )
    assert snapshot.active_map is None
    assert snapshot.pending_ops == snapshot.completed_tokens == ()
    forbidden = {"resource_id", "binding", "handle", "bytes", "arena", "adapter"}
    assert forbidden.isdisjoint(field.name for field in fields(AllocationSyncSnapshotV1))
    assert forbidden.isdisjoint(field.name for field in fields(WriterVersionStampV1))


def test_zero_allocation_has_no_sync_state_and_placeholders_are_exactly_empty():
    _assert_code("RM008", lambda: _snapshot(capacity_bytes=0))
    for changes in ({"active_map": object()}, {"pending_ops": ("op",)},
                    {"completed_tokens": ("done",)}):
        _assert_code("RM008", lambda changes=changes: _snapshot(**changes))


def test_empty_snapshot_is_idle_uninitialized_and_read_fails_rm009():
    snapshot = _snapshot()
    _assert_code("RM009", lambda: require_initialized(snapshot, 0, 1))
    assert snapshot.initialized_intervals == snapshot.writer_versions == ()
    assert snapshot.publication_sequence == 0


def test_first_write_initializes_and_publishes_a_versioned_interval():
    before = _snapshot()
    after, fact = _write(before, 4, 8, MemoryDomainV1.GPU, "histogram")
    assert before == _snapshot()
    assert after == replace(
        before,
        initialized_intervals=(InitializedIntervalV1(4, 12),),
        writer_versions=(WriterVersionStampV1(
            4, 12, MemoryDomainV1.GPU, "histogram", 1, 1,
        ),),
        publication_sequence=1,
    )
    assert fact == TransitionFactV1(
        "alloc", 3, 4, 12, TransitionKindV1.WRITE_PUBLISHED,
        MemoryDomainV1.GPU, "histogram", 1, 1,
    )


def test_require_initialized_is_pure_and_spanning_a_gap_is_rm009():
    snapshot, _ = _write(_snapshot(), 0, 8)
    snapshot, _ = _write(snapshot, 12, 8)
    same, fact = require_initialized(snapshot, 2, 4)
    assert same is snapshot
    assert fact == TransitionFactV1(
        "alloc", 3, 2, 6, TransitionKindV1.READ_VALIDATED,
        None, None, None, 2,
    )
    _assert_code("RM009", lambda: require_initialized(snapshot, 4, 12))
    _assert_code("RM009", lambda: require_initialized(snapshot, 8, 4))


@pytest.mark.parametrize("domain", tuple(MemoryDomainV1))
def test_writer_domains_host_gpu_copy_are_exact(domain: MemoryDomainV1):
    snapshot, fact = _write(_snapshot(), 0, 1, domain, "writer")
    assert snapshot.writer_versions[0].last_writer_domain is domain
    assert fact.domain is domain


@pytest.mark.parametrize("start,length", [
    (0, 0), (32, 0), (-1, 1), (32, 1), (31, 2), (U64_MAX, 2),
    (True, 1), (0, True),
])
def test_nonempty_checked_in_bounds_operations_are_required(start, length):
    _assert_code("RM008", lambda: _write(_snapshot(), start, length))
    _assert_code("RM008", lambda: require_initialized(_snapshot(), start, length))


class IntSubclass(int):
    pass


class StringSubclass(str):
    pass


class TupleSubclass(tuple):
    pass


class ThrowingValue:
    def __eq__(self, other):
        raise AssertionError("must not compare hostile value")

    def __iter__(self):
        raise AssertionError("must not iterate hostile value")

    def __hash__(self):
        raise AssertionError("must not hash hostile value")

    def __str__(self):
        raise AssertionError("must not stringify hostile value")


@pytest.mark.parametrize("changes", [
    {"allocation_id": ""}, {"allocation_id": StringSubclass("alloc")},
    {"generation": 0}, {"generation": True}, {"generation": IntSubclass(1)},
    {"capacity_bytes": True}, {"capacity_bytes": IntSubclass(32)},
    {"status": "IDLE"}, {"initialized_intervals": []},
    {"initialized_intervals": TupleSubclass(())}, {"writer_versions": []},
    {"publication_sequence": -1}, {"publication_sequence": True},
])
def test_snapshot_rejects_bool_subclasses_mutable_and_nonexact_values(changes):
    _assert_code("RM008", lambda: _snapshot(**changes))


def test_foreign_identity_stale_generation_and_capacity_mismatch_are_rm008():
    snapshot = _snapshot()
    assert validate_allocation_sync_snapshot_key_v1(snapshot, "alloc", 3, 32) is snapshot
    for key in (("foreign", 3, 32), ("alloc", 2, 32), ("alloc", 3, 64)):
        _assert_code("RM008", lambda key=key: validate_allocation_sync_snapshot_key_v1(snapshot, *key))
    for key in ((StringSubclass("alloc"), 3, 32), ("alloc", True, 32),
                ("alloc", 3, IntSubclass(32)), (ThrowingValue(), 3, 32)):
        _assert_code("RM008", lambda key=key: validate_allocation_sync_snapshot_key_v1(snapshot, *key))


def test_forged_overlapping_unsorted_touching_and_unmatched_partitions_are_rm008():
    valid_stamp = WriterVersionStampV1(0, 8, MemoryDomainV1.HOST, "n", 1, 1)
    bad_cases = (
        dict(initialized_intervals=(InitializedIntervalV1(0, 8), InitializedIntervalV1(4, 12)),
             writer_versions=(valid_stamp,)),
        dict(initialized_intervals=(InitializedIntervalV1(8, 12), InitializedIntervalV1(0, 4)),
             writer_versions=(valid_stamp,)),
        dict(initialized_intervals=(InitializedIntervalV1(0, 4), InitializedIntervalV1(4, 8)),
             writer_versions=(valid_stamp,)),
        dict(initialized_intervals=(InitializedIntervalV1(0, 8),), writer_versions=()),
        dict(initialized_intervals=(InitializedIntervalV1(0, 8),),
             writer_versions=(WriterVersionStampV1(0, 4, MemoryDomainV1.HOST, "n", 1, 1),)),
    )
    for changes in bad_cases:
        _assert_code("RM008", lambda changes=changes: _snapshot(**changes, publication_sequence=1))


def test_forged_stamp_metadata_status_sequence_and_nested_custom_values_are_rm008():
    factories = (
        lambda: WriterVersionStampV1(0, 1, "HOST", "n", 1, 1),
        lambda: WriterVersionStampV1(0, 1, MemoryDomainV1.HOST, "", 1, 1),
        lambda: WriterVersionStampV1(0, 1, MemoryDomainV1.HOST, StringSubclass("n"), 1, 1),
        lambda: WriterVersionStampV1(0, 1, MemoryDomainV1.HOST, "n", True, 1),
        lambda: WriterVersionStampV1(0, 1, MemoryDomainV1.HOST, "n", 1, 2),
    )
    for factory in factories:
        stamp = factory()
        _assert_code("RM008", lambda stamp=stamp: _snapshot(
            initialized_intervals=(InitializedIntervalV1(0, 1),),
            writer_versions=(stamp,), publication_sequence=1,
        ))
    interval = InitializedIntervalV1(0, 1)
    object.__setattr__(interval, "start", ThrowingValue())
    _assert_code("RM008", lambda: _snapshot(initialized_intervals=(interval,)))
    forged = _snapshot()
    object.__setattr__(forged, "status", ThrowingValue())
    _assert_code("RM008", lambda: require_initialized(forged, 0, 1))


@pytest.mark.parametrize("write", [
    (8, 8),        # equal
    (8, 4),        # same start, contained by old
    (12, 4),       # same end, contained by old
    (10, 4),       # strictly contained by old
    (4, 16),       # contains old
    (4, 8),        # partial overlap on the left
    (12, 8),       # partial overlap on the right
    (0, 8),        # touching left
    (16, 8),       # touching right
    (0, 4),        # disjoint left
    (24, 8),       # disjoint right
])
def test_exhaustive_interval_relation_updates_are_deterministic(write):
    base, _ = _write(_snapshot(), 8, 8, MemoryDomainV1.HOST, "old")
    updated, fact = _write(base, *write, MemoryDomainV1.GPU, "new")
    assert updated.publication_sequence == 2
    assert fact.start == write[0] and fact.end == write[0] + write[1]
    # Every published byte is initialized and stamped by the new publication.
    require_initialized(updated, *write)
    cursor = write[0]
    for stamp in updated.writer_versions:
        if stamp.end <= write[0] or write[0] + write[1] <= stamp.start:
            continue
        assert stamp.last_writer_domain is MemoryDomainV1.GPU
        assert stamp.writer_node_id == "new"
        assert stamp.publication_sequence == 2
        assert stamp.start <= cursor
        cursor = max(cursor, min(stamp.end, write[0] + write[1]))
    assert cursor == write[0] + write[1]


def test_repeated_contained_and_partial_writes_split_versions_and_preserve_unaffected_objects():
    first, _ = _write(_snapshot(), 0, 16, MemoryDomainV1.HOST, "a")
    original = first.writer_versions[0]
    second, _ = _write(first, 4, 8, MemoryDomainV1.GPU, "b")
    assert second.writer_versions == (
        WriterVersionStampV1(0, 4, MemoryDomainV1.HOST, "a", 1, 1),
        WriterVersionStampV1(4, 12, MemoryDomainV1.GPU, "b", 2, 2),
        WriterVersionStampV1(12, 16, MemoryDomainV1.HOST, "a", 1, 1),
    )
    assert second.writer_versions[0] is not original  # split creates precise partitions
    third, _ = _write(second, 8, 12, MemoryDomainV1.COPY, "c")
    assert third.writer_versions == (
        second.writer_versions[0],
        WriterVersionStampV1(4, 8, MemoryDomainV1.GPU, "b", 2, 2),
        WriterVersionStampV1(8, 12, MemoryDomainV1.COPY, "c", 3, 3),
        WriterVersionStampV1(12, 16, MemoryDomainV1.COPY, "c", 2, 3),
        WriterVersionStampV1(16, 20, MemoryDomainV1.COPY, "c", 1, 3),
    )
    fourth, _ = _write(third, 8, 12, MemoryDomainV1.COPY, "c")
    assert tuple(stamp.version for stamp in fourth.writer_versions) == (1, 2, 4, 3, 2)
    assert fourth.initialized_intervals == (InitializedIntervalV1(0, 20),)


def test_adjacent_equal_new_partitions_merge_but_different_versions_do_not():
    snapshot, _ = _write(_snapshot(), 0, 4, MemoryDomainV1.HOST, "n")
    snapshot, _ = _write(snapshot, 4, 4, MemoryDomainV1.HOST, "n")
    assert snapshot.initialized_intervals == (InitializedIntervalV1(0, 8),)
    # Separate writes have distinct publication sequence and therefore remain partitioned.
    assert len(snapshot.writer_versions) == 2


def test_overlapping_alias_views_share_allocation_publications_without_resource_keyed_versions():
    root = _snapshot(capacity_bytes=64)
    after, _ = _write(root, 16, 24, MemoryDomainV1.GPU, "scatter")
    # Two logical alias views [16,32) and [24,40) observe one allocation snapshot.
    left, left_fact = require_initialized(after, 16, 16)
    right, right_fact = require_initialized(after, 24, 16)
    assert left is right is after
    assert left_fact.allocation_id == right_fact.allocation_id == "alloc"
    assert all(not hasattr(stamp, "resource_id") for stamp in after.writer_versions)


def test_version_and_publication_overflow_fail_without_mutating_input():
    max_publication = _snapshot(publication_sequence=U64_MAX)
    _assert_code("RM008", lambda: _write(max_publication, 0, 1))
    forged = _snapshot(
        initialized_intervals=(InitializedIntervalV1(0, 1),),
        writer_versions=(WriterVersionStampV1(
            0, 1, MemoryDomainV1.HOST, "n", U64_MAX, U64_MAX - 1,
        ),),
        publication_sequence=U64_MAX - 1,
    )
    _assert_code("RM008", lambda: _write(forged, 0, 1))
    assert forged.writer_versions[0].version == U64_MAX


def test_custom_domain_node_and_snapshot_subclasses_fail_closed_without_observation():
    class SnapshotSubclass(AllocationSyncSnapshotV1):
        pass
    sample = _snapshot()
    subclass = object.__new__(SnapshotSubclass)
    for field in fields(AllocationSyncSnapshotV1):
        object.__setattr__(subclass, field.name, getattr(sample, field.name))
    _assert_code("RM008", lambda: _write(subclass, 0, 1))
    for domain in ("HOST", ThrowingValue()):
        _assert_code("RM008", lambda domain=domain: _write(_snapshot(), 0, 1, domain))
    for node in ("", StringSubclass("n"), ThrowingValue(), []):
        _assert_code("RM008", lambda node=node: _write(_snapshot(), 0, 1, node=node))


def test_canonical_json_is_exact_deterministic_concurrent_and_has_no_adapter_bytes():
    snapshot, _ = _write(_snapshot(), 8, 8, MemoryDomainV1.GPU, "snowman-\N{SNOWMAN}")
    expected = dump_allocation_sync_snapshot_v1(snapshot)
    payload = json.loads(expected)
    assert payload == {
        "active_map": None,
        "allocation_id": "alloc",
        "capacity_bytes": 32,
        "completed_tokens": [],
        "generation": 3,
        "initialized_intervals": [{"end": 16, "start": 8}],
        "pending_ops": [],
        "publication_sequence": 1,
        "schema": "relativity.resource-model.allocation-sync-snapshot/v1",
        "status": "IDLE",
        "writer_versions": [{
            "end": 16, "last_writer_domain": "GPU", "publication_sequence": 1,
            "start": 8, "version": 1, "writer_node_id": "snowman-\N{SNOWMAN}",
        }],
    }
    assert expected == json.dumps(
        payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ) + "\n"
    assert "resource_id" not in expected and "handle" not in expected
    assert "adapter_bytes" not in expected and "byte_payload" not in expected
    with ThreadPoolExecutor(max_workers=12) as pool:
        outputs = tuple(pool.map(lambda _: dump_allocation_sync_snapshot_v1(snapshot), range(200)))
    assert set(outputs) == {expected}
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = tuple(pool.map(
            lambda i: _write(snapshot, 0, 4, MemoryDomainV1.HOST, f"n{i % 2}"),
            range(200),
        ))
    assert snapshot.publication_sequence == 1
    assert len({dump_allocation_sync_snapshot_v1(item[0]) for item in results}) == 2
