"""ResourceModel-v1 recording contract Slice 5: bytes-backed map/unmap only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import pytest

from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
    ResourceModelValidationErrorV1,
)
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import (
    AllocationSyncSnapshotV1, InitializedIntervalV1, SyncStatusV1,
    TransitionFactV1, TransitionKindV1, WriterVersionStampV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ArenaHandleV1, ArenaStatusV1, ArenaTransitionFactV1, ArenaTransitionKindV1,
    ByteRangeV1, MapLeaseV1, MapModeV1, MapReadinessV1, MapResultV1,
    PoisonedIntervalV1, RecordingAllocationSnapshotV1,
    RecordingResourceArenaV1, UnmapResultV1,
)


def _logical(resource_id: str, size: int, *, access=AccessCapabilityV1.READ_WRITE):
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (size,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, access,
        (MemoryDomainV1.HOST,), LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "map-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _binding(resource_id: str, offset: int, size: int, *, root="root"):
    if resource_id == root:
        return BindingV1(resource_id, offset, size, "group", root, None)
    return BindingV1(resource_id, offset, size, "group", root, root)


def _physical(*bindings: BindingV1, generation=3, visibility=VisibilityV1.CPU,
              adapter_id="recording-0", token="buffer-0"):
    return PhysicalBindingSnapshotV1(
        "alloc", generation, adapter_id, AdapterKindV1.RECORDING_BYTES, 64,
        StorageModeV1.HOST, visibility, ReleaseOwnershipV1.ARENA_OWNED,
        1, 1, OpaqueHandleReferenceV1(adapter_id, "recording-buffer", token),
        (), tuple(bindings),
    )


def _sync(**changes):
    values = dict(
        allocation_id="alloc", generation=3, capacity_bytes=64,
        status=SyncStatusV1.IDLE, initialized_intervals=(), writer_versions=(),
        active_map=None, pending_ops=(), completed_tokens=(), publication_sequence=0,
    )
    values.update(changes)
    return AllocationSyncSnapshotV1(**values)


def _counter(start=40):
    value = start
    def next_id():
        nonlocal value
        value += 1
        return value
    return next_id


def _arena(*, descriptors=None, physical=None, sync=None, counter=None, failure_injector=None):
    descriptors = (_logical("root", 32), _logical("alias", 16)) if descriptors is None else descriptors
    physical = (_physical(_binding("root", 0, 32), _binding("alias", 8, 16)),) if physical is None else physical
    return RecordingResourceArenaV1(
        "arena-0", descriptors, physical, (_sync() if sync is None else sync,),
        _counter() if counter is None else counter, failure_injector=failure_injector,
    )


def _assert_code(code, call):
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def test_wished_private_map_api_records_are_exact_frozen_slotted_and_bounded():
    expected = {
        ByteRangeV1: ("start", "length"),
        ArenaHandleV1: ("arena_id", "adapter_id", "resource_id", "allocation_id", "generation", "namespace", "token", "digest"),
        MapLeaseV1: ("lease_id", "arena_id", "adapter_id", "resource_id", "allocation_id", "generation", "start", "length", "mode", "handle_digest"),
        PoisonedIntervalV1: ("start", "end", "reason"),
        RecordingAllocationSnapshotV1: ("sync_snapshot", "status", "active_lease_id", "pending_ops", "poisoned_intervals"),
        ArenaTransitionFactV1: ("fact_id", "kind", "lease_id", "allocation_id", "generation", "start", "end", "mode", "publication_sequence", "duration_ns"),
        MapResultV1: ("readiness", "lease", "view", "wait_token", "snapshot", "fact"),
        UnmapResultV1: ("snapshot", "transition_fact", "fact"),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    assert tuple(MapModeV1) == (MapModeV1.READ, MapModeV1.WRITE, MapModeV1.READ_WRITE)
    assert tuple(MapReadinessV1) == (MapReadinessV1.READY, MapReadinessV1.NOT_READY)
    assert tuple(ArenaStatusV1) == (
        ArenaStatusV1.IDLE, ArenaStatusV1.MAPPED, ArenaStatusV1.POISONED,
        ArenaStatusV1.IN_FLIGHT,
    )
    arena = _arena()
    result = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.WRITE)
    assert result.readiness is MapReadinessV1.READY and result.wait_token is None
    assert result.fact.duration_ns is None
    for value, name in ((result.lease, "lease_id"), (result.snapshot, "status"), (result.fact, "fact_id")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, "forged")


def test_write_unmap_publishes_real_host_bytes_once_with_deterministic_ids_and_fact():
    arena = _arena(counter=_counter(100))
    handle = arena.handle_for("root")
    mapped = arena.map(handle, ByteRangeV1(4, 4), MapModeV1.WRITE)
    assert mapped.lease.lease_id == "lease-0000000000000065"
    assert mapped.fact.fact_id == "fact-0000000000000066"
    mapped.view[:] = b"ABCD"
    result = arena.unmap(mapped.lease)
    assert result.snapshot.sync_snapshot == _sync(
        initialized_intervals=(InitializedIntervalV1(4, 8),),
        writer_versions=(WriterVersionStampV1(4, 8, MemoryDomainV1.HOST, mapped.lease.lease_id, 1, 1),),
        publication_sequence=1,
    )
    assert result.transition_fact == TransitionFactV1(
        "alloc", 3, 4, 8, TransitionKindV1.WRITE_PUBLISHED,
        MemoryDomainV1.HOST, mapped.lease.lease_id, 1, 1,
    )
    assert result.fact == ArenaTransitionFactV1(
        "fact-0000000000000067", ArenaTransitionKindV1.UNMAP_WRITE,
        mapped.lease.lease_id, "alloc", 3, 4, 8, MapModeV1.WRITE, 1, None,
    )
    reader = arena.map(handle, ByteRangeV1(4, 4), MapModeV1.READ)
    assert reader.view.tobytes() == b"ABCD"


def test_read_unmap_publishes_nothing_and_invalidates_the_controlled_view():
    initialized = _sync(
        initialized_intervals=(InitializedIntervalV1(0, 8),),
        writer_versions=(WriterVersionStampV1(0, 8, MemoryDomainV1.HOST, "seed", 1, 1),),
        publication_sequence=1,
    )
    arena = _arena(sync=initialized)
    mapped = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.READ)
    before = mapped.snapshot.sync_snapshot
    result = arena.unmap(mapped.lease)
    assert result.snapshot.sync_snapshot is before
    assert result.transition_fact is None
    assert result.fact.kind is ArenaTransitionKindV1.UNMAP_READ
    with pytest.raises(BufferError):
        mapped.view.tobytes()
    _assert_code("RM010", lambda: arena.unmap(mapped.lease))


def test_read_write_can_read_and_mutate_and_publishes_one_version():
    seeded = _sync(
        initialized_intervals=(InitializedIntervalV1(8, 12),),
        writer_versions=(WriterVersionStampV1(8, 12, MemoryDomainV1.HOST, "seed", 1, 1),),
        publication_sequence=1,
    )
    arena = _arena(sync=seeded)
    writable = arena.map(arena.handle_for("alias"), ByteRangeV1(0, 4), MapModeV1.READ_WRITE)
    assert writable.view.tobytes() == b"\x00" * 4
    writable.view[1:3] = b"xy"
    result = arena.unmap(writable.lease)
    assert result.snapshot.sync_snapshot.publication_sequence == 2
    assert result.snapshot.sync_snapshot.writer_versions == (
        WriterVersionStampV1(8, 12, MemoryDomainV1.HOST, writable.lease.lease_id, 2, 2),
    )


def test_aliases_observe_shared_bytes_state_and_one_allocation_wide_lease():
    arena = _arena()
    alias_write = arena.map(arena.handle_for("alias"), ByteRangeV1(0, 4), MapModeV1.WRITE)
    _assert_code("RM010", lambda: arena.map(arena.handle_for("root"), ByteRangeV1(16, 4), MapModeV1.WRITE))
    _assert_code("RM010", lambda: arena.map(arena.handle_for("root"), ByteRangeV1(8, 4), MapModeV1.READ))
    alias_write.view[:] = b"same"
    arena.unmap(alias_write.lease)
    root_read = arena.map(arena.handle_for("root"), ByteRangeV1(8, 4), MapModeV1.READ)
    assert root_read.view.tobytes() == b"same"
    assert root_read.snapshot.sync_snapshot.writer_versions[0].start == 8


def test_aliases_in_distinct_physical_snapshots_share_one_bytearray_sync_and_lease():
    descriptors = (_logical("root", 32), _logical("alias", 16))
    physical = (
        _physical(_binding("root", 0, 32)),
        _physical(_binding("alias", 8, 16)),
    )
    arena = _arena(descriptors=descriptors, physical=physical)
    mapped = arena.map(arena.handle_for("alias"), ByteRangeV1(0, 4), MapModeV1.WRITE)
    mapped.view[:] = b"tree"
    arena.unmap(mapped.lease)
    reader = arena.map(arena.handle_for("root"), ByteRangeV1(8, 4), MapModeV1.READ)
    assert reader.view.tobytes() == b"tree"


def test_uninitialized_read_and_read_write_fail_rm009_without_exposing_a_view_or_changing_state():
    arena = _arena()
    before = arena.snapshot_for(arena.handle_for("root"))
    for mode in (MapModeV1.READ, MapModeV1.READ_WRITE):
        _assert_code("RM009", lambda mode=mode: arena.map(arena.handle_for("root"), ByteRangeV1(0, 1), mode))
    assert arena.snapshot_for(arena.handle_for("root")) is before


def test_cpu_visibility_descriptor_access_and_aligned_nonempty_in_bounds_ranges_are_enforced():
    gpu = _physical(_binding("root", 0, 32), visibility=VisibilityV1.GPU)
    _assert_code("RM005", lambda: _arena(descriptors=(_logical("root", 32),), physical=(gpu,)))
    read_only = _arena(
        descriptors=(_logical("root", 32, access=AccessCapabilityV1.READ),),
        physical=(_physical(_binding("root", 0, 32)),),
    )
    _assert_code("RM010", lambda: read_only.map(read_only.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.WRITE))
    aligned = _physical(_binding("root", 0, 32))
    object.__setattr__(aligned, "requested_alignment", 4)
    arena = _arena(descriptors=(_logical("root", 32),), physical=(aligned,))
    for byte_range in (ByteRangeV1(0, 0), ByteRangeV1(2, 4), ByteRangeV1(0, 2), ByteRangeV1(32, 4)):
        _assert_code("RM008", lambda byte_range=byte_range: arena.map(arena.handle_for("root"), byte_range, MapModeV1.WRITE))


def test_handle_digest_arena_adapter_allocation_generation_and_resource_are_authoritative():
    arena = _arena()
    handle = arena.handle_for("root")
    for name, value in (
        ("digest", "0" * 64), ("arena_id", "foreign"), ("adapter_id", "foreign"),
        ("allocation_id", "foreign"), ("generation", 2), ("resource_id", "missing"),
        ("namespace", "foreign"), ("token", "foreign"),
    ):
        forged = ArenaHandleV1(*(value if f.name == name else getattr(handle, f.name) for f in fields(ArenaHandleV1)))
        _assert_code("RM008", lambda forged=forged: arena.map(forged, ByteRangeV1(0, 4), MapModeV1.WRITE))


def test_stale_generation_foreign_lease_wrong_mode_range_forgery_and_duplicate_unmap_fail_closed():
    arena = _arena()
    mapped = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.WRITE)
    variants = []
    for name, value in (("generation", 2), ("arena_id", "foreign"), ("mode", MapModeV1.READ),
                        ("start", 4), ("length", 8), ("lease_id", "lease-forged")):
        variants.append(MapLeaseV1(*(value if f.name == name else getattr(mapped.lease, f.name) for f in fields(MapLeaseV1))))
    equal_copy = MapLeaseV1(*(getattr(mapped.lease, f.name) for f in fields(MapLeaseV1)))
    variants.append(equal_copy)
    for forged in variants:
        _assert_code("RM010", lambda forged=forged: arena.unmap(forged))
    mapped.view[:] = b"done"
    arena.unmap(mapped.lease)
    _assert_code("RM010", lambda: arena.unmap(mapped.lease))


class IntSubclass(int): pass
class StringSubclass(str): pass
class TupleSubclass(tuple): pass
class ThrowingValue:
    def __eq__(self, other): raise AssertionError("must not compare hostile value")
    def __hash__(self): raise AssertionError("must not hash hostile value")
    def __iter__(self): raise AssertionError("must not iterate hostile value")
    def __str__(self): raise AssertionError("must not stringify hostile value")


@pytest.mark.parametrize("byte_range", [
    (0, 1), [0, 1], ByteRangeV1(True, 1), ByteRangeV1(IntSubclass(0), 1),
    ByteRangeV1(0, IntSubclass(1)), ByteRangeV1(ThrowingValue(), 1),
])
def test_bool_subclass_mutable_custom_and_throwing_ranges_are_rm008(byte_range):
    arena = _arena()
    _assert_code("RM008", lambda: arena.map(arena.handle_for("root"), byte_range, MapModeV1.WRITE))


def test_mode_handle_and_lease_subclasses_or_mutated_records_fail_without_hostile_observation():
    class HandleSubclass(ArenaHandleV1): pass
    class LeaseSubclass(MapLeaseV1): pass
    arena = _arena()
    handle = arena.handle_for("root")
    subclass = object.__new__(HandleSubclass)
    for field in fields(ArenaHandleV1): object.__setattr__(subclass, field.name, getattr(handle, field.name))
    _assert_code("RM008", lambda: arena.map(subclass, ByteRangeV1(0, 1), MapModeV1.WRITE))
    for mode in ("WRITE", ThrowingValue()):
        _assert_code("RM010", lambda mode=mode: arena.map(handle, ByteRangeV1(0, 1), mode))
    mapped = arena.map(handle, ByteRangeV1(0, 1), MapModeV1.WRITE)
    lease_sub = object.__new__(LeaseSubclass)
    for field in fields(MapLeaseV1): object.__setattr__(lease_sub, field.name, getattr(mapped.lease, field.name))
    _assert_code("RM010", lambda: arena.unmap(lease_sub))
    poisoned_lease = mapped.lease
    object.__setattr__(poisoned_lease, "length", ThrowingValue())
    _assert_code("RM010", lambda: arena.unmap(poisoned_lease))


def test_active_lease_mutated_to_other_valid_mode_or_range_is_still_rejected():
    for field_name, replacement in (("start", 4), ("length", 8), ("mode", MapModeV1.READ)):
        arena = _arena()
        mapped = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.WRITE)
        object.__setattr__(mapped.lease, field_name, replacement)
        _assert_code("RM010", lambda: arena.unmap(mapped.lease))


def test_publication_failure_after_mapped_write_poison_closes_without_publication():
    full = _sync(publication_sequence=(1 << 64) - 1)
    arena = _arena(sync=full)
    handle = arena.handle_for("root")
    mapped = arena.map(handle, ByteRangeV1(0, 4), MapModeV1.WRITE)
    mapped.view[:] = b"data"
    _assert_code("RM008", lambda: arena.unmap(mapped.lease))
    after = arena.snapshot_for(handle)
    assert after.status is ArenaStatusV1.POISONED
    assert after.sync_snapshot is full
    assert after.poisoned_intervals == (PoisonedIntervalV1(0, 4, "UNMAP_FAILURE"),)
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == b"data"


def test_controlled_view_enforces_mode_range_shape_and_exact_bytes_like_assignment():
    initialized = _sync(
        initialized_intervals=(InitializedIntervalV1(0, 4),),
        writer_versions=(WriterVersionStampV1(0, 4, MemoryDomainV1.HOST, "seed", 1, 1),),
        publication_sequence=1,
    )
    arena = _arena(sync=initialized)
    reader = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.READ)
    with pytest.raises(TypeError): reader.view[0] = 1
    arena.unmap(reader.lease)
    writer = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.WRITE)
    assert len(writer.view) == 4
    with pytest.raises(TypeError): writer.view.tobytes()
    with pytest.raises((TypeError, ValueError)): writer.view[:] = b"too-long"
    with pytest.raises(TypeError): writer.view[:] = [1, 2, 3, 4]


def test_map_failure_before_view_exposure_leaves_bytes_state_and_lease_unchanged():
    def fail(phase, _context):
        if phase == "map_before_view": raise RuntimeError("adapter map failed")
    arena = _arena(failure_injector=fail)
    handle = arena.handle_for("root")
    before = arena.snapshot_for(handle)
    with pytest.raises(RuntimeError, match="adapter map failed"):
        arena.map(handle, ByteRangeV1(0, 4), MapModeV1.WRITE)
    assert arena.snapshot_for(handle) is before
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == b"\x00" * 4


def test_unmap_failure_after_possible_write_poison_closes_range_without_rollback_or_publication():
    def fail(phase, _context):
        if phase == "unmap_after_write": raise RuntimeError("adapter unmap failed")
    arena = _arena(failure_injector=fail)
    handle = arena.handle_for("root")
    mapped = arena.map(handle, ByteRangeV1(4, 4), MapModeV1.WRITE)
    mapped.view[:] = b"lost"
    with pytest.raises(RuntimeError, match="adapter unmap failed"):
        arena.unmap(mapped.lease)
    after = arena.snapshot_for(handle)
    assert after.status is ArenaStatusV1.POISONED
    assert after.poisoned_intervals == (PoisonedIntervalV1(4, 8, "UNMAP_FAILURE"),)
    assert after.sync_snapshot.publication_sequence == 0
    assert after.sync_snapshot.initialized_intervals == ()
    assert arena.bytes_for_testing(handle, ByteRangeV1(4, 4)) == b"lost"
    _assert_code("RM010", lambda: arena.map(handle, ByteRangeV1(4, 4), MapModeV1.WRITE))
    # Poison is range-bounded; disjoint bytes remain usable.
    disjoint = arena.map(handle, ByteRangeV1(16, 4), MapModeV1.WRITE)
    disjoint.view[:] = b"safe"


def test_not_ready_result_shape_is_reserved_but_pending_submission_behavior_is_not_added():
    assert MapResultV1.__match_args__ == ("readiness", "lease", "view", "wait_token", "snapshot", "fact")
    arena = _arena()
    result = arena.map(arena.handle_for("root"), ByteRangeV1(0, 1), MapModeV1.WRITE)
    assert result.readiness is MapReadinessV1.READY
    assert result.wait_token is None and result.snapshot.pending_ops == ()
    assert all(member is not MapReadinessV1.NOT_READY for member in (result.readiness,))


def test_slice5_map_facts_still_have_no_release_gpu_bytes_clock_or_duration_claim():
    arena = _arena()
    assert not hasattr(arena, "release")
    result = arena.map(arena.handle_for("root"), ByteRangeV1(0, 1), MapModeV1.WRITE)
    assert result.fact.duration_ns is None
    assert not hasattr(result.fact, "timestamp_ns")
