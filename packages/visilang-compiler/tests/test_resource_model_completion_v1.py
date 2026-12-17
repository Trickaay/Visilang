"""ResourceModel-v1 recording contract Slice 6: GPU submission/completion only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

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
    WriterVersionStampV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    AccessIntentV1, ArenaStatusV1, ByteRangeV1, CompletionStatusV1,
    CompletionTokenV1, CompletionWaitOutcomeV1, GpuAccessModeV1,
    GpuCompletionResultV1, GpuSubmissionResultV1, GpuTransitionFactV1,
    GpuTransitionKindV1, GpuWaitResultV1, MapModeV1, PendingOperationV1,
    PoisonedIntervalV1, RecordingResourceArenaV1,
)


def _logical(resource_id: str, size: int, *, access=AccessCapabilityV1.READ_WRITE,
             domains=(MemoryDomainV1.HOST, MemoryDomainV1.GPU),
             lifetime=LifetimeV1.GRAPH):
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (size,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, access, domains, lifetime,
        DeclarationOriginV1("test", "completion-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _binding(resource_id: str, offset: int, size: int, *, root="root", group="group"):
    return BindingV1(
        resource_id, offset, size, group, root,
        None if resource_id == root else root,
    )


def _physical(*bindings: BindingV1, allocation_id="alloc", generation=3,
              adapter_id="recording-0", token="buffer-0", capacity=64,
              visibility=VisibilityV1.CPU_GPU):
    return PhysicalBindingSnapshotV1(
        allocation_id, generation, adapter_id, AdapterKindV1.RECORDING_BYTES,
        capacity, StorageModeV1.HOST, visibility,
        ReleaseOwnershipV1.ARENA_OWNED, 1, 1,
        OpaqueHandleReferenceV1(adapter_id, "recording-buffer", token), (),
        tuple(bindings),
    )


def _sync(allocation_id="alloc", generation=3, capacity=64, *, initialized=(), stamps=(), sequence=0):
    return AllocationSyncSnapshotV1(
        allocation_id, generation, capacity, SyncStatusV1.IDLE,
        initialized, stamps, None, (), (), sequence,
    )


def _seeded_sync(allocation_id="alloc", generation=3, capacity=64):
    return _sync(
        allocation_id, generation, capacity,
        initialized=(InitializedIntervalV1(0, capacity),),
        stamps=(WriterVersionStampV1(
            0, capacity, MemoryDomainV1.HOST, "seed", 1, 1,
        ),), sequence=1,
    )


def _counter(start=100):
    value = start
    def next_id():
        nonlocal value
        value += 1
        return value
    return next_id


def _arena(*, descriptors=None, physical=None, syncs=None, failure_injector=None,
           arena_id="arena-0", counter=None):
    descriptors = (
        _logical("root", 32), _logical("alias", 16),
    ) if descriptors is None else descriptors
    physical = (
        _physical(_binding("root", 0, 32), _binding("alias", 8, 16)),
    ) if physical is None else physical
    syncs = (_sync(),) if syncs is None else syncs
    return RecordingResourceArenaV1(
        arena_id, descriptors, physical, syncs,
        _counter() if counter is None else counter,
        failure_injector=failure_injector,
    )


def _intent(arena, resource_id="root", start=0, length=4,
            access=GpuAccessModeV1.WRITE):
    return AccessIntentV1(
        arena.handle_for(resource_id), ByteRangeV1(start, length), access,
    )


def _assert_code(code, call):
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def test_wished_private_completion_records_are_exact_frozen_slotted_and_closed():
    expected = {
        AccessIntentV1: ("resource_handle", "byte_range", "access"),
        CompletionTokenV1: (
            "arena_id", "adapter_id", "operation_id", "allocation_generations", "digest",
        ),
        PendingOperationV1: (
            "operation_id", "node_id", "adapter_id", "accesses", "dependencies",
        ),
        GpuTransitionFactV1: (
            "fact_id", "kind", "operation_id", "allocation_generations", "status",
            "publication_sequences", "duration_ns",
        ),
        GpuSubmissionResultV1: ("token", "snapshots", "fact"),
        GpuCompletionResultV1: (
            "token", "status", "snapshots", "transition_facts", "fact",
        ),
        GpuWaitResultV1: ("token", "status", "timed_out", "snapshots", "fact"),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    assert tuple(GpuAccessModeV1) == (
        GpuAccessModeV1.READ, GpuAccessModeV1.WRITE, GpuAccessModeV1.READ_WRITE,
    )
    assert tuple(CompletionStatusV1) == (
        CompletionStatusV1.PENDING, CompletionStatusV1.SUCCEEDED, CompletionStatusV1.FAILED,
    )
    assert tuple(CompletionWaitOutcomeV1) == (
        CompletionWaitOutcomeV1.SUCCEEDED, CompletionWaitOutcomeV1.FAILED,
        CompletionWaitOutcomeV1.TIMED_OUT,
    )
    arena = _arena()
    submitted = arena.submit_gpu_use("node", (_intent(arena),))
    for value, name in ((submitted.token, "digest"), (submitted.fact, "fact_id"),
                        (submitted.snapshots[0].pending_ops[0], "node_id")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, "forged")


def test_submit_is_in_flight_and_does_not_publish_initialize_or_modify_gpu_bytes():
    arena = _arena(counter=_counter(100))
    handle = arena.handle_for("root")
    before = arena.snapshot_for(handle)
    before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 4))
    submitted = arena.submit_gpu_use("gpu-node", (_intent(arena),))
    assert submitted.token.operation_id == "op-0000000000000065"
    assert submitted.fact.fact_id == "fact-0000000000000066"
    assert submitted.fact == GpuTransitionFactV1(
        "fact-0000000000000066", GpuTransitionKindV1.SUBMITTED,
        submitted.token.operation_id, (("alloc", 3),), CompletionStatusV1.PENDING,
        (("alloc", 3, 0),), None,
    )
    assert submitted.fact.kind is GpuTransitionKindV1.SUBMITTED
    assert submitted.fact.status is CompletionStatusV1.PENDING
    assert submitted.fact.duration_ns is None
    assert arena.poll(submitted.token) is CompletionStatusV1.PENDING
    snapshot = arena.snapshot_for(handle)
    assert snapshot.status is ArenaStatusV1.IN_FLIGHT
    assert snapshot.pending_ops == (PendingOperationV1(
        submitted.token.operation_id, "gpu-node", "recording-0",
        (_intent(arena),), (),
    ),)
    assert snapshot.sync_snapshot is before.sync_snapshot
    assert snapshot.sync_snapshot.initialized_intervals == ()
    assert snapshot.sync_snapshot.writer_versions == ()
    assert snapshot.sync_snapshot.publication_sequence == 0
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == before_bytes


def test_success_publishes_gpu_writes_only_at_completion_and_read_only_success_has_no_version():
    arena = _arena(syncs=(_seeded_sync(),))
    handle = arena.handle_for("root")
    write = arena.submit_gpu_use("writer", (_intent(arena, start=4),))
    assert arena.snapshot_for(handle).sync_snapshot.publication_sequence == 1
    result = arena.complete(write.token, CompletionStatusV1.SUCCEEDED, False)
    assert isinstance(result, GpuCompletionResultV1)
    assert result.status is CompletionStatusV1.SUCCEEDED
    assert result.fact.kind is GpuTransitionKindV1.COMPLETED_SUCCEEDED
    assert result.fact.duration_ns is None
    after_write = arena.snapshot_for(handle)
    assert after_write.status is ArenaStatusV1.IDLE and after_write.pending_ops == ()
    assert after_write.sync_snapshot.publication_sequence == 2
    assert after_write.sync_snapshot.writer_versions == (
        WriterVersionStampV1(0, 4, MemoryDomainV1.HOST, "seed", 1, 1),
        WriterVersionStampV1(4, 8, MemoryDomainV1.GPU, "writer", 2, 2),
        WriterVersionStampV1(8, 64, MemoryDomainV1.HOST, "seed", 1, 1),
    )
    read = arena.submit_gpu_use(
        "reader", (_intent(arena, start=4, access=GpuAccessModeV1.READ),),
        dependencies=(write.token,),
    )
    before_read_completion = arena.snapshot_for(handle).sync_snapshot
    arena.complete(read.token, CompletionStatusV1.SUCCEEDED, False)
    assert arena.snapshot_for(handle).sync_snapshot is before_read_completion


def test_failed_mutation_poison_closes_written_alias_interval_without_tentative_publication():
    arena = _arena()
    root = arena.handle_for("root")
    submitted = arena.submit_gpu_use(
        "writer", (_intent(arena, "alias", 0, 4),),
    )
    before_sync = arena.snapshot_for(root).sync_snapshot
    result = arena.complete(submitted.token, CompletionStatusV1.FAILED, True)
    after = arena.snapshot_for(root)
    assert result.status is CompletionStatusV1.FAILED
    assert result.fact.kind is GpuTransitionKindV1.COMPLETED_FAILED
    assert after.status is ArenaStatusV1.POISONED
    assert after.pending_ops == ()
    assert after.poisoned_intervals == (PoisonedIntervalV1(8, 12, "GPU_COMPLETION_FAILURE"),)
    assert after.sync_snapshot is before_sync
    assert arena.bytes_for_testing(root, ByteRangeV1(8, 4)) == b"\x00" * 4


def test_failed_mutation_known_not_observed_and_failed_read_only_return_idle_without_poison():
    arena = _arena(syncs=(_seeded_sync(),))
    handle = arena.handle_for("root")
    write = arena.submit_gpu_use("writer", (_intent(arena),))
    arena.complete(write.token, CompletionStatusV1.FAILED, False)
    after_write = arena.snapshot_for(handle)
    assert after_write.status is ArenaStatusV1.IDLE
    assert after_write.poisoned_intervals == ()
    read = arena.submit_gpu_use("reader", (_intent(arena, access=GpuAccessModeV1.READ),))
    arena.complete(read.token, CompletionStatusV1.FAILED, True)
    after_read = arena.snapshot_for(handle)
    assert after_read.status is ArenaStatusV1.IDLE
    assert after_read.poisoned_intervals == ()
    assert after_read.sync_snapshot.publication_sequence == 1


def test_wait_timeout_is_clockless_and_leaves_exact_pending_state_unchanged():
    arena = _arena()
    handle = arena.handle_for("root")
    submitted = arena.submit_gpu_use("writer", (_intent(arena),))
    before = arena.snapshot_for(handle)
    result = arena.wait(submitted.token, CompletionWaitOutcomeV1.TIMED_OUT)
    assert isinstance(result, GpuWaitResultV1)
    assert result.timed_out is True
    assert result.status is CompletionStatusV1.PENDING
    assert result.snapshots == (before,)
    assert result.fact.kind is GpuTransitionKindV1.WAIT_TIMED_OUT
    assert result.fact.duration_ns is None
    assert arena.snapshot_for(handle) is before
    assert arena.poll(submitted.token) is CompletionStatusV1.PENDING


def test_wait_injected_success_and_failed_are_completion_callbacks_not_fence_observation():
    arena = _arena()
    success = arena.submit_gpu_use("writer-a", (_intent(arena, start=0),))
    waited = arena.wait(success.token, CompletionWaitOutcomeV1.SUCCEEDED)
    assert waited.status is CompletionStatusV1.SUCCEEDED and not waited.timed_out
    failed = arena.submit_gpu_use("writer-b", (_intent(arena, start=8),))
    waited_failed = arena.wait(failed.token, CompletionWaitOutcomeV1.FAILED)
    assert waited_failed.status is CompletionStatusV1.FAILED and not waited_failed.timed_out
    assert arena.snapshot_for(arena.handle_for("root")).poisoned_intervals == (
        PoisonedIntervalV1(8, 12, "GPU_COMPLETION_FAILURE"),
    )


def test_exact_succeeded_dependencies_form_a_chain_and_pending_failed_or_foreign_do_not():
    arena = _arena()
    first = arena.submit_gpu_use("first", (_intent(arena),))
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "too-early", (_intent(arena, start=8),), dependencies=(first.token,),
    ))
    arena.complete(first.token, CompletionStatusV1.SUCCEEDED, False)
    initialized = arena.snapshot_for(arena.handle_for("root")).sync_snapshot
    assert initialized.initialized_intervals == (InitializedIntervalV1(0, 4),)
    assert initialized.writer_versions == (
        WriterVersionStampV1(0, 4, MemoryDomainV1.GPU, "first", 1, 1),
    )
    second = arena.submit_gpu_use(
        "second", (_intent(arena, start=8),), dependencies=(first.token,),
    )
    arena.complete(second.token, CompletionStatusV1.FAILED, False)
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "after-failure", (_intent(arena, start=12),), dependencies=(second.token,),
    ))
    foreign = _arena(arena_id="arena-foreign")
    foreign_done = foreign.submit_gpu_use("foreign", (_intent(foreign),))
    foreign.complete(foreign_done.token, CompletionStatusV1.SUCCEEDED, False)
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "cross-arena", (_intent(arena, start=12),), dependencies=(foreign_done.token,),
    ))


def test_map_pending_and_alias_conflicts_are_allocation_wide_and_submission_is_atomic():
    arena = _arena(syncs=(_seeded_sync(),))
    mapped = arena.map(arena.handle_for("root"), ByteRangeV1(0, 4), MapModeV1.READ)
    before = arena.snapshot_for(arena.handle_for("root"))
    _assert_code("RM011", lambda: arena.submit_gpu_use("blocked", (_intent(arena),)))
    assert arena.snapshot_for(arena.handle_for("root")) is before
    arena.unmap(mapped.lease)
    pending = arena.submit_gpu_use("pending", (_intent(arena, "alias", 0, 4),))
    in_flight = arena.snapshot_for(arena.handle_for("root"))
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "same-allocation", (_intent(arena, "root", 20, 4),),
    ))
    assert arena.snapshot_for(arena.handle_for("root")) is in_flight
    arena.complete(pending.token, CompletionStatusV1.SUCCEEDED, False)


def test_overlapping_alias_accesses_with_any_writer_conflict_but_overlapping_reads_are_canonical():
    arena = _arena(syncs=(_seeded_sync(),))
    conflicting = (
        _intent(arena, "root", 8, 8, GpuAccessModeV1.READ),
        _intent(arena, "alias", 0, 8, GpuAccessModeV1.WRITE),
    )
    before = arena.snapshot_for(arena.handle_for("root"))
    _assert_code("RM011", lambda: arena.submit_gpu_use("hazard", conflicting))
    assert arena.snapshot_for(arena.handle_for("root")) is before
    reads = (
        _intent(arena, "root", 8, 8, GpuAccessModeV1.READ),
        _intent(arena, "alias", 0, 8, GpuAccessModeV1.READ),
    )
    submitted = arena.submit_gpu_use("reads", reads)
    arena.complete(submitted.token, CompletionStatusV1.SUCCEEDED, False)


def test_gpu_domain_visibility_descriptor_access_initialized_reads_and_graph_lifetime_are_required():
    cases = (
        (
            (_logical("root", 32, domains=(MemoryDomainV1.HOST,)),),
            _physical(_binding("root", 0, 32), visibility=VisibilityV1.CPU),
        ),
        (
            (_logical("root", 32, access=AccessCapabilityV1.READ),),
            _physical(_binding("root", 0, 32)),
        ),
        (
            (_logical("root", 32, lifetime=LifetimeV1.EXTERNAL),),
            _physical(_binding("root", 0, 32)),
        ),
    )
    for descriptors, physical in cases:
        arena = _arena(
            descriptors=descriptors,
            physical=(physical,),
        )
        before = arena.snapshot_for(arena.handle_for("root"))
        _assert_code("RM011", lambda arena=arena: arena.submit_gpu_use(
            "node", (_intent(arena),),
        ))
        assert arena.snapshot_for(arena.handle_for("root")) is before
    uninitialized = _arena()
    before = uninitialized.snapshot_for(uninitialized.handle_for("root"))
    _assert_code("RM009", lambda: uninitialized.submit_gpu_use(
        "reader", (_intent(uninitialized, access=GpuAccessModeV1.READ),),
    ))
    assert uninitialized.snapshot_for(uninitialized.handle_for("root")) is before


def test_submission_failure_before_adapter_observation_changes_no_state_or_bytes():
    def fail(phase, _context):
        if phase == "submit_before_observation":
            raise RuntimeError("adapter did not observe submission")
    arena = _arena(failure_injector=fail)
    handle = arena.handle_for("root")
    before = arena.snapshot_for(handle)
    before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 4))
    with pytest.raises(RuntimeError, match="did not observe"):
        arena.submit_gpu_use("node", (_intent(arena),))
    assert arena.snapshot_for(handle) is before
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == before_bytes


def test_duplicate_stale_foreign_cross_adapter_and_forged_callback_tokens_are_rm011_no_mutation():
    arena = _arena()
    handle = arena.handle_for("root")
    submitted = arena.submit_gpu_use("node", (_intent(arena),))
    arena.complete(submitted.token, CompletionStatusV1.SUCCEEDED, False)
    completed = arena.snapshot_for(handle)
    _assert_code("RM011", lambda: arena.complete(
        submitted.token, CompletionStatusV1.SUCCEEDED, False,
    ))
    assert arena.snapshot_for(handle) is completed

    fresh = arena.submit_gpu_use("fresh", (_intent(arena, start=8),))
    for name, value in (
        ("arena_id", "foreign"), ("adapter_id", "other"),
        ("operation_id", "op-stale"), ("digest", "0" * 64),
        ("allocation_generations", (("alloc", 2),)),
    ):
        forged = replace(fresh.token, **{name: value})
        before = arena.snapshot_for(handle)
        _assert_code("RM011", lambda forged=forged: arena.complete(
            forged, CompletionStatusV1.FAILED, True,
        ))
        assert arena.snapshot_for(handle) is before
    equal_copy = replace(fresh.token)
    _assert_code("RM011", lambda: arena.complete(
        equal_copy, CompletionStatusV1.SUCCEEDED, False,
    ))
    arena.complete(fresh.token, CompletionStatusV1.SUCCEEDED, False)


def test_callback_race_is_deterministically_first_callback_wins_and_token_cannot_be_reused():
    for first, second in (
        (CompletionStatusV1.SUCCEEDED, CompletionStatusV1.FAILED),
        (CompletionStatusV1.FAILED, CompletionStatusV1.SUCCEEDED),
    ):
        arena = _arena()
        submitted = arena.submit_gpu_use("node", (_intent(arena),))
        arena.complete(submitted.token, first, first is CompletionStatusV1.FAILED)
        stable = arena.snapshot_for(arena.handle_for("root"))
        _assert_code("RM011", lambda: arena.complete(
            submitted.token, second, second is CompletionStatusV1.FAILED,
        ))
        assert arena.snapshot_for(arena.handle_for("root")) is stable
        assert arena.poll(submitted.token) is first


def test_exact_collections_nested_records_outcomes_and_bools_fail_closed_without_mutation():
    class TupleSubclass(tuple):
        pass

    arena = _arena()
    handle = arena.handle_for("root")
    before = arena.snapshot_for(handle)
    for accesses in ([], TupleSubclass((_intent(arena),))):
        _assert_code("RM011", lambda accesses=accesses: arena.submit_gpu_use("node", accesses))
    forged_range = ByteRangeV1(0, 4)
    object.__setattr__(forged_range, "length", True)
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "node", (AccessIntentV1(handle, forged_range, GpuAccessModeV1.WRITE),),
    ))
    _assert_code("RM011", lambda: arena.submit_gpu_use(
        "node", (AccessIntentV1(handle, ByteRangeV1(0, 4), "WRITE"),),
    ))
    assert arena.snapshot_for(handle) is before
    submitted = arena.submit_gpu_use("node", (_intent(arena),))
    pending = arena.snapshot_for(handle)
    for outcome in ("SUCCEEDED", CompletionWaitOutcomeV1, object()):
        _assert_code("RM011", lambda outcome=outcome: arena.wait(submitted.token, outcome))
        assert arena.snapshot_for(handle) is pending
    for possible in (0, 1, "false"):
        _assert_code("RM011", lambda possible=possible: arena.complete(
            submitted.token, CompletionStatusV1.FAILED, possible,
        ))
        assert arena.snapshot_for(handle) is pending


def test_poll_is_observation_only_and_fence_or_event_values_cannot_complete_work():
    arena = _arena()
    submitted = arena.submit_gpu_use("node", (_intent(arena),))
    before = arena.snapshot_for(arena.handle_for("root"))
    assert arena.poll(submitted.token) is CompletionStatusV1.PENDING
    assert arena.poll(submitted.token) is CompletionStatusV1.PENDING
    assert arena.snapshot_for(arena.handle_for("root")) is before
    assert not hasattr(submitted.token, "fence")
    assert not hasattr(submitted.token, "event")
    assert not hasattr(arena, "release")
