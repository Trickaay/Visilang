"""ResourceModel-v1 recording contract Slice 7: copy/upload/download."""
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
    CopyCompletionResultV1, CopyLegFactV1, CopyLegKindV1,
    CopySubmissionResultV1, DownloadResultV1, PoisonedIntervalV1,
    GpuAccessModeV1, MapModeV1, RecordingResourceArenaV1, UploadResultV1,
)


def _logical(resource_id: str, size: int, *, access=AccessCapabilityV1.READ_WRITE,
             domains=(MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY)):
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (size,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, access, domains, LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "copy-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _physical(resource_id: str, allocation_id: str, *, storage=StorageModeV1.HOST,
              visibility=VisibilityV1.CPU_GPU, generation=3, alignment=1):
    return PhysicalBindingSnapshotV1(
        allocation_id, generation, "recording-0", AdapterKindV1.RECORDING_BYTES,
        32, storage, visibility, ReleaseOwnershipV1.ARENA_OWNED,
        alignment, alignment,
        OpaqueHandleReferenceV1("recording-0", "recording-buffer", allocation_id),
        (), (BindingV1(resource_id, 0, 32, None, None, None),),
    )


def _sync(allocation_id: str, *, initialized=False, sequence=0):
    return AllocationSyncSnapshotV1(
        allocation_id, 3, 32, SyncStatusV1.IDLE,
        (InitializedIntervalV1(0, 32),) if initialized else (),
        (WriterVersionStampV1(0, 32, MemoryDomainV1.HOST, "seed", 1, sequence),)
        if initialized else (), None, (), (), sequence,
    )


def _counter(start=200):
    value = start
    def next_id():
        nonlocal value
        value += 1
        return value
    return next_id


def _arena(*, src_storage=StorageModeV1.HOST, dst_storage=StorageModeV1.HOST,
           src_visibility=VisibilityV1.CPU_GPU, dst_visibility=VisibilityV1.CPU_GPU,
           initialized=True, failure_injector=None, counter=None, descriptors=None,
           alignment=1):
    descriptors = (_logical("src", 32), _logical("dst", 32)) if descriptors is None else descriptors
    return RecordingResourceArenaV1(
        "arena-0", descriptors,
        (_physical("src", "src-alloc", storage=src_storage, visibility=src_visibility,
                   alignment=alignment),
         _physical("dst", "dst-alloc", storage=dst_storage, visibility=dst_visibility,
                   alignment=alignment)),
        (_sync("src-alloc", initialized=initialized, sequence=1 if initialized else 0),
         _sync("dst-alloc")),
        _counter() if counter is None else counter,
        failure_injector=failure_injector,
    )


def _seed(arena, resource_id: str, start: int, payload: bytes):
    result = arena.upload(arena.handle_for(resource_id), ByteRangeV1(start, len(payload)), payload)
    assert result.token is None
    return result


def _assert_code(code, call):
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    return caught.value


def test_wished_copy_transfer_records_are_exact_frozen_slotted_and_kinds_closed():
    expected = {
        CopyLegFactV1: ("fact_id", "kind", "operation_id", "src_allocation", "dst_allocation",
                        "src_start", "src_end", "dst_start", "dst_end",
                        "byte_count", "explicit_payload_copy_legs",
                        "staging_id", "duration_ns"),
        CopySubmissionResultV1: ("token", "snapshots", "facts", "staging_ids"),
        CopyCompletionResultV1: ("token", "status", "snapshots", "transition_facts",
                                 "facts", "payload", "staging_ids"),
        UploadResultV1: ("token", "snapshots", "transition_facts", "facts", "staging_ids"),
        DownloadResultV1: ("token", "payload", "snapshots", "facts", "staging_ids"),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    assert tuple(CopyLegKindV1) == (
        CopyLegKindV1.HOST_MATERIALIZE, CopyLegKindV1.HOST_MAP_WRITE,
        CopyLegKindV1.BUFFER_TO_BUFFER, CopyLegKindV1.BUFFER_TO_HOST_STAGING,
        CopyLegKindV1.HOST_OWNED_BYTES_COPY,
    )
    arena = _arena()
    result = arena.upload(arena.handle_for("dst"), ByteRangeV1(0, 4), b"data")
    for value, name in ((result.facts[0], "fact_id"), (result, "facts")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, "forged")


def test_copy_submission_is_pending_and_completion_atomically_copies_then_publishes_copy_writer():
    arena = _arena(counter=_counter(200))
    _seed(arena, "src", 4, b"abcdefgh")
    src = arena.handle_for("src")
    dst = arena.handle_for("dst")
    before_dst = arena.snapshot_for(dst)
    submitted = arena.copy(src, ByteRangeV1(4, 8), dst, ByteRangeV1(8, 8))
    assert isinstance(submitted, CopySubmissionResultV1)
    assert submitted.facts == (CopyLegFactV1(
        submitted.facts[0].fact_id, CopyLegKindV1.BUFFER_TO_BUFFER,
        submitted.token.operation_id, ("src-alloc", 3), ("dst-alloc", 3),
        4, 12, 8, 16, 8, 1, None, None,
    ),)
    assert arena.bytes_for_testing(dst, ByteRangeV1(8, 8)) == b"\0" * 8
    assert arena.snapshot_for(dst).status is ArenaStatusV1.IN_FLIGHT
    assert arena.snapshot_for(dst).sync_snapshot is before_dst.sync_snapshot
    completed = arena.complete_copy(submitted.token, CompletionStatusV1.SUCCEEDED, False)
    assert isinstance(completed, CopyCompletionResultV1)
    assert arena.bytes_for_testing(dst, ByteRangeV1(8, 8)) == b"abcdefgh"
    stamp = arena.snapshot_for(dst).sync_snapshot.writer_versions
    assert stamp == (WriterVersionStampV1(
        8, 16, MemoryDomainV1.COPY, submitted.token.operation_id, 1, 1,
    ),)
    assert completed.payload is None and completed.staging_ids == ()


def test_copy_validation_is_atomic_for_lengths_bounds_alignment_init_domains_maps_pending_and_overlap():
    arena = _arena(alignment=4)
    src, dst = arena.handle_for("src"), arena.handle_for("dst")
    before_src, before_dst = arena.snapshot_for(src), arena.snapshot_for(dst)
    bad = (
        lambda: arena.copy(src, ByteRangeV1(0, 0), dst, ByteRangeV1(0, 0)),
        lambda: arena.copy(src, ByteRangeV1(0, 4), dst, ByteRangeV1(0, 8)),
        lambda: arena.copy(src, ByteRangeV1(2, 4), dst, ByteRangeV1(0, 4)),
        lambda: arena.copy(src, ByteRangeV1(28, 8), dst, ByteRangeV1(0, 8)),
    )
    for call in bad:
        _assert_code("RM012", call)
        assert arena.snapshot_for(src) is before_src and arena.snapshot_for(dst) is before_dst
    uninitialized = _arena(initialized=False)
    _assert_code("RM009", lambda: uninitialized.copy(
        uninitialized.handle_for("src"), ByteRangeV1(0, 4),
        uninitialized.handle_for("dst"), ByteRangeV1(0, 4)))
    no_copy = _arena(descriptors=(
        _logical("src", 32, domains=(MemoryDomainV1.HOST, MemoryDomainV1.GPU)),
        _logical("dst", 32),))
    _assert_code("RM012", lambda: no_copy.copy(
        no_copy.handle_for("src"), ByteRangeV1(0, 4),
        no_copy.handle_for("dst"), ByteRangeV1(0, 4)))


def test_same_allocation_nonoverlap_is_allowed_but_overlap_and_exact_self_copy_are_rejected():
    descriptors = (_logical("root", 32), _logical("alias", 16))
    physical = PhysicalBindingSnapshotV1(
        "alloc", 3, "recording-0", AdapterKindV1.RECORDING_BYTES, 32,
        StorageModeV1.HOST, VisibilityV1.CPU_GPU, ReleaseOwnershipV1.ARENA_OWNED,
        1, 1, OpaqueHandleReferenceV1("recording-0", "recording-buffer", "one"), (),
        (BindingV1("root", 0, 32, "g", "root", None),
         BindingV1("alias", 8, 16, "g", "root", "root")),)
    arena = RecordingResourceArenaV1("arena-0", descriptors, (physical,),
                                     (_sync("alloc", initialized=True, sequence=1),), _counter())
    root, alias = arena.handle_for("root"), arena.handle_for("alias")
    before = arena.snapshot_for(root)
    for call in (
        lambda: arena.copy(root, ByteRangeV1(8, 4), alias, ByteRangeV1(0, 4)),
        lambda: arena.copy(root, ByteRangeV1(0, 4), root, ByteRangeV1(0, 4)),
    ):
        _assert_code("RM012", call)
        assert arena.snapshot_for(root) is before
    ok = arena.copy(root, ByteRangeV1(0, 4), alias, ByteRangeV1(8, 4))
    arena.complete_copy(ok.token, CompletionStatusV1.SUCCEEDED, False)


def test_active_map_and_pending_gpu_use_block_copy_allocation_wide_without_mutation():
    arena = _arena()
    src, dst = arena.handle_for("src"), arena.handle_for("dst")
    mapped = arena.map(src, ByteRangeV1(0, 4), MapModeV1.READ)
    mapped_snapshot = arena.snapshot_for(src)
    _assert_code("RM012", lambda: arena.copy(
        src, ByteRangeV1(0, 4), dst, ByteRangeV1(0, 4)))
    assert arena.snapshot_for(src) is mapped_snapshot
    arena.unmap(mapped.lease)
    pending = arena.submit_gpu_use("dst-writer", (
        AccessIntentV1(dst, ByteRangeV1(0, 4), GpuAccessModeV1.WRITE),
    ))
    pending_snapshot = arena.snapshot_for(dst)
    _assert_code("RM012", lambda: arena.copy(
        src, ByteRangeV1(0, 4), dst, ByteRangeV1(0, 4)))
    assert arena.snapshot_for(dst) is pending_snapshot
    arena.complete(pending.token, CompletionStatusV1.FAILED, False)


def test_copy_failure_before_side_effects_is_unchanged_and_after_possible_mutation_poison_closes_dst():
    def fail_before(phase, _context):
        if phase == "copy_before_bytes":
            raise RuntimeError("before bytes")
    arena = _arena(failure_injector=fail_before)
    _seed(arena, "src", 0, b"data")
    submitted = arena.copy(arena.handle_for("src"), ByteRangeV1(0, 4),
                           arena.handle_for("dst"), ByteRangeV1(0, 4))
    before = arena.snapshot_for(arena.handle_for("dst")).sync_snapshot
    with pytest.raises(RuntimeError, match="before bytes"):
        arena.complete_copy(submitted.token, CompletionStatusV1.SUCCEEDED, False)
    after = arena.snapshot_for(arena.handle_for("dst"))
    assert after.status is ArenaStatusV1.IDLE and after.sync_snapshot is before
    assert arena.bytes_for_testing(arena.handle_for("dst"), ByteRangeV1(0, 4)) == b"\0" * 4

    def fail_after(phase, _context):
        if phase == "copy_after_bytes":
            raise RuntimeError("after bytes")
    arena = _arena(failure_injector=fail_after)
    _seed(arena, "src", 0, b"data")
    submitted = arena.copy(arena.handle_for("src"), ByteRangeV1(0, 4),
                           arena.handle_for("dst"), ByteRangeV1(4, 4))
    before = arena.snapshot_for(arena.handle_for("dst")).sync_snapshot
    with pytest.raises(RuntimeError, match="after bytes"):
        # Exact reviewer probe: caller uncertainty cannot override known mutation.
        arena.complete_copy(submitted.token, CompletionStatusV1.SUCCEEDED, False)
    after = arena.snapshot_for(arena.handle_for("dst"))
    assert after.sync_snapshot is before
    assert after.poisoned_intervals == (PoisonedIntervalV1(4, 8, "COPY_COMPLETION_FAILURE"),)
    assert arena.bytes_for_testing(arena.handle_for("dst"), ByteRangeV1(4, 4)) == b"data"


def test_host_upload_and_download_have_exact_ordered_accounting_and_owned_immutable_payload():
    arena = _arena()
    uploaded = arena.upload(arena.handle_for("dst"), ByteRangeV1(4, 4), b"data")
    assert isinstance(uploaded, UploadResultV1) and uploaded.token is None
    assert tuple((fact.kind, fact.byte_count, fact.explicit_payload_copy_legs)
                 for fact in uploaded.facts) == (
        (CopyLegKindV1.HOST_MATERIALIZE, 4, 1),
        (CopyLegKindV1.HOST_MAP_WRITE, 4, 1),
    )
    assert len(uploaded.transition_facts) == 1
    downloaded = arena.download(arena.handle_for("dst"), ByteRangeV1(4, 4))
    assert isinstance(downloaded, DownloadResultV1)
    assert downloaded.payload == b"data" and type(downloaded.payload) is bytes
    assert tuple((fact.kind, fact.byte_count, fact.explicit_payload_copy_legs)
                 for fact in downloaded.facts) == (
        (CopyLegKindV1.HOST_OWNED_BYTES_COPY, 4, 1),
    )
    assert downloaded.token is None and downloaded.staging_ids == ()


def test_private_upload_and_download_retain_staging_until_final_completion_with_no_partial_payload():
    arena = _arena(src_storage=StorageModeV1.GPU_PRIVATE,
                   dst_storage=StorageModeV1.GPU_PRIVATE,
                   src_visibility=VisibilityV1.GPU, dst_visibility=VisibilityV1.GPU,
                   initialized=False)
    dst = arena.handle_for("dst")
    uploaded = arena.upload(dst, ByteRangeV1(0, 4), b"data")
    assert uploaded.token is not None and len(uploaded.staging_ids) == 1
    assert arena.staging_ids_for_testing() == uploaded.staging_ids
    assert arena.bytes_for_testing(dst, ByteRangeV1(0, 4)) == b"\0" * 4
    arena.complete_copy(uploaded.token, CompletionStatusV1.SUCCEEDED, False)
    assert arena.staging_ids_for_testing() == ()
    downloaded = arena.download(dst, ByteRangeV1(0, 4))
    assert downloaded.payload is None and downloaded.token is not None
    assert downloaded.facts[0].kind is CopyLegKindV1.BUFFER_TO_HOST_STAGING
    assert arena.staging_ids_for_testing() == downloaded.staging_ids
    completed = arena.complete_copy(downloaded.token, CompletionStatusV1.SUCCEEDED, False)
    assert completed.payload == b"data"
    assert completed.facts[-1].kind is CopyLegKindV1.HOST_OWNED_BYTES_COPY
    assert arena.staging_ids_for_testing() == ()


def test_private_submission_counter_failures_are_atomic_at_every_construction_step():
    for direction, call_count in (("upload", 4), ("download", 3)):
        for fail_at in range(1, call_count + 1):
            calls = 0

            def counter():
                nonlocal calls
                calls += 1
                if calls == fail_at:
                    raise RuntimeError(f"counter-fail-{fail_at}")
                return 500 + calls

            arena = _arena(
                src_storage=StorageModeV1.GPU_PRIVATE,
                dst_storage=StorageModeV1.GPU_PRIVATE,
                src_visibility=VisibilityV1.GPU,
                dst_visibility=VisibilityV1.GPU,
                initialized=direction == "download",
                counter=counter,
            )
            handle = arena.handle_for("dst" if direction == "upload" else "src")
            before = arena.snapshot_for(handle)
            before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 4))
            with pytest.raises(RuntimeError, match=f"counter-fail-{fail_at}"):
                if direction == "upload":
                    arena.upload(handle, ByteRangeV1(0, 4), b"data")
                else:
                    arena.download(handle, ByteRangeV1(0, 4))
            assert arena.staging_ids_for_testing() == ()
            assert arena.snapshot_for(handle) is before
            assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == before_bytes


@pytest.mark.parametrize(("direction", "fact_fail_at"), (
    ("upload", 1), ("upload", 2), ("download", 1),
))
def test_private_submission_fact_failures_are_atomic(
    monkeypatch, direction: str, fact_fail_at: int,
):
    original = RecordingResourceArenaV1._transfer_fact
    calls = 0

    def failing_fact(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fact_fail_at:
            raise RuntimeError(f"fact-fail-{fact_fail_at}")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RecordingResourceArenaV1, "_transfer_fact", failing_fact)
    arena = _arena(
        src_storage=StorageModeV1.GPU_PRIVATE,
        dst_storage=StorageModeV1.GPU_PRIVATE,
        src_visibility=VisibilityV1.GPU,
        dst_visibility=VisibilityV1.GPU,
        initialized=direction == "download",
    )
    handle = arena.handle_for("dst" if direction == "upload" else "src")
    before = arena.snapshot_for(handle)
    before_bytes = arena.bytes_for_testing(handle, ByteRangeV1(0, 4))
    with pytest.raises(RuntimeError, match=f"fact-fail-{fact_fail_at}"):
        if direction == "upload":
            arena.upload(handle, ByteRangeV1(0, 4), b"data")
        else:
            arena.download(handle, ByteRangeV1(0, 4))
    assert arena.staging_ids_for_testing() == ()
    assert arena.snapshot_for(handle) is before
    assert arena.bytes_for_testing(handle, ByteRangeV1(0, 4)) == before_bytes



def test_dependencies_are_explicit_exact_succeeded_and_no_hidden_copy_legs_exist():
    arena = _arena()
    _seed(arena, "src", 0, b"data")
    first = arena.copy(arena.handle_for("src"), ByteRangeV1(0, 4),
                       arena.handle_for("dst"), ByteRangeV1(0, 4))
    _assert_code("RM012", lambda: arena.download(
        arena.handle_for("dst"), ByteRangeV1(0, 4), dependencies=(first.token,)))
    arena.complete_copy(first.token, CompletionStatusV1.SUCCEEDED, False)
    result = arena.download(arena.handle_for("dst"), ByteRangeV1(0, 4),
                            dependencies=(first.token,))
    assert result.payload == b"data"
    assert len(result.facts) == 1
    _assert_code("RM012", lambda: arena.download(
        arena.handle_for("dst"), ByteRangeV1(0, 4), dependencies=(first.token, first.token)))


def test_failed_private_download_never_returns_partial_bytes_and_staging_is_released_only_at_final_failure():
    arena = _arena(src_storage=StorageModeV1.GPU_PRIVATE,
                   src_visibility=VisibilityV1.GPU, initialized=True)
    pending = arena.download(arena.handle_for("src"), ByteRangeV1(0, 4))
    assert pending.payload is None and arena.staging_ids_for_testing() == pending.staging_ids
    failed = arena.complete_copy(pending.token, CompletionStatusV1.FAILED, True)
    assert failed.payload is None and failed.status is CompletionStatusV1.FAILED
    assert arena.staging_ids_for_testing() == ()


def test_mutable_subclass_forged_payload_ranges_dependencies_and_tokens_fail_closed():
    class BytesSubclass(bytes): pass
    class TupleSubclass(tuple): pass
    arena = _arena()
    handle = arena.handle_for("dst")
    before = arena.snapshot_for(handle)
    for payload in (bytearray(b"data"), memoryview(b"data"), BytesSubclass(b"data"), "data"):
        _assert_code("RM012", lambda payload=payload: arena.upload(
            handle, ByteRangeV1(0, 4), payload))
        assert arena.snapshot_for(handle) is before
    _assert_code("RM012", lambda: arena.download(handle, ByteRangeV1(True, 4)))
    _assert_code("RM012", lambda: arena.download(
        handle, ByteRangeV1(0, 4), dependencies=TupleSubclass(())))
    _seed(arena, "dst", 0, b"data")
    pending = arena.copy(handle, ByteRangeV1(0, 4), arena.handle_for("src"), ByteRangeV1(0, 4))
    copied = replace(pending.token)
    _assert_code("RM011", lambda: arena.complete_copy(
        copied, CompletionStatusV1.SUCCEEDED, False))
    assert not hasattr(arena, "release")
