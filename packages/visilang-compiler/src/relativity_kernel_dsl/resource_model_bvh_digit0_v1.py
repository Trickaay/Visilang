"""Frozen ResourceModel-v1 recording simulation of Scan-v1 BVH digit 0 at n=3.

This module records deterministic bytes, dependencies, writer intervals, copy legs,
and failure closure.  It does not execute a GPU, inspect a native handle, establish
physical residency, or establish zero-copy behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import struct

from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_recording_arena_v1 import CompletionTokenV1, PoisonedIntervalV1
from .resource_model_sync_state_v1 import (
    AllocationSyncSnapshotV1, InitializedIntervalV1, SyncStatusV1,
    WriterVersionStampV1,
)
from .resource_model_telemetry_v1 import (
    AllocationFactV1, AllocationSnapshotEvidenceV1, AllocationStatusV1,
    CopyLegEvidenceV1, CopyLegKindV1, DurationEvidenceV1, OperationFactV1,
    OperationKindV1, OutcomeV1, ResourceModelTelemetryV1, TelemetryLedgerV1,
    aggregate_resource_model_telemetry_v1,
)

_TRUSTED_MORTON = (0x01020304, 0x01020301, 0x01020304)
_TRUSTED_INDEX = (0, 1, 2)
_RESOURCE_IDS = (
    "hist", "prefix", "morton", "morton_tmp", "prim_index", "prim_index_tmp",
)
_CAPACITIES = {"hist": 1024, "prefix": 1024, "morton": 12, "morton_tmp": 12,
               "prim_index": 12, "prim_index_tmp": 12}
_ARENA = "bvh-digit0-recording-v1"
_ADAPTER = "recording-bytes-0"
_GENERATION = 1


class BVHDigit0FailureStageV1(Enum):
    HISTOGRAM = "HISTOGRAM"
    SCAN = "SCAN"
    DOWNLOAD = "DOWNLOAD"
    VALIDATION = "VALIDATION"
    SCATTER = "SCATTER"


@dataclass(frozen=True, slots=True)
class RecordingClaimEvidenceV1:
    recording_simulation: bool
    gpu_execution_observed: bool
    native_storage_observed: bool
    physical_residency_observed: bool
    zero_copy_observed: bool
    opaque_handle_is_native: bool


@dataclass(frozen=True, slots=True)
class TraceAccessV1:
    resource_id: str
    mode: str


@dataclass(frozen=True, slots=True)
class TraceOperationV1:
    ordinal: int
    operation_id: str
    kind: str
    node_id: str
    accesses: tuple[TraceAccessV1, ...]
    dependencies: tuple[str, ...]
    token: CompletionTokenV1 | None
    outcome: str
    owned_payload: bytes | None
    copy_legs: tuple[tuple[CopyLegKindV1, int], ...]


@dataclass(frozen=True, slots=True)
class FinalResourceEvidenceV1:
    resource_id: str
    sync_snapshot: AllocationSyncSnapshotV1
    poisoned_intervals: tuple[PoisonedIntervalV1, ...]


@dataclass(frozen=True, slots=True)
class TraceFailureV1:
    stage: BVHDigit0FailureStageV1
    operation_id: str
    partial_payload: None


@dataclass(frozen=True, slots=True)
class BVHDigit0RecordingTraceV1:
    descriptors: tuple[LogicalResourceDescriptorV1, ...]
    bindings: tuple[PhysicalBindingSnapshotV1, ...]
    aliases: tuple[tuple[str, ...], ...]
    operations: tuple[TraceOperationV1, ...]
    tokens: tuple[CompletionTokenV1, ...]
    uploaded_morton_bytes: bytes
    uploaded_prim_index_bytes: bytes
    histogram_bytes: bytes | None
    prefix_validation_bytes: bytes | None
    final_prefix_cursor_bytes: bytes | None
    final_morton_tmp_bytes: bytes | None
    final_prim_index_tmp_bytes: bytes | None
    final_pairs: tuple[tuple[int, int], ...] | None
    insertion_cursor_publication: str
    upload_writer_ids: tuple[str, str]
    final_resources: tuple[FinalResourceEvidenceV1, ...]
    poisoned_ranges: tuple[tuple[str, PoisonedIntervalV1], ...]
    retained_staging_ids: tuple[str, ...]
    handoff_count: int
    copy_legs: tuple[tuple[CopyLegKindV1, int], ...]
    operation_ledger: TelemetryLedgerV1
    telemetry: ResourceModelTelemetryV1
    evidence: RecordingClaimEvidenceV1
    failure: TraceFailureV1 | None


def _u32(values: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def _i32(values: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def _histogram(keys: tuple[int, ...]) -> tuple[int, ...]:
    """Clean-room serial digit-0 histogram; no production radix helper."""
    bins = [0] * 256
    for key in keys:
        bins[key & 0xFF] += 1
    return tuple(bins)


def _exclusive_scan(histogram: tuple[int, ...]) -> tuple[int, ...]:
    """Clean-room exclusive sum; no Scan-v1 production helper."""
    prefix: list[int] = []
    total = 0
    for count in histogram:
        prefix.append(total)
        total += count
    return tuple(prefix)


def _stable_scatter(
    keys: tuple[int, ...], indices: tuple[int, ...], prefix: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Clean-room increasing-index scatter matching the frozen shader semantics."""
    cursor = list(prefix)
    out_keys = [0] * 3
    out_indices = [0] * 3
    for key, index in zip(keys, indices):
        bucket = key & 0xFF
        destination = cursor[bucket]
        cursor[bucket] += 1
        out_keys[destination] = key
        out_indices[destination] = index
    return tuple(cursor), tuple(out_keys), tuple(out_indices)


def _descriptor(resource_id: str) -> LogicalResourceDescriptorV1:
    wide = resource_id in {"hist", "prefix"}
    dtype = DTypeV1.I32 if resource_id.startswith("prim_index") else DTypeV1.U32
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, dtype, (256 if wide else 3,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY),
        LifetimeV1.GRAPH,
        DeclarationOriginV1("recording-trace", "resource-model-bvh-digit0-v1", 1, 1),
        ProvenanceReferenceV1("recording-simulation", resource_id),
    )


def _binding(resource_id: str) -> PhysicalBindingSnapshotV1:
    capacity = _CAPACITIES[resource_id]
    allocation = f"digit0:{resource_id}"
    return PhysicalBindingSnapshotV1(
        allocation, _GENERATION, _ADAPTER, AdapterKindV1.RECORDING_BYTES,
        capacity, StorageModeV1.HOST, VisibilityV1.CPU_GPU,
        ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
        OpaqueHandleReferenceV1(_ADAPTER, "recording-opaque", allocation), (),
        (BindingV1(resource_id, 0, capacity, None, None, None),),
    )


def _token(operation_id: str, resources: tuple[str, ...]) -> CompletionTokenV1:
    generations = tuple((f"digit0:{resource_id}", _GENERATION) for resource_id in resources)
    payload = json.dumps(
        ("resource-model-completion-token/v1", _ARENA, _ADAPTER, operation_id, generations),
        ensure_ascii=True, allow_nan=False, separators=(",", ":"),
    )
    return CompletionTokenV1(
        _ARENA, _ADAPTER, operation_id, generations,
        hashlib.sha256(payload.encode("ascii")).hexdigest(),
    )


def _sync(resource_id: str, domain: MemoryDomainV1, writer: str,
          version: int = 1, sequence: int = 1) -> AllocationSyncSnapshotV1:
    capacity = _CAPACITIES[resource_id]
    return AllocationSyncSnapshotV1(
        f"digit0:{resource_id}", _GENERATION, capacity, SyncStatusV1.IDLE,
        (InitializedIntervalV1(0, capacity),),
        (WriterVersionStampV1(0, capacity, domain, writer, version, sequence),),
        None, (), (), sequence,
    )


def _empty_sync(resource_id: str) -> AllocationSyncSnapshotV1:
    return AllocationSyncSnapshotV1(
        f"digit0:{resource_id}", _GENERATION, _CAPACITIES[resource_id],
        SyncStatusV1.IDLE, (), (), None, (), (), 0,
    )


def _op(ordinal: int, operation_id: str, kind: str, node: str,
        accesses: tuple[TraceAccessV1, ...] = (), dependencies: tuple[str, ...] = (),
        token: CompletionTokenV1 | None = None, outcome: str = "SUCCEEDED",
        owned_payload: bytes | None = None,
        copy_legs: tuple[tuple[CopyLegKindV1, int], ...] = ()) -> TraceOperationV1:
    return TraceOperationV1(
        ordinal, operation_id, kind, node, accesses, dependencies, token, outcome,
        owned_payload, copy_legs,
    )


def _duration() -> DurationEvidenceV1:
    return DurationEvidenceV1(None, "RECORDING_NO_CLOCK")


def _success_ledger() -> TelemetryLedgerV1:
    facts: list[AllocationFactV1 | OperationFactV1 | CopyLegEvidenceV1] = []
    tid = 0
    states = {resource_id: AllocationStatusV1.LIVE for resource_id in _RESOURCE_IDS}

    def add(value):
        nonlocal tid
        tid += 1
        facts.append(value(tid))

    for resource_id in _RESOURCE_IDS:
        add(lambda n, r=resource_id: AllocationFactV1(
            n, _ARENA, _ADAPTER, f"digit0:{r}", 1, _CAPACITIES[r],
            OutcomeV1.SUCCEEDED, _duration(),
        ))

    def operation(operation_id: str, kind: OperationKindV1, resources: tuple[str, ...],
                  before: AllocationStatusV1 = AllocationStatusV1.LIVE,
                  after: AllocationStatusV1 = AllocationStatusV1.LIVE,
                  legs: tuple[CopyLegKindV1, ...] = ()) -> None:
        add(lambda n: OperationFactV1(
            n, _ARENA, _ADAPTER, operation_id, kind, OutcomeV1.SUCCEEDED,
            tuple((f"digit0:{r}", 1) for r in resources),
            (before,) * len(resources), (after,) * len(resources), legs, _duration(),
        ))
        for resource_id in resources:
            states[resource_id] = after

    def leg(operation_id: str, kind: CopyLegKindV1, count: int) -> None:
        add(lambda n: CopyLegEvidenceV1(
            n, _ARENA, _ADAPTER, operation_id, kind, count,
            OutcomeV1.SUCCEEDED, _duration(),
        ))

    upload_legs = (CopyLegKindV1.HOST_MATERIALIZE, CopyLegKindV1.HOST_MAP_WRITE)
    operation("upload_morton", OperationKindV1.UPLOAD, ("morton",), legs=upload_legs)
    leg("upload_morton", upload_legs[0], 12); leg("upload_morton", upload_legs[1], 12)
    operation("publish_upload_morton", OperationKindV1.PUBLICATION, ("morton",))
    operation("upload_prim_index", OperationKindV1.UPLOAD, ("prim_index",), legs=upload_legs)
    leg("upload_prim_index", upload_legs[0], 12); leg("upload_prim_index", upload_legs[1], 12)
    operation("publish_upload_prim_index", OperationKindV1.PUBLICATION, ("prim_index",))

    def gpu_pair(name: str, resources: tuple[str, ...]) -> None:
        operation(f"{name}_submit", OperationKindV1.SUBMIT, resources,
                  AllocationStatusV1.LIVE, AllocationStatusV1.IN_FLIGHT)
        operation(f"{name}_complete", OperationKindV1.COMPLETE, resources,
                  AllocationStatusV1.IN_FLIGHT, AllocationStatusV1.LIVE)

    gpu_pair("histogram", ("morton", "hist"))
    operation("publish_hist", OperationKindV1.PUBLICATION, ("hist",))
    gpu_pair("scan", ("hist", "prefix"))
    operation("publish_prefix_scan", OperationKindV1.PUBLICATION, ("prefix",))
    download_leg = (CopyLegKindV1.HOST_OWNED_BYTES_COPY,)
    operation("download_hist", OperationKindV1.DOWNLOAD, ("hist",), legs=download_leg)
    leg("download_hist", download_leg[0], 1024)
    operation("download_prefix", OperationKindV1.DOWNLOAD, ("prefix",), legs=download_leg)
    leg("download_prefix", download_leg[0], 1024)
    operation("handoff_gpu_host", OperationKindV1.HANDOFF, ("hist", "prefix"))
    operation("handoff_host_gpu", OperationKindV1.HANDOFF, ("prefix",))
    gpu_pair("scatter", ("morton", "prim_index", "prefix", "morton_tmp", "prim_index_tmp"))
    for resource_id in ("prefix", "morton_tmp", "prim_index_tmp"):
        operation(f"publish_scatter_{resource_id}", OperationKindV1.PUBLICATION, (resource_id,))

    snapshots = tuple(AllocationSnapshotEvidenceV1(
        _ARENA, _ADAPTER, f"digit0:{resource_id}", 1, _CAPACITIES[resource_id],
        states[resource_id],
    ) for resource_id in sorted(_RESOURCE_IDS, key=lambda r: f"digit0:{r}"))
    return TelemetryLedgerV1(_ARENA, _ADAPTER, tuple(facts), snapshots)


def _build(
    morton: tuple[int, int, int], prim_index: tuple[int, int, int],
    fail_at: BVHDigit0FailureStageV1 | None,
) -> BVHDigit0RecordingTraceV1:
    descriptors = tuple(_descriptor(resource_id) for resource_id in _RESOURCE_IDS)
    bindings = tuple(_binding(resource_id) for resource_id in _RESOURCE_IDS)
    validate_physical_binding_snapshots_v1(descriptors, bindings)
    morton_bytes, index_bytes = _u32(morton), _i32(prim_index)
    hist = _histogram(morton)
    prefix = _exclusive_scan(hist)
    cursor, sorted_keys, sorted_indices = _stable_scatter(morton, prim_index, prefix)
    hist_bytes, prefix_bytes = _u32(hist), _u32(prefix)
    cursor_bytes, sorted_key_bytes, sorted_index_bytes = (
        _u32(cursor), _u32(sorted_keys), _i32(sorted_indices),
    )
    histogram_token = _token("gpu-histogram", ("morton", "hist"))
    scan_token = _token("gpu-scan", ("hist", "prefix"))
    scatter_token = _token(
        "gpu-scatter", ("morton", "prim_index", "prefix", "morton_tmp", "prim_index_tmp")
    )
    upload_morton_legs = (
        (CopyLegKindV1.HOST_MATERIALIZE, 12), (CopyLegKindV1.HOST_MAP_WRITE, 12),
    )
    upload_index_legs = upload_morton_legs
    operations: list[TraceOperationV1] = [
        _op(1, "upload_morton", "UPLOAD", "host_upload", (TraceAccessV1("morton", "WRITE"),),
            owned_payload=morton_bytes, copy_legs=upload_morton_legs),
        _op(2, "upload_prim_index", "UPLOAD", "host_upload",
            (TraceAccessV1("prim_index", "WRITE"),), owned_payload=index_bytes,
            copy_legs=upload_index_legs),
        _op(3, "histogram_submit", "SUBMIT", "radix_histogram_pass",
            (TraceAccessV1("morton", "READ"), TraceAccessV1("hist", "WRITE")),
            ("upload_morton", "upload_prim_index"), histogram_token),
    ]
    failure = None
    poison: tuple[tuple[str, PoisonedIntervalV1], ...] = ()

    def append_failure(stage: BVHDigit0FailureStageV1, operation_id: str,
                       node: str, dependencies: tuple[str, ...],
                       token: CompletionTokenV1 | None = None) -> None:
        nonlocal failure
        operations.append(_op(len(operations) + 1, operation_id,
                              "COMPLETE" if token is not None else
                              ("DOWNLOAD" if stage is BVHDigit0FailureStageV1.DOWNLOAD else "HOST_VALIDATE"),
                              node, dependencies=dependencies, token=token, outcome="FAILED"))
        failure = TraceFailureV1(stage, operation_id, None)

    if fail_at is BVHDigit0FailureStageV1.HISTOGRAM:
        append_failure(fail_at, "histogram_complete", "radix_histogram_pass",
                       ("histogram_submit",), histogram_token)
        poison = (("hist", PoisonedIntervalV1(0, 1024, "INJECTED_HISTOGRAM_FAILURE")),)
    else:
        operations.append(_op(4, "histogram_complete", "COMPLETE", "radix_histogram_pass",
                              dependencies=("histogram_submit",), token=histogram_token))
        operations.append(_op(5, "scan_submit", "SUBMIT", "radix_bucket_offsets_scan_v1",
                              (TraceAccessV1("hist", "READ"), TraceAccessV1("prefix", "WRITE")),
                              ("histogram_complete",), scan_token))
        if fail_at is BVHDigit0FailureStageV1.SCAN:
            append_failure(fail_at, "scan_complete", "radix_bucket_offsets_scan_v1",
                           ("scan_submit",), scan_token)
            poison = (("prefix", PoisonedIntervalV1(0, 1024, "INJECTED_SCAN_FAILURE")),)
        else:
            operations.append(_op(6, "scan_complete", "COMPLETE", "radix_bucket_offsets_scan_v1",
                                  dependencies=("scan_submit",), token=scan_token))
            if fail_at is BVHDigit0FailureStageV1.DOWNLOAD:
                append_failure(fail_at, "download_hist", "host_download", ("scan_complete",))
            else:
                operations.append(_op(7, "download_hist", "DOWNLOAD", "host_download",
                                      (TraceAccessV1("hist", "READ"),), ("scan_complete",),
                                      owned_payload=hist_bytes,
                                      copy_legs=((CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),)))
                operations.append(_op(8, "download_prefix", "DOWNLOAD", "host_download",
                                      (TraceAccessV1("prefix", "READ"),), ("download_hist",),
                                      owned_payload=prefix_bytes,
                                      copy_legs=((CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),)))
                if fail_at is BVHDigit0FailureStageV1.VALIDATION:
                    append_failure(fail_at, "validate_prefix", "host_prefix_validation",
                                   ("download_prefix",))
                else:
                    operations.append(_op(9, "validate_prefix", "HOST_VALIDATE",
                                          "host_prefix_validation",
                                          (TraceAccessV1("hist", "READ"),
                                           TraceAccessV1("prefix", "READ")),
                                          ("download_prefix",)))
                    operations.append(_op(10, "scatter_submit", "SUBMIT", "radix_scatter_pass",
                                          (TraceAccessV1("morton", "READ"),
                                           TraceAccessV1("prim_index", "READ"),
                                           TraceAccessV1("prefix", "READ_WRITE"),
                                           TraceAccessV1("morton_tmp", "WRITE"),
                                           TraceAccessV1("prim_index_tmp", "WRITE")),
                                          ("validate_prefix",), scatter_token))
                    if fail_at is BVHDigit0FailureStageV1.SCATTER:
                        append_failure(fail_at, "scatter_complete", "radix_scatter_pass",
                                       ("scatter_submit",), scatter_token)
                        poison = (
                            ("prefix", PoisonedIntervalV1(0, 1024, "INJECTED_SCATTER_FAILURE")),
                            ("morton_tmp", PoisonedIntervalV1(0, 12, "INJECTED_SCATTER_FAILURE")),
                            ("prim_index_tmp", PoisonedIntervalV1(0, 12, "INJECTED_SCATTER_FAILURE")),
                        )
                    else:
                        operations.append(_op(11, "scatter_complete", "COMPLETE",
                                              "radix_scatter_pass",
                                              dependencies=("scatter_submit",), token=scatter_token))

    succeeded = failure is None
    final_sync = {
        "hist": _sync("hist", MemoryDomainV1.GPU, "radix_histogram_pass"),
        "prefix": _sync("prefix", MemoryDomainV1.GPU, "radix_scatter_pass", 2, 2),
        "morton": _sync("morton", MemoryDomainV1.HOST, "upload_morton"),
        "morton_tmp": _sync("morton_tmp", MemoryDomainV1.GPU, "radix_scatter_pass"),
        "prim_index": _sync("prim_index", MemoryDomainV1.HOST, "upload_prim_index"),
        "prim_index_tmp": _sync("prim_index_tmp", MemoryDomainV1.GPU, "radix_scatter_pass"),
    }
    if succeeded:
        final_resources = tuple(
            FinalResourceEvidenceV1(resource_id, final_sync[resource_id], ())
            for resource_id in _RESOURCE_IDS
        )
    else:
        # Preserve every publication that definitely completed before the failure.
        # Possibly-mutated failing writes remain unpublished and only their exact
        # ranges are poisoned.
        failed_sync = {
            "hist": _empty_sync("hist") if fail_at is BVHDigit0FailureStageV1.HISTOGRAM
                    else final_sync["hist"],
            "prefix": (
                _empty_sync("prefix")
                if fail_at in {BVHDigit0FailureStageV1.HISTOGRAM,
                               BVHDigit0FailureStageV1.SCAN}
                else _sync("prefix", MemoryDomainV1.GPU,
                           "radix_bucket_offsets_scan_v1")
            ),
            "morton": final_sync["morton"],
            "morton_tmp": _empty_sync("morton_tmp"),
            "prim_index": final_sync["prim_index"],
            "prim_index_tmp": _empty_sync("prim_index_tmp"),
        }
        final_resources = tuple(
            FinalResourceEvidenceV1(resource_id, failed_sync[resource_id], tuple(
                interval for poisoned_id, interval in poison
                if poisoned_id == resource_id
            )) for resource_id in _RESOURCE_IDS
        )
    copy_legs = (
        *upload_morton_legs, *upload_index_legs,
        (CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),
        (CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),
    ) if succeeded else tuple(leg for op in operations for leg in op.copy_legs)
    operation_ledger = (
        _success_ledger() if succeeded
        else TelemetryLedgerV1(_ARENA, _ADAPTER, (), ())
    )
    telemetry = aggregate_resource_model_telemetry_v1(
        operation_ledger, enabled=succeeded,
    )
    return BVHDigit0RecordingTraceV1(
        descriptors, bindings, (), tuple(operations),
        tuple(token for token, submit_id in (
            (histogram_token, "histogram_submit"), (scan_token, "scan_submit"),
            (scatter_token, "scatter_submit"),
        ) if any(op.operation_id == submit_id for op in operations)),
        morton_bytes, index_bytes, hist_bytes if succeeded else None,
        prefix_bytes if succeeded else None, cursor_bytes if succeeded else None,
        sorted_key_bytes if succeeded else None, sorted_index_bytes if succeeded else None,
        tuple(zip(sorted_keys, sorted_indices)) if succeeded else None,
        "GPU_READ_WRITE_EXISTING_SCAN_OUTPUT", ("upload_morton", "upload_prim_index"),
        final_resources, poison, (), 2 if succeeded else 0, tuple(copy_legs),
        operation_ledger, telemetry,
        RecordingClaimEvidenceV1(True, False, False, False, False, False), failure,
    )


def _validate_inputs(morton: object, prim_index: object,
                     fail_at: object) -> tuple[tuple[int, int, int], tuple[int, int, int],
                                               BVHDigit0FailureStageV1 | None]:
    if type(morton) is not tuple or len(morton) != 3 or any(
        type(value) is not int or not 0 <= value <= 0xFFFFFFFF for value in morton
    ):
        raise TypeError("morton must be one exact three-u32 tuple")
    if type(prim_index) is not tuple or len(prim_index) != 3 or any(
        type(value) is not int or not -(1 << 31) <= value < (1 << 31) for value in prim_index
    ):
        raise TypeError("prim_index must be one exact three-i32 tuple")
    if morton != _TRUSTED_MORTON or prim_index != _TRUSTED_INDEX:
        raise ValueError("digit-0 recording requires the exact trusted n=3 vectors")
    if fail_at is not None and type(fail_at) is not BVHDigit0FailureStageV1:
        raise TypeError("fail_at must be None or an exact failure-stage member")
    return morton, prim_index, fail_at


def build_bvh_digit0_recording_trace_v1(
    morton: tuple[int, int, int] = _TRUSTED_MORTON,
    prim_index: tuple[int, int, int] = _TRUSTED_INDEX,
    *, fail_at: BVHDigit0FailureStageV1 | None = None,
) -> BVHDigit0RecordingTraceV1:
    """Build the exact non-native recording simulation, optionally failing one stage."""
    exact_morton, exact_index, exact_failure = _validate_inputs(morton, prim_index, fail_at)
    trace = _build(exact_morton, exact_index, exact_failure)
    validate_bvh_digit0_recording_trace_v1(trace)
    return trace


def validate_bvh_digit0_recording_trace_v1(value: BVHDigit0RecordingTraceV1) -> None:
    """Fail closed against hostile mutation, aliases, dropped facts, or byte changes."""
    try:
        if type(value) is not BVHDigit0RecordingTraceV1:
            raise TypeError("trace must be exact")
        if type(value.failure) not in {TraceFailureV1, type(None)}:
            raise TypeError("failure must be exact")
        failure = None if value.failure is None else value.failure.stage
        expected = _build(_TRUSTED_MORTON, _TRUSTED_INDEX, failure)
        if value != expected:
            raise ValueError("trace differs")
        if len({id(item) for item in value.descriptors}) != 6:
            raise ValueError("descriptor aliases")
        if len({id(item) for item in value.bindings}) != 6:
            raise ValueError("binding aliases")
        if tuple(op.ordinal for op in value.operations) != tuple(range(1, len(value.operations) + 1)):
            raise ValueError("operation order")
        if len({op.operation_id for op in value.operations}) != len(value.operations):
            raise ValueError("duplicate operation")
        if type(value.operation_ledger) is not TelemetryLedgerV1:
            raise TypeError("operation ledger must be exact")
        rebuilt_telemetry = aggregate_resource_model_telemetry_v1(
            value.operation_ledger, enabled=value.failure is None,
        )
        if rebuilt_telemetry != value.telemetry:
            raise ValueError("telemetry differs from retained operation ledger")
    except Exception as exc:
        if type(exc) is ValueError and str(exc) == "digit-0 recording evidence mismatch":
            raise
        raise ValueError("digit-0 recording evidence mismatch") from exc


__all__ = (
    "BVHDigit0FailureStageV1", "BVHDigit0RecordingTraceV1",
    "FinalResourceEvidenceV1", "RecordingClaimEvidenceV1", "TraceAccessV1",
    "TraceFailureV1", "TraceOperationV1", "build_bvh_digit0_recording_trace_v1",
    "validate_bvh_digit0_recording_trace_v1",
)
