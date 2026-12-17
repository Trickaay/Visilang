"""Private deterministic bytes-backed ResourceModel-v1 recording arena.

Slices 5-7 implement map/unmap, injected GPU completion, and explicitly
accounted copy/upload/download. Recording modes make no native/residency claim.
There is deliberately no release, clock, fence, event, or native runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Callable

from .resource_model_v1 import (
    AccessCapabilityV1, LifetimeV1, LogicalResourceDescriptorV1, MemoryDomainV1,
    ResourceModelDiagnosticV1, ResourceModelValidationErrorV1, U64_MAX, _fail,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, PhysicalBindingSnapshotV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_sync_state_v1 import (
    AllocationSyncSnapshotV1, TransitionFactV1, publish_write_v1,
    require_initialized, validate_allocation_sync_snapshot_key_v1,
)


class MapModeV1(Enum):
    READ = "READ"
    WRITE = "WRITE"
    READ_WRITE = "READ_WRITE"


class MapReadinessV1(Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"


class ArenaStatusV1(Enum):
    IDLE = "IDLE"
    MAPPED = "MAPPED"
    POISONED = "POISONED"
    IN_FLIGHT = "IN_FLIGHT"


class ArenaTransitionKindV1(Enum):
    MAP_READY = "MAP_READY"
    UNMAP_READ = "UNMAP_READ"
    UNMAP_WRITE = "UNMAP_WRITE"
    UNMAP_POISONED = "UNMAP_POISONED"


class GpuAccessModeV1(Enum):
    READ = "READ"
    WRITE = "WRITE"
    READ_WRITE = "READ_WRITE"


class CompletionStatusV1(Enum):
    PENDING = "PENDING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class CompletionWaitOutcomeV1(Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"


class GpuTransitionKindV1(Enum):
    SUBMITTED = "SUBMITTED"
    COMPLETED_SUCCEEDED = "COMPLETED_SUCCEEDED"
    COMPLETED_FAILED = "COMPLETED_FAILED"
    WAIT_TIMED_OUT = "WAIT_TIMED_OUT"


class CopyLegKindV1(Enum):
    HOST_MATERIALIZE = "HOST_MATERIALIZE"
    HOST_MAP_WRITE = "HOST_MAP_WRITE"
    BUFFER_TO_BUFFER = "BUFFER_TO_BUFFER"
    BUFFER_TO_HOST_STAGING = "BUFFER_TO_HOST_STAGING"
    HOST_OWNED_BYTES_COPY = "HOST_OWNED_BYTES_COPY"


class ZeroResourceOperationKindV1(Enum):
    MAP = "MAP"
    UNMAP = "UNMAP"
    SUBMIT = "SUBMIT"
    COPY = "COPY"
    UPLOAD = "UPLOAD"
    DOWNLOAD = "DOWNLOAD"


@dataclass(frozen=True, slots=True)
class ByteRangeV1:
    start: int
    length: int


@dataclass(frozen=True, slots=True)
class ZeroResourceBindingV1:
    """Logical/EMPTY pair with deliberately no runtime-handle identity."""

    descriptor: LogicalResourceDescriptorV1
    binding_snapshot: PhysicalBindingSnapshotV1


@dataclass(frozen=True, slots=True)
class ZeroResourceTransitionFactV1:
    """The only planning evidence permitted for a zero-byte operation."""

    kind: str
    resource_id: str
    byte_count: int
    operation_kind: ZeroResourceOperationKindV1


@dataclass(frozen=True, slots=True)
class ArenaHandleV1:
    arena_id: str
    adapter_id: str
    resource_id: str
    allocation_id: str
    generation: int
    namespace: str
    token: str
    digest: str


@dataclass(frozen=True, slots=True)
class AccessIntentV1:
    resource_handle: ArenaHandleV1
    byte_range: ByteRangeV1
    access: GpuAccessModeV1


@dataclass(frozen=True, slots=True)
class CompletionTokenV1:
    arena_id: str
    adapter_id: str
    operation_id: str
    allocation_generations: tuple[tuple[str, int], ...]
    digest: str


@dataclass(frozen=True, slots=True)
class PendingOperationV1:
    operation_id: str
    node_id: str
    adapter_id: str
    accesses: tuple[AccessIntentV1, ...]
    dependencies: tuple[CompletionTokenV1, ...]


@dataclass(frozen=True, slots=True)
class CopyPendingOperationV1:
    operation_id: str
    kind: str
    dependencies: tuple[CompletionTokenV1, ...]


@dataclass(frozen=True, slots=True)
class CopyLegFactV1:
    fact_id: str
    kind: CopyLegKindV1
    operation_id: str
    src_allocation: tuple[str, int] | None
    dst_allocation: tuple[str, int] | None
    src_start: int
    src_end: int
    dst_start: int
    dst_end: int
    byte_count: int
    explicit_payload_copy_legs: int
    staging_id: str | None
    duration_ns: None


@dataclass(frozen=True, slots=True)
class MapLeaseV1:
    lease_id: str
    arena_id: str
    adapter_id: str
    resource_id: str
    allocation_id: str
    generation: int
    start: int
    length: int
    mode: MapModeV1
    handle_digest: str


@dataclass(frozen=True, slots=True)
class PoisonedIntervalV1:
    start: int
    end: int
    reason: str


@dataclass(frozen=True, slots=True)
class RecordingAllocationSnapshotV1:
    sync_snapshot: AllocationSyncSnapshotV1
    status: ArenaStatusV1
    active_lease_id: str | None
    pending_ops: tuple[()]
    poisoned_intervals: tuple[PoisonedIntervalV1, ...]


@dataclass(frozen=True, slots=True)
class ArenaTransitionFactV1:
    fact_id: str
    kind: ArenaTransitionKindV1
    lease_id: str
    allocation_id: str
    generation: int
    start: int
    end: int
    mode: MapModeV1
    publication_sequence: int
    duration_ns: None


@dataclass(frozen=True, slots=True)
class MapResultV1:
    readiness: MapReadinessV1
    lease: MapLeaseV1
    view: "MappedByteViewV1"
    wait_token: None
    snapshot: RecordingAllocationSnapshotV1
    fact: ArenaTransitionFactV1


@dataclass(frozen=True, slots=True)
class UnmapResultV1:
    snapshot: RecordingAllocationSnapshotV1
    transition_fact: TransitionFactV1 | None
    fact: ArenaTransitionFactV1


@dataclass(frozen=True, slots=True)
class GpuTransitionFactV1:
    fact_id: str
    kind: GpuTransitionKindV1
    operation_id: str
    allocation_generations: tuple[tuple[str, int], ...]
    status: CompletionStatusV1
    publication_sequences: tuple[tuple[str, int, int], ...]
    duration_ns: None


@dataclass(frozen=True, slots=True)
class GpuSubmissionResultV1:
    token: CompletionTokenV1
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    fact: GpuTransitionFactV1


@dataclass(frozen=True, slots=True)
class GpuCompletionResultV1:
    token: CompletionTokenV1
    status: CompletionStatusV1
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    transition_facts: tuple[TransitionFactV1, ...]
    fact: GpuTransitionFactV1


@dataclass(frozen=True, slots=True)
class GpuWaitResultV1:
    token: CompletionTokenV1
    status: CompletionStatusV1
    timed_out: bool
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    fact: GpuTransitionFactV1


@dataclass(frozen=True, slots=True)
class CopySubmissionResultV1:
    token: CompletionTokenV1
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    facts: tuple[CopyLegFactV1, ...]
    staging_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CopyCompletionResultV1:
    token: CompletionTokenV1
    status: CompletionStatusV1
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    transition_facts: tuple[TransitionFactV1, ...]
    facts: tuple[CopyLegFactV1, ...]
    payload: bytes | None
    staging_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UploadResultV1:
    token: CompletionTokenV1 | None
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    transition_facts: tuple[TransitionFactV1, ...]
    facts: tuple[CopyLegFactV1, ...]
    staging_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DownloadResultV1:
    token: CompletionTokenV1 | None
    payload: bytes | None
    snapshots: tuple[RecordingAllocationSnapshotV1, ...]
    facts: tuple[CopyLegFactV1, ...]
    staging_ids: tuple[str, ...]


def _rm010(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM010", path, message))


def _rm011(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM011", path, message))


def _rm012(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM012", path, message))


def _rm017(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM017", path, message))


def plan_zero_resource_v1(
    descriptor: LogicalResourceDescriptorV1,
    binding: PhysicalBindingSnapshotV1,
    operation_kind: ZeroResourceOperationKindV1,
) -> ZeroResourceTransitionFactV1:
    """Validate an exact structural EMPTY pair and return one pure no-op fact."""
    if type(descriptor) is not LogicalResourceDescriptorV1:
        _rm017("descriptor", "must be an exact LogicalResourceDescriptorV1")
    if descriptor.logical_byte_length != 0:
        _rm017("descriptor.logical_byte_length", "zero-resource planning requires zero bytes")
    if type(operation_kind) is not ZeroResourceOperationKindV1:
        _rm017("operation_kind", "must be an exact ZeroResourceOperationKindV1 member")
    if type(binding) is not PhysicalBindingSnapshotV1:
        _rm017("binding", "must be an exact PhysicalBindingSnapshotV1")
    for name in (
        "allocation_id", "generation", "adapter_id", "adapter_kind", "storage_mode",
        "visibility", "release_ownership", "handle_reference",
    ):
        if getattr(binding, name) is not None:
            _rm017(f"binding.{name}", "EMPTY binding must carry no runtime identity")
    if type(binding.requested_capacity_bytes) is not int or binding.requested_capacity_bytes != 0:
        _rm017("binding.requested_capacity_bytes", "EMPTY binding capacity must be exact zero")
    if type(binding.requested_alignment) is not int or binding.requested_alignment != 1:
        _rm017("binding.requested_alignment", "EMPTY requested alignment must be exact one")
    if type(binding.adapter_required_alignment) is not int or binding.adapter_required_alignment != 1:
        _rm017("binding.adapter_required_alignment", "EMPTY adapter alignment must be exact one")
    if type(binding.adapter_evidence) is not tuple or binding.adapter_evidence:
        _rm017("binding.adapter_evidence", "EMPTY binding must carry no adapter evidence")
    if type(binding.bindings) is not tuple or len(binding.bindings) != 1:
        _rm017("binding.bindings", "EMPTY binding must contain one exact zero interval")
    interval = binding.bindings[0]
    if type(interval) is not BindingV1:
        _rm017("binding.bindings[0]", "must be an exact BindingV1")
    if type(interval.resource_id) is not str or interval.resource_id != descriptor.resource_id:
        _rm017("binding.bindings[0].resource_id", "must exactly match the logical resource id")
    if type(interval.offset_bytes) is not int or interval.offset_bytes != 0:
        _rm017("binding.bindings[0].offset_bytes", "EMPTY interval offset must be exact zero")
    if type(interval.length_bytes) is not int or interval.length_bytes != 0:
        _rm017("binding.bindings[0].length_bytes", "EMPTY interval length must be exact zero")
    for name in ("alias_group_id", "alias_root_resource_id", "view_parent_resource_id"):
        if getattr(interval, name) is not None:
            _rm017(f"binding.bindings[0].{name}", "EMPTY binding cannot carry alias ancestry")
    return ZeroResourceTransitionFactV1(
        "ZERO_NOOP", descriptor.resource_id, 0, operation_kind,
    )


def _id(value: object, path: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        _fail("RM008", path, "must be an exact nonempty NUL-free string")
    return value


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        _fail("RM008", path, "must be an exact u64 integer")
    lower = 1 if positive else 0
    if not lower <= value <= U64_MAX:
        _fail("RM008", path, "must be in u64 range")
    return value


def _digest_fields(fields: tuple[object, ...]) -> str:
    payload = json.dumps(fields, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _handle_digest(arena_id: str, adapter_id: str, resource_id: str,
                   allocation_id: str, generation: int, namespace: str,
                   token: str) -> str:
    return _digest_fields(("resource-model-map-handle/v1", arena_id, adapter_id,
                           resource_id, allocation_id, generation, namespace, token))


def _overlap(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return left_start < right_end and right_start < left_end


class MappedByteViewV1:
    """A lease-bound view which exposes only the mapped range and mode."""

    __slots__ = ("_storage", "_start", "_end", "_mode", "_valid")

    def __init__(self, storage: bytearray, start: int, end: int, mode: MapModeV1) -> None:
        self._storage = storage
        self._start = start
        self._end = end
        self._mode = mode
        self._valid = True

    def _require_valid(self) -> None:
        if not self._valid:
            raise BufferError("mapped view lease is no longer active")

    def _require_read(self) -> None:
        self._require_valid()
        if self._mode is MapModeV1.WRITE:
            raise TypeError("WRITE mapping is not readable")

    def _require_write(self) -> None:
        self._require_valid()
        if self._mode is MapModeV1.READ:
            raise TypeError("READ mapping is not writable")

    def _invalidate(self) -> None:
        self._valid = False

    def __len__(self) -> int:
        self._require_valid()
        return self._end - self._start

    def tobytes(self) -> bytes:
        self._require_read()
        return bytes(self._storage[self._start:self._end])

    def __getitem__(self, key: object) -> object:
        self._require_read()
        local = memoryview(self._storage)[self._start:self._end]
        return local[key]  # type: ignore[index]

    def __setitem__(self, key: object, value: object) -> None:
        self._require_write()
        local = memoryview(self._storage)[self._start:self._end]
        if type(key) is slice:
            if type(value) not in {bytes, bytearray}:
                raise TypeError("slice assignment requires exact bytes or bytearray")
            selected = range(*key.indices(len(local)))
            if len(selected) != len(value):  # type: ignore[arg-type]
                raise ValueError("mapped slice assignment cannot resize storage")
            local[key] = value  # type: ignore[index,assignment]
            return
        if type(key) is not int or type(value) is not int:
            raise TypeError("byte assignment requires exact integer index and value")
        if not 0 <= value <= 255:
            raise ValueError("byte value must be in [0,255]")
        local[key] = value  # type: ignore[index]


class _RecordingBytesAdapterV1:
    """Private mutable byte owner; snapshots crossing the seam remain frozen."""

    __slots__ = ("storage", "failure_injector")

    def __init__(self, capacity: int,
                 failure_injector: Callable[[str, object], None] | None) -> None:
        self.storage = bytearray(capacity)
        self.failure_injector = failure_injector

    def expose(self, start: int, end: int, mode: MapModeV1) -> MappedByteViewV1:
        if self.failure_injector is not None:
            self.failure_injector("map_before_view", (start, end, mode))
        return MappedByteViewV1(self.storage, start, end, mode)

    def finish(self, start: int, end: int, mode: MapModeV1) -> None:
        if self.failure_injector is not None:
            self.failure_injector("unmap_after_write", (start, end, mode))


@dataclass(slots=True)
class _AllocationStateV1:
    physical: PhysicalBindingSnapshotV1
    sync: AllocationSyncSnapshotV1
    adapter: _RecordingBytesAdapterV1
    active_lease: MapLeaseV1 | None
    active_view: MappedByteViewV1 | None
    active_signature: tuple[object, ...] | None
    poisoned: tuple[PoisonedIntervalV1, ...]
    snapshot: RecordingAllocationSnapshotV1


@dataclass(slots=True)
class _TokenStateV1:
    token: CompletionTokenV1
    signature: tuple[object, ...]
    operation: PendingOperationV1
    status: CompletionStatusV1
    # (allocation state, absolute start, absolute end, access)
    resolved: tuple[tuple[_AllocationStateV1, int, int, GpuAccessModeV1], ...]
    allocation_states: tuple[_AllocationStateV1, ...]


@dataclass(slots=True)
class _CopyTokenStateV1:
    token: CompletionTokenV1
    signature: tuple[object, ...]
    operation: CopyPendingOperationV1
    status: CompletionStatusV1
    src_state: _AllocationStateV1 | None
    src_start: int
    src_end: int
    dst_state: _AllocationStateV1 | None
    dst_start: int
    dst_end: int
    allocation_states: tuple[_AllocationStateV1, ...]
    facts: tuple[CopyLegFactV1, ...]
    staging_ids: tuple[str, ...]
    direction: str


class RecordingResourceArenaV1:
    """Deterministic allocation-generation arena with one lease per allocation."""

    __slots__ = (
        "_arena_id", "_descriptors", "_bindings", "_allocations", "_counter",
        "_failure_injector", "_tokens", "_copy_tokens", "_staging", "_zero_resources",
    )

    def __init__(
        self,
        arena_id: str,
        logical_descriptors: tuple[LogicalResourceDescriptorV1, ...],
        physical_snapshots: tuple[PhysicalBindingSnapshotV1, ...],
        sync_snapshots: tuple[AllocationSyncSnapshotV1, ...],
        id_counter: Callable[[], int],
        *,
        failure_injector: Callable[[str, object], None] | None = None,
    ) -> None:
        self._arena_id = _id(arena_id, "arena_id")
        if type(logical_descriptors) is not tuple:
            _fail("RM008", "logical_descriptors", "must be an exact tuple")
        if type(physical_snapshots) is not tuple:
            _fail("RM008", "physical_snapshots", "must be an exact tuple")
        exact_physical = validate_physical_binding_snapshots_v1(
            logical_descriptors, physical_snapshots
        )
        if type(sync_snapshots) is not tuple:
            _fail("RM008", "sync_snapshots", "must be an exact tuple")
        if not callable(id_counter):
            _fail("RM008", "id_counter", "must be callable")
        if failure_injector is not None and not callable(failure_injector):
            _fail("RM008", "failure_injector", "must be None or callable")
        self._descriptors = {item.resource_id: item for item in logical_descriptors}
        self._bindings: dict[str, tuple[PhysicalBindingSnapshotV1, BindingV1]] = {}
        self._allocations: dict[tuple[str, int], _AllocationStateV1] = {}
        self._counter = id_counter
        self._failure_injector = failure_injector
        self._tokens: dict[str, _TokenStateV1] = {}
        self._copy_tokens: dict[str, _CopyTokenStateV1] = {}
        self._staging: dict[str, bytes | bytearray] = {}
        self._zero_resources: dict[str, ZeroResourceBindingV1] = {}

        sync_by_key: dict[tuple[str, int], AllocationSyncSnapshotV1] = {}
        for index, sync in enumerate(sync_snapshots):
            if type(sync) is not AllocationSyncSnapshotV1:
                _fail("RM008", f"sync_snapshots[{index}]", "must be exact AllocationSyncSnapshotV1")
            key = (sync.allocation_id, sync.generation)
            if key in sync_by_key:
                _fail("RM008", "sync_snapshots", "duplicate allocation generation")
            sync_by_key[key] = sync

        for physical in exact_physical:
            if physical.allocation_id is None or physical.generation is None:
                binding = physical.bindings[0]
                descriptor = self._descriptors[binding.resource_id]
                zero = ZeroResourceBindingV1(descriptor, physical)
                plan_zero_resource_v1(descriptor, physical, ZeroResourceOperationKindV1.MAP)
                self._zero_resources[binding.resource_id] = zero
                continue
            if physical.adapter_kind is not AdapterKindV1.RECORDING_BYTES:
                _fail("RM008", "physical_snapshots.adapter_kind", "recording arena requires RECORDING_BYTES")

            key = (physical.allocation_id, physical.generation)
            state = self._allocations.get(key)
            if state is not None:
                sync = state.sync
                if state.physical.requested_capacity_bytes != physical.requested_capacity_bytes:
                    _fail("RM008", "physical_snapshots", "allocation capacity mismatch")
            else:
                sync = sync_by_key.pop(key, None)
                if sync is None:
                    _fail("RM008", "sync_snapshots", "missing allocation-generation snapshot")
            validate_allocation_sync_snapshot_key_v1(
                sync, physical.allocation_id, physical.generation,
                physical.requested_capacity_bytes,
            )
            if state is None:
                snapshot = RecordingAllocationSnapshotV1(
                    sync, ArenaStatusV1.IDLE, None, (), (),
                )
                state = _AllocationStateV1(
                    physical, sync,
                    _RecordingBytesAdapterV1(physical.requested_capacity_bytes, failure_injector),
                    None, None, None, (), snapshot,
                )
                self._allocations[key] = state
            for binding in physical.bindings:
                self._bindings[binding.resource_id] = (physical, binding)
        if sync_by_key:
            _fail("RM008", "sync_snapshots", "foreign allocation-generation snapshot")

    def _next(self, prefix: str) -> str:
        try:
            value = self._counter()
        except Exception:
            raise
        exact = _u64(value, "id_counter.result", positive=True)
        return f"{prefix}-{exact:016x}"

    def _state_for_handle(self, value: object) -> tuple[ArenaHandleV1, BindingV1, _AllocationStateV1]:
        if type(value) is not ArenaHandleV1:
            _fail("RM008", "handle", "must be an exact ArenaHandleV1")
        handle = value
        for name in ("arena_id", "adapter_id", "resource_id", "allocation_id", "namespace", "token", "digest"):
            _id(getattr(handle, name), f"handle.{name}")
        generation = _u64(handle.generation, "handle.generation", positive=True)
        expected_digest = _handle_digest(
            handle.arena_id, handle.adapter_id, handle.resource_id,
            handle.allocation_id, generation, handle.namespace, handle.token,
        )
        if handle.digest != expected_digest:
            _fail("RM008", "handle.digest", "handle digest mismatch")
        entry = self._bindings.get(handle.resource_id)
        if entry is None:
            _fail("RM008", "handle.resource_id", "foreign resource handle")
        physical, binding = entry
        expected = (
            self._arena_id, physical.adapter_id, physical.allocation_id,
            physical.generation, physical.handle_reference.namespace,
            physical.handle_reference.token,
        )
        observed = (
            handle.arena_id, handle.adapter_id, handle.allocation_id,
            handle.generation, handle.namespace, handle.token,
        )
        if observed != expected:
            _fail("RM008", "handle", "foreign or stale arena/adapter/allocation generation")
        key = (handle.allocation_id, handle.generation)
        state = self._allocations.get(key)
        if state is None:
            _fail("RM008", "handle", "foreign or stale allocation generation")
        return handle, binding, state

    def handle_for(self, resource_id: str) -> ArenaHandleV1:
        exact_id = _id(resource_id, "resource_id")
        entry = self._bindings.get(exact_id)
        if entry is None:
            _fail("RM008", "resource_id", "unknown or empty resource")
        physical, _ = entry
        assert physical.allocation_id is not None and physical.generation is not None
        assert physical.adapter_id is not None and physical.handle_reference is not None
        namespace = physical.handle_reference.namespace
        token = physical.handle_reference.token
        digest = _handle_digest(
            self._arena_id, physical.adapter_id, exact_id, physical.allocation_id,
            physical.generation, namespace, token,
        )
        return ArenaHandleV1(
            self._arena_id, physical.adapter_id, exact_id, physical.allocation_id,
            physical.generation, namespace, token, digest,
        )

    def zero_resource_for(self, resource_id: str) -> ZeroResourceBindingV1:
        exact_id = _id(resource_id, "resource_id")
        zero = self._zero_resources.get(exact_id)
        if zero is None:
            _rm017("resource_id", "resource is unknown or nonzero")
        return zero

    def runtime_operation_count_for_testing(self) -> int:
        return len(self._tokens) + len(self._copy_tokens)

    @staticmethod
    def _zero_plan(
        value: ZeroResourceBindingV1, byte_range: ByteRangeV1 | None,
        operation_kind: ZeroResourceOperationKindV1,
    ) -> ZeroResourceTransitionFactV1:
        if type(value) is not ZeroResourceBindingV1:
            _rm017("zero_resource", "must be an exact ZeroResourceBindingV1")
        if byte_range is not None:
            if type(byte_range) is not ByteRangeV1:
                _rm017("range", "must be an exact ByteRangeV1")
            if type(byte_range.start) is not int or type(byte_range.length) is not int:
                _rm017("range", "zero range fields must be exact integers")
            if byte_range.start != 0 or byte_range.length != 0:
                _rm017("range", "zero resource operation requires exact [0,0) range")
        return plan_zero_resource_v1(value.descriptor, value.binding_snapshot, operation_kind)

    def snapshot_for(self, handle: ArenaHandleV1) -> RecordingAllocationSnapshotV1:
        _, _, state = self._state_for_handle(handle)
        return state.snapshot

    def bytes_for_testing(self, handle: ArenaHandleV1, byte_range: ByteRangeV1) -> bytes:
        _, binding, state = self._state_for_handle(handle)
        start, end = self._checked_range(binding, state.physical, byte_range)
        return bytes(state.adapter.storage[start:end])

    def _checked_range(self, binding: BindingV1, physical: PhysicalBindingSnapshotV1,
                       value: object) -> tuple[int, int]:
        if type(value) is not ByteRangeV1:
            _fail("RM008", "range", "must be an exact ByteRangeV1")
        start = _u64(value.start, "range.start")
        length = _u64(value.length, "range.length", positive=True)
        if start > U64_MAX - length:
            _fail("RM008", "range", "range end exceeds u64")
        relative_end = start + length
        if relative_end > binding.length_bytes:
            _fail("RM008", "range", "range exceeds resource binding")
        alignment = max(
            self._descriptors[binding.resource_id].dtype.byte_width,
            physical.requested_alignment,
            physical.adapter_required_alignment,
        )
        if start % alignment or length % alignment:
            _fail("RM008", "range", "range start and length must satisfy effective alignment")
        absolute_start = binding.offset_bytes + start
        absolute_end = absolute_start + length
        if absolute_end > physical.requested_capacity_bytes:
            _fail("RM008", "range", "range exceeds allocation capacity")
        return absolute_start, absolute_end

    def map(self, handle: ArenaHandleV1, byte_range: ByteRangeV1,
            mode: MapModeV1) -> MapResultV1:
        if type(handle) is ZeroResourceBindingV1:
            if type(mode) is not MapModeV1:
                _rm017("mode", "must be an exact MapModeV1 member")
            return self._zero_plan(handle, byte_range, ZeroResourceOperationKindV1.MAP)  # type: ignore[return-value]
        exact_handle, binding, state = self._state_for_handle(handle)
        if type(mode) is not MapModeV1:
            _rm010("mode", "must be an exact MapModeV1 member")
        if state.physical.visibility not in {VisibilityV1.CPU, VisibilityV1.CPU_GPU}:
            _rm010("handle", "allocation is not CPU visible")
        start, end = self._checked_range(binding, state.physical, byte_range)
        descriptor = self._descriptors[exact_handle.resource_id]
        allowed = {
            AccessCapabilityV1.READ: (MapModeV1.READ,),
            AccessCapabilityV1.WRITE: (MapModeV1.WRITE,),
            AccessCapabilityV1.READ_WRITE: tuple(MapModeV1),
        }[descriptor.access_capability]
        if mode not in allowed:
            _rm010("mode", "map mode exceeds descriptor access capability")
        if state.active_lease is not None:
            _rm010("allocation.active_lease", "allocation already has an active lease")
        if state.snapshot.pending_ops:
            _rm010("allocation.pending_ops", "allocation has an in-flight operation")
        for poison in state.poisoned:
            if _overlap(start, end, poison.start, poison.end):
                _rm010("allocation.poisoned_intervals", "map range overlaps poisoned bytes")
        if mode in {MapModeV1.READ, MapModeV1.READ_WRITE}:
            require_initialized(state.sync, start, end - start)

        # Adapter exposure is the transaction boundary.  Nothing mutable in the
        # arena changes before this returns successfully.
        view = state.adapter.expose(start, end, mode)
        lease = MapLeaseV1(
            self._next("lease"), self._arena_id, exact_handle.adapter_id,
            exact_handle.resource_id, exact_handle.allocation_id,
            exact_handle.generation, start, end - start, mode, exact_handle.digest,
        )
        fact = ArenaTransitionFactV1(
            self._next("fact"), ArenaTransitionKindV1.MAP_READY, lease.lease_id,
            lease.allocation_id, lease.generation, start, end, mode,
            state.sync.publication_sequence, None,
        )
        state.active_lease = lease
        state.active_view = view
        state.active_signature = (
            lease.lease_id, lease.arena_id, lease.adapter_id, lease.resource_id,
            lease.allocation_id, lease.generation, lease.start, lease.length,
            lease.mode, lease.handle_digest,
        )
        state.snapshot = RecordingAllocationSnapshotV1(
            state.sync, ArenaStatusV1.MAPPED, lease.lease_id, (), state.poisoned,
        )
        return MapResultV1(
            MapReadinessV1.READY, lease, view, None, state.snapshot, fact,
        )

    def _validate_lease(self, value: object, state: _AllocationStateV1) -> MapLeaseV1:
        if type(value) is not MapLeaseV1:
            _rm010("lease", "must be an exact MapLeaseV1")
        lease = value
        try:
            for name in ("lease_id", "arena_id", "adapter_id", "resource_id",
                         "allocation_id", "handle_digest"):
                candidate = getattr(lease, name)
                if type(candidate) is not str or not candidate or "\x00" in candidate:
                    _rm010(f"lease.{name}", "must be an exact nonempty string")
            if type(lease.generation) is not int or not 1 <= lease.generation <= U64_MAX:
                _rm010("lease.generation", "must be an exact positive u64")
            if type(lease.start) is not int or type(lease.length) is not int:
                _rm010("lease.range", "must contain exact integer range")
            if lease.start < 0 or lease.length <= 0 or lease.start > U64_MAX - lease.length:
                _rm010("lease.range", "must contain a checked nonempty u64 range")
            if type(lease.mode) is not MapModeV1:
                _rm010("lease.mode", "must be an exact MapModeV1 member")
        except ResourceModelValidationErrorV1:
            raise
        active = state.active_lease
        if active is None or lease is not active:
            _rm010("lease", "stale, duplicate, foreign, or forged lease")
        observed_signature = (
            lease.lease_id, lease.arena_id, lease.adapter_id, lease.resource_id,
            lease.allocation_id, lease.generation, lease.start, lease.length,
            lease.mode, lease.handle_digest,
        )
        if observed_signature != state.active_signature:
            _rm010("lease", "active lease fields were altered")
        # Recompute expected fields, including resource-bound digest.
        physical, binding = self._bindings[lease.resource_id]
        expected = (
            self._arena_id, physical.adapter_id, physical.allocation_id,
            physical.generation, binding.offset_bytes + (lease.start - binding.offset_bytes),
            lease.length,
        )
        observed = (
            lease.arena_id, lease.adapter_id, lease.allocation_id,
            lease.generation, lease.start, lease.length,
        )
        if observed != expected:
            _rm010("lease", "stale, foreign, or wrong-range lease")
        expected_digest = self.handle_for(lease.resource_id).digest
        if lease.handle_digest != expected_digest:
            _rm010("lease.handle_digest", "lease handle digest mismatch")
        return lease

    def _poison(self, state: _AllocationStateV1, lease: MapLeaseV1) -> None:
        new = PoisonedIntervalV1(lease.start, lease.start + lease.length, "UNMAP_FAILURE")
        candidates = sorted((*state.poisoned, new), key=lambda item: (item.start, item.end))
        merged: list[PoisonedIntervalV1] = []
        for item in candidates:
            if merged and item.start <= merged[-1].end:
                previous = merged[-1]
                merged[-1] = PoisonedIntervalV1(
                    previous.start, max(previous.end, item.end), "UNMAP_FAILURE"
                )
            else:
                merged.append(item)
        state.poisoned = tuple(merged)
        if state.active_view is not None:
            state.active_view._invalidate()
        state.active_lease = None
        state.active_view = None
        state.active_signature = None
        state.snapshot = RecordingAllocationSnapshotV1(
            state.sync, ArenaStatusV1.POISONED, None, (), state.poisoned,
        )

    def unmap(self, lease: MapLeaseV1) -> UnmapResultV1:
        if type(lease) is ZeroResourceBindingV1:
            return self._zero_plan(lease, None, ZeroResourceOperationKindV1.UNMAP)  # type: ignore[return-value]
        if type(lease) is not MapLeaseV1:
            _rm010("lease", "must be an exact MapLeaseV1")
        key = None
        if type(lease.allocation_id) is str and type(lease.generation) is int:
            key = (lease.allocation_id, lease.generation)
        state = self._allocations.get(key) if key is not None else None
        if state is None:
            _rm010("lease", "foreign or stale allocation-generation lease")
        exact = self._validate_lease(lease, state)
        view = state.active_view
        assert view is not None
        transition: TransitionFactV1 | None = None
        updated = state.sync
        try:
            state.adapter.finish(exact.start, exact.start + exact.length, exact.mode)
            if exact.mode in {MapModeV1.WRITE, MapModeV1.READ_WRITE}:
                updated, transition = publish_write_v1(
                    state.sync, exact.start, exact.length, MemoryDomainV1.HOST,
                    exact.lease_id,
                )
                kind = ArenaTransitionKindV1.UNMAP_WRITE
            else:
                kind = ArenaTransitionKindV1.UNMAP_READ
            fact = ArenaTransitionFactV1(
                self._next("fact"), kind, exact.lease_id, exact.allocation_id,
                exact.generation, exact.start, exact.start + exact.length, exact.mode,
                updated.publication_sequence, None,
            )
        except Exception:
            self._poison(state, exact)
            raise

        state.sync = updated
        view._invalidate()
        state.active_lease = None
        state.active_view = None
        state.active_signature = None
        status = ArenaStatusV1.POISONED if state.poisoned else ArenaStatusV1.IDLE
        state.snapshot = RecordingAllocationSnapshotV1(
            state.sync, status, None, (), state.poisoned,
        )
        return UnmapResultV1(state.snapshot, transition, fact)

    @staticmethod
    def _token_signature(token: CompletionTokenV1) -> tuple[object, ...]:
        if type(token) is not CompletionTokenV1:
            _rm011("token", "must be an exact CompletionTokenV1")
        for name in ("arena_id", "adapter_id", "operation_id", "digest"):
            value = getattr(token, name)
            if type(value) is not str or not value or "\x00" in value:
                _rm011(f"token.{name}", "must be an exact nonempty NUL-free string")
        generations = token.allocation_generations
        if type(generations) is not tuple or not generations:
            _rm011("token.allocation_generations", "must be an exact nonempty tuple")
        checked: list[tuple[str, int]] = []
        for index, item in enumerate(generations):
            if type(item) is not tuple or len(item) != 2:
                _rm011(f"token.allocation_generations[{index}]", "must be an exact pair")
            allocation_id, generation = item
            if type(allocation_id) is not str or not allocation_id or "\x00" in allocation_id:
                _rm011(f"token.allocation_generations[{index}].allocation_id", "invalid allocation id")
            if type(generation) is not int or not 1 <= generation <= U64_MAX:
                _rm011(f"token.allocation_generations[{index}].generation", "invalid generation")
            checked.append((allocation_id, generation))
        if tuple(checked) != generations or len(set(checked)) != len(checked):
            _rm011("token.allocation_generations", "must contain unique exact pairs")
        expected = _digest_fields((
            "resource-model-completion-token/v1", token.arena_id, token.adapter_id,
            token.operation_id, token.allocation_generations,
        ))
        if token.digest != expected:
            _rm011("token.digest", "completion token digest mismatch")
        return (
            token.arena_id, token.adapter_id, token.operation_id,
            token.allocation_generations, token.digest,
        )

    def _token_state(self, value: object, *, require_pending: bool) -> _TokenStateV1:
        if type(value) is not CompletionTokenV1:
            _rm011("token", "must be an exact CompletionTokenV1")
        token = value
        signature = self._token_signature(token)
        entry = self._tokens.get(token.operation_id)
        if entry is None or token is not entry.token or signature != entry.signature:
            _rm011("token", "foreign, stale, copied, or forged completion token")
        if token.arena_id != self._arena_id:
            _rm011("token.arena_id", "cross-arena completion token")
        if require_pending and entry.status is not CompletionStatusV1.PENDING:
            _rm011("token", "duplicate or stale completion callback")
        return entry

    @staticmethod
    def _merge_poisoned(
        existing: tuple[PoisonedIntervalV1, ...], start: int, end: int,
    ) -> tuple[PoisonedIntervalV1, ...]:
        candidates = sorted(
            (*existing, PoisonedIntervalV1(start, end, "GPU_COMPLETION_FAILURE")),
            key=lambda item: (item.start, item.end),
        )
        merged: list[PoisonedIntervalV1] = []
        for item in candidates:
            if merged and item.start <= merged[-1].end:
                previous = merged[-1]
                reason = (
                    "GPU_COMPLETION_FAILURE"
                    if item.reason == "GPU_COMPLETION_FAILURE"
                    or previous.reason == "GPU_COMPLETION_FAILURE"
                    else previous.reason
                )
                merged[-1] = PoisonedIntervalV1(
                    previous.start, max(previous.end, item.end), reason,
                )
            else:
                merged.append(item)
        return tuple(merged)

    def submit_gpu_use(
        self,
        node_id: str,
        accesses: tuple[AccessIntentV1, ...],
        dependencies: tuple[CompletionTokenV1, ...] = (),
    ) -> GpuSubmissionResultV1:
        if type(accesses) is tuple and len(accesses) == 1:
            intent = accesses[0]
            if type(intent) is AccessIntentV1 and type(intent.resource_handle) is ZeroResourceBindingV1:
                if type(node_id) is not str or not node_id or "\x00" in node_id:
                    _rm017("node_id", "must be an exact nonempty NUL-free string")
                if type(intent.access) is not GpuAccessModeV1:
                    _rm017("accesses[0].access", "must be an exact GpuAccessModeV1 member")
                if dependencies != ():
                    _rm017("dependencies", "zero submission cannot carry dependencies")
                return self._zero_plan(intent.resource_handle, intent.byte_range, ZeroResourceOperationKindV1.SUBMIT)  # type: ignore[return-value]
        if type(node_id) is not str or not node_id or "\x00" in node_id:
            _rm011("node_id", "must be an exact nonempty NUL-free string")
        if type(accesses) is not tuple or not accesses:
            _rm011("accesses", "must be an exact nonempty tuple")
        if type(dependencies) is not tuple:
            _rm011("dependencies", "must be an exact tuple")
        for index, dependency in enumerate(dependencies):
            entry = self._token_state(dependency, require_pending=False)
            if entry.status is not CompletionStatusV1.SUCCEEDED:
                _rm011(f"dependencies[{index}]", "dependency token must be succeeded")
        if len({id(item) for item in dependencies}) != len(dependencies):
            _rm011("dependencies", "dependency tokens must be unique")

        resolved: list[tuple[_AllocationStateV1, int, int, GpuAccessModeV1]] = []
        adapter_id: str | None = None
        states: list[_AllocationStateV1] = []
        for index, intent in enumerate(accesses):
            if type(intent) is not AccessIntentV1:
                _rm011(f"accesses[{index}]", "must be an exact AccessIntentV1")
            if type(intent.resource_handle) is not ArenaHandleV1:
                _rm011(f"accesses[{index}].resource_handle", "must be an exact ArenaHandleV1")
            if type(intent.byte_range) is not ByteRangeV1:
                _rm011(f"accesses[{index}].byte_range", "must be an exact ByteRangeV1")
            if type(intent.access) is not GpuAccessModeV1:
                _rm011(f"accesses[{index}].access", "must be an exact GpuAccessModeV1")
            try:
                handle, binding, state = self._state_for_handle(intent.resource_handle)
                start, end = self._checked_range(binding, state.physical, intent.byte_range)
            except ResourceModelValidationErrorV1 as error:
                _rm011(f"accesses[{index}]", f"invalid handle/range: {error.diagnostic.code}")
            descriptor = self._descriptors[handle.resource_id]
            if descriptor.lifetime is not LifetimeV1.GRAPH:
                _rm011(f"accesses[{index}]", "GPU submission requires GRAPH lifetime")
            if MemoryDomainV1.GPU not in descriptor.permitted_domains:
                _rm011(f"accesses[{index}]", "descriptor does not permit GPU domain")
            if state.physical.visibility not in {VisibilityV1.GPU, VisibilityV1.CPU_GPU}:
                _rm011(f"accesses[{index}]", "allocation is not GPU visible")
            allowed = {
                AccessCapabilityV1.READ: (GpuAccessModeV1.READ,),
                AccessCapabilityV1.WRITE: (GpuAccessModeV1.WRITE,),
                AccessCapabilityV1.READ_WRITE: tuple(GpuAccessModeV1),
            }[descriptor.access_capability]
            if intent.access not in allowed:
                _rm011(f"accesses[{index}].access", "access exceeds descriptor capability")
            if state.active_lease is not None:
                _rm011(f"accesses[{index}]", "allocation has an active map")
            if state.snapshot.pending_ops:
                _rm011(f"accesses[{index}]", "allocation already has a pending operation")
            for poison in state.poisoned:
                if _overlap(start, end, poison.start, poison.end):
                    _rm011(f"accesses[{index}]", "access overlaps poisoned bytes")
            if intent.access in {GpuAccessModeV1.READ, GpuAccessModeV1.READ_WRITE}:
                require_initialized(state.sync, start, end - start)
            if adapter_id is None:
                adapter_id = handle.adapter_id
            elif adapter_id != handle.adapter_id:
                _rm011("accesses", "one submission cannot cross adapters")
            resolved.append((state, start, end, intent.access))
            if all(existing is not state for existing in states):
                states.append(state)

        for left_index, (left_state, left_start, left_end, left_access) in enumerate(resolved):
            for right_state, right_start, right_end, right_access in resolved[left_index + 1:]:
                if left_state is not right_state or not _overlap(
                    left_start, left_end, right_start, right_end,
                ):
                    continue
                if left_access is not GpuAccessModeV1.READ or right_access is not GpuAccessModeV1.READ:
                    _rm011("accesses", "overlapping aliases conflict when either access mutates")

        assert adapter_id is not None
        if self._failure_injector is not None:
            self._failure_injector("submit_before_observation", (node_id, accesses, dependencies))

        operation_id = self._next("op")
        generations = tuple(
            (state.sync.allocation_id, state.sync.generation) for state in states
        )
        digest = _digest_fields((
            "resource-model-completion-token/v1", self._arena_id, adapter_id,
            operation_id, generations,
        ))
        token = CompletionTokenV1(
            self._arena_id, adapter_id, operation_id, generations, digest,
        )
        operation = PendingOperationV1(
            operation_id, node_id, adapter_id, accesses, dependencies,
        )
        fact = GpuTransitionFactV1(
            self._next("fact"), GpuTransitionKindV1.SUBMITTED, operation_id,
            generations, CompletionStatusV1.PENDING,
            tuple((allocation_id, generation, state.sync.publication_sequence)
                  for (allocation_id, generation), state in zip(generations, states)),
            None,
        )
        signature = self._token_signature(token)
        token_state = _TokenStateV1(
            token, signature, operation, CompletionStatusV1.PENDING,
            tuple(resolved), tuple(states),
        )
        self._tokens[operation_id] = token_state
        snapshots: list[RecordingAllocationSnapshotV1] = []
        for state in states:
            state.snapshot = RecordingAllocationSnapshotV1(
                state.sync, ArenaStatusV1.IN_FLIGHT, None, (operation,), state.poisoned,
            )
            snapshots.append(state.snapshot)
        return GpuSubmissionResultV1(token, tuple(snapshots), fact)

    def _copy_dependencies(
        self, dependencies: object,
    ) -> tuple[CompletionTokenV1, ...]:
        if type(dependencies) is not tuple:
            _rm012("dependencies", "must be an exact tuple")
        checked: list[CompletionTokenV1] = []
        for index, dependency in enumerate(dependencies):
            if type(dependency) is not CompletionTokenV1:
                _rm012(f"dependencies[{index}]", "must be an exact completion token")
            entry = self._tokens.get(dependency.operation_id)
            copy_entry = self._copy_tokens.get(dependency.operation_id)
            candidate = entry if entry is not None else copy_entry
            if candidate is None:
                _rm012(f"dependencies[{index}]", "foreign dependency token")
            try:
                signature = self._token_signature(dependency)
            except ResourceModelValidationErrorV1:
                _rm012(f"dependencies[{index}]", "invalid dependency token")
            if dependency is not candidate.token or signature != candidate.signature:
                _rm012(f"dependencies[{index}]", "copied or forged dependency token")
            if candidate.status is not CompletionStatusV1.SUCCEEDED:
                _rm012(f"dependencies[{index}]", "dependency token must be succeeded")
            checked.append(dependency)
        if len({id(item) for item in checked}) != len(checked):
            _rm012("dependencies", "dependency tokens must be unique")
        return tuple(checked)

    def _copy_ready_state(
        self, state: _AllocationStateV1, start: int, end: int, path: str,
    ) -> None:
        if state.active_lease is not None:
            _rm012(path, "allocation has an active map")
        if state.snapshot.pending_ops:
            _rm012(path, "allocation has a pending operation")
        for poison in state.poisoned:
            if _overlap(start, end, poison.start, poison.end):
                _rm012(path, "range overlaps poisoned bytes")

    def _new_copy_token(
        self, operation: CopyPendingOperationV1,
        states: tuple[_AllocationStateV1, ...],
    ) -> CompletionTokenV1:
        if not states:
            _rm012("operation", "copy operation must reference an allocation")
        adapter_id = states[0].physical.adapter_id
        assert adapter_id is not None
        generations = tuple((state.sync.allocation_id, state.sync.generation) for state in states)
        digest = _digest_fields((
            "resource-model-completion-token/v1", self._arena_id, adapter_id,
            operation.operation_id, generations,
        ))
        return CompletionTokenV1(
            self._arena_id, adapter_id, operation.operation_id, generations, digest,
        )

    def _mark_copy_pending(
        self, states: tuple[_AllocationStateV1, ...], operation: CopyPendingOperationV1,
    ) -> tuple[RecordingAllocationSnapshotV1, ...]:
        snapshots: list[RecordingAllocationSnapshotV1] = []
        for state in states:
            state.snapshot = RecordingAllocationSnapshotV1(
                state.sync, ArenaStatusV1.IN_FLIGHT, None, (operation,), state.poisoned,
            )
            snapshots.append(state.snapshot)
        return tuple(snapshots)

    def copy(
        self, src_handle: ArenaHandleV1, src_range: ByteRangeV1,
        dst_handle: ArenaHandleV1, dst_range: ByteRangeV1,
        dependencies: tuple[CompletionTokenV1, ...] = (),
    ) -> CopySubmissionResultV1:
        if type(src_handle) is ZeroResourceBindingV1 or type(dst_handle) is ZeroResourceBindingV1:
            if type(src_handle) is not ZeroResourceBindingV1 or type(dst_handle) is not ZeroResourceBindingV1:
                _rm017("copy", "zero copy requires two exact zero resources")
            if dependencies != ():
                _rm017("dependencies", "zero copy cannot carry dependencies")
            src_fact = self._zero_plan(src_handle, src_range, ZeroResourceOperationKindV1.COPY)
            self._zero_plan(dst_handle, dst_range, ZeroResourceOperationKindV1.COPY)
            if src_handle.descriptor.resource_id != dst_handle.descriptor.resource_id:
                _rm017("copy", "one zero planning fact cannot name two resource ids")
            return src_fact  # type: ignore[return-value]
        exact_dependencies = self._copy_dependencies(dependencies)
        try:
            src_exact, src_binding, src_state = self._state_for_handle(src_handle)
            dst_exact, dst_binding, dst_state = self._state_for_handle(dst_handle)
            src_start, src_end = self._checked_range(src_binding, src_state.physical, src_range)
            dst_start, dst_end = self._checked_range(dst_binding, dst_state.physical, dst_range)
        except ResourceModelValidationErrorV1 as error:
            if error.diagnostic.code == "RM009":
                raise
            _rm012("copy", f"invalid handle or range: {error.diagnostic.code}")
        if src_end - src_start != dst_end - dst_start:
            _rm012("copy.ranges", "source and destination lengths must be equal")
        src_descriptor = self._descriptors[src_exact.resource_id]
        dst_descriptor = self._descriptors[dst_exact.resource_id]
        if MemoryDomainV1.COPY not in src_descriptor.permitted_domains or MemoryDomainV1.COPY not in dst_descriptor.permitted_domains:
            _rm012("copy.domains", "both resources must permit COPY")
        if src_descriptor.access_capability is AccessCapabilityV1.WRITE:
            _rm012("src_handle", "source is not readable")
        if dst_descriptor.access_capability is AccessCapabilityV1.READ:
            _rm012("dst_handle", "destination is not writable")
        if src_exact.adapter_id != dst_exact.adapter_id:
            _rm012("copy", "copy cannot cross adapters")
        self._copy_ready_state(src_state, src_start, src_end, "src_handle")
        if dst_state is not src_state:
            self._copy_ready_state(dst_state, dst_start, dst_end, "dst_handle")
        require_initialized(src_state.sync, src_start, src_end - src_start)
        if src_state is dst_state and _overlap(src_start, src_end, dst_start, dst_end):
            _rm012("copy.ranges", "same-allocation copy ranges must not overlap")
        if self._failure_injector is not None:
            self._failure_injector("copy_submit_before_observation", (src_range, dst_range))
        operation_id = self._next("copy")
        operation = CopyPendingOperationV1(operation_id, "COPY", exact_dependencies)
        states = (src_state,) if src_state is dst_state else (src_state, dst_state)
        token = self._new_copy_token(operation, states)
        fact = CopyLegFactV1(
            self._next("fact"), CopyLegKindV1.BUFFER_TO_BUFFER, operation_id,
            (src_state.sync.allocation_id, src_state.sync.generation),
            (dst_state.sync.allocation_id, dst_state.sync.generation),
            src_start, src_end, dst_start, dst_end,
            dst_end - dst_start, 1, None, None,
        )
        entry = _CopyTokenStateV1(
            token, self._token_signature(token), operation, CompletionStatusV1.PENDING,
            src_state, src_start, src_end, dst_state, dst_start, dst_end,
            states, (fact,), (), "COPY",
        )
        self._copy_tokens[operation_id] = entry
        return CopySubmissionResultV1(
            token, self._mark_copy_pending(states, operation), (fact,), (),
        )

    def _copy_entry(self, value: object) -> _CopyTokenStateV1:
        if type(value) is not CompletionTokenV1:
            _rm011("token", "must be an exact CompletionTokenV1")
        token = value
        signature = self._token_signature(token)
        entry = self._copy_tokens.get(token.operation_id)
        if entry is None or token is not entry.token or signature != entry.signature:
            _rm011("token", "foreign, stale, copied, or forged copy token")
        if entry.status is not CompletionStatusV1.PENDING:
            _rm011("token", "duplicate or stale copy completion")
        return entry

    def _settle_copy_states(
        self, entry: _CopyTokenStateV1,
    ) -> tuple[RecordingAllocationSnapshotV1, ...]:
        snapshots: list[RecordingAllocationSnapshotV1] = []
        for state in entry.allocation_states:
            status = ArenaStatusV1.POISONED if state.poisoned else ArenaStatusV1.IDLE
            state.snapshot = RecordingAllocationSnapshotV1(
                state.sync, status, None, (), state.poisoned,
            )
            snapshots.append(state.snapshot)
        return tuple(snapshots)

    def complete_copy(
        self, token: CompletionTokenV1, outcome: CompletionStatusV1,
        adapter_mutation_possible: bool,
    ) -> CopyCompletionResultV1:
        entry = self._copy_entry(token)
        if type(outcome) is not CompletionStatusV1 or outcome not in {
            CompletionStatusV1.SUCCEEDED, CompletionStatusV1.FAILED,
        }:
            _rm012("outcome", "must be exact SUCCEEDED or FAILED")
        if type(adapter_mutation_possible) is not bool:
            _rm012("adapter_mutation_possible", "must be an exact bool")
        transitions: list[TransitionFactV1] = []
        extra_facts: list[CopyLegFactV1] = []
        payload: bytes | None = None
        bytes_mutated = False
        try:
            if outcome is CompletionStatusV1.SUCCEEDED:
                if self._failure_injector is not None:
                    self._failure_injector("copy_before_bytes", entry.operation)
                if entry.direction == "UPLOAD":
                    assert entry.dst_state is not None and entry.staging_ids
                    source = bytes(self._staging[entry.staging_ids[0]])
                    entry.dst_state.adapter.storage[entry.dst_start:entry.dst_end] = source
                    bytes_mutated = True
                elif entry.direction == "DOWNLOAD":
                    assert entry.src_state is not None and entry.staging_ids
                    source = bytes(entry.src_state.adapter.storage[entry.src_start:entry.src_end])
                    self._staging[entry.staging_ids[0]] = bytearray(source)
                    bytes_mutated = True
                else:
                    assert entry.src_state is not None and entry.dst_state is not None
                    source = bytes(entry.src_state.adapter.storage[entry.src_start:entry.src_end])
                    entry.dst_state.adapter.storage[entry.dst_start:entry.dst_end] = source
                    bytes_mutated = True
                if self._failure_injector is not None:
                    self._failure_injector("copy_after_bytes", entry.operation)
                if entry.dst_state is not None:
                    updated, transition = publish_write_v1(
                        entry.dst_state.sync, entry.dst_start,
                        entry.dst_end - entry.dst_start, MemoryDomainV1.COPY,
                        entry.operation.operation_id,
                    )
                    entry.dst_state.sync = updated
                    transitions.append(transition)
                if entry.direction == "DOWNLOAD":
                    staging_id = entry.staging_ids[0]
                    payload = bytes(self._staging[staging_id])
                    extra_facts.append(CopyLegFactV1(
                        self._next("fact"), CopyLegKindV1.HOST_OWNED_BYTES_COPY,
                        entry.operation.operation_id,
                        None if entry.src_state is None else (
                            entry.src_state.sync.allocation_id, entry.src_state.sync.generation),
                        None, entry.src_start, entry.src_end, 0, len(payload),
                        len(payload), 1, staging_id, None,
                    ))
            elif adapter_mutation_possible and entry.dst_state is not None:
                entry.dst_state.poisoned = self._merge_poisoned_reason(
                    entry.dst_state.poisoned, entry.dst_start, entry.dst_end,
                    "COPY_COMPLETION_FAILURE",
                )
        except Exception:
            # Known byte mutation is authoritative.  The caller hint may only
            # conservatively widen uncertainty; it can never cancel it.
            if (bytes_mutated or adapter_mutation_possible) and entry.dst_state is not None:
                entry.dst_state.poisoned = self._merge_poisoned_reason(
                    entry.dst_state.poisoned, entry.dst_start, entry.dst_end,
                    "COPY_COMPLETION_FAILURE",
                )
            entry.status = CompletionStatusV1.FAILED
            self._settle_copy_states(entry)
            for staging_id in entry.staging_ids:
                self._staging.pop(staging_id, None)
            raise
        entry.status = outcome
        snapshots = self._settle_copy_states(entry)
        for staging_id in entry.staging_ids:
            self._staging.pop(staging_id, None)
        return CopyCompletionResultV1(
            token, outcome, snapshots, tuple(transitions),
            entry.facts + tuple(extra_facts), payload, entry.staging_ids,
        )

    @staticmethod
    def _merge_poisoned_reason(
        existing: tuple[PoisonedIntervalV1, ...], start: int, end: int, reason: str,
    ) -> tuple[PoisonedIntervalV1, ...]:
        candidates = sorted((*existing, PoisonedIntervalV1(start, end, reason)),
                            key=lambda item: (item.start, item.end))
        merged: list[PoisonedIntervalV1] = []
        for item in candidates:
            if merged and item.start <= merged[-1].end:
                previous = merged[-1]
                merged[-1] = PoisonedIntervalV1(
                    previous.start, max(previous.end, item.end), reason,
                )
            else:
                merged.append(item)
        return tuple(merged)

    def staging_ids_for_testing(self) -> tuple[str, ...]:
        return tuple(sorted(self._staging))

    def _transfer_fact(
        self, kind: CopyLegKindV1, operation_id: str,
        state: _AllocationStateV1, start: int, end: int,
        *, staging_id: str | None = None, source: bool = False,
    ) -> CopyLegFactV1:
        allocation = (state.sync.allocation_id, state.sync.generation)
        src_start, src_end = (start, end) if source else (0, end - start)
        dst_start, dst_end = (0, end - start) if source else (start, end)
        return CopyLegFactV1(
            self._next("fact"), kind, operation_id,
            allocation if source else None, None if source else allocation,
            src_start, src_end, dst_start, dst_end,
            end - start, 1, staging_id, None,
        )

    def upload(
        self, handle: ArenaHandleV1, byte_range: ByteRangeV1, payload: bytes,
        dependencies: tuple[CompletionTokenV1, ...] = (),
    ) -> UploadResultV1:
        if type(handle) is ZeroResourceBindingV1:
            if type(payload) is not bytes or payload != b"":
                _rm017("payload", "zero upload payload must be exact empty bytes")
            if dependencies != ():
                _rm017("dependencies", "zero upload cannot carry dependencies")
            return self._zero_plan(handle, byte_range, ZeroResourceOperationKindV1.UPLOAD)  # type: ignore[return-value]
        exact_dependencies = self._copy_dependencies(dependencies)
        if type(payload) is not bytes:
            _rm012("payload", "must be exact immutable bytes")
        try:
            exact_handle, binding, state = self._state_for_handle(handle)
            start, end = self._checked_range(binding, state.physical, byte_range)
        except ResourceModelValidationErrorV1 as error:
            _rm012("upload", f"invalid handle or range: {error.diagnostic.code}")
        if len(payload) != end - start:
            _rm012("payload", "payload length must exactly equal destination range")
        descriptor = self._descriptors[exact_handle.resource_id]
        if descriptor.access_capability is AccessCapabilityV1.READ:
            _rm012("handle", "upload destination is not writable")
        self._copy_ready_state(state, start, end, "handle")
        host_path = state.physical.storage_mode in {StorageModeV1.HOST, StorageModeV1.SHARED}
        if host_path and MemoryDomainV1.HOST not in descriptor.permitted_domains:
            _rm012("handle", "host upload requires HOST domain")
        if not host_path and MemoryDomainV1.COPY not in descriptor.permitted_domains:
            _rm012("handle", "private upload requires COPY domain")
        operation_id = self._next("upload")
        materialized = self._transfer_fact(
            CopyLegKindV1.HOST_MATERIALIZE, operation_id, state, start, end,
        )
        if host_path:
            if self._failure_injector is not None:
                self._failure_injector("upload_before_bytes", (handle, byte_range))
            state.adapter.storage[start:end] = bytes(payload)
            try:
                if self._failure_injector is not None:
                    self._failure_injector("upload_after_bytes", (handle, byte_range))
                updated, transition = publish_write_v1(
                    state.sync, start, end - start, MemoryDomainV1.HOST, operation_id,
                )
            except Exception:
                state.poisoned = self._merge_poisoned_reason(
                    state.poisoned, start, end, "UPLOAD_FAILURE",
                )
                state.snapshot = RecordingAllocationSnapshotV1(
                    state.sync, ArenaStatusV1.POISONED, None, (), state.poisoned,
                )
                raise
            state.sync = updated
            state.snapshot = RecordingAllocationSnapshotV1(
                updated, ArenaStatusV1.IDLE, None, (), state.poisoned,
            )
            map_fact = self._transfer_fact(
                CopyLegKindV1.HOST_MAP_WRITE, operation_id, state, start, end,
            )
            return UploadResultV1(
                None, (state.snapshot,), (transition,),
                (materialized, map_fact), (),
            )
        staging_id = self._next("staging")
        operation = CopyPendingOperationV1(operation_id, "UPLOAD", exact_dependencies)
        token = self._new_copy_token(operation, (state,))
        copy_fact = self._transfer_fact(
            CopyLegKindV1.BUFFER_TO_BUFFER, operation_id, state, start, end,
            staging_id=staging_id,
        )
        facts = (materialized, copy_fact)
        entry = _CopyTokenStateV1(
            token, self._token_signature(token), operation, CompletionStatusV1.PENDING,
            None, 0, len(payload), state, start, end, (state,), facts,
            (staging_id,), "UPLOAD",
        )
        pending_snapshot = RecordingAllocationSnapshotV1(
            state.sync, ArenaStatusV1.IN_FLIGHT, None, (operation,), state.poisoned,
        )
        result = UploadResultV1(
            token, (pending_snapshot,), (), facts, (staging_id,),
        )
        # Commit only after every identity, fact, token, entry, snapshot and
        # result construction has succeeded.  Nothing fallible follows.
        self._staging[staging_id] = bytes(payload)
        self._copy_tokens[operation_id] = entry
        state.snapshot = pending_snapshot
        return result

    def download(
        self, handle: ArenaHandleV1, byte_range: ByteRangeV1,
        dependencies: tuple[CompletionTokenV1, ...] = (),
    ) -> DownloadResultV1:
        if type(handle) is ZeroResourceBindingV1:
            if dependencies != ():
                _rm017("dependencies", "zero download cannot carry dependencies")
            return self._zero_plan(handle, byte_range, ZeroResourceOperationKindV1.DOWNLOAD)  # type: ignore[return-value]
        exact_dependencies = self._copy_dependencies(dependencies)
        try:
            exact_handle, binding, state = self._state_for_handle(handle)
            start, end = self._checked_range(binding, state.physical, byte_range)
        except ResourceModelValidationErrorV1 as error:
            _rm012("download", f"invalid handle or range: {error.diagnostic.code}")
        descriptor = self._descriptors[exact_handle.resource_id]
        if descriptor.access_capability is AccessCapabilityV1.WRITE:
            _rm012("handle", "download source is not readable")
        self._copy_ready_state(state, start, end, "handle")
        require_initialized(state.sync, start, end - start)
        host_path = state.physical.storage_mode in {StorageModeV1.HOST, StorageModeV1.SHARED}
        if host_path and MemoryDomainV1.HOST not in descriptor.permitted_domains:
            _rm012("handle", "host download requires HOST domain")
        if not host_path and MemoryDomainV1.COPY not in descriptor.permitted_domains:
            _rm012("handle", "private download requires COPY domain")
        operation_id = self._next("download")
        if host_path:
            payload = bytes(state.adapter.storage[start:end])
            fact = self._transfer_fact(
                CopyLegKindV1.HOST_OWNED_BYTES_COPY, operation_id, state,
                start, end, source=True,
            )
            return DownloadResultV1(None, payload, (state.snapshot,), (fact,), ())
        staging_id = self._next("staging")
        operation = CopyPendingOperationV1(operation_id, "DOWNLOAD", exact_dependencies)
        token = self._new_copy_token(operation, (state,))
        fact = self._transfer_fact(
            CopyLegKindV1.BUFFER_TO_HOST_STAGING, operation_id, state, start, end,
            staging_id=staging_id, source=True,
        )
        entry = _CopyTokenStateV1(
            token, self._token_signature(token), operation, CompletionStatusV1.PENDING,
            state, start, end, None, 0, end - start, (state,), (fact,),
            (staging_id,), "DOWNLOAD",
        )
        pending_snapshot = RecordingAllocationSnapshotV1(
            state.sync, ArenaStatusV1.IN_FLIGHT, None, (operation,), state.poisoned,
        )
        result = DownloadResultV1(
            token, None, (pending_snapshot,), (fact,), (staging_id,),
        )
        # Atomic submission commit; all fallible construction is complete.
        self._staging[staging_id] = bytearray(end - start)
        self._copy_tokens[operation_id] = entry
        state.snapshot = pending_snapshot
        return result

    def poll(self, token: CompletionTokenV1) -> CompletionStatusV1:
        if type(token) is CompletionTokenV1 and token.operation_id in self._copy_tokens:
            entry = self._copy_tokens[token.operation_id]
            signature = self._token_signature(token)
            if token is not entry.token or signature != entry.signature:
                _rm011("token", "foreign, stale, copied, or forged completion token")
            return entry.status
        return self._token_state(token, require_pending=False).status

    def complete(
        self,
        token: CompletionTokenV1,
        outcome: CompletionStatusV1,
        adapter_mutation_possible: bool,
    ) -> GpuCompletionResultV1:
        entry = self._token_state(token, require_pending=True)
        if type(outcome) is not CompletionStatusV1 or outcome not in {
            CompletionStatusV1.SUCCEEDED, CompletionStatusV1.FAILED,
        }:
            _rm011("outcome", "completion outcome must be exact SUCCEEDED or FAILED")
        if type(adapter_mutation_possible) is not bool:
            _rm011("adapter_mutation_possible", "must be an exact bool")

        sync_updates: dict[int, AllocationSyncSnapshotV1] = {
            id(state): state.sync for state in entry.allocation_states
        }
        transition_facts: list[TransitionFactV1] = []
        poison_updates: dict[int, tuple[PoisonedIntervalV1, ...]] = {
            id(state): state.poisoned for state in entry.allocation_states
        }
        if outcome is CompletionStatusV1.SUCCEEDED:
            for state, start, end, access in entry.resolved:
                if access in {GpuAccessModeV1.WRITE, GpuAccessModeV1.READ_WRITE}:
                    updated, transition = publish_write_v1(
                        sync_updates[id(state)], start, end - start,
                        MemoryDomainV1.GPU, entry.operation.node_id,
                    )
                    sync_updates[id(state)] = updated
                    transition_facts.append(transition)
            kind = GpuTransitionKindV1.COMPLETED_SUCCEEDED
        else:
            if adapter_mutation_possible:
                for state, start, end, access in entry.resolved:
                    if access in {GpuAccessModeV1.WRITE, GpuAccessModeV1.READ_WRITE}:
                        poison_updates[id(state)] = self._merge_poisoned(
                            poison_updates[id(state)], start, end,
                        )
            kind = GpuTransitionKindV1.COMPLETED_FAILED

        fact = GpuTransitionFactV1(
            self._next("fact"), kind, entry.operation.operation_id,
            token.allocation_generations, outcome,
            tuple((state.sync.allocation_id, state.sync.generation,
                   sync_updates[id(state)].publication_sequence)
                  for state in entry.allocation_states),
            None,
        )
        snapshots: list[RecordingAllocationSnapshotV1] = []
        for state in entry.allocation_states:
            state.sync = sync_updates[id(state)]
            state.poisoned = poison_updates[id(state)]
            status = ArenaStatusV1.POISONED if state.poisoned else ArenaStatusV1.IDLE
            state.snapshot = RecordingAllocationSnapshotV1(
                state.sync, status, None, (), state.poisoned,
            )
            snapshots.append(state.snapshot)
        entry.status = outcome
        return GpuCompletionResultV1(
            token, outcome, tuple(snapshots), tuple(transition_facts), fact,
        )

    def wait(
        self,
        token: CompletionTokenV1,
        outcome: CompletionWaitOutcomeV1,
    ) -> GpuWaitResultV1:
        entry = self._token_state(token, require_pending=True)
        if type(outcome) is not CompletionWaitOutcomeV1:
            _rm011("outcome", "wait outcome must be an exact CompletionWaitOutcomeV1")
        if outcome is CompletionWaitOutcomeV1.TIMED_OUT:
            snapshots = tuple(state.snapshot for state in entry.allocation_states)
            fact = GpuTransitionFactV1(
                self._next("fact"), GpuTransitionKindV1.WAIT_TIMED_OUT,
                entry.operation.operation_id, token.allocation_generations,
                CompletionStatusV1.PENDING,
                tuple((state.sync.allocation_id, state.sync.generation,
                       state.sync.publication_sequence)
                      for state in entry.allocation_states),
                None,
            )
            return GpuWaitResultV1(
                token, CompletionStatusV1.PENDING, True, snapshots, fact,
            )
        completion_status = (
            CompletionStatusV1.SUCCEEDED
            if outcome is CompletionWaitOutcomeV1.SUCCEEDED
            else CompletionStatusV1.FAILED
        )
        completed = self.complete(
            token, completion_status,
            outcome is CompletionWaitOutcomeV1.FAILED,
        )
        return GpuWaitResultV1(
            token, completion_status, False, completed.snapshots, completed.fact,
        )


__all__ = (
    "AccessIntentV1", "ArenaHandleV1", "ArenaStatusV1",
    "ArenaTransitionFactV1", "ArenaTransitionKindV1", "ByteRangeV1",
    "CompletionStatusV1", "CompletionTokenV1", "CompletionWaitOutcomeV1",
    "CopyCompletionResultV1", "CopyLegFactV1", "CopyLegKindV1",
    "CopyPendingOperationV1", "CopySubmissionResultV1", "DownloadResultV1",
    "GpuAccessModeV1", "GpuCompletionResultV1", "GpuSubmissionResultV1",
    "GpuTransitionFactV1", "GpuTransitionKindV1", "GpuWaitResultV1",
    "MapLeaseV1", "MapModeV1", "MapReadinessV1", "MapResultV1",
    "MappedByteViewV1", "PendingOperationV1", "PoisonedIntervalV1",
    "RecordingAllocationSnapshotV1", "RecordingResourceArenaV1", "UnmapResultV1",
    "UploadResultV1", "ZeroResourceBindingV1", "ZeroResourceOperationKindV1",
    "ZeroResourceTransitionFactV1", "plan_zero_resource_v1",
)
