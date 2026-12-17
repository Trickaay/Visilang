"""Private ResourceModel-v1 immutable physical-binding recording contract.

Slices 2-3 record immutable bindings, contiguous views, and alias observations.
They deliberately contain no arena/allocation operations, interval synchronization
state, residency, commitment, mapping, submission, or native runtime implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json

from .resource_model_v1 import (
    DTypeV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    U64_MAX,
    _fail,
    _validate_descriptor,
)

SCHEMA_PHYSICAL_BINDINGS_V1 = "relativity.resource-model.physical-binding-snapshots/v1"


class AdapterKindV1(Enum):
    RECORDING_BYTES = "RECORDING_BYTES"
    SDL3_GPU = "SDL3_GPU"
    METAL = "METAL"


class StorageModeV1(Enum):
    HOST = "HOST"
    GPU_PRIVATE = "GPU_PRIVATE"
    SHARED = "SHARED"
    ADAPTER_OPAQUE = "ADAPTER_OPAQUE"


class VisibilityV1(Enum):
    CPU = "CPU"
    GPU = "GPU"
    CPU_GPU = "CPU_GPU"


class ReleaseOwnershipV1(Enum):
    ARENA_OWNED = "ARENA_OWNED"
    ADAPTER_OWNED = "ADAPTER_OWNED"
    EXTERNAL_BORROWED = "EXTERNAL_BORROWED"


class AdapterEvidenceKindV1(Enum):
    NATIVE_STORAGE_MODE = "NATIVE_STORAGE_MODE"
    HANDLE_IDENTITY_NONAUTHORITATIVE = "HANDLE_IDENTITY_NONAUTHORITATIVE"


class IntervalRelationV1(Enum):
    DISJOINT = "DISJOINT"
    TOUCHING = "TOUCHING"
    EQUAL = "EQUAL"
    PARTIAL_OVERLAP = "PARTIAL_OVERLAP"
    CONTAINS = "CONTAINS"
    CONTAINED_BY = "CONTAINED_BY"
    ZERO_LENGTH = "ZERO_LENGTH"


@dataclass(frozen=True, slots=True)
class BindingV1:
    resource_id: str
    offset_bytes: int
    length_bytes: int
    alias_group_id: str | None
    alias_root_resource_id: str | None
    view_parent_resource_id: str | None


@dataclass(frozen=True, slots=True)
class OpaqueHandleReferenceV1:
    """Serializable adapter-scoped identity; never a raw runtime object."""

    adapter_id: str
    namespace: str
    token: str


@dataclass(frozen=True, slots=True)
class AdapterEvidenceV1:
    kind: AdapterEvidenceKindV1
    value: str


@dataclass(frozen=True, slots=True)
class PhysicalBindingSnapshotV1:
    allocation_id: str | None
    generation: int | None
    adapter_id: str | None
    adapter_kind: AdapterKindV1 | None
    requested_capacity_bytes: int
    storage_mode: StorageModeV1 | None
    visibility: VisibilityV1 | None
    release_ownership: ReleaseOwnershipV1 | None
    requested_alignment: int
    adapter_required_alignment: int
    handle_reference: OpaqueHandleReferenceV1 | None
    adapter_evidence: tuple[AdapterEvidenceV1, ...]
    bindings: tuple[BindingV1, ...]


def _exact_nonempty_string(value: object, path: str, code: str = "RM001") -> str:
    if type(value) is not str:
        _fail(code, path, "must be an exact string")
    if not value:
        _fail(code, path, "must be nonempty")
    if "\x00" in value:
        _fail(code, path, "must be NUL-free")
    return value


def _optional_id(value: object, path: str) -> None:
    if value is not None:
        _exact_nonempty_string(value, path)


def _u64(value: object, path: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        _fail("RM003", path, "must be an exact u64 integer")
    lower = 1 if positive else 0
    if not lower <= value <= U64_MAX:
        qualifier = "positive " if positive else ""
        _fail("RM003", path, f"must be a {qualifier}u64 integer")
    return value


def _alignment(value: object, path: str) -> int:
    exact = _u64(value, path, positive=True)
    if exact & (exact - 1):
        _fail("RM003", path, "must be a power of two")
    return exact


def _checked_interval(offset: object, length: object, path: str) -> tuple[int, int]:
    exact_offset = _u64(offset, f"{path}.offset")
    exact_length = _u64(length, f"{path}.length")
    if exact_offset > U64_MAX - exact_length:
        _fail("RM003", path, "interval end exceeds u64")
    return exact_offset, exact_offset + exact_length


def interval_relation_v1(
    left_offset: object,
    left_length: object,
    right_offset: object,
    right_length: object,
) -> IntervalRelationV1:
    """Classify two checked half-open u64 byte intervals without observing bindings."""

    left_start, left_end = _checked_interval(left_offset, left_length, "left_interval")
    right_start, right_end = _checked_interval(right_offset, right_length, "right_interval")
    if left_start == left_end or right_start == right_end:
        return IntervalRelationV1.ZERO_LENGTH
    if left_start == right_start and left_end == right_end:
        return IntervalRelationV1.EQUAL
    if left_end == right_start or right_end == left_start:
        return IntervalRelationV1.TOUCHING
    if left_end < right_start or right_end < left_start:
        return IntervalRelationV1.DISJOINT
    if left_start <= right_start and right_end <= left_end:
        return IntervalRelationV1.CONTAINS
    if right_start <= left_start and left_end <= right_end:
        return IntervalRelationV1.CONTAINED_BY
    return IntervalRelationV1.PARTIAL_OVERLAP


def intervals_overlap_v1(
    left_offset: object,
    left_length: object,
    right_offset: object,
    right_length: object,
) -> bool:
    """Return whether two nonempty checked half-open byte intervals intersect."""

    return interval_relation_v1(
        left_offset, left_length, right_offset, right_length
    ) in {
        IntervalRelationV1.EQUAL,
        IntervalRelationV1.PARTIAL_OVERLAP,
        IntervalRelationV1.CONTAINS,
        IntervalRelationV1.CONTAINED_BY,
    }


def _validate_binding(value: object, path: str) -> BindingV1:
    if type(value) is not BindingV1:
        _fail("RM001", path, "must be an exact BindingV1")
    binding = value
    _exact_nonempty_string(binding.resource_id, f"{path}.resource_id", "RM002")
    _u64(binding.offset_bytes, f"{path}.offset_bytes")
    _u64(binding.length_bytes, f"{path}.length_bytes")
    _optional_id(binding.alias_group_id, f"{path}.alias_group_id")
    _optional_id(binding.alias_root_resource_id, f"{path}.alias_root_resource_id")
    _optional_id(binding.view_parent_resource_id, f"{path}.view_parent_resource_id")
    return binding


def _validate_handle(value: object, path: str) -> OpaqueHandleReferenceV1:
    if type(value) is not OpaqueHandleReferenceV1:
        _fail("RM001", path, "must be an exact OpaqueHandleReferenceV1")
    handle = value
    _exact_nonempty_string(handle.adapter_id, f"{path}.adapter_id", "RM002")
    _exact_nonempty_string(handle.namespace, f"{path}.namespace")
    _exact_nonempty_string(handle.token, f"{path}.token")
    return handle


def _validate_evidence(value: object, path: str) -> AdapterEvidenceV1:
    if type(value) is not AdapterEvidenceV1:
        _fail("RM001", path, "must be an exact AdapterEvidenceV1")
    evidence = value
    if type(evidence.kind) is not AdapterEvidenceKindV1:
        _fail("RM001", f"{path}.kind", "must be an exact AdapterEvidenceKindV1 member")
    _exact_nonempty_string(evidence.value, f"{path}.value")
    return evidence


def _validate_empty_snapshot(snapshot: PhysicalBindingSnapshotV1, path: str) -> None:
    absent = (
        "allocation_id", "generation", "adapter_id", "adapter_kind", "storage_mode",
        "visibility", "release_ownership", "handle_reference",
    )
    for name in absent:
        if getattr(snapshot, name) is not None:
            _fail("RM005", f"{path}.{name}", "EMPTY binding must carry no allocation or runtime fact")
    if snapshot.requested_capacity_bytes != 0:
        _fail("RM005", f"{path}.requested_capacity_bytes", "EMPTY binding capacity must be zero")
    if snapshot.requested_alignment != 1 or snapshot.adapter_required_alignment != 1:
        _fail("RM005", path, "EMPTY binding alignments must be one")
    if snapshot.adapter_evidence:
        _fail("RM005", f"{path}.adapter_evidence", "EMPTY binding must carry no adapter evidence")
    binding = snapshot.bindings[0]
    if binding.offset_bytes != 0 or binding.length_bytes != 0:
        _fail("RM005", f"{path}.bindings[0]", "EMPTY binding must be the zero interval")
    if any((binding.alias_group_id, binding.alias_root_resource_id, binding.view_parent_resource_id)):
        _fail("RM005", f"{path}.bindings[0]", "EMPTY binding cannot carry alias ancestry")


def _validate_adapter_claims(snapshot: PhysicalBindingSnapshotV1, path: str) -> None:
    triple = (snapshot.adapter_kind, snapshot.storage_mode, snapshot.visibility)
    allowed = {
        (AdapterKindV1.RECORDING_BYTES, StorageModeV1.HOST, VisibilityV1.CPU),
        (AdapterKindV1.RECORDING_BYTES, StorageModeV1.HOST, VisibilityV1.CPU_GPU),
        (AdapterKindV1.RECORDING_BYTES, StorageModeV1.GPU_PRIVATE, VisibilityV1.GPU),
        (AdapterKindV1.RECORDING_BYTES, StorageModeV1.ADAPTER_OPAQUE, VisibilityV1.GPU),
        (AdapterKindV1.RECORDING_BYTES, StorageModeV1.SHARED, VisibilityV1.CPU_GPU),
        (AdapterKindV1.SDL3_GPU, StorageModeV1.ADAPTER_OPAQUE, VisibilityV1.GPU),
        (AdapterKindV1.METAL, StorageModeV1.GPU_PRIVATE, VisibilityV1.GPU),
        (AdapterKindV1.METAL, StorageModeV1.SHARED, VisibilityV1.CPU_GPU),
    }
    if triple not in allowed:
        _fail("RM005", path, "adapter, storage mode, and visibility claims are incompatible")

    evidence_by_kind = {item.kind: item.value for item in snapshot.adapter_evidence}
    if (
        snapshot.adapter_kind is AdapterKindV1.RECORDING_BYTES
        and AdapterEvidenceKindV1.NATIVE_STORAGE_MODE in evidence_by_kind
    ):
        _fail("RM006", f"{path}.adapter_evidence", "recording bytes cannot claim native storage evidence")
    handle_nonauthority = evidence_by_kind.get(
        AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE
    )
    if handle_nonauthority is not None and handle_nonauthority != "TRUE":
        _fail("RM006", f"{path}.adapter_evidence", "handle nonauthority evidence value must be exact TRUE")
    if snapshot.adapter_kind is AdapterKindV1.METAL and snapshot.storage_mode is StorageModeV1.SHARED:
        if evidence_by_kind.get(AdapterEvidenceKindV1.NATIVE_STORAGE_MODE) != "SHARED":
            _fail("RM006", f"{path}.adapter_evidence", "Metal SHARED requires observed native SHARED evidence")


def validate_physical_binding_snapshots_v1(
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...],
    snapshots: tuple[PhysicalBindingSnapshotV1, ...],
) -> tuple[PhysicalBindingSnapshotV1, ...]:
    """Validate immutable recording facts against exact logical descriptors."""

    if type(logical_descriptors) is not tuple:
        _fail("RM001", "logical_descriptors", "must be an exact tuple")
    if type(snapshots) is not tuple:
        _fail("RM001", "snapshots", "must be an exact tuple")

    logical_by_id: dict[str, LogicalResourceDescriptorV1] = {}
    for index, descriptor in enumerate(logical_descriptors):
        if type(descriptor) is not LogicalResourceDescriptorV1:
            _fail("RM001", f"logical_descriptors[{index}]", "must be an exact LogicalResourceDescriptorV1")
        _validate_descriptor(descriptor)
        if descriptor.resource_id in logical_by_id:
            _fail("RM002", f"logical_descriptors[{index}].resource_id", "duplicate logical resource id")
        logical_by_id[descriptor.resource_id] = descriptor

    binding_counts = {resource_id: 0 for resource_id in logical_by_id}
    # (snapshot index, binding index, snapshot, binding, descriptor, allocation key,
    # handle identity, explicit handle-nonauthority evidence)
    entries: list[tuple[
        int, int, PhysicalBindingSnapshotV1, BindingV1,
        LogicalResourceDescriptorV1, tuple[str, int], tuple[str, str, str], bool,
    ]] = []

    for snapshot_index, value in enumerate(snapshots):
        path = f"snapshots[{snapshot_index}]"
        if type(value) is not PhysicalBindingSnapshotV1:
            _fail("RM001", path, "must be an exact PhysicalBindingSnapshotV1")
        snapshot = value
        _u64(snapshot.requested_capacity_bytes, f"{path}.requested_capacity_bytes")
        requested_alignment = _alignment(snapshot.requested_alignment, f"{path}.requested_alignment")
        adapter_alignment = _alignment(snapshot.adapter_required_alignment, f"{path}.adapter_required_alignment")
        if type(snapshot.adapter_evidence) is not tuple:
            _fail("RM001", f"{path}.adapter_evidence", "must be an exact tuple")
        if type(snapshot.bindings) is not tuple:
            _fail("RM001", f"{path}.bindings", "must be an exact tuple")
        if not snapshot.bindings:
            _fail("RM002", f"{path}.bindings", "snapshot must contain at least one binding")

        evidence_kinds: set[AdapterEvidenceKindV1] = set()
        for evidence_index, evidence_value in enumerate(snapshot.adapter_evidence):
            evidence = _validate_evidence(evidence_value, f"{path}.adapter_evidence[{evidence_index}]")
            if evidence.kind in evidence_kinds:
                _fail("RM006", f"{path}.adapter_evidence", "duplicate evidence kind")
            evidence_kinds.add(evidence.kind)

        validated_bindings = tuple(
            _validate_binding(binding, f"{path}.bindings[{binding_index}]")
            for binding_index, binding in enumerate(snapshot.bindings)
        )
        descriptors: list[LogicalResourceDescriptorV1] = []
        for binding_index, binding in enumerate(validated_bindings):
            descriptor = logical_by_id.get(binding.resource_id)
            if descriptor is None:
                _fail("RM002", f"{path}.bindings[{binding_index}].resource_id", "unknown logical resource id")
            binding_counts[binding.resource_id] += 1
            if binding_counts[binding.resource_id] > 1:
                _fail("RM007", f"{path}.bindings[{binding_index}].resource_id", "resource cannot have multiple parents or bindings")
            descriptors.append(descriptor)

        if any(descriptor.logical_byte_length == 0 for descriptor in descriptors):
            if len(descriptors) != 1 or descriptors[0].logical_byte_length != 0:
                _fail("RM007", f"{path}.bindings", "EMPTY resources cannot participate in alias allocations")
            _validate_empty_snapshot(snapshot, path)
            continue

        allocation_id = _exact_nonempty_string(snapshot.allocation_id, f"{path}.allocation_id", "RM002")
        generation = _u64(snapshot.generation, f"{path}.generation", positive=True)
        _exact_nonempty_string(snapshot.adapter_id, f"{path}.adapter_id", "RM002")
        if type(snapshot.adapter_kind) is not AdapterKindV1:
            _fail("RM001", f"{path}.adapter_kind", "must be an exact AdapterKindV1 member")
        if type(snapshot.storage_mode) is not StorageModeV1:
            _fail("RM001", f"{path}.storage_mode", "must be an exact StorageModeV1 member")
        if type(snapshot.visibility) is not VisibilityV1:
            _fail("RM001", f"{path}.visibility", "must be an exact VisibilityV1 member")
        if type(snapshot.release_ownership) is not ReleaseOwnershipV1:
            _fail("RM001", f"{path}.release_ownership", "must be an exact ReleaseOwnershipV1 member")
        handle = _validate_handle(snapshot.handle_reference, f"{path}.handle_reference")
        if handle.adapter_id != snapshot.adapter_id:
            _fail("RM006", f"{path}.handle_reference.adapter_id", "handle identity must be scoped to snapshot adapter")
        handle_identity = (handle.adapter_id, handle.namespace, handle.token)

        _validate_adapter_claims(snapshot, path)
        handle_nonauthoritative = any(
            evidence.kind is AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE
            and evidence.value == "TRUE"
            for evidence in snapshot.adapter_evidence
        )
        required_domains = {
            VisibilityV1.CPU: (MemoryDomainV1.HOST,),
            VisibilityV1.GPU: (MemoryDomainV1.GPU,),
            VisibilityV1.CPU_GPU: (MemoryDomainV1.HOST, MemoryDomainV1.GPU),
        }[snapshot.visibility]
        for binding_index, (binding, descriptor) in enumerate(zip(validated_bindings, descriptors)):
            binding_path = f"{path}.bindings[{binding_index}]"
            if any(domain not in descriptor.permitted_domains for domain in required_domains):
                _fail("RM005", f"{path}.visibility", "visibility is not permitted by logical domains")
            if binding.length_bytes != descriptor.logical_byte_length:
                _fail("RM003", f"{binding_path}.length_bytes", "must equal logical byte length")
            _, end = _checked_interval(binding.offset_bytes, binding.length_bytes, binding_path)
            if end > snapshot.requested_capacity_bytes:
                _fail("RM003", binding_path, "binding end exceeds requested capacity")
            effective_alignment = max(
                descriptor.dtype.byte_width, requested_alignment, adapter_alignment
            )
            if binding.offset_bytes % effective_alignment:
                _fail("RM003", f"{binding_path}.offset_bytes", "offset violates effective alignment")
            entries.append((
                snapshot_index, binding_index, snapshot, binding, descriptor,
                (allocation_id, generation), handle_identity, handle_nonauthoritative,
            ))

    for resource_id, count in binding_counts.items():
        if count != 1:
            _fail("RM002", f"logical_descriptors[{resource_id!r}]", "logical resource must have exactly one binding")

    # Allocation id + generation is authoritative. Handle equality is merely an
    # observation, and contradictions require explicit evidence on every observation.
    by_allocation: dict[tuple[str, int], list[tuple[object, ...]]] = {}
    by_handle: dict[tuple[str, str, str], list[tuple[object, ...]]] = {}
    for entry in entries:
        by_allocation.setdefault(entry[5], []).append(entry)
        by_handle.setdefault(entry[6], []).append(entry)
    for allocation_entries in by_allocation.values():
        if len({entry[6] for entry in allocation_entries}) > 1 and not all(entry[7] for entry in allocation_entries):
            _fail("RM006", "snapshots.handle_reference", "different handles observed for one authoritative allocation generation")
    for handle_entries in by_handle.values():
        if len({entry[5] for entry in handle_entries}) > 1 and not all(entry[7] for entry in handle_entries):
            _fail("RM006", "snapshots.handle_reference", "equal handle observed for different authoritative allocations")

    entry_by_resource = {entry[3].resource_id: entry for entry in entries}
    allocation_ids: dict[str, set[int]] = {}
    for entry in entries:
        allocation_ids.setdefault(entry[5][0], set()).add(entry[5][1])

    # Validate exact root/view shape and immediate containment before overlap.
    for entry in entries:
        binding = entry[3]
        group = binding.alias_group_id
        root_id = binding.alias_root_resource_id
        parent_id = binding.view_parent_resource_id
        if group is None and root_id is None and parent_id is None:
            continue
        if group is None or root_id is None:
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "alias metadata must declare both group and root")
        if parent_id is None:
            if root_id != binding.resource_id:
                _fail("RM007", f"bindings[{binding.resource_id!r}]", "alias root must identify itself and have no parent")
            continue
        if parent_id == binding.resource_id or root_id == binding.resource_id:
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry cannot be self-referential")
        parent_entry = entry_by_resource.get(parent_id)
        root_entry = entry_by_resource.get(root_id)
        if parent_entry is None or root_entry is None:
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view parent and root must exist")
        if parent_entry[5] != entry[5] or root_entry[5] != entry[5]:
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry must share allocation id and generation")
        parent = parent_entry[3]
        root = root_entry[3]
        if (
            parent.alias_group_id != group
            or parent.alias_root_resource_id != root_id
            or root.alias_group_id != group
            or root.alias_root_resource_id != root_id
            or root.view_parent_resource_id is not None
        ):
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry group or root is inconsistent")
        child_end = binding.offset_bytes + binding.length_bytes
        parent_end = parent.offset_bytes + parent.length_bytes
        root_end = root.offset_bytes + root.length_bytes
        if not (
            parent.offset_bytes <= binding.offset_bytes <= child_end <= parent_end
            and root.offset_bytes <= binding.offset_bytes <= child_end <= root_end
        ):
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view interval must be contained in parent and root")

        seen = {binding.resource_id}
        cursor = binding
        while cursor.view_parent_resource_id is not None:
            next_id = cursor.view_parent_resource_id
            if next_id in seen:
                _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry cycle is not allowed")
            seen.add(next_id)
            cursor_entry = entry_by_resource.get(next_id)
            if cursor_entry is None:
                _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry must end at its root")
            cursor = cursor_entry[3]
        if cursor.resource_id != root_id:
            _fail("RM007", f"bindings[{binding.resource_id!r}]", "view ancestry must end at declared root")

    for allocation_key, allocation_entries in by_allocation.items():
        plain = [entry for entry in allocation_entries if entry[3].alias_group_id is None]
        if len(allocation_entries) > 1 and plain:
            for left_index, left in enumerate(allocation_entries):
                for right in allocation_entries[left_index + 1:]:
                    if intervals_overlap_v1(
                        left[3].offset_bytes, left[3].length_bytes,
                        right[3].offset_bytes, right[3].length_bytes,
                    ):
                        _fail("RM007", "bindings", "overlap requires explicit alias ancestry")
            _fail("RM002", "snapshots.allocation_id", "shared allocation requires explicit alias ancestry")
        roots = [
            entry for entry in allocation_entries
            if entry[3].alias_group_id is not None and entry[3].view_parent_resource_id is None
        ]
        if len(allocation_entries) > 1 and len(roots) != 1:
            _fail("RM007", f"allocation[{allocation_key!r}]", "alias allocation must have exactly one root")
        for left_index, left in enumerate(allocation_entries):
            for right in allocation_entries[left_index + 1:]:
                if not intervals_overlap_v1(
                    left[3].offset_bytes, left[3].length_bytes,
                    right[3].offset_bytes, right[3].length_bytes,
                ):
                    continue
                if (
                    left[3].alias_group_id is None
                    or left[3].alias_group_id != right[3].alias_group_id
                    or left[3].alias_root_resource_id != right[3].alias_root_resource_id
                ):
                    _fail("RM007", "bindings", "overlap requires one explicit alias group and root ancestry")

    for allocation_id, generations in allocation_ids.items():
        if len(generations) > 1:
            _fail("RM002", f"allocation[{allocation_id!r}]", "one binding set cannot mix allocation generations")
    return snapshots


def deterministic_alias_sets_v1(
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...],
    snapshots: tuple[PhysicalBindingSnapshotV1, ...],
) -> tuple[tuple[str, ...], ...]:
    """Return canonical resource-id sets for declared alias trees."""

    exact = validate_physical_binding_snapshots_v1(logical_descriptors, snapshots)
    groups: dict[tuple[str, int, str, str], set[str]] = {}
    for snapshot in exact:
        if snapshot.allocation_id is None or snapshot.generation is None:
            continue
        for binding in snapshot.bindings:
            if binding.alias_group_id is None or binding.alias_root_resource_id is None:
                continue
            key = (
                snapshot.allocation_id, snapshot.generation,
                binding.alias_group_id, binding.alias_root_resource_id,
            )
            groups.setdefault(key, set()).add(binding.resource_id)
    return tuple(sorted(tuple(sorted(resource_ids)) for resource_ids in groups.values()))


def dump_physical_binding_snapshots_v1(
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...],
    snapshots: tuple[PhysicalBindingSnapshotV1, ...],
) -> str:
    """Return deterministic canonical JSON containing recorded facts only."""

    exact = validate_physical_binding_snapshots_v1(logical_descriptors, snapshots)
    payload = {
        "schema": SCHEMA_PHYSICAL_BINDINGS_V1,
        "snapshots": [
            {
                "allocation_id": snapshot.allocation_id,
                "generation": snapshot.generation,
                "adapter_id": snapshot.adapter_id,
                "adapter_kind": None if snapshot.adapter_kind is None else snapshot.adapter_kind.value,
                "requested_capacity_bytes": snapshot.requested_capacity_bytes,
                "storage_mode": None if snapshot.storage_mode is None else snapshot.storage_mode.value,
                "visibility": None if snapshot.visibility is None else snapshot.visibility.value,
                "release_ownership": None if snapshot.release_ownership is None else snapshot.release_ownership.value,
                "requested_alignment": snapshot.requested_alignment,
                "adapter_required_alignment": snapshot.adapter_required_alignment,
                "handle_reference": None if snapshot.handle_reference is None else {
                    "adapter_id": snapshot.handle_reference.adapter_id,
                    "namespace": snapshot.handle_reference.namespace,
                    "token": snapshot.handle_reference.token,
                },
                "adapter_evidence": [
                    {"kind": evidence.kind.value, "value": evidence.value}
                    for evidence in snapshot.adapter_evidence
                ],
                "bindings": [
                    {
                        "resource_id": binding.resource_id,
                        "offset_bytes": binding.offset_bytes,
                        "length_bytes": binding.length_bytes,
                        "alias_group_id": binding.alias_group_id,
                        "alias_root_resource_id": binding.alias_root_resource_id,
                        "view_parent_resource_id": binding.view_parent_resource_id,
                    }
                    for binding in snapshot.bindings
                ],
            }
            for snapshot in exact
        ],
    }
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


__all__ = (
    "AdapterEvidenceKindV1", "AdapterEvidenceV1", "AdapterKindV1", "BindingV1",
    "IntervalRelationV1", "OpaqueHandleReferenceV1", "PhysicalBindingSnapshotV1",
    "ReleaseOwnershipV1", "SCHEMA_PHYSICAL_BINDINGS_V1", "StorageModeV1", "VisibilityV1",
    "deterministic_alias_sets_v1", "dump_physical_binding_snapshots_v1",
    "interval_relation_v1", "intervals_overlap_v1",
    "validate_physical_binding_snapshots_v1",
)
