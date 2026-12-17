"""Private ChannelV1 Slice 1 immutable descriptor and ResourceModel binding join.

This module records no slot state, counters other than the fixed channel epoch,
leases, arena operations, native execution, residency, or concurrency claims.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from enum import Enum
import json
import re

from .resource_model_binding_v1 import (
    AdapterEvidenceV1,
    BindingV1,
    OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1,
    DeclarationOriginV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    ProvenanceReferenceV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
    _validate_descriptor,
)

SCHEMA_CHANNEL_V1 = "relativity.channel/v1"
SCHEMA_CHANNEL_BINDING_SET_V1 = "relativity.channel.binding-set/v1"
CHANNEL_DIAGNOSTIC_CODES_SLICE1_V1 = ("CH001", "CH002")


class ChannelPolicyV1(Enum):
    LATEST_COMPLETED = "LATEST_COMPLETED"


class ChannelPayloadSemanticsV1(Enum):
    FULL_RESOURCE = "FULL_RESOURCE"


@dataclass(frozen=True, slots=True)
class ChannelDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in CHANNEL_DIAGNOSTIC_CODES_SLICE1_V1:
            raise TypeError("diagnostic code must be an exact ChannelV1 Slice 1 code")
        if type(self.path) is not str or not self.path:
            raise TypeError("diagnostic path must be an exact nonempty string")
        if type(self.message) is not str or not self.message:
            raise TypeError("diagnostic message must be an exact nonempty string")


class ChannelValidationErrorV1(ValueError):
    """Immutable carrier for one closed ChannelV1 Slice 1 diagnostic."""

    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ChannelDiagnosticV1) -> None:
        if type(diagnostic) is not ChannelDiagnosticV1:
            raise TypeError("diagnostic must be an exact ChannelDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class ChannelDeclarationOriginV1:
    kind: str
    source_id: str
    line: int
    column: int | None

    def __post_init__(self) -> None:
        _validate_channel_origin(self, "origin", set(), set())


@dataclass(frozen=True, slots=True)
class ChannelProvenanceReferenceV1:
    kind: str
    reference: str

    def __post_init__(self) -> None:
        _validate_channel_provenance(self, "provenance", set(), set())


@dataclass(frozen=True, slots=True)
class ChannelDescriptorV1:
    channel_id: str
    slot_resource_ids: tuple[str, str, str]
    producer_domain: MemoryDomainV1
    consumer_domain: MemoryDomainV1
    buffer_count: int
    policy: ChannelPolicyV1
    payload_semantics: ChannelPayloadSemanticsV1
    origin: ChannelDeclarationOriginV1
    provenance: ChannelProvenanceReferenceV1

    def __post_init__(self) -> None:
        _validate_channel_descriptor(self)


@dataclass(frozen=True, slots=True)
class ChannelBindingSetV1:
    descriptor: ChannelDescriptorV1
    channel_epoch: int
    arena_id: str | None
    adapter_id: str | None
    logical_descriptors: tuple[
        LogicalResourceDescriptorV1,
        LogicalResourceDescriptorV1,
        LogicalResourceDescriptorV1,
    ]
    physical_snapshots: tuple[
        PhysicalBindingSnapshotV1,
        PhysicalBindingSnapshotV1,
        PhysicalBindingSnapshotV1,
    ]

    def __post_init__(self) -> None:
        _validate_channel_binding_set(self)


def _fail(code: str, path: str, message: str) -> None:
    raise ChannelValidationErrorV1(ChannelDiagnosticV1(code, path, message))


def _exact_string(value: object, path: str, code: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not str:
        _fail(code, path, "must be an exact string")
    if not value:
        _fail(code, path, "must be nonempty")
    if "\x00" in value:
        _fail(code, path, "must be NUL-free")


def _enter(value: object, expected: type[object], path: str, code: str,
           seen: set[int], active: set[int]) -> int:
    if type(value) is not expected:
        _fail(code, path, f"must be an exact {expected.__name__}")
    identity = id(value)
    if identity in active:
        _fail(code, path, "record cycle is not allowed")
    if identity in seen:
        _fail(code, path, "record alias is not allowed")
    seen.add(identity)
    active.add(identity)
    return identity


def _validate_channel_origin(value: object, path: str, seen: set[int], active: set[int]) -> None:
    identity = _enter(value, ChannelDeclarationOriginV1, path, "CH001", seen, active)
    origin = value
    _exact_string(origin.kind, f"{path}.kind", "CH001")
    _exact_string(origin.source_id, f"{path}.source_id", "CH001")
    if type(origin.line) is not int or not 1 <= origin.line <= U64_MAX:
        _fail("CH001", f"{path}.line", "must be an exact positive u64 integer")
    if origin.column is not None and (
        type(origin.column) is not int or not 1 <= origin.column <= U64_MAX
    ):
        _fail("CH001", f"{path}.column", "must be None or an exact positive u64 integer")
    active.remove(identity)


def _validate_channel_provenance(value: object, path: str, seen: set[int], active: set[int]) -> None:
    identity = _enter(value, ChannelProvenanceReferenceV1, path, "CH001", seen, active)
    provenance = value
    _exact_string(provenance.kind, f"{path}.kind", "CH001")
    _exact_string(provenance.reference, f"{path}.reference", "CH001")
    active.remove(identity)


def _validate_channel_descriptor(value: object, *, seen: set[int] | None = None,
                                 active: set[int] | None = None) -> ChannelDescriptorV1:
    seen = set() if seen is None else seen
    active = set() if active is None else active
    identity = _enter(value, ChannelDescriptorV1, "descriptor", "CH001", seen, active)
    descriptor = value
    _exact_string(descriptor.channel_id, "channel_id", "CH001")
    if descriptor.channel_id.startswith(("/", "\\")) or re.match(
        r"^[A-Za-z][A-Za-z0-9+.-]*:", descriptor.channel_id
    ):
        _fail("CH001", "channel_id", "must be relative")
    if type(descriptor.slot_resource_ids) is not tuple:
        _fail("CH001", "slot_resource_ids", "must be an exact tuple")
    if len(descriptor.slot_resource_ids) != 3:
        _fail("CH001", "slot_resource_ids", "must contain exactly three canonical slots")
    for index, resource_id in enumerate(descriptor.slot_resource_ids):
        _exact_string(resource_id, f"slot_resource_ids[{index}]", "CH001")
    if len(set(descriptor.slot_resource_ids)) != 3:
        _fail("CH001", "slot_resource_ids", "slot resource ids must be distinct")
    if type(descriptor.producer_domain) is not MemoryDomainV1 or descriptor.producer_domain is not MemoryDomainV1.GPU:
        _fail("CH001", "producer_domain", "must be exact GPU")
    if type(descriptor.consumer_domain) is not MemoryDomainV1 or descriptor.consumer_domain is not MemoryDomainV1.HOST:
        _fail("CH001", "consumer_domain", "must be exact HOST")
    if type(descriptor.buffer_count) is not int or descriptor.buffer_count != 3:
        _fail("CH001", "buffer_count", "must be exact integer three")
    if type(descriptor.policy) is not ChannelPolicyV1 or descriptor.policy is not ChannelPolicyV1.LATEST_COMPLETED:
        _fail("CH001", "policy", "must be exact LATEST_COMPLETED")
    if type(descriptor.payload_semantics) is not ChannelPayloadSemanticsV1 or descriptor.payload_semantics is not ChannelPayloadSemanticsV1.FULL_RESOURCE:
        _fail("CH001", "payload_semantics", "must be exact FULL_RESOURCE")
    _validate_channel_origin(descriptor.origin, "origin", seen, active)
    _validate_channel_provenance(descriptor.provenance, "provenance", seen, active)
    active.remove(identity)
    return descriptor


def _walk_resource_records(value: object, path: str, seen: set[int], active: set[int]) -> None:
    """Check exact ResourceModel record trees for cross-slot aliases before RM validation."""
    schemas: dict[type[object], tuple[tuple[str, type[object] | None, bool], ...]] = {
        LogicalResourceDescriptorV1: (
            ("origin", DeclarationOriginV1, False),
            ("provenance", ProvenanceReferenceV1, False),
        ),
        DeclarationOriginV1: (),
        ProvenanceReferenceV1: (),
        PhysicalBindingSnapshotV1: (
            ("handle_reference", OpaqueHandleReferenceV1, True),
            ("adapter_evidence", AdapterEvidenceV1, False),
            ("bindings", BindingV1, False),
        ),
        OpaqueHandleReferenceV1: (),
        AdapterEvidenceV1: (),
        BindingV1: (),
    }
    expected = type(value)
    if expected not in schemas:
        _fail("CH002", path, "must be an exact ResourceModel record")
    identity = id(value)
    if identity in active:
        _fail("CH002", path, "record cycle is not allowed")
    if identity in seen:
        _fail("CH002", path, "record alias is not allowed")
    seen.add(identity)
    active.add(identity)
    for name, child_type, optional in schemas[expected]:
        try:
            child = getattr(value, name)
        except (AttributeError, TypeError):
            _fail("CH002", f"{path}.{name}", "record field is missing")
        if expected is PhysicalBindingSnapshotV1 and name in {"adapter_evidence", "bindings"}:
            if type(child) is not tuple:
                _fail("CH002", f"{path}.{name}", "must be an exact tuple")
            for index, item in enumerate(child):
                if type(item) is not child_type:
                    _fail("CH002", f"{path}.{name}[{index}]", f"must be an exact {child_type.__name__}")
                _walk_resource_records(item, f"{path}.{name}[{index}]", seen, active)
        elif child is None and optional:
            continue
        else:
            if type(child) is not child_type:
                _fail("CH002", f"{path}.{name}", f"must be an exact {child_type.__name__}")
            _walk_resource_records(child, f"{path}.{name}", seen, active)
    active.remove(identity)


def _validate_channel_binding_set(value: object) -> ChannelBindingSetV1:
    if type(value) is not ChannelBindingSetV1:
        _fail("CH002", "binding_set", "must be an exact ChannelBindingSetV1")
    joined = value
    seen: set[int] = set()
    active: set[int] = set()
    identity = _enter(joined, ChannelBindingSetV1, "binding_set", "CH002", seen, active)
    _validate_channel_descriptor(joined.descriptor, seen=seen, active=active)
    if type(joined.channel_epoch) is not int or not 1 <= joined.channel_epoch <= U64_MAX:
        _fail("CH002", "channel_epoch", "must be an exact positive u64 integer")
    _exact_string(joined.arena_id, "arena_id", "CH002", optional=True)
    _exact_string(joined.adapter_id, "adapter_id", "CH002", optional=True)
    if type(joined.logical_descriptors) is not tuple or len(joined.logical_descriptors) != 3:
        _fail("CH002", "logical_descriptors", "must be an exact tuple of three descriptors")
    if type(joined.physical_snapshots) is not tuple or len(joined.physical_snapshots) != 3:
        _fail("CH002", "physical_snapshots", "must be an exact tuple of three snapshots")
    for index, descriptor in enumerate(joined.logical_descriptors):
        if type(descriptor) is not LogicalResourceDescriptorV1:
            _fail("CH002", f"logical_descriptors[{index}]", "must be an exact LogicalResourceDescriptorV1")
        _walk_resource_records(descriptor, f"logical_descriptors[{index}]", seen, active)
    for index, snapshot in enumerate(joined.physical_snapshots):
        if type(snapshot) is not PhysicalBindingSnapshotV1:
            _fail("CH002", f"physical_snapshots[{index}]", "must be an exact PhysicalBindingSnapshotV1")
        _walk_resource_records(snapshot, f"physical_snapshots[{index}]", seen, active)

    expected_ids = joined.descriptor.slot_resource_ids
    for index, descriptor in enumerate(joined.logical_descriptors):
        try:
            _validate_descriptor(descriptor)
        except (ResourceModelValidationErrorV1, AttributeError, TypeError):
            _fail("CH002", f"logical_descriptors[{index}]", "must satisfy the exact ResourceModel descriptor contract")
        if descriptor.resource_id != expected_ids[index]:
            _fail("CH002", f"logical_descriptors[{index}].resource_id", "must match canonical slot order")
        if descriptor.access_capability is not AccessCapabilityV1.READ_WRITE:
            _fail("CH002", f"logical_descriptors[{index}].access_capability", "must permit producer write and consumer read")
        if MemoryDomainV1.GPU not in descriptor.permitted_domains or MemoryDomainV1.HOST not in descriptor.permitted_domains:
            _fail("CH002", f"logical_descriptors[{index}].permitted_domains", "must permit exact GPU producer and HOST consumer domains")
    requirement = joined.logical_descriptors[0]
    required_fields = (
        "dtype", "shape", "layout", "access_capability", "permitted_domains", "lifetime"
    )
    for index, descriptor in enumerate(joined.logical_descriptors[1:], 1):
        for name in required_fields:
            if getattr(descriptor, name) != getattr(requirement, name):
                _fail("CH002", f"logical_descriptors[{index}].{name}", "slot logical requirements must be identical")

    try:
        validate_physical_binding_snapshots_v1(joined.logical_descriptors, joined.physical_snapshots)
    except (ResourceModelValidationErrorV1, AttributeError, TypeError):
        _fail("CH002", "physical_snapshots", "must satisfy the exact ResourceModel binding contract")

    for index, snapshot in enumerate(joined.physical_snapshots):
        if len(snapshot.bindings) != 1:
            _fail("CH002", f"physical_snapshots[{index}].bindings", "must contain exactly one full-resource binding")
        binding = snapshot.bindings[0]
        if binding.resource_id != expected_ids[index]:
            _fail("CH002", f"physical_snapshots[{index}].bindings[0].resource_id", "must match canonical slot order")
        if any((binding.alias_group_id, binding.alias_root_resource_id, binding.view_parent_resource_id)):
            _fail("CH002", f"physical_snapshots[{index}].bindings[0]", "channel slots cannot declare aliases")

    zero_flags = tuple(descriptor.logical_byte_length == 0 for descriptor in joined.logical_descriptors)
    if len(set(zero_flags)) != 1:
        _fail("CH002", "logical_descriptors", "all slots must be uniformly zero or nonzero")
    zero_size = zero_flags[0]
    if zero_size:
        if joined.arena_id is not None or joined.adapter_id is not None:
            _fail("CH002", "binding_set", "EMPTY slots must carry no arena or adapter identity")
    else:
        if joined.arena_id is None or joined.adapter_id is None:
            _fail("CH002", "binding_set", "nonzero slots require fixed arena and adapter identities")
        capacities = {snapshot.requested_capacity_bytes for snapshot in joined.physical_snapshots}
        lengths = {snapshot.bindings[0].length_bytes for snapshot in joined.physical_snapshots}
        if len(capacities) != 1 or len(lengths) != 1:
            _fail("CH002", "physical_snapshots", "slot capacities and interval lengths must be identical")
        allocation_keys = {(snapshot.allocation_id, snapshot.generation) for snapshot in joined.physical_snapshots}
        if len(allocation_keys) != 3:
            _fail("CH002", "physical_snapshots", "allocation-generation identities must be distinct")
        handles = {
            (snapshot.handle_reference.adapter_id, snapshot.handle_reference.namespace, snapshot.handle_reference.token)
            for snapshot in joined.physical_snapshots
        }
        if len(handles) != 3:
            _fail("CH002", "physical_snapshots", "slot handles must be distinct")
        for index, snapshot in enumerate(joined.physical_snapshots):
            if snapshot.adapter_id != joined.adapter_id:
                _fail("CH002", f"physical_snapshots[{index}].adapter_id", "must match fixed channel adapter identity")
    active.remove(identity)
    return joined


def _origin_payload(origin: ChannelDeclarationOriginV1 | DeclarationOriginV1) -> dict[str, object]:
    return {"kind": origin.kind, "source_id": origin.source_id, "line": origin.line, "column": origin.column}


def _provenance_payload(provenance: ChannelProvenanceReferenceV1 | ProvenanceReferenceV1) -> dict[str, object]:
    return {"kind": provenance.kind, "reference": provenance.reference}


def _descriptor_payload(descriptor: ChannelDescriptorV1) -> dict[str, object]:
    return {
        "schema": SCHEMA_CHANNEL_V1,
        "channel_id": descriptor.channel_id,
        "slot_resource_ids": list(descriptor.slot_resource_ids),
        "producer_domain": descriptor.producer_domain.value,
        "consumer_domain": descriptor.consumer_domain.value,
        "buffer_count": descriptor.buffer_count,
        "policy": descriptor.policy.value,
        "payload_semantics": descriptor.payload_semantics.value,
        "origin": _origin_payload(descriptor.origin),
        "provenance": _provenance_payload(descriptor.provenance),
    }


def _logical_payload(descriptor: LogicalResourceDescriptorV1) -> dict[str, object]:
    return {
        "resource_id": descriptor.resource_id,
        "debug_name": descriptor.debug_name,
        "dtype": descriptor.dtype.value,
        "shape": list(descriptor.shape),
        "layout": descriptor.layout.value,
        "access_capability": descriptor.access_capability.value,
        "permitted_domains": [domain.value for domain in descriptor.permitted_domains],
        "lifetime": descriptor.lifetime.value,
        "origin": _origin_payload(descriptor.origin),
        "provenance": _provenance_payload(descriptor.provenance),
        "element_count": descriptor.element_count,
        "logical_byte_length": descriptor.logical_byte_length,
    }


def _snapshot_payload(snapshot: PhysicalBindingSnapshotV1) -> dict[str, object]:
    return {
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


def _canonical(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def dump_channel_descriptor_v1(value: ChannelDescriptorV1) -> str:
    descriptor = _validate_channel_descriptor(value)
    return _canonical(_descriptor_payload(descriptor))


def dump_channel_binding_set_v1(value: ChannelBindingSetV1) -> str:
    joined = _validate_channel_binding_set(value)
    payload = {
        "schema": SCHEMA_CHANNEL_BINDING_SET_V1,
        "descriptor": _descriptor_payload(joined.descriptor),
        "channel_epoch": joined.channel_epoch,
        "arena_id": joined.arena_id,
        "adapter_id": joined.adapter_id,
        "zero_size": joined.logical_descriptors[0].logical_byte_length == 0,
        "logical_descriptors": [_logical_payload(item) for item in joined.logical_descriptors],
        "physical_snapshots": [_snapshot_payload(item) for item in joined.physical_snapshots],
    }
    return _canonical(payload)


__all__ = (
    "CHANNEL_DIAGNOSTIC_CODES_SLICE1_V1",
    "ChannelBindingSetV1",
    "ChannelDeclarationOriginV1",
    "ChannelDescriptorV1",
    "ChannelDiagnosticV1",
    "ChannelPayloadSemanticsV1",
    "ChannelPolicyV1",
    "ChannelProvenanceReferenceV1",
    "ChannelValidationErrorV1",
    "SCHEMA_CHANNEL_BINDING_SET_V1",
    "SCHEMA_CHANNEL_V1",
    "dump_channel_binding_set_v1",
    "dump_channel_descriptor_v1",
)
