"""Immutable dense, SoA, and AoS physical planning for LayoutIR-v1 Slice 3.

This is a headless ABI description only.  It allocates no bytes, creates no
ResourceModel objects, performs no packing, and contains no Morton ordering.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from urllib.parse import quote

from . import _ir_model as M
from .layout_ir_v1 import (
    LayoutIRDiagnosticV1,
    LayoutIRModuleV1,
    ResolvedLayoutDomainsV1,
    _checked_u64_add_v1,
    _checked_u64_align_up_v1,
    _checked_u64_mul_v1,
    dump_layout_ir_v1,
    validate_layout_ir_v1,
)
from ._ir_dump import dump_module as dump_typed_ir_module

_SCHEMA = "relativity.physical-layout/v1"
_U64_MAX = 2**64 - 1
_ABI = {
    M.TypeKind.I32: (4, 4, 4),
    M.TypeKind.U32: (4, 4, 4),
    M.TypeKind.F32: (4, 4, 4),
    M.TypeKind.VEC2: (8, 8, 8),
    M.TypeKind.VEC3: (12, 16, 16),
    M.TypeKind.VEC4: (16, 16, 16),
}


@dataclass(frozen=True, slots=True)
class BundleLayoutRequestV1:
    bundle_id: str
    layout: str


@dataclass(frozen=True, slots=True)
class StandaloneLayoutRequestV1:
    resource_id: M.ResourceId
    layout: str


@dataclass(frozen=True, slots=True)
class PaddingSpanV1:
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class MemberLayoutV1:
    resource_id: M.ResourceId
    offset: int
    payload_size: int
    slot_size: int
    alignment: int


@dataclass(frozen=True, slots=True)
class RecordLayoutV1:
    members: tuple[MemberLayoutV1, ...]
    padding: tuple[PaddingSpanV1, ...]
    stride: int
    alignment: int


@dataclass(frozen=True, slots=True)
class PhysicalBufferPlanV1:
    id: str
    layout: str
    owner_id: str
    extent: int
    element_stride: int
    alignment: int
    capacity_bytes: int
    empty: bool
    allocation_identity: None
    record_layout: RecordLayoutV1 | None


@dataclass(frozen=True, slots=True)
class PermutationPlanV1:
    schema: str
    bundle_id: str
    extent: int
    u32_morton_keys_sha256: str
    permutation_sha256: str
    logical_to_physical_buffer_id: str
    physical_to_logical_buffer_id: str
    logical_to_physical: tuple[int, ...]
    physical_to_logical: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PhysicalAccessPlanV1:
    resource_id: M.ResourceId
    buffer_id: str
    base_offset: int
    element_stride: int
    payload_size: int
    slot_size: int
    alignment: int
    logical_extent: int
    permutation: PermutationPlanV1 | None


@dataclass(frozen=True, slots=True)
class PhysicalLayoutPlanV1:
    schema: str
    endian: str
    typed_ir_sha256: str
    layout_ir_sha256: str
    resolution_sha256: str
    requests_sha256: str
    buffers: tuple[PhysicalBufferPlanV1, ...]
    accesses: tuple[PhysicalAccessPlanV1, ...]
    canonical_content_order: tuple[M.ResourceId, ...]
    logical_resource_order: tuple[M.ResourceId, ...]


class PhysicalLayoutErrorV1(ValueError):
    """Fail-closed Slice-3 failure; a planner never returns a partial plan."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _diagnostic(code: str, message: str) -> LayoutIRDiagnosticV1:
    return LayoutIRDiagnosticV1(code, message)


def _fail(code: str, message: str) -> None:
    raise PhysicalLayoutErrorV1((_diagnostic(code, message),))


def _id_part(value: str) -> str:
    return quote(value, safe="")


def _requests_plain(requests: tuple[object, ...]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for item in requests:
        if type(item) is BundleLayoutRequestV1:
            result.append({"bundle_id": item.bundle_id, "kind": "bundle", "layout": item.layout})
        elif type(item) is StandaloneLayoutRequestV1:
            result.append({"kind": "standalone", "layout": item.layout,
                           "resource_id": item.resource_id.value})
        else:
            _fail("LAY006", "layout requests must use exact request records")
    return result


def _validate_morton_keys(keys: object, extent: int) -> tuple[int, ...]:
    _checked_capacity(extent, 4)
    if type(keys) is not tuple or len(keys) != extent:
        _fail("LAY009", "u32_morton_keys must be an exact tuple of resolved extent")
    if any(type(item) is not int or item < 0 or item > 2**32 - 1 for item in keys):
        _fail("LAY009", "Morton keys must be exact nonbool u32 values")
    return keys


def _validate_inputs(module: object, layout_ir: object, resolved: object,
                     requests: object, u32_morton_keys: object = None
                     ) -> tuple[BundleLayoutRequestV1 | StandaloneLayoutRequestV1, ...]:
    diagnostics = validate_layout_ir_v1(layout_ir, module)
    if diagnostics:
        raise PhysicalLayoutErrorV1(diagnostics)
    if type(layout_ir) is not LayoutIRModuleV1 or type(module) is not M.IRModule:
        _fail("LAY006", "physical planning requires exact logical inputs")
    if type(resolved) is not ResolvedLayoutDomainsV1:
        _fail("LAY006", "resolved domains must be exact ResolvedLayoutDomainsV1")
    layout_sha = hashlib.sha256(dump_layout_ir_v1(layout_ir, module).encode("ascii")).hexdigest()
    typed_sha = hashlib.sha256(dump_typed_ir_module(module).encode("utf-8")).hexdigest()
    resolution_bytes = json.dumps({
        "domain_ids": list(resolved.domain_ids),
        "entry_id": resolved.entry_id.value,
        "extents": list(resolved.extents),
        "layout_ir_sha256": resolved.layout_ir_sha256,
        "runtime_parameters_sha256": resolved.runtime_parameters_sha256,
        "schema": resolved.schema,
        "typed_ir_sha256": resolved.typed_ir_sha256,
    }, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("ascii") + b"\n"
    expected_resolution_sha = hashlib.sha256(resolution_bytes).hexdigest()
    if (resolved.schema != "relativity.layout-domains/v1" or
            resolved.typed_ir_sha256 != typed_sha or resolved.layout_ir_sha256 != layout_sha or
            resolved.resolution_sha256 != expected_resolution_sha or
            resolved.domain_ids != tuple(item.id for item in layout_ir.domains) or
            len(resolved.extents) != len(layout_ir.domains) or
            any(type(value) is not int or value < 0 or value > _U64_MAX
                for value in resolved.extents)):
        _fail("LAY006", "resolved domains do not map exactly to logical inputs")
    if type(requests) is not tuple:
        _fail("LAY006", "layout requests must be an exact immutable tuple")
    expected_count = len(layout_ir.bundles) + len(layout_ir.standalone_fields)
    if len(requests) != expected_count:
        _fail("LAY006", "layout requests must cover every bundle and standalone exactly once")
    for request, bundle in zip(requests[:len(layout_ir.bundles)], layout_ir.bundles):
        if (type(request) is not BundleLayoutRequestV1 or
                type(request.bundle_id) is not str or request.bundle_id != bundle.id or
                type(request.layout) is not str or request.layout not in (
                    "SOA", "AOS", "MORTON_SOA", "MORTON_AOS")):
            _fail("LAY006", "bundle requests must be exact, ordered, and supported")
    offset = len(layout_ir.bundles)
    for request, standalone in zip(requests[offset:], layout_ir.standalone_fields):
        if (type(request) is not StandaloneLayoutRequestV1 or
                type(request.resource_id) is not M.ResourceId or
                request.resource_id != standalone.resource_id or
                type(request.layout) is not str or request.layout != "DENSE"):
            _fail("LAY006", "standalone requests must be exact, ordered, and DENSE")
    morton_bundles = tuple(
        bundle for bundle, request in
        zip(layout_ir.bundles, requests[:len(layout_ir.bundles)])
        if request.layout in ("MORTON_SOA", "MORTON_AOS")
    )
    if morton_bundles:
        extents = _extent_map(layout_ir, resolved)
        for bundle in morton_bundles:
            _validate_morton_keys(u32_morton_keys, extents[bundle.domain_id])
    elif u32_morton_keys is not None:
        _fail("LAY009", "Morton keys require an explicit Morton bundle")
    return requests


def _stable_permutation_v1(bundle_id: str, keys: tuple[int, ...]) -> PermutationPlanV1:
    physical_to_logical = tuple(sorted(range(len(keys)), key=lambda index: (keys[index], index)))
    inverse = [0] * len(keys)
    for physical, logical in enumerate(physical_to_logical):
        inverse[logical] = physical
    logical_to_physical = tuple(inverse)
    key_bytes = b"".join(item.to_bytes(4, "little") for item in keys)
    permutation_bytes = json.dumps({
        "logical_to_physical": list(logical_to_physical),
        "physical_to_logical": list(physical_to_logical),
    }, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("ascii") + b"\n"
    prefix = f"physical:bundle:{_id_part(bundle_id)}:permutation"
    return PermutationPlanV1(
        "relativity.layout-permutation/v1", bundle_id, len(keys),
        hashlib.sha256(key_bytes).hexdigest(), hashlib.sha256(permutation_bytes).hexdigest(),
        f"{prefix}:logical_to_physical:u32", f"{prefix}:physical_to_logical:u32",
        logical_to_physical, physical_to_logical,
    )


def _reference_permutation_v1(bundle_id: str, keys: tuple[int, ...]) -> PermutationPlanV1:
    """Independent validator reconstruction; do not delegate to the candidate."""
    ordered = tuple(sorted(tuple(range(len(keys))), key=lambda logical: (keys[logical], logical)))
    logical_slots = [0 for _ in keys]
    for slot, logical in enumerate(ordered):
        logical_slots[logical] = slot
    inverse = tuple(logical_slots)
    raw_keys = b"".join(int(key).to_bytes(4, byteorder="little", signed=False) for key in keys)
    canonical = json.dumps(
        {"physical_to_logical": list(ordered), "logical_to_physical": list(inverse)},
        ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"),
    ).encode("ascii") + b"\n"
    prefix = "physical:bundle:" + _id_part(bundle_id) + ":permutation"
    return PermutationPlanV1(
        "relativity.layout-permutation/v1", bundle_id, len(keys),
        hashlib.sha256(raw_keys).hexdigest(), hashlib.sha256(canonical).hexdigest(),
        prefix + ":logical_to_physical:u32", prefix + ":physical_to_logical:u32",
        inverse, ordered,
    )


def _abi(resource: M.ResourceDecl) -> tuple[int, int, int]:
    element = resource.type.element
    if element is None or element.kind not in _ABI:
        _fail("LAY007", "logical field has no supported physical ABI")
    return _ABI[element.kind]


def _extent_map(layout_ir: LayoutIRModuleV1,
                resolved: ResolvedLayoutDomainsV1) -> dict[str, int]:
    return dict(zip(resolved.domain_ids, resolved.extents))


def _canonical_padding(members: tuple[MemberLayoutV1, ...], stride: int) -> tuple[PaddingSpanV1, ...]:
    payloads = sorted((item.offset, item.offset + item.payload_size) for item in members)
    spans: list[PaddingSpanV1] = []
    cursor = 0
    for start, end in payloads:
        if start > cursor:
            spans.append(PaddingSpanV1(cursor, start - cursor))
        cursor = max(cursor, end)
    if stride > cursor:
        spans.append(PaddingSpanV1(cursor, stride - cursor))
    return tuple(spans)


def _derive_expected(module: M.IRModule, layout_ir: LayoutIRModuleV1,
                     resolved: ResolvedLayoutDomainsV1,
                     requests: tuple[BundleLayoutRequestV1 | StandaloneLayoutRequestV1, ...],
                     u32_morton_keys: object = None,
                     permutation_builder=_stable_permutation_v1) -> PhysicalLayoutPlanV1:
    resources = {item.id: item for item in module.resources}
    extents = _extent_map(layout_ir, resolved)
    buffers: list[PhysicalBufferPlanV1] = []
    accesses: list[PhysicalAccessPlanV1] = []

    for bundle, request in zip(layout_ir.bundles, requests[:len(layout_ir.bundles)]):
        assert type(request) is BundleLayoutRequestV1
        extent = extents[bundle.domain_id]
        permutation = None
        if request.layout in ("MORTON_SOA", "MORTON_AOS"):
            keys = _validate_morton_keys(u32_morton_keys, extent)
            permutation = permutation_builder(bundle.id, keys)
            metadata_capacity = _checked_capacity(extent, 4)
            for metadata_id in (permutation.logical_to_physical_buffer_id,
                                permutation.physical_to_logical_buffer_id):
                buffers.append(PhysicalBufferPlanV1(
                    metadata_id, "PERMUTATION_U32", bundle.id, extent, 4, 4,
                    metadata_capacity, extent == 0, None, None))
        if request.layout in ("SOA", "MORTON_SOA"):
            for _, resource_id in bundle.members:
                payload, slot, alignment = _abi(resources[resource_id])
                capacity = _checked_capacity(extent, slot)
                suffix = "morton_soa" if request.layout == "MORTON_SOA" else "soa"
                buffer_id = (f"physical:bundle:{_id_part(bundle.id)}:member:"
                             f"{_id_part(resource_id.value)}:{suffix}")
                buffers.append(PhysicalBufferPlanV1(
                    buffer_id, request.layout, bundle.id, extent, slot, alignment, capacity,
                    extent == 0, None, None))
                accesses.append(PhysicalAccessPlanV1(
                    resource_id, buffer_id, 0, slot, payload, slot, alignment, extent, permutation))
        else:
            members: list[MemberLayoutV1] = []
            cursor = 0
            record_alignment = 1
            for _, resource_id in bundle.members:
                payload, slot, alignment = _abi(resources[resource_id])
                cursor = _checked_align(cursor, alignment)
                members.append(MemberLayoutV1(resource_id, cursor, payload, slot, alignment))
                cursor = _checked_add(cursor, slot)
                record_alignment = max(record_alignment, alignment)
            stride = _checked_align(cursor, record_alignment)
            member_tuple = tuple(members)
            record = RecordLayoutV1(
                member_tuple, _canonical_padding(member_tuple, stride), stride, record_alignment)
            capacity = _checked_capacity(extent, stride)
            suffix = "morton_aos" if request.layout == "MORTON_AOS" else "aos"
            buffer_id = f"physical:bundle:{_id_part(bundle.id)}:{suffix}"
            buffers.append(PhysicalBufferPlanV1(
                buffer_id, request.layout, bundle.id, extent, stride, record_alignment, capacity,
                extent == 0, None, record))
            for member in member_tuple:
                accesses.append(PhysicalAccessPlanV1(
                    member.resource_id, buffer_id, member.offset, stride,
                    member.payload_size, member.slot_size, member.alignment, extent, permutation))

    for standalone, request in zip(
            layout_ir.standalone_fields, requests[len(layout_ir.bundles):]):
        assert type(request) is StandaloneLayoutRequestV1
        extent = extents[standalone.domain_id]
        payload, slot, alignment = _abi(resources[standalone.resource_id])
        capacity = _checked_capacity(extent, slot)
        buffer_id = f"physical:resource:{_id_part(standalone.resource_id.value)}:dense"
        buffers.append(PhysicalBufferPlanV1(
            buffer_id, "DENSE", standalone.resource_id.value, extent, slot, alignment,
            capacity, extent == 0, None, None))
        accesses.append(PhysicalAccessPlanV1(
            standalone.resource_id, buffer_id, 0, slot, payload, slot, alignment, extent, None))

    entry = next((item for item in module.entries if item.id == resolved.entry_id), None)
    if entry is None or len(entry.resource_order) != len(set(entry.resource_order)):
        _fail("LAY006", "logical resource_order is missing or ambiguous")
    selected = {item.resource_id for item in accesses}
    if any(item not in selected for item in entry.resource_order):
        _fail("LAY006", "logical resource_order references an unmapped resource")
    request_plain: object = _requests_plain(requests)
    if any(type(item) is BundleLayoutRequestV1 and item.layout.startswith("MORTON_")
           for item in requests):
        keys = _validate_morton_keys(u32_morton_keys, len(u32_morton_keys))
        request_plain = {
            "requests": request_plain,
            "u32_morton_keys_sha256": hashlib.sha256(
                b"".join(item.to_bytes(4, "little") for item in keys)).hexdigest(),
        }
    request_bytes = json.dumps(request_plain, ensure_ascii=True, allow_nan=False,
                               sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    return PhysicalLayoutPlanV1(
        _SCHEMA, "little", resolved.typed_ir_sha256, resolved.layout_ir_sha256,
        resolved.resolution_sha256, hashlib.sha256(request_bytes).hexdigest(),
        tuple(buffers), tuple(accesses), tuple(item.resource_id for item in accesses),
        tuple(entry.resource_order))


def _checked_capacity(extent: int, stride: int) -> int:
    try:
        return _checked_u64_mul_v1(extent, stride)
    except Exception as exc:
        diagnostics = getattr(exc, "diagnostics", None)
        if diagnostics:
            raise PhysicalLayoutErrorV1(diagnostics) from None
        _fail("LAY005", "capacity multiplication failed closed")


def _checked_align(value: int, alignment: int) -> int:
    try:
        return _checked_u64_align_up_v1(value, alignment)
    except Exception as exc:
        diagnostics = getattr(exc, "diagnostics", None)
        if diagnostics:
            raise PhysicalLayoutErrorV1(diagnostics) from None
        _fail("LAY005", "record alignment failed closed")


def _checked_add(left: int, right: int) -> int:
    try:
        return _checked_u64_add_v1(left, right)
    except Exception as exc:
        diagnostics = getattr(exc, "diagnostics", None)
        if diagnostics:
            raise PhysicalLayoutErrorV1(diagnostics) from None
        _fail("LAY005", "record offset addition failed closed")


def plan_physical_layout_v1(module: object, layout_ir: object, resolved: object,
                            requests: object, u32_morton_keys: object = None) -> PhysicalLayoutPlanV1:
    """Derive the complete immutable physical plan or fail without a partial plan."""
    try:
        checked = _validate_inputs(module, layout_ir, resolved, requests, u32_morton_keys)
        assert type(module) is M.IRModule
        assert type(layout_ir) is LayoutIRModuleV1
        assert type(resolved) is ResolvedLayoutDomainsV1
        return _derive_expected(module, layout_ir, resolved, checked, u32_morton_keys)
    except PhysicalLayoutErrorV1:
        raise
    except Exception:
        _fail("LAY007", "physical layout derivation failed closed")


def _exact_plan_shape(plan: PhysicalLayoutPlanV1) -> bool:
    try:
        if (any(type(value) is not str for value in (
                plan.schema, plan.endian, plan.typed_ir_sha256, plan.layout_ir_sha256,
                plan.resolution_sha256, plan.requests_sha256)) or
                type(plan.buffers) is not tuple or type(plan.accesses) is not tuple or
                type(plan.canonical_content_order) is not tuple or
                type(plan.logical_resource_order) is not tuple or
                any(type(item) is not M.ResourceId for item in plan.canonical_content_order) or
                any(type(item) is not M.ResourceId for item in plan.logical_resource_order)):
            return False
        for buffer in plan.buffers:
            if (type(buffer) is not PhysicalBufferPlanV1 or
                    any(type(value) is not str for value in (buffer.id, buffer.layout, buffer.owner_id)) or
                    any(type(value) is not int for value in (
                        buffer.extent, buffer.element_stride, buffer.alignment, buffer.capacity_bytes)) or
                    type(buffer.empty) is not bool or buffer.allocation_identity is not None):
                return False
            record = buffer.record_layout
            if record is not None:
                if (type(record) is not RecordLayoutV1 or type(record.members) is not tuple or
                        type(record.padding) is not tuple or type(record.stride) is not int or
                        type(record.alignment) is not int):
                    return False
                for member in record.members:
                    if (type(member) is not MemberLayoutV1 or
                            type(member.resource_id) is not M.ResourceId or
                            any(type(value) is not int for value in (
                                member.offset, member.payload_size, member.slot_size, member.alignment))):
                        return False
                for padding in record.padding:
                    if (type(padding) is not PaddingSpanV1 or type(padding.offset) is not int or
                            type(padding.size) is not int):
                        return False
        for access in plan.accesses:
            if (type(access) is not PhysicalAccessPlanV1 or
                    type(access.resource_id) is not M.ResourceId or type(access.buffer_id) is not str or
                    any(type(value) is not int for value in (
                        access.base_offset, access.element_stride, access.payload_size,
                        access.slot_size, access.alignment, access.logical_extent)) or
                    (access.permutation is not None and
                     type(access.permutation) is not PermutationPlanV1)):
                return False
        return True
    except Exception:
        return False


def _sequence_mapping_valid(plan: PhysicalLayoutPlanV1, expected: PhysicalLayoutPlanV1) -> bool:
    try:
        access_order = tuple(item.resource_id for item in plan.accesses)
        expected_access_order = tuple(item.resource_id for item in expected.accesses)
        return (tuple(item.id for item in plan.buffers) == tuple(item.id for item in expected.buffers) and
                access_order == expected_access_order and
                plan.canonical_content_order == access_order == expected.canonical_content_order and
                len({item.id for item in plan.buffers}) == len(plan.buffers) and
                len(set(access_order)) == len(access_order) and
                set(access_order) == set(expected_access_order))
    except Exception:
        return False


def _has_overlap(plan: PhysicalLayoutPlanV1) -> bool:
    try:
        for buffer in plan.buffers:
            record = buffer.record_layout
            if record is None:
                continue
            slots = sorted((item.offset, item.offset + item.slot_size) for item in record.members)
            payloads = sorted((item.offset, item.offset + item.payload_size) for item in record.members)
            if any(right[0] < left[1] for left, right in zip(slots, slots[1:])):
                return True
            if any(right[0] < left[1] for left, right in zip(payloads, payloads[1:])):
                return True
    except Exception:
        return False
    return False


def _valid_permutation_shape(permutation: PermutationPlanV1) -> bool:
    try:
        n = permutation.extent
        hashes = (permutation.u32_morton_keys_sha256, permutation.permutation_sha256)
        if (permutation.schema != "relativity.layout-permutation/v1" or
                type(permutation.bundle_id) is not str or type(n) is not int or n < 0 or
                any(type(item) is not str for item in hashes) or
                any(len(item) != 64 or any(ch not in "0123456789abcdef" for ch in item)
                    for item in hashes) or
                type(permutation.logical_to_physical_buffer_id) is not str or
                type(permutation.physical_to_logical_buffer_id) is not str or
                permutation.logical_to_physical_buffer_id == permutation.physical_to_logical_buffer_id or
                type(permutation.logical_to_physical) is not tuple or
                type(permutation.physical_to_logical) is not tuple):
            return False
        l2p = permutation.logical_to_physical
        p2l = permutation.physical_to_logical
        if (len(l2p) != n or len(p2l) != n or
                any(type(item) is not int for item in l2p + p2l) or
                sorted(l2p) != list(range(n)) or sorted(p2l) != list(range(n))):
            return False
        return all(p2l[l2p[logical]] == logical for logical in range(n))
    except Exception:
        return False


def validate_physical_layout_v1(plan: object, module: object, layout_ir: object,
                                resolved: object, requests: object,
                                u32_morton_keys: object = None) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Independently recompute the canonical plan and compare every stored fact."""
    try:
        checked = _validate_inputs(module, layout_ir, resolved, requests, u32_morton_keys)
        if type(plan) is not PhysicalLayoutPlanV1:
            return (_diagnostic("LAY007", "root must be exact PhysicalLayoutPlanV1"),)
        assert type(module) is M.IRModule
        assert type(layout_ir) is LayoutIRModuleV1
        assert type(resolved) is ResolvedLayoutDomainsV1
        expected = _derive_expected(
            module, layout_ir, resolved, checked, u32_morton_keys,
            _reference_permutation_v1)
        if not _exact_plan_shape(plan):
            return (_diagnostic("LAY007", "physical plan fields must have exact immutable ABI shapes"),)
        if not _sequence_mapping_valid(plan, expected):
            return (_diagnostic("LAY006", "physical buffer/access order or mapping is noncanonical"),)
        if _has_overlap(plan):
            return (_diagnostic("LAY008", "AoS member payload or slot intervals overlap"),)
        permutations = tuple(item.permutation for item in plan.accesses
                             if item.permutation is not None)
        if any(not _valid_permutation_shape(item) for item in permutations):
            return (_diagnostic("LAY009", "permutation arrays must be exact covering mutual inverses"),)
        for bundle in layout_ir.bundles:
            member_ids = {resource_id for _, resource_id in bundle.members}
            member_permutations = tuple(
                item.permutation for item in plan.accesses if item.resource_id in member_ids)
            if member_permutations and any(item is not member_permutations[0]
                                           for item in member_permutations[1:]):
                return (_diagnostic("LAY010", "bundle members must share one permutation plan"),)
        if plan != expected:
            if any(item.permutation is not None for item in plan.accesses):
                return (_diagnostic("LAY009", "Morton permutation or hash binding is malformed"),)
            return (_diagnostic("LAY007", "physical ABI, offsets, stride, capacity, or padding is noncanonical"),)
        return ()
    except PhysicalLayoutErrorV1 as exc:
        return exc.diagnostics
    except Exception:
        return (_diagnostic("LAY007", "physical plan validation failed closed"),)


def address_for_logical_index_v1(access: object, logical_index: object) -> int:
    """Check logical bounds first, then compute the u64 byte base address."""
    if type(access) is not PhysicalAccessPlanV1:
        _fail("LAY007", "access must be exact PhysicalAccessPlanV1")
    if type(logical_index) is not int:
        _fail("LAY007", "logical index must be an exact int")
    if logical_index < 0 or logical_index >= access.logical_extent:
        _fail("LAY007", "logical index is out of bounds")
    try:
        slot = (access.permutation.logical_to_physical[logical_index]
                if access.permutation is not None else logical_index)
        displacement = _checked_u64_mul_v1(slot, access.element_stride)
        return _checked_u64_add_v1(access.base_offset, displacement)
    except Exception as exc:
        diagnostics = getattr(exc, "diagnostics", None)
        if diagnostics:
            raise PhysicalLayoutErrorV1(diagnostics) from None
        _fail("LAY005", "address arithmetic failed closed")


_DUMP_RECORDS = (
    PaddingSpanV1, MemberLayoutV1, RecordLayoutV1, PhysicalBufferPlanV1,
    PermutationPlanV1, PhysicalAccessPlanV1, PhysicalLayoutPlanV1, M.ResourceId,
)


def _plain(value: object) -> object:
    if dataclasses.is_dataclass(value) and type(value) in _DUMP_RECORDS:
        result: dict[str, object] = {"kind": type(value).__name__}
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if type(value) is tuple:
        return [_plain(item) for item in value]
    if type(value) in (str, int, bool, type(None)):
        return value
    raise TypeError(f"noncanonical physical-plan value: {type(value).__name__}")


def dump_physical_layout_v1(plan: object, module: object, layout_ir: object,
                            resolved: object, requests: object,
                            u32_morton_keys: object = None) -> str:
    diagnostics = validate_physical_layout_v1(
        plan, module, layout_ir, resolved, requests, u32_morton_keys)
    if diagnostics:
        first = diagnostics[0]
        raise PhysicalLayoutErrorV1((first,))
    return json.dumps(_plain(plan), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")) + "\n"


__all__ = (
    "BundleLayoutRequestV1", "MemberLayoutV1", "PaddingSpanV1",
    "PhysicalAccessPlanV1", "PhysicalBufferPlanV1", "PhysicalLayoutErrorV1",
    "PhysicalLayoutPlanV1", "PermutationPlanV1", "RecordLayoutV1", "StandaloneLayoutRequestV1",
    "address_for_logical_index_v1", "dump_physical_layout_v1",
    "plan_physical_layout_v1", "validate_physical_layout_v1",
)
