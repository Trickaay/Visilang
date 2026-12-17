"""Deterministic host pack/unpack transforms for LayoutIR-v1 Slice 4.

This module owns the candidate encoder.  The independent decoder lives in
``layout_decode_v1`` and shares no encoding or address helpers with this file.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from types import MappingProxyType

from . import _ir_model as M
from .layout_ir_v1 import (
    LayoutIRDiagnosticV1, LayoutIRModuleV1, ResolvedLayoutDomainsV1,
    validate_layout_ir_v1,
)
from .layout_physical_plan_v1 import (
    BundleLayoutRequestV1, PhysicalLayoutPlanV1, StandaloneLayoutRequestV1,
    validate_physical_layout_v1,
)


@dataclass(frozen=True, slots=True)
class PackOperationFactV1:
    resource_id: M.ResourceId
    logical_index: int
    buffer_id: str
    byte_offset: int
    payload_size: int


@dataclass(frozen=True, slots=True)
class PackEvidenceV1:
    schema: str
    buffer_sha256: tuple[tuple[str, str], ...]
    packed_buffers_sha256: str
    operation_facts: tuple[PackOperationFactV1, ...]


class LayoutTransformErrorV1(ValueError):
    """Fail-closed transform failure; no partial bytes are attached."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _diag(code: str, message: str) -> LayoutIRDiagnosticV1:
    return LayoutIRDiagnosticV1(code, message)


def _fail(code: str, message: str) -> None:
    raise LayoutTransformErrorV1((_diag(code, message),))


def _requests_from_plan(layout_ir: LayoutIRModuleV1, plan: PhysicalLayoutPlanV1) -> tuple[object, ...]:
    buffers = {item.id: item for item in plan.buffers}
    accesses = {item.resource_id: item for item in plan.accesses}
    result: list[object] = []
    for bundle in layout_ir.bundles:
        member_ids = tuple(resource_id for _, resource_id in bundle.members)
        member_buffers = tuple(accesses[item].buffer_id for item in member_ids if item in accesses)
        if len(member_buffers) != len(member_ids):
            _fail("LAY006", "plan does not cover every logical bundle member")
        layouts = tuple(buffers[item].layout for item in member_buffers if item in buffers)
        if len(layouts) != len(member_buffers):
            _fail("LAY006", "plan access references an unknown buffer")
        if len(set(member_buffers)) == 1 and layouts[0] in ("AOS", "MORTON_AOS"):
            layout = layouts[0]
        elif len(set(member_buffers)) == len(member_ids) and all(
                item in ("SOA", "MORTON_SOA") for item in layouts) and len(set(layouts)) == 1:
            layout = layouts[0]
        else:
            _fail("LAY010", "bundle members have independently mismatched layouts")
        result.append(BundleLayoutRequestV1(bundle.id, layout))
    for standalone in layout_ir.standalone_fields:
        result.append(StandaloneLayoutRequestV1(standalone.resource_id, "DENSE"))
    return tuple(result)


def _validate_contract(module: object, layout_ir: object, resolved: object,
                       plan: object, u32_morton_keys: object = None) -> tuple[M.IRModule, LayoutIRModuleV1,
                                                   ResolvedLayoutDomainsV1,
                                                   PhysicalLayoutPlanV1]:
    diagnostics = validate_layout_ir_v1(layout_ir, module)
    if diagnostics:
        raise LayoutTransformErrorV1(diagnostics)
    if (type(module) is not M.IRModule or type(layout_ir) is not LayoutIRModuleV1 or
            type(resolved) is not ResolvedLayoutDomainsV1 or
            type(plan) is not PhysicalLayoutPlanV1):
        _fail("LAY006", "pack inputs must be exact canonical records")
    requests = _requests_from_plan(layout_ir, plan)
    diagnostics = validate_physical_layout_v1(
        plan, module, layout_ir, resolved, requests, u32_morton_keys)
    if diagnostics:
        raise LayoutTransformErrorV1(diagnostics)
    if plan.endian != "little":
        _fail("LAY007", "Slice 4 supports little-endian plans only")
    return module, layout_ir, resolved, plan


def _element_kinds(module: M.IRModule) -> dict[M.ResourceId, M.TypeKind]:
    result: dict[M.ResourceId, M.TypeKind] = {}
    for resource in module.resources:
        if resource.kind is M.ResourceKind.FIELD and resource.type.element is not None:
            result[resource.id] = resource.type.element.kind
    return result


def _encode(kind: M.TypeKind, value: object) -> bytes:
    if kind is M.TypeKind.I32:
        if type(value) is not int:
            _fail("LAY001", "i32 logical values must be exact ints")
        if value < -(2**31) or value > 2**31 - 1:
            _fail("LAY005", "i32 logical value is out of range")
        return struct.pack("<i", value)
    if kind is M.TypeKind.U32:
        if type(value) is not int:
            _fail("LAY001", "u32 logical values must be exact ints")
        if value < 0 or value > 2**32 - 1:
            _fail("LAY005", "u32 logical value is out of range")
        return struct.pack("<I", value)
    width = {M.TypeKind.F32: 1, M.TypeKind.VEC2: 2,
             M.TypeKind.VEC3: 3, M.TypeKind.VEC4: 4}.get(kind)
    if width is None:
        _fail("LAY004", "unsupported logical element type")
    parts = (value,) if width == 1 else value
    if width != 1 and (type(parts) is not tuple or len(parts) != width):
        _fail("LAY004", "vector logical value has the wrong exact shape")
    assert type(parts) is tuple
    for part in parts:
        if type(part) is not float:
            _fail("LAY001", "f32 components must be exact floats")
        if not math.isfinite(part):
            _fail("LAY005", "f32 components must be finite")
        if abs(part) > 3.4028234663852886e38:
            _fail("LAY005", "f32 component is outside binary32 finite range")
    try:
        return struct.pack("<" + "f" * width, *parts)
    except (OverflowError, struct.error):
        _fail("LAY005", "f32 binary32 packing failed")


def _validated_content(content: object, plan: PhysicalLayoutPlanV1,
                       kinds: dict[M.ResourceId, M.TypeKind]) -> dict[M.ResourceId, tuple[object, ...]]:
    if type(content) is not MappingProxyType:
        _fail("LAY001", "logical content must be an exact immutable mapping proxy")
    try:
        keys = tuple(content.keys())
    except Exception:
        _fail("LAY001", "logical content mapping failed closed")
    expected = tuple(item.resource_id for item in plan.accesses)
    if (any(type(key) is not M.ResourceId for key in keys) or len(keys) != len(expected) or
            set(keys) != set(expected)):
        _fail("LAY004", "logical content resources are missing, extra, or invalid")
    values: dict[M.ResourceId, tuple[object, ...]] = {}
    owned_tuples: set[int] = set()
    owned_vectors: set[int] = set()
    for resource_id in expected:
        try:
            sequence = content[resource_id]
        except Exception:
            _fail("LAY001", "logical content lookup failed closed")
        if type(sequence) is not tuple:
            _fail("LAY001", "logical elements must be exact immutable tuples")
        # CPython interns the sole empty tuple; zero-extent resources therefore
        # cannot carry distinct tuple identities.  Nonempty logical ownership is
        # still required to be unaliased.
        if sequence and id(sequence) in owned_tuples:
            _fail("LAY001", "logical resource element tuples must not alias")
        if sequence:
            owned_tuples.add(id(sequence))
        access = next(item for item in plan.accesses if item.resource_id == resource_id)
        if len(sequence) != access.logical_extent:
            _fail("LAY004", "logical element tuple length must equal resolved extent")
        kind = kinds.get(resource_id)
        if kind is None:
            _fail("LAY004", "logical resource has no supported type")
        for value in sequence:
            if kind in (M.TypeKind.VEC2, M.TypeKind.VEC3, M.TypeKind.VEC4):
                if type(value) is tuple:
                    if id(value) in owned_vectors:
                        _fail("LAY001", "logical vector values must not alias")
                    owned_vectors.add(id(value))
            _encode(kind, value)  # complete validation before allocating output buffers
        values[resource_id] = sequence
    return values


def pack_layout_v1(module: object, layout_ir: object, resolved: object, plan: object,
                   content: object, u32_morton_keys: object = None
                   ) -> tuple[MappingProxyType, PackEvidenceV1]:
    """Pack all canonical logical members atomically into exact little-endian bytes."""
    try:
        typed, logical, domains, physical = _validate_contract(
            module, layout_ir, resolved, plan, u32_morton_keys)
        kinds = _element_kinds(typed)
        values = _validated_content(content, physical, kinds)
        output = {item.id: (b"" if item.capacity_bytes == 0 else bytearray(item.capacity_bytes))
                  for item in physical.buffers}
        written_permutations: set[int] = set()
        for access in physical.accesses:
            permutation = access.permutation
            if permutation is None or id(permutation) in written_permutations:
                continue
            written_permutations.add(id(permutation))
            if permutation.extent == 0:
                continue
            output[permutation.logical_to_physical_buffer_id][:] = b"".join(
                struct.pack("<I", item) for item in permutation.logical_to_physical)
            output[permutation.physical_to_logical_buffer_id][:] = b"".join(
                struct.pack("<I", item) for item in permutation.physical_to_logical)
        facts: list[PackOperationFactV1] = []
        for access in physical.accesses:
            for index, value in enumerate(values[access.resource_id]):
                payload = _encode(kinds[access.resource_id], value)
                slot = (access.permutation.logical_to_physical[index]
                        if access.permutation is not None else index)
                offset = access.base_offset + slot * access.element_stride
                end = offset + len(payload)
                target = output.get(access.buffer_id)
                if target is None or len(payload) != access.payload_size or end > len(target):
                    _fail("LAY007", "pack access exceeds canonical buffer bounds")
                target[offset:end] = payload
                facts.append(PackOperationFactV1(
                    M.ResourceId(access.resource_id.value), index, access.buffer_id,
                    offset, access.payload_size))
        frozen_dict = {item.id: bytes(output[item.id]) for item in physical.buffers}
        hashes = tuple((item.id, hashlib.sha256(frozen_dict[item.id]).hexdigest())
                       for item in physical.buffers)
        aggregate = hashlib.sha256()
        for buffer_id, digest in hashes:
            encoded_id = buffer_id.encode("utf-8")
            aggregate.update(struct.pack("<Q", len(encoded_id)))
            aggregate.update(encoded_id)
            aggregate.update(bytes.fromhex(digest))
        evidence = PackEvidenceV1(
            "relativity.layout-pack-evidence/v1", hashes, aggregate.hexdigest(), tuple(facts))
        return MappingProxyType(frozen_dict), evidence
    except LayoutTransformErrorV1:
        raise
    except Exception:
        _fail("LAY999", "layout packing failed closed")


def unpack_layout_v1(module: object, layout_ir: object, resolved: object, plan: object,
                     buffers: object, u32_morton_keys: object = None) -> MappingProxyType:
    """Candidate unpack entry point, delegated to the separately implemented decoder."""
    from .layout_decode_v1 import decode_layout_v1
    return decode_layout_v1(module, layout_ir, resolved, plan, buffers, u32_morton_keys)


__all__ = (
    "LayoutTransformErrorV1", "PackEvidenceV1", "PackOperationFactV1",
    "pack_layout_v1", "unpack_layout_v1",
)
