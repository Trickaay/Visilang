"""Independent byte decoder and validator for LayoutIR-v1 Slice 4.

This module deliberately does not import ``layout_transform_v1`` and duplicates
byte slicing, address calculation, and scalar/vector decoding so packer defects
cannot become self-confirming round trips.
"""
from __future__ import annotations

import hashlib
import math
import struct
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


class LayoutDecodeErrorV1(ValueError):
    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _diag(code: str, message: str) -> LayoutIRDiagnosticV1:
    return LayoutIRDiagnosticV1(code, message)


def _requests(layout_ir: LayoutIRModuleV1, plan: PhysicalLayoutPlanV1) -> tuple[object, ...]:
    by_resource = {item.resource_id: item for item in plan.accesses}
    by_buffer = {item.id: item for item in plan.buffers}
    result: list[object] = []
    for bundle in layout_ir.bundles:
        ids = tuple(resource for _, resource in bundle.members)
        if any(item not in by_resource for item in ids):
            raise ValueError("missing bundle access")
        buffer_ids = tuple(by_resource[item].buffer_id for item in ids)
        if any(item not in by_buffer for item in buffer_ids):
            raise ValueError("missing bundle buffer")
        layouts = tuple(by_buffer[item].layout for item in buffer_ids)
        if len(set(buffer_ids)) == 1 and layouts[0] in ("AOS", "MORTON_AOS"):
            layout = layouts[0]
        elif (len(set(buffer_ids)) == len(ids) and len(set(layouts)) == 1 and
              layouts[0] in ("SOA", "MORTON_SOA")):
            layout = layouts[0]
        else:
            raise ValueError("noncanonical bundle mapping")
        result.append(BundleLayoutRequestV1(bundle.id, layout))
    result.extend(StandaloneLayoutRequestV1(item.resource_id, "DENSE")
                  for item in layout_ir.standalone_fields)
    return tuple(result)


def _contract_diagnostics(module: object, layout_ir: object, resolved: object,
                          plan: object, u32_morton_keys: object = None
                          ) -> tuple[LayoutIRDiagnosticV1, ...]:
    diagnostics = validate_layout_ir_v1(layout_ir, module)
    if diagnostics:
        return diagnostics
    if (type(module) is not M.IRModule or type(layout_ir) is not LayoutIRModuleV1 or
            type(resolved) is not ResolvedLayoutDomainsV1 or
            type(plan) is not PhysicalLayoutPlanV1):
        return (_diag("LAY006", "decoder inputs must be exact canonical records"),)
    try:
        diagnostics = validate_physical_layout_v1(
            plan, module, layout_ir, resolved, _requests(layout_ir, plan), u32_morton_keys)
    except Exception:
        return (_diag("LAY006", "decoder could not parse canonical plan mapping"),)
    if diagnostics:
        return diagnostics
    if plan.endian != "little":
        return (_diag("LAY007", "decoder requires canonical little endian"),)
    return ()


def _resource_kinds(module: M.IRModule) -> dict[M.ResourceId, M.TypeKind]:
    return {item.id: item.type.element.kind for item in module.resources
            if item.kind is M.ResourceKind.FIELD and item.type.element is not None}


def _decode(kind: M.TypeKind, payload: bytes) -> object:
    if kind is M.TypeKind.I32:
        if len(payload) != 4: raise ValueError("i32 size")
        return struct.unpack("<i", payload)[0]
    if kind is M.TypeKind.U32:
        if len(payload) != 4: raise ValueError("u32 size")
        return struct.unpack("<I", payload)[0]
    width = {M.TypeKind.F32: 1, M.TypeKind.VEC2: 2,
             M.TypeKind.VEC3: 3, M.TypeKind.VEC4: 4}.get(kind)
    if width is None or len(payload) != width * 4:
        raise ValueError("unsupported payload")
    values = struct.unpack("<" + "f" * width, payload)
    if any(not math.isfinite(item) for item in values):
        raise FloatingPointError("nonfinite payload")
    return values[0] if width == 1 else tuple(values)


def _decode_permutation_metadata_v1(permutation, copied: dict[str, bytes], keys: object):
    """Independently validate the key binding and both on-buffer inverses."""
    n = permutation.extent
    if type(keys) is not tuple or len(keys) != n or any(
            type(item) is not int or item < 0 or item > 2**32 - 1 for item in keys):
        raise ValueError("invalid Morton keys")
    key_bytes = b"".join(struct.pack("<I", item) for item in keys)
    if hashlib.sha256(key_bytes).hexdigest() != permutation.u32_morton_keys_sha256:
        raise ValueError("Morton key hash mismatch")
    raw_l2p = copied.get(permutation.logical_to_physical_buffer_id)
    raw_p2l = copied.get(permutation.physical_to_logical_buffer_id)
    if raw_l2p is None or raw_p2l is None or len(raw_l2p) != 4 * n or len(raw_p2l) != 4 * n:
        raise ValueError("missing permutation metadata")
    l2p = struct.unpack("<" + "I" * n, raw_l2p) if n else ()
    p2l = struct.unpack("<" + "I" * n, raw_p2l) if n else ()
    expected_p2l = tuple(sorted(range(n), key=lambda index: (keys[index], index)))
    expected_l2p_list = [0] * n
    for physical, logical in enumerate(expected_p2l):
        expected_l2p_list[logical] = physical
    expected_l2p = tuple(expected_l2p_list)
    if (tuple(l2p) != permutation.logical_to_physical or
            tuple(p2l) != permutation.physical_to_logical or
            tuple(l2p) != expected_l2p or tuple(p2l) != expected_p2l or
            sorted(l2p) != list(range(n)) or sorted(p2l) != list(range(n)) or
            any(p2l[l2p[logical]] != logical for logical in range(n))):
        raise ValueError("malformed permutation metadata")
    return tuple(l2p), tuple(p2l)


def _validate_and_decode(module: M.IRModule, plan: PhysicalLayoutPlanV1,
                         buffers: object, decode: bool,
                         u32_morton_keys: object = None) -> tuple[tuple[LayoutIRDiagnosticV1, ...],
                                                                 MappingProxyType | None]:
    if type(buffers) is not MappingProxyType:
        return (_diag("LAY001", "physical buffers must be an exact immutable mapping proxy"),), None
    try:
        keys = tuple(buffers.keys())
    except Exception:
        return (_diag("LAY001", "physical buffer mapping failed closed"),), None
    expected = tuple(item.id for item in plan.buffers)
    if (any(type(key) is not str for key in keys) or len(keys) != len(expected) or
            set(keys) != set(expected)):
        return (_diag("LAY006", "physical buffers are missing, extra, or invalid"),), None
    copied: dict[str, bytes] = {}
    for buffer_plan in plan.buffers:
        try:
            payload = buffers[buffer_plan.id]
        except Exception:
            return (_diag("LAY001", "physical buffer lookup failed closed"),), None
        if type(payload) is not bytes:
            return (_diag("LAY001", "physical buffer values must be exact bytes"),), None
        if len(payload) != buffer_plan.capacity_bytes:
            return (_diag("LAY007", "physical buffer capacity is truncated or extended"),), None
        copied[buffer_plan.id] = payload

    # Validate every publicly declared record padding byte independently.
    for buffer_plan in plan.buffers:
        record = buffer_plan.record_layout
        if record is not None:
            payload = copied[buffer_plan.id]
            for record_index in range(buffer_plan.extent):
                base = record_index * record.stride
                if base < 0 or base + record.stride > len(payload):
                    return (_diag("LAY007", "record bounds exceed exact capacity"),), None
                for span in record.padding:
                    start, end = base + span.offset, base + span.offset + span.size
                    if start < base or end > base + record.stride:
                        return (_diag("LAY007", "padding span exceeds record bounds"),), None
                    if any(payload[start:end]):
                        return (_diag("LAY008", "canonical AoS padding must be zero"),), None

    kinds = _resource_kinds(module)
    result: dict[M.ResourceId, tuple[object, ...]] = {}
    for access in plan.accesses:
        source = copied.get(access.buffer_id)
        kind = kinds.get(access.resource_id)
        if source is None or kind is None:
            return (_diag("LAY006", "access has no exact buffer or logical type"),), None
        values: list[object] = [None] * access.logical_extent
        physical_to_logical = None
        if access.permutation is not None:
            try:
                _, physical_to_logical = _decode_permutation_metadata_v1(
                    access.permutation, copied, u32_morton_keys)
            except Exception:
                return (_diag("LAY009", "permutation metadata or key binding is malformed"),), None
        for physical_index in range(access.logical_extent):
            logical_index = (physical_to_logical[physical_index]
                             if physical_to_logical is not None else physical_index)
            # Own address arithmetic: bounds and multiplication are checked before slicing.
            if type(physical_index) is not int or physical_index < 0:
                return (_diag("LAY007", "invalid physical index"),), None
            offset = access.base_offset + physical_index * access.element_stride
            payload_end = offset + access.payload_size
            slot_end = offset + access.slot_size
            record_end = (physical_index + 1) * access.element_stride
            if (offset < 0 or payload_end < offset or slot_end < payload_end or
                    payload_end > len(source) or slot_end > len(source) or
                    (access.element_stride != access.slot_size and slot_end > record_end)):
                return (_diag("LAY007", "member payload or slot exceeds buffer/record bounds"),), None
            if any(source[payload_end:slot_end]):
                return (_diag("LAY008", "canonical member slot padding must be zero"),), None
            try:
                value = _decode(kind, source[offset:payload_end])
            except FloatingPointError:
                return (_diag("LAY005", "decoded f32 payload must be finite"),), None
            except Exception:
                return (_diag("LAY007", "payload size or type is noncanonical"),), None
            if decode:
                values[logical_index] = value
        if decode:
            result[M.ResourceId(access.resource_id.value)] = tuple(values)
    return (), MappingProxyType(result) if decode else None


def validate_packed_layout_v1(module: object, layout_ir: object, resolved: object,
                              plan: object, buffers: object,
                              u32_morton_keys: object = None) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Validate exact capacities, canonical padding, bounds, endian, and values."""
    try:
        diagnostics = _contract_diagnostics(
            module, layout_ir, resolved, plan, u32_morton_keys)
        if diagnostics:
            return diagnostics
        assert type(module) is M.IRModule and type(plan) is PhysicalLayoutPlanV1
        return _validate_and_decode(
            module, plan, buffers, False, u32_morton_keys)[0]
    except Exception:
        return (_diag("LAY999", "independent packed-layout validation failed closed"),)


def decode_layout_v1(module: object, layout_ir: object, resolved: object,
                     plan: object, buffers: object,
                     u32_morton_keys: object = None) -> MappingProxyType:
    """Reconstruct the canonical logical mapping using independent byte logic."""
    try:
        diagnostics = _contract_diagnostics(
            module, layout_ir, resolved, plan, u32_morton_keys)
        if diagnostics:
            raise LayoutDecodeErrorV1(diagnostics)
        assert type(module) is M.IRModule and type(plan) is PhysicalLayoutPlanV1
        diagnostics, result = _validate_and_decode(
            module, plan, buffers, True, u32_morton_keys)
        if diagnostics:
            raise LayoutDecodeErrorV1(diagnostics)
        assert result is not None
        return result
    except LayoutDecodeErrorV1:
        raise
    except Exception:
        raise LayoutDecodeErrorV1((_diag(
            "LAY999", "independent layout decoding failed closed"),)) from None


__all__ = ("LayoutDecodeErrorV1", "decode_layout_v1", "validate_packed_layout_v1")
