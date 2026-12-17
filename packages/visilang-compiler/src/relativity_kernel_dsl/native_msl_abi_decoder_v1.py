"""Independent NativeMSL-v1 host ABI decoder.

This module deliberately does not import or call the emitter's planner, validator,
packer, layout tables, or dump helpers.  It reconstructs the v1 layout from the
immutable metadata records and rejects every discrepancy before decoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from .native_msl_v1 import (
    NativeMSLResourceBindingV1,
    NativeMSLUniformMemberV1,
    NativeMSLUniformPaddingV1,
    NativeMSLABIPlanV1,
)


@dataclass(frozen=True, slots=True)
class NativeMSLDecodedPaddingV1:
    name: str
    offset: int
    data: bytes


@dataclass(frozen=True, slots=True)
class NativeMSLDecodedUniformsV1:
    values: tuple[object, ...]
    padding: tuple[NativeMSLDecodedPaddingV1, ...]


def decode_native_msl_uniforms_v1(plan: NativeMSLABIPlanV1, payload: bytes) -> NativeMSLDecodedUniformsV1:
    """Validate metadata independently and decode exact little-endian UBO bytes."""
    if type(plan) is not NativeMSLABIPlanV1:
        raise TypeError("plan must be an exact NativeMSL ABI plan")
    if type(payload) is not bytes:
        raise TypeError("payload must be exact immutable bytes")
    if (type(plan.uniform_members) is not tuple or type(plan.uniform_pads) is not tuple or
            type(plan.resources) is not tuple or type(plan.uniform_total_size) is not int or
            type(plan.byte_order) is not str or plan.byte_order != "<"):
        raise TypeError("decoder requires exact immutable little-endian metadata")
    if (any(type(x) is not NativeMSLUniformMemberV1 for x in plan.uniform_members) or
            any(type(x) is not NativeMSLUniformPaddingV1 for x in plan.uniform_pads) or
            any(type(x) is not NativeMSLResourceBindingV1 for x in plan.resources)):
        raise TypeError("decoder metadata contains an inexact record")

    rules = {
        "i32": (4, 4, "int", "i", 1),
        "u32": (4, 4, "uint", "I", 1),
        "f32": (4, 4, "float", "f", 1),
        "vec2": (8, 8, "float2", "2f", 2),
        "vec3": (12, 16, "packed_float3", "3f", 3),
        "vec4": (16, 16, "float4", "4f", 4),
    }
    cursor = 0
    expected_pads = []
    for member in plan.uniform_members:
        if member.type not in rules:
            raise ValueError("decoder found an unsupported logical uniform type")
        size, alignment, physical, _, _ = rules[member.type]
        offset = ((cursor + alignment - 1) // alignment) * alignment
        if offset != cursor:
            expected_pads.append((f"_pad{len(expected_pads)}", cursor, offset - cursor, 1, "uchar"))
        if (member.offset, member.size, member.alignment, member.msl_type) != (offset, size, alignment, physical):
            raise ValueError("decoder reconstructed a different uniform member layout")
        cursor = offset + size
    total = ((cursor + 15) // 16) * 16
    if total != cursor:
        expected_pads.append((f"_pad{len(expected_pads)}", cursor, total - cursor, 1, "uchar"))
    if tuple((x.name, x.offset, x.size, x.alignment, x.msl_type) for x in plan.uniform_pads) != tuple(expected_pads):
        raise ValueError("decoder reconstructed different explicit padding")
    if plan.uniform_total_size != total or total <= 0 or total % 16 or len(payload) != total:
        raise ValueError("decoder payload or total size does not match the reconstructed ABI")

    padding = []
    for pad in plan.uniform_pads:
        data = payload[pad.offset:pad.offset + pad.size]
        if data != bytes(pad.size):
            raise ValueError("uniform padding must be zero")
        padding.append(NativeMSLDecodedPaddingV1(pad.name, pad.offset, data))

    values = []
    for member in plan.uniform_members:
        _, _, _, format_, count = rules[member.type]
        unpacked = struct.unpack_from("<" + format_, payload, member.offset)
        if member.type in {"f32", "vec2", "vec3", "vec4"} and any(not math.isfinite(x) for x in unpacked):
            raise ValueError("decoded floating uniform is not finite")
        values.append(unpacked[0] if count == 1 else tuple(unpacked))
    return NativeMSLDecodedUniformsV1(tuple(values), tuple(padding))


__all__ = (
    "NativeMSLDecodedPaddingV1",
    "NativeMSLDecodedUniformsV1",
    "decode_native_msl_uniforms_v1",
)
