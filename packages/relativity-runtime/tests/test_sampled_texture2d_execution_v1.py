"""Reference (CPU-oracle) execution of a sampled-texture kernel (sampler2D S-exec).

A sampler kernel is an ordinary 1D POC0 dispatch that reads a sampled texture and
writes a field. The interpreter reads each `sample(tex, uv)` under the *default*
sampler state -- NEAREST filtering with CLAMP_TO_EDGE wrapping -- mapping a
normalized axis coordinate to the texel floor(u * size) pinned to [0, size - 1].
REPEAT wrapping and LINEAR filtering are separate later increments.

The texture's W x H extent is independent of the dispatch count, so it is supplied
through the `texture_dimensions` argument rather than derived from the grid.

Expected texels are computed by an independent in-test reference. All UV values are
exact in binary32 (multiples of 1/4), so `floor(u * size)` is unambiguous and the
reference needs no float-rounding model of its own.
"""

from __future__ import annotations

import math
import struct

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl.typed_ir_interpreter_v1 import (
    TypedIRInterpreterErrorV1, execute_typed_ir_entry_v1,
)


def _rids(module):
    return {r.display_name: r.id for r in module.resources}


def _pack(texels):
    return b"".join(struct.pack("<4f", *t) for t in texels)


def _unpack(blob, n):
    return [struct.unpack_from("<4f", blob, 16 * i) for i in range(n)]


def _nearest_clamp(coordinate, size):
    """Independent reference for the default sampler map."""
    texel = math.floor(coordinate * size)
    return min(max(texel, 0), size - 1)


# A kernel whose UV is a caller-controlled normalized coordinate: out[i] samples at
# (u0 + i*du, v). The host picks u0/du/v as exact binary32 constants per test.
def _grid_sampler(u0, du, v):
    return (
        "sampler albedo: vec4\n"
        "field out_values: vec4[]\n\n"
        "kernel shade(n: i32):\n"
        "    for i in range(n):\n"
        f"        out_values[i] = sample(albedo, vec2({u0} + f32(i) * {du}, {v}))\n"
    )


def _run(src, n, width, height, texels):
    module = lower_module(parse(src), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], _pack(texels)), (rid["out_values"], bytes(16 * n)))
    result = execute_typed_ir_entry_v1(
        module, "shade", (n,), resources, texture_dimensions={rid["albedo"]: (width, height)})
    out = dict(result.resources)[rid["out_values"].value]
    return result, _unpack(out, n), rid


def test_nearest_identity_along_u() -> None:
    # u = i/4 over a 4x1 texture: floor(u*4) = i, so each lane samples its own texel.
    width, height, n = 4, 1, 4
    texels = [(float(i), i * 10.0, i * 100.0, i * 1000.0) for i in range(width * height)]
    result, got, _ = _run(_grid_sampler("0.0", "0.25", "0.0"), n, width, height, texels)
    assert result.local_size == (64, 1, 1)  # a sampler kernel is a 1D POC0 dispatch
    expect = [texels[_nearest_clamp(i * 0.25, width)] for i in range(n)]
    assert got == expect


def test_clamp_to_edge_both_ends() -> None:
    # u = -1 + i*1.0 for i in 0..3 -> {-1, 0, 1, 2}; left edge clamps to texel 0,
    # and anything >= 1.0 clamps to the last texel.
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width * height)]
    _, got, _ = _run(_grid_sampler("-1.0", "1.0", "0.0"), n, width, height, texels)
    expect = [texels[_nearest_clamp(-1.0 + i * 1.0, width)] for i in range(n)]
    assert got == expect
    assert got[0] == texels[0]        # u = -1 -> edge 0
    assert got[-1] == texels[width - 1]  # u = 2 -> edge W-1


def test_second_axis_selects_the_row() -> None:
    # A 2x3 texture, fixed u = 0.25 (-> x = 0 since floor(0.25*2)=0), v = i/4 over
    # i in 0..2 -> v in {0, .25, .5}; y = floor(v*3) = {0,0,1}. Exercises y*W + x.
    width, height, n = 2, 3, 3
    texels = [(float(k), 0.0, 0.0, 0.0) for k in range(width * height)]
    _, got, _ = _run(_grid_sampler("0.25", "0.0", "f32(i) * 0.25"), n, width, height, texels)
    # The kernel's v is literal per-lane; rebuild it here: v = i*0.25, u = 0.25.
    expect = []
    for i in range(n):
        x = _nearest_clamp(0.25, width)
        y = _nearest_clamp(i * 0.25, height)
        expect.append(texels[y * width + x])
    assert got == expect


def test_texture_is_returned_unmodified() -> None:
    # A sampled texture is read-only; its bytes come back byte-for-byte.
    width, height, n = 4, 1, 4
    texels = [(float(i), 1.0, 2.0, 3.0) for i in range(width * height)]
    tex_bytes = _pack(texels)
    module = lower_module(parse(_grid_sampler("0.0", "0.25", "0.0")), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], tex_bytes), (rid["out_values"], bytes(16 * n)))
    result = execute_typed_ir_entry_v1(
        module, "shade", (n,), resources, texture_dimensions={rid["albedo"]: (width, height)})
    assert dict(result.resources)[rid["albedo"].value] == tex_bytes


def test_missing_texture_dimensions_is_rejected() -> None:
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width * height)]
    module = lower_module(parse(_grid_sampler("0.0", "0.25", "0.0")), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], _pack(texels)), (rid["out_values"], bytes(16 * n)))
    with pytest.raises(TypedIRInterpreterErrorV1, match="texture_dimensions is required"):
        execute_typed_ir_entry_v1(module, "shade", (n,), resources)


def test_extent_mismatch_is_rejected() -> None:
    # Byte length says 4 texels; the supplied extent claims 2x3 = 6.
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width * height)]
    module = lower_module(parse(_grid_sampler("0.0", "0.25", "0.0")), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], _pack(texels)), (rid["out_values"], bytes(16 * n)))
    with pytest.raises(TypedIRInterpreterErrorV1, match="extent"):
        execute_typed_ir_entry_v1(
            module, "shade", (n,), resources, texture_dimensions={rid["albedo"]: (2, 3)})


def test_dimensions_for_a_non_texture_resource_is_rejected() -> None:
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width * height)]
    module = lower_module(parse(_grid_sampler("0.0", "0.25", "0.0")), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], _pack(texels)), (rid["out_values"], bytes(16 * n)))
    with pytest.raises(TypedIRInterpreterErrorV1, match="exactly the sampled textures"):
        execute_typed_ir_entry_v1(
            module, "shade", (n,), resources,
            texture_dimensions={rid["albedo"]: (width, height), rid["out_values"]: (n, 1)})


def test_zero_sized_extent_is_rejected() -> None:
    n = 4
    module = lower_module(parse(_grid_sampler("0.0", "0.25", "0.0")), source_id="shade.rfrk")
    rid = _rids(module)
    resources = ((rid["albedo"], b""), (rid["out_values"], bytes(16 * n)))
    with pytest.raises(TypedIRInterpreterErrorV1, match="positive"):
        execute_typed_ir_entry_v1(
            module, "shade", (n,), resources, texture_dimensions={rid["albedo"]: (0, 1)})
