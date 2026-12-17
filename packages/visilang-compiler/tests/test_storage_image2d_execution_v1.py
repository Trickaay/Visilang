"""Reference execution of a 2D storage-image kernel (image2D T4).

The CPU interpreter now runs a `range2` grid kernel as a host oracle: each
invocation executes at its ivec2 coordinate, and an image is a W x H texel grid
addressed as y*W + x. Correctness is checked against an independent
double-precision reference, plus determinism (race-free => order-independent)
and the negatives the proof must still reject.
"""

from __future__ import annotations

import struct

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl.typed_ir_interpreter_v1 import (
    TypedIRInterpreterErrorV1, execute_typed_ir_entry_v1,
)


def _lower(source: str):
    return lower_module(parse(source), source_id="exec.rfrk")


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _pack_image(width: int, height: int, fn) -> bytes:
    out = bytearray()
    for y in range(height):
        for x in range(width):
            out += struct.pack("<4f", *(_f32(c) for c in fn(x, y)))
    return bytes(out)


def _run(ir, width, height, data_by_name):
    names = {r.id: r.display_name for r in ir.resources}
    order = ir.entries[0].resource_order
    resources = tuple((rid, data_by_name[names[rid]]) for rid in order)
    out = execute_typed_ir_entry_v1(ir, ir.entries[0].id, (width, height), resources)
    by_id = {rid: data for rid, data in out.resources}
    return out, {names[rid]: by_id[rid.value] for rid in order}


def _texels(data, width, height):
    return [struct.unpack_from("<4f", data, (y * width + x) * 16)
            for y in range(height) for x in range(width)]


_BLEND = """\
image source_field: vec4
image updated_field: vec4

kernel blend(w: i32, h: i32):
    for xy in range2(w, h):
        updated_field[xy] = source_field[xy] + updated_field[xy]
"""

_WEIGHTED = """\
image source_field: vec4
image updated_field: vec4

kernel mix_field(w: i32, h: i32):
    for xy in range2(w, h):
        updated_field[xy] = source_field[xy] * 0.25 + updated_field[xy] * 0.75
"""


def test_blend_executes_at_each_invocation_coordinate() -> None:
    ir = _lower(_BLEND)
    W, H = 5, 3
    src = _pack_image(W, H, lambda x, y: (x + 0.5, y + 0.25, 1.0, 2.0))
    upd = _pack_image(W, H, lambda x, y: (10.0 * x, 10.0 * y, 3.0, 4.0))
    _, outputs = _run(ir, W, H, {"source_field": src, "updated_field": upd})
    got = _texels(outputs["updated_field"], W, H)
    # Addition of two f32 lanes is a single rounded op on both sides: exact.
    expect = [tuple(_f32(a + b) for a, b in zip(s, u))
              for s, u in zip(_texels(src, W, H), _texels(upd, W, H))]
    assert got == expect


def test_weighted_blend_matches_independent_double_reference() -> None:
    ir = _lower(_WEIGHTED)
    W, H = 4, 4
    src = _pack_image(W, H, lambda x, y: (x + 1.0, y + 1.0, 2.0, 0.5))
    upd = _pack_image(W, H, lambda x, y: (100.0 + x, 100.0 + y, 8.0, 16.0))
    _, outputs = _run(ir, W, H, {"source_field": src, "updated_field": upd})
    got = _texels(outputs["updated_field"], W, H)
    for (s, u), lanes in zip(zip(_texels(src, W, H), _texels(upd, W, H)), got):
        for si, ui, actual in zip(s, u, lanes):
            ref = si * 0.25 + ui * 0.75          # independent, double precision
            assert abs(actual - ref) <= 1e-4 * max(1.0, abs(ref))


def test_grid_tiling_reports_active_and_padded_lanes() -> None:
    ir = _lower(_BLEND)
    W, H = 3, 2
    img = _pack_image(W, H, lambda x, y: (0.0, 0.0, 0.0, 0.0))
    out, _ = _run(ir, W, H, {"source_field": img, "updated_field": img})
    assert out.local_size == (8, 8, 1)
    assert out.groups == (1, 1, 1)
    # Row-major over the 8-wide tile: active = {y*8 + x : x<3, y<2}.
    assert out.active_invocations == (0, 1, 2, 8, 9, 10)
    assert 3 in out.padded_invocations and 63 in out.padded_invocations
    assert len(out.active_invocations) + len(out.padded_invocations) == 64


def test_execution_is_order_independent() -> None:
    ir = _lower(_WEIGHTED)
    W, H = 7, 5  # not a multiple of 8 on either axis
    src = _pack_image(W, H, lambda x, y: (x * 1.0, y * 1.0, 1.0, 1.0))
    upd = _pack_image(W, H, lambda x, y: (x + y * 1.0, 2.0, 3.0, 4.0))
    _, a = _run(ir, W, H, {"source_field": src, "updated_field": upd})
    _, b = _run(ir, W, H, {"source_field": src, "updated_field": upd})
    assert a["updated_field"] == b["updated_field"]


def test_one_dimensional_image_kernel_is_not_race_free_eligible() -> None:
    # A `range` image kernel indexes with an ivec2 Construct (not the invocation
    # symbol), so the race-free proof must refuse to execute it.
    ir = _lower("""\
image im: vec4

kernel k(n: i32):
    for i in range(n):
        im[ivec2(i32(i), i32(i))] = im[ivec2(i32(i), i32(i))]
""")
    with pytest.raises(TypedIRInterpreterErrorV1, match="race-free"):
        execute_typed_ir_entry_v1(ir, ir.entries[0].id, (4,),
                                  tuple((r.id, b"\x00" * 64) for r in ir.resources))


def test_undersized_image_fails_the_bounds_preflight() -> None:
    ir = _lower(_BLEND)
    W, H = 4, 4  # needs 16 texels per image
    small = b"\x00" * (16 * 15)  # only 15 texels
    full = b"\x00" * (16 * 16)
    names = {r.id: r.display_name for r in ir.resources}
    order = ir.entries[0].resource_order
    resources = tuple((rid, small if names[rid] == "source_field" else full) for rid in order)
    with pytest.raises(TypedIRInterpreterErrorV1, match="bounds preflight"):
        execute_typed_ir_entry_v1(ir, ir.entries[0].id, (W, H), resources)


def test_buffer_kernel_still_executes_unchanged() -> None:
    # The 1D buffer path must be untouched by the grid additions.
    ir = _lower("""\
field source_values: f32[]
field output_values: f32[]

kernel scale(n: i32):
    for i in range(n):
        output_values[i] = source_values[i] * 2.0
""")
    n = 6
    src = struct.pack(f"<{n}f", *[float(i) for i in range(n)])
    dst = b"\x00" * (4 * n)
    names = {r.id: r.display_name for r in ir.resources}
    order = ir.entries[0].resource_order
    resources = tuple((rid, src if names[rid] == "source_values" else dst) for rid in order)
    out = execute_typed_ir_entry_v1(ir, ir.entries[0].id, (n,), resources)
    assert out.local_size == (64, 1, 1)
    by_id = {rid: data for rid, data in out.resources}
    oid = [r.id.value for r in ir.resources if r.display_name == "output_values"][0]
    assert struct.unpack(f"<{n}f", by_id[oid]) == tuple(float(i) * 2.0 for i in range(n))
