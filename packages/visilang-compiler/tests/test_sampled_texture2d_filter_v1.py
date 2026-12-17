"""Selectable sampler filter mode (sampler2D filter increment).

A sampler declaration may carry an optional `filter <mode>` clause -- nearest (the
default, also when omitted) or linear. It composes with the `wrap` clause in any
order: `sampler albedo: vec4 wrap repeat filter linear`. Like wrap, the filter is a
local clause name, carried on the ResourceDecl, omitted from the dump when default,
and never changes the GLSL (filter is a sampler-object property). LINEAR is the
4-tap bilinear blend with GL's half-texel convention; each of the four taps is
wrapped by the sampler's wrap mode, so this is where filter and wrap interact.

The bilinear expectations come from an independent in-test reference using the same
defined convention. All UVs are exact binary32 (quarter/half multiples) so the
reference needs no model of the interpreter's own rounding.
"""

from __future__ import annotations

import dataclasses
import math
import struct

import pytest

from relativity_kernel_dsl.parser import parse, ParseError
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_codegen_glsl import DirectSamplerBinding, compile_ir_kernel_direct
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.resource_set_layout_v1 import plan_sampler_table
from relativity_kernel_dsl.typed_ir_interpreter_v1 import execute_typed_ir_entry_v1


def _kernel(clauses: str, uv: str = "vec2(0.5, 0.5)") -> str:
    return (
        f"sampler albedo: vec4{clauses}\n"
        "field out_values: vec4[]\n\n"
        "kernel shade(n: i32):\n"
        "    for i in range(n):\n"
        f"        out_values[i] = sample(albedo, {uv})\n"
    )


def _albedo(module):
    return next(r for r in module.resources if r.display_name == "albedo")


# ---- lowering + clause composition -------------------------------------------

@pytest.mark.parametrize("clause,expected", [
    ("", None),
    (" filter nearest", "nearest"),
    (" filter linear", "linear"),
])
def test_filter_clause_lowers_to_the_resource(clause, expected) -> None:
    assert _albedo(lower_module(parse(_kernel(clause)), source_id="s.rfrk")).sampler_filter == expected


def test_wrap_and_filter_compose_in_either_order() -> None:
    a = _albedo(lower_module(parse(_kernel(" wrap repeat filter linear")), source_id="s.rfrk"))
    b = _albedo(lower_module(parse(_kernel(" filter linear wrap repeat")), source_id="s.rfrk"))
    assert (a.sampler_wrap, a.sampler_filter) == ("repeat", "linear")
    assert (b.sampler_wrap, b.sampler_filter) == ("repeat", "linear")


def test_unsupported_filter_mode_is_rejected_at_parse() -> None:
    with pytest.raises(ParseError, match="filter mode"):
        parse(_kernel(" filter cubic"))


def test_duplicate_filter_clause_is_rejected_at_parse() -> None:
    with pytest.raises(ParseError, match="duplicate"):
        parse(_kernel(" filter linear filter nearest"))


# ---- dump byte-identity -------------------------------------------------------

def test_default_filter_is_omitted_from_the_dump() -> None:
    assert "sampler_filter" not in dump_module(lower_module(parse(_kernel("")), source_id="s.rfrk"))


def test_linear_is_recorded_in_the_dump() -> None:
    dump = dump_module(lower_module(parse(_kernel(" filter linear")), source_id="s.rfrk"))
    assert '"sampler_filter":"linear"' in dump


# ---- oracle: bilinear vs an independent reference ----------------------------

def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _wrap(i, size, wrap):
    return i % size if wrap == "repeat" else min(max(i, 0), size - 1)


def _ref_bilinear(u, v, width, height, wrap, texels):
    cx = _f32(_f32(u * width) - 0.5)
    cy = _f32(_f32(v * height) - 0.5)
    x0, y0 = math.floor(cx), math.floor(cy)
    fx, fy = _f32(cx - x0), _f32(cy - y0)
    xa, xb = _wrap(x0, width, wrap), _wrap(x0 + 1, width, wrap)
    ya, yb = _wrap(y0, height, wrap), _wrap(y0 + 1, height, wrap)

    def tex(x, y):
        return texels[y * width + x]

    def lerp(a, b, t):
        om = _f32(1.0 - t)
        return tuple(_f32(_f32(la * om) + _f32(lb * t)) for la, lb in zip(a, b))

    return lerp(lerp(tex(xa, ya), tex(xb, ya), fx), lerp(tex(xa, yb), tex(xb, yb), fx), fy)


def _run(clauses, uv, width, height, texels):
    module = lower_module(parse(_kernel(clauses, uv)), source_id="s.rfrk")
    rid = {r.display_name: r.id for r in module.resources}
    blob = b"".join(struct.pack("<4f", *t) for t in texels)
    resources = ((rid["albedo"], blob), (rid["out_values"], bytes(16)))
    result = execute_typed_ir_entry_v1(
        module, "shade", (1,), resources, texture_dimensions={rid["albedo"]: (width, height)})
    out = dict(result.resources)[rid["out_values"].value]
    return struct.unpack_from("<4f", out, 0)


_QUAD = [(0.0, 0.0, 0.0, 0.0), (4.0, 0.0, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.0), (8.0, 0.0, 0.0, 0.0)]  # 2x2: (0,0)=0 (1,0)=4 (0,1)=0 (1,1)=8


# The last two are asymmetric (fx != fy on an asymmetric texture), so they
# distinguish a blend that swaps the horizontal and vertical weights -- the
# symmetric u == v cases cannot.
@pytest.mark.parametrize("uv", [
    "vec2(0.5, 0.5)", "vec2(0.25, 0.25)", "vec2(0.75, 0.75)", "vec2(0.5, 0.0)",
    "vec2(0.5, 0.25)", "vec2(0.75, 0.5)",
])
def test_linear_matches_the_independent_reference(uv) -> None:
    u = float(uv.split("(")[1].split(",")[0])
    v = float(uv.split(",")[1].split(")")[0])
    got = _run(" filter linear", uv, 2, 2, _QUAD)
    assert got == _ref_bilinear(u, v, 2, 2, "clamp_to_edge", _QUAD)


def test_linear_centre_is_the_four_texel_average() -> None:
    # (0.5, 0.5) sits at the centre of the 2x2, so the blend is (0+4+0+8)/4 = 3.
    assert _run(" filter linear", "vec2(0.5, 0.5)", 2, 2, _QUAD)[0] == 3.0


def test_linear_and_nearest_disagree_at_a_fractional_coordinate() -> None:
    linear = _run(" filter linear", "vec2(0.5, 0.5)", 2, 2, _QUAD)
    nearest = _run("", "vec2(0.5, 0.5)", 2, 2, _QUAD)
    assert linear != nearest
    assert linear[0] == 3.0 and nearest[0] == 8.0


def test_explicit_nearest_matches_the_default() -> None:
    assert _run(" filter nearest", "vec2(0.3, 0.7)", 2, 2, _QUAD) == _run("", "vec2(0.3, 0.7)", 2, 2, _QUAD)


def test_linear_taps_are_wrapped_by_the_wrap_mode() -> None:
    # A width-2 row, u = 0: cx = -0.5, so the taps are floor(-0.5) = -1 and 0.
    # Under repeat, tap -1 wraps to texel 1, so the blend mixes both texels; under
    # clamp, tap -1 pins to texel 0, so the blend is just texel 0.
    row = [(1.0, 0.0, 0.0, 0.0), (9.0, 0.0, 0.0, 0.0)]
    repeat = _run(" filter linear wrap repeat", "vec2(0.0, 0.0)", 2, 1, row)
    clamp = _run(" filter linear", "vec2(0.0, 0.0)", 2, 1, row)
    assert repeat == _ref_bilinear(0.0, 0.0, 2, 1, "repeat", row)
    assert clamp == _ref_bilinear(0.0, 0.0, 2, 1, "clamp_to_edge", row)
    assert repeat != clamp
    assert repeat[0] == 5.0 and clamp[0] == 1.0


# ---- descriptor state + validation -------------------------------------------

@pytest.mark.parametrize("clauses,state", [
    ("", "nearest_clamp_to_edge_v1"),
    (" filter linear", "linear_clamp_to_edge_v1"),
    (" filter linear wrap repeat", "linear_repeat_v1"),
    (" wrap repeat", "nearest_repeat_v1"),
])
def test_descriptor_state_spans_filter_and_wrap(clauses, state) -> None:
    module = lower_module(parse(_kernel(clauses)), source_id="s.rfrk")
    shader = compile_ir_kernel_direct(module, module.entries[0])
    assert plan_sampler_table(shader).samplers[0].sampler_state == state


def test_direct_sampler_binding_rejects_a_bad_filter() -> None:
    with pytest.raises(ValueError, match="filter"):
        DirectSamplerBinding("albedo", 1, "rgba32f", "vec4", "clamp_to_edge", "cubic")


def test_non_sampler_resource_carrying_a_filter_is_rejected() -> None:
    src = (
        "field out_values: f32[]\n\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        out_values[i] = f32(i)\n"
    )
    module = lower_module(parse(src), source_id="s.rfrk")
    tampered = dataclasses.replace(module.resources[0], sampler_filter="linear")
    module = dataclasses.replace(module, resources=(tampered,))
    assert "IR097" in [d.code for d in validate_module(module)]
