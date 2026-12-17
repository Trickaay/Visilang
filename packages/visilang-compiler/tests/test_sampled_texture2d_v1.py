"""Sampled texture2D resource: IR + validation (sampler2D S1).

A sampled texture is declared `sampler name: vec4` and read with the builtin
`sample(name, uv)` -> vec4: a filtered read at a normalized vec2 UV, distinct
from a storage image's integer-indexed load/store. This first brick lowers and
validates such a kernel (and rejects the ill-formed cases); default sampler
state only -- wrap mode and filtering are later bricks, and GLSL codegen and
reference execution come after that.
"""

from __future__ import annotations

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module
from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl._ir_lowering import IRLoweringError
from relativity_kernel_dsl._ir_dump import dump_module


_SHADE = """\
sampler albedo: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = sample(albedo, vec2(f32(i), 0.0))
"""


def _lower(source: str):
    return lower_module(parse(source), source_id="sampler.rfrk")


def _exprs(node):
    """Walk an op/expression tree yielding every node with an id."""
    yield node
    for name in ("coordinate", "index", "value", "operand", "left", "right", "base", "condition", "count"):
        child = getattr(node, name, None)
        if child is not None and hasattr(child, "id"):
            yield from _exprs(child)
    for name in ("values", "arguments", "body", "then_body", "else_body"):
        for child in getattr(node, name, ()) or ():
            if hasattr(child, "id"):
                yield from _exprs(child)


def _find(module, kind):
    out = []
    for entry in module.entries:
        for op in entry.body:
            out.extend(n for n in _exprs(op) if type(n) is kind)
    return out


def test_sampler_kernel_lowers_and_validates() -> None:
    ir = _lower(_SHADE)
    assert ir.capabilities == M.SAMPLER2D_CAPABILITIES
    assert validate_module(ir) == ()
    kinds = {r.display_name: r.kind for r in ir.resources}
    assert kinds["albedo"] is M.ResourceKind.SAMPLED_TEXTURE
    assert kinds["out_values"] is M.ResourceKind.FIELD


def test_sample_node_is_a_filtered_vec4_at_a_vec2_coordinate() -> None:
    ir = _lower(_SHADE)
    samples = _find(ir, M.Sample)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.type == M.VEC4
    assert sample.coordinate.type == M.VEC2
    texture = {r.id: r for r in ir.resources}[sample.resource]
    assert texture.type == M.TEXTURE2D_RGBA32F


def test_sample_reads_the_texture() -> None:
    # The sampling op contributes a READ effect on the texture, so the entry's
    # resource order records the texture as read (never written).
    ir = _lower(_SHADE)
    albedo = next(r.id for r in ir.resources if r.display_name == "albedo")
    effects = {e.resource: e.mode for e in ir.entries[0].effects}
    assert effects[albedo] is M.AccessMode.READ


def test_canonical_dump_is_stable() -> None:
    ir = _lower(_SHADE)
    first = dump_module(ir)
    assert dump_module(_lower(_SHADE)) == first
    assert '"texture2d"' in first and '"sampled_texture"' in first


def test_unknown_sampler_target_is_rejected() -> None:
    # sample()'s first argument must name a declared sampler, not a field.
    with pytest.raises(IRLoweringError, match="not a declared sampler"):
        _lower("""\
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = sample(out_values, vec2(0.0, 0.0))
""")


def test_sample_coordinate_must_be_vec2() -> None:
    # An integer coordinate is a validation error, not a lowering one: the IR is
    # built, but the sample's coordinate type does not match.
    ir = _lower("""\
sampler albedo: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = sample(albedo, i32(i))
""")
    codes = {d.code for d in validate_module(ir)}
    assert "IR096" in codes


def test_sampler_requires_vec4_texels() -> None:
    with pytest.raises(IRLoweringError, match="vec4"):
        _lower("""\
sampler albedo: f32
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = vec4(0.0, 0.0, 0.0, 0.0)
""")


def test_mixing_samplers_and_images_is_rejected() -> None:
    with pytest.raises(IRLoweringError, match="mixing samplers and storage images"):
        _lower("""\
sampler albedo: vec4
image out_field: vec4

kernel shade(n: i32):
    for i in range(n):
        out_field[ivec2(i32(i), i32(i))] = vec4(0.0, 0.0, 0.0, 0.0)
""")


def test_writing_to_a_sampler_is_rejected() -> None:
    # A sampled texture is read-only; an indexed store to it is invalid.
    ir = _lower("""\
sampler albedo: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        albedo[i] = vec4(0.0, 0.0, 0.0, 0.0)
""")
    codes = {d.code for d in validate_module(ir)}
    assert "IR036" in codes


def test_duplicate_sampler_is_rejected() -> None:
    with pytest.raises(IRLoweringError, match="duplicate"):
        _lower("""\
sampler albedo: vec4
sampler albedo: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = vec4(0.0, 0.0, 0.0, 0.0)
""")
