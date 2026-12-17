"""GLSL codegen for sampled textures (sampler2D S2).

A sampler kernel reads a sampled texture and writes a buffer, so it shares the
std430 buffer emission path. The texture is emitted as a combined `sampler2D`
in its own binding table, numbered after the std430 buffers; a `sample(...)`
lowers to GLSL `texture(name, uv)`. Buffer-only kernels keep byte-identical
output (the sampler emission is gated on sampler presence).
"""

from __future__ import annotations

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectSamplerBinding, compile_ir_kernel_direct,
)


def _shader(source: str):
    ir = lower_module(parse(source), source_id="sampler.rfrk")
    return compile_ir_kernel_direct(ir, ir.entries[0])


_SHADE = """\
sampler albedo: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = sample(albedo, vec2(f32(i), 0.0))
"""

_TWO = """\
sampler albedo: vec4
sampler mask: vec4
field out_values: vec4[]

kernel shade(n: i32):
    for i in range(n):
        out_values[i] = sample(albedo, vec2(f32(i), 0.0)) + sample(mask, vec2(0.0, f32(i)))
"""

_BUFFER_ONLY = """\
field source_values: f32[]
field output_values: f32[]

kernel scale(n: i32):
    for i in range(n):
        output_values[i] = source_values[i] * 2.0
"""


def test_sampler_is_emitted_as_a_combined_sampler2d() -> None:
    glsl = _shader(_SHADE).glsl_source
    assert "uniform sampler2D albedo;" in glsl
    # The sample lowers to a filtered texture() read at the vec2 UV.
    assert "texture(albedo, vec2(float(i), 0.0))" in glsl


def test_binding_layout_buffers_then_sampler_then_ubo() -> None:
    shader = _shader(_SHADE)
    glsl = shader.glsl_source
    # The output buffer takes binding 0, the sampler follows at 1, the UBO at 2.
    assert "layout(std430, binding = 0) buffer Out_values" in glsl
    assert "layout(binding = 1) uniform sampler2D albedo;" in glsl
    assert "layout(binding = 2) uniform UBO {" in glsl
    assert shader.sampler_bindings == (
        DirectSamplerBinding("albedo", 1, "rgba32f", "vec4"),)
    # The buffer binding table is untouched: the field stays at flat 0.
    assert tuple(b.binding for b in shader.bindings) == (0,)


def test_two_samplers_continue_the_flat_numbering() -> None:
    shader = _shader(_TWO)
    glsl = shader.glsl_source
    # Field at 0, two samplers at 1 and 2, UBO at 3.
    assert "layout(binding = 1) uniform sampler2D albedo;" in glsl
    assert "layout(binding = 2) uniform sampler2D mask;" in glsl
    assert "layout(binding = 3) uniform UBO {" in glsl
    assert tuple(b.binding for b in shader.sampler_bindings) == (1, 2)
    assert glsl.count("texture(") == 2


def test_buffer_only_kernel_has_no_sampler_emission() -> None:
    shader = _shader(_BUFFER_ONLY)
    assert shader.sampler_bindings == ()
    assert "sampler2D" not in shader.glsl_source
    # The UBO still follows the two buffers at binding 2, exactly as before S2.
    assert "layout(binding = 2) uniform UBO {" in shader.glsl_source


def test_sampler_binding_record_rejects_bad_format() -> None:
    with pytest.raises(ValueError, match="format"):
        DirectSamplerBinding("albedo", 1, "rgba8", "vec4")
