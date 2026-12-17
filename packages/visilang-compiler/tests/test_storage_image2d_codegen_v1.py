"""Tests for storage image2D GLSL emission (image2D T2).

Codegen only: a well-formed image kernel now emits GLSL whose image declarations
and imageLoad/imageStore match the form the Mac pipeline qualified
(`apple/frozen/texture.comp`): `layout(set=S, binding=0, rgba32f) uniform
[readonly] image2D`, read-only -> set 0, read/write -> set 1, the uniform block
-> set 2. The std430 buffer path must stay byte-for-byte identical, and a kernel
that mixes buffers and images is rejected for now. Reference execution is a later
increment.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectGLSLError, DirectImageBinding, compile_ir_kernel_direct,
)

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"

_BLEND = """\
image source_field: vec4
image updated_field: vec4

kernel blend(n: i32):
    for i in range(n):
        updated_field[ivec2(i32(i), i32(i))] = source_field[ivec2(i32(i), i32(i))] + updated_field[ivec2(i32(i), i32(i))]
"""


def _compile(source: str, source_id: str = "image_codegen.rfrk"):
    ir = lower_module(parse(source), source_id=source_id)
    return compile_ir_kernel_direct(ir, ir.entries[0])


def test_image_declarations_are_set_qualified_image2d() -> None:
    glsl = _compile(_BLEND).glsl_source
    # Read-only image in set 0, read/write image in set 1, both rgba32f.
    assert "layout(set = 0, binding = 0, rgba32f) uniform readonly image2D source_field;" in glsl
    assert "layout(set = 1, binding = 0, rgba32f) uniform image2D updated_field;" in glsl
    # The read/write image carries no readonly qualifier.
    assert "readonly image2D updated_field" not in glsl


def test_uniform_block_moves_to_set_two() -> None:
    glsl = _compile(_BLEND).glsl_source
    # Clear of the image sets 0/1.
    assert "layout(set = 2, binding = 0) uniform UBO {" in glsl


def test_reads_and_writes_use_imageload_imagestore_at_ivec2() -> None:
    glsl = _compile(_BLEND).glsl_source
    # Two reads (source + updated) feed one write, as in the Mac fixture.
    assert glsl.count("imageLoad(") == 2
    assert glsl.count("imageStore(") == 1
    assert "ivec2(int(i), int(i))" in glsl
    # No array-subscript form for the images.
    assert "source_field[" not in glsl
    assert "updated_field[" not in glsl


def test_image_binding_table_splits_by_access() -> None:
    shader = _compile(_BLEND)
    table = {b.name: b for b in shader.image_bindings}
    assert set(table) == {"source_field", "updated_field"}
    assert (table["source_field"].descriptor_set, table["source_field"].mode) == (0, "readonly")
    assert (table["updated_field"].descriptor_set, table["updated_field"].mode) == (1, "readwrite")
    for binding in shader.image_bindings:
        assert type(binding) is DirectImageBinding
        assert binding.binding == 0
        assert binding.format == "rgba32f"
        assert binding.elem_type == "vec4"
    # Images live in their own table, not among the std430 buffer bindings.
    assert shader.bindings == ()


def test_buffer_kernel_output_and_metadata_are_unchanged() -> None:
    shader = _compile((POC0 / "parallel_for.rfrk").read_text(encoding="utf-8"),
                      source_id="parallel_for.rfrk")
    glsl = shader.glsl_source
    # No image feature leaks into a buffer-only kernel.
    assert shader.image_bindings == ()
    assert "image2D" not in glsl
    assert "set = " not in glsl
    # Still the standard std430 layout with the UBO at the flat binding.
    assert "layout(std430, binding = 0) buffer" in glsl
    assert "layout(binding = 2) uniform UBO {" in glsl


def test_mixing_buffers_and_images_is_rejected_for_now() -> None:
    source = """\
field weights: f32[]
image surface: vec4

kernel paint(n: i32):
    for i in range(n):
        surface[ivec2(i32(i), i32(i))] = surface[ivec2(i32(i), i32(i))] * weights[i]
"""
    with pytest.raises(DirectGLSLError, match="mixing"):
        _compile(source)
