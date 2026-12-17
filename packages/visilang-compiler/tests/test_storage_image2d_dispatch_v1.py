"""Tests for 2D storage-image dispatch (image2D T3).

`for xy in range2(w, h):` binds the invocation coordinate as an ivec2 and
dispatches a 2D grid. Codegen emits the form the Mac pipeline qualified
(local_size 8x8, `ivec2 coord = ivec2(gl_GlobalInvocationID.xy)`, per-axis
bounds). The whole 2D path is gated on the storage-image capability, so 1D
buffer and 1D image kernels are byte-for-byte unchanged. Reference execution is
a later increment.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl._ir_lowering import IRLoweringError
from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
import relativity_kernel_dsl._ir_model as M

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"

_GRID = """\
image source_field: vec4
image updated_field: vec4

kernel blend(w: i32, h: i32):
    for xy in range2(w, h):
        updated_field[xy] = source_field[xy] + updated_field[xy]
"""


def _lower(source: str, source_id: str = "dispatch.rfrk"):
    return lower_module(parse(source), source_id=source_id)


def _compile(source: str, source_id: str = "dispatch.rfrk"):
    ir = _lower(source, source_id)
    return compile_ir_kernel_direct(ir, ir.entries[0])


def test_grid_kernel_lowers_and_validates() -> None:
    ir = _lower(_GRID)
    assert ir.capabilities == M.STORAGE_IMAGE_CAPABILITIES
    protocol = ir.entries[0].protocol
    assert protocol.local_size == (8, 8, 1)
    assert protocol.dispatch_symbol is not None and protocol.dispatch_symbol_y is not None
    assert protocol.dispatch_symbol != protocol.dispatch_symbol_y
    outer = ir.entries[0].body[0]
    assert type(outer) is M.ParallelFor
    assert outer.index.kind is M.SymbolKind.GRID_INDEX
    assert outer.index.type.kind is M.TypeKind.IVEC2
    assert validate_module(ir) == ()


def test_grid_codegen_matches_the_mac_fixture_form() -> None:
    glsl = _compile(_GRID).glsl_source
    assert "layout(local_size_x = 8, local_size_y = 8) in;" in glsl
    assert "ivec2 xy = ivec2(gl_GlobalInvocationID.xy);" in glsl
    assert "if (xy.x >= ubo.w || xy.y >= ubo.h) return;" in glsl
    # The coordinate is used directly, no per-invocation index arithmetic.
    assert "imageStore(updated_field, xy, (imageLoad(source_field, xy) + imageLoad(updated_field, xy)));" in glsl


def test_square_grid_may_reuse_one_parameter() -> None:
    glsl = _compile("""\
image im: vec4

kernel k(n: i32):
    for xy in range2(n, n):
        im[xy] = im[xy]
""").glsl_source
    assert "if (xy.x >= ubo.n || xy.y >= ubo.n) return;" in glsl


def test_one_dimensional_image_kernel_is_unchanged() -> None:
    # A `range` (not `range2`) image kernel keeps the 1D dispatch.
    glsl = _compile("""\
image im: vec4

kernel k(n: i32):
    for i in range(n):
        im[ivec2(i32(i), i32(i))] = im[ivec2(i32(i), i32(i))]
""").glsl_source
    assert "layout(local_size_x = 64) in;" in glsl
    assert "local_size_y" not in glsl
    assert "uint i = gl_GlobalInvocationID.x;" in glsl


def test_buffer_kernel_dispatch_is_unchanged() -> None:
    glsl = _compile((POC0 / "parallel_for.rfrk").read_text(encoding="utf-8"),
                    source_id="parallel_for.rfrk").glsl_source
    assert "layout(local_size_x = 64) in;" in glsl
    assert "local_size_y" not in glsl
    assert "uint i = gl_GlobalInvocationID.x;" in glsl
    assert "ivec2" not in glsl


def test_grid_dimensions_must_be_parameters() -> None:
    with pytest.raises(IRLoweringError, match="parameters"):
        _lower("""\
image im: vec4

kernel k(h: i32):
    for xy in range2(128, h):
        im[xy] = im[xy]
""")


def test_range2_is_rejected_when_not_the_top_level_loop() -> None:
    with pytest.raises(IRLoweringError, match="top-level"):
        _lower("""\
image im: vec4

kernel k(w: i32, h: i32):
    for i in range(w):
        for xy in range2(w, h):
            im[xy] = im[xy]
""")


def test_grid_index_without_image_capability_is_rejected() -> None:
    # A range2 loop over a non-image module carries the legacy_fold profile;
    # the grid index must then be rejected rather than silently accepted.
    ir = _lower("""\
field out_values: f32[]

kernel k(w: i32, h: i32):
    for xy in range2(w, h):
        out_values[0] = 1.0
""")
    assert ir.capabilities != M.STORAGE_IMAGE_CAPABILITIES
    assert "IR044" in {d.code for d in validate_module(ir)}
