"""Tests for the storage image2D IR + validation contract (image2D T1).

This is the first brick of the storage-image feature: the frontend declares an
`image`, lowering admits it as a STORAGE_IMAGE resource addressed by an ivec2
coordinate, and validation accepts the well-formed kernel while rejecting the
malformed shapes. GLSL codegen and reference execution are deliberately NOT part
of this increment -- only that a well-formed image kernel lowers and validates,
and that the change is inert for every image-free module.

The capability, texel type, and index type the contract requires are written out
here independently of the implementation, so these are a real check of the
contract rather than a mirror of the code.
"""

from __future__ import annotations

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module
from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl._ir_lowering import IRLoweringError

_IMAGE_CAPABILITY = ("poc0", "storage_image2d_rgba32f_v1")

# A read image, a read/write image, addressed at an ivec2 coordinate.
_BLEND = """\
image source_field: vec4
image updated_field: vec4

kernel blend(n: i32):
    for i in range(n):
        updated_field[ivec2(i32(i), i32(i))] = source_field[ivec2(i32(i), i32(i))] + updated_field[ivec2(i32(i), i32(i))]
"""


def _lower(source: str):
    return lower_module(parse(source), source_id="image_test.rfrk")


def _codes(source: str) -> list[str]:
    return [d.code for d in validate_module(_lower(source))]


def _loads(ops):
    """Every Load anywhere in a body, for inspecting image reads."""
    found = []

    def walk_expr(e):
        if type(e) is M.Load:
            found.append(e)
        for name in ("operand", "left", "right", "value", "base", "index"):
            child = getattr(e, name, None)
            if child is not None and hasattr(child, "id"):
                walk_expr(child)
        for name in ("values", "arguments"):
            for child in getattr(e, name, ()):
                walk_expr(child)

    def walk_ops(body):
        for op in body:
            for name in ("value", "index", "condition", "count"):
                child = getattr(op, name, None)
                if child is not None and hasattr(child, "id"):
                    walk_expr(child)
            for name in ("body", "then_body", "else_body"):
                sub = getattr(op, name, None)
                if sub:
                    walk_ops(sub)

    walk_ops(ops)
    return found


def test_well_formed_image_kernel_lowers_and_validates() -> None:
    ir = _lower(_BLEND)
    assert validate_module(ir) == ()
    # It carries the dedicated storage-image capability, not the default one.
    assert ir.capabilities == _IMAGE_CAPABILITY


def test_image_resources_are_storage_images_of_vec4_texels() -> None:
    ir = _lower(_BLEND)
    kinds = {r.display_name: r for r in ir.resources}
    for name in ("source_field", "updated_field"):
        r = kinds[name]
        assert r.kind is M.ResourceKind.STORAGE_IMAGE
        assert r.type.kind is M.TypeKind.IMAGE2D
        assert r.type.element == M.VEC4
        # An image is not a buffer: it carries no rank.
        assert r.type.rank is None


def test_image_load_is_a_vec4_at_an_ivec2_coordinate() -> None:
    ir = _lower(_BLEND)
    loads = _loads(ir.entries[0].body)
    assert loads, "expected image loads in the kernel body"
    for load in loads:
        assert load.type == M.VEC4
        assert load.index.type is M.IVEC2


def test_scalar_index_on_an_image_is_rejected() -> None:
    # Indexing an image with a linear i32 (as if it were a 1D field) is refused
    # on both the read and the write.
    source = """\
image img: vec4
kernel k(n: i32):
    for i in range(n):
        img[i32(i)] = img[i32(i)]
"""
    codes = _codes(source)
    assert "IR093" in codes  # the load
    assert "IR094" in codes  # the store


def test_compound_store_to_an_image_is_rejected() -> None:
    # imageStore writes a whole texel; there is no compound (+=) image store.
    source = """\
image img: vec4
kernel k(n: i32):
    for i in range(n):
        img[ivec2(i32(i), i32(i))] += img[ivec2(i32(i), i32(i))]
"""
    assert "IR094" in _codes(source)


def test_ivec2_requires_exactly_two_integer_lanes() -> None:
    float_lanes = """\
image img: vec4
kernel k(n: i32):
    for i in range(n):
        img[ivec2(1.0, 2.0)] = img[ivec2(1.0, 2.0)]
"""
    assert "IR058" in _codes(float_lanes)


def test_non_vec4_texel_is_rejected_at_lowering() -> None:
    with pytest.raises(IRLoweringError, match="vec4"):
        _lower("""\
image img: f32
kernel k(n: i32):
    for i in range(n):
        img[ivec2(i32(i), i32(i))] = img[ivec2(i32(i), i32(i))]
""")


def test_duplicate_name_across_field_and_image_is_rejected() -> None:
    with pytest.raises(IRLoweringError, match="duplicate"):
        _lower("""\
field shared: f32[]
image shared: vec4
kernel k(n: i32):
    for i in range(n):
        shared[ivec2(i32(i), i32(i))] = shared[ivec2(i32(i), i32(i))]
""")


def test_field_and_image_coexist_in_one_module() -> None:
    # The showcase pattern: a plain field alongside a storage image.
    source = """\
field weights: f32[]
image surface: vec4

kernel paint(n: i32):
    for i in range(n):
        surface[ivec2(i32(i), i32(i))] = surface[ivec2(i32(i), i32(i))] * weights[i]
"""
    ir = _lower(source)
    assert validate_module(ir) == ()
    kinds = {r.display_name: r.kind for r in ir.resources}
    assert kinds["weights"] is M.ResourceKind.FIELD
    assert kinds["surface"] is M.ResourceKind.STORAGE_IMAGE


def test_image_free_module_keeps_the_default_capability() -> None:
    # The whole feature is inert for a module that declares no image: same
    # capability profile as before, and still valid.
    source = """\
field a: f32[]
field b: f32[]
kernel scale(n: i32, s: f32):
    for i in range(n):
        b[i] = a[i] * s
"""
    ir = _lower(source)
    assert ir.capabilities == ("poc0", "legacy_fold")
    assert validate_module(ir) == ()
