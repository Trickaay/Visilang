"""Storage-image descriptor table (image2D T5).

`plan_image_table` is an additive, read-only projection over an emitted shader's
`image_bindings`. It carries access + descriptor set + per-set binding + a global
physical texture slot + the texture-creation usage flags per image, in a table
kept separate from the std430 buffers. The physical slot follows ascending
(descriptor_set, binding) -- readonly before read/write -- reproducing the
explicit SPIRV-Cross mapping the Mac return verified (source_field -> texture 0,
updated_field -> texture 1), not the shader's declaration order.
"""

from __future__ import annotations

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectImageBinding, DirectShader, compile_ir_kernel_direct,
)
from relativity_kernel_dsl.resource_set_layout_v1 import (
    ImageDescriptor, ImageTableLayout, ResourceSetLayoutError,
    plan_image_table, plan_resource_sets,
)


_BLEND = """\
image source_field: vec4
image updated_field: vec4

kernel blend(w: i32, h: i32):
    for xy in range2(w, h):
        updated_field[xy] = source_field[xy] + updated_field[xy]
"""

_READONLY_ONLY = """\
image source_field: vec4
image out_field: vec4

kernel copy(w: i32, h: i32):
    for xy in range2(w, h):
        out_field[xy] = source_field[xy]
"""


def _image_shader(source: str) -> DirectShader:
    ir = lower_module(parse(source), source_id="image.rfrk")
    return compile_ir_kernel_direct(ir, ir.entries[0])


def _buffer_shader() -> DirectShader:
    ir = lower_module(parse("""\
field source_values: f32[]
field output_values: f32[]

kernel scale(n: i32):
    for i in range(n):
        output_values[i] = source_values[i] * 2.0
"""), source_id="scale.rfrk")
    return compile_ir_kernel_direct(ir, ir.entries[0])


def _by_name(table: ImageTableLayout) -> dict[str, ImageDescriptor]:
    return {image.name: image for image in table.images}


def test_image_table_matches_the_verified_explicit_mapping() -> None:
    table = plan_image_table(_image_shader(_BLEND))
    assert table.stage == "compute"
    # Readonly source at texture 0, read/write updated at texture 1 -- the
    # mapping the Mac return verified, regardless of declaration order.
    assert table.by_physical_slot() == ("source_field", "updated_field")
    images = _by_name(table)
    assert (images["source_field"].access, images["source_field"].descriptor_set,
            images["source_field"].physical_index) == ("read", 0, 0)
    assert (images["updated_field"].access, images["updated_field"].descriptor_set,
            images["updated_field"].physical_index) == ("read_write", 1, 1)


def test_physical_slots_ignore_declaration_order() -> None:
    # The emitter lists updated_field first in resource order; the physical slot
    # still comes from (set, binding), so source_field is slot 0.
    shader = _image_shader(_BLEND)
    assert [b.name for b in shader.image_bindings][0] == "updated_field"
    assert plan_image_table(shader).images[0].name == "source_field"


def test_usage_flags_encode_the_exit_134_requirement() -> None:
    images = _by_name(plan_image_table(_image_shader(_BLEND)))
    # A read/write image must carry shader-read ALONGSIDE simultaneous r/w;
    # simultaneous alone aborted Metal validation with exit 134.
    assert images["updated_field"].usage_flags == (
        "COMPUTE_STORAGE_READ", "SIMULTANEOUS_READ_WRITE")
    # A readonly image needs only shader-read.
    assert images["source_field"].usage_flags == ("COMPUTE_STORAGE_READ",)


def test_image_table_is_separate_from_the_buffer_table() -> None:
    shader = _image_shader(_BLEND)
    # The images do not appear among the buffer bindings, and their physical
    # slots are image-local (0, 1), not offset by any buffer.
    buffers = plan_resource_sets(shader)
    assert buffers.resources == ()
    assert tuple(i.physical_index for i in plan_image_table(shader).images) == (0, 1)


def test_two_readonly_images_take_distinct_slots() -> None:
    # out_field is written, source_field is read: still a readonly/read-write
    # split, one per set, with a clean two-slot table.
    table = plan_image_table(_image_shader(_READONLY_ONLY))
    assert table.by_physical_slot() == ("source_field", "out_field")
    assert len(table.images) == 2


def test_buffer_only_shader_has_an_empty_image_table() -> None:
    table = plan_image_table(_buffer_shader())
    assert table.images == ()
    assert table.by_physical_slot() == ()


def test_non_shader_is_rejected() -> None:
    with pytest.raises(TypeError, match="exact DirectShader"):
        plan_image_table("not a shader")  # type: ignore[arg-type]


def test_descriptor_rejects_mismatched_usage_flags() -> None:
    # Flags are derived from access; a record can never carry the simultaneous
    # flag without shader-read beside it.
    with pytest.raises(ValueError, match="usage flags"):
        ImageDescriptor("im", "read_write", 1, 0, 0, ("SIMULTANEOUS_READ_WRITE",))


def test_layout_rejects_a_duplicated_physical_slot() -> None:
    good = ImageDescriptor("a", "read", 0, 0, 0, ("COMPUTE_STORAGE_READ",))
    with pytest.raises(ValueError, match="contiguous"):
        ImageTableLayout("compute", (good, good))


def test_projection_is_deterministic() -> None:
    shader = _image_shader(_BLEND)
    assert plan_image_table(shader) == plan_image_table(shader)
