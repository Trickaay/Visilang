"""Sampler descriptor table projection (sampler2D S-desc).

A sampled texture is a combined ``sampler2D`` in GLSL; a Vulkan/Metal binder splits
it into a texture and a sampler in two separate argument tables. `plan_sampler_table`
projects an emitted DirectShader's sampler bindings into a `SamplerTableLayout`
carrying, per sampled texture, a slot in each table (paired, but distinct tables --
Mac return: "separate sampler and image tables"). It is pure and additive: the GLSL
and the existing `plan_resource_sets` / `plan_image_table` projections are untouched.
"""

from __future__ import annotations

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
from relativity_kernel_dsl.resource_set_layout_v1 import (
    ResourceSetLayoutError, SamplerDescriptor, SamplerTableLayout,
    plan_image_table, plan_resource_sets, plan_sampler_table,
)

_STATE = "nearest_clamp_to_edge_v1"
_USAGE = ("SAMPLER",)


def _shader(source: str):
    ir = lower_module(parse(source), source_id="s.rfrk")
    return compile_ir_kernel_direct(ir, ir.entries[0])


_ONE = """\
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


def test_single_sampler_gets_paired_slots() -> None:
    table = plan_sampler_table(_shader(_ONE))
    assert table.stage == "compute"
    assert len(table.samplers) == 1
    d = table.samplers[0]
    assert d.name == "albedo"
    assert d.flat_binding == 1                 # after out_values@0, carried through
    assert d.sampler_physical_index == 0
    assert d.texture_physical_index == 0       # paired slot in the separate texture table
    assert d.usage_flags == _USAGE
    assert d.sampler_state == _STATE


def test_two_samplers_ordered_by_binding() -> None:
    table = plan_sampler_table(_shader(_TWO))
    assert tuple(d.name for d in table.samplers) == ("albedo", "mask")
    assert tuple(d.flat_binding for d in table.samplers) == (1, 2)
    assert tuple(d.sampler_physical_index for d in table.samplers) == (0, 1)
    assert tuple(d.texture_physical_index for d in table.samplers) == (0, 1)
    assert table.by_sampler_slot() == ("albedo", "mask")
    assert table.by_texture_slot() == ("albedo", "mask")


def test_buffer_only_shader_has_empty_sampler_table() -> None:
    table = plan_sampler_table(_shader(_BUFFER_ONLY))
    assert table.samplers == ()
    assert table.by_sampler_slot() == ()


def test_sampler_table_is_separate_from_the_image_table() -> None:
    # A sampler kernel carries no storage images (S1 rejects mixing), so the image
    # table is empty while the sampler table is populated -- two distinct tables.
    shader = _shader(_ONE)
    assert plan_image_table(shader).images == ()
    assert len(plan_sampler_table(shader).samplers) == 1


def test_existing_resource_set_projection_still_works() -> None:
    # Additive: the std430 descriptor-set view of a sampler kernel is unchanged --
    # the output field is still the single compute read/write resource at flat 0.
    layout = plan_resource_sets(_shader(_ONE))
    assert tuple(a.name for a in layout.resources) == ("out_values",)
    assert layout.resources[0].flat_binding == 0


def test_descriptor_rejects_a_storage_usage_flag() -> None:
    with pytest.raises(ValueError, match="usage flags"):
        SamplerDescriptor("albedo", 1, 0, 0, ("COMPUTE_STORAGE_READ",), _STATE)


def test_descriptor_rejects_an_unrecognised_sampler_state() -> None:
    # The four admitted states are {nearest,linear} x {clamp_to_edge,repeat}; a
    # string outside that set is rejected.
    with pytest.raises(ValueError, match="sampler state"):
        SamplerDescriptor("albedo", 1, 0, 0, _USAGE, "trilinear_mirror_v1")


def test_layout_rejects_noncontiguous_sampler_slots() -> None:
    with pytest.raises(ValueError, match="sampler physical indices"):
        SamplerTableLayout("compute", (
            SamplerDescriptor("albedo", 1, 1, 0, _USAGE, _STATE),))


def test_layout_rejects_duplicate_flat_binding() -> None:
    with pytest.raises(ValueError, match="share a flat binding"):
        SamplerTableLayout("compute", (
            SamplerDescriptor("albedo", 1, 0, 0, _USAGE, _STATE),
            SamplerDescriptor("mask", 1, 1, 1, _USAGE, _STATE)))


def test_sampled_texture_in_a_fragment_shader_is_rejected() -> None:
    # Build a compute sampler shader, then re-stage it to fragment to exercise the
    # profile gate without needing a fragment front end.
    import dataclasses
    shader = dataclasses.replace(_shader(_ONE), stage="fragment", dispatch_param=None)
    with pytest.raises(ResourceSetLayoutError, match="sampled textures"):
        plan_sampler_table(shader)
