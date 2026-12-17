from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
import math
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.native_msl_v1 import (
    compile_native_msl_v1,
    dump_native_msl_abi_v1,
    pack_native_msl_uniforms_v1,
    plan_native_msl_abi_v1,
    validate_native_msl_abi_v1,
)
from relativity_kernel_dsl.native_msl_abi_decoder_v1 import decode_native_msl_uniforms_v1
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module


FIXTURE_SOURCE = (
    "field oi: i32[]\n"
    "field ou: u32[]\n"
    "field of: f32[]\n"
    "field o2: vec3[]\n"  # Lowered to TypedIR vec2 below; legacy lexer has no vec2 token.
    "field o3: vec3[]\n"
    "field o4: vec4[]\n"
    "kernel abi(n: i32, u: u32, f: f32, v2: vec3, v3: vec3, v4: vec4):\n"
    "    for i in range(n):\n"
    "        oi[i] = n\n"
    "        ou[i] = u\n"
    "        of[i] = f\n"
    "        o2[i] = v2\n"
    "        o3[i] = v3\n"
    "        o4[i] = v4\n"
)


def abi_fixture_module() -> M.IRModule:
    module = lower_module(parse(FIXTURE_SOURCE), source_id="native-msl/uniform-abi-v1.rfrk")
    entry = module.entries[0]
    loop = entry.body[0]
    parameters = tuple(
        replace(parameter, type=M.VEC2) if parameter.id.value == "s3" else parameter
        for parameter in entry.parameters
    )
    body = tuple(
        replace(op, value=replace(op.value, type=M.VEC2))
        if type(op) is M.Store and op.resource.value == "r3" else op
        for op in loop.body
    )
    resources = tuple(
        replace(resource, type=M.buffer_type(M.VEC2)) if resource.id.value == "r3" else resource
        for resource in module.resources
    )
    forged = replace(
        module,
        resources=resources,
        entries=(replace(entry, parameters=parameters, body=(replace(loop, body=body),)),),
    )
    assert validate_module(forged) == ()
    return forged


def test_slice3_full_uniform_layout_has_exact_members_pads_and_total_size():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    assert tuple(
        (member.parameter_id, member.type, member.offset, member.size, member.alignment, member.msl_type)
        for member in plan.uniform_members
    ) == (
        ("s0", "i32", 0, 4, 4, "int"),
        ("s1", "u32", 4, 4, 4, "uint"),
        ("s2", "f32", 8, 4, 4, "float"),
        ("s3", "vec2", 16, 8, 8, "float2"),
        ("s4", "vec3", 32, 12, 16, "packed_float3"),
        ("s5", "vec4", 48, 16, 16, "float4"),
    )
    assert tuple(
        (pad.name, pad.offset, pad.size, pad.alignment, pad.msl_type)
        for pad in plan.uniform_pads
    ) == (
        ("_pad0", 12, 4, 1, "uchar"),
        ("_pad1", 24, 8, 1, "uchar"),
        ("_pad2", 44, 4, 1, "uchar"),
    )
    assert plan.uniform_total_size == 64


def test_slice3_resource_representations_strides_and_buffer_plan_are_exact():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    assert tuple(
        (item.resource_id, item.logical_index, item.semantic_mode, item.element_type,
         item.element_stride, item.msl_element_type, item.metal_category,
         item.metal_index, item.sdl_category, item.sdl_slot)
        for item in plan.resources
    ) == (
        ("r0", 0, "write", "i32", 4, "int", "readwrite", 1, "readwrite", 0),
        ("r1", 1, "write", "u32", 4, "uint", "readwrite", 2, "readwrite", 1),
        ("r2", 2, "write", "f32", 4, "float", "readwrite", 3, "readwrite", 2),
        ("r3", 3, "write", "vec2", 8, "float2", "readwrite", 4, "readwrite", 3),
        ("r4", 4, "write", "vec3", 16, "float3", "readwrite", 5, "readwrite", 4),
        ("r5", 5, "write", "vec4", 16, "float4", "readwrite", 6, "readwrite", 5),
    )


def test_slice3_canonical_morton_ubo_layout_is_0_16_28_total_32():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk").read_text(encoding="utf-8")
    module = lower_module(parse(source), source_id="canonical_bvh.rfrk")
    plan = plan_native_msl_abi_v1(module, "morton_encode")
    assert tuple((x.parameter_id, x.type, x.offset, x.size, x.alignment, x.msl_type) for x in plan.uniform_members) == (
        ("s33", "i32", 0, 4, 4, "int"),
        ("s34", "vec3", 16, 12, 16, "packed_float3"),
        ("s35", "f32", 28, 4, 4, "float"),
    )
    assert tuple((x.name, x.offset, x.size) for x in plan.uniform_pads) == (("_pad0", 4, 12),)
    assert plan.uniform_total_size == 32


def test_slice3_fixture_emits_explicit_pads_physical_types_and_vec3_conversion():
    artifact = compile_native_msl_v1(abi_fixture_module(), M.EntryId("e0"))
    source = artifact.msl_source
    assert "    int p_s0;\n    uint p_s1;\n    float p_s2;\n    uchar _pad0[4];\n" in source
    assert "    float2 p_s3;\n    uchar _pad1[8];\n    packed_float3 p_s4;\n    uchar _pad2[4];\n    float4 p_s5;" in source
    for resource_id, msl_type in (("r0", "int"), ("r1", "uint"), ("r2", "float"),
                                  ("r3", "float2"), ("r4", "float3"), ("r5", "float4")):
        assert f"struct B_{resource_id} {{\n    {msl_type} data[1];\n}};" in source
    assert "buf_r4.data[i_s6] = float3(ubo.p_s4);" in source
    assert "\n    float3 p_s4;\n" not in source


VALUES = (-2147483648, 4294967295, 1.5, (2.0, -3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0, 10.0))


def test_slice3_host_packer_is_exact_little_endian_float32_and_zero_padded():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    packed = pack_native_msl_uniforms_v1(plan, VALUES)
    assert type(packed) is bytes and len(packed) == 64
    expected = bytearray(64)
    struct.pack_into("<iIf", expected, 0, VALUES[0], VALUES[1], VALUES[2])
    struct.pack_into("<2f", expected, 16, *VALUES[3])
    struct.pack_into("<3f", expected, 32, *VALUES[4])
    struct.pack_into("<4f", expected, 48, *VALUES[5])
    assert packed == bytes(expected)
    assert all(packed[pad.offset:pad.offset + pad.size] == bytes(pad.size) for pad in plan.uniform_pads)


def test_slice3_independent_decoder_reconstructs_values_and_padding():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    packed = pack_native_msl_uniforms_v1(plan, VALUES)
    decoded = decode_native_msl_uniforms_v1(plan, packed)
    assert decoded.values == VALUES
    assert tuple((p.name, p.offset, p.data) for p in decoded.padding) == (
        ("_pad0", 12, bytes(4)), ("_pad1", 24, bytes(8)), ("_pad2", 44, bytes(4)),
    )


@pytest.mark.parametrize("index,bad", (
    (0, True), (0, -2147483649), (0, 2147483648), (0, 1.0),
    (1, False), (1, -1), (1, 4294967296),
    (2, True), (2, 1), (2, math.nan), (2, math.inf), (2, 1e40),
    (3, [1.0, 2.0]), (3, (1.0,)), (3, (1.0, 2.0, 3.0)), (3, (1, 2.0)),
    (4, (1.0, 2.0, math.nan)), (5, (1.0, 2.0, 3.0)),
))
def test_slice3_packer_rejects_ranges_inexact_types_lengths_bool_nan_inf(index, bad):
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    values = list(VALUES)
    values[index] = bad
    with pytest.raises((TypeError, ValueError, OverflowError)):
        pack_native_msl_uniforms_v1(plan, tuple(values))


def test_slice3_packer_rejects_mutable_outer_subclasses_and_custom_values():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    class IntSubclass(int):
        pass
    class FloatSubclass(float):
        pass
    class TupleSubclass(tuple):
        pass
    attacks = (list(VALUES), TupleSubclass(VALUES),
               (IntSubclass(1), *VALUES[1:]),
               (*VALUES[:2], FloatSubclass(1.0), *VALUES[3:]),
               (*VALUES[:3], TupleSubclass(VALUES[3]), *VALUES[4:]), object())
    for attack in attacks:
        with pytest.raises((TypeError, ValueError)):
            pack_native_msl_uniforms_v1(plan, attack)


def test_slice3_independent_layout_validation_rejects_mutations():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    assert validate_native_msl_abi_v1(plan) is plan
    vec3 = plan.uniform_members[4]
    def forge(record, **changes):
        result = object.__new__(type(record))
        for field in fields(record):
            object.__setattr__(result, field.name, changes.get(field.name, getattr(record, field.name)))
        return result
    attacks = (
        replace(plan, uniform_members=plan.uniform_members[:4] + (forge(vec3, msl_type="float3"),) + plan.uniform_members[5:]),
        replace(plan, uniform_pads=plan.uniform_pads[1:]),
        replace(plan, uniform_total_size=48),
        replace(plan, uniform_members=plan.uniform_members[:4] + (forge(vec3, offset=36),) + plan.uniform_members[5:]),
        replace(plan, resources=plan.resources[:4] + (forge(plan.resources[4], element_stride=12),) + plan.resources[5:]),
    )
    for attack in attacks:
        with pytest.raises((TypeError, ValueError)):
            validate_native_msl_abi_v1(attack)
    with pytest.raises((TypeError, ValueError)):
        validate_native_msl_abi_v1(replace(plan, uniform_members=list(plan.uniform_members)))


def test_slice3_decoder_rejects_wrong_endian_nonzero_padding_and_wrong_size():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    packed = pack_native_msl_uniforms_v1(plan, VALUES)
    nonzero = bytearray(packed)
    nonzero[12] = 1
    with pytest.raises((TypeError, ValueError)):
        decode_native_msl_uniforms_v1(replace(plan, byte_order=">"), packed)
    for attack in (bytes(nonzero), packed[:-1], bytearray(packed)):
        with pytest.raises((TypeError, ValueError)):
            decode_native_msl_uniforms_v1(plan, attack)


def test_slice3_dump_pack_decode_are_deterministic_under_concurrency():
    plan = plan_native_msl_abi_v1(abi_fixture_module(), M.EntryId("e0"))
    expected = (dump_native_msl_abi_v1(plan), pack_native_msl_uniforms_v1(plan, VALUES))
    assert expected[0].endswith("\n") and "packed_float3" in expected[0]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: (
            dump_native_msl_abi_v1(plan),
            pack_native_msl_uniforms_v1(plan, VALUES),
            decode_native_msl_uniforms_v1(plan, expected[1]).values,
        ), range(64)))
    assert all(item == (expected[0], expected[1], VALUES) for item in results)


def test_slice3_bool_uniform_and_resource_remain_ineligible():
    uniform = lower_module(parse("kernel k(n: i32, flag: bool):\n    for i in range(n):\n        x = flag\n"), source_id="bool-uniform")
    resource = lower_module(parse("field flags: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        x = flags[i]\n"), source_id="bool-resource")
    forged_resource = replace(resource, resources=(replace(resource.resources[0], type=M.buffer_type(M.BOOL)),))
    for module in (uniform, forged_resource):
        with pytest.raises(Exception) as caught:
            plan_native_msl_abi_v1(module, M.EntryId("e0"))
        assert "NMSL101" in str(caught.value) or "NMSL001" in str(caught.value)
