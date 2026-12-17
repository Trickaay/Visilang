from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
import re

import pytest

from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectBinding,
    DirectGLSLError,
    DirectReductionDecode,
    DirectReductionMetadata,
    DirectShader,
    compile_ir_kernel_direct,
    compile_reduce_ir_kernel_direct,
)
from relativity_kernel_dsl.compiler import _compile_glsl_to_msl
from relativity_kernel_dsl.reduce_frontend import parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module


@pytest.mark.parametrize(
    ("operator", "identity", "atomic", "identity_record"),
    (
        ("min", "+inf", "atomicMin", "+inf"),
        ("max", "-inf", "atomicMax", "-inf"),
        ("add", "0.0", "atomicCompSwap", "0.0"),
    ),
)
def test_direct_scalar_f32_reduce_operator_matrix_compiles_headlessly(
    operator, identity, atomic, identity_record, tmp_path: Path
):
    source = f"""\
field values: f32[]
kernel scalar_{operator}(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = {operator}(identity={identity}) of values[i]
"""
    syntax = parse_reduce_v1(source, source_id=f"scalar-{operator}.rfrk")
    module = lower_reduce_module(syntax)
    entry = module.entries[0]

    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(module, entry)

    artifact = compile_reduce_ir_kernel_direct(module, entry)

    assert type(artifact) is DirectShader
    assert artifact.stage == "compute"
    assert artifact.dispatch_param == "n"
    assert artifact.local_size == 64
    assert artifact.glsl_source.count("void main()") == 1
    assert artifact.glsl_source.count("gl_GlobalInvocationID.x") == 1
    assert artifact.glsl_source.count("values[i]") == 1
    assert "float _relativity_reduce_value_result = values[i];" in artifact.glsl_source
    assert f"{atomic}(" in artifact.glsl_source
    assert "if (!isnan(_relativity_reduce_value_result))" in artifact.glsl_source
    assert "barrier(" not in artifact.glsl_source

    if operator in ("min", "max"):
        assert "_relativity_float_flip(_relativity_reduce_value_result)" in artifact.glsl_source
    else:
        assert "uint _relativity_reduce_assumed_result;" in artifact.glsl_source
        assert "uint _relativity_reduce_old_result;" in artifact.glsl_source
        assert "float _relativity_reduce_next_result" in artifact.glsl_source
        assert "0x7fc00000u" in artifact.glsl_source
        assert "floatBitsToUint(_relativity_reduce_next_result)" in artifact.glsl_source

    expected_metadata = DirectReductionMetadata(
        logical_type="f32",
        operator=operator,
        identity_lanes=(identity_record,),
        scope="dispatch",
        ordering="unordered",
        initialization="host-per-dispatch",
        access="readwrite",
        synchronization="atomic",
        encoding=("float_flip_u32_lanes" if operator in ("min", "max")
                  else "raw_f32_u32_lanes"),
        lane_count=1,
        byte_size=4,
        initial_bytes=bytes.fromhex(
            {"min": "000080ff", "max": "ffff7f00", "add": "00000000"}[operator]
        ),
        source_binding=1,
        translated_slot=None,
        decode=DirectReductionDecode(
            encoding=("float_flip_u32_lanes" if operator in ("min", "max")
                      else "raw_f32_u32_lanes"),
            logical_type="f32",
            lane_count=1,
            byte_size=4,
            byte_order="little",
            result="f32_lanes",
        ),
    )
    assert artifact.bindings == (
        DirectBinding("values", "field", 0, "readonly", "f32", "Values"),
        DirectBinding(
            "result",
            "reduction",
            1,
            "readwrite",
            "f32",
            "ResultBits",
            operator,
            identity_record,
            expected_metadata,
        ),
    )
    assert tuple(field.name for field in fields(DirectBinding)) == (
        "name", "kind", "binding", "mode", "elem_type", "struct_name",
        "combine_op", "identity", "reduction",
    )
    assert tuple(field.name for field in fields(DirectShader)) == (
        "name", "stage", "glsl_source", "bindings", "uniform_params",
        "dispatch_param", "local_size",
    )
    for forbidden in ("initial_bytes", "decode_metadata", "lane_count", "byte_size",
                      "source_binding", "translated_slot"):
        assert not hasattr(artifact, forbidden)
    assert artifact.bindings[0].reduction is None
    assert artifact.bindings[1].reduction == expected_metadata
    with pytest.raises(FrozenInstanceError):
        artifact.bindings[1].binding = 9

    output = tmp_path / operator
    output.mkdir()
    msl = _compile_glsl_to_msl(
        artifact.glsl_source, artifact.stage, output, artifact.name
    )
    assert (output / f"{artifact.name}.spv").stat().st_size > 0
    assert "kernel void" in msl


VECTOR_CASES = tuple(
    (operator, logical_type, int(logical_type[-1]))
    for operator in ("min", "max", "add")
    for logical_type in ("vec2", "vec3", "vec4")
)


def _identity(operator: str, logical_type: str, lane_count: int) -> str:
    lane = {"min": "+inf", "max": "-inf", "add": "+0.0"}[operator]
    return f"{logical_type}({', '.join((lane,) * lane_count)})"


@pytest.mark.parametrize(("operator", "logical_type", "lane_count"), VECTOR_CASES)
def test_direct_vector_reduce_lane_matrix_compiles_headlessly(
    operator: str, logical_type: str, lane_count: int, tmp_path: Path
):
    source = f"""\
field values: {logical_type}[]
kernel vector_{operator}_{logical_type}(n: i32):
    reduce i in range(n) ordering=unordered:
        result: {logical_type} = {operator}(identity={_identity(operator, logical_type, lane_count)}) of values[i]
"""
    module = lower_reduce_module(
        parse_reduce_v1(source, source_id=f"vector-{operator}-{logical_type}.rfrk")
    )
    artifact = compile_reduce_ir_kernel_direct(module, module.entries[0])
    glsl = artifact.glsl_source

    assert glsl.count("void main()") == 1
    assert glsl.count("values[i]") == 1
    assert f"{logical_type} _relativity_reduce_value_result = values[i];" in glsl
    assert glsl.count("if (!isnan(_relativity_reduce_value_result.") == lane_count
    assert glsl.count("layout(std430, binding = 1) buffer ResultBits") == 1
    assert "barrier(" not in glsl
    for lane_index, component in enumerate("xyzw"[:lane_count]):
        value = f"_relativity_reduce_value_result.{component}"
        bits = f"_relativity_reduce_bits_result[{lane_index}]"
        assert f"if (!isnan({value}))" in glsl
        if operator in ("min", "max"):
            atomic = "atomicMin" if operator == "min" else "atomicMax"
            assert f"{atomic}({bits}, _relativity_float_flip({value}));" in glsl
        else:
            assert f"_relativity_reduce_assumed_result_{lane_index}" in glsl
            assert f"_relativity_reduce_old_result_{lane_index}" in glsl
            assert f"uintBitsToFloat(_relativity_reduce_assumed_result_{lane_index}) + {value}" in glsl
            assert "0x7fc00000u" in glsl
            assert f"atomicCompSwap({bits}, _relativity_reduce_assumed_result_{lane_index}," in glsl

    assert [binding.name for binding in artifact.bindings] == ["values", "result"]
    metadata = artifact.bindings[1].reduction
    assert metadata is not None
    lane = {"min": "+inf", "max": "-inf", "add": "0.0"}[operator]
    word = {"min": bytes.fromhex("000080ff"),
            "max": bytes.fromhex("ffff7f00"),
            "add": bytes.fromhex("00000000")}[operator]
    encoding = ("float_flip_u32_lanes" if operator in ("min", "max")
                else "raw_f32_u32_lanes")
    assert metadata == DirectReductionMetadata(
        logical_type, operator, (lane,) * lane_count, "dispatch", "unordered",
        "host-per-dispatch", "readwrite", "atomic", encoding, lane_count,
        lane_count * 4, word * lane_count, 1, None,
        DirectReductionDecode(encoding, logical_type, lane_count, lane_count * 4,
                              "little", "f32_lanes"),
    )

    output = tmp_path / f"{operator}-{logical_type}"
    output.mkdir()
    msl = _compile_glsl_to_msl(glsl, artifact.stage, output, artifact.name)
    assert (output / f"{artifact.name}.spv").stat().st_size > 0
    translated_slots = tuple(int(slot) for slot in re.findall(r"buffer\((\d+)\)", msl))
    assert metadata.translated_slot is None
    assert metadata.source_binding in translated_slots


def test_direct_scene_bounds_has_two_vector_result_blocks_clause_order_and_external_slots(
    tmp_path: Path,
):
    source = """\
field positions: vec4[]
kernel scene_bounds_reduce_v1(n: i32):
    reduce i in range(n) ordering=unordered:
        bounds_min: vec3 = min(identity=vec3(+inf, +inf, +inf)) of positions[i].xyz - positions[i].w
        bounds_max: vec3 = max(identity=vec3(-inf, -inf, -inf)) of positions[i].xyz + positions[i].w
"""
    module = lower_reduce_module(parse_reduce_v1(source, source_id="scene-bounds-slice6.rfrk"))
    artifact = compile_reduce_ir_kernel_direct(module, module.entries[0])
    glsl = artifact.glsl_source

    assert [binding.name for binding in artifact.bindings] == [
        "positions", "bounds_min", "bounds_max"
    ]
    assert glsl.count("vec3 _relativity_reduce_value_bounds_") == 2
    assert glsl.count(
        "vec3 _relativity_reduce_value_bounds_min = (positions[i].xyz - positions[i].w);"
    ) == 1
    assert glsl.count(
        "vec3 _relativity_reduce_value_bounds_max = (positions[i].xyz + positions[i].w);"
    ) == 1
    assert glsl.count("layout(std430, binding = 1) buffer BoundsMinBits") == 1
    assert glsl.count("layout(std430, binding = 2) buffer BoundsMaxBits") == 1
    assert glsl.count("atomicMin(") == 3
    assert glsl.count("atomicMax(") == 3
    assert glsl.count("if (!isnan(_relativity_reduce_value_bounds_") == 6
    assert "barrier(" not in glsl
    assert [binding.reduction.source_binding for binding in artifact.bindings[1:]] == [1, 2]
    assert all(binding.reduction.translated_slot is None for binding in artifact.bindings[1:])

    output = tmp_path / "scene-bounds"
    output.mkdir()
    msl = _compile_glsl_to_msl(glsl, artifact.stage, output, artifact.name)
    slots = tuple(int(slot) for slot in re.findall(r"buffer\((\d+)\)", msl))
    assert all(binding.reduction.source_binding in slots for binding in artifact.bindings[1:])


def test_direct_reduction_metadata_schema_is_exact_fail_closed_and_recursively_immutable():
    source = """\
field values: vec3[]
kernel vector_min(n: i32):
    reduce i in range(n) ordering=unordered:
        result: vec3 = min(identity=vec3(+inf, +inf, +inf)) of values[i]
"""
    module = lower_reduce_module(parse_reduce_v1(source, source_id="metadata-schema.rfrk"))
    binding = compile_reduce_ir_kernel_direct(module, module.entries[0]).bindings[1]
    metadata = binding.reduction
    assert metadata is not None
    assert tuple(field.name for field in fields(DirectReductionMetadata)) == (
        "logical_type", "operator", "identity_lanes", "scope", "ordering",
        "initialization", "access", "synchronization", "encoding", "lane_count",
        "byte_size", "initial_bytes", "source_binding", "translated_slot", "decode",
    )
    assert tuple(field.name for field in fields(DirectReductionDecode)) == (
        "encoding", "logical_type", "lane_count", "byte_size", "byte_order", "result",
    )
    for field_name, bad_value in (
        ("logical_type", "bool"), ("logical_type", "i32"),
        ("identity_lanes", ["+inf"] * 3), ("identity_lanes", ("+inf",) * 2),
        ("lane_count", True), ("lane_count", 2), ("byte_size", True),
        ("byte_size", 8), ("initial_bytes", bytearray(metadata.initial_bytes)),
        ("initial_bytes", metadata.initial_bytes[:-1]), ("encoding", "raw_f32_u32_lanes"),
        ("source_binding", True), ("source_binding", -1), ("translated_slot", 7),
        ("operator", "add"),
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(metadata, **{field_name: bad_value})
    with pytest.raises((TypeError, ValueError)):
        replace(metadata, decode=replace(metadata.decode, lane_count=2))
    with pytest.raises((TypeError, ValueError)):
        replace(binding, reduction=replace(metadata, source_binding=0))
    with pytest.raises(FrozenInstanceError):
        metadata.lane_count = 2
    with pytest.raises(FrozenInstanceError):
        metadata.decode.byte_order = "big"
