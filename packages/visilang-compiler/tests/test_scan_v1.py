from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import relativity_kernel_dsl

from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectGLSLError,
    compile_ir_kernel_direct,
    compile_scan_ir_kernel_direct,
)
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_model import (
    AccessMode,
    Origin,
    OriginKind,
    ScanInitialization,
    ScanMode,
    ScanOperator,
    ScanOrder,
    ScanOverflow,
    ScanRegion,
    ScanScope,
    U32,
    ValueRef,
)
from relativity_kernel_dsl._ir_poc0_adapter import IRAdapterError, compile_ir_kernel
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.scan_frontend import ScanSyntax, parse_scan_v1
from relativity_kernel_dsl.scan_lowering import lower_scan_module
from relativity_kernel_dsl.scan_v1 import ScanV1Artifact, compile_scan_v1


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""
PROFILE = ("poc0", "scan_region_u32_add_v1")


def _assert_recursively_frozen(value: object) -> None:
    if isinstance(value, tuple):
        for item in value:
            _assert_recursively_frozen(item)
        return
    if not is_dataclass(value):
        return
    assert not hasattr(value, "__dict__")
    record_fields = fields(value)
    if record_fields:
        field = record_fields[0]
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(value, field.name, getattr(value, field.name))
    for field in record_fields:
        _assert_recursively_frozen(getattr(value, field.name))


def _origins(value: object) -> tuple[Origin, ...]:
    found: list[Origin] = []
    def walk(item: object) -> None:
        if type(item) is Origin:
            found.append(item)
        elif isinstance(item, tuple):
            for child in item:
                walk(child)
        elif is_dataclass(item):
            for field in fields(item):
                walk(getattr(item, field.name))
    walk(value)
    return tuple(found)


def _exclusive_clean_room(values: list[int]) -> list[int]:
    accumulator = 0
    output = []
    for value in values:
        output.append(accumulator)
        accumulator = (accumulator + value) & 0xFFFFFFFF
    return output


def test_exclusive_scan_source_to_typed_ir_to_serial_direct_headless(tmp_path: Path) -> None:
    syntax = parse_scan_v1(SOURCE, source_id="scan/canonical.rfrk")
    first = lower_scan_module(syntax)
    second = lower_scan_module(parse_scan_v1(SOURCE, source_id="scan/canonical.rfrk"))

    assert type(syntax) is ScanSyntax and syntax.profile == PROFILE
    assert not hasattr(relativity_kernel_dsl, "compile_scan_v1")
    _assert_recursively_frozen(syntax)
    assert first.capabilities == PROFILE
    assert validate_module(first) == ()
    assert dump_module(first) == dump_module(second)
    assert first == second
    _assert_recursively_frozen(first)

    assert [resource.display_name for resource in first.resources] == ["hist", "prefix"]
    assert [resource.type.element for resource in first.resources] == [U32, U32]
    entry = first.entries[0]
    assert len(first.functions) == 0 and len(first.entries) == 1
    assert len(entry.parameters) == 1 and entry.parameters[0].display_name == "count"
    assert entry.parameters[0].type == U32
    assert len(entry.body) == 1 and type(entry.body[0]) is ScanRegion
    region = entry.body[0]
    assert isinstance(region.count, ValueRef) and region.count.type == U32
    assert region.count.symbol == entry.parameters[0].id == entry.protocol.dispatch_symbol
    assert region.mode is ScanMode.EXCLUSIVE
    assert region.operator is ScanOperator.ADD
    assert region.identity.type == U32 and region.identity.literal == "0"
    assert region.scope_kind is ScanScope.DISPATCH
    assert region.order is ScanOrder.FORWARD
    assert region.initialization is ScanInitialization.IDENTITY
    assert region.overflow is ScanOverflow.WRAP_U32
    by_id = {resource.id: resource.display_name for resource in first.resources}
    expected_effects = (("hist", AccessMode.READ), ("prefix", AccessMode.WRITE))
    assert tuple((by_id[effect.resource], effect.mode) for effect in region.effects) == expected_effects
    assert region.effects == entry.effects
    assert tuple(by_id[resource] for resource in region.resource_order) == ("hist", "prefix")
    assert region.resource_order == entry.resource_order
    assert region.scope == entry.scope and len(first.scopes) == 1

    origins = _origins(first)
    assert origins and all(origin.kind is OriginKind.SOURCE for origin in origins)
    assert all(origin.source_id == "scan/canonical.rfrk" for origin in origins)
    assert all(type(origin.line) is int and 1 <= origin.line <= 5 for origin in origins)
    assert {origin.column for origin in origins} == {None}
    assert [resource.id.value for resource in first.resources] == ["r0", "r1"]
    assert [scope.id.value for scope in first.scopes] == ["q0"]
    assert [entry.parameters[0].id.value, region.id.value, region.count.id.value] == ["s0", "n0", "n1"]
    dumped = dump_module(first)
    assert '"kind":"ScanRegion"' in dumped and "ScanSyntax" not in dumped

    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(first, entry)
    with pytest.raises(IRAdapterError, match="rejects Scan-v1 capability"):
        compile_ir_kernel(first, entry)

    shader = compile_scan_ir_kernel_direct(first, entry)
    glsl = shader.glsl_source
    assert shader.stage == "compute" and shader.local_size == 64
    assert shader.dispatch_param == "count"
    assert [(binding.name, binding.mode) for binding in shader.bindings] == [
        ("hist", "readonly"), ("prefix", "readwrite")
    ]
    assert glsl.count("layout(local_size_x = 64) in;") == 1
    assert glsl.count("void main()") == 1
    assert glsl.count("gl_GlobalInvocationID.x") == 1
    assert "if (gl_GlobalInvocationID.x != 0u) return;" in glsl
    assert glsl.count("uint accumulator = 0u;") == 1
    assert glsl.count("hist[i]") == 1
    assert glsl.count("prefix[i]") == 1
    assert glsl.index("prefix[i] = accumulator;") < glsl.index("accumulator = accumulator + value;")
    forbidden = ("atomic", "shared", "barrier", "subgroup", "scratch", "helper", "fallback")
    assert all(word not in glsl.lower() for word in forbidden)

    artifact_a = compile_scan_v1(
        SOURCE, source_id="scan/canonical.rfrk", workdir=tmp_path / "fresh-a"
    )
    artifact_b = compile_scan_v1(
        SOURCE, source_id="scan/canonical.rfrk", workdir=tmp_path / "fresh-b"
    )
    assert type(artifact_a) is ScanV1Artifact
    _assert_recursively_frozen(artifact_a)
    assert artifact_a == artifact_b
    assert artifact_a.source == SOURCE
    assert artifact_a.typed_ir_dump == dumped
    assert artifact_a.glsl_source == glsl == artifact_a.shader.glsl_source
    assert artifact_a.dispatch_workgroups == (1, 1, 1)
    assert artifact_a.spirv and "kernel void" in artifact_a.msl_source

    spirv_dis = shutil.which("spirv-dis")
    assert spirv_dis is not None
    disassembly = subprocess.run(
        [spirv_dis, str(tmp_path / "fresh-a" / f"{shader.name}.spv")],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "OpIAdd" in disassembly
    assert not re.search(r"OpAtomic|OpControlBarrier|OpMemoryBarrier", disassembly)
    assert not re.search(r"OpVariable\s+%\w+\s+Workgroup", disassembly)

    assert _exclusive_clean_room([3, 1, 0, 2]) == [0, 3, 4, 4]
    assert _exclusive_clean_room([0xFFFFFFFF, 2, 0xFFFFFFFF]) == [0, 0xFFFFFFFF, 1]
