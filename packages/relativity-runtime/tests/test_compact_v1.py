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
    compile_compact_ir_kernel_direct,
    compile_ir_kernel_direct,
)
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_model import (
    AccessMode,
    CompactOrder,
    CompactPredicate,
    CompactRegion,
    CompactScope,
    Origin,
    OriginKind,
    ResourceKind,
    U32,
    ValueRef,
)
from relativity_kernel_dsl._ir_poc0_adapter import IRAdapterError, compile_ir_kernel
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.compact_frontend import CompactSyntax, parse_compact_v1
from relativity_kernel_dsl.compact_lowering import lower_compact_module
from relativity_kernel_dsl.compact_v1 import CompactV1Artifact, compile_compact_v1


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""
PROFILE = ("poc0", "compact_region_u32_nonzero_v1")


def _assert_recursively_frozen(value: object) -> None:
    if type(value) is tuple:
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
    result: list[Origin] = []

    def walk(item: object) -> None:
        if type(item) is Origin:
            result.append(item)
        elif type(item) is tuple:
            for child in item:
                walk(child)
        elif is_dataclass(item):
            for field in fields(item):
                walk(getattr(item, field.name))

    walk(value)
    return tuple(result)


def _compact_oracle(candidates: tuple[int, ...], selectors: tuple[int, ...], count: int) -> tuple[tuple[int, ...], int]:
    selected = tuple(candidates[index] for index in range(count) if selectors[index] != 0)
    return selected, len(selected)


def test_compact_source_to_typed_ir_to_serial_direct_headless(tmp_path: Path) -> None:
    syntax = parse_compact_v1(SOURCE, source_id="compact/canonical.rfrk")
    first = lower_compact_module(syntax)
    second = lower_compact_module(parse_compact_v1(SOURCE, source_id="compact/canonical.rfrk"))

    assert type(syntax) is CompactSyntax and syntax.profile == PROFILE
    assert not hasattr(relativity_kernel_dsl, "compile_compact_v1")
    _assert_recursively_frozen(syntax)
    assert first.capabilities == PROFILE
    assert validate_module(first) == ()
    assert first == second
    assert dump_module(first) == dump_module(second)
    _assert_recursively_frozen(first)

    assert len(first.functions) == 0 and len(first.entries) == 1 and len(first.scopes) == 1
    assert [resource.display_name for resource in first.resources] == [
        "candidate_cell_ids", "occupancy", "active_cell_ids", "active_count",
    ]
    assert all(resource.kind is ResourceKind.FIELD for resource in first.resources)
    assert all(resource.type.element == U32 and resource.type.rank == 1 for resource in first.resources)
    assert all(not resource.host_initialized for resource in first.resources)
    entry = first.entries[0]
    assert len(entry.parameters) == 1 and entry.parameters[0].display_name == "count"
    assert entry.parameters[0].type == U32
    assert len(entry.body) == 1 and type(entry.body[0]) is CompactRegion
    region = entry.body[0]
    assert isinstance(region.count, ValueRef) and region.count.type == U32
    assert region.count.symbol == entry.parameters[0].id == entry.protocol.dispatch_symbol
    assert region.type == U32 and region.selector_type == U32
    assert region.predicate is CompactPredicate.NONZERO_U32
    assert region.scope_kind is CompactScope.DISPATCH
    assert region.order is CompactOrder.SOURCE
    assert entry.protocol.local_size == (64, 1, 1)

    by_id = {resource.id: resource.display_name for resource in first.resources}
    expected_effects = (
        ("candidate_cell_ids", AccessMode.READ),
        ("occupancy", AccessMode.READ),
        ("active_cell_ids", AccessMode.WRITE),
        ("active_count", AccessMode.WRITE),
    )
    assert tuple((by_id[effect.resource], effect.mode) for effect in region.effects) == expected_effects
    assert region.effects == entry.effects
    assert tuple(by_id[resource] for resource in region.resource_order) == tuple(name for name, _ in expected_effects)
    assert region.resource_order == entry.resource_order

    origins = _origins(first)
    assert origins and all(origin.kind is OriginKind.SOURCE for origin in origins)
    assert all(origin.source_id == "compact/canonical.rfrk" for origin in origins)
    assert all(type(origin.line) is int and 1 <= origin.line <= 7 for origin in origins)
    assert {origin.column for origin in origins} == {None}
    assert [resource.id.value for resource in first.resources] == ["r0", "r1", "r2", "r3"]
    assert [scope.id.value for scope in first.scopes] == ["q0"]
    assert entry.id.value == "e0"
    assert [entry.parameters[0].id.value, region.id.value, region.count.id.value] == ["s0", "n0", "n1"]
    dumped = dump_module(first)
    assert '"kind":"CompactRegion"' in dumped and "CompactSyntax" not in dumped

    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(first, entry)
    with pytest.raises(IRAdapterError, match="rejects Compact-v1 capability"):
        compile_ir_kernel(first, entry)

    shader = compile_compact_ir_kernel_direct(first, entry)
    glsl = shader.glsl_source
    assert shader.stage == "compute" and shader.local_size == 64
    assert shader.dispatch_param == "count"
    assert [(binding.name, binding.mode) for binding in shader.bindings] == [
        ("candidate_cell_ids", "readonly"),
        ("occupancy", "readonly"),
        ("active_cell_ids", "readwrite"),
        ("active_count", "readwrite"),
    ]
    assert glsl.count("layout(local_size_x = 64) in;") == 1
    assert glsl.count("void main()") == 1
    assert glsl.count("gl_GlobalInvocationID.x") == 1
    assert glsl.count("if (gl_GlobalInvocationID.x != 0u) return;") == 1
    assert glsl.count("uint emitted = 0u;") == 1
    assert glsl.count("for (uint i = 0u; i < ubo.count; ++i)") == 1
    assert glsl.count("uint selector = occupancy[i];") == 1
    assert glsl.count("if (selector != 0u)") == 1
    assert glsl.count("active_cell_ids[emitted] = candidate_cell_ids[i];") == 1
    assert glsl.count("++emitted;") == 1
    assert glsl.count("active_count[0] = emitted;") == 1
    assert glsl.index("active_count[0] = emitted;") > glsl.index("    }")
    forbidden = ("atomic", "shared", "barrier", "subgroup", "scratch", "scan", "helper", "fallback")
    assert all(word not in glsl.lower() for word in forbidden)

    artifact_a = compile_compact_v1(
        SOURCE, source_id="compact/canonical.rfrk", workdir=tmp_path / "fresh-a"
    )
    artifact_b = compile_compact_v1(
        SOURCE, source_id="compact/canonical.rfrk", workdir=tmp_path / "fresh-b"
    )
    assert type(artifact_a) is CompactV1Artifact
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
    assert "OpLoopMerge" in disassembly and "OpStore" in disassembly
    assert "OpFunctionCall" not in disassembly
    assert not re.search(r"OpAtomic|OpControlBarrier|OpMemoryBarrier|OpGroupNonUniform", disassembly)
    assert not re.search(r"OpVariable\s+%\w+\s+Workgroup", disassembly)

    assert _compact_oracle((9, 9, 7, 4), (0, 2, 0xFFFFFFFF, 0), 4) == ((9, 7), 2)
    assert _compact_oracle((5, 6), (3, 4), 0) == ((), 0)
