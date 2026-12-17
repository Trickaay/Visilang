from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from pathlib import Path

import pytest

from relativity_kernel_dsl._ir_codegen_glsl import DirectGLSLError, compile_ir_kernel_direct
from relativity_kernel_dsl._ir_dump import IRDumpError, dump_module
from relativity_kernel_dsl._ir_model import (
    AccessMode,
    Binary,
    ComputeProtocol,
    Call,
    Effect,
    F32,
    I32,
    LegacyFold,
    Load,
    Origin,
    OriginKind,
    ParallelFor,
    ReduceRegion,
    ReductionInitialization,
    ReductionIdentity,
    ReductionOperator,
    ReductionOrder,
    ReductionScope,
    ReductionSynchronization,
    ResourceKind,
    Swizzle,
    U32,
    VEC3,
    VEC4,
    ValueRef,
    buffer_type,
)
from relativity_kernel_dsl._ir_lowering import lower_module
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.reduce_frontend import ReduceFrontendError, parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module
from relativity_kernel_dsl.reduce_v1 import compile_reduce_v1


ROOT = Path(__file__).resolve().parents[1]
POC0_PARALLEL = ROOT / "tests/golden/poc0/parallel_for.rfrk"
SCENE_BOUNDS_SOURCE = """\
field positions: vec4[]
kernel scene_bounds_reduce_v1(n: i32):
    reduce i in range(n) ordering=unordered:
        bounds_min: vec3 = min(identity=vec3(+inf, +inf, +inf)) of positions[i].xyz - positions[i].w
        bounds_max: vec3 = max(identity=vec3(-inf, -inf, -inf)) of positions[i].xyz + positions[i].w
"""

SCALAR_SOURCE = """\
kernel scalar_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of values[i]
"""

HELPER_SOURCE = """\
field second: f32[]
field first: f32[]
func read_second(i: u32) -> f32:
    return second[i]
func contribution(i: u32) -> f32:
    return first[i] + read_second(i)
kernel helper_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of contribution(i)
"""

FORWARD_HELPER_SOURCE = """\
field values: f32[]
func first(i: u32) -> f32:
    return second(i)
func second(i: u32) -> f32:
    return values[i]
kernel forward_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of first(i)
"""

REVERSE_HELPER_SOURCE = FORWARD_HELPER_SOURCE.replace(
    "func first(i: u32) -> f32:\n    return second(i)\nfunc second(i: u32) -> f32:\n    return values[i]",
    "func second(i: u32) -> f32:\n    return values[i]\nfunc first(i: u32) -> f32:\n    return second(i)",
)

DIAMOND_HELPER_SOURCE = """\
field a: f32[]
field b: f32[]
field c: f32[]
field d: f32[]
func first(i: u32) -> f32:
    return left(i) + d[i] + right(i)
func right(i: u32) -> f32:
    return leaf_a(i) + leaf_b(i)
func leaf_b(i: u32) -> f32:
    return b[i]
func left(i: u32) -> f32:
    return c[i] + leaf_a(i)
func leaf_a(i: u32) -> f32:
    return a[i]
kernel diamond_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of first(i)
"""

DIAMOND_PERMUTED_SOURCE = """\
field a: f32[]
field b: f32[]
field c: f32[]
field d: f32[]
func leaf_a(i: u32) -> f32:
    return a[i]
func left(i: u32) -> f32:
    return c[i] + leaf_a(i)
func leaf_b(i: u32) -> f32:
    return b[i]
func right(i: u32) -> f32:
    return leaf_a(i) + leaf_b(i)
func first(i: u32) -> f32:
    return left(i) + d[i] + right(i)
kernel diamond_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of first(i)
"""

DEEP_HELPER_SOURCE = """\
field a: f32[]
field b: f32[]
field c: f32[]
field d: f32[]
func first(i: u32) -> f32:
    return d[i] + second(i)
func second(i: u32) -> f32:
    return c[i] + third(i)
func third(i: u32) -> f32:
    return b[i] + fourth(i)
func fourth(i: u32) -> f32:
    return a[i]
kernel deep_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of first(i)
"""


def _assert_frozen_backend_neutral(value: object) -> None:
    if isinstance(value, tuple):
        for item in value:
            _assert_frozen_backend_neutral(item)
        return
    if not is_dataclass(value):
        return
    assert not hasattr(value, "__dict__")
    assert not type(value).__module__.endswith("ast_nodes")
    assert "codegen" not in type(value).__module__
    record_fields = fields(value)
    if record_fields:
        field = record_fields[0]
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(value, field.name, getattr(value, field.name))
    for field in record_fields:
        _assert_frozen_backend_neutral(getattr(value, field.name))


def _ids(value: object) -> tuple[tuple[str, str], ...]:
    found: list[tuple[str, str]] = []

    def walk(item: object) -> None:
        if isinstance(item, tuple):
            for child in item:
                walk(child)
        elif is_dataclass(item):
            if type(item).__name__ in {"ScopeId", "NodeId", "SymbolId", "ResourceId"}:
                found.append((type(item).__name__, item.value))
                return
            for field in fields(item):
                walk(getattr(item, field.name))

    walk(value)
    return tuple(found)


def _origins(value: object) -> tuple[Origin, ...]:
    found = []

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


def test_scene_bounds_reduce_lowers_to_immutable_deterministic_capability_separated_ir():
    syntax = parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")
    first = lower_reduce_module(syntax)
    second = lower_reduce_module(
        parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")
    )

    assert first.capabilities == ("poc0", "reduce_region_unordered_v1")
    assert [resource.display_name for resource in first.resources] == [
        "positions",
        "bounds_min",
        "bounds_max",
    ]
    assert [resource.kind for resource in first.resources] == [
        ResourceKind.FIELD,
        ResourceKind.REDUCTION_RESULT,
        ResourceKind.REDUCTION_RESULT,
    ]
    assert [resource.type.element for resource in first.resources] == [VEC4, VEC3, VEC3]

    assert len(first.entries) == 1
    entry = first.entries[0]
    assert len(entry.body) == 1 and type(entry.body[0]) is ReduceRegion
    assert not any(isinstance(operation, (LegacyFold, ParallelFor)) for operation in entry.body)
    region = entry.body[0]
    assert region.scope_kind is ReductionScope.DISPATCH
    assert region.ordering is ReductionOrder.UNORDERED
    assert region.initialization is ReductionInitialization.HOST_PER_DISPATCH
    assert region.synchronization is ReductionSynchronization.ATOMIC
    assert region.count.type == I32 and isinstance(region.count, ValueRef)
    assert region.index.type == U32 and region.index.display_name == "i"

    by_id = {resource.id: resource.display_name for resource in first.resources}
    expected_order = ["positions", "bounds_min", "bounds_max"]
    assert [by_id[resource] for resource in entry.resource_order] == expected_order
    assert [by_id[resource] for resource in region.resource_order] == expected_order
    assert [(by_id[effect.resource], effect.mode) for effect in entry.effects] == [
        ("positions", AccessMode.READ),
        ("bounds_min", AccessMode.READWRITE),
        ("bounds_max", AccessMode.READWRITE),
    ]
    assert region.effects == entry.effects

    assert [output.operator for output in region.outputs] == [
        ReductionOperator.MIN,
        ReductionOperator.MAX,
    ]
    assert [output.identity.lanes for output in region.outputs] == [
        ("+inf", "+inf", "+inf"),
        ("-inf", "-inf", "-inf"),
    ]
    assert all(output.identity.type == VEC3 and output.type == VEC3 for output in region.outputs)
    assert [by_id[output.resource] for output in region.outputs] == ["bounds_min", "bounds_max"]

    minimum, maximum = (output.value for output in region.outputs)
    assert isinstance(minimum, Binary) and minimum.operator == "-" and minimum.type == VEC3
    assert isinstance(maximum, Binary) and maximum.operator == "+" and maximum.type == VEC3
    for value in (minimum, maximum):
        assert isinstance(value.left, Swizzle) and value.left.type == VEC3
        assert isinstance(value.left.base, Load) and value.left.base.type == VEC4
        assert isinstance(value.left.base.index, ValueRef) and value.left.base.index.type == U32
        assert isinstance(value.right, Swizzle) and value.right.type == F32
        assert isinstance(value.right.base, Load) and value.right.base.type == VEC4
        assert isinstance(value.right.base.index, ValueRef) and value.right.base.index.type == U32

    source_origins = [first.origin, entry.origin, region.origin]
    source_origins.extend(resource.origin for resource in first.resources)
    source_origins.extend(output.origin for output in region.outputs)
    assert all(origin.kind is OriginKind.SOURCE for origin in source_origins)
    assert all(origin.source_id == "scene-bounds.rfrk" for origin in source_origins)
    assert [(resource.display_name, resource.origin.line) for resource in first.resources] == [
        ("positions", 1),
        ("bounds_min", 4),
        ("bounds_max", 5),
    ]
    assert (entry.origin.line, region.origin.line) == (2, 3)
    assert [output.origin.line for output in region.outputs] == [4, 5]

    _assert_frozen_backend_neutral(first)
    assert [resource.id.value for resource in first.resources] == ["r0", "r1", "r2"]
    assert [scope.id.value for scope in first.scopes] == ["q0", "q1"]
    assert [entry.parameters[0].id.value, region.index.id.value] == ["s0", "s1"]
    assert tuple(dict.fromkeys(value for kind, value in _ids(first) if kind == "NodeId")) == tuple(
        f"n{index}" for index in range(16)
    )
    assert _ids(first) == _ids(second)
    first_dump = dump_module(first)
    second_dump = dump_module(second)
    assert first_dump.encode("utf-8") == second_dump.encode("utf-8")
    assert '"kind":"ReduceRegion"' in first_dump
    assert "LegacyFold" not in first_dump
    assert "ReduceSyntax" not in first_dump
    assert "ast_nodes" not in first_dump and "codegen" not in first_dump

    poc0 = lower_module(
        parse(POC0_PARALLEL.read_text(encoding="utf-8")), source_id="parallel_for.rfrk"
    )
    assert poc0.capabilities == ("poc0", "legacy_fold")
    assert isinstance(poc0.entries[0].body[0], ParallelFor)
    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(first, entry)


def test_reduce_validation_accepts_canonical_scalar_and_scene_bounds_and_dump_validates():
    scalar = lower_reduce_module(parse_reduce_v1(SCALAR_SOURCE, source_id="scalar-add.rfrk"))
    scene_bounds = lower_reduce_module(
        parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")
    )

    assert validate_module(scalar) == ()
    assert validate_module(scene_bounds) == ()
    assert '"kind":"ReduceRegion"' in dump_module(scene_bounds)

    forged = replace(scene_bounds, capabilities=("poc0", "reduce_region_unordered_v1", "extra"))
    with pytest.raises(IRDumpError, match="IR006: unsupported TypedIR capability set"):
        dump_module(forged)


def test_reduce_validation_recomputes_region_resource_order_instead_of_trusting_summary():
    module = lower_reduce_module(
        parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")
    )
    entry = module.entries[0]
    region = entry.body[0]
    forged_region = replace(region, resource_order=tuple(reversed(region.resource_order)))
    forged_entry = replace(entry, body=(forged_region,))
    forged = replace(module, entries=(forged_entry,))

    diagnostics = validate_module(forged)
    assert diagnostics
    assert any(d.code == "IR061" and "region" in d.message for d in diagnostics)


def test_reduce_validation_rejects_independent_forged_contract_attacks():
    module = lower_reduce_module(
        parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")
    )
    entry = module.entries[0]
    region = entry.body[0]
    output = region.outputs[0]
    field, result = module.resources[0], module.resources[1]

    def with_region(changed):
        return replace(module, entries=(replace(entry, body=(changed,)),))

    def with_output(changed):
        return with_region(replace(region, outputs=(changed, region.outputs[1])))

    attacks = {
        "profile": replace(module, capabilities=("poc0", "reduce_region_unordered_v1", "extra")),
        "field-kind": replace(module, resources=(replace(field, kind=ResourceKind.REDUCTION_RESULT),) + module.resources[1:]),
        "field-type": replace(module, resources=(replace(field, type=buffer_type(F32)),) + module.resources[1:]),
        "result-kind": replace(module, resources=(field, replace(result, kind=ResourceKind.FIELD)) + module.resources[2:]),
        "output-resource": with_output(replace(output, resource=field.id)),
        "output-type": with_output(replace(output, type=F32)),
        "output-operator": with_output(replace(output, operator=ReductionOperator.ADD)),
        "output-identity": with_output(replace(output, identity=ReductionIdentity(VEC3, ("+inf",)))),
        "output-value": with_output(replace(output, value=replace(output.value, type=F32))),
        "region-count": with_region(replace(region, count=replace(region.count, type=F32))),
        "region-index-type": with_region(replace(region, index=replace(region.index, type=I32))),
        "region-index-scope": with_region(replace(region, index=replace(region.index, scope=entry.scope))),
        "region-scope": with_region(replace(region, scope=region.body_scope)),
        "region-order": with_region(replace(region, ordering="ordered")),
        "region-init": with_region(replace(region, initialization="device")),
        "region-sync": with_region(replace(region, synchronization="barrier")),
        "region-effects": with_region(replace(region, effects=())),
        "region-resource-order": with_region(replace(region, resource_order=tuple(reversed(region.resource_order)))),
        "entry-effects": replace(module, entries=(replace(entry, effects=()),)),
        "entry-order": replace(module, entries=(replace(entry, resource_order=()),)),
        "entry-protocol": replace(module, entries=(replace(entry, protocol=ComputeProtocol(entry.parameters[0].id, (1, 1, 1))),)),
        "entry-body-order": replace(module, entries=(replace(entry, body=(region, region)),)),
        "duplicate-resource-id": replace(module, resources=(field, replace(result, id=field.id)) + module.resources[2:]),
        "bad-origin": replace(module, origin=replace(module.origin, line=-1)),
        "mixed-legacy": replace(
            module,
            entries=(replace(entry, body=(
                region,
                LegacyFold(region.id, region.origin, region.scope, result.id, output.value,
                           (Effect(result.id, AccessMode.WRITE),)),
            )),),
        ),
    }

    missed = [name for name, forged in attacks.items() if validate_module(forged) == ()]
    assert missed == []


def test_reduce_helpers_are_read_only_transitive_and_preserve_first_reference_order():
    syntax = parse_reduce_v1(HELPER_SOURCE, source_id="helpers.rfrk")
    module = lower_reduce_module(syntax)

    assert [function.display_name for function in module.functions] == [
        "read_second", "contribution"
    ]
    value = module.entries[0].body[0].outputs[0].value
    assert isinstance(value, Call)
    by_id = {resource.id: resource.display_name for resource in module.resources}
    assert [by_id[x] for x in module.entries[0].resource_order] == [
        "first", "second", "result"
    ]
    assert validate_module(module) == ()

    forbidden = HELPER_SOURCE.replace("return second[i]", "return result[i]")
    with pytest.raises(ReduceFrontendError, match="RDX007: line 4: reduction result 'result' cannot be referenced through helper 'read_second'"):
        parse_reduce_v1(forbidden, source_id="helpers.rfrk")
    writing = HELPER_SOURCE.replace("return second[i]", "second[i] = 0.0\n    return second[i]")
    with pytest.raises(ReduceFrontendError, match="RDX007: line 4: reduce helpers must be transitively read-only"):
        parse_reduce_v1(writing, source_id="helpers.rfrk")
    recursive = HELPER_SOURCE.replace("return second[i]", "return read_second(i)")
    with pytest.raises(ReduceFrontendError, match="RDX007: line 3: recursive reduce helper cycle: read_second -> read_second"):
        parse_reduce_v1(recursive, source_id="helpers.rfrk")


def test_forward_declared_read_only_helper_parses_lowers_validates_dumps_and_compiles(tmp_path: Path):
    syntax = parse_reduce_v1(FORWARD_HELPER_SOURCE, source_id="forward-helper.rfrk")
    module = lower_reduce_module(syntax)
    by_id = {resource.id: resource.display_name for resource in module.resources}

    assert [function.display_name for function in module.functions] == ["first", "second"]
    assert [function.id.value for function in module.functions] == ["f0", "f1"]
    assert [[by_id[effect.resource] for effect in function.effects] for function in module.functions] == [
        ["values"], ["values"]
    ]
    assert [by_id[resource] for resource in module.entries[0].resource_order] == ["values", "result"]
    diagnostics = validate_module(module)
    assert not {diagnostic.code for diagnostic in diagnostics} & {"IR060", "IR061", "IR062"}
    assert diagnostics == ()
    assert dump_module(module) == dump_module(
        lower_reduce_module(parse_reduce_v1(FORWARD_HELPER_SOURCE, source_id="forward-helper.rfrk"))
    )
    artifact = compile_reduce_v1(
        FORWARD_HELPER_SOURCE, source_id="forward-helper.rfrk", workdir=tmp_path / "forward"
    )
    assert artifact.spirv and artifact.typed_ir_dump == dump_module(module)


@pytest.mark.parametrize(
    ("case", "source", "expected_entry_reads"),
    (
        ("reverse", REVERSE_HELPER_SOURCE, ("values",)),
        ("diamond", DIAMOND_HELPER_SOURCE, ("c", "a", "d", "b")),
        ("diamond-permuted", DIAMOND_PERMUTED_SOURCE, ("c", "a", "d", "b")),
        ("deep", DEEP_HELPER_SOURCE, ("d", "c", "b", "a")),
    ),
)
def test_acyclic_helper_graphs_are_declaration_order_independent_and_deterministic(
    tmp_path: Path, case: str, source: str, expected_entry_reads: tuple[str, ...]
):
    source_id = f"graphs/{case}.rfrk"
    syntax = parse_reduce_v1(source, source_id=source_id)
    module = lower_reduce_module(syntax)
    duplicate = lower_reduce_module(parse_reduce_v1(source, source_id=source_id))
    by_id = {resource.id: resource.display_name for resource in module.resources}
    expected_order = expected_entry_reads + ("result",)

    assert validate_module(module) == ()
    assert dump_module(module) == dump_module(duplicate)
    assert [function.id.value for function in module.functions] == [
        f"f{index}" for index in range(len(module.functions))
    ]
    assert [function.display_name for function in module.functions] == [
        function.logical_name for function in syntax.functions
    ]
    assert tuple(by_id[resource] for resource in module.entries[0].resource_order) == expected_order
    assert tuple(by_id[effect.resource] for effect in module.entries[0].effects) == expected_order
    assert not {
        diagnostic.code for diagnostic in validate_module(module)
    } & {"IR060", "IR061", "IR062"}
    artifact = compile_reduce_v1(source, source_id=source_id, workdir=tmp_path / case)
    assert artifact.spirv and artifact.typed_ir_dump == dump_module(module)

    if case.startswith("diamond"):
        summaries = {
            function.display_name: tuple(by_id[resource] for resource in function.resource_order)
            for function in module.functions
        }
        assert summaries == {
            "first": ("c", "a", "d", "b"),
            "right": ("a", "b"),
            "leaf_b": ("b",),
            "left": ("c", "a"),
            "leaf_a": ("a",),
        }


def test_reduce_lowering_preserves_exact_lines_without_fabricating_source_columns():
    module = lower_reduce_module(
        parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="origins/scene-bounds.rfrk")
    )
    origins = _origins(module)

    assert origins
    assert all(origin.kind is OriginKind.SOURCE for origin in origins)
    assert all(origin.source_id == "origins/scene-bounds.rfrk" for origin in origins)
    assert all(type(origin.line) is int and 1 <= origin.line <= 5 for origin in origins)
    assert {origin.line for origin in origins} == {1, 2, 3, 4, 5}
    assert {origin.column for origin in origins} == {None}
    assert validate_module(module) == ()


@pytest.mark.parametrize(
    "origin",
    (
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", None, None),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", True, None),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", "1", None),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", -1, None),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", 1, True),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", 1, "1"),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", 1, -1),
        Origin(OriginKind.SOURCE, "origin-attacks.rfrk", None, 1),
        Origin(OriginKind.SOURCE, "other.rfrk", 1, None),
        Origin(OriginKind.UNKNOWN, "origin-attacks.rfrk", None, None),
        Origin(OriginKind.UNKNOWN, None, 1, None),
        Origin(OriginKind.UNKNOWN, None, None, 1),
        Origin(OriginKind.SYNTHETIC, "other.rfrk", None, None),
        Origin(OriginKind.SYNTHETIC, "origin-attacks.rfrk", 1, None),
        Origin(OriginKind.SYNTHETIC, "origin-attacks.rfrk", None, 1),
    ),
)
def test_origin_validator_fails_closed_on_partial_coordinate_attacks(origin: Origin):
    module = lower_reduce_module(
        parse_reduce_v1(SCALAR_SOURCE, source_id="origin-attacks.rfrk")
    )
    assert validate_module(replace(module, origin=origin))


@pytest.mark.parametrize("column", (0, 1, 37))
def test_origin_validator_accepts_exact_source_columns_and_poc0_columns_remain_exact(column: int):
    module = lower_reduce_module(
        parse_reduce_v1(SCALAR_SOURCE, source_id="exact-column.rfrk")
    )
    assert validate_module(
        replace(module, origin=Origin(OriginKind.SOURCE, "exact-column.rfrk", 0, column))
    ) == ()

    poc0 = lower_module(
        parse(POC0_PARALLEL.read_text(encoding="utf-8")), source_id="parallel_for.rfrk"
    )
    assert validate_module(poc0) == ()
    assert validate_module(
        replace(poc0, origin=Origin(OriginKind.SOURCE, "parallel_for.rfrk", 0, column))
    ) == ()
