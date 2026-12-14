from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.parser import ParseError, parse
from relativity_kernel_dsl.reduce_frontend import (
    ReduceDiagnostic,
    ReduceFrontendError,
    parse_reduce_v1,
)


SOURCE = """\
kernel scalar_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of values[i]
"""

SCENE_BOUNDS_SOURCE = """\
field positions: vec4[]
kernel scene_bounds_reduce_v1(n: i32):
    reduce i in range(n) ordering=unordered:
        bounds_min: vec3 = min(identity=vec3(+inf, +inf, +inf)) of positions[i].xyz - positions[i].w
        bounds_max: vec3 = max(identity=vec3(-inf, -inf, -inf)) of positions[i].xyz + positions[i].w
"""


def _assert_recursively_frozen_and_slotted(value: object) -> None:
    if isinstance(value, tuple):
        for item in value:
            _assert_recursively_frozen_and_slotted(item)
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
        _assert_recursively_frozen_and_slotted(getattr(value, field.name))


def test_parse_reduce_v1_scalar_add_tracer_is_versioned_immutable_and_legacy_rejected():
    syntax = parse_reduce_v1(SOURCE, source_id="scalar-add.rfrk")

    assert syntax.source_id == "scalar-add.rfrk"
    assert syntax.profile == ("poc0", "reduce_region_unordered_v1")
    assert len(syntax.entries) == 1

    entry = syntax.entries[0]
    assert (entry.logical_name, entry.line) == ("scalar_sum", 1)
    assert [(param.name, param.type) for param in entry.parameters] == [("n", "i32")]

    region = entry.region
    assert (region.logical_name, region.line) == ("scalar_sum.reduce", 2)
    assert region.index_name == "i"
    assert region.ordering == "unordered"
    assert region.count.name == "n"
    assert len(region.clauses) == 1

    clause = region.clauses[0]
    assert (clause.logical_name, clause.line) == ("result", 3)
    assert (clause.result_type, clause.operator, clause.identity) == ("f32", "add", 0.0)
    assert clause.value.base.name == "values"
    assert clause.value.index.name == "i"

    _assert_recursively_frozen_and_slotted(syntax)

    with pytest.raises(ParseError):
        parse(SOURCE)


def test_parse_reduce_v1_scene_bounds_preserves_fields_clauses_identities_and_expressions():
    syntax = parse_reduce_v1(SCENE_BOUNDS_SOURCE, source_id="scene-bounds.rfrk")

    assert syntax.source_id == "scene-bounds.rfrk"
    assert syntax.profile == ("poc0", "reduce_region_unordered_v1")
    assert [(field.name, field.element_type, field.line) for field in syntax.fields] == [
        ("positions", "vec4", 1)
    ]

    assert len(syntax.entries) == 1
    entry = syntax.entries[0]
    assert (entry.logical_name, entry.line) == ("scene_bounds_reduce_v1", 2)
    assert [(param.name, param.type) for param in entry.parameters] == [("n", "i32")]

    region = entry.region
    assert (region.logical_name, region.line) == ("scene_bounds_reduce_v1.reduce", 3)
    assert (region.index_name, region.ordering, region.count.name) == ("i", "unordered", "n")
    assert [clause.logical_name for clause in region.clauses] == ["bounds_min", "bounds_max"]
    assert [clause.line for clause in region.clauses] == [4, 5]
    assert [(clause.result_type, clause.operator) for clause in region.clauses] == [
        ("vec3", "min"),
        ("vec3", "max"),
    ]
    assert region.clauses[0].identity.type == "vec3"
    assert region.clauses[0].identity.lanes == ("+inf", "+inf", "+inf")
    assert region.clauses[1].identity.type == "vec3"
    assert region.clauses[1].identity.lanes == ("-inf", "-inf", "-inf")

    minimum = region.clauses[0].value
    assert minimum.op == "-"
    assert minimum.left.attr == "xyz"
    assert minimum.left.base.base.name == "positions"
    assert minimum.left.base.index.name == "i"
    assert minimum.right.attr == "w"
    assert minimum.right.base.base.name == "positions"
    assert minimum.right.base.index.name == "i"

    maximum = region.clauses[1].value
    assert maximum.op == "+"
    assert maximum.left.attr == "xyz"
    assert maximum.left.base.base.name == "positions"
    assert maximum.left.base.index.name == "i"
    assert maximum.right.attr == "w"
    assert maximum.right.base.base.name == "positions"
    assert maximum.right.base.index.name == "i"

    _assert_recursively_frozen_and_slotted(syntax)


@pytest.mark.parametrize(
    ("source", "source_id", "expected"),
    [
        (SOURCE.replace("ordering=unordered", "ordering=ordered"), "bad.rfrk", ("RDX001", 2, "reduce region requires ordering=unordered")),
        (SOURCE.replace("range(n)", "range(n + 1)"), "bad.rfrk", ("RDX002", 2, "range count must be a direct i32/u32 entry parameter")),
        (SOURCE.replace("n: i32", "n: f32"), "bad.rfrk", ("RDX002", 2, "range count must be a direct i32/u32 entry parameter")),
        (SOURCE.replace("        result: f32 = add(identity=0.0) of values[i]\n", ""), "bad.rfrk", ("RDX003", 2, "reduce region requires 1-4 clauses")),
        (SOURCE.replace("result: f32", "result: i32"), "bad.rfrk", ("RDX004", 3, "unsupported reduction result type 'i32'")),
        (SOURCE.replace("add(identity=0.0)", "mul(identity=0.0)"), "bad.rfrk", ("RDX004", 3, "unsupported reduction operator 'mul'")),
        (SOURCE.replace("identity=0.0", "identity=-0.0"), "bad.rfrk", ("RDX005", 3, "add identity must be +0.0")),
        (SCENE_BOUNDS_SOURCE.replace("vec3(+inf, +inf, +inf)", "vec3(+inf, +inf)"), "bad.rfrk", ("RDX005", 4, "min identity must have 3 +inf lanes")),
        (SOURCE.replace("kernel scalar_sum", "field result: f32[]\nkernel scalar_sum"), "bad.rfrk", ("RDX006", 4, "result name 'result' collides with a field, parameter, or index")),
        (SOURCE.replace("values[i]", "result[i]"), "bad.rfrk", ("RDX007", 3, "reduction result 'result' cannot be referenced in a clause")),
        (SOURCE.replace("        result:", "        x = 1\n        result:"), "bad.rfrk", ("RDX008", 3, "reduce entry cannot mix ordinary statements with a region")),
        (SOURCE + SOURCE.replace("scalar_sum", "other_sum"), "bad.rfrk", ("RDX008", 4, "reduce-v1 source requires exactly one entry")),
        (SOURCE, "../bad.rfrk", ("RDX009", 1, "source_id must be a stable non-empty relative identifier")),
    ],
)
def test_reduce_v1_source_diagnostics_are_frozen_stable_and_exact(source, source_id, expected):
    with pytest.raises(ReduceFrontendError) as caught:
        parse_reduce_v1(source, source_id=source_id)

    diagnostic = caught.value.diagnostics[0]
    assert isinstance(diagnostic, ReduceDiagnostic)
    assert (diagnostic.code, diagnostic.line, diagnostic.message) == expected
    assert str(caught.value) == f"{expected[0]}: line {expected[1]}: {expected[2]}"
    _assert_recursively_frozen_and_slotted(diagnostic)
