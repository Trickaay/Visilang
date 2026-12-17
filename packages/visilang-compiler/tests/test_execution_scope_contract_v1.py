"""ExecutionScope Contract Slice 1: exact private annotation syntax and placement."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    ExecutionScopeDiagnosticV1,
    ExecutionScopeFrontendErrorV1,
    ExecutionScopeSyntaxV1,
    parse_execution_scope_contract_v1,
)


SOURCE_ID = "execution-scope/canonical-v1.rfrk"
MORTON = CANONICAL_MORTON_SHADOW_SOURCE_V1
RADIX = CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1


def _diagnostic(source: object, *, source_id: object = SOURCE_ID) -> ExecutionScopeDiagnosticV1:
    with pytest.raises(ExecutionScopeFrontendErrorV1) as caught:
        parse_execution_scope_contract_v1(source, source_id=source_id)  # type: ignore[arg-type]
    assert len(caught.value.diagnostics) == 1
    diagnostic = caught.value.diagnostics[0]
    assert type(diagnostic) is ExecutionScopeDiagnosticV1
    assert diagnostic.column is None
    return diagnostic


def _assert_frozen_slotted(value: object) -> None:
    if isinstance(value, tuple):
        for item in value:
            _assert_frozen_slotted(item)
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
        _assert_frozen_slotted(getattr(value, field.name))


def test_canonical_morton_shadow_has_one_top_level_dispatch_and_exact_u32_index_origin():
    syntax = parse_execution_scope_contract_v1(MORTON, source_id=SOURCE_ID)
    assert type(syntax) is ExecutionScopeSyntaxV1
    assert (syntax.source_id, syntax.profile) == (SOURCE_ID, ("poc0", "execution_scope_v1"))
    assert syntax.origin.as_tuple() == ("source", SOURCE_ID, 1, None)
    assert len(syntax.entries) == 1
    entry = syntax.entries[0]
    assert (entry.name, entry.stage, entry.origin.as_tuple()) == (
        "morton_encode", "compute", ("source", SOURCE_ID, 12, None)
    )
    assert tuple((p.name, p.type) for p in entry.parameters) == (
        ("n", "u32"), ("scene_min", "vec3"), ("scene_scale", "f32")
    )
    loop = entry.dispatch
    assert (loop.kind, loop.index_name, loop.index_type, loop.count, loop.count_kind) == (
        "dispatch", "i", "u32", "n", "parameter"
    )
    assert loop.origin.as_tuple() == ("source", SOURCE_ID, 13, None)
    assert loop.loop_origin.as_tuple() == ("source", SOURCE_ID, 14, None)
    assert loop.children == ()
    _assert_frozen_slotted(syntax)


def test_canonical_radix_shadow_has_dispatch_and_four_lexical_serial_loops():
    syntax = parse_execution_scope_contract_v1(RADIX, source_id=SOURCE_ID)
    entry = syntax.entries[0]
    assert (entry.name, tuple((p.name, p.type) for p in entry.parameters)) == (
        "radix_sort_pass", (("one", "u32"), ("n", "u32"), ("shift", "u32"))
    )
    dispatch = entry.dispatch
    assert (dispatch.kind, dispatch.index_name, dispatch.index_type, dispatch.count) == (
        "dispatch", "pass", "u32", "one"
    )
    assert dispatch.origin.as_tuple() == ("source", SOURCE_ID, 9, None)
    assert tuple((loop.kind, loop.index_name, loop.index_type, loop.count, loop.count_kind) for loop in dispatch.children) == (
        ("serial", "clear_bin", "u32", "256", "literal"),
        ("serial", "item", "u32", "n", "parameter"),
        ("serial", "prefix_bin", "u32", "256", "literal"),
        ("serial", "scatter_item", "u32", "n", "parameter"),
    )
    assert tuple(loop.origin.line for loop in dispatch.children) == (11, 14, 19, 24)
    assert all(loop.origin.column is None and loop.loop_origin.column is None for loop in (dispatch, *dispatch.children))
    _assert_frozen_slotted(syntax)


@pytest.mark.parametrize("source", (None, b"source", ""))
def test_es001_rejects_non_string_empty_or_malformed_source(source: object):
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES001", None)


@pytest.mark.parametrize("source_id", (None, b"id", "", "/absolute.rfrk", "C:/absolute.rfrk", "../escape.rfrk", "a/../b", "bad\x00id"))
def test_es001_rejects_unstable_source_ids(source_id: object):
    diagnostic = _diagnostic(MORTON, source_id=source_id)
    assert (diagnostic.code, diagnostic.line) == ("ES001", None)


@pytest.mark.parametrize("replacement", ("@dispatch()", "@serial(256)", "@unknown", "@dispatch trailing"))
def test_es001_rejects_malformed_or_unknown_annotations(replacement: str):
    diagnostic = _diagnostic(MORTON.replace("@dispatch", replacement, 1))
    assert (diagnostic.code, diagnostic.line) == ("ES001", 13)


@pytest.mark.parametrize("separator", ("\n", "    # detached\n", "    x = 0u\n"))
def test_es002_requires_immediate_annotation_loop_attachment(separator: str):
    diagnostic = _diagnostic(MORTON.replace("    @dispatch\n", "    @dispatch\n" + separator, 1))
    assert (diagnostic.code, diagnostic.line) == ("ES002", 13)


def test_es003_rejects_every_unannotated_loop_in_explicit_entry():
    diagnostic = _diagnostic(RADIX.replace("        @serial\n        for item", "        for item", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES003", 14)


def test_unannotated_helper_loop_is_not_entry_execution_syntax():
    source = MORTON.replace(
        "    v = (v * 0x00010001) & 0xFF0000FF\n",
        "    for helper_i in range(1):\n        v = (v * 0x00010001) & 0xFF0000FF\n",
        1,
    )
    syntax = parse_execution_scope_contract_v1(source, source_id=SOURCE_ID)
    assert syntax.entries[0].dispatch.loop_origin.line == 15


@pytest.mark.parametrize(
    "source, line",
    (
        (MORTON.replace("    @dispatch\n", "    x = 0u\n    @dispatch\n", 1), 13),
        (MORTON.replace("        prim_index[i] = i\n", "        prim_index[i] = i\n    x = 0u\n", 1), 21),
        (MORTON + "\nkernel second(n: u32):\n    @dispatch\n    for j in range(n):\n        x = j\n", 22),
        (MORTON.replace("field prim_index: u32[]\n", "field prim_index: u32[]\nx = 0u\n", 1), 4),
    ),
)
def test_es004_requires_declarations_first_one_entry_and_dispatch_as_sole_root(source: str, line: int):
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES004", line)


@pytest.mark.parametrize(
    "source, line",
    (
        (RADIX.replace("        @serial\n", "        @dispatch\n", 1), 11),
        (MORTON.replace("    @dispatch\n    for i in range(n):", "    if n > 0u:\n        @dispatch\n        for i in range(n):", 1), 14),
        (MORTON.replace("func expand_bits(v: u32) -> u32:\n", "func expand_bits(v: u32) -> u32:\n    @serial\n    for q in range(1):\n        v = v\n", 1), 6),
        (MORTON.replace("kernel morton_encode", "shader morton_encode", 1), 13),
    ),
)
def test_es005_rejects_nested_conditional_dispatch_and_annotations_in_helpers_or_fragments(source: str, line: int):
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES005", line)


def test_es006_rejects_serial_without_dispatch_invocation_context():
    source = "kernel bad(n: u32):\n    @serial\n    for i in range(n):\n        x = i\n"
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES006", 2)


@pytest.mark.parametrize(
    "count",
    ("n + 1", "u32(n)", "values[0]", "count()", "local_count", "true", "-1", "1u", "01", "4294967296"),
)
def test_es007_rejects_dispatch_count_expressions_casts_loads_calls_locals_bools_signed_or_literals(count: str):
    diagnostic = _diagnostic(MORTON.replace("range(n)", f"range({count})", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES007", 14)


@pytest.mark.parametrize("type_name", ("i32", "bool", "f32"))
def test_es007_requires_exact_u32_count_parameters(type_name: str):
    diagnostic = _diagnostic(MORTON.replace("kernel morton_encode(n: u32", f"kernel morton_encode(n: {type_name}", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES007", 14)


@pytest.mark.parametrize("count", ("n + 1", "u32(n)", "hist[0]", "count()", "sum", "false", "-1", "256u", "0256", "4294967296"))
def test_es007_rejects_non_direct_serial_count_forms(count: str):
    diagnostic = _diagnostic(RADIX.replace("range(256)", f"range({count})", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES007", 12)


@pytest.mark.parametrize(
    "source, line",
    (
        (MORTON.replace("for i in range(n)", "for n in range(n)", 1), 14),
        (MORTON.replace("for i in range(n)", "for morton in range(n)", 1), 14),
        (RADIX.replace("for item in range(n)", "for pass in range(n)", 1), 15),
        (RADIX.replace("for prefix_bin in range(256)", "for item in range(256)", 1), 20),
        (RADIX.replace("for prefix_bin in range(256)", "for sum in range(256)", 1), 20),
    ),
)
def test_es008_rejects_parameter_resource_outer_and_prior_live_index_shadowing(source: str, line: int):
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES008", line)


@pytest.mark.parametrize("annotation", ("@parallel", "@invocation", "@workgroup"))
def test_es009_rejects_unsupported_execution_annotations(annotation: str):
    diagnostic = _diagnostic(MORTON.replace("@dispatch", annotation, 1))
    assert (diagnostic.code, diagnostic.line) == ("ES009", 13)


def test_es010_rejects_mixed_legacy_implicit_and_explicit_execution_semantics():
    diagnostic = _diagnostic(MORTON.replace("    @dispatch\n    for", "    @dispatch\n    parallel for", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES010", 14)


def test_es010_rejects_explicit_entry_mixed_with_legacy_implicit_entry():
    source = MORTON + "\nkernel legacy(n: u32):\n    for j in range(n):\n        x = j\n"
    diagnostic = _diagnostic(source)
    assert (diagnostic.code, diagnostic.line) == ("ES010", 23)


@pytest.mark.parametrize("statement", ("break", "continue", "return", "return i"))
def test_es011_rejects_loop_control_that_changes_exact_cardinality(statement: str):
    diagnostic = _diagnostic(MORTON.replace("        p =", f"        {statement}\n        p =", 1))
    assert (diagnostic.code, diagnostic.line) == ("ES011", 15)


def test_parser_diagnostics_remain_single_frozen_slotted_deterministic_es001_through_es011():
    attacks = (
        MORTON.replace("@dispatch", "@unknown", 1),
        MORTON.replace("    @dispatch\n", "    @dispatch\n\n", 1),
        RADIX.replace("        @serial\n", "", 1),
        MORTON.replace("    @dispatch\n", "    x = 0u\n    @dispatch\n", 1),
        RADIX.replace("        @serial\n", "        @dispatch\n", 1),
        "kernel bad(n: u32):\n    @serial\n    for i in range(n):\n        x = i\n",
        MORTON.replace("range(n)", "range(n + 1)", 1),
        MORTON.replace("for i", "for n", 1),
        MORTON.replace("@dispatch", "@workgroup", 1),
        MORTON.replace("    @dispatch\n    for", "    @dispatch\n    parallel for", 1),
        MORTON.replace("        p =", "        break\n        p =", 1),
    )
    first = tuple(_diagnostic(source) for source in attacks)
    second = tuple(_diagnostic(source) for source in attacks)
    assert first == second
    assert tuple(d.code for d in first) == tuple(f"ES{i:03d}" for i in range(1, 12))
    _assert_frozen_slotted(first)
