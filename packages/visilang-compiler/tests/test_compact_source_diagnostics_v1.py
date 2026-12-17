from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.compact_frontend import (
    CompactDiagnostic,
    CompactFrontendError,
    parse_compact_v1,
)


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""


def _replace(old: str, new: str) -> str:
    assert old in SOURCE
    return SOURCE.replace(old, new)


def _codes(source: object = SOURCE, *, source_id: object = "compact/canonical.rfrk") -> tuple[str, ...]:
    with pytest.raises(CompactFrontendError) as caught:
        parse_compact_v1(source, source_id=source_id)  # type: ignore[arg-type]
    diagnostics = caught.value.diagnostics
    assert type(diagnostics) is tuple
    assert diagnostics == caught.value.diagnostics
    assert all(type(item) is CompactDiagnostic for item in diagnostics)
    return tuple(item.code for item in diagnostics)


def test_compact_diagnostic_contract_is_frozen_slotted_and_deterministic() -> None:
    first = None
    for _ in range(3):
        with pytest.raises(CompactFrontendError) as caught:
            parse_compact_v1(_replace("predicate=nonzero_u32", "predicate=truthy"),
                             source_id="compact/canonical.rfrk")
        if first is None:
            first = caught.value.diagnostics
        assert caught.value.diagnostics == first
    assert first is not None and len(first) == 1
    diagnostic = first[0]
    assert is_dataclass(diagnostic) and not hasattr(diagnostic, "__dict__")
    assert tuple(field.name for field in fields(diagnostic)) == ("code", "message", "line")
    assert diagnostic.code == "CMP008" and type(diagnostic.message) is str and diagnostic.line == 7
    with pytest.raises((FrozenInstanceError, AttributeError)):
        diagnostic.code = "CMP999"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        diagnostic.extra = True  # type: ignore[attr-defined]
    assert str(CompactFrontendError(first)) == (
        "CMP008: line 7: Compact-v1 requires type=u32 and predicate=nonzero_u32"
    )


def test_compact_frontend_accumulates_independent_diagnostics_in_reserved_code_order() -> None:
    attacked = SOURCE.replace("field occupancy: u32[]", "field occupancy: i32[]").replace(
        "input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source",
        "input=missing selector=missing output=missing result_count=missing count=other type=uint predicate=truthy scope=workgroup order=unordered",
    )
    with pytest.raises(CompactFrontendError) as caught:
        parse_compact_v1(attacked, source_id="compact/canonical.rfrk")
    assert tuple(item.code for item in caught.value.diagnostics) == (
        "CMP003", "CMP005", "CMP006", "CMP008", "CMP009"
    )


@pytest.mark.parametrize("source_id", ["/abs.rfrk", "\\abs.rfrk", "C:/abs.rfrk", "C:\\abs.rfrk",
                                      "compact/../escape.rfrk", "compact\\..\\escape.rfrk",
                                      "compact/zero\x00.rfrk", ""])
def test_cmp001_rejects_unstable_source_identifiers(source_id: str) -> None:
    assert _codes(source_id=source_id) == ("CMP001",)


@pytest.mark.parametrize("source", [None, b"source", ""])
def test_cmp001_rejects_non_exact_or_empty_source(source: object) -> None:
    assert _codes(source) == ("CMP001",)


@pytest.mark.parametrize("source", [
    _replace("field candidate_cell_ids", "fields candidate_cell_ids"),
    _replace("kernel fmm_leaf_active_cells_compact_v1", "entry fmm_leaf_active_cells_compact_v1"),
    _replace("    compact", "  compact"),
    _replace("    compact", "\tcompact"),
    _replace("input=candidate_cell_ids selector=occupancy", "selector=occupancy input=candidate_cell_ids"),
    _replace("count=count type=u32", "type=u32 count=count"),
    _replace("order=source", ""),
])
def test_cmp002_rejects_malformed_missing_reordered_words_and_indentation(source: str) -> None:
    assert _codes(source) == ("CMP002",)


@pytest.mark.parametrize("source", [
    _replace("field active_count: u32[]", ""),
    _replace("field active_count: u32[]", "field active_count: u32[]\nfield extra: u32[]"),
    _replace("field occupancy: u32[]", "field candidate_cell_ids: u32[]"),
    _replace("field occupancy: u32[]", "field selector: u32[]"),
    _replace("field occupancy: u32[]", "field occupancy: i32[]"),
    _replace("field occupancy: u32[]", "field occupancy: u32"),
    SOURCE.replace("field occupancy: u32[]\nfield active_cell_ids: u32[]",
                   "field active_cell_ids: u32[]\nfield occupancy: u32[]"),
])
def test_cmp003_rejects_wrong_field_cardinality_order_names_types_and_rank(source: str) -> None:
    assert _codes(source) == ("CMP003",)


@pytest.mark.parametrize("source", [
    _replace("kernel fmm_leaf_active_cells_compact_v1(count: u32):", "function helper(count: u32):"),
    SOURCE + "\nkernel second(count: u32):\n    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source\n",
    _replace("    compact", "    helper()\n    compact"),
    _replace("    compact", "    for i in count:\n        store active_cell_ids[i] = candidate_cell_ids[i]\n    compact"),
    _replace("    compact", "    scan exclusive\n    compact"),
    _replace("    compact", "    reduce unordered\n    compact"),
    _replace("    compact", "    atomic_add active_count[0], 1u\n    compact"),
    _replace("    compact", "    barrier\n    compact"),
])
def test_cmp004_rejects_wrong_or_multiple_entries_and_forbidden_constructs(source: str) -> None:
    assert _codes(source) == ("CMP004",)


@pytest.mark.parametrize("source", [
    _replace("count=count", "count=4"),
    _replace("count=count", "count=count+1"),
    _replace("(count: u32)", "(count: u32, other: u32)"),
    _replace("fmm_leaf_active_cells_compact_v1(count: u32)",
             "fmm_leaf_active_cells_compact_v1(count: i32)"),
    _replace("count=count", "count=other"),
])
def test_cmp005_rejects_nonsole_nondirect_wrong_type_or_mismatched_count(source: str) -> None:
    assert _codes(source) == ("CMP005",)


@pytest.mark.parametrize("source", [
    _replace("input=candidate_cell_ids", "input=missing"),
    _replace("selector=occupancy", "selector=missing"),
    _replace("output=active_cell_ids", "output=missing"),
    _replace("result_count=active_count", "result_count=missing"),
    _replace("selector=occupancy", "selector=candidate_cell_ids"),
    _replace("output=active_cell_ids", "output=candidate_cell_ids"),
])
def test_cmp006_rejects_undeclared_or_non_distinct_resource_roles(source: str) -> None:
    assert _codes(source) == ("CMP006",)


@pytest.mark.parametrize("source", [
    _replace("    compact", "    compact_v1"),
    _replace("    compact", "    scan"),
    _replace("    compact", "    reduce"),
])
def test_cmp007_rejects_alternate_primitive_spelling(source: str) -> None:
    assert _codes(source) == ("CMP007",)


@pytest.mark.parametrize("source", [
    _replace("type=u32", "type=uint"),
    _replace("predicate=nonzero_u32", "predicate=truthy"),
    _replace("predicate=nonzero_u32", "predicate=nonzero"),
])
def test_cmp008_rejects_alternate_type_or_predicate_spelling(source: str) -> None:
    assert _codes(source) == ("CMP008",)


@pytest.mark.parametrize("source", [
    _replace("scope=dispatch", "scope=workgroup"),
    _replace("order=source", "order=unordered"),
    _replace("order=source", "order=stable"),
])
def test_cmp009_rejects_wrong_execution_contract(source: str) -> None:
    assert _codes(source) == ("CMP009",)


def test_canonical_compact_source_behavior_remains_unchanged() -> None:
    syntax = parse_compact_v1(SOURCE, source_id="compact/canonical.rfrk")
    assert syntax.profile == ("poc0", "compact_region_u32_nonzero_v1")
    assert syntax.entries[0].statement.predicate == "nonzero_u32"
