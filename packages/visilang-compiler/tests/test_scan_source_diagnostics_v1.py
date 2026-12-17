from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.scan_frontend import (
    ScanDiagnostic,
    ScanFrontendError,
    parse_scan_v1,
)


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""


def _replace(old: str, new: str) -> str:
    assert old in SOURCE
    return SOURCE.replace(old, new)


def _codes(source: object = SOURCE, *, source_id: object = "scan/canonical.rfrk") -> tuple[str, ...]:
    with pytest.raises(ScanFrontendError) as caught:
        parse_scan_v1(source, source_id=source_id)  # type: ignore[arg-type]
    diagnostics = caught.value.diagnostics
    assert type(diagnostics) is tuple
    assert diagnostics == caught.value.diagnostics
    assert all(type(item) is ScanDiagnostic for item in diagnostics)
    return tuple(item.code for item in diagnostics)


def test_scan_diagnostic_contract_is_frozen_slotted_and_deterministic() -> None:
    first = None
    for _ in range(3):
        with pytest.raises(ScanFrontendError) as caught:
            parse_scan_v1(_replace("operator=add", "operator=plus"), source_id="scan/canonical.rfrk")
        if first is None:
            first = caught.value.diagnostics
        assert caught.value.diagnostics == first
    assert first is not None and len(first) == 1
    diagnostic = first[0]
    assert is_dataclass(diagnostic) and not hasattr(diagnostic, "__dict__")
    assert tuple(field.name for field in fields(diagnostic)) == ("code", "message", "line")
    assert diagnostic.code == "SCN008" and type(diagnostic.message) is str and diagnostic.line == 5
    with pytest.raises((FrozenInstanceError, AttributeError)):
        diagnostic.code = "SCN999"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        diagnostic.extra = True  # type: ignore[attr-defined]
    assert str(ScanFrontendError(first)) == "SCN008: line 5: Scan-v1 requires operator=add, type=u32, identity=0u"


def test_scan_frontend_accumulates_independent_diagnostics_in_reserved_code_order() -> None:
    attacked = SOURCE.replace("field hist: u32[]", "field hist: i32[]").replace(
        "scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch",
        "scan arbitrary input=missing output=missing count=other operator=plus type=uint identity=0 scope=workgroup",
    )
    first = None
    for _ in range(3):
        with pytest.raises(ScanFrontendError) as caught:
            parse_scan_v1(attacked, source_id="scan/canonical.rfrk")
        if first is None:
            first = caught.value.diagnostics
        assert caught.value.diagnostics == first
    assert tuple(item.code for item in first) == (
        "SCN003", "SCN005", "SCN006", "SCN007", "SCN008", "SCN009"
    )


@pytest.mark.parametrize("source_id", ["/abs.rfrk", "\\abs.rfrk", "C:/abs.rfrk", "C:\\abs.rfrk",
                                      "scan/../escape.rfrk", "scan\\..\\escape.rfrk", "scan/zero\x00.rfrk", ""])
def test_scn001_rejects_unstable_source_identifiers(source_id: str) -> None:
    assert _codes(source_id=source_id) == ("SCN001",)


@pytest.mark.parametrize("source", [None, b"source", ""])
def test_scn001_rejects_non_exact_or_empty_source(source: object) -> None:
    assert _codes(source) == ("SCN001",)


@pytest.mark.parametrize("source", [
    _replace("field hist", "fields hist"),
    _replace("kernel radix_bucket_offsets_scan_v1", "entry radix_bucket_offsets_scan_v1"),
    _replace("    scan", "  scan"),
    _replace("    scan", "\tscan"),
    _replace("input=hist output=prefix", "output=prefix input=hist"),
    _replace("count=count operator=add", "operator=add count=count"),
    _replace("initialization=identity", ""),
    _replace("scan exclusive", "scan"),
])
def test_scn002_rejects_malformed_missing_reordered_words_and_indentation(source: str) -> None:
    assert _codes(source) == ("SCN002",)


@pytest.mark.parametrize("source", [
    _replace("field prefix: u32[]", ""),
    _replace("field prefix: u32[]", "field prefix: u32[]\nfield extra: u32[]"),
    _replace("field prefix: u32[]", "field hist: u32[]"),
    _replace("field hist: u32[]", "field hist: i32[]"),
    _replace("field hist: u32[]", "field hist: u32"),
])
def test_scn003_rejects_wrong_resource_cardinality_names_types_and_rank(source: str) -> None:
    assert _codes(source) == ("SCN003",)


@pytest.mark.parametrize("source", [
    _replace("kernel radix_bucket_offsets_scan_v1(count: u32):", "function helper(count: u32):"),
    _replace("kernel radix_bucket_offsets_scan_v1(count: u32):", "fragment frag(count: u32):"),
    SOURCE + "\nkernel second(count: u32):\n    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity\n",
    SOURCE + "\n    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity\n",
    _replace("    scan exclusive", "    store prefix[0] = hist[0]\n    scan exclusive"),
    _replace("    scan exclusive", "    atomic_add prefix[0], hist[0]\n    scan exclusive"),
    _replace("    scan exclusive", "    reduce unordered\n    scan exclusive"),
    _replace("    scan exclusive", "    fold prefix += hist[0]\n    scan exclusive"),
    _replace("    scan exclusive", "    for i in count:\n        store prefix[i] = hist[i]\n    scan exclusive"),
])
def test_scn004_rejects_wrong_or_multiple_entries_statements_and_forbidden_constructs(source: str) -> None:
    assert _codes(source) == ("SCN004",)


@pytest.mark.parametrize("source", [
    _replace("count=count", "count=4"),
    _replace("count=count", "count=count+1"),
    _replace("(count: u32)", "(count: u32, other: u32)"),
    _replace("count: u32", "count: i32"),
    _replace("count=count", "count=other"),
])
def test_scn005_rejects_nonsole_nondirect_wrong_type_or_mismatched_count(source: str) -> None:
    assert _codes(source) == ("SCN005",)


@pytest.mark.parametrize("source", [
    _replace("input=hist", "input=missing"),
    _replace("output=prefix", "output=missing"),
    _replace("output=prefix", "output=hist"),
])
def test_scn006_rejects_undeclared_or_same_input_output_resources(source: str) -> None:
    assert _codes(source) == ("SCN006",)


@pytest.mark.parametrize("source", [
    _replace("scan exclusive", "scan arbitrary"),
    _replace("scan exclusive", "scan exclusive_scan"),
])
def test_scn007_rejects_arbitrary_or_alternate_mode_spelling(source: str) -> None:
    assert _codes(source) == ("SCN007",)


@pytest.mark.parametrize("source", [
    _replace("operator=add", "operator=plus"),
    _replace("type=u32", "type=uint"),
    _replace("identity=0u", "identity=0"),
    _replace("identity=0u", "identity=00u"),
])
def test_scn008_rejects_alternate_operator_type_or_identity_spelling(source: str) -> None:
    assert _codes(source) == ("SCN008",)


@pytest.mark.parametrize("source", [
    _replace("scope=dispatch", "scope=workgroup"),
    _replace("order=forward", "order=unordered"),
    _replace("initialization=identity", "initialization=host"),
    _replace("scan exclusive", "scan reduce_v1 exclusive"),
])
def test_scn009_rejects_wrong_execution_contract_or_primitive_profile(source: str) -> None:
    assert _codes(source) == ("SCN009",)


def test_canonical_exclusive_source_behavior_remains_unchanged() -> None:
    syntax = parse_scan_v1(SOURCE, source_id="scan/canonical.rfrk")
    assert syntax.profile == ("poc0", "scan_region_u32_add_v1")
    assert syntax.entries[0].statement.mode == "exclusive"
