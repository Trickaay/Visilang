from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.segmented_reduce_frontend import (
    SegmentedReduceDiagnostic,
    SegmentedReduceFrontendError,
    parse_segmented_reduce_v1,
)


SOURCE = """\
field contributions: f64[]
field segment_offsets: u32[]
field segment_sums: f64[]

kernel fmm_segmented_sum_v1(value_count: u32, segment_count: u32):
    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity
"""
SOURCE_ID = "segmented-reduce/canonical-v1.rfrk"


def _replace(old: str, new: str) -> str:
    assert old in SOURCE
    return SOURCE.replace(old, new)


def _diagnostics(source: object = SOURCE, *, source_id: object = SOURCE_ID) -> tuple[SegmentedReduceDiagnostic, ...]:
    with pytest.raises(SegmentedReduceFrontendError) as caught:
        parse_segmented_reduce_v1(source, source_id=source_id)  # type: ignore[arg-type]
    result = caught.value.diagnostics
    assert type(result) is tuple
    assert all(type(item) is SegmentedReduceDiagnostic for item in result)
    return result


def _codes(source: object = SOURCE, *, source_id: object = SOURCE_ID) -> tuple[str, ...]:
    return tuple(item.code for item in _diagnostics(source, source_id=source_id))


def test_segmented_reduce_diagnostic_record_and_text_are_frozen() -> None:
    diagnostic = _diagnostics(_replace("operator=add", "operator=max"))[0]
    assert is_dataclass(diagnostic) and not hasattr(diagnostic, "__dict__")
    assert tuple(field.name for field in fields(diagnostic)) == ("code", "message", "line")
    assert diagnostic == SegmentedReduceDiagnostic(
        "SRD008", "SegmentedReduce-v1 requires type=f64, operator=add, identity=0.0", 6
    )
    with pytest.raises((FrozenInstanceError, AttributeError)):
        diagnostic.code = "SRD999"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        diagnostic.extra = True  # type: ignore[attr-defined]
    assert str(SegmentedReduceFrontendError((diagnostic,))) == (
        "SRD008: line 6: SegmentedReduce-v1 requires type=f64, operator=add, identity=0.0"
    )


def test_segmented_reduce_accumulates_independent_diagnostics_in_code_order() -> None:
    attacked = SOURCE.replace("field segment_offsets: u32[]", "field segment_offsets: f64[]").replace(
        "input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity",
        "input=missing offsets=missing output=missing value_count=other segment_count=other type=f32 operator=max identity=-inf layout=segment_ids scope=workgroup order=unordered empty=skip",
    )
    assert _codes(attacked) == ("SRD003", "SRD005", "SRD006", "SRD008", "SRD009")


@pytest.mark.parametrize("source_id", (
    "", "/absolute.rfrk", "\\absolute.rfrk", "C:/absolute.rfrk", "C:\\absolute.rfrk",
    "segmented-reduce/../escape.rfrk", "segmented-reduce\\..\\escape.rfrk", "bad\x00id",
))
def test_srd001_rejects_unstable_source_ids(source_id: str) -> None:
    assert _codes(source_id=source_id) == ("SRD001",)


@pytest.mark.parametrize("source", (None, b"source", ""))
def test_srd001_rejects_non_exact_or_empty_source(source: object) -> None:
    assert _codes(source) == ("SRD001",)


@pytest.mark.parametrize("source", (
    _replace("field contributions", "fields contributions"),
    _replace("kernel fmm_segmented_sum_v1", "entry fmm_segmented_sum_v1"),
    _replace("    segmented_reduce", "  segmented_reduce"),
    _replace("    segmented_reduce", "\tsegmented_reduce"),
    _replace("input=contributions offsets=segment_offsets", "offsets=segment_offsets input=contributions"),
    _replace("operator=add identity=0.0", "identity=0.0 operator=add"),
    _replace(" empty=identity", ""),
))
def test_srd002_rejects_malformed_missing_reordered_words_and_indentation(source: str) -> None:
    assert _codes(source) == ("SRD002",)


@pytest.mark.parametrize("source", (
    _replace("field segment_sums: f64[]", ""),
    _replace("field segment_sums: f64[]", "field segment_sums: f64[]\nfield extra: f64[]"),
    _replace("field segment_offsets: u32[]", "field offsets: u32[]"),
    _replace("field segment_offsets: u32[]", "field segment_offsets: f64[]"),
    _replace("field segment_offsets: u32[]", "field segment_offsets: u32"),
    SOURCE.replace("field contributions: f64[]\nfield segment_offsets: u32[]", "field segment_offsets: u32[]\nfield contributions: f64[]"),
))
def test_srd003_rejects_wrong_field_cardinality_names_types_rank_and_order(source: str) -> None:
    assert _codes(source) == ("SRD003",)


@pytest.mark.parametrize("source", (
    _replace("fmm_segmented_sum_v1", "other_kernel"),
    SOURCE + "\nkernel second(value_count: u32, segment_count: u32):\n    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity\n",
    _replace("    segmented_reduce", "    helper()\n    segmented_reduce"),
    _replace("    segmented_reduce", "    for i in value_count:\n        store segment_sums[i] = 0.0\n    segmented_reduce"),
    _replace("    segmented_reduce", "    scan exclusive\n    segmented_reduce"),
    _replace("    segmented_reduce", "    reduce unordered\n    segmented_reduce"),
    _replace("    segmented_reduce", "    compact input=x\n    segmented_reduce"),
    "func helper(x: f64) -> f64:\n    return x\n" + SOURCE,
))
def test_srd004_rejects_wrong_or_multiple_kernels_helpers_loops_and_other_primitives(source: str) -> None:
    assert _codes(source) == ("SRD004",)


@pytest.mark.parametrize("source", (
    _replace("value_count=value_count", "value_count=4"),
    _replace("segment_count=segment_count", "segment_count=segment_count+1"),
    _replace("value_count: u32, segment_count: u32", "value_count: u32"),
    _replace("value_count: u32, segment_count: u32", "segment_count: u32, value_count: u32"),
    _replace("value_count: u32", "value_count: i32"),
    _replace("segment_count: u32", "segment_count: i32"),
    _replace("segment_count=segment_count", "segment_count=value_count"),
))
def test_srd005_rejects_wrong_two_u32_parameters_and_nondirect_or_mismatched_refs(source: str) -> None:
    assert _codes(source) == ("SRD005",)


@pytest.mark.parametrize("source", (
    _replace("input=contributions", "input=missing"),
    _replace("offsets=segment_offsets", "offsets=missing"),
    _replace("output=segment_sums", "output=missing"),
    _replace("offsets=segment_offsets", "offsets=contributions"),
    _replace("output=segment_sums", "output=contributions"),
))
def test_srd006_rejects_undeclared_wrong_or_aliased_resource_roles(source: str) -> None:
    assert _codes(source) == ("SRD006",)


@pytest.mark.parametrize("primitive", ("segmented_reduce_v1", "reduce", "scan", "compact"))
def test_srd007_rejects_alternate_primitive_spelling(primitive: str) -> None:
    assert _codes(_replace("    segmented_reduce", f"    {primitive}")) == ("SRD007",)


@pytest.mark.parametrize("source", (
    _replace("type=f64", "type=f32"),
    _replace("operator=add", "operator=max"),
    _replace("identity=0.0", "identity=-0.0"),
    _replace("identity=0.0", "identity=+0.0"),
))
def test_srd008_rejects_non_f64_add_positive_zero_algebra(source: str) -> None:
    assert _codes(source) == ("SRD008",)


@pytest.mark.parametrize("source", (
    _replace("layout=csr_offsets", "layout=segment_ids"),
    _replace("scope=dispatch", "scope=workgroup"),
    _replace("order=source", "order=unordered"),
    _replace("empty=identity", "empty=skip"),
))
def test_srd009_rejects_non_csr_dispatch_source_empty_identity_semantics(source: str) -> None:
    assert _codes(source) == ("SRD009",)


def test_source_diagnostics_are_concurrent_deterministic() -> None:
    attacked = _replace("operator=add", "operator=max")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: _diagnostics(attacked), range(64)))
    assert len(set(results)) == 1
