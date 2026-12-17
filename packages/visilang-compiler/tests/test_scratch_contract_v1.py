"""Scratch Contract Slice 1: exact private source declaration/frontend only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    ScratchFrontendErrorV1,
    ScratchSyntaxV1,
    parse_scratch_contract_v1,
)


PROFILE = ("poc0", "scratch_workgroup_u32x256_serial_v1")
SOURCE_ID = "scratch/canonical-v1.rfrk"
SOURCE = CANONICAL_SCRATCH_SOURCE_V1


def _diagnostic_for(source: str, *, source_id: object = SOURCE_ID):
    with pytest.raises(ScratchFrontendErrorV1) as caught:
        parse_scratch_contract_v1(source, source_id=source_id)  # type: ignore[arg-type]
    assert len(caught.value.diagnostics) == 1
    return caught.value.diagnostics[0]


def test_canonical_source_parses_exact_profile_fields_entry_scratch_and_serial_protocol():
    syntax = parse_scratch_contract_v1(SOURCE, source_id=SOURCE_ID)

    assert type(syntax) is ScratchSyntaxV1
    assert syntax.source_id == SOURCE_ID
    assert syntax.profile == PROFILE
    assert syntax.origin.as_tuple() == ("source", SOURCE_ID, 1, None)
    assert tuple((field.name, field.type, field.binding, field.origin.as_tuple()) for field in syntax.fields) == (
        ("hist", "u32[]", 0, ("source", SOURCE_ID, 1, None)),
        ("morton", "u32[]", 1, ("source", SOURCE_ID, 2, None)),
    )
    assert len(syntax.entries) == 1
    entry = syntax.entries[0]
    assert (entry.name, entry.stage, entry.origin.as_tuple()) == (
        "radix_histogram_scratch_v1", "compute", ("source", SOURCE_ID, 4, None)
    )
    assert tuple((parameter.name, parameter.type) for parameter in entry.parameters) == (
        ("one", "u32"), ("n", "u32"), ("shift", "u32")
    )
    assert (entry.protocol.local_size, entry.protocol.workgroups, entry.protocol.active_invocation) == (
        (64, 1, 1), (1, 1, 1), (0, 0, 0)
    )
    assert entry.scratch.name == "bins"
    assert entry.scratch.element_type == "u32"
    assert entry.scratch.rank == 1
    assert entry.scratch.extent == 256
    assert entry.scratch.origin.as_tuple() == ("source", SOURCE_ID, 5, None)
    assert entry.statement.origin.as_tuple() == ("source", SOURCE_ID, 6, None)
    assert entry.statement.words == (
        ("scratch", "bins"), ("hist", "hist"), ("morton", "morton"),
        ("one", "one"), ("n", "n"), ("shift", "shift"),
        ("local_size", "64"), ("workgroups", "1"), ("invocation", "0"),
    )


def test_all_syntax_records_are_frozen_slotted_and_origins_have_honest_null_columns():
    syntax = parse_scratch_contract_v1(SOURCE, source_id=SOURCE_ID)
    entry = syntax.entries[0]
    records = (
        syntax, syntax.origin, *syntax.fields, *(field.origin for field in syntax.fields),
        entry, entry.origin, *entry.parameters, entry.scratch, entry.scratch.origin,
        entry.statement, entry.statement.origin, entry.protocol,
    )
    assert all(not hasattr(record, "__dict__") for record in records)
    assert all(type(value) is tuple for value in (
        syntax.profile, syntax.fields, syntax.entries, entry.parameters,
        entry.statement.words, entry.protocol.local_size, entry.protocol.workgroups,
        entry.protocol.active_invocation,
    ))
    assert all(origin.column is None for origin in (
        syntax.origin, *(field.origin for field in syntax.fields), entry.origin,
        entry.scratch.origin, entry.statement.origin,
    ))
    with pytest.raises(FrozenInstanceError):
        entry.scratch.extent = 64


@pytest.mark.parametrize("source", (None, b"source", ""))
def test_scr001_rejects_non_string_or_empty_source(source: object):
    diagnostic = _diagnostic_for(source)  # type: ignore[arg-type]
    assert (diagnostic.code, diagnostic.line, diagnostic.column) == ("SCR001", None, None)


@pytest.mark.parametrize("source_id", (None, b"id", "", "/absolute.rfrk", "C:/absolute.rfrk", "../escape.rfrk", "a/../b", "bad\x00id"))
def test_scr001_rejects_unstable_source_ids(source_id: object):
    diagnostic = _diagnostic_for(SOURCE, source_id=source_id)
    assert (diagnostic.code, diagnostic.line, diagnostic.column) == ("SCR001", None, None)


@pytest.mark.parametrize(
    "source, expected_line",
    (
        (SOURCE.replace("    scratch bins: u32[256]\n", ""), 4),
        (SOURCE.replace("    scratch bins: u32[256]\n", "    scratch bins: u32[256]\n    scratch bins: u32[256]\n"), 6),
        (SOURCE.replace("    scratch bins: u32[256]\n    serial_histogram", "    serial_histogram").replace(" invocation=0\n", " invocation=0\n    scratch bins: u32[256]\n"), 6),
        (SOURCE.replace("\nkernel ", "\nscratch bins: u32[256]\n\nkernel ").replace("    scratch bins: u32[256]\n", "", 1), 4),
        (SOURCE.replace("    scratch bins: u32[256]", "    scratch bins u32[256]"), 5),
        (SOURCE.replace("    scratch bins: u32[256]\n", "    scratch bins: u32[256]\n    scratch other: u32[256]\n"), 6),
    ),
)
def test_scr002_rejects_missing_duplicate_misplaced_malformed_multiple_or_module_scope_declarations(
    source: str, expected_line: int
):
    diagnostic = _diagnostic_for(source)
    assert diagnostic.code == "SCR002"
    assert diagnostic.line == expected_line
    assert diagnostic.column is None


@pytest.mark.parametrize(
    "declaration",
    (
        "scratch other: u32[256]",
        "scratch bins: f32[256]",
        "scratch bins: bool[256]",
        "scratch bins: u32",
        "scratch bins: u32[][]",
        "scratch bins: u32[256][1]",
        "scratch bins: u32[64]",
        "scratch bins: u32[]",
        "scratch bins: u32[n]",
        "scratch bins: u32[128+128]",
        "scratch bins: u32[True]",
        "scratch bins: u32[256u]",
        "scratch bins: u32[*]",
        "scratch bins: u32[dynamic]",
        "scratch bins: u32[0]",
        "scratch bins: u32[-1]",
        "scratch bins: u32[18446744073709551616]",
    ),
)
def test_scr003_rejects_wrong_name_type_rank_or_nonliteral_non256_extent(declaration: str):
    diagnostic = _diagnostic_for(SOURCE.replace("scratch bins: u32[256]", declaration))
    assert (diagnostic.code, diagnostic.line, diagnostic.column) == ("SCR003", 5, None)


def test_slice1_frontend_exposes_only_scr001_through_scr003_diagnostics():
    attacks = (
        SOURCE.replace("scratch bins: u32[256]", "scratch bins: f32[256]"),
        SOURCE.replace("    scratch bins: u32[256]\n", ""),
        SOURCE + "helper forbidden\n",
    )
    observed = {_diagnostic_for(source).code for source in attacks}
    assert observed <= {"SCR001", "SCR002", "SCR003"}
