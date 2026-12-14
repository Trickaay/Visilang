"""Synchronization Contract Slice 1: exact source seam and SYNC001-SYNC018."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from relativity_kernel_dsl.synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    SynchronizationDiagnosticV1,
    SynchronizationFrontendErrorV1,
    SynchronizationSyntaxV1,
    parse_synchronization_contract_v1,
)


SOURCE = CANONICAL_SYNCHRONIZATION_SOURCE_V1
SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"
COUNT_BLOCK = """        @serial
        for stripe in range(4):
            item = lane + stripe * 64u
            if item < n:
                key = (morton[item] >> shift) & 0xFFu
                atomic_add(bins[key], 1u)"""
PUBLISH_BLOCK = """        @serial
        for stripe in range(4):
            bin = lane + stripe * 64u
            hist[bin] = bins[bin]"""


def _diagnostic(source: object, *, source_id: object = SOURCE_ID) -> SynchronizationDiagnosticV1:
    with pytest.raises(SynchronizationFrontendErrorV1) as caught:
        parse_synchronization_contract_v1(source, source_id=source_id)  # type: ignore[arg-type]
    assert len(caught.value.diagnostics) == 1
    diagnostic = caught.value.diagnostics[0]
    assert type(diagnostic) is SynchronizationDiagnosticV1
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


def test_canonical_source_parses_exact_immutable_profile_phases_barriers_atomic_and_placeholders():
    syntax = parse_synchronization_contract_v1(SOURCE, source_id=SOURCE_ID)
    assert type(syntax) is SynchronizationSyntaxV1
    assert (syntax.source_id, syntax.profile) == (
        SOURCE_ID,
        ("poc0", "synchronization_workgroup_histogram_u32x256_v1"),
    )
    assert syntax.origin.as_tuple() == ("source", SOURCE_ID, 1, None)
    assert tuple((field.name, field.type, field.binding) for field in syntax.fields) == (
        ("hist", "u32[]", 0),
        ("morton", "u32[]", 1),
    )
    entry = syntax.entry
    assert (entry.name, entry.stage) == ("radix_histogram_cooperative_v1", "compute")
    assert tuple((p.name, p.type) for p in entry.parameters) == (
        ("lanes", "u32"), ("n", "u32"), ("shift", "u32")
    )
    assert (entry.scratch.name, entry.scratch.element_type, entry.scratch.extent) == ("bins", "u32", 256)
    profile = entry.execution_profile
    assert (profile.dispatch_symbol, profile.required_dispatch_value) == ("lanes", 64)
    assert (profile.local_size, profile.workgroups, profile.logical_lane_mapping) == (
        (64, 1, 1), (1, 1, 1), "local_invocation_index_bijection"
    )
    assert (profile.n_symbol, profile.n_min, profile.n_max) == ("n", 0, 256)
    assert (profile.shift_symbol, profile.shift_values) == ("shift", (0, 8, 16, 24))
    assert (profile.morton_minimum, profile.hist_minimum) == ("n", 256)

    assert tuple((phase.id, phase.kind, phase.index_name, phase.count) for phase in entry.phases) == (
        ("p0_init", "init", "stripe", 4),
        ("p1_count", "count", "stripe", 4),
        ("p2_publish", "publish", "stripe", 4),
    )
    assert tuple((barrier.id, barrier.after_phase, barrier.before_phase) for barrier in entry.barriers) == (
        ("b0", "p0_init", "p1_count"), ("b1", "p1_count", "p2_publish")
    )
    assert all(
        (barrier.spelling, barrier.arguments, barrier.result_used, barrier.convergent,
         barrier.execution_scope, barrier.memory_domain, barrier.participants)
        == ("workgroup_barrier", (), False, True, "workgroup", ("bins",), "lanes[0:64]")
        for barrier in entry.barriers
    )
    atomic = entry.atomic
    assert (atomic.phase_id, atomic.operation, atomic.target, atomic.element_type,
            atomic.delta, atomic.result_used, atomic.pointer_origin) == (
        "p1_count", "add", "bins[key]", "u32", "1u", False, "workgroup"
    )
    assert syntax.identities == ()
    assert syntax.origins == ()
    assert syntax.effect_summary == ()
    _assert_frozen_slotted(syntax)


@pytest.mark.parametrize("source", (None, b"source", ""))
def test_sync001_rejects_malformed_source(source: object):
    assert (_diagnostic(source).code, _diagnostic(source).line) == ("SYNC001", None)


@pytest.mark.parametrize("source_id", (None, b"id", "", "/abs", "C:/abs", "../x", "a/../b", "bad\x00id"))
def test_sync001_rejects_unstable_source_id(source_id: object):
    diagnostic = _diagnostic(SOURCE, source_id=source_id)
    assert (diagnostic.code, diagnostic.line) == ("SYNC001", None)


@pytest.mark.parametrize("declaration", (
    "scratch other: u32[256]", "scratch bins: f32[256]", "scratch bins: atomic<u32>[256]",
    "scratch bins: u32[64]", "scratch bins: u32[257]", "scratch bins: u32[]",
))
def test_sync002_rejects_scratch_representation_drift(declaration: str):
    diagnostic = _diagnostic(SOURCE.replace("scratch bins: u32[256]", declaration))
    assert (diagnostic.code, diagnostic.line) == ("SYNC002", 7)


@pytest.mark.parametrize("old, new, line", (
    ("lanes: u32", "lanes: i32", 5),
    ("range(lanes)", "range(64)", 9),
    ("range(lanes)", "range(n)", 9),
    ("for lane in range(lanes)", "for invocation in range(lanes)", 9),
))
def test_sync003_requires_direct_u32_lanes_symbol_and_required64_profile(old: str, new: str, line: int):
    diagnostic = _diagnostic(SOURCE.replace(old, new, 1))
    assert (diagnostic.code, diagnostic.line) == ("SYNC003", line)


@pytest.mark.parametrize("claim", (
    "    profile local_size=32 workgroups=1 lanes_required=64\n",
    "    profile local_size=64 workgroups=2 lanes_required=64\n",
    "    profile local_size=64 workgroups=1 lane_mapping=subgroup\n",
))
def test_sync004_rejects_local_group_or_lane_mapping_drift(claim: str):
    diagnostic = _diagnostic(SOURCE.replace("    scratch bins", claim + "    scratch bins", 1))
    assert diagnostic.code == "SYNC004"


@pytest.mark.parametrize("old, new", (
    ("workgroup_barrier()", "workgroup_barrier(bins)"),
    ("workgroup_barrier()", "token = workgroup_barrier()"),
    ("workgroup_barrier()", "memory_fence()"),
    ("workgroup_barrier()", "barrier()"),
))
def test_sync005_rejects_barrier_arguments_result_fence_only_or_unsupported_spelling(old: str, new: str):
    diagnostic = _diagnostic(SOURCE.replace(old, new, 1))
    assert diagnostic.code == "SYNC005"


@pytest.mark.parametrize("source", (
    SOURCE.replace("\n        workgroup_barrier()\n", "\n", 1),
    SOURCE.replace("\n        workgroup_barrier()\n", "\n        workgroup_barrier()\n        workgroup_barrier()\n", 1),
    SOURCE.replace("        workgroup_barrier()\n\n        @serial\n        for stripe in range(4):\n            item", "        @serial\n        for stripe in range(4):\n            item", 1).replace("                atomic_add(bins[key], 1u)\n\n        workgroup_barrier()", "                atomic_add(bins[key], 1u)\n\n        workgroup_barrier()\n        workgroup_barrier()", 1),
    SOURCE.replace("        workgroup_barrier()", "        if lane == 0u:\n            workgroup_barrier()", 1),
    SOURCE.replace("        workgroup_barrier()", "            workgroup_barrier()", 1),
    SOURCE.replace("        workgroup_barrier()", "        sync_helper()", 1) + "\nfunc sync_helper():\n    workgroup_barrier()\n",
))
def test_sync006_rejects_missing_extra_reordered_conditional_loop_or_helper_barriers(source: str):
    assert _diagnostic(source).code == "SYNC006"


@pytest.mark.parametrize("statement", ("return", "return lane", "break", "continue", "trap()"))
def test_sync007_rejects_lane_selective_or_bypassable_early_exit(statement: str):
    source = SOURCE.replace("        workgroup_barrier()", f"        if lane == 0u:\n            {statement}\n\n        workgroup_barrier()", 1)
    assert _diagnostic(source).code == "SYNC007"


@pytest.mark.parametrize("target", ("hist[key]", "morton[key]", "bins[bin]", "other[key]"))
def test_sync008_requires_atomic_target_bins_key_workgroup_provenance(target: str):
    diagnostic = _diagnostic(SOURCE.replace("atomic_add(bins[key], 1u)", f"atomic_add({target}, 1u)"))
    assert diagnostic.code == "SYNC008"


@pytest.mark.parametrize("expression", (
    "atomic_sub(bins[key], 1u)", "atomic_add(bins[key], 2u)", "atomic_add(bins[key], 1)",
    "old = atomic_add(bins[key], 1u)", "consume(atomic_add(bins[key], 1u))",
))
def test_sync009_requires_u32_add_delta_one_and_discarded_old_value(expression: str):
    assert _diagnostic(SOURCE.replace("atomic_add(bins[key], 1u)", expression)).code == "SYNC009"


def test_sync009_rejects_non_u32_atomic_element_type_after_scratch_diagnostic_is_not_applicable():
    source = SOURCE.replace("scratch bins: u32[256]", "scratch bins: i32[256]").replace(
        "atomic_add(bins[key], 1u)", "atomic_add(bins[key], 1)"
    )
    assert _diagnostic(source).code == "SYNC002"


@pytest.mark.parametrize("source", (
    SOURCE.replace("atomic_add(bins[key], 1u)", "bins[key] += 1u"),
    SOURCE.replace("atomic_add(bins[key], 1u)", "bins[key] = bins[key] + 1u"),
    SOURCE.replace("            bins[bin] = 0u", "            atomic_add(bins[bin], 1u)"),
    SOURCE.replace("            hist[bin] = bins[bin]", "            atomic_add(bins[bin], 1u)"),
    SOURCE.replace("            if item < n:", "            value = bins[item]\n            if item < n:"),
))
def test_sync010_rejects_non_atomic_count_mixed_access_or_atomic_outside_count(source: str):
    assert _diagnostic(source).code == "SYNC010"


@pytest.mark.parametrize("old, new", (
    ("range(4)", "range(3)"),
    ("lane + stripe * 64u\n            bins[bin] = 0u", "lane + stripe * 32u\n            bins[bin] = 0u"),
    ("bins[bin] = 0u", "bins[bin] = 1u"),
    ("bins[bin] = 0u", "bins[lane] = 0u"),
))
def test_sync011_requires_complete_nonoverlapping_init_before_b0(old: str, new: str):
    assert _diagnostic(SOURCE.replace(old, new, 1)).code == "SYNC011"


@pytest.mark.parametrize("source", (
    SOURCE.replace("            bins[bin] = 0u\n\n        workgroup_barrier()", "            bins[bin] = 0u\n            atomic_add(bins[bin], 1u)\n\n        workgroup_barrier()"),
    SOURCE.replace("        workgroup_barrier()\n\n        @serial", "        @serial", 1),
    SOURCE.replace("        workgroup_barrier()\n\n        @serial\n        for stripe in range(4):\n            bin = lane + stripe * 64u\n            hist", "        @serial\n        for stripe in range(4):\n            bin = lane + stripe * 64u\n            hist", 1),
))
def test_sync012_rejects_count_before_b0_or_publish_before_b1(source: str):
    assert _diagnostic(source).code in {"SYNC006", "SYNC010", "SYNC012"}


@pytest.mark.parametrize("old, new", (
    ("item = lane + stripe * 64u", "item = lane + stripe * 65u"),
    ("if item < n", "if item <= n"),
    ("& 0xFFu", "& 0x1FFu"),
    ("hist[bin] = bins[bin]", "hist[lane] = bins[bin]"),
    ("hist[bin] = bins[bin]", "hist[bin + 1u] = bins[bin]"),
))
def test_sync013_rejects_bad_item_key_bounds_or_nonunique_publish_writer(old: str, new: str):
    assert _diagnostic(SOURCE.replace(old, new, 1)).code == "SYNC013"


@pytest.mark.parametrize("old, new", (
    ("n: u32", "n: i32"), ("shift: u32", "shift: i32"),
    ("field hist: u32[]", "field hist: f32[]"),
    ("field morton: u32[]", "field morton: u64[]"),
    ("kernel radix_histogram_cooperative_v1", "kernel radix_histogram_cooperative"),
))
def test_sync014_requires_n_shift_u32_and_exact_resource_declarations_and_capacity_profile(old: str, new: str):
    assert _diagnostic(SOURCE.replace(old, new, 1)).code == "SYNC014"


@pytest.mark.parametrize("claim", (
    "    identities t0=bins\n", "    origins inferred=true\n", "    effect_summary bins=atomic\n",
    "    phase_edges p0->p2\n", "    convergence assumed=true\n", "    unique_writer=true\n",
))
def test_sync015_rejects_source_claims_for_later_recomputed_ir_evidence(claim: str):
    assert _diagnostic(SOURCE.replace("    scratch bins", claim + "    scratch bins", 1)).code == "SYNC015"


@pytest.mark.parametrize("claim", (
    "    spirv OpAtomicIAdd scope=Workgroup\n", "    backend glsl450 native=true\n",
    "    OpControlBarrier Device\n",
))
def test_sync016_rejects_spirv_or_backend_artifact_claim_syntax_at_source_seam(claim: str):
    assert _diagnostic(SOURCE.replace("    scratch bins", claim + "    scratch bins", 1)).code == "SYNC016"


@pytest.mark.parametrize("claim", (
    "    msl threadgroup atomic_uint accepted\n", "    metal memory_order_seq_cst\n",
    "    simdgroup_barrier()\n",
))
def test_sync017_rejects_translated_msl_or_native_metal_claim_syntax_at_source_seam(claim: str):
    assert _diagnostic(SOURCE.replace("    scratch bins", claim + "    scratch bins", 1)).code == "SYNC017"


@pytest.mark.parametrize("claim", (
    "    native_compilation_verified=true\n", "    native_execution_verified=true\n",
    "    runtime_verified=true\n", "    cooperative_hardware_verified=true\n",
    "    performance_verified=true\n", "    exhaustive_full_size=true\n", "    public_cutover=true\n",
))
def test_sync018_rejects_overclaim_syntax(claim: str):
    assert _diagnostic(SOURCE.replace("    scratch bins", claim + "    scratch bins", 1)).code == "SYNC018"


def test_all_diagnostics_are_single_frozen_slotted_and_deterministic_sync001_through_sync018():
    attacks = (
        SOURCE + "# noncanonical\n",
        SOURCE.replace("u32[256]", "u32[64]", 1),
        SOURCE.replace("range(lanes)", "range(64)", 1),
        SOURCE.replace("    scratch bins", "    profile local_size=32\n    scratch bins", 1),
        SOURCE.replace("workgroup_barrier()", "memory_fence()", 1),
        SOURCE.replace("        workgroup_barrier()\n", "", 1),
        SOURCE.replace("        workgroup_barrier()", "        if lane == 0u:\n            return\n        workgroup_barrier()", 1),
        SOURCE.replace("bins[key], 1u", "hist[key], 1u", 1),
        SOURCE.replace("atomic_add(bins[key], 1u)", "old = atomic_add(bins[key], 1u)", 1),
        SOURCE.replace("atomic_add(bins[key], 1u)", "bins[key] += 1u", 1),
        SOURCE.replace("range(4)", "range(3)", 1),
        SOURCE.replace(COUNT_BLOCK, "__COUNT_PHASE__", 1).replace(PUBLISH_BLOCK, COUNT_BLOCK, 1).replace("__COUNT_PHASE__", PUBLISH_BLOCK, 1),
        SOURCE.replace("& 0xFFu", "& 0x1FFu", 1),
        SOURCE.replace("n: u32", "n: i32", 1),
        SOURCE.replace("    scratch bins", "    identities t0=bins\n    scratch bins", 1),
        SOURCE.replace("    scratch bins", "    spirv OpAtomicIAdd\n    scratch bins", 1),
        SOURCE.replace("    scratch bins", "    msl threadgroup atomic_uint\n    scratch bins", 1),
        SOURCE.replace("    scratch bins", "    runtime_verified=true\n    scratch bins", 1),
    )
    first = tuple(_diagnostic(source) for source in attacks)
    second = tuple(_diagnostic(source) for source in attacks)
    assert first == second
    assert tuple(d.code for d in first) == tuple(f"SYNC{i:03d}" for i in range(1, 19))
    _assert_frozen_slotted(first)
