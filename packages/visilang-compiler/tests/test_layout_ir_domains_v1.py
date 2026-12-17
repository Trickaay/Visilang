from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import os
import subprocess
import sys

import pytest

from relativity_kernel_dsl._ir_model import EntryId, ResourceId, SymbolId
from relativity_kernel_dsl.layout_ir_v1 import (
    EntryParameterExtentV1,
    FieldBundleV1,
    IndexDomainV1,
    LayoutIRModuleV1,
    LayoutIRResolutionErrorV1,
    ResolvedLayoutDomainsV1,
    StandaloneFieldV1,
    StaticExtentV1,
    resolve_layout_domains_v1,
    _checked_u64_add_v1,
    _checked_u64_align_up_v1,
    _checked_u64_mul_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module


SOURCE = """\
field src: vec3[]
field dst: vec4[]
field count_field: i32[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""


def typed_ir():
    module = lower_module(parse(SOURCE), source_id="layout_slice2.rfrk")
    assert validate_module(module) == ()
    return module


def layout_for(ir, domains=None):
    digest = hashlib.sha256(dump_module(ir).encode("utf-8")).hexdigest()
    if domains is None:
        domains = (
            IndexDomainV1(
                "particles",
                EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")),
                2**31 - 1,
            ),
        )
    return LayoutIRModuleV1(
        "relativity.layout-ir/v1",
        digest,
        domains,
        (
            FieldBundleV1(
                "particle_io",
                "particles",
                (("position", ResourceId("r0")), ("output", ResourceId("r1"))),
            ),
        ),
        (StandaloneFieldV1(ResourceId("r2"), "particles"),),
        (),
    )


def test_slice2_wished_resolver_resolves_in_declaration_order_and_is_frozen():
    ir = typed_ir()
    layout = layout_for(ir)

    resolved = resolve_layout_domains_v1(
        layout, ir, EntryId("e0"), ((SymbolId("s0"), 65),)
    )

    assert type(resolved) is ResolvedLayoutDomainsV1
    assert resolved.extents == (65,)
    assert resolved.domain_ids == ("particles",)
    assert resolved.entry_id == EntryId("e0")
    assert resolved.typed_ir_sha256 == layout.typed_ir_sha256
    assert len(resolved.layout_ir_sha256) == 64
    assert len(resolved.runtime_parameters_sha256) == 64
    assert len(resolved.resolution_sha256) == 64
    with pytest.raises(FrozenInstanceError):
        resolved.extents = ()


def resolution_code(layout, ir, selector, parameters):
    with pytest.raises(LayoutIRResolutionErrorV1) as raised:
        resolve_layout_domains_v1(layout, ir, selector, parameters)
    assert len(raised.value.diagnostics) == 1
    return raised.value.diagnostics[0].code


@pytest.mark.parametrize("extent", [0, 1, 3, 65, 2**31 - 1])
def test_slice2_entry_i32_extent_matrix_without_allocations(extent):
    ir = typed_ir()
    result = resolve_layout_domains_v1(
        layout_for(ir), ir, ir.entries[0], ((SymbolId("s0"), extent),)
    )
    assert result.extents == (extent,)


@pytest.mark.parametrize("extent", [0, 1, 3, 65, 2**31 - 1, 2**64 - 1])
def test_slice2_static_extent_is_exact_nonnegative_u64(extent):
    ir = typed_ir()
    layout = layout_for(ir, (IndexDomainV1("particles", StaticExtentV1(extent), extent),))
    result = resolve_layout_domains_v1(layout, ir, "vector", ())
    assert result.extents == (extent,)


@pytest.mark.parametrize("value", [-1, 66, 2**31, 2**64])
def test_slice2_runtime_extent_bound_failures_are_lay005(value):
    ir = typed_ir()
    layout = layout_for(ir, (IndexDomainV1(
        "particles", EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")), 65),))
    assert resolution_code(layout, ir, EntryId("e0"), ((SymbolId("s0"), value),)) == "LAY005"


@pytest.mark.parametrize("value", [True, 3.0, "3"])
def test_slice2_runtime_extent_rejects_bool_and_nonexact_int_as_lay001(value):
    ir = typed_ir()
    assert resolution_code(
        layout_for(ir), ir, EntryId("e0"), ((SymbolId("s0"), value),)
    ) == "LAY001"


def test_slice2_runtime_extent_rejects_int_subclass_as_lay001():
    class IntSubclass(int):
        pass

    ir = typed_ir()
    assert resolution_code(
        layout_for(ir), ir, EntryId("e0"), ((SymbolId("s0"), IntSubclass(3)),)
    ) == "LAY001"


@pytest.mark.parametrize("parameters", [
    (),
    ((SymbolId("s9"), 3),),
    ((SymbolId("s0"), 3), (SymbolId("s9"), 4)),
    ((SymbolId("s0"), 3), (SymbolId("s0"), 3)),
])
def test_slice2_missing_unknown_extra_and_duplicate_runtime_parameters_are_lay004(parameters):
    ir = typed_ir()
    assert resolution_code(layout_for(ir), ir, EntryId("e0"), parameters) == "LAY004"


@pytest.mark.parametrize("parameters", [
    [],
    (("s0", 3),),
    ((SymbolId("s0"),),),
    ({SymbolId("s0"): 3},),
])
def test_slice2_mutable_or_custom_runtime_parameter_shapes_are_lay001(parameters):
    ir = typed_ir()
    assert resolution_code(layout_for(ir), ir, EntryId("e0"), parameters) == "LAY001"


def test_slice2_hostile_throwing_runtime_parameter_fails_closed_as_lay001():
    class Throwing:
        def __getattribute__(self, name):
            raise RuntimeError("boom")

    ir = typed_ir()
    assert resolution_code(layout_for(ir), ir, EntryId("e0"), (Throwing(),)) == "LAY001"


def test_slice2_entry_selection_accepts_owned_object_exact_id_or_unique_name_only():
    ir = typed_ir()
    layout = layout_for(ir)
    parameters = ((SymbolId("s0"), 3),)
    results = (
        resolve_layout_domains_v1(layout, ir, ir.entries[0], parameters),
        resolve_layout_domains_v1(layout, ir, EntryId("e0"), parameters),
        resolve_layout_domains_v1(layout, ir, "vector", parameters),
    )
    assert len(set(results)) == 1
    stale_equal_entry = replace(ir.entries[0])
    assert resolution_code(layout, ir, stale_equal_entry, parameters) == "LAY004"
    assert resolution_code(layout, ir, EntryId("e9"), parameters) == "LAY004"
    assert resolution_code(layout, ir, object(), parameters) == "LAY004"


def test_slice2_resolved_extents_follow_domain_declaration_order():
    ir = typed_ir()
    domains = (
        IndexDomainV1("particles", EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")), 99),
        IndexDomainV1("static_three", StaticExtentV1(3), 3),
        IndexDomainV1("static_zero", StaticExtentV1(0), 0),
    )
    result = resolve_layout_domains_v1(
        layout_for(ir, domains), ir, EntryId("e0"), ((SymbolId("s0"), 65),)
    )
    assert result.domain_ids == ("particles", "static_three", "static_zero")
    assert result.extents == (65, 3, 0)


def test_slice2_zero_extent_records_logical_zero_payload_and_future_required_noops_only():
    ir = typed_ir()
    layout = layout_for(ir, (IndexDomainV1("particles", StaticExtentV1(0), 0),))
    result = resolve_layout_domains_v1(layout, ir, EntryId("e0"), ())
    assert len(result.zero_extent_semantics) == 1
    zero = result.zero_extent_semantics[0]
    assert zero.domain_id == "particles"
    assert zero.logical_field_resource_ids == (
        ResourceId("r0"), ResourceId("r1"), ResourceId("r2")
    )
    assert zero.logical_payload_bytes == 0
    assert (
        zero.allocation_noop_required,
        zero.pack_noop_required,
        zero.compute_noop_required,
        zero.reorder_noop_required,
        zero.unpack_noop_required,
    ) == (True, True, True, True, True)
    assert zero.runtime_identity_claimed is False
    assert zero.dispatch_claimed is False
    assert not hasattr(result, "physical_plan")
    assert not hasattr(result, "resource_model_records")


@pytest.mark.parametrize("a,b,expected", [
    (0, 0, 0), (1, 3, 4), (2**64 - 1, 0, 2**64 - 1),
])
def test_slice2_checked_u64_add_success_matrix(a, b, expected):
    assert _checked_u64_add_v1(a, b) == expected


@pytest.mark.parametrize("a,b,expected", [
    (0, 2**64 - 1, 0), (1, 65, 65), (3, 16, 48),
    (2**31 - 1, 16, (2**31 - 1) * 16), (2**64 - 1, 1, 2**64 - 1),
])
def test_slice2_checked_u64_mul_element_count_and_prospective_slot_matrix(a, b, expected):
    assert _checked_u64_mul_v1(a, b) == expected


@pytest.mark.parametrize("call", [
    lambda: _checked_u64_add_v1(2**64 - 1, 1),
    lambda: _checked_u64_mul_v1(2**64 - 1, 2),
    lambda: _checked_u64_mul_v1(2**63, 3),
    lambda: _checked_u64_align_up_v1(2**64 - 1, 8),
])
def test_slice2_checked_u64_arithmetic_rejects_overflow_before_result(call):
    with pytest.raises(LayoutIRResolutionErrorV1) as raised:
        call()
    assert raised.value.diagnostics[0].code == "LAY005"


@pytest.mark.parametrize("value,alignment,expected", [
    (0, 1, 0), (1, 1, 1), (1, 2, 2), (3, 4, 4), (65, 16, 80),
    (2**64 - 8, 8, 2**64 - 8),
])
def test_slice2_checked_u64_align_up_success_matrix(value, alignment, expected):
    assert _checked_u64_align_up_v1(value, alignment) == expected


@pytest.mark.parametrize("bad", [0, 3, -2, 2**64, True, 4.0])
def test_slice2_checked_u64_align_up_rejects_invalid_power_two_alignment(bad):
    with pytest.raises(LayoutIRResolutionErrorV1) as raised:
        _checked_u64_align_up_v1(3, bad)
    assert raised.value.diagnostics[0].code in {"LAY001", "LAY005"}


@pytest.mark.parametrize("bad", [True, -1, 2**64, 1.0, "1"])
def test_slice2_checked_u64_helpers_reject_nonexact_or_out_of_range_operands(bad):
    with pytest.raises(LayoutIRResolutionErrorV1) as raised:
        _checked_u64_add_v1(bad, 0)
    assert raised.value.diagnostics[0].code in {"LAY001", "LAY005"}


def test_slice2_resolution_is_pure_concurrent_and_hash_bound_to_all_canonical_inputs():
    ir = typed_ir()
    layout = layout_for(ir)
    typed_before = dump_module(ir)
    layout_before = __import__(
        "relativity_kernel_dsl.layout_ir_v1", fromlist=["dump_layout_ir_v1"]
    ).dump_layout_ir_v1(layout, ir)
    parameters = ((SymbolId("s0"), 3),)
    first = resolve_layout_domains_v1(layout, ir, EntryId("e0"), parameters)
    second = resolve_layout_domains_v1(
        layout, ir, EntryId("e0"), ((SymbolId("s0"), 65),)
    )
    assert first.runtime_parameters_sha256 != second.runtime_parameters_sha256
    assert first.resolution_sha256 != second.resolution_sha256
    assert dump_module(ir) == typed_before
    assert __import__(
        "relativity_kernel_dsl.layout_ir_v1", fromlist=["dump_layout_ir_v1"]
    ).dump_layout_ir_v1(layout, ir) == layout_before
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(
            lambda _: resolve_layout_domains_v1(layout, ir, EntryId("e0"), parameters),
            range(64),
        ))
    assert set(results) == {first}


def test_slice2_resolution_is_deterministic_in_fresh_hash_seeded_processes():
    script = r'''import hashlib
from relativity_kernel_dsl._ir_model import EntryId, ResourceId, SymbolId
from relativity_kernel_dsl.layout_ir_v1 import *
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module
source = "field x: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = 1\n"
ir = lower_module(parse(source), source_id="fresh.rfrk")
layout = LayoutIRModuleV1("relativity.layout-ir/v1", hashlib.sha256(dump_module(ir).encode()).hexdigest(), (IndexDomainV1("d", EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")), 65),), (), (StandaloneFieldV1(ResourceId("r0"), "d"),), ())
print(resolve_layout_domains_v1(layout, ir, EntryId("e0"), ((SymbolId("s0"), 65),)).resolution_sha256)
'''
    outputs = []
    for seed in ("1", "987654"):
        environment = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        outputs.append(subprocess.check_output(
            [sys.executable, "-c", script], cwd=os.getcwd(), env=environment, text=True
        ).strip())
    assert outputs[0] == outputs[1]
