from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json

import pytest

from relativity_kernel_dsl._ir_model import EntryId, ResourceId, VEC2, buffer_type
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1,
    IndexDomainV1,
    LayoutIRModuleV1,
    StandaloneFieldV1,
    StaticExtentV1,
    resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1,
    MemberLayoutV1,
    PaddingSpanV1,
    PhysicalAccessPlanV1,
    PhysicalBufferPlanV1,
    PhysicalLayoutErrorV1,
    PhysicalLayoutPlanV1,
    RecordLayoutV1,
    StandaloneLayoutRequestV1,
    address_for_logical_index_v1,
    dump_physical_layout_v1,
    plan_physical_layout_v1,
    validate_physical_layout_v1,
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


def fixture(extent=3):
    module = lower_module(parse(SOURCE), source_id="layout_slice3.rfrk")
    assert validate_module(module) == ()
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1",
        hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1("particles", StaticExtentV1(extent), extent),),
        (FieldBundleV1("particle_io", "particles", (
            ("position", ResourceId("r0")), ("output", ResourceId("r1")))),),
        (StandaloneFieldV1(ResourceId("r2"), "particles"),),
        (),
    )
    resolved = resolve_layout_domains_v1(layout, module, EntryId("e0"), ())
    return module, layout, resolved


def requests(bundle_layout="AOS"):
    return (
        BundleLayoutRequestV1("particle_io", bundle_layout),
        StandaloneLayoutRequestV1(ResourceId("r2"), "DENSE"),
    )


def diagnostic_codes(plan, module, layout, resolved, request_set):
    return tuple(item.code for item in validate_physical_layout_v1(
        plan, module, layout, resolved, request_set))


def test_slice3_aos_uses_canonical_little_endian_abi_padding_and_id_derived_accesses():
    module, layout, resolved = fixture(3)
    plan = plan_physical_layout_v1(module, layout, resolved, requests("AOS"))

    assert type(plan) is PhysicalLayoutPlanV1
    assert plan.schema == "relativity.physical-layout/v1"
    assert plan.endian == "little"
    assert plan.canonical_content_order == (
        ResourceId("r0"), ResourceId("r1"), ResourceId("r2"))
    assert plan.logical_resource_order == (ResourceId("r1"), ResourceId("r0"))
    assert tuple(buffer.id for buffer in plan.buffers) == (
        "physical:bundle:particle_io:aos", "physical:resource:r2:dense")
    bundle = plan.buffers[0]
    assert bundle.layout == "AOS"
    assert bundle.extent == 3
    assert bundle.element_stride == 32
    assert bundle.alignment == 16
    assert bundle.capacity_bytes == 96
    assert bundle.empty is False
    assert bundle.allocation_identity is None
    assert bundle.record_layout == RecordLayoutV1(
        (
            MemberLayoutV1(ResourceId("r0"), 0, 12, 16, 16),
            MemberLayoutV1(ResourceId("r1"), 16, 16, 16, 16),
        ),
        (PaddingSpanV1(12, 4),),
        32,
        16,
    )
    standalone = plan.buffers[1]
    assert (standalone.layout, standalone.element_stride, standalone.alignment,
            standalone.capacity_bytes, standalone.record_layout) == ("DENSE", 4, 4, 12, None)
    assert plan.accesses == (
        PhysicalAccessPlanV1(ResourceId("r0"), bundle.id, 0, 32, 12, 16, 16, 3, None),
        PhysicalAccessPlanV1(ResourceId("r1"), bundle.id, 16, 32, 16, 16, 16, 3, None),
        PhysicalAccessPlanV1(ResourceId("r2"), standalone.id, 0, 4, 4, 4, 4, 3, None),
    )
    assert all(name not in dump_physical_layout_v1(plan, module, layout, resolved, requests())
               for name in ("src", "dst", "count_field", "position", "output"))
    with pytest.raises(FrozenInstanceError):
        plan.endian = "big"


def test_slice3_soa_is_one_buffer_per_bundle_member_then_standalone_in_sidecar_order():
    module, layout, resolved = fixture(65)
    plan = plan_physical_layout_v1(module, layout, resolved, requests("SOA"))
    assert tuple((item.id, item.layout, item.element_stride, item.alignment,
                  item.capacity_bytes, item.record_layout) for item in plan.buffers) == (
        ("physical:bundle:particle_io:member:r0:soa", "SOA", 16, 16, 1040, None),
        ("physical:bundle:particle_io:member:r1:soa", "SOA", 16, 16, 1040, None),
        ("physical:resource:r2:dense", "DENSE", 4, 4, 260, None),
    )
    assert tuple((item.resource_id, item.base_offset, item.element_stride,
                  item.payload_size, item.slot_size, item.alignment) for item in plan.accesses) == (
        (ResourceId("r0"), 0, 16, 12, 16, 16),
        (ResourceId("r1"), 0, 16, 16, 16, 16),
        (ResourceId("r2"), 0, 4, 4, 4, 4),
    )
    assert validate_physical_layout_v1(plan, module, layout, resolved, requests("SOA")) == ()


@pytest.mark.parametrize("bundle_layout", ["DENSE", "dense", "AOS\x00"])
def test_slice3_bundle_requests_allow_exact_soa_or_aos_only(bundle_layout):
    module, layout, resolved = fixture()
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, layout, resolved, requests(bundle_layout))
    assert raised.value.diagnostics[0].code == "LAY006"


@pytest.mark.parametrize("request_set", [
    (),
    (BundleLayoutRequestV1("particle_io", "AOS"),),
    (StandaloneLayoutRequestV1(ResourceId("r2"), "DENSE"), BundleLayoutRequestV1("particle_io", "AOS")),
    (BundleLayoutRequestV1("particle_io", "AOS"), BundleLayoutRequestV1("particle_io", "SOA"), StandaloneLayoutRequestV1(ResourceId("r2"), "DENSE")),
    (BundleLayoutRequestV1("missing", "AOS"), StandaloneLayoutRequestV1(ResourceId("r2"), "DENSE")),
    (BundleLayoutRequestV1("particle_io", "AOS"), StandaloneLayoutRequestV1(ResourceId("r9"), "DENSE")),
    (BundleLayoutRequestV1("particle_io", "AOS"), StandaloneLayoutRequestV1(ResourceId("r2"), "SOA")),
])
def test_slice3_requests_are_exact_complete_unique_and_sidecar_ordered(request_set):
    module, layout, resolved = fixture()
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, layout, resolved, request_set)
    assert raised.value.diagnostics[0].code == "LAY006"


def test_slice3_complete_scalar_vector_abi_and_aos_tail_padding_matrix():
    source = """\
field i: i32[]
field u: u32[]
field f: f32[]
field v2: f32[]
field v3: vec3[]
field v4: vec4[]
kernel k(n: i32):
    for x in range(n):
        i[x] = 1
"""
    module = lower_module(parse(source), source_id="layout_slice3_abi.rfrk")
    module = replace(module, resources=module.resources[:3] +
                     (replace(module.resources[3], type=buffer_type(VEC2)),) + module.resources[4:])
    assert validate_module(module) == ()
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1("d", StaticExtentV1(1), 1),),
        (FieldBundleV1("tail", "d", (("v2", ResourceId("r3")), ("i", ResourceId("r0")))),),
        tuple(StandaloneFieldV1(ResourceId(f"r{index}"), "d") for index in (1, 2, 4, 5)), ())
    resolved = resolve_layout_domains_v1(layout, module, EntryId("e0"), ())
    request_set = (BundleLayoutRequestV1("tail", "AOS"),) + tuple(
        StandaloneLayoutRequestV1(ResourceId(f"r{index}"), "DENSE") for index in (1, 2, 4, 5))
    plan = plan_physical_layout_v1(module, layout, resolved, request_set)
    assert plan.buffers[0].record_layout == RecordLayoutV1(
        (MemberLayoutV1(ResourceId("r3"), 0, 8, 8, 8),
         MemberLayoutV1(ResourceId("r0"), 8, 4, 4, 4)),
        (PaddingSpanV1(12, 4),), 16, 8)
    facts = {item.resource_id: (item.payload_size, item.slot_size, item.alignment)
             for item in plan.accesses}
    assert facts == {
        ResourceId("r0"): (4, 4, 4), ResourceId("r1"): (4, 4, 4),
        ResourceId("r2"): (4, 4, 4), ResourceId("r3"): (8, 8, 8),
        ResourceId("r4"): (12, 16, 16), ResourceId("r5"): (16, 16, 16),
    }


def test_slice3_zero_extent_has_zero_capacity_exact_empty_flags_and_no_allocation_identity():
    module, layout, resolved = fixture(0)
    for bundle_layout in ("SOA", "AOS"):
        plan = plan_physical_layout_v1(module, layout, resolved, requests(bundle_layout))
        assert all(item.extent == 0 and item.capacity_bytes == 0 and item.empty is True
                   and item.allocation_identity is None for item in plan.buffers)
        assert all(item.logical_extent == 0 for item in plan.accesses)
        with pytest.raises(PhysicalLayoutErrorV1) as raised:
            address_for_logical_index_v1(plan.accesses[0], 0)
        assert raised.value.diagnostics[0].code == "LAY007"


def test_slice3_bounds_are_checked_before_u64_address_arithmetic():
    module, layout, resolved = fixture(3)
    access = plan_physical_layout_v1(module, layout, resolved, requests()).accesses[0]
    assert address_for_logical_index_v1(access, 0) == 0
    assert address_for_logical_index_v1(access, 2) == 64
    for index in (-1, 3, 2**64, True):
        with pytest.raises(PhysicalLayoutErrorV1) as raised:
            address_for_logical_index_v1(access, index)
        assert raised.value.diagnostics[0].code in {"LAY005", "LAY007"}


def test_slice3_rejects_stale_or_ambiguous_resolved_mapping_as_lay006():
    module, layout, resolved = fixture(3)
    stale = replace(resolved, extents=(4,))
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, layout, stale, requests())
    assert raised.value.diagnostics[0].code == "LAY006"


def test_slice3_capacity_overflow_is_lay005_without_partial_plan():
    module, layout, resolved = fixture(2**64 - 1)
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, layout, resolved, requests("SOA"))
    assert raised.value.diagnostics[0].code == "LAY005"


@pytest.mark.parametrize("attack,expected", [
    ("stride28", "LAY007"), ("vec3slot12", "LAY007"),
    ("overlap", "LAY008"), ("missing_padding", "LAY007"),
    ("noncanonical_padding", "LAY007"), ("wrong_endian", "LAY007"),
    ("wrong_capacity", "LAY007"), ("wrong_base", "LAY007"),
    ("nonexact_empty", "LAY007"), ("permutation", "LAY007"),
    ("reordered_buffers", "LAY006"), ("missing_buffer", "LAY006"),
    ("duplicate_buffer", "LAY006"), ("reordered_accesses", "LAY006"),
    ("missing_access", "LAY006"), ("duplicate_access", "LAY006"),
    ("missing_content_order", "LAY006"), ("duplicate_content_order", "LAY006"),
    ("unknown_content_order", "LAY006"), ("reordered_content_order", "LAY006"),
])
def test_slice3_independent_validator_recomputes_and_rejects_mutation_attacks(attack, expected):
    module, layout, resolved = fixture(3)
    request_set = requests("AOS")
    plan = plan_physical_layout_v1(module, layout, resolved, request_set)
    bundle = plan.buffers[0]
    record = bundle.record_layout
    assert record is not None
    if attack == "stride28":
        bad = replace(plan, buffers=(replace(bundle, element_stride=28),) + plan.buffers[1:])
    elif attack == "vec3slot12":
        members = (replace(record.members[0], slot_size=12), record.members[1])
        bad = replace(plan, buffers=(replace(bundle, record_layout=replace(record, members=members)),) + plan.buffers[1:])
    elif attack == "overlap":
        members = (record.members[0], replace(record.members[1], offset=8))
        bad = replace(plan, buffers=(replace(bundle, record_layout=replace(record, members=members)),) + plan.buffers[1:])
    elif attack == "missing_padding":
        bad = replace(plan, buffers=(replace(bundle, record_layout=replace(record, padding=())),) + plan.buffers[1:])
    elif attack == "noncanonical_padding":
        bad = replace(plan, buffers=(replace(bundle, record_layout=replace(record, padding=(PaddingSpanV1(13, 3), PaddingSpanV1(12, 1)))),) + plan.buffers[1:])
    elif attack == "wrong_endian":
        bad = replace(plan, endian="big")
    elif attack == "wrong_capacity":
        bad = replace(plan, buffers=(replace(bundle, capacity_bytes=95),) + plan.buffers[1:])
    elif attack == "wrong_base":
        bad = replace(plan, accesses=(replace(plan.accesses[0], base_offset=4),) + plan.accesses[1:])
    elif attack == "nonexact_empty":
        bad = replace(plan, buffers=(replace(bundle, empty=0),) + plan.buffers[1:])
    elif attack == "permutation":
        bad = replace(plan, accesses=(replace(plan.accesses[0], permutation=()),) + plan.accesses[1:])
    elif attack == "reordered_buffers":
        bad = replace(plan, buffers=tuple(reversed(plan.buffers)))
    elif attack == "missing_buffer":
        bad = replace(plan, buffers=plan.buffers[:-1])
    elif attack == "duplicate_buffer":
        bad = replace(plan, buffers=plan.buffers + (plan.buffers[0],))
    elif attack == "reordered_accesses":
        bad = replace(plan, accesses=tuple(reversed(plan.accesses)))
    elif attack == "missing_access":
        bad = replace(plan, accesses=plan.accesses[:-1])
    elif attack == "duplicate_access":
        bad = replace(plan, accesses=plan.accesses + (plan.accesses[0],))
    elif attack == "missing_content_order":
        bad = replace(plan, canonical_content_order=plan.canonical_content_order[:-1])
    elif attack == "duplicate_content_order":
        bad = replace(plan, canonical_content_order=plan.canonical_content_order + (plan.canonical_content_order[0],))
    elif attack == "unknown_content_order":
        bad = replace(plan, canonical_content_order=plan.canonical_content_order[:-1] + (ResourceId("r9"),))
    else:
        bad = replace(plan, canonical_content_order=tuple(reversed(plan.canonical_content_order)))
    assert diagnostic_codes(bad, module, layout, resolved, request_set)[0] == expected


def test_slice3_dump_is_exact_canonical_deterministic_and_concurrent():
    module, layout, resolved = fixture(1)
    request_set = requests("AOS")
    plan = plan_physical_layout_v1(module, layout, resolved, request_set)
    dumped = dump_physical_layout_v1(plan, module, layout, resolved, request_set)
    assert hashlib.sha256(dumped.encode("ascii")).hexdigest() == (
        "c335ad72a9b66bd783803328e4af2aaae2ccc6022e4a2388ea1b27875601aa0c")
    assert dumped.endswith("\n") and not dumped.endswith("\n\n") and "\r" not in dumped
    assert dumped == json.dumps(json.loads(dumped), ensure_ascii=True, allow_nan=False,
                                sort_keys=True, separators=(",", ":")) + "\n"
    decoded = json.loads(dumped)
    assert decoded["schema"] == "relativity.physical-layout/v1"
    assert decoded["endian"] == "little"
    assert decoded["buffers"][0]["record_layout"]["padding"] == [
        {"kind": "PaddingSpanV1", "offset": 12, "size": 4}]
    assert decoded["logical_resource_order"] == [
        {"kind": "ResourceId", "value": "r1"}, {"kind": "ResourceId", "value": "r0"}]
    assert decoded["canonical_content_order"] == [
        {"kind": "ResourceId", "value": "r0"}, {"kind": "ResourceId", "value": "r1"},
        {"kind": "ResourceId", "value": "r2"}]
    with ThreadPoolExecutor(max_workers=8) as pool:
        plans = tuple(pool.map(
            lambda _: plan_physical_layout_v1(module, layout, resolved, request_set), range(64)))
        dumps = tuple(pool.map(
            lambda item: dump_physical_layout_v1(item, module, layout, resolved, request_set), plans))
    assert set(plans) == {plan}
    assert set(dumps) == {dumped}
    assert dump_module(module) == dump_module(module)
