from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
from pathlib import Path

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StandaloneFieldV1,
    StaticExtentV1, resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, plan_physical_layout_v1,
)
from relativity_kernel_dsl.layout_resource_projection_v1 import (
    LayoutResourceProjectionErrorV1, LayoutResourceProjectionResultV1,
    PhysicalEffectProjectionV1, PhysicalEffectReasonV1,
    project_layout_resources_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterKindV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1,
)
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module


SOURCE = """\
field src: vec3[]
field dst: vec4[]
field count_field: i32[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""


def fixture(extent: int, bundle_layout: str, *, keys=None):
    module = lower_module(parse(SOURCE), source_id="layout_slice7.rfrk")
    assert validate_module(module) == ()
    before = dump_module(module)
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(before.encode()).hexdigest(),
        (IndexDomainV1("particles", StaticExtentV1(extent), extent),),
        (FieldBundleV1("particle_io", "particles", (
            ("position", M.ResourceId("r0")), ("output", M.ResourceId("r1")))),),
        (StandaloneFieldV1(M.ResourceId("r2"), "particles"),), (),
    )
    resolved = resolve_layout_domains_v1(layout, module, M.EntryId("e0"), ())
    requests = (
        BundleLayoutRequestV1("particle_io", bundle_layout),
        StandaloneLayoutRequestV1(M.ResourceId("r2"), "DENSE"),
    )
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    result = project_layout_resources_v1(module, M.EntryId("e0"), (), layout, resolved, plan)
    assert dump_module(module) == before
    return module, layout, resolved, plan, result


def _mode_map(result):
    return tuple((item.buffer_id, item.mode) for item in result.physical_effects)


def _assert_lay(code, call):
    with pytest.raises(LayoutResourceProjectionErrorV1) as caught:
        call()
    assert caught.value.diagnostics[0].code == code
    return caught.value


def test_slice7_records_are_exact_frozen_slotted_and_result_has_no_execution_graph():
    expected = {
        PhysicalEffectReasonV1: ("logical_resource_id", "logical_mode", "role"),
        PhysicalEffectProjectionV1: ("buffer_id", "mode", "reasons"),
        LayoutResourceProjectionResultV1: (
            "schema", "entry_id", "closure_function_ids", "logical_effects",
            "logical_resource_order", "physical_effects", "logical_descriptors",
            "physical_bindings",
        ),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    result = fixture(1, "SOA")[4]
    assert not hasattr(result, "__dict__")
    assert not hasattr(result, "execution_graph")
    with pytest.raises(FrozenInstanceError):
        result.schema = "drift"  # type: ignore[misc]


@pytest.mark.parametrize("extent", [0, 1, 3, 65])
@pytest.mark.parametrize("bundle_layout", ["SOA", "AOS", "MORTON_SOA", "MORTON_AOS"])
def test_slice7_five_layout_projection_order_modes_metadata_and_aos_merge(extent, bundle_layout):
    keys = tuple((index * 17) % 5 for index in range(extent)) if bundle_layout.startswith("MORTON") else None
    _, _, _, plan, result = fixture(extent, bundle_layout, keys=keys)
    by_resource = {item.resource_id: item for item in plan.accesses}
    dst = by_resource[M.ResourceId("r1")]
    src = by_resource[M.ResourceId("r0")]
    expected = []
    if bundle_layout.startswith("MORTON"):
        expected.append((dst.permutation.logical_to_physical_buffer_id, M.AccessMode.READ))
    expected.append((dst.buffer_id, M.AccessMode.WRITE))
    if bundle_layout.startswith("MORTON"):
        expected.append((src.permutation.logical_to_physical_buffer_id, M.AccessMode.READ))
    expected.append((src.buffer_id, M.AccessMode.READ))
    dense = []
    for buffer_id, mode in expected:
        for index, (known, known_mode) in enumerate(dense):
            if known == buffer_id:
                dense[index] = (known, known_mode if known_mode is mode else M.AccessMode.READWRITE)
                break
        else:
            dense.append((buffer_id, mode))
    assert _mode_map(result) == tuple(dense)
    if bundle_layout in {"AOS", "MORTON_AOS"}:
        payload = result.physical_effects[-1]
        assert payload.mode is M.AccessMode.READWRITE
        assert tuple(reason.logical_resource_id for reason in payload.reasons) == (
            M.ResourceId("r1"), M.ResourceId("r0"))
    if bundle_layout.startswith("MORTON"):
        metadata = result.physical_effects[0]
        assert metadata.mode is M.AccessMode.READ
        assert len(metadata.reasons) == 2
        assert plan.accesses[0].permutation.physical_to_logical_buffer_id not in {
            item.buffer_id for item in result.physical_effects}


def test_slice7_soa_dense_order_is_exact_and_unreferenced_dense_buffer_still_has_descriptor_binding():
    _, _, _, plan, result = fixture(3, "SOA")
    assert _mode_map(result) == (
        ("physical:bundle:particle_io:member:r1:soa", M.AccessMode.WRITE),
        ("physical:bundle:particle_io:member:r0:soa", M.AccessMode.READ),
    )
    assert tuple(item.resource_id for item in result.logical_descriptors) == tuple(
        item.id for item in plan.buffers)
    assert result.logical_descriptors[-1].resource_id == "physical:resource:r2:dense"


def test_slice7_descriptors_are_exact_u8_capacity_dense_capability_domains_lifetime_and_plan_provenance():
    _, _, _, plan, result = fixture(3, "MORTON_AOS", keys=(2, 0, 1))
    projected = {item.buffer_id: item.mode for item in result.physical_effects}
    for buffer, descriptor in zip(plan.buffers, result.logical_descriptors):
        assert type(descriptor) is LogicalResourceDescriptorV1
        assert descriptor.resource_id == buffer.id
        assert descriptor.debug_name == buffer.id
        assert descriptor.dtype is DTypeV1.U8
        assert descriptor.shape == (buffer.capacity_bytes,)
        assert descriptor.logical_byte_length == buffer.capacity_bytes
        assert descriptor.layout is LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1
        expected = {
            M.AccessMode.READ: AccessCapabilityV1.READ,
            M.AccessMode.WRITE: AccessCapabilityV1.WRITE,
            M.AccessMode.READWRITE: AccessCapabilityV1.READ_WRITE,
        }.get(projected.get(buffer.id), AccessCapabilityV1.READ)
        assert descriptor.access_capability is expected
        assert descriptor.permitted_domains == (
            MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY)
        assert descriptor.lifetime is LifetimeV1.GRAPH
        assert descriptor.provenance.kind == "physical-layout-plan/v1"
        assert descriptor.provenance.reference.endswith("#" + buffer.id)


def test_slice7_zero_and_nonzero_bindings_are_exact_recording_facts_and_validate_through_resource_model():
    for extent in (0, 3):
        _, _, _, plan, result = fixture(extent, "MORTON_SOA", keys=tuple(range(extent)))
        assert validate_physical_binding_snapshots_v1(
            result.logical_descriptors, result.physical_bindings) == result.physical_bindings
        assert len({item.allocation_id for item in result.physical_bindings if item.allocation_id}) == sum(
            item.capacity_bytes > 0 for item in plan.buffers)
        for buffer, snapshot in zip(plan.buffers, result.physical_bindings):
            binding = snapshot.bindings[0]
            assert binding.resource_id == buffer.id
            assert (binding.offset_bytes, binding.length_bytes) == (0, buffer.capacity_bytes)
            assert (binding.alias_group_id, binding.alias_root_resource_id,
                    binding.view_parent_resource_id) == (None, None, None)
            if buffer.capacity_bytes == 0:
                assert (snapshot.allocation_id, snapshot.generation, snapshot.adapter_id,
                        snapshot.adapter_kind, snapshot.storage_mode, snapshot.visibility,
                        snapshot.release_ownership, snapshot.handle_reference) == (None,) * 8
                assert (snapshot.requested_alignment, snapshot.adapter_required_alignment) == (1, 1)
            else:
                assert snapshot.generation == 1
                assert snapshot.adapter_kind is AdapterKindV1.RECORDING_BYTES
                assert snapshot.storage_mode is StorageModeV1.HOST
                assert snapshot.visibility is VisibilityV1.CPU_GPU
                assert snapshot.release_ownership is ReleaseOwnershipV1.ARENA_OWNED
                assert snapshot.requested_capacity_bytes == buffer.capacity_bytes
                assert snapshot.handle_reference.token == snapshot.allocation_id


def test_slice7_recomputes_helper_transitive_effects_and_does_not_trust_summaries():
    root = Path(__file__).resolve().parents[1]
    module = lower_module(parse((root / "tests/golden/poc0/helper_binding.rfrk").read_text()),
                          source_id="helper_binding.rfrk")
    assert validate_module(module) == ()
    domain = IndexDomainV1("d", StaticExtentV1(3), 3)
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (domain,), (), tuple(StandaloneFieldV1(item.id, "d") for item in module.resources), ())
    entry = module.entries[0]
    resolved = resolve_layout_domains_v1(layout, module, entry.id, ())
    requests = tuple(StandaloneLayoutRequestV1(item.id, "DENSE") for item in module.resources)
    plan = plan_physical_layout_v1(module, layout, resolved, requests)
    closure = tuple(item.id for item in module.functions)
    result = project_layout_resources_v1(module, entry.id, closure, layout, resolved, plan)
    assert result.logical_effects == entry.effects
    assert result.logical_resource_order == entry.resource_order
    assert tuple(item.mode for item in result.physical_effects) == tuple(
        item.mode for item in entry.effects)
    for forged in (
        replace(module, entries=(replace(entry, effects=()),)),
        replace(module, entries=(replace(entry, resource_order=tuple(reversed(entry.resource_order))),)),
    ):
        _assert_lay("LAY011", lambda forged=forged: project_layout_resources_v1(
            forged, entry.id, closure, layout, resolved, plan))


@pytest.mark.parametrize("attack", ["access", "mapping", "order", "permutation", "metadata"])
def test_slice7_rejects_forged_plan_access_mapping_order_permutation_or_omitted_metadata_lay011(attack):
    module, layout, resolved, plan, _ = fixture(3, "MORTON_SOA", keys=(2, 0, 1))
    if attack == "access":
        bad = replace(plan, accesses=(replace(plan.accesses[0], payload_size=4),) + plan.accesses[1:])
    elif attack == "mapping":
        bad = replace(plan, accesses=(replace(plan.accesses[0], buffer_id=plan.accesses[1].buffer_id),) + plan.accesses[1:])
    elif attack == "order":
        bad = replace(plan, logical_resource_order=tuple(reversed(plan.logical_resource_order)))
    elif attack == "permutation":
        p = plan.accesses[0].permutation
        bad = replace(plan, accesses=(replace(plan.accesses[0], permutation=replace(
            p, logical_to_physical=(0, 1, 2))),) + plan.accesses[1:])
    else:
        metadata_id = plan.accesses[0].permutation.logical_to_physical_buffer_id
        bad = replace(plan, buffers=tuple(item for item in plan.buffers if item.id != metadata_id))
    _assert_lay("LAY011", lambda: project_layout_resources_v1(
        module, M.EntryId("e0"), (), layout, resolved, bad))


def test_slice7_rejects_nonexact_bool_subclass_mutable_and_alias_inputs_without_mutation():
    module, layout, resolved, plan, _ = fixture(3, "AOS")
    class ModuleSubclass(M.IRModule):
        pass
    attacks = (
        (replace(plan, buffers=(replace(plan.buffers[0], capacity_bytes=True),) + plan.buffers[1:]), ()),
        (plan, []),
        (plan, (M.FunctionId("f0"), M.FunctionId("f0"))),
        (plan, (), ModuleSubclass(*tuple(getattr(module, field.name) for field in fields(M.IRModule)))),
    )
    for attack in attacks:
        bad_plan, closure, *module_override = attack
        _assert_lay("LAY011", lambda bad_plan=bad_plan, closure=closure,
                    bad_module=module_override[0] if module_override else module:
                    project_layout_resources_v1(
                        bad_module, M.EntryId("e0"), closure, layout, resolved, bad_plan))


def test_slice7_is_deterministic_concurrent_and_does_not_mutate_existing_resource_model_state():
    module, layout, resolved, plan, expected = fixture(65, "MORTON_AOS", keys=tuple(i % 7 for i in range(65)))
    existing_descriptors = expected.logical_descriptors
    existing_bindings = expected.physical_bindings
    before = (repr(existing_descriptors), repr(existing_bindings), dump_module(module))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: project_layout_resources_v1(
            module, M.EntryId("e0"), (), layout, resolved, plan), range(64)))
    assert set(results) == {expected}
    assert (repr(existing_descriptors), repr(existing_bindings), dump_module(module)) == before
