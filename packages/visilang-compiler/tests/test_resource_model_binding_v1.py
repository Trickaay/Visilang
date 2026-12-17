"""ResourceModel-v1 recording contract Slice 2: immutable physical bindings only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import json

import pytest

from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1,
    DeclarationOriginV1,
    DTypeV1,
    LayoutV1,
    LifetimeV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    ProvenanceReferenceV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
)
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterEvidenceKindV1,
    AdapterEvidenceV1,
    AdapterKindV1,
    BindingV1,
    OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1,
    StorageModeV1,
    VisibilityV1,
    dump_physical_binding_snapshots_v1,
    validate_physical_binding_snapshots_v1,
)


def _logical(resource_id: str = "r", *, shape=(4,), dtype=DTypeV1.U32,
             domains=(MemoryDomainV1.HOST, MemoryDomainV1.GPU)):
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, dtype, shape,
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        AccessCapabilityV1.READ_WRITE, domains, LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "binding", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _binding(resource_id="r", *, offset_bytes=0, length_bytes=16, **changes):
    values = dict(
        resource_id=resource_id, offset_bytes=offset_bytes, length_bytes=length_bytes,
        alias_group_id=None, alias_root_resource_id=None, view_parent_resource_id=None,
    )
    values.update(changes)
    return BindingV1(**values)


def _handle(adapter_id="recording-0", token="buffer-0"):
    return OpaqueHandleReferenceV1(adapter_id, "recording-buffer", token)


def _snapshot(**changes):
    values = dict(
        allocation_id="alloc-0", generation=1, adapter_id="recording-0",
        adapter_kind=AdapterKindV1.RECORDING_BYTES, requested_capacity_bytes=64,
        storage_mode=StorageModeV1.HOST, visibility=VisibilityV1.CPU,
        release_ownership=ReleaseOwnershipV1.ARENA_OWNED,
        requested_alignment=8, adapter_required_alignment=16,
        handle_reference=_handle(), adapter_evidence=(), bindings=(_binding(),),
    )
    values.update(changes)
    return PhysicalBindingSnapshotV1(**values)


def _empty(resource_id="z"):
    return PhysicalBindingSnapshotV1(
        allocation_id=None, generation=None, adapter_id=None, adapter_kind=None,
        requested_capacity_bytes=0, storage_mode=None, visibility=None,
        release_ownership=None, requested_alignment=1, adapter_required_alignment=1,
        handle_reference=None, adapter_evidence=(),
        bindings=(_binding(resource_id, length_bytes=0),),
    )


def _assert_code(code, call):
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def test_missing_wished_for_binding_api_is_red_then_exact_records_are_frozen_and_slotted():
    expected = {
        BindingV1: ("resource_id", "offset_bytes", "length_bytes", "alias_group_id",
                    "alias_root_resource_id", "view_parent_resource_id"),
        OpaqueHandleReferenceV1: ("adapter_id", "namespace", "token"),
        AdapterEvidenceV1: ("kind", "value"),
        PhysicalBindingSnapshotV1: (
            "allocation_id", "generation", "adapter_id", "adapter_kind",
            "requested_capacity_bytes", "storage_mode", "visibility",
            "release_ownership", "requested_alignment", "adapter_required_alignment",
            "handle_reference", "adapter_evidence", "bindings",
        ),
    }
    for record, names in expected.items():
        assert tuple(f.name for f in fields(record)) == names
    snapshot = _snapshot()
    for value, field_name in (
        (snapshot, "generation"),
        (snapshot.handle_reference, "token"),
        (snapshot.bindings[0], "length_bytes"),
    ):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, field_name, 1)


def test_closed_enums_are_exact_and_no_residency_commitment_or_state_fields_exist():
    assert tuple(AdapterKindV1) == (AdapterKindV1.RECORDING_BYTES, AdapterKindV1.SDL3_GPU, AdapterKindV1.METAL)
    assert tuple(StorageModeV1) == (StorageModeV1.HOST, StorageModeV1.GPU_PRIVATE, StorageModeV1.SHARED, StorageModeV1.ADAPTER_OPAQUE)
    assert tuple(VisibilityV1) == (VisibilityV1.CPU, VisibilityV1.GPU, VisibilityV1.CPU_GPU)
    assert tuple(ReleaseOwnershipV1) == (ReleaseOwnershipV1.ARENA_OWNED, ReleaseOwnershipV1.ADAPTER_OWNED, ReleaseOwnershipV1.EXTERNAL_BORROWED)
    forbidden = {"resident_bytes", "committed_bytes", "residency", "current_state", "last_writer", "arena", "native_handle"}
    assert forbidden.isdisjoint(f.name for f in fields(PhysicalBindingSnapshotV1))


def test_scalar_and_nonzero_bindings_validate_against_exact_logical_tuple():
    scalar = _logical("scalar", shape=(), dtype=DTypeV1.F64)
    vector = _logical("r")
    snapshots = (
        _snapshot(allocation_id="a0", requested_capacity_bytes=8,
                  handle_reference=_handle(token="scalar-buffer"),
                  bindings=(_binding("scalar", length_bytes=8),)),
        _snapshot(),
    )
    assert validate_physical_binding_snapshots_v1((scalar, vector), snapshots) == snapshots


def test_zero_bytes_require_exact_empty_binding_without_allocation_handle_or_runtime_fact():
    logical = _logical("z", shape=(9, 0, U64_MAX))
    assert validate_physical_binding_snapshots_v1((logical,), (_empty(),)) == (_empty(),)
    for changes in (
        {"allocation_id": "a"}, {"generation": 1}, {"adapter_id": "x"},
        {"adapter_kind": AdapterKindV1.RECORDING_BYTES}, {"storage_mode": StorageModeV1.HOST},
        {"visibility": VisibilityV1.CPU}, {"release_ownership": ReleaseOwnershipV1.ARENA_OWNED},
        {"handle_reference": _handle()},
        {"adapter_evidence": (AdapterEvidenceV1(AdapterEvidenceKindV1.NATIVE_STORAGE_MODE, "HOST"),)},
    ):
        _assert_code("RM005", lambda changes=changes: validate_physical_binding_snapshots_v1(
            (logical,), (_empty().__class__(**{**{f.name: getattr(_empty(), f.name) for f in fields(PhysicalBindingSnapshotV1)}, **changes}),)
        ))


def test_nonzero_resource_has_exactly_one_binding_and_every_logical_id_is_covered():
    logical = (_logical("r"),)
    _assert_code("RM002", lambda: validate_physical_binding_snapshots_v1(logical, ()))
    _assert_code("RM002", lambda: validate_physical_binding_snapshots_v1(logical, (_snapshot(bindings=()),)))
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(logical, (_snapshot(bindings=(_binding(), _binding())),)))
    _assert_code("RM002", lambda: validate_physical_binding_snapshots_v1(logical, (_snapshot(bindings=(_binding("unknown"),)),)))


def test_duplicate_resource_allocation_ids_and_allocation_generations_are_rejected():
    logical = (_logical("r"), _logical("s"))
    duplicate_allocation = (_snapshot(), _snapshot(bindings=(_binding("s"),)))
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(logical, duplicate_allocation))
    duplicate_resource_ids = (_logical("r"), _logical("r"))
    _assert_code("RM002", lambda: validate_physical_binding_snapshots_v1(duplicate_resource_ids, (_snapshot(),)))
    reused_generation = (_snapshot(), _snapshot(allocation_id="alloc-0", generation=2, bindings=(_binding("s"),), handle_reference=_handle(token="buffer-1")))
    _assert_code("RM002", lambda: validate_physical_binding_snapshots_v1(logical, reused_generation))


@pytest.mark.parametrize("field,value", [
    ("generation", 0), ("generation", -1), ("generation", True),
    ("requested_capacity_bytes", -1), ("requested_capacity_bytes", True),
    ("requested_alignment", 0), ("requested_alignment", 3), ("requested_alignment", True),
    ("adapter_required_alignment", 6),
])
def test_rm003_rejects_invalid_u64_capacity_generation_and_power_of_two_alignment(field, value):
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(**{field: value}),)))


def test_binding_length_capacity_checked_end_and_effective_alignment_are_enforced():
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(bindings=(_binding(length_bytes=15),)),)))
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(requested_capacity_bytes=20, bindings=(_binding(offset_bytes=16),)),)))
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(requested_capacity_bytes=U64_MAX, bindings=(_binding(offset_bytes=U64_MAX, length_bytes=16),)),)))
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(bindings=(_binding(offset_bytes=8),)),)))
    assert validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(bindings=(_binding(offset_bytes=16),)),))


class IntSubclass(int): pass
class StringSubclass(str): pass
class TupleSubclass(tuple): pass
class ThrowingValue:
    def __eq__(self, other): raise AssertionError("must not compare hostile value")
    def __iter__(self): raise AssertionError("must not iterate hostile value")
    def __str__(self): raise AssertionError("must not stringify hostile value")
    def __hash__(self): raise AssertionError("must not hash hostile value")


@pytest.mark.parametrize("field,value", [
    ("allocation_id", ""), ("allocation_id", StringSubclass("a")), ("generation", IntSubclass(1)),
    ("adapter_id", ""), ("adapter_kind", "RECORDING_BYTES"),
    ("storage_mode", "HOST"), ("visibility", "CPU"), ("release_ownership", "ARENA_OWNED"),
    ("adapter_evidence", []), ("adapter_evidence", TupleSubclass(())),
    ("bindings", []), ("bindings", TupleSubclass((_binding(),))),
])
def test_rm001_and_rm002_reject_nonexact_scalars_subclasses_and_mutable_collections(field, value):
    code = "RM002" if field in {"allocation_id", "adapter_id"} else "RM001"
    if field == "generation": code = "RM003"
    _assert_code(code, lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(**{field: value}),)))


def test_custom_throwing_and_mutated_nested_records_are_rejected_without_observation():
    _assert_code("RM001", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(adapter_kind=ThrowingValue()),)))
    binding = _binding()
    object.__setattr__(binding, "offset_bytes", ThrowingValue())
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(bindings=(binding,)),)))
    handle = _handle()
    object.__setattr__(handle, "token", [])
    _assert_code("RM001", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(handle_reference=handle),)))


@pytest.mark.parametrize("snapshot", [
    _snapshot(storage_mode=StorageModeV1.HOST, visibility=VisibilityV1.GPU),
    _snapshot(storage_mode=StorageModeV1.GPU_PRIVATE, visibility=VisibilityV1.CPU),
    _snapshot(storage_mode=StorageModeV1.SHARED, visibility=VisibilityV1.CPU),
    _snapshot(storage_mode=StorageModeV1.ADAPTER_OPAQUE, visibility=VisibilityV1.CPU_GPU),
    _snapshot(adapter_kind=AdapterKindV1.SDL3_GPU, storage_mode=StorageModeV1.HOST, visibility=VisibilityV1.CPU),
    _snapshot(adapter_kind=AdapterKindV1.METAL, storage_mode=StorageModeV1.ADAPTER_OPAQUE, visibility=VisibilityV1.GPU),
])
def test_rm005_rejects_contradictory_adapter_storage_visibility_combinations(snapshot):
    _assert_code("RM005", lambda: validate_physical_binding_snapshots_v1((_logical(),), (snapshot,)))


def test_storage_visibility_must_be_permitted_by_logical_domains():
    _assert_code("RM005", lambda: validate_physical_binding_snapshots_v1(
        (_logical(domains=(MemoryDomainV1.GPU,)),), (_snapshot(),)
    ))


def test_sdl3_is_adapter_opaque_and_unobserved_metal_shared_is_rejected():
    sdl = _snapshot(adapter_kind=AdapterKindV1.SDL3_GPU, storage_mode=StorageModeV1.ADAPTER_OPAQUE,
                    visibility=VisibilityV1.GPU)
    assert validate_physical_binding_snapshots_v1((_logical(),), (sdl,))
    metal_shared = _snapshot(adapter_kind=AdapterKindV1.METAL, storage_mode=StorageModeV1.SHARED,
                             visibility=VisibilityV1.CPU_GPU)
    # Recording Slice 2 has no authority to manufacture observed Metal evidence.
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1((_logical(),), (metal_shared,)))


def test_recording_adapter_cannot_launder_native_evidence_and_shared_is_simulation_only():
    evidence = AdapterEvidenceV1(AdapterEvidenceKindV1.NATIVE_STORAGE_MODE, "SHARED")
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(adapter_evidence=(evidence,)),)))
    simulated = _snapshot(storage_mode=StorageModeV1.SHARED, visibility=VisibilityV1.CPU_GPU)
    assert validate_physical_binding_snapshots_v1((_logical(),), (simulated,)) == (simulated,)
    assert simulated.adapter_evidence == ()


def test_handle_is_exact_adapter_scoped_identity_and_alias_laundering_is_rejected():
    logical = (_logical("r"), _logical("s"))
    second = _snapshot(allocation_id="alloc-1", bindings=(_binding("s"),))
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1(logical, (_snapshot(), second)))
    wrong_scope = _snapshot(handle_reference=_handle(adapter_id="other"))
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1((_logical(),), (wrong_scope,)))
    _assert_code("RM001", lambda: validate_physical_binding_snapshots_v1((_logical(),), (_snapshot(handle_reference=object()),)))


def test_alias_ancestry_fields_remain_bounded_and_slice3_rejects_invalid_placeholders():
    aliased = _binding(alias_group_id="g", alias_root_resource_id="r", view_parent_resource_id="parent")
    snapshot = _snapshot(bindings=(aliased,))
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1((_logical(),), (snapshot,)))
    for field in ("alias_group_id", "alias_root_resource_id", "view_parent_resource_id"):
        _assert_code("RM001", lambda field=field: validate_physical_binding_snapshots_v1(
            (_logical(),), (_snapshot(bindings=(_binding(**{field: ""}),)),)
        ))


def test_dump_is_canonical_deterministic_concurrent_and_contains_only_recorded_facts():
    logical = (_logical(),)
    snapshots = (_snapshot(),)
    expected = dump_physical_binding_snapshots_v1(logical, snapshots)
    payload = json.loads(expected)
    assert payload["schema"] == "relativity.resource-model.physical-binding-snapshots/v1"
    assert payload["snapshots"][0]["requested_capacity_bytes"] == 64
    assert "resident_bytes" not in expected and "committed_bytes" not in expected and "native_handle" not in expected
    assert expected == json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert set(pool.map(lambda _: dump_physical_binding_snapshots_v1(logical, snapshots), range(200))) == {expected}
