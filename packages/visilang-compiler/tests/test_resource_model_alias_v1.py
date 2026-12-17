"""ResourceModel-v1 recording contract Slice 3: aliases and contiguous views."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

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
    IntervalRelationV1,
    OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1,
    StorageModeV1,
    VisibilityV1,
    deterministic_alias_sets_v1,
    interval_relation_v1,
    intervals_overlap_v1,
    validate_physical_binding_snapshots_v1,
)


def _logical(resource_id: str, byte_length: int) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (byte_length,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        AccessCapabilityV1.READ_WRITE, (MemoryDomainV1.HOST,), LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "alias-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _binding(resource_id: str, offset: int, length: int, *, group: str | None = None,
             root: str | None = None, parent: str | None = None) -> BindingV1:
    return BindingV1(resource_id, offset, length, group, root, parent)


def _evidence() -> tuple[AdapterEvidenceV1, ...]:
    return (AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, "TRUE"),)


def _snapshot(*bindings: BindingV1, allocation_id: str = "alloc", generation: int = 1,
              token: str = "buffer", evidence: tuple[AdapterEvidenceV1, ...] = (),
              capacity: int = 256) -> PhysicalBindingSnapshotV1:
    return PhysicalBindingSnapshotV1(
        allocation_id, generation, "recording-0", AdapterKindV1.RECORDING_BYTES,
        capacity, StorageModeV1.HOST, VisibilityV1.CPU,
        ReleaseOwnershipV1.ARENA_OWNED, 1, 1,
        OpaqueHandleReferenceV1("recording-0", "buffer", token), evidence,
        tuple(bindings),
    )


def _assert_code(code: str, call) -> ResourceModelValidationErrorV1:
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def test_slice3_closed_enums_freeze_interval_and_handle_evidence_vocabulary():
    assert tuple(IntervalRelationV1) == (
        IntervalRelationV1.DISJOINT, IntervalRelationV1.TOUCHING,
        IntervalRelationV1.EQUAL, IntervalRelationV1.PARTIAL_OVERLAP,
        IntervalRelationV1.CONTAINS, IntervalRelationV1.CONTAINED_BY,
        IntervalRelationV1.ZERO_LENGTH,
    )
    assert tuple(AdapterEvidenceKindV1) == (
        AdapterEvidenceKindV1.NATIVE_STORAGE_MODE,
        AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE,
    )


@pytest.mark.parametrize(
    ("left", "right", "relation", "overlap"),
    [
        ((0, 4), (8, 4), IntervalRelationV1.DISJOINT, False),
        ((0, 4), (4, 4), IntervalRelationV1.TOUCHING, False),
        ((4, 4), (0, 4), IntervalRelationV1.TOUCHING, False),
        ((2, 6), (2, 6), IntervalRelationV1.EQUAL, True),
        ((0, 6), (4, 6), IntervalRelationV1.PARTIAL_OVERLAP, True),
        ((4, 6), (0, 6), IntervalRelationV1.PARTIAL_OVERLAP, True),
        ((0, 12), (4, 4), IntervalRelationV1.CONTAINS, True),
        ((4, 4), (0, 12), IntervalRelationV1.CONTAINED_BY, True),
        ((0, 0), (0, 0), IntervalRelationV1.ZERO_LENGTH, False),
        ((4, 0), (0, 12), IntervalRelationV1.ZERO_LENGTH, False),
        ((0, 12), (4, 0), IntervalRelationV1.ZERO_LENGTH, False),
        ((U64_MAX - 8, 8), (U64_MAX - 4, 4), IntervalRelationV1.CONTAINS, True),
    ],
)
def test_pure_half_open_interval_oracles_cover_every_relation(left, right, relation, overlap):
    assert interval_relation_v1(*left, *right) is relation
    assert intervals_overlap_v1(*left, *right) is overlap


class IntSubclass(int):
    pass


class StringSubclass(str):
    pass


class TupleSubclass(tuple):
    pass


class ThrowingValue:
    def __eq__(self, other):
        raise AssertionError("must not compare hostile value")

    def __index__(self):
        raise AssertionError("must not coerce hostile value")

    def __hash__(self):
        raise AssertionError("must not hash hostile value")


@pytest.mark.parametrize("args", [
    (True, 1, 0, 1), (IntSubclass(0), 1, 0, 1), (-1, 1, 0, 1),
    (0, U64_MAX + 1, 0, 1), (U64_MAX, 1, 0, 1),
    (ThrowingValue(), 1, 0, 1),
])
def test_interval_oracles_fail_closed_on_bool_subclasses_hostile_values_and_overflow(args):
    _assert_code("RM003", lambda: interval_relation_v1(*args))
    _assert_code("RM003", lambda: intervals_overlap_v1(*args))


def test_two_to_five_level_contiguous_view_trees_validate_with_exact_immutable_ancestry():
    descriptors = tuple(_logical(name, size) for name, size in (
        ("root", 96), ("v1", 72), ("v2", 48), ("v3", 24), ("v4", 8),
    ))
    bindings = (
        _binding("root", 16, 96, group="g", root="root"),
        _binding("v1", 24, 72, group="g", root="root", parent="root"),
        _binding("v2", 32, 48, group="g", root="root", parent="v1"),
        _binding("v3", 40, 24, group="g", root="root", parent="v2"),
        _binding("v4", 48, 8, group="g", root="root", parent="v3"),
    )
    snapshots = (_snapshot(*bindings, capacity=128),)
    assert validate_physical_binding_snapshots_v1(descriptors, snapshots) == snapshots
    assert deterministic_alias_sets_v1(descriptors, snapshots) == (("root", "v1", "v2", "v3", "v4"),)
    with pytest.raises(FrozenInstanceError):
        bindings[1].view_parent_resource_id = "other"  # type: ignore[misc]


def test_alias_sets_are_deterministic_connected_components_not_input_order():
    descriptors = tuple(_logical(name, 16 if name != "root" else 64) for name in ("root", "z", "a", "solo"))
    bindings = (
        _binding("z", 8, 16, group="g", root="root", parent="root"),
        _binding("solo", 80, 16),
        _binding("root", 0, 64, group="g", root="root"),
        _binding("a", 20, 16, group="g", root="root", parent="root"),
    )
    snapshots = (
        _snapshot(bindings[0], bindings[2], bindings[3], capacity=128),
        _snapshot(bindings[1], allocation_id="solo", token="solo", capacity=128),
    )
    assert deterministic_alias_sets_v1(descriptors, snapshots) == (("a", "root", "z"),)


@pytest.mark.parametrize("bindings", [
    (_binding("r", 0, 32), _binding("v", 16, 16)),
    (_binding("r", 0, 32, group="g1", root="r"),
     _binding("v", 16, 16, group="g2", root="v")),
])
def test_overlapping_nonempty_bindings_require_one_declared_alias_group_and_valid_ancestry(bindings):
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(
        (_logical("r", 32), _logical("v", 16)), (_snapshot(*bindings),)
    ))


def test_touching_bindings_do_not_overlap_but_same_allocation_views_still_have_valid_ancestry():
    descriptors = (_logical("root", 32), _logical("left", 16), _logical("right", 16))
    bindings = (
        _binding("root", 0, 32, group="g", root="root"),
        _binding("left", 0, 16, group="g", root="root", parent="root"),
        _binding("right", 16, 16, group="g", root="root", parent="root"),
    )
    assert validate_physical_binding_snapshots_v1(descriptors, (_snapshot(*bindings),))
    assert not intervals_overlap_v1(0, 16, 16, 16)


def test_overlapping_siblings_are_intentional_only_in_the_same_group_and_root_tree():
    descriptors = (_logical("root", 64), _logical("a", 32), _logical("b", 32))
    valid = (
        _binding("root", 0, 64, group="g", root="root"),
        _binding("a", 8, 32, group="g", root="root", parent="root"),
        _binding("b", 24, 32, group="g", root="root", parent="root"),
    )
    assert validate_physical_binding_snapshots_v1(descriptors, (_snapshot(*valid),))
    bad = valid[:2] + (_binding("b", 24, 32, group="other", root="b"),)
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(descriptors, (_snapshot(*bad),)))


@pytest.mark.parametrize("bindings", [
    # Unknown parent; parent/root mismatch; self-cycle; two-node cycle.
    (_binding("r", 0, 32, group="g", root="r"),
     _binding("v", 0, 16, group="g", root="r", parent="missing")),
    (_binding("r", 0, 32, group="g", root="r"),
     _binding("v", 0, 16, group="g", root="other", parent="r")),
    (_binding("r", 0, 32, group="g", root="r", parent="r"),
     _binding("v", 0, 16, group="g", root="r", parent="r")),
    (_binding("r", 0, 32, group="g", root="r", parent="v"),
     _binding("v", 0, 16, group="g", root="r", parent="r")),
])
def test_unknown_inconsistent_and_cyclic_ancestry_is_rm007(bindings):
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(
        (_logical("r", 32), _logical("v", 16)), (_snapshot(*bindings),)
    ))


def test_view_must_be_contained_in_immediate_parent_and_root_with_exact_length_and_alignment():
    descriptors = (_logical("root", 32), _logical("v", 16))
    root = _binding("root", 16, 32, group="g", root="root")
    outside = _binding("v", 8, 16, group="g", root="root", parent="root")
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(descriptors, (_snapshot(root, outside),)))
    wrong_length = _binding("v", 16, 15, group="g", root="root", parent="root")
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1(descriptors, (_snapshot(root, wrong_length),)))
    misaligned_descriptors = (_logical("root", 32), _logical("v", 16))
    misaligned = _snapshot(root, _binding("v", 17, 16, group="g", root="root", parent="root"))
    object.__setattr__(misaligned, "requested_alignment", 8)
    _assert_code("RM003", lambda: validate_physical_binding_snapshots_v1(misaligned_descriptors, (misaligned,)))


def test_duplicate_binding_is_multiple_parent_or_diamond_attempt_and_is_rejected():
    descriptors = (_logical("root", 64), _logical("a", 48), _logical("v", 16))
    bindings = (
        _binding("root", 0, 64, group="g", root="root"),
        _binding("a", 0, 48, group="g", root="root", parent="root"),
        _binding("v", 8, 16, group="g", root="root", parent="root"),
        _binding("v", 8, 16, group="g", root="root", parent="a"),
    )
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(descriptors, (_snapshot(*bindings),)))


def test_parent_and_root_must_share_authoritative_allocation_generation_not_handle_identity():
    descriptors = (_logical("root", 32), _logical("v", 16))
    root = _snapshot(
        _binding("root", 0, 32, group="g", root="root"),
        generation=1, token="same", evidence=_evidence(),
    )
    stale = _snapshot(
        _binding("v", 0, 16, group="g", root="root", parent="root"),
        generation=2, token="same", evidence=_evidence(),
    )
    _assert_code("RM007", lambda: validate_physical_binding_snapshots_v1(descriptors, (root, stale)))


def test_equal_handles_different_allocations_need_explicit_nonauthoritative_adapter_evidence():
    descriptors = (_logical("a", 16), _logical("b", 16))
    first = _snapshot(_binding("a", 0, 16), allocation_id="a", token="same")
    second = _snapshot(_binding("b", 0, 16), allocation_id="b", token="same")
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1(descriptors, (first, second)))
    allowed = (
        _snapshot(_binding("a", 0, 16), allocation_id="a", token="same", evidence=_evidence()),
        _snapshot(_binding("b", 0, 16), allocation_id="b", token="same", evidence=_evidence()),
    )
    assert validate_physical_binding_snapshots_v1(descriptors, allowed) == allowed


def test_different_handles_same_allocation_generation_need_explicit_nonauthoritative_evidence():
    descriptors = (_logical("root", 32), _logical("v", 16))
    bindings = (
        _binding("root", 0, 32, group="g", root="root"),
        _binding("v", 0, 16, group="g", root="root", parent="root"),
    )
    denied = (
        _snapshot(bindings[0], token="one"),
        _snapshot(bindings[1], token="two"),
    )
    _assert_code("RM006", lambda: validate_physical_binding_snapshots_v1(descriptors, denied))
    allowed = (
        _snapshot(bindings[0], token="one", evidence=_evidence()),
        _snapshot(bindings[1], token="two", evidence=_evidence()),
    )
    assert validate_physical_binding_snapshots_v1(descriptors, allowed) == allowed


@pytest.mark.parametrize(("evidence", "code"), [
    ((AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, "FALSE"),), "RM006"),
    ((AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, StringSubclass("TRUE")),), "RM001"),
    ([AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, "TRUE")], "RM001"),
])
def test_handle_nonauthority_evidence_is_exact_immutable_and_cannot_be_laundered(evidence, code):
    snapshot = _snapshot(_binding("r", 0, 16), evidence=evidence)  # type: ignore[arg-type]
    _assert_code(code, lambda: validate_physical_binding_snapshots_v1(
        (_logical("r", 16),), (snapshot,)
    ))


def test_mutable_custom_and_throwing_alias_metadata_fail_without_coercion_or_observation():
    for field, value in (
        ("alias_group_id", []), ("alias_root_resource_id", StringSubclass("r")),
        ("view_parent_resource_id", ThrowingValue()),
    ):
        binding = _binding("r", 0, 16)
        object.__setattr__(binding, field, value)
        _assert_code("RM001", lambda binding=binding: validate_physical_binding_snapshots_v1(
            (_logical("r", 16),), (_snapshot(binding),)
        ))
    _assert_code("RM001", lambda: deterministic_alias_sets_v1(
        TupleSubclass((_logical("r", 16),)), (_snapshot(_binding("r", 0, 16)),)
    ))
