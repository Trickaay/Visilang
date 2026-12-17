"""ChannelV1 recording contract Slice 1: descriptor and exact triple binding join."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.channel_v1 import (
    CHANNEL_DIAGNOSTIC_CODES_SLICE1_V1,
    ChannelBindingSetV1,
    ChannelDeclarationOriginV1,
    ChannelDescriptorV1,
    ChannelDiagnosticV1,
    ChannelPayloadSemanticsV1,
    ChannelPolicyV1,
    ChannelProvenanceReferenceV1,
    ChannelValidationErrorV1,
    dump_channel_binding_set_v1,
    dump_channel_descriptor_v1,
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
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1,
    DeclarationOriginV1,
    DTypeV1,
    LayoutV1,
    LifetimeV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    ProvenanceReferenceV1,
    U64_MAX,
)


def _descriptor(**changes: object) -> ChannelDescriptorV1:
    values: dict[str, object] = dict(
        channel_id="scan/latest",
        slot_resource_ids=("scan.slot0", "scan.slot1", "scan.slot2"),
        producer_domain=MemoryDomainV1.GPU,
        consumer_domain=MemoryDomainV1.HOST,
        buffer_count=3,
        policy=ChannelPolicyV1.LATEST_COMPLETED,
        payload_semantics=ChannelPayloadSemanticsV1.FULL_RESOURCE,
        origin=ChannelDeclarationOriginV1("dsl", "graphs/scan.rfrk", 11, 4),
        provenance=ChannelProvenanceReferenceV1("declaration", "scan/channel/latest"),
    )
    values.update(changes)
    return ChannelDescriptorV1(**values)  # type: ignore[arg-type]


def _logical(resource_id: str, **changes: object) -> LogicalResourceDescriptorV1:
    values: dict[str, object] = dict(
        resource_id=resource_id,
        debug_name=resource_id,
        dtype=DTypeV1.U32,
        shape=(6,),
        layout=LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        access_capability=AccessCapabilityV1.READ_WRITE,
        permitted_domains=(MemoryDomainV1.HOST, MemoryDomainV1.GPU),
        lifetime=LifetimeV1.ARENA,
        origin=DeclarationOriginV1("test", f"logical/{resource_id}", 1, 1),
        provenance=ProvenanceReferenceV1("test", resource_id),
    )
    values.update(changes)
    return LogicalResourceDescriptorV1(**values)  # type: ignore[arg-type]


def _binding(resource_id: str, **changes: object) -> BindingV1:
    values: dict[str, object] = dict(
        resource_id=resource_id,
        offset_bytes=0,
        length_bytes=24,
        alias_group_id=None,
        alias_root_resource_id=None,
        view_parent_resource_id=None,
    )
    values.update(changes)
    return BindingV1(**values)  # type: ignore[arg-type]


def _snapshot(index: int, resource_id: str, **changes: object) -> PhysicalBindingSnapshotV1:
    values: dict[str, object] = dict(
        allocation_id=f"alloc-{index}",
        generation=7,
        adapter_id="recording-0",
        adapter_kind=AdapterKindV1.RECORDING_BYTES,
        requested_capacity_bytes=24,
        storage_mode=StorageModeV1.SHARED,
        visibility=VisibilityV1.CPU_GPU,
        release_ownership=ReleaseOwnershipV1.ARENA_OWNED,
        requested_alignment=4,
        adapter_required_alignment=4,
        handle_reference=OpaqueHandleReferenceV1("recording-0", "recording-buffer", f"buffer-{index}"),
        adapter_evidence=(),
        bindings=(_binding(resource_id),),
    )
    values.update(changes)
    return PhysicalBindingSnapshotV1(**values)  # type: ignore[arg-type]


def _empty(resource_id: str) -> PhysicalBindingSnapshotV1:
    return PhysicalBindingSnapshotV1(
        None, None, None, None, 0, None, None, None, 1, 1, None, (),
        (_binding(resource_id, length_bytes=0),),
    )


def _binding_set(*, zero: bool = False, **changes: object) -> ChannelBindingSetV1:
    descriptor = _descriptor()
    shape = (0,) if zero else (6,)
    logical = tuple(_logical(resource_id, shape=shape) for resource_id in descriptor.slot_resource_ids)
    snapshots = tuple(
        _empty(resource_id) if zero else _snapshot(index, resource_id)
        for index, resource_id in enumerate(descriptor.slot_resource_ids)
    )
    values: dict[str, object] = dict(
        descriptor=descriptor,
        channel_epoch=9,
        arena_id=None if zero else "arena-0",
        adapter_id=None if zero else "recording-0",
        logical_descriptors=logical,
        physical_snapshots=snapshots,
    )
    values.update(changes)
    return ChannelBindingSetV1(**values)  # type: ignore[arg-type]


def _assert_code(code: str, call) -> ChannelValidationErrorV1:
    with pytest.raises(ChannelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == code
    assert str(caught.value).startswith(code + ":")
    return caught.value


def _nested_record_ids(value: object, active: set[int] | None = None):
    active = set() if active is None else active
    if type(value) is tuple:
        for item in value:
            yield from _nested_record_ids(item, active)
        return
    if not is_dataclass(value):
        return
    identity = id(value)
    assert identity not in active
    active.add(identity)
    yield identity
    for field in fields(value):
        yield from _nested_record_ids(getattr(value, field.name), active)
    active.remove(identity)


def test_slice1_diagnostics_records_and_enums_are_exact_frozen_slotted_owned():
    assert CHANNEL_DIAGNOSTIC_CODES_SLICE1_V1 == ("CH001", "CH002")
    assert tuple(ChannelPolicyV1) == (ChannelPolicyV1.LATEST_COMPLETED,)
    assert tuple(ChannelPayloadSemanticsV1) == (ChannelPayloadSemanticsV1.FULL_RESOURCE,)
    expected = {
        ChannelDiagnosticV1: ("code", "path", "message"),
        ChannelDeclarationOriginV1: ("kind", "source_id", "line", "column"),
        ChannelProvenanceReferenceV1: ("kind", "reference"),
        ChannelDescriptorV1: (
            "channel_id", "slot_resource_ids", "producer_domain", "consumer_domain",
            "buffer_count", "policy", "payload_semantics", "origin", "provenance",
        ),
        ChannelBindingSetV1: (
            "descriptor", "channel_epoch", "arena_id", "adapter_id",
            "logical_descriptors", "physical_snapshots",
        ),
    }
    for record, names in expected.items():
        assert tuple(field.name for field in fields(record)) == names
    joined = _binding_set()
    identities = tuple(_nested_record_ids(joined))
    assert len(identities) == len(set(identities))
    for value, name in ((joined, "channel_epoch"), (joined.descriptor, "channel_id"), (joined.descriptor.origin, "line")):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, 1)


def test_descriptor_is_exact_triple_latest_full_resource_gpu_to_host():
    descriptor = _descriptor()
    assert descriptor.slot_resource_ids == ("scan.slot0", "scan.slot1", "scan.slot2")
    assert json.loads(dump_channel_descriptor_v1(descriptor))["schema"] == "relativity.channel/v1"
    forbidden = {"slot_state", "counter", "lease", "frame_sequence", "publication_sequence", "cursor"}
    assert forbidden.isdisjoint(field.name for field in fields(ChannelDescriptorV1))
    assert forbidden.isdisjoint(field.name for field in fields(ChannelBindingSetV1))


@pytest.mark.parametrize(
    "channel_id",
    ["", "/absolute", "C:/absolute", "C:drive-relative", "https://absolute", "bad\x00id"],
)
def test_ch001_rejects_invalid_stable_relative_channel_id(channel_id):
    _assert_code("CH001", lambda: _descriptor(channel_id=channel_id))


@pytest.mark.parametrize("slot_ids", [
    ["a", "b", "c"], ("a", "b"), ("a", "b", "c", "d"),
    ("a", "a", "c"), ("", "b", "c"), ("a", "bad\x00id", "c"),
])
def test_ch001_rejects_noncanonical_or_aliased_slot_identity(slot_ids):
    _assert_code("CH001", lambda: _descriptor(slot_resource_ids=slot_ids))


@pytest.mark.parametrize(("field", "value"), [
    ("producer_domain", MemoryDomainV1.HOST), ("producer_domain", "GPU"),
    ("consumer_domain", MemoryDomainV1.GPU), ("consumer_domain", "HOST"),
    ("buffer_count", 2), ("buffer_count", True),
    ("policy", "LATEST_COMPLETED"), ("payload_semantics", "FULL_RESOURCE"),
    ("origin", object()), ("provenance", object()),
])
def test_ch001_rejects_any_descriptor_contract_drift(field, value):
    _assert_code("CH001", lambda: _descriptor(**{field: value}))


class IntSubclass(int): pass
class StringSubclass(str): pass
class TupleSubclass(tuple): pass
class ThrowingValue:
    def __eq__(self, other): raise AssertionError("must not compare hostile value")
    def __iter__(self): raise AssertionError("must not iterate hostile value")
    def __str__(self): raise AssertionError("must not stringify hostile value")
    def __hash__(self): raise AssertionError("must not hash hostile value")


def test_ch001_rejects_subclass_bool_mutable_custom_alias_cycle_without_coercion():
    for change in (
        {"channel_id": StringSubclass("x")},
        {"slot_resource_ids": TupleSubclass(("a", "b", "c"))},
        {"buffer_count": IntSubclass(3)},
        {"policy": ThrowingValue()},
    ):
        _assert_code("CH001", lambda change=change: _descriptor(**change))
    origin = ChannelDeclarationOriginV1("dsl", "x", 1, 1)
    object.__setattr__(origin, "source_id", [])
    _assert_code("CH001", lambda: _descriptor(origin=origin))
    cyclic = object.__new__(ChannelDeclarationOriginV1)
    object.__setattr__(cyclic, "kind", "dsl")
    object.__setattr__(cyclic, "source_id", cyclic)
    object.__setattr__(cyclic, "line", 1)
    object.__setattr__(cyclic, "column", None)
    _assert_code("CH001", lambda: _descriptor(origin=cyclic))
    shared = ChannelProvenanceReferenceV1("test", "x")
    _assert_code("CH001", lambda: _descriptor(origin=shared, provenance=shared))


def test_exact_nonzero_triple_join_fixes_epoch_arena_adapter_and_order():
    joined = _binding_set()
    assert joined.channel_epoch == 9
    assert tuple(item.resource_id for item in joined.logical_descriptors) == joined.descriptor.slot_resource_ids
    assert tuple(item.bindings[0].resource_id for item in joined.physical_snapshots) == joined.descriptor.slot_resource_ids
    assert json.loads(dump_channel_binding_set_v1(joined))["schema"] == "relativity.channel.binding-set/v1"


def test_exact_zero_triple_join_has_only_empty_bindings_and_no_runtime_identity():
    joined = _binding_set(zero=True)
    assert joined.arena_id is None and joined.adapter_id is None
    assert all(snapshot.allocation_id is None and snapshot.handle_reference is None for snapshot in joined.physical_snapshots)
    assert json.loads(dump_channel_binding_set_v1(joined))["zero_size"] is True


@pytest.mark.parametrize("field,value", [
    ("channel_epoch", 0), ("channel_epoch", -1), ("channel_epoch", True),
    ("channel_epoch", U64_MAX + 1), ("arena_id", ""), ("arena_id", StringSubclass("arena")),
    ("adapter_id", ""), ("adapter_id", StringSubclass("adapter")),
    ("logical_descriptors", []), ("physical_snapshots", []),
])
def test_ch002_rejects_malformed_binding_set_scalars_and_collections(field, value):
    _assert_code("CH002", lambda: _binding_set(**{field: value}))


def test_ch002_rejects_reordered_missing_extra_or_wrong_resource_bindings():
    joined = _binding_set()
    logical = joined.logical_descriptors
    snapshots = joined.physical_snapshots
    attacks = (
        {"logical_descriptors": (logical[1], logical[0], logical[2])},
        {"physical_snapshots": (snapshots[1], snapshots[0], snapshots[2])},
        {"logical_descriptors": logical[:2]},
        {"physical_snapshots": snapshots + (snapshots[0],)},
        {"physical_snapshots": (snapshots[0], snapshots[1], _snapshot(2, "wrong"))},
    )
    for attack in attacks:
        _assert_code("CH002", lambda attack=attack: _binding_set(**attack))


@pytest.mark.parametrize(("field", "value"), [
    ("dtype", DTypeV1.F32), ("shape", (3, 2)),
    ("layout", object()), ("access_capability", AccessCapabilityV1.WRITE),
    ("permitted_domains", (MemoryDomainV1.GPU,)), ("lifetime", LifetimeV1.GRAPH),
])
def test_ch002_rejects_logical_dtype_shape_layout_access_domain_lifetime_mismatch(field, value):
    joined = _binding_set()
    logical = list(joined.logical_descriptors)
    if field == "layout":
        logical[1] = _logical("scan.slot1")
        object.__setattr__(logical[1], "layout", value)
    else:
        logical[1] = _logical("scan.slot1", **{field: value})
    _assert_code("CH002", lambda: _binding_set(logical_descriptors=tuple(logical)))


def test_ch002_requires_read_write_and_both_gpu_host_domains_for_every_slot():
    for changes in (
        {"access_capability": AccessCapabilityV1.READ},
        {"access_capability": AccessCapabilityV1.WRITE},
        {"permitted_domains": (MemoryDomainV1.HOST,)},
        {"permitted_domains": (MemoryDomainV1.GPU,)},
    ):
        joined = _binding_set()
        logical = tuple(_logical(resource_id, **changes) for resource_id in joined.descriptor.slot_resource_ids)
        _assert_code("CH002", lambda logical=logical: _binding_set(logical_descriptors=logical))


def test_ch002_rejects_mixed_zero_nonzero_and_nonidentical_capacity_or_length():
    nonzero = _binding_set()
    zero = _binding_set(zero=True)
    _assert_code("CH002", lambda: _binding_set(
        logical_descriptors=(zero.logical_descriptors[0],) + nonzero.logical_descriptors[1:],
        physical_snapshots=(zero.physical_snapshots[0],) + nonzero.physical_snapshots[1:],
    ))
    snapshots = list(nonzero.physical_snapshots)
    snapshots[1] = _snapshot(1, "scan.slot1", requested_capacity_bytes=32)
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))
    snapshots[1] = _snapshot(1, "scan.slot1", bindings=(_binding("scan.slot1", length_bytes=20),))
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))


def test_ch002_rejects_slot_alias_metadata_duplicate_allocation_generation_or_handle():
    joined = _binding_set()
    snapshots = list(joined.physical_snapshots)
    snapshots[1] = _snapshot(1, "scan.slot1", bindings=(_binding(
        "scan.slot1", alias_group_id="g", alias_root_resource_id="scan.slot1"
    ),))
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))
    snapshots[1] = _snapshot(1, "scan.slot1", allocation_id="alloc-0")
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))
    snapshots[1] = _snapshot(1, "scan.slot1", handle_reference=OpaqueHandleReferenceV1(
        "recording-0", "recording-buffer", "buffer-0"
    ))
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))


def test_ch002_rejects_wrong_arena_adapter_mixed_adapter_and_zero_runtime_identity():
    joined = _binding_set()
    _assert_code("CH002", lambda: _binding_set(arena_id=None))
    _assert_code("CH002", lambda: _binding_set(adapter_id="other"))
    snapshots = list(joined.physical_snapshots)
    snapshots[2] = _snapshot(2, "scan.slot2", adapter_id="other",
        handle_reference=OpaqueHandleReferenceV1("other", "recording-buffer", "buffer-2"))
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))
    zero = _binding_set(zero=True)
    _assert_code("CH002", lambda: _binding_set(zero=True, arena_id="arena-0"))
    _assert_code("CH002", lambda: _binding_set(zero=True, adapter_id="recording-0"))
    snapshots = list(zero.physical_snapshots)
    snapshots[0] = _snapshot(0, "scan.slot0")
    _assert_code("CH002", lambda: _binding_set(zero=True, physical_snapshots=tuple(snapshots)))


def test_ch002_closes_dishonest_shared_native_claims_and_nested_mutation_subclass_alias_cycle():
    joined = _binding_set()
    snapshots = list(joined.physical_snapshots)
    snapshots[0] = _snapshot(0, "scan.slot0", adapter_evidence=(
        AdapterEvidenceV1(AdapterEvidenceKindV1.NATIVE_STORAGE_MODE, "SHARED"),
    ))
    _assert_code("CH002", lambda: _binding_set(physical_snapshots=tuple(snapshots)))

    class LogicalSubclass(LogicalResourceDescriptorV1): pass
    sample = joined.logical_descriptors[0]
    forged = object.__new__(LogicalSubclass)
    for field in fields(LogicalResourceDescriptorV1):
        object.__setattr__(forged, field.name, getattr(sample, field.name))
    _assert_code("CH002", lambda: _binding_set(logical_descriptors=(forged,) + joined.logical_descriptors[1:]))

    binding = joined.physical_snapshots[0].bindings[0]
    object.__setattr__(binding, "offset_bytes", ThrowingValue())
    _assert_code("CH002", lambda: dump_channel_binding_set_v1(joined))

    joined = _binding_set()
    shared_origin = joined.logical_descriptors[0].origin
    logical = list(joined.logical_descriptors)
    object.__setattr__(logical[1], "origin", shared_origin)
    _assert_code("CH002", lambda: _binding_set(logical_descriptors=tuple(logical)))


def test_dump_is_exact_canonical_round_trippable_without_state_or_native_claims():
    descriptor_text = dump_channel_descriptor_v1(_descriptor())
    binding_text = dump_channel_binding_set_v1(_binding_set())
    for text in (descriptor_text, binding_text):
        payload = json.loads(text)
        assert text == json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
        def keys(value):
            if type(value) is dict:
                for key, child in value.items():
                    yield key
                    yield from keys(child)
            elif type(value) is list:
                for child in value:
                    yield from keys(child)
        forbidden = {"slot_state", "frame_sequence", "publication_sequence", "lease", "resident_bytes", "committed_bytes", "native_handle"}
        assert forbidden.isdisjoint(keys(payload))


def test_canonical_dump_is_concurrent_and_hash_seed_deterministic():
    expected = dump_channel_binding_set_v1(_binding_set())
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert set(pool.map(lambda _: dump_channel_binding_set_v1(_binding_set()), range(200))) == {expected}
    root = Path(__file__).resolve().parents[1]
    code = (
        f"import sys; sys.path.insert(0,{str(root / 'src')!r}); "
        f"sys.path.insert(0,{str(root / 'tests')!r}); "
        "from test_channel_v1_descriptor import _binding_set; "
        "from relativity_kernel_dsl.channel_v1 import dump_channel_binding_set_v1; "
        "sys.stdout.write(dump_channel_binding_set_v1(_binding_set()))"
    )
    outputs = []
    for seed in ("1", "77", "999"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        outputs.append(subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env, text=True))
    assert outputs == [expected, expected, expected]
