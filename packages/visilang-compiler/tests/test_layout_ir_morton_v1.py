from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
import struct
import subprocess
import sys
from types import MappingProxyType

import pytest

from relativity_kernel_dsl._ir_model import EntryId, ResourceId
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StaticExtentV1,
    resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1, PermutationPlanV1, PhysicalLayoutErrorV1,
    address_for_logical_index_v1, plan_physical_layout_v1,
    validate_physical_layout_v1,
)
from relativity_kernel_dsl.layout_transform_v1 import (
    LayoutTransformErrorV1, pack_layout_v1, unpack_layout_v1,
)
from relativity_kernel_dsl.layout_decode_v1 import (
    LayoutDecodeErrorV1, decode_layout_v1, validate_packed_layout_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module


SOURCE = """\
field key_copy: i32[]
field position: vec3[]
kernel k(n: i32):
    for i in range(n):
        key_copy[i] = 0
"""


def fixture(keys=(9, 1, 9), layout_name="MORTON_AOS"):
    module = lower_module(parse(SOURCE), source_id="layout_slice5.rfrk")
    assert validate_module(module) == ()
    extent = len(keys)
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1("particles", StaticExtentV1(extent), extent),),
        (FieldBundleV1("particles", "particles", (
            ("key_copy", ResourceId("r0")), ("position", ResourceId("r1")))),),
        (), (),
    )
    resolved = resolve_layout_domains_v1(layout, module, EntryId("e0"), ())
    requests = (BundleLayoutRequestV1("particles", layout_name),)
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    return module, layout, resolved, requests, plan


def content(n):
    return MappingProxyType({
        ResourceId("r0"): tuple(100 + i for i in range(n)),
        ResourceId("r1"): tuple((float(i), float(i + 10), float(i + 20)) for i in range(n)),
    })


def codes(items):
    return tuple(item.code for item in items)


@pytest.mark.parametrize("keys,expected_p2l,expected_l2p", [
    ((), (), ()),
    ((4294967295,), (0,), (0,)),
    ((9, 1, 9), (1, 0, 2), (1, 0, 2)),
    ((2, 2, 2), (0, 1, 2), (0, 1, 2)),
    ((4294967295, 0, 2147483648), (1, 2, 0), (2, 0, 1)),
    (tuple(reversed(range(65))), tuple(reversed(range(65))), tuple(reversed(range(65)))),
])
@pytest.mark.parametrize("layout_name", ["MORTON_SOA", "MORTON_AOS"])
def test_slice5_exact_stable_permutation_inverse_metadata_and_roundtrip(
        keys, expected_p2l, expected_l2p, layout_name):
    module, layout, resolved, requests, plan = fixture(keys, layout_name)
    permutation = plan.accesses[0].permutation
    assert type(permutation) is PermutationPlanV1
    assert permutation.physical_to_logical == expected_p2l
    assert permutation.logical_to_physical == expected_l2p
    assert all(access.permutation is permutation for access in plan.accesses)
    assert permutation.u32_morton_keys_sha256 == hashlib.sha256(
        b"".join(struct.pack("<I", item) for item in keys)).hexdigest()
    metadata_ids = (
        "physical:bundle:particles:permutation:logical_to_physical:u32",
        "physical:bundle:particles:permutation:physical_to_logical:u32",
    )
    assert tuple(item.id for item in plan.buffers[:2]) == metadata_ids
    assert tuple((item.layout, item.capacity_bytes) for item in plan.buffers[:2]) == (
        ("PERMUTATION_U32", 4 * len(keys)), ("PERMUTATION_U32", 4 * len(keys)))
    logical = content(len(keys)); before = repr(logical)
    buffers, evidence = pack_layout_v1(module, layout, resolved, plan, logical, keys)
    assert repr(logical) == before
    assert buffers[metadata_ids[0]] == b"".join(struct.pack("<I", x) for x in expected_l2p)
    assert buffers[metadata_ids[1]] == b"".join(struct.pack("<I", x) for x in expected_p2l)
    assert validate_packed_layout_v1(module, layout, resolved, plan, buffers, keys) == ()
    assert decode_layout_v1(module, layout, resolved, plan, buffers, keys) == logical
    assert unpack_layout_v1(module, layout, resolved, plan, buffers, keys) == logical
    assert tuple(f.buffer_id for f in evidence.operation_facts[:len(keys)]) == (
        (plan.accesses[0].buffer_id,) * len(keys))
    if not keys:
        assert permutation.physical_to_logical == permutation.logical_to_physical == ()
        assert all(item.capacity_bytes == 0 and item.empty for item in plan.buffers)
        assert all(value == b"" for value in buffers.values())
        assert evidence.operation_facts == ()


def test_slice5_exact_morton_soa_and_aos_payload_bytes_use_physical_slots_and_preserve_padding():
    keys = (9, 1, 9)
    for layout_name in ("MORTON_SOA", "MORTON_AOS"):
        module, layout, resolved, requests, plan = fixture(keys, layout_name)
        buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(3), keys)
        if layout_name == "MORTON_SOA":
            assert buffers[plan.accesses[0].buffer_id] == struct.pack("<3I", 101, 100, 102)
            positions = buffers[plan.accesses[1].buffer_id]
            assert positions[:12] == struct.pack("<3f", 1.0, 11.0, 21.0)
            assert positions[12:16] == b"\0" * 4
        else:
            payload = buffers[plan.accesses[0].buffer_id]
            assert len(payload) == 96
            assert payload[:4] == struct.pack("<I", 101)
            assert payload[4:16] == b"\0" * 12
            assert payload[16:28] == struct.pack("<3f", 1.0, 11.0, 21.0)
            assert payload[28:32] == b"\0" * 4
            assert payload[32:36] == struct.pack("<I", 100)


def test_slice5_address_uses_logical_to_physical_slot():
    *_, plan = fixture((9, 1, 9), "MORTON_AOS")
    access = plan.accesses[0]
    assert tuple(address_for_logical_index_v1(access, i) for i in range(3)) == (32, 0, 64)


@pytest.mark.parametrize("bad", [
    None, [], (0, 1), (0, 1, True), (0, 1, -1), (0, 1, 4294967296),
])
def test_slice5_rejects_missing_short_nonexact_or_out_of_u32_keys_as_lay009(bad):
    module, layout, resolved, requests, _ = fixture((9, 1, 9))
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, layout, resolved, requests, bad)
    assert raised.value.diagnostics[0].code == "LAY009"


@pytest.mark.parametrize("attack", [
    "short_l2p", "duplicate_l2p", "out_of_range_l2p", "noninverse",
    "swapped_arrays", "swapped_names", "keys_hash", "plan_hash", "member_permutation",
])
def test_slice5_validator_rejects_malformed_permutation_or_bundle_mismatch(attack):
    keys = (5, 9, 1) if attack in ("swapped_arrays", "swapped_names") else (9, 1, 9)
    module, layout, resolved, requests, plan = fixture(keys)
    p = plan.accesses[0].permutation
    assert p is not None
    expected = "LAY010" if attack == "member_permutation" else "LAY009"
    if attack == "short_l2p": q = replace(p, logical_to_physical=(1, 0))
    elif attack == "duplicate_l2p": q = replace(p, logical_to_physical=(1, 1, 2))
    elif attack == "out_of_range_l2p": q = replace(p, logical_to_physical=(1, 0, 3))
    elif attack == "noninverse": q = replace(p, logical_to_physical=(0, 1, 2))
    elif attack == "swapped_arrays":
        q = replace(p, logical_to_physical=p.physical_to_logical,
                    physical_to_logical=p.logical_to_physical)
    elif attack == "swapped_names":
        q = replace(
            p, logical_to_physical_buffer_id=p.physical_to_logical_buffer_id,
            physical_to_logical_buffer_id=p.logical_to_physical_buffer_id)
    elif attack == "keys_hash": q = replace(p, u32_morton_keys_sha256="0" * 64)
    elif attack == "plan_hash": q = replace(p, permutation_sha256="0" * 64)
    else:
        q = replace(p, physical_to_logical=(0, 2, 1), logical_to_physical=(0, 2, 1))
    accesses = (replace(plan.accesses[0], permutation=q),) + plan.accesses[1:]
    if attack != "member_permutation":
        accesses = tuple(replace(item, permutation=q) for item in plan.accesses)
    bad_plan = replace(plan, accesses=accesses)
    assert codes(validate_physical_layout_v1(
        bad_plan, module, layout, resolved, requests, keys)) == (expected,)


def test_slice5_changed_keys_without_matching_hash_bound_plan_is_lay009():
    module, layout, resolved, requests, plan = fixture((9, 1, 9))
    changed = (9, 0, 9)
    assert codes(validate_physical_layout_v1(
        plan, module, layout, resolved, requests, changed)) == ("LAY009",)
    with pytest.raises(LayoutTransformErrorV1) as raised:
        pack_layout_v1(module, layout, resolved, plan, content(3), changed)
    assert raised.value.diagnostics[0].code == "LAY009"


def test_slice5_independent_decoder_rejects_mutated_or_omitted_permutation_metadata():
    keys = (9, 1, 9)
    module, layout, resolved, requests, plan = fixture(keys)
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(3), keys)
    metadata_id = plan.buffers[0].id
    for changed in (
        MappingProxyType({k: v for k, v in buffers.items() if k != metadata_id}),
        MappingProxyType({**dict(buffers), metadata_id: struct.pack("<3I", 0, 1, 2)}),
    ):
        diagnostics = validate_packed_layout_v1(module, layout, resolved, plan, changed, keys)
        assert diagnostics and diagnostics[0].code in {"LAY006", "LAY009"}
        with pytest.raises(LayoutDecodeErrorV1):
            decode_layout_v1(module, layout, resolved, plan, changed, keys)


def test_slice5_candidate_permutation_and_decoder_are_independently_poisonable(monkeypatch):
    keys = (9, 1, 9)
    module, layout, resolved, requests, plan = fixture(keys)
    import relativity_kernel_dsl.layout_physical_plan_v1 as planner
    import relativity_kernel_dsl.layout_decode_v1 as decoder
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(3), keys)
    monkeypatch.setattr(planner, "_stable_permutation_v1", lambda *_: (_ for _ in ()).throw(RuntimeError("poison")))
    assert decoder.decode_layout_v1(module, layout, resolved, plan, buffers, keys) == content(3)
    monkeypatch.undo()
    monkeypatch.setattr(decoder, "_decode_permutation_metadata_v1", lambda *_: (_ for _ in ()).throw(RuntimeError("poison")))
    assert pack_layout_v1(module, layout, resolved, plan, content(3), keys)[0] == buffers


def test_slice5_overflow_is_lay005():
    module, layout, resolved, requests, _ = fixture((0,))
    huge = replace(resolved, extents=(2**64 - 1,))
    # Preserve the existing independent stale-resolution guard: construct the huge
    # logical fixture itself so metadata capacity 4*N reaches checked overflow.
    huge_layout = replace(layout, domains=(IndexDomainV1(
        "particles", StaticExtentV1(2**64 - 1), 2**64 - 1),))
    huge_resolved = resolve_layout_domains_v1(huge_layout, module, EntryId("e0"), ())
    with pytest.raises(PhysicalLayoutErrorV1) as raised:
        plan_physical_layout_v1(module, huge_layout, huge_resolved, requests, tuple())
    assert raised.value.diagnostics[0].code == "LAY005"


def test_slice5_determinism_concurrency_frozen_and_fresh_process():
    keys = tuple((i * 2654435761) & 0xFFFFFFFF for i in range(65))
    module, layout, resolved, requests, plan = fixture(keys, "MORTON_SOA")
    logical = content(65)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(
            lambda _: pack_layout_v1(module, layout, resolved, plan, logical, keys), range(64)))
    assert all(dict(item[0]) == dict(results[0][0]) and item[1] == results[0][1]
               for item in results)
    with pytest.raises(FrozenInstanceError):
        plan.accesses[0].permutation.permutation_sha256 = "changed"
    script = """
import hashlib, json, struct
keys=tuple((i*2654435761)&0xffffffff for i in range(65))
p=tuple(sorted(range(len(keys)),key=lambda i:(keys[i],i)))
l=[0]*len(keys)
for s,i in enumerate(p):l[i]=s
b=json.dumps({'physical_to_logical':p,'logical_to_physical':l},sort_keys=True,separators=(',',':')).encode()+b'\\n'
print(hashlib.sha256(b).hexdigest())
"""
    env = dict(os.environ); env["PYTHONHASHSEED"] = "random"
    first = subprocess.check_output([sys.executable, "-c", script], env=env, text=True).strip()
    second = subprocess.check_output([sys.executable, "-c", script], env=env, text=True).strip()
    assert first == second == plan.accesses[0].permutation.permutation_sha256
