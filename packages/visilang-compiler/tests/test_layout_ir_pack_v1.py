from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct
from types import MappingProxyType

import pytest

from relativity_kernel_dsl._ir_model import EntryId, ResourceId, VEC2, buffer_type
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StandaloneFieldV1,
    StaticExtentV1, resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, plan_physical_layout_v1,
)
from relativity_kernel_dsl.layout_transform_v1 import (
    LayoutTransformErrorV1, PackEvidenceV1, pack_layout_v1, unpack_layout_v1,
)
from relativity_kernel_dsl.layout_decode_v1 import (
    LayoutDecodeErrorV1, decode_layout_v1, validate_packed_layout_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module


SOURCE = """\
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


def fixture(extent: int = 3, bundle_layout: str = "AOS"):
    module = lower_module(parse(SOURCE), source_id="layout_slice4.rfrk")
    module = replace(module, resources=module.resources[:3] +
                     (replace(module.resources[3], type=buffer_type(VEC2)),) +
                     module.resources[4:])
    assert validate_module(module) == ()
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1("d", StaticExtentV1(extent), extent),),
        (FieldBundleV1("vectors", "d", (("v3", ResourceId("r4")),
                                                ("v4", ResourceId("r5")))),),
        tuple(StandaloneFieldV1(ResourceId(f"r{x}"), "d") for x in range(4)), (),
    )
    resolved = resolve_layout_domains_v1(layout, module, EntryId("e0"), ())
    requests = (BundleLayoutRequestV1("vectors", bundle_layout),) + tuple(
        StandaloneLayoutRequestV1(ResourceId(f"r{x}"), "DENSE") for x in range(4))
    plan = plan_physical_layout_v1(module, layout, resolved, requests)
    return module, layout, resolved, plan


def content(extent: int):
    def seq(make):
        return tuple(make(x) for x in range(extent))
    return MappingProxyType({
        ResourceId("r0"): seq(lambda x: -2147483648 if x == 0 else 2147483647 if x == 1 else x - 7),
        ResourceId("r1"): seq(lambda x: 0 if x == 0 else 4294967295 if x == 1 else x),
        ResourceId("r2"): seq(lambda x: -0.0 if x == 0 else 1.00000006 if x == 1 else float(x) + .25),
        ResourceId("r3"): seq(lambda x: (float(x), -float(x))),
        ResourceId("r4"): seq(lambda x: (float(x), float(x + 1), float(x + 2))),
        ResourceId("r5"): seq(lambda x: (float(x + 3), float(x + 4), float(x + 5), float(x + 6))),
    })


def codes(result):
    return tuple(item.code for item in result)


@pytest.mark.parametrize("extent", [0, 1, 3, 65])
@pytest.mark.parametrize("bundle_layout", ["AOS", "SOA"])
def test_slice4_roundtrip_all_scalar_vector_types_and_extents(extent, bundle_layout):
    module, layout, resolved, plan = fixture(extent, bundle_layout)
    logical = content(extent)
    buffers, evidence = pack_layout_v1(module, layout, resolved, plan, logical)
    assert type(buffers) is MappingProxyType
    assert type(evidence) is PackEvidenceV1
    assert validate_packed_layout_v1(module, layout, resolved, plan, buffers) == ()
    assert decode_layout_v1(module, layout, resolved, plan, buffers) == unpack_layout_v1(
        module, layout, resolved, plan, buffers)
    decoded = decode_layout_v1(module, layout, resolved, plan, buffers)
    assert set(decoded) == set(logical)
    for rid in logical:
        assert len(decoded[rid]) == extent
        for expected, actual in zip(logical[rid], decoded[rid]):
            expected_parts = expected if type(expected) is tuple else (expected,)
            actual_parts = actual if type(actual) is tuple else (actual,)
            for left, right in zip(expected_parts, actual_parts):
                if type(left) is float:
                    assert struct.pack("<f", left) == struct.pack("<f", right)
                else:
                    assert left == right
    if extent == 0:
        assert all(value == b"" for value in buffers.values())
        assert evidence.operation_facts == ()


def test_slice4_aos_vec3_vec4_exact_stride32_bytes_and_zero_padding():
    module, layout, resolved, plan = fixture(1, "AOS")
    logical = content(1)
    buffers, evidence = pack_layout_v1(module, layout, resolved, plan, logical)
    aos = buffers["physical:bundle:vectors:aos"]
    expected = struct.pack("<3f", 0.0, 1.0, 2.0) + b"\0" * 4 + struct.pack(
        "<4f", 3.0, 4.0, 5.0, 6.0)
    assert len(aos) == 32 and aos == expected
    assert evidence.buffer_sha256[0] == (plan.buffers[0].id, hashlib.sha256(expected).hexdigest())


def test_slice4_dense_and_soa_bytes_and_hashes_are_exact_literals():
    module, layout, resolved, dense_plan = fixture(1, "SOA")
    buffers, evidence = pack_layout_v1(module, layout, resolved, dense_plan, content(1))
    expected = {
        "physical:bundle:vectors:member:r4:soa": bytes.fromhex("000000000000803f0000004000000000"),
        "physical:bundle:vectors:member:r5:soa": bytes.fromhex("00004040000080400000a0400000c040"),
        "physical:resource:r0:dense": bytes.fromhex("00000080"),
        "physical:resource:r1:dense": bytes.fromhex("00000000"),
        "physical:resource:r2:dense": bytes.fromhex("00000080"),
        "physical:resource:r3:dense": bytes.fromhex("0000000000000080"),
    }
    assert dict(buffers) == expected
    assert evidence.buffer_sha256 == tuple(
        (item.id, hashlib.sha256(expected[item.id]).hexdigest()) for item in dense_plan.buffers)


def test_slice4_binary32_policy_preserves_subnormal_signed_zero_and_rounding_bits():
    module, layout, resolved, plan = fixture(3, "SOA")
    logical = content(3)
    backing = dict(logical)
    backing[ResourceId("r2")] = (math.ldexp(1.0, -149), -0.0, 1.00000006)
    logical = MappingProxyType(backing)
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, logical)
    decoded = decode_layout_v1(module, layout, resolved, plan, buffers)[ResourceId("r2")]
    assert tuple(struct.pack("<f", x).hex() for x in decoded) == (
        "01000000", "00000080", "0100803f")


@pytest.mark.parametrize("rid,bad,expected", [
    (ResourceId("r0"), (True, 1, 2), "LAY001"),
    (ResourceId("r0"), (-2147483649, 1, 2), "LAY005"),
    (ResourceId("r1"), (0, 4294967296, 2), "LAY005"),
    (ResourceId("r2"), (0.0, math.inf, 2.0), "LAY005"),
    (ResourceId("r2"), (0.0, math.nan, 2.0), "LAY005"),
    (ResourceId("r3"), ((0.0, 1.0), (2.0,), (3.0, 4.0)), "LAY004"),
    (ResourceId("r4"), ((0.0, 1.0, 2.0), (3.0, True, 5.0), (6.0, 7.0, 8.0)), "LAY001"),
])
def test_slice4_rejects_exact_shape_range_and_finite_violations_atomically(rid, bad, expected):
    module, layout, resolved, plan = fixture(3)
    altered = dict(content(3)); altered[rid] = bad
    with pytest.raises(LayoutTransformErrorV1) as raised:
        pack_layout_v1(module, layout, resolved, plan, MappingProxyType(altered))
    assert raised.value.diagnostics[0].code == expected
    assert not hasattr(raised.value, "buffers") and not hasattr(raised.value, "evidence")


@pytest.mark.parametrize("attack,expected", [
    ("mutable", "LAY001"), ("missing", "LAY004"), ("extra", "LAY004"),
    ("wrong_length", "LAY004"), ("alias_resource_tuple", "LAY001"),
    ("alias_vector", "LAY001"),
])
def test_slice4_rejects_mutable_missing_extra_length_and_aliasing(attack, expected):
    module, layout, resolved, plan = fixture(3)
    base = content(3)
    if attack == "mutable":
        candidate = dict(base)
    else:
        changed = dict(base)
        if attack == "missing": changed.pop(ResourceId("r5"))
        elif attack == "extra": changed[ResourceId("extra")] = ()
        elif attack == "wrong_length": changed[ResourceId("r0")] = (1, 2)
        elif attack == "alias_resource_tuple": changed[ResourceId("r1")] = changed[ResourceId("r0")]
        else:
            shared = (1.0, 2.0, 3.0)
            changed[ResourceId("r4")] = (shared, shared, (3.0, 4.0, 5.0))
        candidate = MappingProxyType(changed)
    with pytest.raises(LayoutTransformErrorV1) as raised:
        pack_layout_v1(module, layout, resolved, plan, candidate)
    assert raised.value.diagnostics[0].code == expected


def test_slice4_rejects_subclasses_custom_and_throwing_content_fail_closed():
    class IntSub(int): pass
    class Throwing(dict):
        def __iter__(self): raise RuntimeError("poison")
    module, layout, resolved, plan = fixture(1)
    changed = dict(content(1)); changed[ResourceId("r0")] = (IntSub(1),)
    for candidate, expected in ((MappingProxyType(changed), "LAY001"), (Throwing(), "LAY001")):
        with pytest.raises(LayoutTransformErrorV1) as raised:
            pack_layout_v1(module, layout, resolved, plan, candidate)
        assert raised.value.diagnostics[0].code == expected


@pytest.mark.parametrize("attack,expected", [
    ("missing", "LAY006"), ("extra", "LAY006"), ("truncated", "LAY007"),
    ("extended", "LAY007"), ("mutable", "LAY001"), ("padding", "LAY008"),
    ("big_endian_plan", "LAY007"), ("wrong_capacity_plan", "LAY007"),
])
def test_slice4_independent_decoder_rejects_buffer_and_plan_attacks(attack, expected):
    module, layout, resolved, plan = fixture(1, "AOS")
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(1))
    changed = dict(buffers); attacked_plan = plan
    if attack == "missing": changed.pop(next(iter(changed)))
    elif attack == "extra": changed["extra"] = b""
    elif attack == "truncated": changed[plan.buffers[0].id] = changed[plan.buffers[0].id][:-1]
    elif attack == "extended": changed[plan.buffers[0].id] += b"\0"
    elif attack == "padding":
        payload = bytearray(changed[plan.buffers[0].id]); payload[12] = 1
        changed[plan.buffers[0].id] = bytes(payload)
    elif attack == "big_endian_plan": attacked_plan = replace(plan, endian="big")
    elif attack == "wrong_capacity_plan":
        attacked_plan = replace(plan, buffers=(replace(plan.buffers[0], capacity_bytes=31),) + plan.buffers[1:])
    candidate = changed if attack == "mutable" else MappingProxyType(changed)
    diagnostics = validate_packed_layout_v1(module, layout, resolved, attacked_plan, candidate)
    assert diagnostics and diagnostics[0].code == expected
    with pytest.raises(LayoutDecodeErrorV1):
        decode_layout_v1(module, layout, resolved, attacked_plan, candidate)


def test_slice4_decoder_rejects_nonfinite_payload_and_wrong_endian_bytes():
    module, layout, resolved, plan = fixture(1, "SOA")
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(1))
    changed = dict(buffers)
    f_id = "physical:resource:r2:dense"
    changed[f_id] = bytes.fromhex("0000807f")
    assert codes(validate_packed_layout_v1(module, layout, resolved, plan,
                                           MappingProxyType(changed))) == ("LAY005",)
    changed = dict(buffers)
    changed["physical:resource:r0:dense"] = bytes.fromhex("80000000")
    decoded = decode_layout_v1(module, layout, resolved, plan, MappingProxyType(changed))
    assert decoded[ResourceId("r0")] == (128,)  # decoder is unconditionally little-endian


def test_slice4_packer_and_decoder_are_independently_poisonable(monkeypatch):
    module, layout, resolved, plan = fixture(1)
    import relativity_kernel_dsl.layout_transform_v1 as packer
    import relativity_kernel_dsl.layout_decode_v1 as decoder
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, content(1))
    monkeypatch.setattr(packer, "pack_layout_v1", lambda *a: (_ for _ in ()).throw(RuntimeError("poison")))
    assert decoder.decode_layout_v1(module, layout, resolved, plan, buffers)[ResourceId("r0")] == (-2147483648,)
    monkeypatch.undo()
    monkeypatch.setattr(decoder, "decode_layout_v1", lambda *a: (_ for _ in ()).throw(RuntimeError("poison")))
    assert packer.pack_layout_v1(module, layout, resolved, plan, content(1))[0] == buffers


def test_slice4_determinism_concurrency_no_mutation_and_frozen_evidence():
    module, layout, resolved, plan = fixture(65, "AOS")
    logical = content(65)
    before = (dump_module(module), repr(layout), repr(resolved), repr(plan), repr(logical))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: pack_layout_v1(module, layout, resolved, plan, logical), range(64)))
    assert all(dict(buffers) == dict(results[0][0]) and evidence == results[0][1]
               for buffers, evidence in results)
    assert before == (dump_module(module), repr(layout), repr(resolved), repr(plan), repr(logical))
    with pytest.raises(FrozenInstanceError):
        results[0][1].schema = "changed"
    with pytest.raises(TypeError):
        results[0][0]["extra"] = b""
