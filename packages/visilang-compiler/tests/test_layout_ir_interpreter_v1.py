from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct
from types import MappingProxyType

import pytest

from relativity_kernel_dsl._ir_model import EntryId, ResourceId
from relativity_kernel_dsl.layout_ir_v1 import (
    EntryParameterExtentV1,
    FieldBundleV1,
    IndexDomainV1,
    LayoutIRModuleV1,
    StandaloneFieldV1,
    resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1,
    StandaloneLayoutRequestV1,
    plan_physical_layout_v1,
)
from relativity_kernel_dsl.layout_transform_v1 import pack_layout_v1
from relativity_kernel_dsl.layout_decode_v1 import decode_layout_v1
from relativity_kernel_dsl.layout_interpreter_v1 import (
    ExecutionEvidenceV1,
    LayoutInterpreterErrorV1,
    execute_layout_ir_entry_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module
from relativity_kernel_dsl.typed_ir_interpreter_v1 import execute_typed_ir_entry_v1


SOURCE = """\
field src: vec3[]
field dst: vec4[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""
LAYOUTS = ("DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS")


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _bits(value: tuple[float, ...]) -> bytes:
    return struct.pack("<" + "f" * len(value), *value)


def _logical(n: int):
    edge = (
        (0.0, -0.0, math.ldexp(1.0, -149)),
        (math.ldexp(1.0, -126), -math.ldexp(1.0, -149), 1.00000006),
        (16777216.0, -16777216.0, 0.3333333432674408),
    )
    src = tuple(tuple(_f32(x) for x in edge[i % len(edge)]) for i in range(n))
    dst = tuple(tuple(_f32(-1000.0 - i * 4 - lane) for lane in range(4)) for i in range(n))
    return MappingProxyType({ResourceId("r0"): src, ResourceId("r1"): dst})


def _oracle(src, offset):
    rounded_offset = tuple(_f32(x) for x in offset)
    return tuple(
        tuple(_f32(_f32(v) + rounded_offset[lane]) for lane, v in enumerate(value)) + (_f32(1.0),)
        for value in src
    )


def _fixture(n: int, layout_name: str):
    module = lower_module(parse(SOURCE), source_id="native-msl/vector-fixture.rfrk")
    assert validate_module(module) == ()
    entry = module.entries[0]
    domain = IndexDomainV1(
        "particles", EntryParameterExtentV1(entry.id, entry.parameters[0].id), 65)
    typed_hash = hashlib.sha256(dump_module(module).encode()).hexdigest()
    if layout_name == "DENSE":
        layout = LayoutIRModuleV1(
            "relativity.layout-ir/v1", typed_hash, (domain,), (),
            (StandaloneFieldV1(ResourceId("r0"), "particles"),
             StandaloneFieldV1(ResourceId("r1"), "particles")), (),
        )
        requests = (
            StandaloneLayoutRequestV1(ResourceId("r0"), "DENSE"),
            StandaloneLayoutRequestV1(ResourceId("r1"), "DENSE"),
        )
    else:
        layout = LayoutIRModuleV1(
            "relativity.layout-ir/v1", typed_hash, (domain,),
            (FieldBundleV1("particles", "particles", (
                ("src", ResourceId("r0")), ("dst", ResourceId("r1")))),), (), (),
        )
        requests = (BundleLayoutRequestV1("particles", layout_name),)
    resolved = resolve_layout_domains_v1(
        layout, module, entry.id, ((entry.parameters[0].id, n),))
    keys = tuple((7, 1, 7)[i] if n == 3 else ((i * 2654435761) & 0xFFFFFFFF)
                 for i in range(n)) if layout_name.startswith("MORTON") else None
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    logical = _logical(n)
    buffers, _ = pack_layout_v1(module, layout, resolved, plan, logical, keys)
    return module, layout, resolved, plan, keys, logical, buffers


def _contiguous(module, n, logical, offset):
    src = b"".join(_bits(item) + b"\0" * 4 for item in logical[ResourceId("r0")])
    dst = b"".join(_bits(item) for item in logical[ResourceId("r1")])
    result = execute_typed_ir_entry_v1(
        module, EntryId("e0"), (n, offset),
        ((ResourceId("r0"), src), (ResourceId("r1"), dst)),
    )
    raw = dict(result.resources)["r1"]
    return tuple(struct.unpack_from("<4f", raw, i * 16) for i in range(n))


@pytest.mark.parametrize("n", [0, 1, 3, 65])
@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_slice6_unchanged_typed_ir_vector_kernel_is_bit_exact_across_five_layouts(n, layout_name):
    module, layout, resolved, plan, keys, logical, buffers = _fixture(n, layout_name)
    source_before = SOURCE
    typed_before = dump_module(module)
    offset = (_f32(-0.0), _f32(math.ldexp(1.0, -149)), _f32(1.00000006))
    output, evidence = execute_layout_ir_entry_v1(
        module, layout, resolved, plan, EntryId("e0"), (n, offset), buffers, keys
    )
    decoded = decode_layout_v1(module, layout, resolved, plan, output, keys)
    oracle = _oracle(logical[ResourceId("r0")], offset)
    contiguous = _contiguous(module, n, logical, offset)
    assert tuple(_bits(x) for x in decoded[ResourceId("r1")]) == tuple(_bits(x) for x in oracle)
    assert tuple(_bits(x) for x in contiguous) == tuple(_bits(x) for x in oracle)
    assert decoded[ResourceId("r0")] == logical[ResourceId("r0")]
    assert SOURCE == source_before and dump_module(module) == typed_before
    assert evidence.layout_id == layout_name
    assert evidence.active_invocations == tuple(range(n))
    assert evidence.input_buffer_sha256 == tuple(
        (item.id, hashlib.sha256(buffers[item.id]).hexdigest()) for item in plan.buffers)
    assert evidence.output_buffer_sha256 == tuple(
        (item.id, hashlib.sha256(output[item.id]).hexdigest()) for item in plan.buffers)
    assert evidence.canaries_preserved and evidence.padding_zero_before and evidence.padding_zero_after
    assert evidence.direct_native_executed is False and evidence.native_execution_verified is False
    assert type(evidence.steps) is int and evidence.steps >= n


def test_slice6_same_typed_ir_hash_but_dense_has_different_layout_ir_only():
    from pathlib import Path
    golden = Path(__file__).parent / "golden/native-msl-v1/fixtures/vector/source.rfrk"
    assert golden.read_text(encoding="utf-8") == SOURCE
    dense = _fixture(3, "DENSE")
    aos = _fixture(3, "AOS")
    assert dump_module(dense[0]) == dump_module(aos[0])
    assert dense[1].typed_ir_sha256 == aos[1].typed_ir_sha256
    assert dense[2].typed_ir_sha256 == aos[2].typed_ir_sha256
    assert dense[2].layout_ir_sha256 != aos[2].layout_ir_sha256


def test_slice6_duplicate_morton_keys_share_one_permutation_and_use_l2p():
    module, layout, resolved, plan, keys, logical, buffers = _fixture(3, "MORTON_AOS")
    assert keys == (7, 1, 7)
    assert plan.accesses[0].permutation is plan.accesses[1].permutation
    assert plan.accesses[0].permutation.logical_to_physical == (1, 0, 2)
    output, _ = execute_layout_ir_entry_v1(
        module, layout, resolved, plan, EntryId("e0"),
        (3, (0.0, 0.0, 0.0)), buffers, keys,
    )
    decoded = decode_layout_v1(module, layout, resolved, plan, output, keys)
    assert decoded[ResourceId("r1")] == _oracle(logical[ResourceId("r0")], (0.0, 0.0, 0.0))


@pytest.mark.parametrize("attack", [
    "stale_plan", "stale_sidecar", "stale_module", "stale_extent", "missing_buffer",
    "truncated", "missing_permutation_metadata", "wrong_access", "overlap", "padding",
])
def test_slice6_rejects_mapping_and_buffer_attacks_as_lay011(attack):
    module, layout, resolved, plan, keys, logical, buffers = _fixture(3, "MORTON_AOS")
    changed_module, changed_layout, changed_resolved, changed_plan = module, layout, resolved, plan
    changed_buffers = dict(buffers)
    params = (3, (0.0, 0.0, 0.0))
    if attack == "stale_plan": changed_plan = replace(plan, layout_ir_sha256="0" * 64)
    elif attack == "stale_sidecar": changed_layout = replace(layout, typed_ir_sha256="0" * 64)
    elif attack == "stale_module":
        changed_module = lower_module(parse(SOURCE), source_id="different.rfrk")
    elif attack == "stale_extent": params = (1, (0.0, 0.0, 0.0))
    elif attack == "missing_buffer": changed_buffers.pop(plan.buffers[-1].id)
    elif attack == "truncated": changed_buffers[plan.buffers[-1].id] = changed_buffers[plan.buffers[-1].id][:-1]
    elif attack == "missing_permutation_metadata": changed_buffers.pop(plan.buffers[0].id)
    elif attack == "wrong_access":
        changed_plan = replace(
            plan, accesses=(replace(plan.accesses[0], buffer_id=plan.buffers[0].id), plan.accesses[1]))
    elif attack == "overlap":
        changed_plan = replace(plan, accesses=(plan.accesses[0], replace(plan.accesses[1], base_offset=0)))
    else:
        payload = bytearray(changed_buffers[plan.accesses[0].buffer_id]); payload[12] = 1
        changed_buffers[plan.accesses[0].buffer_id] = bytes(payload)
    with pytest.raises(LayoutInterpreterErrorV1) as raised:
        execute_layout_ir_entry_v1(
            changed_module, changed_layout, changed_resolved, changed_plan, EntryId("e0"),
            params, MappingProxyType(changed_buffers), keys,
        )
    assert raised.value.diagnostics[0].code == "LAY011"
    assert not hasattr(raised.value, "buffers") and not hasattr(raised.value, "evidence")


def test_slice6_budget_exhaustion_is_lay011_and_atomic():
    module, layout, resolved, plan, keys, logical, buffers = _fixture(3, "AOS")
    with pytest.raises(LayoutInterpreterErrorV1) as raised:
        execute_layout_ir_entry_v1(
            module, layout, resolved, plan, EntryId("e0"),
            (3, (0.0, 0.0, 0.0)), buffers, keys, max_steps=1,
        )
    assert raised.value.diagnostics[0].code == "LAY011"
    assert not hasattr(raised.value, "buffers") and not hasattr(raised.value, "evidence")


def test_slice6_address_and_permutation_poisoning_each_diverges(monkeypatch):
    module, layout, resolved, plan, keys, logical, buffers = _fixture(3, "MORTON_AOS")
    import relativity_kernel_dsl.layout_interpreter_v1 as candidate
    expected = _oracle(logical[ResourceId("r0")], (0.0, 0.0, 0.0))

    original_permutation = candidate._logical_to_physical_v1
    def wrong_destination_permutation(access, index, raw, morton_keys):
        if access.resource_id == ResourceId("r1"):
            return index
        return original_permutation(access, index, raw, morton_keys)
    monkeypatch.setattr(candidate, "_logical_to_physical_v1", wrong_destination_permutation)
    output, _ = candidate.execute_layout_ir_entry_v1(
        module, layout, resolved, plan, EntryId("e0"), (3, (0.0, 0.0, 0.0)), buffers, keys)
    actual = decode_layout_v1(module, layout, resolved, plan, output, keys)[ResourceId("r1")]
    assert tuple(_bits(x) for x in actual) != tuple(_bits(x) for x in expected)

    monkeypatch.undo()
    original_address = candidate._physical_address_v1
    def wrong_destination_address(access, index, raw, morton_keys):
        if access.resource_id == ResourceId("r1") and index == 0:
            return original_address(access, 1, raw, morton_keys)
        return original_address(access, index, raw, morton_keys)
    monkeypatch.setattr(candidate, "_physical_address_v1", wrong_destination_address)
    output, _ = candidate.execute_layout_ir_entry_v1(
        module, layout, resolved, plan, EntryId("e0"), (3, (0.0, 0.0, 0.0)), buffers, keys)
    actual = decode_layout_v1(module, layout, resolved, plan, output, keys)[ResourceId("r1")]
    assert tuple(_bits(x) for x in actual) != tuple(_bits(x) for x in expected)


def test_slice6_interpreter_contiguous_and_clean_oracle_are_independently_poisonable(monkeypatch):
    module, layout, resolved, plan, keys, logical, buffers = _fixture(3, "AOS")
    import relativity_kernel_dsl.layout_interpreter_v1 as candidate
    import relativity_kernel_dsl.typed_ir_interpreter_v1 as contiguous
    expected = _oracle(logical[ResourceId("r0")], (0.0, 0.0, 0.0))
    monkeypatch.setattr(candidate, "_round_f32_v1", lambda x: _f32(x + 1.0))
    output, _ = candidate.execute_layout_ir_entry_v1(
        module, layout, resolved, plan, EntryId("e0"), (3, (0.0, 0.0, 0.0)), buffers, keys)
    decoded = decode_layout_v1(module, layout, resolved, plan, output, keys)[ResourceId("r1")]
    assert tuple(_bits(x) for x in decoded) != tuple(_bits(x) for x in expected)
    monkeypatch.undo()
    monkeypatch.setattr(contiguous, "_f32", lambda x: _f32(x + 1.0))
    poisoned = _contiguous(module, 3, logical, (0.0, 0.0, 0.0))
    assert tuple(_bits(x) for x in poisoned) != tuple(_bits(x) for x in expected)
    monkeypatch.undo()
    bad_oracle = tuple((x[0], x[1], x[2], _f32(2.0)) for x in expected)
    assert tuple(_bits(x) for x in bad_oracle) != tuple(_bits(x) for x in expected)


def test_slice6_evidence_is_immutable_and_execution_is_concurrently_deterministic():
    fixture = _fixture(65, "MORTON_SOA")
    module, layout, resolved, plan, keys, logical, buffers = fixture
    args = (module, layout, resolved, plan, EntryId("e0"),
            (65, (0.0, math.ldexp(1.0, -149), 1.00000006)), buffers, keys)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: execute_layout_ir_entry_v1(*args), range(32)))
    assert all(dict(output) == dict(results[0][0]) and evidence == results[0][1]
               for output, evidence in results)
    assert type(results[0][1]) is ExecutionEvidenceV1
    with pytest.raises(FrozenInstanceError):
        results[0][1].steps = 0
    with pytest.raises(TypeError):
        results[0][0]["extra"] = b""


def test_slice6_module_imports_neither_packer_nor_decoder():
    import ast
    from pathlib import Path
    import relativity_kernel_dsl.layout_interpreter_v1 as candidate
    tree = ast.parse(Path(candidate.__file__).read_text(encoding="utf-8"))
    imports = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for alias in node.names}
    assert "pack_layout_v1" not in imports
    assert "decode_layout_v1" not in imports
