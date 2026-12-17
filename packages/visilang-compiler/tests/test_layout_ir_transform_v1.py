"""LayoutIR HEADLESS Slice 9: explicit atomic bytes transforms."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
from types import MappingProxyType

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.layout_decode_v1 import decode_layout_v1, validate_packed_layout_v1
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StandaloneFieldV1, StaticExtentV1,
    resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, plan_physical_layout_v1,
)
from relativity_kernel_dsl.layout_transform_v1 import pack_layout_v1
from relativity_kernel_dsl.layout_transform_runtime_v1 import (
    LayoutTransformEvidenceV1, LayoutTransformResultV1, LayoutTransformV1,
    execute_layout_transform_v1, plan_layout_transform_v1,
    validate_layout_transform_evidence_v1,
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
LAYOUTS = ("SOA", "AOS", "MORTON_SOA", "MORTON_AOS")
EXTENTS = (0, 1, 3, 65)


def _fixture(extent: int, layout_name: str, *, salt: int = 0):
    module = lower_module(parse(SOURCE), source_id="layout_slice9.rfrk")
    assert validate_module(module) == ()
    layout = LayoutIRModuleV1(
        "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
        (IndexDomainV1("particles", StaticExtentV1(extent), extent),),
        (FieldBundleV1("particles", "particles", (
            ("key_copy", M.ResourceId("r0")), ("position", M.ResourceId("r1")))),),
        (), (),
    )
    resolved = resolve_layout_domains_v1(layout, module, M.EntryId("e0"), ())
    keys = tuple(((i * 17 + salt) % 5) for i in range(extent)) if layout_name.startswith("MORTON") else None
    requests = (BundleLayoutRequestV1("particles", layout_name),)
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    return module, layout, resolved, plan, keys


def _content(n: int):
    return MappingProxyType({
        M.ResourceId("r0"): tuple(100 + i for i in range(n)),
        M.ResourceId("r1"): tuple((float(i), float(i + 10), float(i + 20)) for i in range(n)),
    })


FULL_SOURCE = """\
field first: i32[]
field middle: vec3[]
field last: vec4[]
field standalone: f32[]
kernel k(n: i32):
    for i in range(n):
        first[i] = 0
"""


def _full_fixture(extent: int, layout_name: str):
    module = lower_module(parse(FULL_SOURCE), source_id="layout_full_content.rfrk")
    assert validate_module(module) == ()
    domain = (IndexDomainV1("d", StaticExtentV1(extent), extent),)
    if layout_name == "DENSE":
        layout = LayoutIRModuleV1(
            "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
            domain, (), tuple(StandaloneFieldV1(M.ResourceId(f"r{i}"), "d") for i in range(4)), ())
        requests = tuple(
            StandaloneLayoutRequestV1(M.ResourceId(f"r{i}"), "DENSE") for i in range(4))
        keys = None
    else:
        layout = LayoutIRModuleV1(
            "relativity.layout-ir/v1", hashlib.sha256(dump_module(module).encode()).hexdigest(),
            domain, (FieldBundleV1("bundle", "d", (
                ("first", M.ResourceId("r0")), ("middle", M.ResourceId("r1")),
                ("last", M.ResourceId("r2")))),),
            (StandaloneFieldV1(M.ResourceId("r3"), "d"),), ())
        requests = (BundleLayoutRequestV1("bundle", layout_name),
                    StandaloneLayoutRequestV1(M.ResourceId("r3"), "DENSE"))
        keys = tuple((i * 7) % 3 for i in range(extent)) if layout_name.startswith("MORTON") else None
    resolved = resolve_layout_domains_v1(layout, module, M.EntryId("e0"), ())
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    return module, layout, resolved, plan, keys


def _full_content(n: int):
    return MappingProxyType({
        M.ResourceId("r0"): tuple(10 + i for i in range(n)),
        M.ResourceId("r1"): tuple((float(i), float(i + 1), float(i + 2)) for i in range(n)),
        M.ResourceId("r2"): tuple((float(i), float(i + 1), float(i + 2), float(i + 3)) for i in range(n)),
        M.ResourceId("r3"): tuple(float(i) for i in range(n)),
    })


def _mutate_full_content(content, resource_index):
    changed = dict(content)
    rid = M.ResourceId(f"r{resource_index}")
    replacements = (999, (9.0, 8.0, 7.0), (9.0, 8.0, 7.0, 6.0), 9.0)
    changed[rid] = (replacements[resource_index],) + changed[rid][1:]
    return MappingProxyType(changed)


def _plan(kind, case, *, source_plan=None, target_plan=None, source_keys=None, target_keys=None):
    module, layout, resolved, _, _ = case
    node = {"PACK": "layout_pack", "UNPACK": "layout_unpack", "REORDER": "layout_reorder"}[kind]
    return plan_layout_transform_v1(
        kind, module, layout, resolved, source_plan, target_plan,
        source_keys, target_keys, node,
    )


def _assert_code(code, call):
    with pytest.raises(Exception) as caught:
        call()
    assert caught.value.diagnostics[0].code == code
    assert not hasattr(caught.value, "result") and not hasattr(caught.value, "evidence")


def test_slice9_exact_frozen_transform_result_and_evidence_contract():
    case = _fixture(3, "SOA")
    transform = _plan("PACK", case, target_plan=case[3])
    result = execute_layout_transform_v1(
        transform, case[0], case[1], case[2], _content(3), target_plan=case[3])
    assert tuple(f.name for f in fields(LayoutTransformV1)) == (
        "schema", "kind", "typed_ir_sha256", "layout_ir_sha256", "resolution_sha256",
        "source_plan_sha256", "target_plan_sha256", "domain_extents", "read_buffer_ids",
        "write_buffer_ids", "scratch_policy", "adapter", "graph_node_id",
        "source_permutation_sha256", "target_permutation_sha256",
    )
    assert type(result) is LayoutTransformResultV1
    assert type(result.evidence) is LayoutTransformEvidenceV1
    assert result.evidence.completion == "SUCCEEDED"
    assert (result.evidence.native_claim, result.evidence.performance_claim,
            result.evidence.overlap_claim, result.evidence.provenance_authentication_claim) == (False,) * 4
    assert result.evidence.adapter == "RECORDING_BYTES"
    assert validate_layout_transform_evidence_v1(
        result, transform, case[0], case[1], case[2], None, case[3], None, None,
        None, _content(3)) is result
    with pytest.raises(FrozenInstanceError):
        transform.kind = "UNPACK"  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.buffers["x"] = b""  # type: ignore[index]


@pytest.mark.parametrize("extent", EXTENTS)
@pytest.mark.parametrize("source_layout", LAYOUTS)
@pytest.mark.parametrize("target_layout", LAYOUTS)
def test_slice9_reorder_matrix_decode_repack_duplicate_morton_keys(extent, source_layout, target_layout):
    source = _fixture(extent, source_layout, salt=0)
    target = _fixture(extent, target_layout, salt=2)
    logical = _content(extent)
    source_buffers, _ = pack_layout_v1(source[0], source[1], source[2], source[3], logical, source[4])
    if source[3] == target[3]:
        _assert_code("LAY012", lambda: _plan(
            "REORDER", source, source_plan=source[3], target_plan=target[3],
            source_keys=source[4], target_keys=target[4]))
        return
    transform = _plan(
        "REORDER", source, source_plan=source[3], target_plan=target[3],
        source_keys=source[4], target_keys=target[4])
    result = execute_layout_transform_v1(
        transform, source[0], source[1], source[2], source_buffers,
        source_plan=source[3], target_plan=target[3],
        source_morton_keys=source[4], target_morton_keys=target[4])
    assert validate_packed_layout_v1(
        target[0], target[1], target[2], target[3], result.buffers, target[4]) == ()
    assert decode_layout_v1(
        target[0], target[1], target[2], target[3], result.buffers, target[4]) == logical
    assert decode_layout_v1(
        source[0], source[1], source[2], source[3], source_buffers, source[4]) == logical
    assert set(transform.read_buffer_ids).isdisjoint(transform.write_buffer_ids)
    assert transform.scratch_policy == "DISTINCT_TARGET"
    assert result.evidence.canonical_input_sha256 == result.evidence.canonical_output_sha256
    assert result.evidence.source_buffer_sha256 == tuple(
        (b.id, hashlib.sha256(source_buffers[b.id]).hexdigest()) for b in source[3].buffers)
    assert result.evidence.target_buffer_sha256 == tuple(
        (b.id, hashlib.sha256(result.buffers[b.id]).hexdigest()) for b in target[3].buffers)


@pytest.mark.parametrize("extent", EXTENTS)
@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_slice9_pack_then_unpack_explicit_plans(extent, layout_name):
    case = _fixture(extent, layout_name)
    pack = _plan("PACK", case, target_plan=case[3], target_keys=case[4])
    packed = execute_layout_transform_v1(
        pack, case[0], case[1], case[2], _content(extent),
        target_plan=case[3], target_morton_keys=case[4])
    unpack = _plan("UNPACK", case, source_plan=case[3], source_keys=case[4])
    decoded = execute_layout_transform_v1(
        unpack, case[0], case[1], case[2], packed.buffers,
        source_plan=case[3], source_morton_keys=case[4])
    assert decoded.logical_content == _content(extent)
    assert pack.scratch_policy == unpack.scratch_policy == "NONE"
    assert decoded.evidence.canonical_input_sha256 == decoded.evidence.canonical_output_sha256
    if extent == 0:
        assert packed.buffers == MappingProxyType({b.id: b"" for b in case[3].buffers})
        assert packed.evidence.operation_facts == decoded.evidence.operation_facts == ()
        assert packed.evidence.runtime_operation_count == decoded.evidence.runtime_operation_count == 0


def test_slice9_reorder_rejects_source_target_alias_and_equal_physical_ids_lay012():
    case = _fixture(3, "SOA")
    _assert_code("LAY012", lambda: _plan(
        "REORDER", case, source_plan=case[3], target_plan=case[3]))


@pytest.mark.parametrize("attack", (
    "kind", "source_hash", "target_hash", "extent", "source_permutation",
    "target_permutation", "scratch", "adapter", "read_missing", "write_missing",
    "overlap", "node", "hidden_copy",
))
def test_slice9_plan_validation_rejects_stale_hidden_or_incomplete_facts(attack):
    source = _fixture(3, "SOA")
    target = _fixture(3, "AOS")
    good = _plan("REORDER", source, source_plan=source[3], target_plan=target[3])
    changes = {
        "kind": {"kind": "COPY"}, "source_hash": {"source_plan_sha256": "0" * 64},
        "target_hash": {"target_plan_sha256": "0" * 64}, "extent": {"domain_extents": (4,)},
        "source_permutation": {"source_permutation_sha256": ("0" * 64,)},
        "target_permutation": {"target_permutation_sha256": ("0" * 64,)},
        "scratch": {"scratch_policy": "HIDDEN"}, "adapter": {"adapter": "NATIVE"},
        "read_missing": {"read_buffer_ids": good.read_buffer_ids[:-1]},
        "write_missing": {"write_buffer_ids": good.write_buffer_ids[:-1]},
        "overlap": {"write_buffer_ids": good.read_buffer_ids},
        "node": {"graph_node_id": "layout_compute"},
        "hidden_copy": {"read_buffer_ids": good.read_buffer_ids + ("scratch",)},
    }
    bad = replace(good, **changes[attack])
    expected = "LAY012" if attack in {"overlap", "scratch", "hidden_copy"} else "LAY018"
    _assert_code(expected, lambda: execute_layout_transform_v1(
        bad, source[0], source[1], source[2], MappingProxyType({}),
        source_plan=source[3], target_plan=target[3]))


@pytest.mark.parametrize("field,value", (
    ("completion", "PARTIAL"), ("native_claim", True), ("performance_claim", True),
    ("overlap_claim", True), ("provenance_authentication_claim", True),
    ("read_buffer_ids", ()), ("write_buffer_ids", ()),
    ("adapter", "NATIVE"), ("operation_facts", ()),
))
def test_slice9_evidence_rejects_partial_forged_completion_and_claims(field, value):
    case = _fixture(3, "SOA")
    transform = _plan("PACK", case, target_plan=case[3])
    result = execute_layout_transform_v1(
        transform, case[0], case[1], case[2], _content(3), target_plan=case[3])
    bad = replace(result, evidence=replace(result.evidence, **{field: value}))
    expected = "LAY999" if field in {"native_claim", "performance_claim"} else "LAY018"
    _assert_code(expected, lambda: validate_layout_transform_evidence_v1(
        bad, transform, case[0], case[1], case[2], None, case[3], None, None,
        None, _content(3)))


@pytest.mark.parametrize("kind", ("PACK", "UNPACK", "REORDER"))
@pytest.mark.parametrize("field,value", (
    ("ordinal", 999999),
    ("graph_node_id", "forged:graph-node"),
    ("source_buffer_id", "forged:source"),
    ("target_buffer_id", "forged:target"),
    ("bytes_count", 999999),
))
def test_correction_k1_reconstructs_every_operation_fact(kind, field, value):
    source = _fixture(3, "SOA")
    target = _fixture(3, "AOS")
    logical = _content(3)
    source_buffers, _ = pack_layout_v1(
        source[0], source[1], source[2], source[3], logical, source[4])
    if kind == "PACK":
        transform = _plan("PACK", target, target_plan=target[3])
        result = execute_layout_transform_v1(
            transform, target[0], target[1], target[2], logical, target_plan=target[3])
        validation = (None, target[3], None, None, None, logical)
    elif kind == "UNPACK":
        transform = _plan("UNPACK", source, source_plan=source[3])
        result = execute_layout_transform_v1(
            transform, source[0], source[1], source[2], source_buffers,
            source_plan=source[3])
        validation = (source[3], None, None, None, source_buffers, None)
    else:
        transform = _plan(
            "REORDER", source, source_plan=source[3], target_plan=target[3])
        result = execute_layout_transform_v1(
            transform, source[0], source[1], source[2], source_buffers,
            source_plan=source[3], target_plan=target[3])
        validation = (source[3], target[3], None, None, source_buffers, None)
    facts = list(result.evidence.operation_facts)
    facts[0] = replace(facts[0], **{field: value})
    forged = replace(
        result,
        evidence=replace(result.evidence, operation_facts=tuple(facts)),
    )
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        forged, transform, source[0], source[1], source[2], *validation))


def test_correction_k2_pack_rejects_forged_canonical_input_sha256():
    case = _fixture(3, "SOA")
    logical = _content(3)
    transform = _plan("PACK", case, target_plan=case[3])
    result = execute_layout_transform_v1(
        transform, case[0], case[1], case[2], logical, target_plan=case[3])
    forged = replace(
        result,
        evidence=replace(result.evidence, canonical_input_sha256="0" * 64),
    )
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        forged, transform, case[0], case[1], case[2], None, case[3], None, None,
        None, logical))
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        result, transform, case[0], case[1], case[2], None, case[3], None, None))


def test_correction_k3_pack_rejects_hidden_logical_content():
    case = _fixture(3, "SOA")
    logical = _content(3)
    transform = _plan("PACK", case, target_plan=case[3])
    result = execute_layout_transform_v1(
        transform, case[0], case[1], case[2], logical, target_plan=case[3])
    forged = replace(
        result, logical_content=MappingProxyType({"hidden": "publication"}))
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        forged, transform, case[0], case[1], case[2], None, case[3], None, None,
        None, logical))


@pytest.mark.parametrize("surface", ("pack_input", "unpack_output"))
def test_correction_full_declared_content_binding_rejects_unused_r1_mutation(surface):
    case = _fixture(3, "SOA")
    assert case[3].logical_resource_order == (M.ResourceId("r0"),)
    assert tuple(access.resource_id for access in case[3].accesses) == (
        M.ResourceId("r0"), M.ResourceId("r1"))
    logical = _content(3)
    pack = _plan("PACK", case, target_plan=case[3])
    packed = execute_layout_transform_v1(
        pack, case[0], case[1], case[2], logical, target_plan=case[3])
    changed = MappingProxyType({
        M.ResourceId("r0"): logical[M.ResourceId("r0")],
        M.ResourceId("r1"): ((-1.0, -2.0, -3.0),) + logical[M.ResourceId("r1")][1:],
    })
    if surface == "pack_input":
        forged = packed
        validation = (pack, None, case[3], None, None, None, changed)
    else:
        unpack = _plan("UNPACK", case, source_plan=case[3])
        clean = execute_layout_transform_v1(
            unpack, case[0], case[1], case[2], packed.buffers,
            source_plan=case[3])
        forged = replace(clean, logical_content=changed)
        validation = (unpack, case[3], None, None, None, packed.buffers, None)
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        forged, validation[0], case[0], case[1], case[2], *validation[1:]))


@pytest.mark.parametrize("layout_name", ("DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS"))
@pytest.mark.parametrize("resource_index", (0, 1, 2, 3))
def test_correction_full_content_binds_first_middle_last_and_unused_bundle_or_standalone(
        layout_name, resource_index):
    case = _full_fixture(3, layout_name)
    logical = _full_content(3)
    assert case[3].canonical_content_order == tuple(
        M.ResourceId(f"r{i}") for i in range(4))
    assert case[3].logical_resource_order == (M.ResourceId("r0"),)
    pack = _plan("PACK", case, target_plan=case[3], target_keys=case[4])
    clean = execute_layout_transform_v1(
        pack, case[0], case[1], case[2], logical,
        target_plan=case[3], target_morton_keys=case[4])
    changed = _mutate_full_content(logical, resource_index)
    changed_pack = execute_layout_transform_v1(
        pack, case[0], case[1], case[2], changed,
        target_plan=case[3], target_morton_keys=case[4])
    assert changed_pack.evidence.canonical_input_sha256 != clean.evidence.canonical_input_sha256
    assert changed_pack.buffers != clean.buffers
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        clean, pack, case[0], case[1], case[2], None, case[3], None, case[4],
        None, changed))
    unpack = _plan("UNPACK", case, source_plan=case[3], source_keys=case[4])
    unpacked = execute_layout_transform_v1(
        unpack, case[0], case[1], case[2], clean.buffers,
        source_plan=case[3], source_morton_keys=case[4])
    forged = replace(unpacked, logical_content=changed)
    _assert_code("LAY018", lambda: validate_layout_transform_evidence_v1(
        forged, unpack, case[0], case[1], case[2], case[3], None, case[4], None,
        clean.buffers, None))


@pytest.mark.parametrize("resource_index", (0, 1, 2, 3))
def test_correction_reorder_canonical_equality_binds_every_declared_resource(resource_index):
    source = _full_fixture(3, "SOA")
    target_plan = plan_physical_layout_v1(
        source[0], source[1], source[2],
        (BundleLayoutRequestV1("bundle", "AOS"),
         StandaloneLayoutRequestV1(M.ResourceId("r3"), "DENSE")))
    reorder = _plan(
        "REORDER", source, source_plan=source[3], target_plan=target_plan)
    baseline_input, _ = pack_layout_v1(
        source[0], source[1], source[2], source[3], _full_content(3))
    baseline = execute_layout_transform_v1(
        reorder, source[0], source[1], source[2], baseline_input,
        source_plan=source[3], target_plan=target_plan)
    changed_input, _ = pack_layout_v1(
        source[0], source[1], source[2], source[3],
        _mutate_full_content(_full_content(3), resource_index))
    changed = execute_layout_transform_v1(
        reorder, source[0], source[1], source[2], changed_input,
        source_plan=source[3], target_plan=target_plan)
    assert baseline.evidence.canonical_input_sha256 == baseline.evidence.canonical_output_sha256
    assert changed.evidence.canonical_input_sha256 == changed.evidence.canonical_output_sha256
    assert changed.evidence.canonical_input_sha256 != baseline.evidence.canonical_input_sha256


@pytest.mark.parametrize("layout_name", ("DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS"))
@pytest.mark.parametrize("key_attack", ("missing", "extra"))
@pytest.mark.parametrize("surface", ("pack_input", "unpack_output"))
def test_correction_n0_requires_exact_full_content_key_set(layout_name, key_attack, surface):
    case = _full_fixture(0, layout_name)
    clean_logical = _full_content(0)
    logical = dict(clean_logical)
    if key_attack == "missing":
        logical.pop(M.ResourceId("r3"))
    else:
        logical[M.ResourceId("r9")] = ()
    malformed = MappingProxyType(logical)
    pack = _plan("PACK", case, target_plan=case[3], target_keys=case[4])
    if surface == "pack_input":
        _assert_code("LAY004", lambda: execute_layout_transform_v1(
            pack, case[0], case[1], case[2], malformed,
            target_plan=case[3], target_morton_keys=case[4]))
        return
    packed = execute_layout_transform_v1(
        pack, case[0], case[1], case[2], clean_logical,
        target_plan=case[3], target_morton_keys=case[4])
    unpack = _plan("UNPACK", case, source_plan=case[3], source_keys=case[4])
    result = execute_layout_transform_v1(
        unpack, case[0], case[1], case[2], packed.buffers,
        source_plan=case[3], source_morton_keys=case[4])
    forged = replace(result, logical_content=malformed)
    _assert_code("LAY004", lambda: validate_layout_transform_evidence_v1(
        forged, unpack, case[0], case[1], case[2], case[3], None, case[4], None,
        packed.buffers, None))


def test_slice9_failure_injection_is_atomic_at_every_declared_phase_and_source_unchanged():
    source = _fixture(3, "SOA")
    target = _fixture(3, "AOS")
    source_buffers, _ = pack_layout_v1(source[0], source[1], source[2], source[3], _content(3))
    transform = _plan("REORDER", source, source_plan=source[3], target_plan=target[3])
    baseline = dict(source_buffers)
    phases = []
    execute_layout_transform_v1(
        transform, source[0], source[1], source[2], source_buffers,
        source_plan=source[3], target_plan=target[3],
        failure_injector=lambda phase, _: phases.append(phase))
    assert phases and len(phases) == len(set(phases))
    for failed_phase in phases:
        def inject(phase, _):
            if phase == failed_phase:
                raise RuntimeError("injected")
        _assert_code("LAY999", lambda: execute_layout_transform_v1(
            transform, source[0], source[1], source[2], source_buffers,
            source_plan=source[3], target_plan=target[3], failure_injector=inject))
        assert dict(source_buffers) == baseline


def test_slice9_deterministic_concurrent_no_rm_or_typed_ir_mutation():
    source = _fixture(65, "SOA")
    target = _fixture(65, "MORTON_AOS")
    source_buffers, _ = pack_layout_v1(source[0], source[1], source[2], source[3], _content(65))
    transform = _plan(
        "REORDER", source, source_plan=source[3], target_plan=target[3], target_keys=target[4])
    before = (dump_module(source[0]), repr(source[1]), repr(source[2]), repr(source[3]), dict(source_buffers))
    def run(_):
        return execute_layout_transform_v1(
            transform, source[0], source[1], source[2], source_buffers,
            source_plan=source[3], target_plan=target[3], target_morton_keys=target[4])
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(run, range(64)))
    assert len(set(results)) == 1
    assert before == (dump_module(source[0]), repr(source[1]), repr(source[2]), repr(source[3]), dict(source_buffers))
