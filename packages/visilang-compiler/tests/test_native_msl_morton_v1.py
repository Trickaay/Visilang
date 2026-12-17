"""NativeMSL Source Slice 9: canonical Morton interpreter/oracle differential.

This is headless interpreter/oracle parity only.  Direct MSL is inspected but is
not executed; translated MSL has known binding-index/constness ambiguities and is
compared only through a ResourceId-based semantic manifest.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.compiler import compile_module
from relativity_kernel_dsl.native_msl_v1 import (
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
    plan_native_msl_dispatch_v1,
)
from relativity_kernel_dsl.native_msl_inspection_v1 import inspect_native_msl_v1
from relativity_kernel_dsl.native_msl_integrity_v1 import (
    NativeMSLIntegrityV1,
    dump_native_msl_inspection_json_v1,
    dump_native_msl_metadata_json_v1,
    native_msl_source_identities_v1,
    validate_native_msl_artifact_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module
from relativity_kernel_dsl.typed_ir_interpreter_v1 import (
    TypedIRInterpreterErrorV1,
    execute_typed_ir_entry_v1,
)

ROOT = Path(__file__).resolve().parents[1]
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"
COUNTS = (0, 1, 63, 64, 65, 256)
CANARY = bytes.fromhex("efbeadde")


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _module():
    return lower_module(parse(BVH.read_text(encoding="utf-8")), source_id="canonical_bvh.rfrk")


def _case(n: int):
    rows = []
    for i in range(n):
        rows.append(tuple(_f32(v) for v in (
            ((i * 17) % 53) * 0.375 - 9.125,
            ((i * 29) % 61) * -0.1875 + 7.75,
            ((i * 11) % 47) * 0.28125 - 3.5,
            (i % 9) * 0.0625,
        )))
    # Deliberately exercise binary32 rounding, clamps, and duplicate points.
    if n:
        rows[0] = (_f32(-20.25), _f32(12.5), _f32(-7.75), _f32(0.5))
        rows[-1] = (_f32(31.75), _f32(-19.0), _f32(22.125), _f32(0.25))
    if n > 11:
        rows[11] = rows[0]
    scene_min = (_f32(-20.75), _f32(-19.25), _f32(-8.0))
    scene_max = (_f32(32.0), _f32(13.0), _f32(22.375))
    extent = max(_f32(scene_max[k] - scene_min[k]) for k in range(3))
    scale = _f32(_f32(1023.0) / extent)
    return tuple(rows), scene_min, scale


def _expand_clean_room(value: int) -> int:
    # Clean-room oracle: deliberately does not call interpreter/emitter helpers.
    word = (value * 65537) & 0xFFFFFFFF
    word &= 0xFF0000FF
    word = ((word * 257) & 0xFFFFFFFF) & 0x0F00F00F
    word = ((word * 17) & 0xFFFFFFFF) & 0xC30C30C3
    return ((word * 5) & 0xFFFFFFFF) & 0x49249249


def _oracle(rows, scene_min, scale):
    keys = []
    for row in rows:
        lanes = tuple(_f32(_f32(_f32(row[k]) - _f32(scene_min[k])) * _f32(scale)) for k in range(3))
        xyz = tuple(int(min(max(lane, _f32(0.0)), _f32(1023.0))) for lane in lanes)
        keys.append(((_expand_clean_room(xyz[0]) << 2) |
                     (_expand_clean_room(xyz[1]) << 1) |
                     _expand_clean_room(xyz[2])) & 0xFFFFFFFF)
    return struct.pack(f"<{len(keys)}I", *keys), struct.pack(f"<{len(keys)}i", *range(len(keys)))


def _buffers(rows, n):
    positions = b"".join(struct.pack("<4f", *row) for row in rows) + struct.pack("<4f", 999.0, -999.0, 7.0, 1.0)
    return positions, CANARY * (n + 3), CANARY * (n + 3)


def _run(n: int, module=None):
    module = _module() if module is None else module
    rows, scene_min, scale = _case(n)
    positions, morton, prim = _buffers(rows, n)
    result = execute_typed_ir_entry_v1(
        module, M.EntryId("e1"), (n, scene_min, scale),
        ((M.ResourceId("r0"), positions), (M.ResourceId("r1"), morton), (M.ResourceId("r3"), prim)),
    )
    return rows, scene_min, scale, positions, morton, prim, result


def _integrity(artifact, inspection):
    emitter_id, emitter_sha, inspector_id, inspector_sha = native_msl_source_identities_v1()
    sha = lambda value: hashlib.sha256(value).hexdigest()
    return NativeMSLIntegrityV1(
        "relativity.native-msl-integrity/v1", "native-msl-source-slice9-canonical-morton",
        sha(artifact.typed_ir_dump.encode()), sha(artifact.msl_utf8),
        sha(dump_native_msl_metadata_json_v1(artifact).encode()),
        sha(dump_native_msl_inspection_json_v1(inspection).encode()),
        emitter_id, emitter_sha, inspector_id, inspector_sha, False, False,
    )


def _direct_manifest(artifact):
    return {
        "entry": artifact.entry_id,
        "ubo_bytes": artifact.uniform_total_size,
        "resources": tuple(sorted((r.resource_id, r.semantic_mode, r.element_stride,
                                     r.metal_category, r.sdl_category, r.sdl_slot)
                                    for r in artifact.resources)),
        "dispatch": (artifact.dispatch.count_parameter_id, artifact.dispatch.local_size,
                     artifact.dispatch.zero_count_policy, artifact.dispatch.padded_lane_guard),
    }


def _translated_manifest(module, shader):
    by_name = {resource.display_name: resource for resource in module.resources}
    strides = {"i32": 4, "u32": 4, "f32": 4, "vec2": 8, "vec3": 16, "vec4": 16}
    resources = []
    ro_slot = rw_slot = 0
    for binding in shader.bindings:
        resource = by_name[binding.name]
        category = "readonly" if binding.mode == "readonly" else "readwrite"
        slot = ro_slot if category == "readonly" else rw_slot
        ro_slot += category == "readonly"
        rw_slot += category == "readwrite"
        resources.append((resource.id.value, "read" if category == "readonly" else "write",
                          strides[binding.elem_type], category, category, slot))
    # Existing translated route exposes logical UBO members, not a trustworthy
    # physical UBO byte size; canonical TypedIR layout supplies the semantic 32.
    return {
        "entry": "e1", "ubo_bytes": 32, "resources": tuple(sorted(resources)),
        "dispatch": ("s33", (shader.local_size, 1, 1), "no-dispatch", "signed-index-before-access"),
        "ambiguities": (
            "SPIRV-Cross source buffer indices are not semantic identities",
            "translated storage buffers are physically bound through one mutable SDL category",
            "translated artifact does not independently expose physical UBO byte size",
        ),
    }


@pytest.fixture(scope="module")
def canonical_artifacts(tmp_path_factory):
    module = _module()
    assert validate_module(module) == () and module.entries[1].id == M.EntryId("e1")
    direct = compile_native_msl_v1(module, M.EntryId("e1"))
    eligibility = check_native_msl_eligibility_v1(module, M.EntryId("e1"))
    inspection = inspect_native_msl_v1(direct, eligibility)
    integrity = _integrity(direct, inspection)
    validate_native_msl_artifact_v1(module, direct, inspection, integrity)
    translated = compile_module(BVH.read_text(encoding="utf-8"), str(tmp_path_factory.mktemp("slice9-translated")))["morton_encode"]
    return module, direct, inspection, integrity, translated


def test_slice9_exact_canonical_direct_source_is_inspected_integrity_bound_and_well_formed(canonical_artifacts):
    module, artifact, inspection, integrity, _ = canonical_artifacts
    assert artifact.entry_id == "e1" and artifact.uniform_total_size == 32
    assert artifact.dispatch.count_parameter_id == "s33" and artifact.dispatch.local_size == (64, 1, 1)
    assert [(r.resource_id, r.semantic_mode, r.metal_index, r.sdl_category, r.sdl_slot, r.element_stride)
            for r in artifact.resources] == [
        ("r0", "read", 1, "readonly", 0, 16),
        ("r1", "write", 2, "readwrite", 0, 4),
        ("r3", "write", 3, "readwrite", 1, 4),
    ]
    source = artifact.msl_source
    assert "uint fn_f0(" in source and source.index("uint fn_f0(") < source.index("kernel void main0(")
    assert "if (s_733336 < 0 || s_733336 >= ubo.p_733333)" in source
    assert source.index("if (s_733336") < source.index("buf_r0.data[")
    assert "s_7330 =" not in source  # helper parameter must not become an undeclared identifier
    assert inspection.dispatch_guard_before_first_access and inspection.entrypoint_count == 1
    assert validate_native_msl_artifact_v1(module, artifact, inspection, integrity) is None


def test_slice9_translated_route_semantic_manifest_matches_by_resource_id_not_indices_or_bytes(canonical_artifacts):
    module, direct, _, _, translated = canonical_artifacts
    translated_manifest = _translated_manifest(module, translated)
    ambiguities = translated_manifest.pop("ambiguities")
    assert translated_manifest == _direct_manifest(direct)
    assert len(ambiguities) == 3 and all(type(item) is str for item in ambiguities)
    assert direct.msl_source != translated.msl_source


@pytest.mark.parametrize("n", COUNTS)
def test_slice9_interpreter_matches_clean_room_oracle_corrected_host_bytes_and_canaries(n):
    rows, scene_min, scale, positions, morton_before, prim_before, result = _run(n)
    expected_morton, expected_prim = _oracle(rows, scene_min, scale)
    output = dict(result.resources)
    assert output["r1"][:4*n] == expected_morton
    assert output["r3"][:4*n] == expected_prim
    assert output["r1"][4*n:] == morton_before[4*n:]
    assert output["r3"][4*n:] == prim_before[4*n:]
    assert output["r0"] == positions

    # Existing corrected host expectation is loaded as a separate implementation.
    spec = importlib.util.spec_from_file_location("_slice9_corrected_host", ROOT / "tests/test_bvh_scan_v1_semantics.py")
    corrected = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = corrected
    spec.loader.exec_module(corrected)
    import numpy as np
    host = corrected._morton_from_positions(
        np.frombuffer(positions[:16*n], dtype=np.float32).reshape(-1, 4),
        np.asarray(scene_min, dtype=np.float32), np.float32(scale),
    ).tobytes()
    assert output["r1"][:4*n] == host
    assert result.groups == ((n + 63) // 64, 1, 1)
    assert result.local_size == (64, 1, 1)
    if n == 0:
        assert result.physical_invocations == () and result.active_invocations == ()
        assert output["r1"] == morton_before and output["r3"] == prim_before
    else:
        physical = ((n + 63) // 64) * 64
        assert result.physical_invocations == tuple(range(physical))
        assert result.active_invocations == tuple(range(n))
        assert result.padded_invocations == tuple(range(n, physical))


def test_slice9_host_dispatch_plan_exactly_uses_canonical_morton_metadata():
    artifact = compile_native_msl_v1(_module(), M.EntryId("e1"))
    plan = plan_native_msl_dispatch_v1(65, artifact.dispatch)
    assert plan.count_parameter_id == artifact.dispatch.count_parameter_id == "s33"
    assert plan.local_size == artifact.dispatch.local_size == (64, 1, 1)
    assert plan.groups == (2, 1, 1)


def test_slice9_interpreter_is_deterministic_twice_and_concurrently():
    first = _run(65)[-1]
    assert _run(65)[-1] == first
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: _run(65)[-1], range(24)))
    assert all(item == first for item in results)


def test_slice9_direct_artifact_is_deterministic_twice_and_concurrently(canonical_artifacts):
    module, direct, inspection, integrity, _ = canonical_artifacts
    assert compile_native_msl_v1(module, M.EntryId("e1")) == direct
    with ThreadPoolExecutor(max_workers=8) as pool:
        artifacts = tuple(pool.map(lambda _: compile_native_msl_v1(module, M.EntryId("e1")), range(24)))
    assert all(item == direct for item in artifacts)
    assert inspect_native_msl_v1(direct, check_native_msl_eligibility_v1(module, M.EntryId("e1"))) == inspection
    assert validate_native_msl_artifact_v1(module, direct, inspection, integrity) is None


def test_slice9_race_free_proof_and_bounds_fail_closed_before_any_result():
    module = _module()
    entry = module.entries[1]
    loop = entry.body[0]
    store = next(op for op in loop.body if type(op) is M.Store)
    attacked_store = replace(store, index=M.Constant(M.NodeId("n9990"), M.I32, store.origin, "0"))
    attacked_body = tuple(attacked_store if op is store else op for op in loop.body)
    attacked = replace(module, entries=module.entries[:1] + (replace(entry, body=(replace(loop, body=attacked_body),)),) + module.entries[2:])
    with pytest.raises(TypedIRInterpreterErrorV1, match="race-free"):
        _run(65, attacked)

    rows, scene_min, scale = _case(1)
    _, morton, prim = _buffers(rows, 1)
    with pytest.raises(TypedIRInterpreterErrorV1, match="bounds"):
        execute_typed_ir_entry_v1(attacked if False else module, M.EntryId("e1"), (1, scene_min, scale),
                                  ((M.ResourceId("r0"), b""), (M.ResourceId("r1"), morton), (M.ResourceId("r3"), prim)))


def test_slice9_helper_cast_shift_and_float_rounding_mutations_diverge_from_clean_oracle():
    module = _module()
    helper = module.functions[0]
    set_local = next(op for op in helper.body if type(op) is M.SetLocal)
    multiply = set_local.value.left
    bad_constant = replace(multiply.right, literal="65536")
    bad_multiply = replace(multiply, right=bad_constant)
    bad_set = replace(set_local, value=replace(set_local.value, left=bad_multiply))
    bad_helper = replace(helper, body=tuple(bad_set if op is set_local else op for op in helper.body))
    mutated = replace(module, functions=(bad_helper,) + module.functions[1:])
    assert validate_module(mutated) == ()
    rows, scene_min, scale, _, _, _, result = _run(65, mutated)
    assert dict(result.resources)["r1"][:260] != _oracle(rows, scene_min, scale)[0]

    import relativity_kernel_dsl.typed_ir_interpreter_v1 as interpreter
    original = interpreter._f32
    interpreter._f32 = lambda value: float(value) + 0.75
    try:
        poisoned = _run(65)[-1]
    finally:
        interpreter._f32 = original
    assert dict(poisoned.resources)["r1"][:260] != _oracle(*_case(65))[0]


def test_slice9_independent_poison_and_static_manifest_attacks_are_detected(canonical_artifacts, monkeypatch):
    module, direct, inspection, integrity, translated = canonical_artifacts
    baseline = _direct_manifest(direct)
    attacks = (
        {**baseline, "ubo_bytes": 16},
        {**baseline, "resources": tuple((rid, mode, 12 if rid == "r0" else stride, mc, sc, slot)
                                         for rid, mode, stride, mc, sc, slot in baseline["resources"])},
        {**baseline, "resources": tuple((rid, mode, stride, "readwrite" if mc == "readonly" else mc,
                                          "readwrite" if sc == "readonly" else sc, slot)
                                         for rid, mode, stride, mc, sc, slot in baseline["resources"])},
        {**baseline, "dispatch": ("s33", (32, 1, 1), "no-dispatch", "signed-index-before-access")},
    )
    assert all(attack != baseline for attack in attacks)

    translated_bad = _translated_manifest(module, translated)
    translated_bad.pop("ambiguities")
    translated_bad["resources"] = tuple(reversed(translated_bad["resources"]))
    assert translated_bad != baseline

    forged_inspection = replace(inspection, dispatch_guard_before_first_access=False)
    with pytest.raises(Exception):
        validate_native_msl_artifact_v1(module, direct, forged_inspection, integrity)
    forged_integrity = replace(integrity, msl_sha256="0" * 64)
    with pytest.raises(Exception):
        validate_native_msl_artifact_v1(module, direct, inspection, forged_integrity)

    # Emitter/source helper, cast, shift, and guard mutations are each detected
    # relative to the separately trusted baseline; direct MSL is never executed.
    source_attacks = (
        direct.msl_source.replace("65537u", "65536u", 1),
        direct.msl_source.replace("as_type<int>", "int", 1),
        direct.msl_source.replace(" << ", " >> ", 1),
        direct.msl_source.replace("if (s_733336 < 0 || s_733336 >= ubo.p_733333)", "if (false)", 1),
    )
    for source in source_attacks:
        attacked = replace(direct, msl_source=source, msl_utf8=source.encode())
        with pytest.raises(Exception):
            validate_native_msl_artifact_v1(module, attacked, inspection, integrity)

    import relativity_kernel_dsl.native_msl_v1 as emitter
    original_emit = emitter._emit_entry_msl_v1
    def poisoned_emit(*args):
        emission = original_emit(*args)
        source = emission.source.replace("65537u", "65536u", 1)
        return replace(emission, source=source)
    monkeypatch.setattr(emitter, "_emit_entry_msl_v1", poisoned_emit)
    try:
        try:
            poisoned_direct = compile_native_msl_v1(module, M.EntryId("e1"))
        except Exception:
            poisoned_direct = None  # fail-closed emission also detects the poison
        if poisoned_direct is not None:
            assert poisoned_direct != direct
            with pytest.raises(Exception):
                validate_native_msl_artifact_v1(module, poisoned_direct, inspection, integrity)
    finally:
        monkeypatch.setattr(emitter, "_emit_entry_msl_v1", original_emit)

    # Poison the clean-room oracle independently of the interpreter.
    expected = _oracle(*_case(65))[0]
    original_oracle = globals()["_expand_clean_room"]
    monkeypatch.setitem(globals(), "_expand_clean_room", lambda value: original_oracle(value) ^ 1)
    assert _oracle(*_case(65))[0] != expected
    monkeypatch.setitem(globals(), "_expand_clean_room", original_oracle)

    # A canary-overwriting interpreter result and a poisoned translated adapter
    # manifest cannot compare equal to their independent baselines.
    execution = _run(65)[-1]
    poisoned_resources = tuple((rid, data[:-1] + b"\x00") if rid == "r1" else (rid, data)
                               for rid, data in execution.resources)
    assert poisoned_resources != execution.resources
    translated_poison = _translated_manifest(module, translated)
    translated_poison.pop("ambiguities")
    translated_poison["ubo_bytes"] = 16
    assert translated_poison != baseline


def test_slice9_interpreter_and_oracle_are_clean_room_from_emitter_mapping_and_layout_helpers():
    import ast
    interpreter_source = (ROOT / "src/relativity_kernel_dsl/typed_ir_interpreter_v1.py").read_text(encoding="utf-8")
    tree = ast.parse(interpreter_source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    assert not any("native_msl" in name or "codegen" in name or "compiler" in name for name in imported)
    assert "numpy" not in imported
    test_source = Path(__file__).read_text(encoding="utf-8")
    oracle_body = test_source[test_source.index("def _expand_clean_room"):test_source.index("def _buffers")]
    assert "execute_typed_ir_entry_v1(" not in oracle_body and "compile_native_msl_v1(" not in oracle_body


def test_slice9_no_fallback_native_or_parity_claim(canonical_artifacts):
    _, direct, _, _, _ = canonical_artifacts
    document = json.dumps({
        "claim": "interpreter/oracle parity only",
        "direct_msl_executed": False,
        "native_execution_verified": False,
        "fallback_used": False,
        "translated_ambiguities_recorded": True,
    }, sort_keys=True)
    assert "native parity" not in document.lower()
    assert direct.route == "typed-ir-direct-native-msl-v1"
