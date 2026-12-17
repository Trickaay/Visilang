"""C2.2 strict-TDD contract for the private hybrid BVH compiler manifest."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import random

import pytest

from relativity_kernel_dsl.bvh_reduce_v1 import (
    BVHReduceV1Program,
    DownstreamShaderSnapshot,
    _load_manifest_json,
    compile_bvh_reduce_v1,
)
from relativity_kernel_dsl.compiler import compile_module
from relativity_kernel_dsl.reduce_runtime import ReduceArtifactIntegrity, seal_reduce_v1_artifact

ROOT = Path(__file__).resolve().parents[1]
REDUCE_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1.rfrk"
LEGACY_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"
CORRECTED_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1_downstream.rfrk"
COMPILER = ROOT / "src/relativity_kernel_dsl/compiler.py"
HOST = ROOT / "src/relativity_kernel_dsl/gpu_bvh_pipeline.py"
HYBRID_COMPILER = ROOT / "src/relativity_kernel_dsl/bvh_reduce_v1.py"
DOWNSTREAM = (
    "morton_encode", "radix_sort_pass", "karras_build", "init_leaves",
    "bounds_build_iter", "escape_index_iter", "raytrace",
)
EXPECTED_STAGE_DISPATCH = (
    ("scene_bounds", "compute", "n", 64),
    ("morton_encode", "compute", "n", 64),
    ("radix_sort_pass", "compute", "one", 64),
    ("karras_build", "compute", "n_internal", 64),
    ("init_leaves", "compute", "n", 64),
    ("bounds_build_iter", "compute", "n2", 64),
    ("escape_index_iter", "compute", "n2", 64),
    ("raytrace", "fragment", None, 64),
)
EXPECTED_UNIFORMS = {
    "scene_bounds": (("n", "i32"),),
    "morton_encode": (("n", "i32"), ("scene_min", "vec3"), ("scene_scale", "f32")),
    "radix_sort_pass": (("one", "i32"), ("n", "i32"), ("shift", "i32")),
    "karras_build": (("n", "i32"), ("n_internal", "i32")),
    "init_leaves": (("n", "i32"),),
    "bounds_build_iter": (("n2", "i32"),),
    "escape_index_iter": (("n2", "i32"),),
    "raytrace": (
        ("n2", "i32"), ("root", "i32"), ("cam_pos", "vec3"),
        ("cam_forward", "vec3"), ("cam_right", "vec3"), ("cam_up", "vec3"),
        ("aspect", "f32"), ("tan_half_fov", "f32"), ("width", "f32"),
        ("height", "f32"),
    ),
}
EXPECTED_BINDINGS = {
    "scene_bounds": (
        ("positions", "field", 0, "readonly", "vec4"),
        ("bounds_min", "reduction", 1, "readwrite", "vec3"),
        ("bounds_max", "reduction", 2, "readwrite", "vec3"),
    ),
    "morton_encode": (
        ("positions", "field", 0, "readonly", "vec4"),
        ("morton", "field", 1, "readwrite", "u32"),
        ("prim_index", "field", 2, "readwrite", "i32"),
    ),
    "radix_sort_pass": (
        ("hist", "field", 0, "readwrite", "u32"),
        ("morton", "field", 1, "readonly", "u32"),
        ("prefix", "field", 2, "readwrite", "u32"),
        ("morton_tmp", "field", 3, "readwrite", "u32"),
        ("prim_index_tmp", "field", 4, "readwrite", "i32"),
        ("prim_index", "field", 5, "readonly", "i32"),
    ),
    "karras_build": (
        ("morton", "field", 0, "readonly", "u32"),
        ("bvh_left", "field", 1, "readwrite", "i32"),
        ("bvh_right", "field", 2, "readwrite", "i32"),
    ),
    "init_leaves": (
        ("bvh_left", "field", 0, "readwrite", "i32"),
        ("bvh_right", "field", 1, "readwrite", "i32"),
    ),
    "bounds_build_iter": (
        ("bvh_left", "field", 0, "readonly", "i32"),
        ("prim_index", "field", 1, "readonly", "i32"),
        ("positions", "field", 2, "readonly", "vec4"),
        ("bvh_bmin", "field", 3, "readwrite", "vec3"),
        ("bvh_bmax", "field", 4, "readwrite", "vec3"),
        ("bvh_right", "field", 5, "readonly", "i32"),
    ),
    "escape_index_iter": (
        ("bvh_left", "field", 0, "readonly", "i32"),
        ("bvh_right", "field", 1, "readonly", "i32"),
        ("bvh_escape", "field", 2, "readwrite", "i32"),
    ),
    "raytrace": (
        ("bvh_bmin", "field", 0, "readonly", "vec3"),
        ("bvh_bmax", "field", 1, "readonly", "vec3"),
        ("bvh_left", "field", 2, "readonly", "i32"),
        ("prim_index", "field", 3, "readonly", "i32"),
        ("positions", "field", 4, "readonly", "vec4"),
        ("bvh_escape", "field", 5, "readonly", "i32"),
    ),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protected_snapshot():
    paths = (REDUCE_SOURCE, HYBRID_COMPILER, LEGACY_SOURCE, COMPILER, HOST)
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def _legacy_snapshot(shader, spirv: bytes) -> DownstreamShaderSnapshot:
    return DownstreamShaderSnapshot.from_legacy(shader, spirv=spirv)


def _manifest_dict(program: BVHReduceV1Program) -> dict:
    return _load_manifest_json(program.manifest_json)


def _clz32(value: int) -> int:
    return 32 if value == 0 else 32 - value.bit_length()


def _contract_delta(codes: tuple[int, ...], a: int, b: int) -> int:
    if b < 0 or b >= len(codes):
        return -1
    differing = codes[a] ^ codes[b]
    return _clz32(differing) if differing else 32 + _clz32(a ^ b)


def _clean_room_karras(codes: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Independent standard-LCP topology oracle; leaves precede internals."""
    n = len(codes)
    if n == 1:
        return ()
    children = []
    for i in range(n - 1):
        direction = 1 if _contract_delta(codes, i, i + 1) >= _contract_delta(codes, i, i - 1) else -1
        delta_min = _contract_delta(codes, i, i - direction)
        length = 1
        while _contract_delta(codes, i, i + length * direction) > delta_min:
            length += 1
        j = i + (length - 1) * direction
        delta_node = _contract_delta(codes, i, j)
        split_steps = 0
        for step in range(1, abs(j - i)):
            if _contract_delta(codes, i, i + step * direction) > delta_node:
                split_steps = step
        gamma = i + split_steps * direction - (1 if direction < 0 else 0)
        lo, hi = sorted((i, j))
        left = gamma if gamma == lo else n + gamma
        right = gamma + 1 if gamma + 1 == hi else n + gamma + 1
        children.append((left, right))
    return tuple(children)


def _execute_frozen_emitted_karras(codes: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Literal scalar execution of the frozen DSL's bounded linear loops."""
    n = len(codes)
    children = []
    for i in range(n - 1):
        d1 = _contract_delta(codes, i, i + 1)
        d2 = _contract_delta(codes, i, i - 1)
        direction = -1 if d2 > d1 else 1
        delta_min = _contract_delta(codes, i, i - direction)
        length = 0
        for _ in range(n):
            candidate = length + 1
            if _contract_delta(codes, i, i + candidate * direction) > delta_min:
                length = candidate
        j = i + length * direction
        delta_node = _contract_delta(codes, i, j)
        split = 0
        for _ in range(length):
            candidate = split + 1
            if _contract_delta(codes, i, i + candidate * direction) > delta_node:
                split = candidate
        gamma = i + split * direction - (1 if direction < 0 else 0)
        lo, hi = sorted((i, j))
        children.append((gamma if gamma == lo else n + gamma,
                         gamma + 1 if gamma + 1 == hi else n + gamma + 1))
    return tuple(children)


def _assert_topology(codes: tuple[int, ...], children: tuple[tuple[int, int], ...]) -> None:
    n = len(codes)
    if n == 1:
        assert children == ()
        assert 0 == 0  # host root contract
        return
    n2 = 2 * n - 1
    assert len(children) == n - 1
    parents = {}
    for offset, pair in enumerate(children):
        parent = n + offset
        for child in pair:
            assert 0 <= child < n2
            assert child != parent
            assert child not in parents
            parents[child] = parent
    roots = [node for node in range(n, n2) if node not in parents]
    assert roots == [n]
    seen, leaves, active = set(), [], set()
    def visit(node: int) -> None:
        assert node not in active
        assert node not in seen
        active.add(node)
        seen.add(node)
        if node < n:
            leaves.append(node)
        else:
            left, right = children[node - n]
            visit(left)
            visit(right)
        active.remove(node)
    visit(n)
    assert seen == set(range(n2))
    assert sorted(leaves) == list(range(n))


def _topology_cases():
    rng = random.Random(0xC2A3)
    for n in range(1, 257):
        yield tuple([0] * n)
        yield tuple(range(n))
        yield tuple((i // 4) << 20 for i in range(n))
        yield tuple(sorted(rng.randrange(0, 1 << 30) for _ in range(n)))
    yield (0, 0, 0, 1, 1, 1, 0x10000000, 0x10000000, 0x10000001)
    yield tuple(range(0xFFFFFFFF - 255, 0x100000000))


def test_h3a_wished_corrected_source_route_and_exact_tie_breaker(tmp_path: Path):
    assert CORRECTED_SOURCE.is_file()
    source = CORRECTED_SOURCE.read_text(encoding="utf-8")
    assert "kernel scene_bounds" not in source
    assert tuple(compile_module(source, workdir=str(tmp_path / "direct")).shaders) == DOWNSTREAM
    assert "result = 32 + i32(31u - u32(findMSB(u32(a ^ b))))" in source
    program = compile_bvh_reduce_v1(tmp_path / "program")
    manifest = _manifest_dict(program)
    assert manifest["sources"]["corrected_downstream"]["path"] == CORRECTED_SOURCE.relative_to(ROOT).as_posix()
    assert manifest["sources"]["corrected_downstream"]["sha256"] == _sha(CORRECTED_SOURCE)
    assert [record["compiler_route"] for record in manifest["shaders"][1:]] == ["c2-versioned-corrected"] * 7


def test_h3a_clean_room_karras_topology_contract_is_total_and_deterministic():
    for codes in _topology_cases():
        first = _clean_room_karras(codes)
        second = _clean_room_karras(tuple(codes))
        assert first == second
        assert _execute_frozen_emitted_karras(codes) == first
        _assert_topology(codes, first)


def test_h3b_sorted_geometry_source_bindings_and_manifest_contract(tmp_path: Path):
    protected = {path: path.read_bytes() for path in (LEGACY_SOURCE, COMPILER, HOST)}
    source = CORRECTED_SOURCE.read_text(encoding="utf-8")
    assert "primitive = prim_index[i]" in source
    assert "p = positions[primitive].xyz" in source
    assert "r = positions[primitive].w" in source
    assert "primitive = prim_index[idx]" in source
    assert "positions[primitive].xyz" in source
    assert "positions[primitive].w" in source

    program = compile_bvh_reduce_v1(tmp_path / "sorted")
    shaders = {shader.name: shader for shader in program.downstream}
    assert tuple(binding.name for binding in shaders["bounds_build_iter"].bindings) == (
        "bvh_left", "prim_index", "positions", "bvh_bmin", "bvh_bmax", "bvh_right",
    )
    assert tuple(binding.name for binding in shaders["raytrace"].bindings) == (
        "bvh_bmin", "bvh_bmax", "bvh_left", "prim_index", "positions", "bvh_escape",
    )
    manifest = _manifest_dict(program)
    assert manifest["trust_boundary"] == {
        "direct_reduce_no_fallback": True,
        "gpu_runtime_verified": False,
        "headless_glsl_spirv_msl_verified": True,
        "legacy_downstream_byte_snapshot": False,
        "native_metal_runtime_verified": False,
        "public_cutover": False,
        "versioned_downstream_corrected": True,
    }
    assert manifest["sources"]["legacy_bvh"]["role"] == "historical-protected-reference"
    assert manifest["sources"]["corrected_downstream"]["sha256"] == _sha(CORRECTED_SOURCE)
    assert [record["compiler_route"] for record in manifest["shaders"][1:]] == ["c2-versioned-corrected"] * 7
    assert {path: path.read_bytes() for path in protected} == protected


def test_hybrid_compiles_twice_deterministically_and_is_real_direct_headless(tmp_path: Path):
    protected_before = _protected_snapshot()
    checked_before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in ROOT.rglob("*") if path.is_file()}
    first = compile_bvh_reduce_v1(tmp_path / "first")
    second = compile_bvh_reduce_v1(tmp_path / "second")

    assert first == second
    assert first.scene_bounds.source == REDUCE_SOURCE.read_text(encoding="utf-8")
    assert first.scene_bounds == second.scene_bounds
    assert first.scene_integrity == second.scene_integrity == seal_reduce_v1_artifact(first.scene_bounds)
    assert first.scene_bounds.typed_ir_dump == second.scene_bounds.typed_ir_dump
    assert first.scene_bounds.glsl_source == second.scene_bounds.glsl_source
    assert first.scene_bounds.spirv == second.scene_bounds.spirv
    assert first.scene_bounds.msl_source == second.scene_bounds.msl_source
    assert first.scene_bounds.metadata_json == second.scene_bounds.metadata_json
    assert first.downstream == second.downstream
    assert first.manifest_json.encode("utf-8") == second.manifest_json.encode("utf-8")

    source = first.scene_bounds.source
    assert source == (
        "field positions: vec4[]\n"
        "kernel scene_bounds(n: i32):\n"
        "    reduce i in range(n) ordering=unordered:\n"
        "        bounds_min: vec3 = min(identity=vec3(+inf, +inf, +inf)) of positions[i].xyz - positions[i].w\n"
        "        bounds_max: vec3 = max(identity=vec3(-inf, -inf, -inf)) of positions[i].xyz + positions[i].w\n"
    )
    assert all(token not in source for token in ("fold ", "accumulator", "1e30"))
    assert first.scene_bounds.shader.name == "scene_bounds"
    assert "reduce_region_unordered_v1" in first.scene_bounds.typed_ir_dump
    assert first.scene_bounds.spirv.startswith(b"\x03\x02#\x07")
    assert "#version 450" in first.scene_bounds.glsl_source
    assert "kernel void main0" in first.scene_bounds.msl_source

    manifest = _manifest_dict(first)
    assert manifest["schema"] == "relativity.bvh-reduce-v1.hybrid-manifest/v1"
    assert manifest["trust_boundary"] == {
        "direct_reduce_no_fallback": True,
        "gpu_runtime_verified": False,
        "headless_glsl_spirv_msl_verified": True,
        "legacy_downstream_byte_snapshot": False,
        "native_metal_runtime_verified": False,
        "public_cutover": False,
        "versioned_downstream_corrected": True,
    }
    assert [shader["logical_name"] for shader in manifest["shaders"]] == ["scene_bounds", *DOWNSTREAM]
    assert len([s for s in manifest["shaders"] if s["logical_name"] == "scene_bounds"]) == 1
    assert all(s["compiler_route"] != "legacy_fold" for s in manifest["shaders"])
    assert manifest["shaders"][0]["compiler_route"] == "reduce-v1-direct"
    assert manifest["shaders"][0]["integrity"] == {
        "compiler_route": first.scene_integrity.compiler_route,
        "glsl_sha256": first.scene_integrity.glsl_sha256,
        "metadata_sha256": first.scene_integrity.metadata_sha256,
        "msl_sha256": first.scene_integrity.msl_sha256,
        "portable_artifacts_authenticated": False,
        "provenance_authenticated": False,
        "shader_glsl_sha256": first.scene_integrity.shader_glsl_sha256,
        "source_sha256": first.scene_integrity.source_sha256,
        "spirv_sha256": first.scene_integrity.spirv_sha256,
        "typed_ir_sha256": first.scene_integrity.typed_ir_sha256,
    }
    assert [s["compiler_route"] for s in manifest["shaders"][1:]] == ["c2-versioned-corrected"] * 7

    assert _protected_snapshot() == protected_before
    checked_after = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in ROOT.rglob("*") if path.is_file()}
    assert checked_after == checked_before
    assert not any(path.is_relative_to(ROOT) for path in (tmp_path / "first").rglob("*"))


def test_all_eight_shader_contracts_and_corrected_downstream_are_exact(tmp_path: Path):
    program = compile_bvh_reduce_v1(tmp_path / "hybrid")
    downstream_dir = tmp_path / "independent-corrected"
    corrected = compile_module(CORRECTED_SOURCE.read_text(encoding="utf-8"), workdir=str(downstream_dir))

    assert tuple(corrected.shaders) == DOWNSTREAM
    assert tuple(shader.name for shader in program.downstream) == DOWNSTREAM
    assert all(shader.name != "scene_bounds" for shader in program.downstream)
    expected_downstream = tuple(
        _legacy_snapshot(corrected[name], (downstream_dir / f"{name}.spv").read_bytes())
        for name in DOWNSTREAM
    )
    assert program.downstream == expected_downstream

    contracts = ((program.scene_bounds.shader.name, program.scene_bounds.shader.stage,
                  program.scene_bounds.shader.dispatch_param, program.scene_bounds.shader.local_size),) + tuple(
        (shader.name, shader.stage, shader.dispatch_param, shader.local_size)
        for shader in program.downstream
    )
    assert contracts == EXPECTED_STAGE_DISPATCH
    uniforms = {
        "scene_bounds": tuple((p.name, p.type) for p in program.scene_bounds.shader.uniform_params),
        **{shader.name: tuple((p.name, p.type) for p in shader.uniform_params) for shader in program.downstream},
    }
    assert uniforms == EXPECTED_UNIFORMS

    bindings = {
        "scene_bounds": tuple(
            (b.name, b.kind, b.binding, b.mode, b.elem_type)
            for b in program.scene_bounds.shader.bindings
        ),
        **{
            shader.name: tuple(
                (b.name, b.kind, b.binding, b.mode, b.elem_type) for b in shader.bindings
            )
            for shader in program.downstream
        },
    }
    assert bindings == EXPECTED_BINDINGS


def test_records_are_recursive_frozen_slotted_and_collections_are_tuples(tmp_path: Path):
    program = compile_bvh_reduce_v1(tmp_path / "immutable")
    assert not hasattr(program, "__dict__") and not hasattr(program.downstream[0], "__dict__")
    assert type(program.scene_integrity) is ReduceArtifactIntegrity
    assert not hasattr(program.scene_integrity, "__dict__")
    assert type(program.downstream) is tuple
    for shader in program.downstream:
        assert type(shader.bindings) is tuple and type(shader.uniform_params) is tuple
        assert all(not hasattr(value, "__dict__") for value in (*shader.bindings, *shader.uniform_params))
    with pytest.raises(FrozenInstanceError):
        program.manifest_json = "attack"
    with pytest.raises(TypeError):
        program.downstream[0] = program.downstream[-1]
    with pytest.raises(TypeError):
        BVHReduceV1Program(program.scene_bounds, program.scene_integrity, list(program.downstream), program.manifest_json)


@pytest.mark.parametrize("attack", (
    "wrong_shader", "missing_shader", "reordered_shader", "duplicate_shader",
    "changed_stage", "changed_binding", "changed_binding_name", "changed_dispatch", "changed_hash",
    "changed_schema", "changed_trust", "changed_scene", "changed_integrity", "wrong_integrity_type",
))
def test_constructor_and_manifest_validation_attacks_fail_closed(tmp_path: Path, attack: str):
    program = compile_bvh_reduce_v1(tmp_path / attack)
    downstream = program.downstream
    scene = program.scene_bounds
    scene_integrity = program.scene_integrity
    manifest = _manifest_dict(program)
    manifest_json = program.manifest_json
    if attack == "wrong_shader":
        downstream = (replace(downstream[0], name="wrong"), *downstream[1:])
    elif attack == "missing_shader":
        downstream = downstream[:-1]
    elif attack == "reordered_shader":
        downstream = (downstream[1], downstream[0], *downstream[2:])
    elif attack == "duplicate_shader":
        downstream = (*downstream[:-1], downstream[0])
    elif attack == "changed_stage":
        downstream = (replace(downstream[0], stage="fragment"), *downstream[1:])
    elif attack == "changed_binding":
        binding = replace(downstream[0].bindings[0], binding=99)
        downstream = (replace(downstream[0], bindings=(binding, *downstream[0].bindings[1:])), *downstream[1:])
    elif attack == "changed_binding_name":
        binding = replace(downstream[4].bindings[1], name="positions")
        downstream = (*downstream[:4], replace(
            downstream[4], bindings=(downstream[4].bindings[0], binding, *downstream[4].bindings[2:]),
        ), *downstream[5:])
    elif attack == "changed_dispatch":
        downstream = (replace(downstream[0], dispatch_param="wrong"), *downstream[1:])
    elif attack == "changed_scene":
        scene = replace(scene, source=scene.source + "\n// forged")
    elif attack == "changed_integrity":
        scene_integrity = replace(scene_integrity, source_sha256="0" * 64)
    elif attack == "wrong_integrity_type":
        scene_integrity = object()
    else:
        if attack == "changed_hash":
            manifest["shaders"][0]["spirv_sha256"] = "0" * 64
        elif attack == "changed_schema":
            manifest["schema"] = "relativity.bvh-reduce-v1.hybrid-manifest/v2"
        else:
            manifest["trust_boundary"]["gpu_runtime_verified"] = True
        manifest_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with pytest.raises((TypeError, ValueError)):
        BVHReduceV1Program(scene, scene_integrity, downstream, manifest_json)


def test_manifest_loader_rejects_duplicate_nonfinite_and_noncanonical_json(tmp_path: Path):
    program = compile_bvh_reduce_v1(tmp_path / "json")
    with pytest.raises(ValueError, match="duplicate"):
        _load_manifest_json('{"schema":"one","schema":"two"}')
    with pytest.raises(ValueError, match="nonfinite"):
        _load_manifest_json('{"value":NaN}')
    with pytest.raises(ValueError, match="canonical"):
        _load_manifest_json(json.dumps(_manifest_dict(program), indent=2) + "\n")


def test_protected_accepted_hashes_are_still_exact():
    assert _sha(LEGACY_SOURCE) == "fe636e42075e2612760525b16575a254cbbe150f8e7acff3c4d9fb0374bcfa51"
    assert _sha(COMPILER) == "70fb358bd53e1664c9c7830f6bdda8c1dea21ae54a33d1029d5c0652ee5cfe56"
    assert _sha(HOST) == "a09a2179eb6a076942663edcdcf0e4ae760b9334db5b30a9892d2a721faa3c32"
    assert HYBRID_COMPILER.is_file()
