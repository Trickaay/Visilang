"""ExecutionScope Contract Slice 8: immutable reviewed candidate evidence.

The checked-in bundle is read-only.  Tests rebuild every artifact and oracle twice
in temporary locations or memory and never generate, bless, normalize, or repair
reviewed evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    dump_execution_scope_module_v1,
    lower_execution_scope_module_v1,
)
from relativity_kernel_dsl.execution_scope_dispatch_plan_v1 import plan_dispatch_v1
from relativity_kernel_dsl.execution_scope_morton_shadow_v1 import (
    RecordingMortonCPUAdapterV1,
    compile_execution_scope_morton_shadow_v1,
    execute_execution_scope_morton_shadow_v1,
)
from relativity_kernel_dsl.execution_scope_radix_serial_v1 import (
    RecordingRadixSerialCPUAdapterV1,
    compile_execution_scope_radix_serial_v1,
    execute_execution_scope_radix_serial_v1,
)


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/execution-scope-contract-v1"
MORTON_ID = "execution-scope/morton-shadow-v1.rfrk"
RADIX_ID = "execution-scope/radix-serial-v1.rfrk"
REQUIRED_RELATIVE_PATHS = (
    "canonical/morton_v1.comp.glsl",
    "canonical/morton_v1.metadata.json",
    "canonical/morton_v1.private-ir.json",
    "canonical/morton_v1.rfrk",
    "canonical/morton_v1.spirv-dis.txt",
    "canonical/morton_v1.spv",
    "canonical/morton_v1.translated-only.msl",
    "canonical/radix_v1.comp.glsl",
    "canonical/radix_v1.metadata.json",
    "canonical/radix_v1.private-ir.json",
    "canonical/radix_v1.rfrk",
    "canonical/radix_v1.spirv-dis.txt",
    "canonical/radix_v1.spv",
    "canonical/radix_v1.translated-only.msl",
    "manifest-v1.json",
    "planner/dispatch-vectors-v1.json",
    "semantic/bounded-real-bvh-v1.json",
    "semantic/execution-vectors-v1.bin",
    "semantic/execution-vectors-v1.json",
    "semantic/scratch-bridge-v1.json",
)
ARTIFACT_PATHS = tuple(path for path in REQUIRED_RELATIVE_PATHS if path != "manifest-v1.json")
MANIFEST_SHA256 = "279280370039ff86d0d7de264985198208724d201350858e37b529c04e57a568"
PROTECTED_PATHS = (
    "src/relativity_kernel_dsl/__init__.py",
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/_ir_validation.py",
    "src/relativity_kernel_dsl/_ir_dump.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py",
    "tests/test_poc0_golden.py",
    "tests/test_reduce_core_gate_v1.py",
    "tests/test_scan_core_gate_v1.py",
    "tests/test_compact_core_gate_v1.py",
    "tests/test_segmented_reduce_goldens_v1.py",
    "tests/test_scratch_contract_goldens_v1.py",
)
CLAIMS = {
    "synchronization": False,
    "barrier": False,
    "atomic": False,
    "workgroup_syntax": False,
    "native": False,
    "runtime": False,
    "performance": False,
    "production_cutover": False,
    "public": False,
    "authentication": False,
    "provenance": False,
    "full_s4": False,
}
TRUST = {
    "reviewed_canonical_evidence": True,
    "closed_ordered_artifact_set": True,
    "tool_bound_translation_artifacts": True,
    "independent_semantic_vectors": True,
    "bounded_real_bvh_shadow": True,
    "scratch_bridge_representation_only": True,
    "test_time_regeneration": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
    "external_review_required": True,
}
MSL = {"translation_only": True, "compiled": False, "executed": False}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n").encode("ascii")


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("duplicate or non-string JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant forbidden: {value}")


def _exact_json_node(value: object) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number forbidden")
        return
    if type(value) is list:
        for item in value:
            _exact_json_node(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON keys must be exact strings")
            _exact_json_node(item)
        return
    raise TypeError("JSON evidence contains a non-exact custom or mutable node")


def _strict_json(data: bytes, *, canonical: bool = True) -> dict[str, object]:
    if type(data) is not bytes:
        raise TypeError("reviewed evidence must be exact immutable bytes")
    try:
        value = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if canonical and _canonical_json(value) != data:
        raise ValueError("JSON evidence is not canonical bytes")
    return value


def _module(source: str, source_id: str):
    return lower_execution_scope_module_v1(parse_execution_scope_contract_v1(source, source_id=source_id))


def _read_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS})


def _validate_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    if tuple(bundle.keys()) != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes for key, value in bundle.items()):
        raise TypeError("reviewed evidence paths and payloads require exact immutable types")
    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if manifest.get("schema") != "relativity.execution-scope-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest.get("status") != "CORRECTED_HEADLESS_CONTRACT-candidate":
        raise ValueError("only corrected candidate status is admissible before reverification")
    if manifest.get("review_state") != "READY_FOR_REVERIFICATION":
        raise ValueError("reverification stop must remain explicit")
    if manifest.get("claims") != CLAIMS or manifest.get("trust") != TRUST or manifest.get("msl") != MSL:
        raise ValueError("manifest trust/nonclaim/translation contract mismatch")
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list or [item.get("path") for item in artifacts if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if any(type(item[name]) is not kind for name, kind in (("path", str), ("sha256", str), ("size", int), ("media_type", str))):
            raise TypeError("manifest artifact fields require exact types")
        if item["sha256"] != _sha(bundle[path]) or item["size"] != len(bundle[path]):
            raise ValueError("manifest artifact hash/size mismatch")
    protected = manifest.get("protected_sources")
    if type(protected) is not list or [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected identity set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"}:
            raise ValueError("protected identity schema mismatch")
        if type(item["path"]) is not str or type(item["sha256"]) is not str:
            raise TypeError("protected identity fields require exact strings")
        if item["sha256"] != _sha((ROOT / path).read_bytes()):
            raise ValueError("protected POC0/Reduce/Scan/Compact/SegmentedReduce/Scratch/shared compiler identity mismatch")
    tools = manifest.get("tools")
    if type(tools) is not list or [item.get("name") for item in tools if type(item) is dict] != ["glslangValidator", "spirv-dis", "spirv-cross"]:
        raise ValueError("tool identity set/order mismatch")
    for item in tools:
        if type(item) is not dict or set(item) != {"name", "version", "sha256"}:
            raise ValueError("tool identity schema mismatch")
        if any(type(item[key]) is not str or not item[key] for key in ("name", "version", "sha256")):
            raise TypeError("tool identities require exact nonempty strings")
    if _sha(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")
    for path in ARTIFACT_PATHS:
        if path.endswith(".json"):
            _strict_json(bundle[path], canonical="metadata.json" not in path and "private-ir.json" not in path)


def _planner_document(morton_module, radix_module) -> bytes:
    vectors = []
    for count in (0, 1, 63, 64, 65, 127, 128, 255, 256, 0xFFFFFFFE, 0xFFFFFFFF):
        plan = plan_dispatch_v1(morton_module, count, (64, 1, 1))
        vectors.append({"count": count, "groups": list(plan.groups), "local_size": list(plan.local_size), "adapter_call_required": plan.adapter_call_required, "zero_policy": plan.zero_count_adapter_policy})
    radix = plan_dispatch_v1(radix_module, 1, (64, 1, 1))
    return _canonical_json({
        "schema": "relativity.execution-scope-dispatch-planner-vectors/v1",
        "ceil_div": "checked-count-div-64", "padded_lane_guard": "global_id.x >= logical_count",
        "morton": vectors,
        "radix": {"logical_count": 1, "groups": list(radix.groups), "local_size": list(radix.local_size), "data_count_bounds": [0, 256]},
        "claims": CLAIMS,
    })


def _morton_case(n: int, phase: int):
    rows = [
        (float(((i * 17 + phase) % 53) - 26) / 3.0, float(((i * 29 + phase * 3) % 71) - 35) / 5.0, float(((i * 43 + phase * 7) % 89) - 44) / 7.0, float((i * 7 + phase) % 13) / 20.0)
        for i in range(n)
    ]
    if n:
        low = tuple(min(row[a] - row[3] for row in rows) for a in range(3))
        high = tuple(max(row[a] + row[3] for row in rows) for a in range(3))
    else:
        low = high = (0.0, 0.0, 0.0)
    return rows, low, high


def _execute_morton(module, artifact, n: int, phase: int) -> tuple[int, ...]:
    rows, low, high = _morton_case(n, phase)
    keys, indices = [0xDEADBEEF] * n, [0xDEADBEEF] * n
    execute_execution_scope_morton_shadow_v1(module, artifact, n, (64, 1, 1), rows, low, high, keys, indices, RecordingMortonCPUAdapterV1())
    assert indices == list(range(n))
    return tuple(keys)


def _execute_radix(module, artifact, keys: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    n = len(keys)
    morton, incoming = list(keys), list(reversed(range(n)))
    execute_execution_scope_radix_serial_v1(module, artifact, n, (64, 1, 1), [0] * 256, morton, [0] * 256, [0] * n, [0] * n, incoming, RecordingRadixSerialCPUAdapterV1())
    return tuple(zip(morton, incoming))


def _semantic_observations(morton_module, morton_artifact, radix_module, radix_artifact) -> tuple[bytes, bytes]:
    binary = b""
    vectors = []
    for name, n, phase in (("empty", 0, 0), ("single", 1, 3), ("boundary-65", 65, 11), ("bounded-256", 256, 19)):
        keys = _execute_morton(morton_module, morton_artifact, n, phase)
        rows = _execute_radix(radix_module, radix_artifact, keys)
        payload = b"".join(struct.pack("<II", key, incoming) for key, incoming in rows)
        offset = len(binary)
        binary += payload
        vectors.append({"name": name, "n": n, "phase": phase, "binary_offset": offset, "binary_length": len(payload), "sha256": _sha(payload), "sorted_morton_u32": [row[0] for row in rows], "incoming_prim_index": [row[1] for row in rows]})
    return _canonical_json({"schema": "relativity.execution-scope-semantic-vectors/v1", "encoding": "sorted-(morton-u32,prim-index-u32)-little-endian", "vectors": vectors, "binary_sha256": _sha(binary), "claims": CLAIMS}), binary


def _bounded_bvh_document(morton_module, morton_artifact, radix_module, radix_artifact) -> bytes:
    fixtures = []
    for name, n, phase in (("corrected-spheres-n8", 8, 5), ("corrected-spheres-n65", 65, 11)):
        positions, low, high = _morton_case(n, phase)
        keys = _execute_morton(morton_module, morton_artifact, n, phase)
        sorted_rows = _execute_radix(radix_module, radix_artifact, keys)
        fixtures.append({"name": name, "positions_radius": [list(row) for row in positions], "scene_min": list(low), "scene_max": list(high), "morton_u32": list(keys), "sorted_morton_u32": [row[0] for row in sorted_rows], "sorted_incoming_prim_index": [row[1] for row in sorted_rows]})
    return _canonical_json({"schema": "relativity.execution-scope-bounded-real-bvh-shadow/v1", "purpose": "bounded corrected-sphere Morton-plus-stable-radix shadow evidence only", "bounds": {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "local_size": [64, 1, 1]}, "fixtures": fixtures, "claims": CLAIMS})


def _scratch_bridge_document() -> bytes:
    paths = (
        "src/relativity_kernel_dsl/execution_scope_scratch_bridge_v1.py",
        "tests/test_execution_scope_scratch_bridge_v1.py",
        "tests/golden/scratch-contract-v1/manifest-v1.json",
    )
    return _canonical_json({
        "schema": "relativity.execution-scope-scratch-bridge-reviewed-evidence/v1",
        "purpose": "scratch-v1-invocation-zero-representation-compatibility-only",
        "identities": [{"path": path, "sha256": _sha((ROOT / path).read_bytes())} for path in paths],
        "logical_count": 1, "local_size": [64, 1, 1], "groups": [1, 1, 1],
        "representation_compatibility_only": True, "principal_execution_scope_evidence": False,
        "claims": CLAIMS,
    })


def _artifact_observations(workdir: Path) -> dict[str, bytes]:
    morton_module = _module(CANONICAL_MORTON_SHADOW_SOURCE_V1, MORTON_ID)
    radix_module = _module(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1, RADIX_ID)
    morton = compile_execution_scope_morton_shadow_v1(morton_module, workdir / "morton")
    radix = compile_execution_scope_radix_serial_v1(radix_module, workdir / "radix")
    semantic_json, semantic_bytes = _semantic_observations(morton_module, morton, radix_module, radix)
    return {
        "canonical/morton_v1.comp.glsl": morton.glsl_source.encode("utf-8"),
        "canonical/morton_v1.metadata.json": morton.metadata_json.encode("ascii"),
        "canonical/morton_v1.private-ir.json": dump_execution_scope_module_v1(morton_module).encode("ascii"),
        "canonical/morton_v1.rfrk": CANONICAL_MORTON_SHADOW_SOURCE_V1.encode("ascii"),
        "canonical/morton_v1.spirv-dis.txt": morton.spirv_disassembly.encode("utf-8"),
        "canonical/morton_v1.spv": morton.spirv,
        "canonical/morton_v1.translated-only.msl": morton.msl_source.encode("utf-8"),
        "canonical/radix_v1.comp.glsl": radix.glsl_source.encode("utf-8"),
        "canonical/radix_v1.metadata.json": radix.metadata_json.encode("ascii"),
        "canonical/radix_v1.private-ir.json": dump_execution_scope_module_v1(radix_module).encode("ascii"),
        "canonical/radix_v1.rfrk": CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1.encode("ascii"),
        "canonical/radix_v1.spirv-dis.txt": radix.spirv_disassembly.encode("utf-8"),
        "canonical/radix_v1.spv": radix.spirv,
        "canonical/radix_v1.translated-only.msl": radix.msl_source.encode("utf-8"),
        "planner/dispatch-vectors-v1.json": _planner_document(morton_module, radix_module),
        "semantic/bounded-real-bvh-v1.json": _bounded_bvh_document(morton_module, morton, radix_module, radix),
        "semantic/execution-vectors-v1.bin": semantic_bytes,
        "semantic/execution-vectors-v1.json": semantic_json,
        "semantic/scratch-bridge-v1.json": _scratch_bridge_document(),
    }


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix() for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_exact_hash_bound_typed_candidate_with_all_required_nonclaims() -> None:
    bundle = _read_bundle()
    _validate_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "CORRECTED_HEADLESS_CONTRACT-candidate"
    assert manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert manifest["claims"] == CLAIMS and manifest["trust"] == TRUST and manifest["msl"] == MSL


def test_every_artifact_and_oracle_rebuilds_twice_without_regeneration_or_change(tmp_path: Path) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    first = _artifact_observations(tmp_path / "first")
    second = _artifact_observations(tmp_path / "second")
    reviewed = _read_bundle()
    assert tuple(first) == ARTIFACT_PATHS
    assert first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def _mutated(path: str, data: bytes, *, keys: tuple[str, ...] = REQUIRED_RELATIVE_PATHS) -> Mapping[str, bytes]:
    original = _read_bundle()
    return MappingProxyType({key: (data if key == path else original[key]) for key in keys})


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_bundle()
    if attack == "missing":
        candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added":
        candidate = MappingProxyType({**dict(original), "unexpected": b"x"})
    elif attack == "reordered":
        candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash":
        path = "semantic/execution-vectors-v1.bin"
        candidate = _mutated(path, original[path] + b"\x00")
    else:
        candidate = _mutated("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "claim", "bool-for-int", "float-for-int", "duplicate", "nonfinite"))
def test_manifest_rejects_schema_trust_claim_duplicate_nonfinite_bool_and_type_attacks(attack: str) -> None:
    original = _read_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".wrong"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "claim": manifest["claims"]["native"] = True
    elif attack == "bool-for-int": manifest["artifacts"][0]["size"] = True
    elif attack == "float-for-int": manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
    if attack == "duplicate":
        data = original["manifest-v1.json"].replace(b'  "schema":', b'  "schema": "duplicate",\n  "schema":', 1)
    elif attack == "nonfinite":
        data = original["manifest-v1.json"].replace(b'  "status":', b'  "poison": NaN,\n  "status":', 1)
    else:
        data = _canonical_json(manifest)
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated("manifest-v1.json", data))


def test_mutable_evidence_and_custom_exact_type_laundering_are_rejected() -> None:
    original = _read_bundle()
    with pytest.raises(TypeError, match="read-only mapping"):
        _validate_bundle(dict(original))
    mutable = dict(original)
    mutable["semantic/execution-vectors-v1.bin"] = bytearray(mutable["semantic/execution-vectors-v1.bin"])
    with pytest.raises(TypeError, match="immutable types"):
        _validate_bundle(MappingProxyType(mutable))
    class IntSubclass(int):
        pass
    with pytest.raises(TypeError, match="non-exact"):
        _exact_json_node({"poison": IntSubclass(1)})


def test_semantic_bytes_planner_bvh_and_scratch_bridge_are_exactly_bounded() -> None:
    bundle = _read_bundle()
    vectors = _strict_json(bundle["semantic/execution-vectors-v1.json"])
    binary = bundle["semantic/execution-vectors-v1.bin"]
    assert vectors["binary_sha256"] == _sha(binary)
    assert [item["n"] for item in vectors["vectors"]] == [0, 1, 65, 256]
    for item in vectors["vectors"]:
        payload = binary[item["binary_offset"]:item["binary_offset"] + item["binary_length"]]
        assert len(payload) == item["n"] * 8 and _sha(payload) == item["sha256"]
        rows = struct.iter_unpack("<II", payload)
        assert tuple(rows) == tuple(zip(item["sorted_morton_u32"], item["incoming_prim_index"]))
    planner = _strict_json(bundle["planner/dispatch-vectors-v1.json"])
    assert [item["count"] for item in planner["morton"]] == [0, 1, 63, 64, 65, 127, 128, 255, 256, 0xFFFFFFFE, 0xFFFFFFFF]
    bvh = _strict_json(bundle["semantic/bounded-real-bvh-v1.json"])
    assert bvh["bounds"] == {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "local_size": [64, 1, 1]}
    bridge = _strict_json(bundle["semantic/scratch-bridge-v1.json"])
    assert bridge["representation_compatibility_only"] is True and bridge["principal_execution_scope_evidence"] is False
    assert vectors["claims"] == planner["claims"] == bvh["claims"] == bridge["claims"] == CLAIMS
