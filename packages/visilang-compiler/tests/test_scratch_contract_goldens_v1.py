"""Contract Slice 6: immutable reviewed Scratch-v1 candidate evidence.

Checked-in evidence is read-only. Tests rebuild observations only in temporary
locations and memory; they never generate, update, bless, or normalize goldens.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.scratch_contract_artifact_v1 import compile_scratch_contract_artifact_v1
from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    parse_scratch_contract_v1,
)
from relativity_kernel_dsl.scratch_contract_ir_v1 import (
    dump_scratch_module_v1,
    lower_scratch_module_v1,
)
from relativity_kernel_dsl.scratch_histogram_oracle_v1 import (
    radix_histogram_oracle_v1,
    trace_corrected_bvh_histograms_v1,
)


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/scratch-contract-v1"
SOURCE_ID = "scratch/canonical-v1.rfrk"
REQUIRED_RELATIVE_PATHS = (
    "canonical/scratch_v1.comp.glsl",
    "canonical/scratch_v1.metadata.json",
    "canonical/scratch_v1.private-ir.json",
    "canonical/scratch_v1.rfrk",
    "canonical/scratch_v1.spirv-dis.txt",
    "canonical/scratch_v1.spv",
    "canonical/scratch_v1.translated-only.msl",
    "manifest-v1.json",
    "semantic/bounded-real-bvh-v1.json",
    "semantic/histogram-vectors-v1.bin",
    "semantic/histogram-vectors-v1.json",
)
ARTIFACT_PATHS = tuple(path for path in REQUIRED_RELATIVE_PATHS if path != "manifest-v1.json")
MANIFEST_SHA256 = "dc76bdc9568ca97871fd66c1d777f4315279fa2fe9ec9b91bc397828913df516"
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
)
CLAIMS = {
    "cooperative": False,
    "barrier": False,
    "atomic": False,
    "native": False,
    "runtime": False,
    "performance": False,
    "simplification": False,
    "pipeline_migration": False,
    "public": False,
    "authentication": False,
    "provenance": False,
}
TRUST = {
    "reviewed_canonical_evidence": True,
    "closed_ordered_artifact_set": True,
    "tool_bound_translation_artifacts": True,
    "tool_independent_histogram_semantics": True,
    "test_time_regeneration": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
    "external_review_required": True,
}
MSL = {
    "translation_only": True,
    "compiled": False,
    "executed": False,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n").encode("ascii")


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("duplicate or non-string JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant forbidden: {value}")


def _exact_json_node(value: object) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if value != value or value in (float("inf"), float("-inf")):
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
        raise TypeError("reviewed artifact bytes must be exact immutable bytes")
    try:
        value = json.loads(
            data.decode("ascii"),
            object_pairs_hook=_no_duplicate_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if canonical and _canonical_json(value) != data:
        raise ValueError("JSON evidence is not exact canonical bytes")
    return value


def _read_reviewed_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS})


def _validate_reviewed_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    if tuple(bundle.keys()) != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes for key, value in bundle.items()):
        raise TypeError("reviewed evidence paths and bytes require exact immutable types")

    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if manifest.get("schema") != "relativity.scratch-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest.get("status") != "PASS_HEADLESS_CONTRACT-candidate":
        raise ValueError("only candidate status is admissible before independent review")
    if manifest.get("review_state") != "READY_FOR_INDEPENDENT_REVIEW":
        raise ValueError("independent review stop must remain explicit")
    if manifest.get("trust") != TRUST or manifest.get("claims") != CLAIMS or manifest.get("msl") != MSL:
        raise ValueError("manifest trust, nonclaim, or translation-only contract mismatch")

    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list:
        raise TypeError("manifest artifacts must be an exact list")
    if [item.get("path") for item in artifacts if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if type(item["path"]) is not str or type(item["sha256"]) is not str or type(item["size"]) is not int or type(item["media_type"]) is not str:
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha256(bundle[path]):
            raise ValueError("artifact size/hash mismatch")

    protected = manifest.get("protected_sources")
    if type(protected) is not list:
        raise TypeError("protected sources must be an exact list")
    if [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected source set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"}:
            raise ValueError("protected source schema mismatch")
        if type(item["path"]) is not str or type(item["sha256"]) is not str:
            raise TypeError("protected identities require exact strings")
        if item["sha256"] != _sha256((ROOT / path).read_bytes()):
            raise ValueError("protected POC0/Reduce/Scan/Compact/SegmentedReduce/shared compiler identity mismatch")

    tools = manifest.get("tools")
    if type(tools) is not list or [item.get("name") for item in tools if type(item) is dict] != [
        "glslangValidator", "spirv-dis", "spirv-cross"
    ]:
        raise ValueError("tool identity set/order mismatch")
    for item in tools:
        if type(item) is not dict or set(item) != {"name", "version", "sha256"}:
            raise ValueError("tool identity schema mismatch")
        if any(type(item[key]) is not str or not item[key] for key in ("name", "version", "sha256")):
            raise TypeError("tool identities require exact nonempty strings")

    if _sha256(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")
    for path in ("semantic/bounded-real-bvh-v1.json", "semantic/histogram-vectors-v1.json"):
        _strict_json(bundle[path])
    _strict_json(bundle["canonical/scratch_v1.private-ir.json"], canonical=False)
    _strict_json(bundle["canonical/scratch_v1.metadata.json"], canonical=False)


def _histogram_observations() -> tuple[bytes, bytes]:
    vectors = (
        ("empty", ()),
        ("ordinary", (0, 1, 1, 0xFF, 0x12345678, 0xFFFFFFFF)),
        ("bounded-256", tuple(((index * 0x9E3779B1) ^ (index << 24) ^ 0xA5A5A5A5) & 0xFFFFFFFF for index in range(256))),
    )
    binary = b""
    documents: list[dict[str, object]] = []
    for name, keys in vectors:
        passes = []
        for shift in (0, 8, 16, 24):
            result = radix_histogram_oracle_v1(keys, len(keys), shift)
            start = len(binary)
            binary += result.little_endian_bytes
            passes.append({
                "shift": shift,
                "binary_offset": start,
                "binary_length": len(result.little_endian_bytes),
                "histogram_sha256": _sha256(result.little_endian_bytes),
                "checked_sum": result.evidence.checked_sum,
            })
        documents.append({"name": name, "n": len(keys), "morton_u32": list(keys), "passes": passes})
    document = {
        "schema": "relativity.scratch-histogram-vectors/v1",
        "encoding": "256xu32-little-endian-per-pass",
        "recurrence": "serial-invocation-zero-clear-source-order-increment-copy",
        "shifts": [0, 8, 16, 24],
        "vectors": documents,
        "binary_sha256": _sha256(binary),
        "claims": CLAIMS,
    }
    return _canonical_json(document), binary


def _bvh_positions(n: int, phase: int) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (
            float(((index * 17 + phase) % 53) - 26) / 3.0,
            float(((index * 29 + phase * 3) % 71) - 35) / 5.0,
            float(((index * 43 + phase * 7) % 89) - 44) / 7.0,
        )
        for index in range(n)
    )


def _bvh_document() -> bytes:
    fixtures = []
    for name, n, phase in (("corrected-spheres-n8", 8, 5), ("corrected-spheres-n65", 65, 11)):
        positions = _bvh_positions(n, phase)
        radii = tuple(float((index * 7 + phase) % 13) / 20.0 for index in range(n))
        trace = trace_corrected_bvh_histograms_v1(positions, radii)
        fixtures.append({
            "name": name,
            "positions": [list(row) for row in positions],
            "radii": list(radii),
            "morton_u32": list(trace.morton_keys),
            "passes": [
                {
                    "shift": result.evidence.shift,
                    "histogram_sha256": _sha256(result.little_endian_bytes),
                    "histogram_le_hex": result.little_endian_bytes.hex(),
                    "checked_sum": result.evidence.checked_sum,
                }
                for result in trace.passes
            ],
        })
    return _canonical_json({
        "schema": "relativity.scratch-bounded-real-bvh-evidence/v1",
        "purpose": "bounded corrected-sphere Morton histogram evidence only",
        "bounds": {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "shifts": [0, 8, 16, 24]},
        "fixtures": fixtures,
        "trust": {"clean_room_morton_and_histogram_tracer": True, "reviewed_not_regenerated_by_tests": True},
        "claims": CLAIMS,
    })


def _artifact_observations(workdir: Path) -> dict[str, bytes]:
    module = lower_scratch_module_v1(parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID))
    artifact = compile_scratch_contract_artifact_v1(module, workdir)
    histogram_json, histogram_binary = _histogram_observations()
    return {
        "canonical/scratch_v1.comp.glsl": artifact.glsl_source.encode("utf-8"),
        "canonical/scratch_v1.metadata.json": artifact.metadata_json.encode("ascii"),
        "canonical/scratch_v1.private-ir.json": dump_scratch_module_v1(module).encode("ascii"),
        "canonical/scratch_v1.rfrk": CANONICAL_SCRATCH_SOURCE_V1.encode("ascii"),
        "canonical/scratch_v1.spirv-dis.txt": artifact.spirv_disassembly.encode("utf-8"),
        "canonical/scratch_v1.spv": artifact.spirv,
        "canonical/scratch_v1.translated-only.msl": artifact.msl_source.encode("utf-8"),
        "semantic/bounded-real-bvh-v1.json": _bvh_document(),
        "semantic/histogram-vectors-v1.bin": histogram_binary,
        "semantic/histogram-vectors-v1.json": histogram_json,
    }


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(
        path.relative_to(GOLDEN).as_posix()
        for path in sorted(GOLDEN.rglob("*"))
        if path.is_file()
    )
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_exact_hash_bound_typed_candidate_with_explicit_translation_only_nonclaims() -> None:
    bundle = _read_reviewed_bundle()
    _validate_reviewed_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "PASS_HEADLESS_CONTRACT-candidate"
    assert manifest["review_state"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert manifest["claims"] == CLAIMS
    assert manifest["trust"] == TRUST
    assert manifest["msl"] == MSL


def test_every_artifact_and_oracle_rebuilds_twice_without_golden_regeneration_or_change(tmp_path: Path) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    first = _artifact_observations(tmp_path / "first")
    second = _artifact_observations(tmp_path / "second")
    reviewed = _read_reviewed_bundle()
    assert tuple(first) == ARTIFACT_PATHS
    assert first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def _mutated_bundle(path: str, data: bytes) -> Mapping[str, bytes]:
    original = _read_reviewed_bundle()
    return MappingProxyType({key: (data if key == path else original[key]) for key in REQUIRED_RELATIVE_PATHS})


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_missing_added_reordered_and_hash_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    if attack == "missing":
        candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added":
        candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered":
        candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash":
        path = "semantic/histogram-vectors-v1.bin"
        candidate = _mutated_bundle(path, original[path] + b"\x00")
    else:
        candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "claim", "bool-for-int", "float-for-int", "duplicate", "nonfinite"))
def test_manifest_rejects_schema_trust_claim_duplicate_nonfinite_bool_and_exact_type_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema":
        manifest["schema"] = "relativity.scratch-reviewed-evidence-manifest/v2"
        data = _canonical_json(manifest)
    elif attack == "trust":
        manifest["trust"]["test_time_regeneration"] = True
        data = _canonical_json(manifest)
    elif attack == "claim":
        manifest["claims"]["native"] = True
        data = _canonical_json(manifest)
    elif attack == "bool-for-int":
        manifest["artifacts"][0]["size"] = True
        data = _canonical_json(manifest)
    elif attack == "float-for-int":
        manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
        data = _canonical_json(manifest)
    elif attack == "duplicate":
        data = original["manifest-v1.json"].replace(b'  "schema":', b'  "schema": "duplicate",\n  "schema":', 1)
    else:
        data = original["manifest-v1.json"].replace(b'  "status":', b'  "poison": NaN,\n  "status":', 1)
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(_mutated_bundle("manifest-v1.json", data))


def test_mutable_bundle_mutable_bytes_and_custom_nodes_are_rejected() -> None:
    original = _read_reviewed_bundle()
    with pytest.raises(TypeError, match="read-only mapping"):
        _validate_reviewed_bundle(dict(original))
    mutable = dict(original)
    mutable["semantic/histogram-vectors-v1.bin"] = bytearray(mutable["semantic/histogram-vectors-v1.bin"])
    with pytest.raises(TypeError, match="immutable types"):
        _validate_reviewed_bundle(MappingProxyType(mutable))

    class IntSubclass(int):
        pass

    with pytest.raises(TypeError, match="non-exact"):
        _exact_json_node({"poison": IntSubclass(1)})


def test_histogram_vector_json_and_bytes_cover_exact_semantics() -> None:
    bundle = _read_reviewed_bundle()
    document = _strict_json(bundle["semantic/histogram-vectors-v1.json"])
    binary = bundle["semantic/histogram-vectors-v1.bin"]
    assert document["binary_sha256"] == _sha256(binary)
    assert [item["name"] for item in document["vectors"]] == ["empty", "ordinary", "bounded-256"]
    assert [item["n"] for item in document["vectors"]] == [0, 6, 256]
    for vector in document["vectors"]:
        assert [item["shift"] for item in vector["passes"]] == [0, 8, 16, 24]
        for item in vector["passes"]:
            start = item["binary_offset"]
            stop = start + item["binary_length"]
            payload = binary[start:stop]
            assert len(payload) == 1024
            assert _sha256(payload) == item["histogram_sha256"]
            assert sum(struct.unpack("<256I", payload)) == vector["n"] == item["checked_sum"]


def test_bounded_real_bvh_evidence_is_exactly_scoped_and_explicitly_nonclaiming() -> None:
    bundle = _read_reviewed_bundle()
    document = _strict_json(bundle["semantic/bounded-real-bvh-v1.json"])
    assert document["bounds"] == {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "shifts": [0, 8, 16, 24]}
    assert [item["name"] for item in document["fixtures"]] == ["corrected-spheres-n8", "corrected-spheres-n65"]
    assert document["claims"] == CLAIMS
    for fixture in document["fixtures"]:
        assert len(fixture["positions"]) == len(fixture["radii"]) == len(fixture["morton_u32"])
        assert [item["shift"] for item in fixture["passes"]] == [0, 8, 16, 24]
        for item in fixture["passes"]:
            payload = bytes.fromhex(item["histogram_le_hex"])
            assert len(payload) == 1024
            assert _sha256(payload) == item["histogram_sha256"]
            assert sum(struct.unpack("<256I", payload)) == len(fixture["positions"]) == item["checked_sum"]
