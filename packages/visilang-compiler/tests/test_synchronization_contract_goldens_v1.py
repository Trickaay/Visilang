"""Synchronization Contract Slice 8: immutable reviewed candidate evidence.

The checked-in packet is input-only.  Rebuilds occur in temporary directories and
memory and must never generate, bless, normalize, or repair reviewed evidence.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.synchronization_abstract_machine_v1 import (
    WeakeningModeV1,
    generate_weakened_counterexample_v1,
    run_synchronization_abstract_machine_v1,
)
from relativity_kernel_dsl.synchronization_contract_artifact_v1 import (
    compile_synchronization_contract_artifact_v1,
)
from relativity_kernel_dsl.synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    parse_synchronization_contract_v1,
)
from relativity_kernel_dsl.synchronization_contract_ir_v1 import (
    dump_synchronization_module_v1,
    lower_synchronization_module_v1,
)
from relativity_kernel_dsl.synchronization_histogram_oracle_v1 import (
    histogram_oracle_v1,
    trace_cooperative_histogram_v1,
    trace_corrected_bvh_histograms_v1,
)
from relativity_kernel_dsl.synchronization_model_check_v1 import (
    ReducedProtocolConfigV1,
    calibrate_por_v1,
    canonical_reduced_configs_v1,
    explore_full_v1,
)
from relativity_kernel_dsl.synchronization_static_proof_v1 import (
    dump_synchronization_static_proof_v1,
)


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/synchronization-contract-v1"
SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"
REQUIRED_RELATIVE_PATHS = (
    "canonical/synchronization_v1.comp.glsl",
    "canonical/synchronization_v1.metadata.json",
    "canonical/synchronization_v1.private-ir.json",
    "canonical/synchronization_v1.rfrk",
    "canonical/synchronization_v1.spirv-dis.txt",
    "canonical/synchronization_v1.spv",
    "canonical/synchronization_v1.static-proof.json",
    "canonical/synchronization_v1.translated-only.msl",
    "manifest-v1.json",
    "proof/abstract-machine-v1.json",
    "proof/model-check-v1.json",
    "proof/weakened-counterexamples-v1.json",
    "semantic/corrected-real-bvh-v1.json",
    "semantic/histogram-vectors-v1.bin",
    "semantic/histogram-vectors-v1.json",
    "semantic/scope-semantics-report-v1.json",
)
ARTIFACT_PATHS = tuple(path for path in REQUIRED_RELATIVE_PATHS if path != "manifest-v1.json")
MANIFEST_SHA256 = "8da0b4bef5535ecf63a12ccc0d01be2b7fd7b58da96e1225991e68b5b9f2ca1c"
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
    "tests/golden/segmented-reduce-contract-v1/manifest-v1.json",
    "tests/golden/scratch-contract-v1/manifest-v1.json",
    "tests/golden/execution-scope-contract-v1/manifest-v1.json",
)
CLAIMS = {
    "native_compilation": False,
    "native_execution": False,
    "runtime_hardware_cooperative_verification": False,
    "performance": False,
    "public_cutover": False,
    "authentication": False,
    "provenance": False,
    "full_size_exhaustive_checking": False,
    "full_s4": False,
}
TRUST = {
    "reviewed_canonical_evidence": True,
    "closed_ordered_artifact_set": True,
    "tool_bound_headless_artifacts": True,
    "tool_independent_oracle": True,
    "bounded_model_check_only": True,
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
    "cast_risk": "ordinary_uint_to_atomic_uint_pointer_cast_unresolved",
}
SCOPE = {
    "source_pointer_storage": "Workgroup",
    "decoded_memory_barrier_scope": "Device",
    "decoded_atomic_scope": "Device",
    "mapping": "Device-scope conservative mapping over Workgroup storage",
    "native_semantics_verified": False,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_value(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_json_value(item) for item in value]
    if type(value) is bytes:
        return {"encoding": "hex", "sha256": _sha256(value), "size": len(value), "value": value.hex()}
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError(f"unsupported evidence node: {type(value).__name__}")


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
        value = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicate_object, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if canonical and _canonical_json(value) != data:
        raise ValueError("JSON evidence is not exact canonical bytes")
    return value


def _module():
    return lower_synchronization_module_v1(parse_synchronization_contract_v1(
        CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=SOURCE_ID
    ))


def _keys() -> tuple[int, ...]:
    return tuple(((index * 0x9E3779B1) ^ (index << 17) ^ 0xA5A5A5A5) & 0xFFFFFFFF for index in range(256))


def _abstract_document() -> bytes:
    keys = _keys()
    runs = []
    for n, shift, seed in ((0, 0, None), (65, 8, 0x51CE8), (256, 24, 0xC001)):
        result = run_synchronization_abstract_machine_v1(keys, n, shift, seed=seed)
        event_bytes = _canonical_json(_json_value(result.events))
        runs.append({
            "n": n, "shift": shift, "seed": seed,
            "histogram_le_sha256": _sha256(struct.pack("<256I", *result.histogram)),
            "event_count": len(result.events), "events_sha256": _sha256(event_bytes),
            "epochs": _json_value(result.epochs),
            "external_write_indices": [item.index for item in result.final_state.external_writes],
            "claim": result.claim,
        })
    return _canonical_json({
        "schema": "relativity.synchronization-abstract-machine-evidence/v1",
        "runs": runs,
        "scope": "three deterministic abstract protocol runs; not hardware execution",
        "claims": CLAIMS,
    })


def _counterexample_document() -> bytes:
    return _canonical_json({
        "schema": "relativity.synchronization-weakened-counterexamples/v1",
        "counterexamples": [_json_value(generate_weakened_counterexample_v1(mode)) for mode in WeakeningModeV1],
        "admissible_as_valid_execution": False,
        "claims": CLAIMS,
    })


def _model_document() -> bytes:
    models = []
    for config in canonical_reduced_configs_v1():
        full = explore_full_v1(config)
        calibrated = calibrate_por_v1(config)
        models.append({"config": _json_value(config), "full": _json_value(full), "por_calibration": _json_value(calibrated)})
    weakened = []
    for mode in WeakeningModeV1:
        config = ReducedProtocolConfigV1(2, 2, 1, 2, (0, 0), mode, 200_000)
        weakened.append({"mode": mode.value, "full": _json_value(explore_full_v1(config))})
    return _canonical_json({
        "schema": "relativity.synchronization-bounded-model-check-evidence/v1",
        "canonical_reduced_models": models,
        "weakened_reduced_models": weakened,
        "bounds": {"lanes": [2, 3, 4], "stripes": [1, 2], "full_size_exhaustive": False},
        "claims": CLAIMS,
    })


def _histogram_observations() -> tuple[bytes, bytes]:
    vectors = (("empty", (), 0), ("ordinary", (0, 1, 1, 0xFF, 0x12345678, 0xFFFFFFFF), 6), ("bounded-256", _keys(), 256))
    binary = b""
    documents = []
    for name, morton, n in vectors:
        passes = []
        for shift in (0, 8, 16, 24):
            oracle = histogram_oracle_v1(morton, n, shift)
            cooperative = trace_cooperative_histogram_v1(morton, n, shift, schedule_count=4)
            start = len(binary)
            binary += oracle.little_endian_bytes
            passes.append({
                "shift": shift, "binary_offset": start, "binary_length": 1024,
                "histogram_sha256": _sha256(oracle.little_endian_bytes),
                "checked_sum": oracle.checked_sum,
                "cooperative_schedule_count": cooperative.schedule_count,
                "full_size_exhaustive": cooperative.full_size_exhaustive,
                "all_schedules_equal_oracle": cooperative.all_schedules_equal_oracle,
            })
        documents.append({"name": name, "n": n, "morton_u32": list(morton), "passes": passes})
    return _canonical_json({
        "schema": "relativity.synchronization-histogram-vectors/v1",
        "encoding": "256xu32-little-endian-per-pass", "shifts": [0, 8, 16, 24],
        "vectors": documents, "binary_sha256": _sha256(binary), "claims": CLAIMS,
    }), binary


def _positions(n: int, phase: int) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(((i * 17 + phase) % 53) - 26) / 3.0,
                  float(((i * 29 + phase * 3) % 71) - 35) / 5.0,
                  float(((i * 43 + phase * 7) % 89) - 44) / 7.0) for i in range(n))


def _bvh_document() -> bytes:
    fixtures = []
    for name, n, phase in (("corrected-spheres-n8", 8, 5), ("corrected-spheres-n65", 65, 11)):
        positions = _positions(n, phase)
        radii = tuple(float((i * 7 + phase) % 13) / 20.0 for i in range(n))
        trace = trace_corrected_bvh_histograms_v1(positions, radii, schedule_count=4)
        fixtures.append({
            "name": name, "positions": [list(row) for row in positions], "radii": list(radii),
            "morton_u32": list(trace.morton_keys),
            "passes": [{"shift": item.input.shift, "histogram_le_hex": item.oracle.little_endian_bytes.hex(),
                        "histogram_sha256": _sha256(item.oracle.little_endian_bytes),
                        "checked_sum": item.oracle.checked_sum,
                        "all_schedules_equal_oracle": item.all_schedules_equal_oracle} for item in trace.passes],
        })
    return _canonical_json({
        "schema": "relativity.synchronization-corrected-real-bvh-evidence/v1",
        "bounds": {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "shifts": [0, 8, 16, 24]},
        "fixtures": fixtures, "claims": CLAIMS,
    })


def _scope_report(artifact) -> bytes:
    proof = artifact.spirv_inspection
    msl = artifact.msl_inspection
    return _canonical_json({
        "schema": "relativity.synchronization-decoded-scope-semantics-report/v1",
        "local_size": list(proof.local_size), "phase_order": list(proof.phase_order),
        "memory_barriers": [list(item) for item in proof.memory_barriers],
        "control_barriers": [list(item) for item in proof.control_barriers],
        "atomic_adds": [list(item) for item in proof.atomic_adds],
        "pointer_storage_class": proof.scratch_storage_class,
        "device_scope_interpretation": "Device-scope conservative mapping over Workgroup storage; not evidence of Device storage",
        "msl": {"translation_only": True, "threadgroup_barriers": msl.threadgroup_barriers,
                "atomic_casts": msl.threadgroup_atomic_uint_pointer_casts,
                "cast_risk": msl.translation_cast_risk, "native_validity_established": False},
        "claims": CLAIMS,
    })


def _artifact_observations(workdir: Path) -> dict[str, bytes]:
    module = _module()
    artifact = compile_synchronization_contract_artifact_v1(module, workdir)
    histogram_json, histogram_binary = _histogram_observations()
    return {
        "canonical/synchronization_v1.comp.glsl": artifact.glsl_source.encode("utf-8"),
        "canonical/synchronization_v1.metadata.json": artifact.metadata_json.encode("ascii"),
        "canonical/synchronization_v1.private-ir.json": dump_synchronization_module_v1(module).encode("ascii"),
        "canonical/synchronization_v1.rfrk": CANONICAL_SYNCHRONIZATION_SOURCE_V1.encode("ascii"),
        "canonical/synchronization_v1.spirv-dis.txt": artifact.spirv_disassembly.encode("utf-8"),
        "canonical/synchronization_v1.spv": artifact.spirv,
        "canonical/synchronization_v1.static-proof.json": dump_synchronization_static_proof_v1(module).encode("ascii"),
        "canonical/synchronization_v1.translated-only.msl": artifact.msl_source.encode("utf-8"),
        "proof/abstract-machine-v1.json": _abstract_document(),
        "proof/model-check-v1.json": _model_document(),
        "proof/weakened-counterexamples-v1.json": _counterexample_document(),
        "semantic/corrected-real-bvh-v1.json": _bvh_document(),
        "semantic/histogram-vectors-v1.bin": histogram_binary,
        "semantic/histogram-vectors-v1.json": histogram_json,
        "semantic/scope-semantics-report-v1.json": _scope_report(artifact),
    }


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
    if manifest.get("schema") != "relativity.synchronization-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest.get("status") != "PASS_HEADLESS_COOPERATIVE_CONTRACT-candidate":
        raise ValueError("only candidate status is admissible before independent review")
    if manifest.get("review_state") != "READY_FOR_INDEPENDENT_REVIEW":
        raise ValueError("independent review stop must remain explicit")
    if manifest.get("trust") != TRUST or manifest.get("claims") != CLAIMS or manifest.get("msl") != MSL or manifest.get("scope") != SCOPE:
        raise ValueError("manifest trust, nonclaim, MSL-risk, or scope contract mismatch")
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list or [item.get("path") for item in artifacts if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if type(item["path"]) is not str or type(item["sha256"]) is not str or type(item["size"]) is not int or type(item["media_type"]) is not str:
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha256(bundle[path]):
            raise ValueError("artifact size/hash mismatch")
    protected = manifest.get("protected_sources")
    if type(protected) is not list or [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected identity set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"} or any(type(item[key]) is not str for key in item):
            raise TypeError("protected identity schema/type mismatch")
        if item["sha256"] != _sha256((ROOT / path).read_bytes()):
            raise ValueError("protected POC0/Reduce/Scan/Compact/SegmentedReduce/Scratch/ExecutionScope/shared identity mismatch")
    tools = manifest.get("tools")
    if type(tools) is not list or [item.get("name") for item in tools if type(item) is dict] != ["glslangValidator", "spirv-val", "spirv-dis", "spirv-cross"]:
        raise ValueError("tool identity set/order mismatch")
    for item in tools:
        if type(item) is not dict or set(item) != {"name", "version", "sha256"} or any(type(item[key]) is not str or not item[key] for key in item):
            raise TypeError("tool identities require exact nonempty strings")
    if _sha256(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")
    for path in ARTIFACT_PATHS:
        if path.endswith(".json"):
            _strict_json(bundle[path], canonical=not path.startswith("canonical/"))


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix() for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_exact_hash_bound_candidate_with_honest_scope_and_nonclaims() -> None:
    bundle = _read_reviewed_bundle()
    _validate_reviewed_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "PASS_HEADLESS_COOPERATIVE_CONTRACT-candidate"
    assert manifest["review_state"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert manifest["claims"] == CLAIMS and not any(manifest["claims"].values())
    assert manifest["trust"] == TRUST and manifest["msl"] == MSL and manifest["scope"] == SCOPE


def test_every_artifact_proof_oracle_and_checker_rebuilds_twice_without_regeneration_or_change(tmp_path: Path) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    first = _artifact_observations(tmp_path / "first")
    second = _artifact_observations(tmp_path / "second")
    reviewed = _read_reviewed_bundle()
    assert tuple(first) == ARTIFACT_PATHS and first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def _mutated_bundle(path: str, data: bytes) -> Mapping[str, bytes]:
    original = _read_reviewed_bundle()
    return MappingProxyType({key: (data if key == path else original[key]) for key in REQUIRED_RELATIVE_PATHS})


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    if attack == "missing": candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added": candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered": candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash": candidate = _mutated_bundle("semantic/histogram-vectors-v1.bin", original["semantic/histogram-vectors-v1.bin"] + b"\0")
    else: candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "native", "scope", "msl", "bool-for-int", "float-for-int", "duplicate", "nonfinite"))
def test_manifest_rejects_schema_trust_forged_claim_scope_type_duplicate_and_nonfinite_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "native": manifest["claims"]["native_execution"] = True
    elif attack == "scope": manifest["scope"]["decoded_atomic_scope"] = "Workgroup"
    elif attack == "msl": manifest["msl"]["compiled"] = True
    elif attack == "bool-for-int": manifest["artifacts"][0]["size"] = True
    elif attack == "float-for-int": manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
    if attack == "duplicate": data = original["manifest-v1.json"].replace(b'  "schema":', b'  "schema": "duplicate",\n  "schema":', 1)
    elif attack == "nonfinite": data = original["manifest-v1.json"].replace(b'  "status":', b'  "poison": NaN,\n  "status":', 1)
    else: data = _canonical_json(manifest)
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(_mutated_bundle("manifest-v1.json", data))


def test_mutable_bundle_bytes_and_custom_exact_type_laundering_are_rejected() -> None:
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


def test_histogram_bytes_bvh_bounds_model_bounds_and_decoded_scope_are_substantive_and_honest() -> None:
    bundle = _read_reviewed_bundle()
    vectors = _strict_json(bundle["semantic/histogram-vectors-v1.json"])
    binary = bundle["semantic/histogram-vectors-v1.bin"]
    assert vectors["binary_sha256"] == _sha256(binary)
    assert [item["n"] for item in vectors["vectors"]] == [0, 6, 256]
    for vector in vectors["vectors"]:
        for item in vector["passes"]:
            payload = binary[item["binary_offset"]:item["binary_offset"] + item["binary_length"]]
            assert len(payload) == 1024 and _sha256(payload) == item["histogram_sha256"]
            assert sum(struct.unpack("<256I", payload)) == vector["n"] == item["checked_sum"]
            assert item["all_schedules_equal_oracle"] is True and item["full_size_exhaustive"] is False
    bvh = _strict_json(bundle["semantic/corrected-real-bvh-v1.json"])
    assert bvh["bounds"] == {"fixtures": 2, "particle_counts": [8, 65], "max_particles": 65, "shifts": [0, 8, 16, 24]}
    model = _strict_json(bundle["proof/model-check-v1.json"])
    assert model["bounds"]["full_size_exhaustive"] is False and len(model["canonical_reduced_models"]) == 6
    scope = _strict_json(bundle["semantic/scope-semantics-report-v1.json"])
    assert scope["pointer_storage_class"] == "Workgroup"
    assert scope["memory_barriers"] == [["Device", "AcquireRelease|WorkgroupMemory"]] * 2
    assert scope["atomic_adds"] == [["Device", "Relaxed", "Workgroup", "u32", False]]
    assert scope["msl"]["cast_risk"] == "ordinary_uint_to_atomic_uint_pointer_cast_unresolved"
    assert scope["msl"]["native_validity_established"] is False
