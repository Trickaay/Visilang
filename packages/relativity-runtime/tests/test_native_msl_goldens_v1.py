"""NativeMSL Source Slice 10: immutable Windows candidate evidence.

The checked-in packet is validation input only. Rebuilds happen in memory/temp and
must never regenerate, bless, normalize, repair, or invoke external tools.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from relativity_kernel_dsl.native_msl_evidence_v1 import (
    MAC_PHASES_V1,
    REQUIRED_RELATIVE_PATHS_V1,
    NativeMSLEvidenceErrorV1,
    build_native_msl_observations_v1,
    canonical_json_bytes_v1,
    read_native_msl_bundle_v1,
    validate_mac_packet_v1,
    validate_native_msl_bundle_v1,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/native-msl-v1"
ARTIFACT_PATHS = tuple(p for p in REQUIRED_RELATIVE_PATHS_V1 if p != "manifest-v1.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict(data: bytes):
    return json.loads(data.decode("ascii"), object_pairs_hook=lambda pairs: _pairs(pairs),
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("duplicate/non-string key")
        result[key] = value
    return result


def mutate(bundle, path, data):
    return MappingProxyType({p: (data if p == path else bundle[p]) for p in REQUIRED_RELATIVE_PATHS_V1})


def test_slice10_reviewed_files_exist_as_exact_closed_ordered_set_before_rebuild():
    observed = tuple(sorted(p.relative_to(GOLDEN).as_posix() for p in GOLDEN.rglob("*") if p.is_file()))
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS_V1))


def test_slice10_manifest_is_deterministic_candidate_and_all_mandatory_claims_are_false():
    bundle = read_native_msl_bundle_v1(GOLDEN)
    validate_native_msl_bundle_v1(bundle, ROOT)
    manifest = strict(bundle["manifest-v1.json"])
    assert manifest["status"] == "READY_FOR_REVERIFICATION"
    assert manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert manifest["trust"]["validation_invokes_tools"] is False
    assert manifest["trust"]["test_time_regeneration"] is False
    assert manifest["trust"]["unkeyed_sha256_authentication"] is False
    assert manifest["trust"]["provenance_established"] is False
    assert manifest["claims"] and not any(manifest["claims"].values())
    required_false = {
        "apple_compile", "metallib_link", "sdl_pipeline_compatibility", "native_execution",
        "oracle_parity", "performance", "full_bvh", "full_nbody", "synchronization", "uma",
        "residency", "zero_copy", "authentication", "provenance", "production_cutover",
    }
    assert required_false <= set(manifest["claims"])


def test_slice10_rebuilds_direct_artifacts_inspection_and_interpreter_twice_without_touching_goldens(tmp_path):
    before = {p: (bundle, (GOLDEN / p).stat().st_mtime_ns) for p in REQUIRED_RELATIVE_PATHS_V1
              for bundle in [(GOLDEN / p).read_bytes()]}
    first = build_native_msl_observations_v1(ROOT, tmp_path / "first")
    second = build_native_msl_observations_v1(ROOT, tmp_path / "second")
    reviewed = read_native_msl_bundle_v1(GOLDEN)
    assert type(first) is MappingProxyType and type(second) is MappingProxyType
    assert tuple(first) == ARTIFACT_PATHS == tuple(second)
    assert dict(first) == dict(second)
    assert all(first[p] == reviewed[p] for p in ARTIFACT_PATHS)
    after = {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns) for p in REQUIRED_RELATIVE_PATHS_V1}
    assert after == before


@pytest.mark.parametrize("attack", ["missing", "added", "order", "bytes", "mutable", "mutable-bytes"])
def test_slice10_rejects_inventory_order_hash_and_mutability_attacks(attack):
    original = read_native_msl_bundle_v1(GOLDEN)
    if attack == "missing":
        candidate = MappingProxyType({p: original[p] for p in REQUIRED_RELATIVE_PATHS_V1[:-1]})
    elif attack == "added":
        candidate = MappingProxyType({**dict(original), "forged.json": b"{}\n"})
    elif attack == "order":
        candidate = MappingProxyType({p: original[p] for p in reversed(REQUIRED_RELATIVE_PATHS_V1)})
    elif attack == "bytes":
        candidate = mutate(original, ARTIFACT_PATHS[0], original[ARTIFACT_PATHS[0]] + b"x")
    elif attack == "mutable":
        candidate = dict(original)
    else:
        values = dict(original); values[ARTIFACT_PATHS[0]] = bytearray(values[ARTIFACT_PATHS[0]])
        candidate = MappingProxyType(values)
    with pytest.raises((NativeMSLEvidenceErrorV1, TypeError, ValueError)):
        validate_native_msl_bundle_v1(candidate, ROOT)


@pytest.mark.parametrize("attack", [
    "schema", "trust", "type", "claim", "status", "review", "artifact-order", "protected",
    "tool", "native", "fallback", "binding", "constness", "layout", "guard", "trace",
    "interpreter", "oracle", "ambiguity",
])
def test_slice10_rejects_schema_trust_type_forged_semantic_and_native_claim_attacks(attack):
    original = read_native_msl_bundle_v1(GOLDEN)
    manifest = strict(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "type": manifest["artifacts"][0]["size"] = True
    elif attack == "claim": manifest["claims"]["performance"] = True
    elif attack == "status": manifest["status"] = "PASS_HEADLESS_SOURCE_CONTRACT"
    elif attack == "review": manifest["review_state"] = "PASS"
    elif attack == "artifact-order": manifest["artifacts"].reverse()
    elif attack == "protected": manifest["protected_sources"][0]["sha256"] = "0" * 64
    elif attack == "tool": manifest["tools"][0]["available"] = True
    elif attack == "native": manifest["claims"]["native_execution"] = True
    else:
        paths = {
            "fallback": "routing/fallback-matrix-v1.json", "binding": "canonical/morton/abi-v1.json",
            "constness": "canonical/morton/direct-metadata-v1.json", "layout": "canonical/morton/abi-v1.json",
            "guard": "canonical/morton/inspection-v1.json", "trace": "canonical/morton/direct-metadata-v1.json",
            "interpreter": "canonical/morton/interpreter-vectors-v1.json", "oracle": "canonical/morton/oracle-vectors-v1.bin",
            "ambiguity": "canonical/morton/translated-semantic-manifest-v1.json",
        }
        path = paths[attack]
        return _assert_artifact_mutation_rejected(original, path)
    with pytest.raises((NativeMSLEvidenceErrorV1, TypeError, ValueError)):
        validate_native_msl_bundle_v1(mutate(original, "manifest-v1.json", canonical_json_bytes_v1(manifest)), ROOT)


def _assert_artifact_mutation_rejected(original, path):
    data = original[path]
    poisoned = (data[:-1] + b" \n") if data.endswith(b"\n") else data + b"\x00"
    with pytest.raises((NativeMSLEvidenceErrorV1, TypeError, ValueError)):
        validate_native_msl_bundle_v1(mutate(original, path, poisoned), ROOT)


def test_slice10_packet_covers_inventory_fixtures_exact_sources_routing_morton_and_protected_boundaries():
    bundle = read_native_msl_bundle_v1(GOLDEN)
    inventory = strict(bundle["eligibility/diagnostics-inventory-v1.json"])
    assert inventory["codes"] == ["NMSL001", "NMSL002"] + [f"NMSL{i}" for i in range(100, 111)] + ["NMSL200", "NMSL201", "NMSL202", "NMSL900"]
    assert inventory["capability_profiles"] == ["poc0", "legacy_fold"]
    for name in ("scalar", "vector", "evaluation", "helper", "serial-for"):
        prefix = f"fixtures/{name}/"
        assert prefix + "source.rfrk" in bundle
        assert prefix + "typed-ir-v1.json" in bundle
        assert prefix + "direct-v1.msl" in bundle
        assert prefix + "metadata-v1.json" in bundle
        assert prefix + "inspection-v1.json" in bundle
        assert prefix + "integrity-v1.json" in bundle
    direct = strict(bundle["canonical/morton/direct-metadata-v1.json"])
    inspection = strict(bundle["canonical/morton/inspection-v1.json"])
    abi = strict(bundle["canonical/morton/abi-v1.json"])
    translated = strict(bundle["canonical/morton/translated-semantic-manifest-v1.json"])
    assert direct["route"] == "typed-ir-direct-native-msl-v1"
    assert abi["uniform_total_size"] == 32
    assert inspection["dispatch_guard_before_first_access"] is True
    assert translated["ambiguities"] == [
        "SPIRV-Cross source buffer indices are not semantic identities",
        "translated storage buffers are physically bound through one mutable SDL category",
        "translated artifact does not independently expose physical UBO byte size",
    ]
    manifest = strict(bundle["manifest-v1.json"])
    protected = [item["path"] for item in manifest["protected_sources"]]
    for needle in ("typed_ir", "native_msl", "resource_model", "channel_v1", "synchronization"):
        assert any(needle in p for p in protected)


def test_slice10_tool_identities_are_exact_unavailable_windows_observations():
    tools = strict(read_native_msl_bundle_v1(GOLDEN)["tools/windows-tool-identities-v1.json"])
    assert [item["name"] for item in tools["tools"]] == ["glslangValidator", "SPIRV-Cross", "xcrun"]
    assert all(item == {"name": item["name"], "available": False, "path": None, "version": None,
                        "executable_sha256": None, "observation": "unavailable-on-windows-evidence-host"}
               for item in tools["tools"])


def test_slice10_mac_templates_are_immutable_not_run_and_cannot_promote_claims():
    bundle = read_native_msl_bundle_v1(GOLDEN)
    for phase in MAC_PHASES_V1:
        packet = strict(bundle[f"mac/templates/{phase}.json"])
        assert packet["phase"] == phase and packet["status"] == "NOT_RUN"
        assert packet["claim_satisfied"] is False
        assert validate_mac_packet_v1(MappingProxyType(packet)) is False


@pytest.mark.parametrize("phase", MAC_PHASES_V1)
@pytest.mark.parametrize("attack", ["environment", "tool", "input", "command", "stdout", "stderr", "status", "binding", "fresh", "readonly", "canary", "output", "interpreter", "cleanup"])
def test_slice10_mac_validator_requires_complete_exact_phase_evidence_and_not_run_stays_false(phase, attack):
    packet = strict(read_native_msl_bundle_v1(GOLDEN)[f"mac/templates/{phase}.json"])
    packet["status"] = "PASS"
    packet["claim_satisfied"] = True
    packet["evidence"][attack] = None
    with pytest.raises((NativeMSLEvidenceErrorV1, TypeError, ValueError)):
        validate_mac_packet_v1(MappingProxyType(packet))


def test_slice10_mac_validator_rejects_nonexact_placeholder_evidence():
    packet = strict(read_native_msl_bundle_v1(GOLDEN)["mac/templates/PASS_RUNTIME.json"])
    packet["status"] = "PASS"
    packet["claim_satisfied"] = True
    packet["route"] = "DIRECT"
    packet["evidence"] = {key: "forged" for key in packet["evidence"]}
    with pytest.raises((NativeMSLEvidenceErrorV1, TypeError, ValueError)):
        validate_mac_packet_v1(MappingProxyType(packet))


def test_slice10_validation_never_invokes_tools_or_regenerates(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("tool invocation")))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("tool invocation")))
    validate_native_msl_bundle_v1(read_native_msl_bundle_v1(GOLDEN), ROOT)
