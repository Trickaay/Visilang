"""LayoutIR HEADLESS Slice 12: closed immutable candidate packet."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil
from types import MappingProxyType

import pytest

from relativity_kernel_dsl.layout_evidence_v1 import (
    ARTIFACT_PATHS_V1,
    DYNAMIC_SOURCE_ADDITIONS_V1,
    FUTURE_GATES_V1,
    LAYOUT_VARIANTS_V1,
    REQUIRED_RELATIVE_PATHS_V1,
    LayoutArtifactTrustV1,
    LayoutEvidenceErrorV1,
    LayoutEvidenceTrustV1,
    LayoutProtectedSourceTrustV1,
    build_layout_evidence_manifest_v1,
    build_layout_evidence_observations_v1,
    canonical_json_bytes_v1,
    derive_layout_production_source_closure_v1,
    read_layout_evidence_bundle_v1,
    validate_future_layout_packet_v1,
    validate_layout_evidence_bundle_v1,
)
from relativity_kernel_dsl.layout_evidence_v1 import PROTECTED_PATHS_V1

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/layout-ir-v1"

REVIEWED_TRUST_V1 = LayoutEvidenceTrustV1(
    "32b3da29ea8870c515405c2ae03e06786136ec202e8a2b89d1984f06b861540f",
    (
        LayoutArtifactTrustV1("logical/vector-source.rfrk", "text/plain"),
        LayoutArtifactTrustV1("logical/typed-ir-v1.json", "application/json"),
        LayoutArtifactTrustV1("logical/layout-sidecars-v1.json", "application/json"),
        LayoutArtifactTrustV1("logical/resolved-extents-v1.json", "application/json"),
        LayoutArtifactTrustV1("physical/plans-v1.json", "application/json"),
        LayoutArtifactTrustV1("physical/pack-decode-v1.json", "application/json"),
        LayoutArtifactTrustV1("physical/morton-v1.json", "application/json"),
        LayoutArtifactTrustV1("execution/interpreter-v1.json", "application/json"),
        LayoutArtifactTrustV1("execution/resource-model-v1.json", "application/json"),
        LayoutArtifactTrustV1("execution/execution-graph-v1.json", "application/json"),
        LayoutArtifactTrustV1("transforms/atomic-evidence-v1.json", "application/json"),
        LayoutArtifactTrustV1("transforms/failure-matrix-v1.json", "application/json"),
        LayoutArtifactTrustV1("fmm/csr-v1.json", "application/json"),
        LayoutArtifactTrustV1("fmm/csr-arrays-v1.bin", "application/octet-stream"),
        LayoutArtifactTrustV1("fmm/upward-v1.json", "application/json"),
        LayoutArtifactTrustV1("diagnostics/inventory-v1.json", "application/json"),
        LayoutArtifactTrustV1("protected/identities-v1.json", "application/json"),
        LayoutArtifactTrustV1("future/native-schema-v1.json", "application/json"),
        LayoutArtifactTrustV1("future/performance-schema-v1.json", "application/json"),
        LayoutArtifactTrustV1("future/templates/PASS_NATIVE_LAYOUT_SOURCE_AND_ABI.json", "application/json"),
        LayoutArtifactTrustV1("future/templates/PASS_METAL_LAYOUT_COMPILE_LINK.json", "application/json"),
        LayoutArtifactTrustV1("future/templates/PASS_METAL_LAYOUT_RUNTIME_PARITY.json", "application/json"),
        LayoutArtifactTrustV1("future/templates/PASS_LAYOUT_PERFORMANCE_MATCHED_WORKLOAD.json", "application/json"),
        LayoutArtifactTrustV1("nonclaims-v1.json", "application/json"),
    ),
    (
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/__init__.py", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_builder.py", "58fe874f51b5dcfee5261d73b7a1b0a77dd8f4f8fa7cbd4e9714ee5bfa909c3a"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_codegen_glsl.py", "229d0d1ba2b8705e6ba0b946181173df419ab4ef906157e64b33101d32b9f31d"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_dump.py", "49c8816c8601f61ac7d07eb1a883d755e95f5921e23950b7fabc9c5b1b8268b8"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_lowering.py", "f6f3ab6095063244f813beea2bd16d8e0c64d7a66363b175d14a65a2112b8285"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_model.py", "4c297f923f89f49e77e5cc72d59408a1cd96c973355aab685867178ffa0eab85"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_poc0_adapter.py", "70848d378333083cbab5055af0355b5547c6ce28651e6ef9b5459d5113931cce"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/_ir_validation.py", "63575f0d290da800cef5c71c0684becbe63a366aedbb87eb3f67075fcd17d0b0"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/ast_nodes.py", "c4e6e9036e473eb778f767e90e15d1a64e9693a487b7e1581b0825970b0a286c"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/codegen_glsl.py", "f9b766801674bba8b68a9b5fde14848c7fa62cef7059aff0ebcb586a47404681"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/compact_frontend.py", "9facba8139d707af209777331f56c2f7627841e8e28504c05dc468aea55a706b"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/compact_lowering.py", "ef5687a4d3e5e0098ffacbe364c5c7144e3cb382b3ced5a2d4a3eedc2c5c9c4f"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/compact_runtime.py", "4d56246b706f3771d773cf4503f25fc3de1ef07582ee7895eeaf9b967e22d40b"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/compact_v1.py", "600ca0f6fdd67e7ad29d862d57497217e09d0a730ad92e319c31ede2c43a1078"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/execution_graph_capabilities_v1.py", "c3be9f56132000356c1570c7baf279785f0f303fbf437866480574b7beb85201"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/execution_graph_hazards_v1.py", "aa9e059af05fb6b21d66e4fa4181659fc05d49ee92666dceebf525d0461fff38"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/execution_graph_legacy_adapter_v1.py", "b7e12fa709f46c2f225bd388692f2d31a215ac75cd32b690efd75d0eadef73f9"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/execution_graph_resolver_v1.py", "36fb93d3ce0165a81ef14ae164776a4ddf537bfbd69cc37ad2c0c7d9df12940f"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/execution_graph_v1.py", "d322f7d610ef9258451c6f1921977c22d4ee73a071a2244898bd27a0c80ec03f"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/fmm_compact_v1.py", "9363164e0da2405daa1de2ce7039ac6dea5ed324e43b2d3b91f8685b236efb66"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/fmm_segmented_reduce_contract_v1.py", "aa636d2070abb21e3d68b3534e0b92b71155234a6d67a26434aaabfa8ee433db"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_decode_v1.py", "a0e6408fe0141f4f02b580d5aad158afb0f5da7ad302b6f4e3e7aa6e23bfc184"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_evidence_v1.py", "c01dabbd07bc0a9bdc85289d8c502d492984659b90749ea7d814939c36421409"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_execution_graph_v1.py", "aeee0c0cf98ec5d3c2caa6c21e54ed2a0b94cde456adc1a768793bd8b54d2eb7"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_fmm_csr_v1.py", "c653aad2c6ea03c86dba8e1264c59e45f4f0510986f97562736d68d0973d6f3d"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_fmm_upward_v1.py", "ea8e5415a5b4ebe97da2d56fe34be196f78791e287ff57db24954f4eef6c0d58"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_interpreter_v1.py", "b17737ac8ca16b20531e01774160e236841e6347283b73340e47ca09ce2bafa9"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_ir_v1.py", "53e1590b8f82a9115370f5d1c7a5601413510f5fc9a2df05b87b0c216ce5aa25"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_physical_plan_v1.py", "60cd69734fb26d7cd6ceacb262648590bb0bc89f21836c7dc653acf8f76f440d"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_resource_projection_v1.py", "d671d9db82db0fcf870b5c09df27b0861d355f8b0cc1be8a07ad31363c0efc27"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_transform_runtime_v1.py", "540e21fbd1dcfeef61af804c874b3ef2ae1cdfd6735f3ab1d2d3dc52a75ab079"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/layout_transform_v1.py", "feb98ff1fe583aa61013eca041bf9cba6ff761e434513a21bed2aea680b33de6"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/lexer.py", "c64bbcfa6e488fa8e1e0a15344fca4c12aa3766a47d9a86b4b63ad620c8d7a6a"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/native_msl_v1.py", "1a683fd94f5de94628d5be7b21246dd491e6ff458ed2c89d0a2ad78cd0208510"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/parser.py", "d55837abffcad7f6cb0a885f1f753ffa487e52d32521c6ae9616e3fc98605aff"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/resource_model_binding_v1.py", "46537fb8701fc89086a0656baee5bea94ac5ce4ffe00759ce6de87ab03b0038d"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/resource_model_execution_graph_v1.py", "b2589776d127e6b2a9629ab8e39f52be61ef48eea5b896499643ea0fdd1bea97"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/resource_model_v1.py", "23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/segmented_reduce_oracle.py", "361ec478b2bdbf80ce2e747a12952e7ff2b5dddfa8d1e199650daf9abc1f9978"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/typed_ir.py", "fdbe770b0d274a9b53ef481be8b5fea704450e0b8977071dcfcaf6dfc124523f"),
        LayoutProtectedSourceTrustV1("src/relativity_kernel_dsl/typed_ir_interpreter_v1.py", "d84c30b34348168b19640f22e3536ff2b318cd5c9ee5eb3732759ea65a5592fb"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/__init__.py", "71e4f3cc86621d00a39e10d1ac3378f40a4e41e27c95f9623c3a675ab3875a3e"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/barnes_hut.py", "dd6db5cf6a73323dbb1857f6c77452ee5720e457244433b0740a17ea4eecd8db"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/core.py", "8463b69101e57885cc2721d51a7658543435118bf599708830ac538fbfd28720"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/fixtures.py", "afd1deecd17e530b2cceebdd13ba410e50461f6be93d9c3cc2499354b594b8a2"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/fmm.py", "80df8ed4565fa633039ff8df0e7e91ed72564eb6dc4ad52078d60b7339324822"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/harness.py", "ee25d8febe9df81ce2911a1740ede5f9d57bc3bb11454f5303cd2061a102cbdf"),
        LayoutProtectedSourceTrustV1("src/relativity_lpb/metrics.py", "8734dde64e8b1e96620478218d7fa427a3e97021a3a4b5a2f69169a6cdd185b0"),
    ),
)


def strict(data: bytes):
    return json.loads(data.decode("ascii"), object_pairs_hook=_pairs,
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if type(key) is not str or key in out:
            raise ValueError("duplicate/non-string key")
        out[key] = value
    return out


def mutate(bundle, path, data):
    return MappingProxyType({p: (data if p == path else bundle[p]) for p in REQUIRED_RELATIVE_PATHS_V1})


def test_slice12_checked_in_packet_exists_as_exact_closed_set():
    observed = tuple(sorted(p.relative_to(GOLDEN).as_posix() for p in GOLDEN.rglob("*") if p.is_file()))
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS_V1))


def test_slice12_rebuilds_twice_exactly_without_touching_golden_bytes_or_mtimes(tmp_path):
    before = {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
              for p in REQUIRED_RELATIVE_PATHS_V1}
    first = build_layout_evidence_observations_v1(ROOT, tmp_path / "first")
    second = build_layout_evidence_observations_v1(ROOT, tmp_path / "second")
    assert type(first) is MappingProxyType and type(second) is MappingProxyType
    assert tuple(first) == ARTIFACT_PATHS_V1 == tuple(second)
    assert dict(first) == dict(second)
    reviewed = read_layout_evidence_bundle_v1(GOLDEN)
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS_V1)
    assert build_layout_evidence_manifest_v1(first, ROOT) == reviewed["manifest-v1.json"]
    validate_layout_evidence_bundle_v1(reviewed, ROOT, REVIEWED_TRUST_V1)
    after = {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
             for p in REQUIRED_RELATIVE_PATHS_V1}
    assert after == before


def test_slice12_manifest_is_exact_ordered_candidate_with_sha_substitution_only():
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    validate_layout_evidence_bundle_v1(bundle, ROOT, REVIEWED_TRUST_V1)
    manifest = strict(bundle["manifest-v1.json"])
    assert manifest["schema"] == "relativity.layout-ir-reviewed-evidence-manifest/v1"
    assert manifest["status"] == manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert [row["path"] for row in manifest["artifacts"]] == list(ARTIFACT_PATHS_V1)
    assert all(row["sha256"] == hashlib.sha256(bundle[row["path"]]).hexdigest()
               and row["size"] == len(bundle[row["path"]]) for row in manifest["artifacts"])
    assert manifest["trust"] == {
        "authentication": False, "closed_ordered_artifact_set": True,
        "external_review_required": True, "input_only_validation": True,
        "provenance_established": False, "self_sealed_integrity": False,
        "sha256_substitution_integrity_only": True, "test_time_regeneration": False,
        "validation_backend_dispatch": False, "validation_external_tools": False,
        "validation_runtime_allocation": False,
    }
    assert manifest["claims"] and not any(manifest["claims"].values())


@pytest.mark.parametrize("attack", ("missing", "extra", "order", "mutable", "mutable-bytes", "stale"))
def test_slice12_rejects_closed_inventory_mutability_and_stale_hash_attacks(attack):
    original = read_layout_evidence_bundle_v1(GOLDEN)
    if attack == "missing": candidate = MappingProxyType({p: original[p] for p in REQUIRED_RELATIVE_PATHS_V1[:-1]})
    elif attack == "extra": candidate = MappingProxyType({**dict(original), "forged.json": b"{}\n"})
    elif attack == "order": candidate = MappingProxyType({p: original[p] for p in reversed(REQUIRED_RELATIVE_PATHS_V1)})
    elif attack == "mutable": candidate = dict(original)
    elif attack == "mutable-bytes":
        values = dict(original); values[ARTIFACT_PATHS_V1[0]] = bytearray(values[ARTIFACT_PATHS_V1[0]])
        candidate = MappingProxyType(values)
    else: candidate = mutate(original, ARTIFACT_PATHS_V1[0], original[ARTIFACT_PATHS_V1[0]] + b"x")
    with pytest.raises((LayoutEvidenceErrorV1, TypeError, ValueError)):
        validate_layout_evidence_bundle_v1(candidate, ROOT, REVIEWED_TRUST_V1)


@pytest.mark.parametrize("attack", (
    "schema", "status", "review-state", "order", "artifact-path", "artifact-media",
    "artifact-hash", "artifact-size", "protected", "typed", "missing-layout", "nonclaim",
    "hierarchy", "native", "performance", "self-sealed", "trust-leaf", "artifact-forgery",
))
def test_slice12_rejects_manifest_and_semantic_forgery_attacks(attack):
    original = read_layout_evidence_bundle_v1(GOLDEN)
    manifest = strict(original["manifest-v1.json"])
    path = "manifest-v1.json"
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "status": manifest["status"] = "PASS_LAYOUTIR_V1_HEADLESS_REPRESENTATION_INDEPENDENCE"
    elif attack == "review-state": manifest["review_state"] = "PASS"
    elif attack == "order": manifest["artifacts"].reverse()
    elif attack == "artifact-path": manifest["artifacts"][0]["path"] = "forged/path"
    elif attack == "artifact-media": manifest["artifacts"][0]["media_type"] = "application/x-forged"
    elif attack == "artifact-hash": manifest["artifacts"][0]["sha256"] = "0" * 64
    elif attack == "artifact-size": manifest["artifacts"][0]["size"] += 1
    elif attack == "protected": manifest["protected_sources"][0]["sha256"] = "0" * 64
    elif attack == "typed":
        path = "logical/typed-ir-v1.json"; manifest = strict(original[path]); manifest["schema"] = "forged"
    elif attack == "missing-layout":
        path = "physical/plans-v1.json"; manifest = strict(original[path]); manifest["cases"] = [x for x in manifest["cases"] if x["layout"] != "AOS"]
    elif attack == "nonclaim":
        path = "nonclaims-v1.json"; manifest = strict(original[path]); manifest["claims"]["native_execution"] = True
    elif attack == "hierarchy":
        path = "fmm/csr-v1.json"; manifest = strict(original[path]); manifest["real_fmm_tree"] = False
    elif attack == "native": manifest["claims"]["native_execution"] = True
    elif attack == "performance": manifest["claims"]["performance"] = True
    elif attack == "self-sealed": manifest["trust"]["self_sealed_integrity"] = True
    elif attack == "trust-leaf": manifest["trust"]["input_only_validation"] = False
    else:
        path = "execution/interpreter-v1.json"; manifest = strict(original[path]); manifest["cases"][0]["oracle_parity"] = False
    with pytest.raises((LayoutEvidenceErrorV1, TypeError, ValueError)):
        validate_layout_evidence_bundle_v1(
            mutate(original, path, canonical_json_bytes_v1(manifest)), ROOT,
            REVIEWED_TRUST_V1)


def test_slice12_packet_covers_all_required_headless_facts_and_protected_identities():
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    plans = strict(bundle["physical/plans-v1.json"])
    assert {(row["layout"], row["n"]) for row in plans["cases"]} == {
        (layout, n) for layout in LAYOUT_VARIANTS_V1 for n in (0, 1, 3, 65)}
    assert plans["abi"] == {"f32": [4, 4, 4], "i32": [4, 4, 4], "u32": [4, 4, 4],
                             "vec2": [8, 8, 8], "vec3": [12, 16, 16], "vec4": [16, 16, 16]}
    interpreter = strict(bundle["execution/interpreter-v1.json"])
    assert len(interpreter["cases"]) == 20
    assert all(row["oracle_parity"] and row["contiguous_parity"] and row["canaries_preserved"]
               for row in interpreter["cases"])
    diagnostics = strict(bundle["diagnostics/inventory-v1.json"])
    assert diagnostics["codes"] == [f"LAY{i:03d}" for i in range(1, 19)] + ["LAY999"]
    protected = strict(bundle["protected/identities-v1.json"])
    manifest = strict(bundle["manifest-v1.json"])
    assert protected["identities"] == manifest["protected_sources"]
    csr = strict(bundle["fmm/csr-v1.json"])
    assert csr["real_fmm_tree"] is True and csr["invariants_validated"] is True
    upward = strict(bundle["fmm/upward-v1.json"])
    assert [row["order"] for row in upward["orders"]] == [1, 2, 3]
    assert all(row["max_abs_error"] == row["max_rel_error"] == 0.0 and row["conserved"]
               for row in upward["orders"])


def test_slice12_future_native_and_performance_templates_are_strict_not_run_chain():
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    expected_predecessor = None
    for gate in FUTURE_GATES_V1:
        packet = strict(bundle[f"future/templates/{gate}.json"])
        assert packet["gate"] == gate and packet["status"] == "NOT_RUN"
        assert packet["claim_satisfied"] is False and packet["predecessor_gate"] == expected_predecessor
        assert validate_future_layout_packet_v1(MappingProxyType(packet)) is False
        expected_predecessor = gate
    schema = strict(bundle["future/performance-schema-v1.json"])
    assert schema["timings"] == ["plan", "pack", "reorder", "upload", "map", "dispatch", "download", "unpack", "end_to_end"]
    assert schema["requires"] == ["raw_samples", "environment", "matched_workload", "parity_prerequisite"]
    assert schema["winner_rules"] == {"intervals_overlap": "NO_WINNER", "parity_false": "NO_WINNER"}


def test_slice12_validation_is_input_only_and_never_dispatches_allocates_or_invokes_tools(monkeypatch):
    import subprocess
    import relativity_kernel_dsl.layout_evidence_v1 as evidence
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("external tool")))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("external tool")))
    monkeypatch.setattr(evidence, "build_layout_evidence_observations_v1",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("regeneration")))
    validate_layout_evidence_bundle_v1(
        read_layout_evidence_bundle_v1(GOLDEN), ROOT, REVIEWED_TRUST_V1)


@pytest.mark.parametrize("changed_path", (
    "src/relativity_kernel_dsl/layout_transform_v1.py",
    "src/relativity_kernel_dsl/layout_resource_projection_v1.py",
))
def test_final_closure_red_rejects_each_known_omitted_source_substitution(
        tmp_path, changed_path):
    original = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    for relative in (*PROTECTED_PATHS_V1, changed_path):
        destination = isolated_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    with (isolated_root / changed_path).open("ab") as stream:
        stream.write(b"\n# substituted production source\n")
    with pytest.raises(LayoutEvidenceErrorV1, match="protected source"):
        validate_layout_evidence_bundle_v1(original, isolated_root, REVIEWED_TRUST_V1)


def test_correction_k4_rejects_source_change_plus_manifest_reseal(tmp_path):
    original = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    for relative in PROTECTED_PATHS_V1:
        destination = isolated_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    trust = LayoutEvidenceTrustV1(
        hashlib.sha256(original["manifest-v1.json"]).hexdigest(),
        tuple(LayoutArtifactTrustV1(
            path,
            "application/octet-stream" if path.endswith(".bin") else
            "text/plain" if path.endswith(".rfrk") else "application/json")
              for path in ARTIFACT_PATHS_V1),
        tuple(LayoutProtectedSourceTrustV1(
            path, hashlib.sha256((isolated_root / path).read_bytes()).hexdigest())
              for path in PROTECTED_PATHS_V1),
    )
    changed_path = PROTECTED_PATHS_V1[1]
    changed = (isolated_root / changed_path).read_bytes() + b"\n# forged source\n"
    (isolated_root / changed_path).write_bytes(changed)
    manifest = strict(original["manifest-v1.json"])
    for row in manifest["protected_sources"]:
        row["sha256"] = hashlib.sha256(
            (isolated_root / row["path"]).read_bytes()).hexdigest()
    resealed = mutate(
        original, "manifest-v1.json", canonical_json_bytes_v1(manifest))
    with pytest.raises((LayoutEvidenceErrorV1, TypeError, ValueError)):
        validate_layout_evidence_bundle_v1(resealed, isolated_root, trust)


def test_correction_k5_rejects_forged_media_type_even_when_candidate_trust_is_resealed(tmp_path):
    original = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    for relative in PROTECTED_PATHS_V1:
        destination = isolated_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    manifest = strict(original["manifest-v1.json"])
    for row in manifest["protected_sources"]:
        row["sha256"] = hashlib.sha256(
            (isolated_root / row["path"]).read_bytes()).hexdigest()
    forged_path = ARTIFACT_PATHS_V1[0]
    manifest["artifacts"][0]["media_type"] = "application/x-forged"
    forged_manifest = canonical_json_bytes_v1(manifest)
    candidate = mutate(original, "manifest-v1.json", forged_manifest)
    forged_trust = LayoutEvidenceTrustV1(
        hashlib.sha256(forged_manifest).hexdigest(),
        tuple(LayoutArtifactTrustV1(
            path, "application/x-forged" if path == forged_path else
            ("application/octet-stream" if path.endswith(".bin") else
             "text/plain" if path.endswith(".rfrk") else "application/json"))
              for path in ARTIFACT_PATHS_V1),
        tuple(LayoutProtectedSourceTrustV1(
            path, hashlib.sha256((isolated_root / path).read_bytes()).hexdigest())
              for path in PROTECTED_PATHS_V1),
    )
    with pytest.raises((LayoutEvidenceErrorV1, TypeError, ValueError)):
        validate_layout_evidence_bundle_v1(candidate, isolated_root, forged_trust)


@pytest.mark.parametrize("attack", (
    "missing", "manifest-hash", "artifact-path", "artifact-media", "artifact-order",
    "protected-path", "protected-hash", "protected-order",
))
def test_correction_k4_k5_reject_every_caller_trust_leaf_mutation(attack):
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    trust = REVIEWED_TRUST_V1
    if attack == "missing":
        candidate = None
    elif attack == "manifest-hash":
        candidate = replace(trust, manifest_sha256="0" * 64)
    elif attack.startswith("artifact-"):
        rows = list(trust.artifacts)
        if attack == "artifact-path": rows[0] = replace(rows[0], path="forged/path")
        elif attack == "artifact-media": rows[0] = replace(rows[0], media_type="application/x-forged")
        else: rows.reverse()
        candidate = replace(trust, artifacts=tuple(rows))
    else:
        rows = list(trust.protected_sources)
        if attack == "protected-path": rows[0] = replace(rows[0], path="forged/path")
        elif attack == "protected-hash": rows[0] = replace(rows[0], sha256="0" * 64)
        else: rows.reverse()
        candidate = replace(trust, protected_sources=tuple(rows))
    with pytest.raises((LayoutEvidenceErrorV1, TypeError, ValueError)):
        validate_layout_evidence_bundle_v1(bundle, ROOT, candidate)


def _copy_protected_closure(root):
    for relative in PROTECTED_PATHS_V1:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)


def test_final_closure_is_canonical_complete_and_has_no_dynamic_additions():
    assert DYNAMIC_SOURCE_ADDITIONS_V1 == ()
    assert PROTECTED_PATHS_V1 == tuple(sorted(PROTECTED_PATHS_V1))
    assert derive_layout_production_source_closure_v1(ROOT) == PROTECTED_PATHS_V1
    assert "src/relativity_kernel_dsl/layout_evidence_v1.py" in PROTECTED_PATHS_V1
    assert "src/relativity_kernel_dsl/layout_transform_v1.py" in PROTECTED_PATHS_V1
    assert "src/relativity_kernel_dsl/layout_resource_projection_v1.py" in PROTECTED_PATHS_V1


def test_final_closure_manifest_identities_and_caller_trust_are_exactly_identical():
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    manifest = strict(bundle["manifest-v1.json"])
    identities = strict(bundle["protected/identities-v1.json"])["identities"]
    trusted = [{"path": row.path, "sha256": row.sha256}
               for row in REVIEWED_TRUST_V1.protected_sources]
    assert manifest["protected_sources"] == identities == trusted
    assert [row["path"] for row in trusted] == list(PROTECTED_PATHS_V1)


def test_final_closure_rejects_every_single_source_substitution(tmp_path, monkeypatch):
    import relativity_kernel_dsl.layout_evidence_v1 as evidence
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    _copy_protected_closure(isolated_root)
    independently_derived = derive_layout_production_source_closure_v1(isolated_root)
    monkeypatch.setattr(
        evidence, "derive_layout_production_source_closure_v1",
        lambda _root: independently_derived)
    for relative in PROTECTED_PATHS_V1:
        source = isolated_root / relative
        original = source.read_bytes()
        source.write_bytes(original + b"\n# substituted production source\n")
        with pytest.raises(LayoutEvidenceErrorV1, match="protected source"):
            validate_layout_evidence_bundle_v1(bundle, isolated_root, REVIEWED_TRUST_V1)
        source.write_bytes(original)


@pytest.mark.parametrize("surface", ("trust", "manifest"))
def test_final_closure_rejects_removing_adding_or_reordering_every_entry(
        surface, monkeypatch):
    import relativity_kernel_dsl.layout_evidence_v1 as evidence
    independently_derived = derive_layout_production_source_closure_v1(ROOT)
    monkeypatch.setattr(
        evidence, "derive_layout_production_source_closure_v1",
        lambda _root: independently_derived)
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    original_manifest = strict(bundle["manifest-v1.json"])
    for index, path in enumerate(PROTECTED_PATHS_V1):
        for attack in ("remove", "add", "reorder"):
            if surface == "trust":
                rows = list(REVIEWED_TRUST_V1.protected_sources)
                if attack == "remove": rows.pop(index)
                elif attack == "add":
                    rows.insert(index, LayoutProtectedSourceTrustV1(
                        "src/relativity_kernel_dsl/forged_extra.py", "0" * 64))
                else:
                    other = index + 1 if index + 1 < len(rows) else index - 1
                    rows[index], rows[other] = rows[other], rows[index]
                candidate_bundle = bundle
                candidate_trust = replace(REVIEWED_TRUST_V1, protected_sources=tuple(rows))
            else:
                manifest = json.loads(json.dumps(original_manifest))
                rows = manifest["protected_sources"]
                if attack == "remove": rows.pop(index)
                elif attack == "add":
                    rows.insert(index, {"path": "src/relativity_kernel_dsl/forged_extra.py",
                                        "sha256": "0" * 64})
                else:
                    other = index + 1 if index + 1 < len(rows) else index - 1
                    rows[index], rows[other] = rows[other], rows[index]
                manifest_bytes = canonical_json_bytes_v1(manifest)
                candidate_bundle = mutate(bundle, "manifest-v1.json", manifest_bytes)
                candidate_trust = replace(
                    REVIEWED_TRUST_V1,
                    manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
            with pytest.raises(LayoutEvidenceErrorV1, match="protected"):
                validate_layout_evidence_bundle_v1(
                    candidate_bundle, ROOT, candidate_trust)


def test_final_closure_rejects_every_identity_remove_add_and_reorder(monkeypatch):
    import relativity_kernel_dsl.layout_evidence_v1 as evidence
    independently_derived = derive_layout_production_source_closure_v1(ROOT)
    monkeypatch.setattr(
        evidence, "derive_layout_production_source_closure_v1",
        lambda _root: independently_derived)
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    original_manifest = strict(bundle["manifest-v1.json"])
    original_identities = strict(bundle["protected/identities-v1.json"])
    for index, path in enumerate(PROTECTED_PATHS_V1):
        for attack in ("remove", "add", "reorder"):
            identities = json.loads(json.dumps(original_identities))
            rows = identities["identities"]
            if attack == "remove": rows.pop(index)
            elif attack == "add":
                rows.insert(index, {"path": "src/relativity_kernel_dsl/forged_extra.py",
                                    "sha256": "0" * 64})
            else:
                other = index + 1 if index + 1 < len(rows) else index - 1
                rows[index], rows[other] = rows[other], rows[index]
            identity_bytes = canonical_json_bytes_v1(identities)
            manifest = json.loads(json.dumps(original_manifest))
            identity_row = next(
                row for row in manifest["artifacts"]
                if row["path"] == "protected/identities-v1.json")
            identity_row["sha256"] = hashlib.sha256(identity_bytes).hexdigest()
            identity_row["size"] = len(identity_bytes)
            manifest_bytes = canonical_json_bytes_v1(manifest)
            candidate = mutate(
                mutate(bundle, "protected/identities-v1.json", identity_bytes),
                "manifest-v1.json", manifest_bytes)
            candidate_trust = replace(
                REVIEWED_TRUST_V1,
                manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
            with pytest.raises(LayoutEvidenceErrorV1, match="protected identities"):
                validate_layout_evidence_bundle_v1(candidate, ROOT, candidate_trust)


def test_final_closure_rejects_new_synthetic_reachable_import(tmp_path):
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    _copy_protected_closure(isolated_root)
    synthetic = isolated_root / "src/relativity_kernel_dsl/layout_synthetic_reachable_v1.py"
    synthetic.write_text("SENTINEL = 1\n", encoding="ascii")
    evidence = isolated_root / "src/relativity_kernel_dsl/layout_evidence_v1.py"
    evidence.write_bytes(
        evidence.read_bytes() +
        b"\nfrom .layout_synthetic_reachable_v1 import SENTINEL\n")
    with pytest.raises(LayoutEvidenceErrorV1, match="closure drift"):
        validate_layout_evidence_bundle_v1(bundle, isolated_root, REVIEWED_TRUST_V1)


def test_final_closure_ignores_changed_unreachable_production_source(tmp_path):
    bundle = read_layout_evidence_bundle_v1(GOLDEN)
    isolated_root = tmp_path / "root"
    _copy_protected_closure(isolated_root)
    unrelated = "src/relativity_kernel_dsl/channel_v1.py"
    assert unrelated not in PROTECTED_PATHS_V1
    destination = isolated_root / unrelated
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((ROOT / unrelated).read_bytes() + b"\n# unrelated change\n")
    validate_layout_evidence_bundle_v1(bundle, isolated_root, REVIEWED_TRUST_V1)
