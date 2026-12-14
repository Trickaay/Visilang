"""TensorIR-v1 Slice 14 closed Windows evidence packet contract."""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from relativity_kernel_dsl.tensor_evidence_v1 import (
    ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1, MAC_GATES_V1,
    REQUIRED_RELATIVE_PATHS_V1, MacTensorEvidenceTrustV1, TensorArtifactTrustV1,
    TensorEvidenceErrorV1, TensorEvidenceTrustV1,
    TensorProtectedSourceTrustV1, build_tensor_evidence_manifest_v1,
    build_tensor_evidence_observations_v1, canonical_json_bytes_v1,
    derive_tensor_production_source_closure_v1, read_tensor_evidence_bundle_v1,
    validate_mac_tensor_packet_v1, validate_tensor_evidence_bundle_v1,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/tensor-ir-v1"

# Frozen after the first author rebuild. Candidate bytes cannot define their own trust.
REVIEWED_MANIFEST_SHA256_V1 = "82e2921b111570fa0cad8072dc8837c727c0017e149ab0978b2c2ab536ed4bd7"
REVIEWED_ARTIFACTS_V1: tuple[tuple[str, str], ...] = tuple(zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1))
REVIEWED_SOURCES_V1: tuple[tuple[str, str], ...] = (
    ("src/relativity_kernel_dsl/__init__.py", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("src/relativity_kernel_dsl/execution_graph_capabilities_v1.py", "c3be9f56132000356c1570c7baf279785f0f303fbf437866480574b7beb85201"),
    ("src/relativity_kernel_dsl/execution_graph_hazards_v1.py", "aa9e059af05fb6b21d66e4fa4181659fc05d49ee92666dceebf525d0461fff38"),
    ("src/relativity_kernel_dsl/execution_graph_legacy_adapter_v1.py", "b7e12fa709f46c2f225bd388692f2d31a215ac75cd32b690efd75d0eadef73f9"),
    ("src/relativity_kernel_dsl/execution_graph_resolver_v1.py", "36fb93d3ce0165a81ef14ae164776a4ddf537bfbd69cc37ad2c0c7d9df12940f"),
    ("src/relativity_kernel_dsl/execution_graph_v1.py", "d322f7d610ef9258451c6f1921977c22d4ee73a071a2244898bd27a0c80ec03f"),
    ("src/relativity_kernel_dsl/resource_model_binding_v1.py", "46537fb8701fc89086a0656baee5bea94ac5ce4ffe00759ce6de87ab03b0038d"),
    ("src/relativity_kernel_dsl/resource_model_execution_graph_v1.py", "b2589776d127e6b2a9629ab8e39f52be61ef48eea5b896499643ea0fdd1bea97"),
    ("src/relativity_kernel_dsl/resource_model_v1.py", "23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011"),
    ("src/relativity_kernel_dsl/tensor_abi_decoder_v1.py", "2a7662b7b647009a2969720f51b1a134047afb981e61c1388afc9a143380f859"),
    ("src/relativity_kernel_dsl/tensor_abi_v1.py", "91bca6e659fda8ffe52b1ad3bd24aedd973db02fed1fcccfdb5878194c7d64f4"),
    ("src/relativity_kernel_dsl/tensor_evidence_v1.py", "7e03e8506090570d50d39457558267e9aedd4253e88853548dbc25508421b360"),
    ("src/relativity_kernel_dsl/tensor_execution_graph_v1.py", "add39a54cc4a58b339ae0b36c18896137c775cf1a81e6f8afa6022ee01b121ff"),
    ("src/relativity_kernel_dsl/tensor_ir_v1.py", "3065a6a4734ed3f2efc7f6a3f9ae311d22c2bea7700f47123019c452af31f226"),
    ("src/relativity_kernel_dsl/tensor_mlx_inspection_v1.py", "d7cd7fcba74a764f6a0d83309622450aa41faff17066aa962144baaab85e998d"),
    ("src/relativity_kernel_dsl/tensor_mlx_source_v1.py", "2c0a6ae70e8a30539c394d0f243aee62bf83a9c92af8312da7aca18edbbf16c4"),
    ("src/relativity_kernel_dsl/tensor_ops_v1.py", "9132bfbd55aa9c951bc330720333b338d13e06ff8cb210f792d7550d86ba02d6"),
    ("src/relativity_kernel_dsl/tensor_oracle_v1.py", "aa8e05395e6872f34203952ac81d4a4dea196f6c45505f03744dc2df2e05e05c"),
    ("src/relativity_kernel_dsl/tensor_resource_projection_v1.py", "0c50b0e873f6d06e2236e45af0f3d21ed5ce2a9b73d9e4c715ebe5a0aba10d8d"),
    ("src/relativity_kernel_dsl/tensor_router_v1.py", "e10f690e156cd655838299b5c40d3d6c36fefb649c7d0318213f7faeea743d9c"),
    ("src/relativity_kernel_dsl/tensor_shapes_v1.py", "090f2dff968b8e751f1a97dfab7da2a62d726a4e444cc6470d8e0fe03a007d94"),
    ("src/relativity_kernel_dsl/tensor_transformer_v1.py", "d4276d1d368d30e8093c0db27842b6116ba495d163dc9a27abcdca93334fbb42"),
)


def trust() -> TensorEvidenceTrustV1:
    return TensorEvidenceTrustV1(
        REVIEWED_MANIFEST_SHA256_V1,
        tuple(TensorArtifactTrustV1(*row) for row in REVIEWED_ARTIFACTS_V1),
        tuple(TensorProtectedSourceTrustV1(*row) for row in REVIEWED_SOURCES_V1),
    )


def strict(data: bytes):
    return json.loads(data, object_pairs_hook=lambda pairs: _pairs(pairs),
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def reseal(bundle, path, value):
    candidate = dict(bundle)
    candidate[path] = canonical_json_bytes_v1(value)
    manifest = strict(candidate["manifest-v1.json"])
    for row in manifest["artifacts"]:
        if row["path"] == path:
            row["sha256"] = hashlib.sha256(candidate[path]).hexdigest()
            row["size"] = len(candidate[path])
    candidate["manifest-v1.json"] = canonical_json_bytes_v1(manifest)
    return candidate


def test_slice14_packet_is_exact_closed_immutable_and_rebuilds_twice_without_touching_goldens(tmp_path):
    observed = tuple(sorted(p.relative_to(GOLDEN).as_posix() for p in GOLDEN.rglob("*") if p.is_file()))
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS_V1))
    before = {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
              for p in REQUIRED_RELATIVE_PATHS_V1}
    first = build_tensor_evidence_observations_v1(ROOT, tmp_path / "a")
    second = build_tensor_evidence_observations_v1(ROOT, tmp_path / "b")
    assert type(first) is tuple and first == second
    assert tuple(path for path, _ in first) == ARTIFACT_PATHS_V1
    checked = read_tensor_evidence_bundle_v1(GOLDEN)
    assert type(checked) is MappingProxyType
    assert dict(first) == {p: checked[p] for p in ARTIFACT_PATHS_V1}
    assert build_tensor_evidence_manifest_v1(first, ROOT) == checked["manifest-v1.json"]
    assert validate_tensor_evidence_bundle_v1(checked, ROOT, trust())
    assert before == {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
                      for p in REQUIRED_RELATIVE_PATHS_V1}
    with pytest.raises(FrozenInstanceError):
        trust().manifest_sha256 = "0" * 64  # type: ignore[misc]


def test_slice14_manifest_binds_exact_external_trust_status_inventory_media_and_sources():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    manifest = strict(bundle["manifest-v1.json"])
    assert manifest["schema"] == "relativity.tensor-ir-reviewed-evidence-manifest/v1"
    assert manifest["status"] == manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert hashlib.sha256(bundle["manifest-v1.json"]).hexdigest() == REVIEWED_MANIFEST_SHA256_V1
    assert [(x["path"], x["media_type"]) for x in manifest["artifacts"]] == list(REVIEWED_ARTIFACTS_V1)
    assert [(x["path"], x["sha256"]) for x in manifest["protected_sources"]] == list(REVIEWED_SOURCES_V1)
    assert manifest["trust"] == {"caller_supplied": True, "input_only_validation": True,
                                  "sha256_substitution_integrity_only": True,
                                  "self_sealed_integrity": False,
                                  "authentication": False, "provenance": False}
    assert manifest["claims"] and not any(manifest["claims"].values())


def test_slice14_semantic_packet_closes_tensor_records_ssa_abi_ops_oracles_transformer_and_joins():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    dialect = strict(bundle["ir/dialect-v1.json"])
    abi = strict(bundle["ir/abi-shapes-bindings-v1.json"])
    ops = strict(bundle["semantics/opcodes-v1.json"])
    oracle = strict(bundle["oracle/stdlib-numpy-v1.json"])
    transformer = strict(bundle["transformer/checkpoints-v1.json"])
    source = strict(bundle["mlx/source-inspection-v1.json"])
    projection = strict(bundle["projection/u8-resource-v1.json"])
    graph = strict(bundle["execution/static-graph-alias-v1.json"])
    diagnostics = strict(bundle["diagnostics-v1.json"])
    identities = strict(bundle["protected/identities-v1.json"])
    nonclaims = strict(bundle["nonclaims-v1.json"])
    assert dialect["schema"] == "relativity.tensor-ir/v1" and dialect["immutable"] and dialect["single_result_ssa"]
    assert dialect["module_sha256"] == abi["module_sha256"] == transformer["module_sha256"]
    assert abi["program_sha256"] == oracle["program_sha256"] == transformer["program_sha256"]
    assert abi["dtype"] == "F32" and abi["rank_bounds"] == [0, 4] and abi["row_major_little_endian"]
    assert abi["binding_complete"] and abi["all_shapes_static_after_binding"]
    assert ops["opcodes"] == ["NEG", "ADD", "SUB", "MUL", "DIV", "EXP", "TANH", "SQRT",
                              "GELU_TANH", "BROADCAST_TO", "MATMUL", "REDUCE_SUM",
                              "REDUCE_MEAN", "REDUCE_MAX", "SOFTMAX_LAST", "LAYER_NORM"]
    assert ops["empty_domains"] == {"REDUCE_SUM": "+0.0f", "REDUCE_MEAN": "TIR013",
                                     "REDUCE_MAX": "TIR013"}
    assert oracle["normative"] == "stdlib-explicit-binary32" and oracle["numpy_optional_only"]
    assert transformer["inputs_sha256"] == oracle["inputs_sha256"]
    assert transformer["checkpoint_ids"] and transformer["all_within_tolerance"]
    assert source["generated_not_executed"] and source["stdlib_ast_inspected"] and not source["mlx_imported"]
    assert source["source_sha256"] == transformer["mlx_source_sha256"]
    assert projection["tensor_dtype"] == "F32" and projection["resource_dtype"] == "U8"
    assert projection["rows"] == 34 and projection["artifact_sha256"] == graph["resource_projection_sha256"]
    assert (graph["resources"], graph["nodes"], graph["edges"], graph["stages"], graph["alias_edges"]) == (60, 48, 51, 15, 0)
    assert diagnostics["codes"] == [*(f"TIR{i:03d}" for i in range(1, 17)),
                                     *(f"TMLX{i}" for i in range(100, 111))]
    assert identities["protected_sources"] == strict(bundle["manifest-v1.json"])["protected_sources"]
    assert nonclaims["claims"] and not any(nonclaims["claims"].values())


def test_slice14_mac_templates_are_exact_not_run_predecessor_chain_and_schema():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    schema = strict(bundle["mac/schema-v1.json"])
    assert schema["gates"] == list(MAC_GATES_V1)
    assert schema["trust_binding"] == "exact-caller-trust+ordered-windows-packet-bytes"
    assert schema["environment"] == ["mlx_version", "python_version", "macos_version", "device"]
    assert schema["compile"] == {"api": "mx.compile", "shapeless": False, "invocation": "first"}
    assert schema["evaluation"] == {"api": "mx.eval", "scope": "all-checkpoints", "host_copy": "owned-bytes"}
    assert schema["tolerance"] == {"formula": "abs<=1e-5+1e-4*abs(reference)",
                                   "records": ["max_abs", "max_rel", "first_failure"]}
    predecessor = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"
    for gate in MAC_GATES_V1:
        packet = strict(bundle[f"mac/{gate.lower()}-v1.json"])
        assert packet == {"schema": "relativity.tensor-mac-gate/v1", "gate": gate,
                          "predecessor": predecessor, "status": "NOT_RUN",
                          "claim_satisfied": False, "predecessor_packet_sha256": None,
                          "environment": None, "observations": None, "errors": None}
        assert validate_mac_tensor_packet_v1(
            MappingProxyType({"packet": bundle[f"mac/{gate.lower()}-v1.json"]}), trust(), bundle)
        predecessor = gate


@pytest.mark.parametrize("attack", [
    "missing", "extra", "reorder", "mutable", "manifest", "media", "status", "nonclaim",
    "fake-mlx", "self-seal", "semantic", "source", "identity", "trust-missing",
])
def test_slice14_rejects_inventory_trust_reseal_and_semantic_attacks(attack, tmp_path):
    original = read_tensor_evidence_bundle_v1(GOLDEN)
    candidate, reviewed = dict(original), trust()
    if attack == "missing": candidate.pop(ARTIFACT_PATHS_V1[0])
    elif attack == "extra": candidate["extra"] = b"x"
    elif attack == "reorder": candidate = dict(reversed(tuple(candidate.items())))
    elif attack == "mutable": candidate[ARTIFACT_PATHS_V1[0]] = bytearray(candidate[ARTIFACT_PATHS_V1[0]])
    elif attack == "manifest": reviewed = replace(reviewed, manifest_sha256="0" * 64)
    elif attack == "media": reviewed = replace(reviewed, artifacts=(replace(reviewed.artifacts[0], media_type="x/fake"), *reviewed.artifacts[1:]))
    elif attack == "status":
        value = strict(candidate["manifest-v1.json"]); value["status"] = "PASS"; candidate = reseal(candidate, "manifest-v1.json", value)
    elif attack == "nonclaim":
        value = strict(candidate["nonclaims-v1.json"]); value["claims"]["mlx_execution"] = True; candidate = reseal(candidate, "nonclaims-v1.json", value)
    elif attack == "fake-mlx":
        value = strict(candidate["mlx/source-inspection-v1.json"]); value["mlx_imported"] = True; candidate = reseal(candidate, "mlx/source-inspection-v1.json", value)
    elif attack == "self-seal":
        value = strict(candidate["manifest-v1.json"]); value["trust"]["self_sealed_integrity"] = True; candidate["manifest-v1.json"] = canonical_json_bytes_v1(value)
    elif attack == "semantic":
        value = strict(candidate["execution/static-graph-alias-v1.json"]); value["nodes"] += 1; candidate = reseal(candidate, "execution/static-graph-alias-v1.json", value)
    elif attack == "source":
        copied = tmp_path / "repo"; _copy_sources(copied)
        target = copied / REVIEWED_SOURCES_V1[0][0]; target.write_bytes(target.read_bytes() + b"\n# substitution\n")
        value = strict(candidate["manifest-v1.json"]); value["protected_sources"][0]["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        candidate["manifest-v1.json"] = canonical_json_bytes_v1(value); reviewed = replace(reviewed, manifest_sha256=hashlib.sha256(candidate["manifest-v1.json"]).hexdigest())
        with pytest.raises((TensorEvidenceErrorV1, TypeError)): validate_tensor_evidence_bundle_v1(candidate, copied, reviewed)
        return
    elif attack == "identity": reviewed = replace(reviewed, protected_sources=reviewed.protected_sources[:-1])
    elif attack == "trust-missing": reviewed = None
    with pytest.raises((TensorEvidenceErrorV1, TypeError)):
        validate_tensor_evidence_bundle_v1(candidate, ROOT, reviewed)


def test_slice14_validation_is_input_only_no_builder_tools_mlx_dispatch_or_allocation(monkeypatch):
    import relativity_kernel_dsl.tensor_evidence_v1 as evidence
    def forbidden(*_a, **_k): raise AssertionError("forbidden input-only side effect")
    for name in ("build_tensor_evidence_observations_v1", "subprocess", "mlx", "dispatch", "allocate"):
        monkeypatch.setattr(evidence, name, forbidden, raising=False)
    assert validate_tensor_evidence_bundle_v1(read_tensor_evidence_bundle_v1(GOLDEN), ROOT, trust())


def _copy_sources(target):
    for path, _ in REVIEWED_SOURCES_V1:
        source = ROOT / path; destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(source.read_bytes())


def test_slice14_ast_closure_is_complete_frozen_and_rejects_drift_new_import(tmp_path):
    closure = derive_tensor_production_source_closure_v1(ROOT)
    assert closure == tuple(path for path, _ in REVIEWED_SOURCES_V1)
    assert "src/relativity_kernel_dsl/tensor_evidence_v1.py" in closure
    assert all(path.endswith(".py") for path in closure)
    copied = tmp_path / "repo"; _copy_sources(copied)
    root = copied / "src/relativity_kernel_dsl/tensor_evidence_v1.py"
    root.write_bytes(root.read_bytes() + b"\nfrom . import tensor_slice14_drift_v1\n")
    drift = copied / "src/relativity_kernel_dsl/tensor_slice14_drift_v1.py"; drift.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(TensorEvidenceErrorV1):
        validate_tensor_evidence_bundle_v1(read_tensor_evidence_bundle_v1(GOLDEN), copied, trust())
    assert ast.parse((ROOT / closure[0]).read_bytes())


# Adversarial-review correction regressions.  These literals describe the retained
# evidence boundary; they intentionally do not call the author builder.
CORRECTED_SUBSTANTIVE_PATHS = (
    "ir/module-v1.json", "ir/bound-program-v1.json",
    "fixtures/static-binding-v1.json", "fixtures/symbolic-binding-v1.json",
    "fixtures/inputs-constants-v1.json", "semantics/opcode-vectors-v1.json",
    "oracle/complete-v1.json", "transformer/complete-v1.json",
    "mlx/lowered-v1.py", "mlx/program-v1.json", "mlx/inspection-v1.json",
    "projection/u8-resource-complete-v1.json",
    "execution/static-graph-alias-complete-v1.json", "routing/matrix-v1.json",
)


def test_slice14_correction_retains_substantive_exact_bytes_not_summaries():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    assert all(path in bundle for path in CORRECTED_SUBSTANTIVE_PATHS)
    module = strict(bundle["ir/module-v1.json"])
    program = strict(bundle["ir/bound-program-v1.json"])
    fixture = strict(bundle["fixtures/inputs-constants-v1.json"])
    vectors = strict(bundle["semantics/opcode-vectors-v1.json"])
    checkpoints = strict(bundle["transformer/complete-v1.json"])
    projection = strict(bundle["projection/u8-resource-complete-v1.json"])
    graph = strict(bundle["execution/static-graph-alias-complete-v1.json"])
    routes = strict(bundle["routing/matrix-v1.json"])
    assert module["schema"] == "relativity.tensor-ir/v1" and module["operations"]
    assert program["schema"] == "relativity.bound-tensor-program/v1" and program["values"]
    assert fixture["inputs"] and fixture["constants"] and all("data_le_hex" in x for x in fixture["inputs"] + fixture["constants"])
    assert len(vectors["vectors"]) == 16 and {x["opcode"] for x in vectors["vectors"]} == {
        "NEG", "ADD", "SUB", "MUL", "DIV", "EXP", "TANH", "SQRT", "GELU_TANH",
        "BROADCAST_TO", "MATMUL", "REDUCE_SUM", "REDUCE_MEAN", "REDUCE_MAX",
        "SOFTMAX_LAST", "LAYER_NORM"}
    assert all(x["module"] and x["bound_program"] and x["inputs"] and
               x["expected_checkpoint"] and x["empty_policy"] and x["tolerance"]
               for x in vectors["vectors"])
    assert checkpoints["checkpoints"] and all({"id", "shape", "data_le_hex", "sha256", "max_abs", "max_rel", "first_failure"} <= set(x) for x in checkpoints["checkpoints"])
    assert strict(bundle["oracle/complete-v1.json"])["checkpoints"]
    assert bundle["mlx/lowered-v1.py"].startswith(b"import mlx.core as mx\n")
    assert strict(bundle["mlx/program-v1.json"])["statements"]
    assert strict(bundle["mlx/inspection-v1.json"])["statements"]
    assert projection["rows"] and all("descriptor" in x and "binding" in x for x in projection["rows"])
    assert graph["graph"]["nodes"] and graph["resource_model_alias_resolution"]
    assert routes["rows"] and all({"platform", "mlx_available", "mode", "outcome"} <= set(x) for x in routes["rows"])


@pytest.mark.parametrize("path", CORRECTED_SUBSTANTIVE_PATHS)
def test_slice14_correction_rejects_each_semantically_forged_substantive_artifact(path):
    original = read_tensor_evidence_bundle_v1(GOLDEN)
    candidate = dict(original)
    if path.endswith(".py"):
        candidate[path] = candidate[path].replace(b"mx.add", b"mx.subtract", 1)
    else:
        value = strict(candidate[path])
        value["schema"] = value["schema"] + "-forged"
        candidate[path] = canonical_json_bytes_v1(value)
    manifest = strict(candidate["manifest-v1.json"])
    for row in manifest["artifacts"]:
        if row["path"] == path:
            row["sha256"] = hashlib.sha256(candidate[path]).hexdigest(); row["size"] = len(candidate[path])
    candidate["manifest-v1.json"] = canonical_json_bytes_v1(manifest)
    resealed = replace(trust(), manifest_sha256=hashlib.sha256(candidate["manifest-v1.json"]).hexdigest())
    with pytest.raises((TensorEvidenceErrorV1, TypeError)):
        validate_tensor_evidence_bundle_v1(MappingProxyType(candidate), ROOT, resealed)


def test_slice14_correction_mac_validator_requires_external_packet_trust_and_windows_bytes():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    packet_bytes = bundle["mac/pass_mlx_import-v1.json"]
    with pytest.raises((TensorEvidenceErrorV1, TypeError)):
        validate_mac_tensor_packet_v1(strict(packet_bytes))
    assert validate_mac_tensor_packet_v1(MappingProxyType({"packet": packet_bytes}), trust(), bundle)


def test_correction_l4_rejects_coherently_resealed_wrong_opcode_result():
    from relativity_kernel_dsl.tensor_evidence_v1 import _validate_semantics
    original = read_tensor_evidence_bundle_v1(GOLDEN)
    value = strict(original["semantics/opcode-vectors-v1.json"])
    vector = value["vectors"][0]
    if "expected_checkpoint" in vector:
        vector["expected_checkpoint"]["data_le_hex"] = "00000000" * 2
        vector["expected_checkpoint"]["sha256"] = hashlib.sha256(bytes(8)).hexdigest()
    else:
        vector["numerical_vectors"][0]["expected_le_hex"] = "00000000"
    candidate = dict(original)
    candidate["semantics/opcode-vectors-v1.json"] = canonical_json_bytes_v1(value)
    with pytest.raises(TensorEvidenceErrorV1):
        _validate_semantics(MappingProxyType(candidate))


@pytest.mark.parametrize("leaf", (
    "opcode", "arity", "attributes", "input", "input-shape", "output-shape",
    "result-bytes", "result-hash", "empty-policy", "tolerance", "module", "binding",
))
def test_correction_l4_rejects_each_resealed_semantic_leaf_class(leaf):
    from relativity_kernel_dsl.tensor_evidence_v1 import _validate_semantics
    candidate = dict(read_tensor_evidence_bundle_v1(GOLDEN))
    document = strict(candidate["semantics/opcode-vectors-v1.json"])
    row = document["vectors"][0]
    if leaf == "opcode": row["opcode"] = "ADD"
    elif leaf == "arity": row["arity"] = 2
    elif leaf == "attributes": row["attributes_canonical_hex"] += "00"
    elif leaf == "input": row["inputs"][0]["data_le_hex"] = "00000000" * 2
    elif leaf == "input-shape": row["input_shapes"][0] = [1, 2]
    elif leaf == "output-shape": row["output_shape"] = [1, 2]
    elif leaf == "result-bytes": row["expected_checkpoint"]["data_le_hex"] = "00000000" * 2
    elif leaf == "result-hash": row["expected_checkpoint"]["sha256"] = "0" * 64
    elif leaf == "empty-policy": row["empty_policy"] = {"applicable": True}
    elif leaf == "tolerance": row["tolerance"]["abs"] = 1.0
    elif leaf == "module": row["module"]["source_id"] = "forged"
    else: row["bindings"] = [{"id": "x", "value": 1}]
    candidate["semantics/opcode-vectors-v1.json"] = canonical_json_bytes_v1(document)
    with pytest.raises(TensorEvidenceErrorV1):
        _validate_semantics(MappingProxyType(candidate))


def _mac_pass_bytes(gate, predecessor, predecessor_bytes, observations, bundle):
    environment = {"mlx_version": "0.test", "python_version": "3.test",
                   "macos_version": "test", "device": "test-apple"}
    windows_sha = hashlib.sha256(b"".join(
        path.encode("ascii") + b"\0" + bundle[path]
        for path in REQUIRED_RELATIVE_PATHS_V1)).hexdigest()
    return canonical_json_bytes_v1({
        "schema": "relativity.tensor-mac-gate/v1", "gate": gate,
        "predecessor": predecessor, "status": "PASS", "claim_satisfied": True,
        "predecessor_packet_sha256": hashlib.sha256(predecessor_bytes).hexdigest(),
        "windows_packet_sha256": windows_sha,
        "caller_trust_manifest_sha256": trust().manifest_sha256,
        "tool": "tensor-mac-test-harness/v1", "harness_sha256": "a" * 64,
        "environment": environment, "observations": observations, "errors": [],
    })


def mac_trust():
    return MacTensorEvidenceTrustV1(
        "tensor-mac-test-harness/v1", "a" * 64,
        (("device", "test-apple"), ("macos_version", "test"),
         ("mlx_version", "0.test"), ("python_version", "3.test")))


def test_correction_l5_canonical_pass_import_environment_is_order_independent():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    predecessor = bundle["manifest-v1.json"]
    packet = _mac_pass_bytes(
        "PASS_MLX_IMPORT", "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN",
        predecessor, {"imported": True, "module": "mlx.core"}, bundle)
    assert validate_mac_tensor_packet_v1(
        MappingProxyType({"packet": packet, "predecessor_packets": ()}),
        trust(), bundle, mac_trust())


def test_correction_l6_rejects_standalone_huge_parity_with_arbitrary_predecessor():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    predecessor = b"arbitrary predecessor\n"
    checkpoint_ids = [x["id"] for x in strict(bundle["transformer/complete-v1.json"])["checkpoints"]]
    observations = {"formula": "abs<=1e-5+1e-4*abs(reference)",
                    "checkpoints": [{"id": identity, "max_abs": 1.0e30,
                                     "max_rel": 1.0e30, "first_failure": None}
                                    for identity in checkpoint_ids]}
    packet = _mac_pass_bytes(
        "PASS_MLX_STDLIB_PARITY", "PASS_MLX_EVAL_EXPORT",
        predecessor, observations, bundle)
    with pytest.raises(TensorEvidenceErrorV1):
        validate_mac_tensor_packet_v1(
            MappingProxyType({"packet": packet, "predecessor_packets": ()}),
            trust(), bundle, mac_trust())


def test_correction_l6_accepts_only_complete_ordered_five_packet_chain():
    bundle = read_tensor_evidence_bundle_v1(GOLDEN)
    expected = strict(bundle["transformer/complete-v1.json"])["checkpoints"]
    observations = (
        {"imported": True, "module": "mlx.core"},
        {"api": "mx.compile", "invocation": "first", "shapeless": False, "compiled": True},
        {"api": "mx.eval", "host_copy": "owned-bytes", "checkpoints": [
            {"id": x["id"], "shape": x["shape"], "data_le_hex": x["data_le_hex"],
             "sha256": x["sha256"]} for x in expected]},
        {"formula": "abs<=1e-5+1e-4*abs(reference)", "checkpoints": [
            {"id": x["id"], "shape": x["shape"], "reference_le_hex": x["data_le_hex"],
             "observed_le_hex": x["data_le_hex"], "max_abs": 0.0, "max_rel": 0.0,
             "first_failure": None} for x in expected]},
        {"final_bridge": True, "all_prior_gates_complete": True,
         "windows_predecessor": "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"},
    )
    packets = []
    predecessor_name = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"
    predecessor_bytes = bundle["manifest-v1.json"]
    for gate, evidence in zip(MAC_GATES_V1, observations):
        raw = _mac_pass_bytes(gate, predecessor_name, predecessor_bytes, evidence, bundle)
        packets.append(raw); predecessor_name = gate; predecessor_bytes = raw
    assert validate_mac_tensor_packet_v1(
        MappingProxyType({"packet": packets[-1], "predecessor_packets": tuple(packets[:-1])}),
        trust(), bundle, mac_trust())
