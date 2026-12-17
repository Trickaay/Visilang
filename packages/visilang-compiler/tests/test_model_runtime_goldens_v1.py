"""ModelRuntime-v1 Windows Slice 10 closed evidence candidate."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from relativity_kernel_dsl.model_runtime_evidence_v1 import (
    ARTIFACT_MEDIA_V1, ARTIFACT_PATHS_V1, FUTURE_GATES_V1,
    REQUIRED_RELATIVE_PATHS_V1, ModelRuntimeArtifactTrustV1,
    ModelRuntimeEvidenceErrorV1, ModelRuntimeEvidenceTrustV1,
    ModelRuntimeProtectedSourceTrustV1, build_model_runtime_evidence_manifest_v1,
    build_model_runtime_evidence_observations_v1, canonical_json_bytes_v1,
    derive_model_runtime_production_source_closure_v1,
    read_model_runtime_evidence_bundle_v1, validate_future_model_runtime_packet_v1,
    validate_model_runtime_evidence_bundle_v1,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/model-runtime-v1"

# Frozen only after the author rebuild. Candidate bytes never define caller trust.
REVIEWED_MANIFEST_SHA256_V1 = "a54c07200e518995a797a354b33f77a1393103e7754f5f50778011f4a85200fd"
REVIEWED_SOURCES_V1: tuple[tuple[str, str], ...] = (
    ('src/relativity_kernel_dsl/__init__.py', 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
    ('src/relativity_kernel_dsl/execution_graph_hazards_v1.py', 'aa9e059af05fb6b21d66e4fa4181659fc05d49ee92666dceebf525d0461fff38'),
    ('src/relativity_kernel_dsl/execution_graph_resolver_v1.py', '36fb93d3ce0165a81ef14ae164776a4ddf537bfbd69cc37ad2c0c7d9df12940f'),
    ('src/relativity_kernel_dsl/execution_graph_v1.py', 'd322f7d610ef9258451c6f1921977c22d4ee73a071a2244898bd27a0c80ec03f'),
    ('src/relativity_kernel_dsl/model_runtime_decode_v1.py', 'c1db8d4e7b15a904df6fcb724ded8db1be90b42e459edb6e97f0e65b3381366a'),
    ('src/relativity_kernel_dsl/model_runtime_evidence_v1.py', '38dad59f388b4d00ab3f35df8b84ddc0479265dd222372a5df4c96c33800c26d'),
    ('src/relativity_kernel_dsl/model_runtime_execution_graph_v1.py', '16d180ff806179ecbe0810022fcf665f5754ce0b0b06b99be7133510e831be83'),
    ('src/relativity_kernel_dsl/model_runtime_greedy_v1.py', '57194dfc3e4de3037b436a268f1b2ef94fe48b9854b755c0b73e2c3a1e4c4d16'),
    ('src/relativity_kernel_dsl/model_runtime_load_v1.py', 'df91590acec49f7db00182303cfe23bde4ee8f02fa77f0a2c53681a1c77ad147'),
    ('src/relativity_kernel_dsl/model_runtime_multisession_v1.py', '235f6e4a7696ceb579b5ab6e4efad7ece1a2aed97850f5ceb295d57357631978'),
    ('src/relativity_kernel_dsl/model_runtime_package_v1.py', '7a8152a389655c522feed5df88046bcf9e7d91c857c5340cd6873b0d52e57488'),
    ('src/relativity_kernel_dsl/model_runtime_prefill_v1.py', 'd798a87352bd8bd3836e01f912a40b1340d47aefe834e6d156c861a0517bbc15'),
    ('src/relativity_kernel_dsl/model_runtime_provider_recording_v1.py', '86361d79c106f6d4706d47859c87ce6e7c4620f97afe393a9c6d73ec6d629bbd'),
    ('src/relativity_kernel_dsl/model_runtime_reference_v1.py', '3e7feb4dc41cca03661ac063593978568aebc47be3b727e3fae662774e30f168'),
    ('src/relativity_kernel_dsl/model_runtime_registry_v1.py', '16ab2b445b660548615799f1ef28eba3d7068e1d9030e4433cb92870bbd3000b'),
    ('src/relativity_kernel_dsl/model_runtime_resource_projection_v1.py', 'f7aec27c4255763d2abfabc98e93bfd33c177d3f2b718421bbe10ec9a57290bd'),
    ('src/relativity_kernel_dsl/model_runtime_session_ownership_v1.py', '1260092d1d9e4c6fef085de0e2fd42ec5af5ea38297d49582d2fe3f9d6d9036f'),
    ('src/relativity_kernel_dsl/model_runtime_session_v1.py', 'f9c4d8302c21546666cf80418da544e19bc9cacace5fc9e756611573ac8d59ef'),
    ('src/relativity_kernel_dsl/model_runtime_tokenizer_v1.py', '965740007034d57de82929f1cd055fe015a6000c032558026962a7635502f0ba'),
    ('src/relativity_kernel_dsl/model_runtime_transactions_v1.py', '4448c9647cdf6782de6b5057795d4681488a0e4324028dd4ca35dee9fc745854'),
    ('src/relativity_kernel_dsl/resource_model_binding_v1.py', '46537fb8701fc89086a0656baee5bea94ac5ce4ffe00759ce6de87ab03b0038d'),
    ('src/relativity_kernel_dsl/resource_model_execution_graph_v1.py', 'b2589776d127e6b2a9629ab8e39f52be61ef48eea5b896499643ea0fdd1bea97'),
    ('src/relativity_kernel_dsl/resource_model_v1.py', '23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011'),
)


def trust() -> ModelRuntimeEvidenceTrustV1:
    return ModelRuntimeEvidenceTrustV1(
        REVIEWED_MANIFEST_SHA256_V1,
        tuple(ModelRuntimeArtifactTrustV1(path, media)
              for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)),
        tuple(ModelRuntimeProtectedSourceTrustV1(*row) for row in REVIEWED_SOURCES_V1),
    )


def strict(data: bytes):
    def pairs(rows):
        out = {}
        for key, value in rows:
            if key in out: raise ValueError("duplicate key")
            out[key] = value
        return out
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def mutate(bundle, path, value):
    return MappingProxyType({p: (value if p == path else bundle[p]) for p in REQUIRED_RELATIVE_PATHS_V1})


def test_slice10_packet_exists_as_exact_closed_ordered_set():
    observed = tuple(sorted(p.relative_to(GOLDEN).as_posix() for p in GOLDEN.rglob("*") if p.is_file()))
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS_V1))


def test_slice10_author_rebuilds_twice_exactly_without_touching_goldens(tmp_path):
    before = {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
              for p in REQUIRED_RELATIVE_PATHS_V1}
    first = build_model_runtime_evidence_observations_v1(ROOT, tmp_path / "first")
    second = build_model_runtime_evidence_observations_v1(ROOT, tmp_path / "second")
    assert type(first) is MappingProxyType and type(second) is MappingProxyType
    assert tuple(first) == ARTIFACT_PATHS_V1 == tuple(second)
    assert dict(first) == dict(second)
    reviewed = read_model_runtime_evidence_bundle_v1(GOLDEN)
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS_V1)
    assert build_model_runtime_evidence_manifest_v1(first, ROOT) == reviewed["manifest-v1.json"]
    assert validate_model_runtime_evidence_bundle_v1(reviewed, ROOT, trust())
    assert before == {p: ((GOLDEN / p).read_bytes(), (GOLDEN / p).stat().st_mtime_ns)
                      for p in REQUIRED_RELATIVE_PATHS_V1}
    with pytest.raises(FrozenInstanceError):
        trust().manifest_sha256 = "0" * 64  # type: ignore[misc]


def test_slice10_manifest_requires_external_exact_trust_and_production_closure():
    bundle = read_model_runtime_evidence_bundle_v1(GOLDEN)
    manifest = strict(bundle["manifest-v1.json"])
    assert manifest["schema"] == "relativity.model-runtime-reviewed-evidence-manifest/v1"
    assert manifest["status"] == manifest["review_state"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert hashlib.sha256(bundle["manifest-v1.json"]).hexdigest() == REVIEWED_MANIFEST_SHA256_V1
    assert [(x["path"], x["media_type"]) for x in manifest["artifacts"]] == list(zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1))
    assert [(x["path"], x["sha256"]) for x in manifest["protected_sources"]] == list(REVIEWED_SOURCES_V1)
    assert derive_model_runtime_production_source_closure_v1(ROOT) == tuple(path for path, _ in REVIEWED_SOURCES_V1)
    assert "src/relativity_kernel_dsl/__init__.py" in tuple(path for path, _ in REVIEWED_SOURCES_V1)
    assert manifest["trust"] == {
        "authentication": False, "caller_supplied": True,
        "closed_ordered_artifact_set": True, "input_only_validation": True,
        "provenance": False, "self_sealed_integrity": False,
        "sha256_substitution_integrity_only": True,
        "validation_backend_dispatch": False, "validation_native_allocation": False,
        "validation_package_payload": False, "validation_provider_invocation": False,
        "validation_rebuild": False, "validation_subprocess": False,
    }


def test_slice10_substantive_packet_covers_exact_runtime_semantics():
    bundle = read_model_runtime_evidence_bundle_v1(GOLDEN)
    registry = strict(bundle["registry/profiles-v1.json"])
    package = strict(bundle["package/recipe-manifest-hashes-v1.json"])
    vectors = strict(bundle["semantics/tokenizer-greedy-v1.json"])
    load = strict(bundle["runtime/load-generations-v1.json"])
    prefill = strict(bundle["numerics/two-layer-prefill-v1.json"])
    decode = strict(bundle["numerics/cached-decode-v1.json"])
    transactions = strict(bundle["runtime/transaction-matrix-v1.json"])
    multi = strict(bundle["runtime/multisession-v1.json"])
    ownership = strict(bundle["resource/ownership-v1.json"])
    graph = strict(bundle["resource/graphs-ledger-telemetry-v1.json"])
    diagnostics = strict(bundle["diagnostics-v1.json"])
    full_suite = strict(bundle["verification/full-suite-v1.json"])
    identities = strict(bundle["protected/identities-v1.json"])
    manifest = strict(bundle["manifest-v1.json"])

    assert [row["support_status"] for row in registry["entries"]] == ["IMPLEMENTED_FIXTURE_ONLY", "UNSUPPORTED_METADATA_ONLY"]
    assert package["redistribution"] == "NO_REDISTRIBUTION_TEST_FIXTURE"
    assert package["package_sha256"] == "0fc51a6df9220841272384c5120dcbdae171068c4b2cd35e44002fb73d921c66"
    assert package["payload_bytes"] == 15552 and len(package["tensors"]) == 29
    assert sum(row["alias_of"] is None for row in package["tensors"]) == 28
    assert package["tensors"][-1]["alias_of"] == "transformer.wte.weight"
    assert vectors["tokenizer_vectors"] and vectors["greedy_vectors"]
    assert load["atomic_publication"] and load["generation_monotonic_nonreused"]
    assert prefill["layers"] == 2 and prefill["prompt"] == [256, 65, 0, 200, 7, 9, 10, 257]
    assert prefill["checkpoint_count"] == 32 and prefill["all_logits_recorded"]
    assert prefill["causal_prefix_invariance"] and prefill["max_abs"] == prefill["max_rel"] == 0.0
    assert decode["cached_decode_does_not_call_full_candidate_prefill"]
    assert decode["full_recompute_parity"] and decode["max_abs"] == decode["max_rel"] == 0.0
    assert {row["outcome"] for row in transactions["rows"]} == {"SUCCESS", "CANCELLED", "FAILED_CLEAN", "POISONED", "CLOSED"}
    assert multi["logical_weight_sharing"] and multi["mutable_state_isolation"]
    assert not any(multi[key] for key in ("physical_single_copy", "uma", "zero_copy", "memory_savings"))
    assert ownership["resource_model_v1_sha256"] == "23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011"
    assert ownership["preserved_stopped_negative"] and ownership["lifetime_matrix"]["persistent_session"] == "ARENA+ModelSessionOwnershipV1"
    assert ownership["states"] == ["OPEN", "POISONED", "CLOSED"]
    assert ownership["staging_lifetime"] == "GRAPH" and ownership["empty_views_allocation_free"]
    assert graph["four_stage_graphs"] == ["PREFILL", "DECODE_ONE"] and graph["alias_mutation_evidenced"]
    assert graph["telemetry"]["physical_bytes"] is graph["telemetry"]["rss_bytes"] is None
    assert diagnostics["codes"] == [*(f"MR{i:03d}" for i in range(1, 14)), *(f"MSO{i:03d}" for i in range(1, 17))]
    assert full_suite == {
        "command_environment": {"PYTHONHASHSEED": "random", "PYTHONPATH": "src",
                                "PYTHONDONTWRITEBYTECODE": "1", "warnings": "error"},
        "duration_seconds": 867.73, "exit_code": 0,
        "historical_correction_preserved": "5049 passed, 54 skipped, 3 harness-import failures; targeted explicit-PYTHONPATH replay 3 passed",
        "passed": 5052, "schema": "relativity.model-runtime-full-suite-verification/v1",
        "skipped": 54, "skip_scope": "explicit SDL3/Metal capability skips",
        "supersedes_harness_import_result": True,
    }
    assert identities["production_sources"] == manifest["protected_sources"]
    assert set(identities["protected_prior_gates"]) == {"tensor_ir_v1", "resource_model_v1", "execution_graph_v1", "layout_ir_v1"}


def test_slice10_stores_no_redistributable_package_or_weight_payload():
    bundle = read_model_runtime_evidence_bundle_v1(GOLDEN)
    package = strict(bundle["package/recipe-manifest-hashes-v1.json"])
    forbidden = {"package_bytes", "payload", "payload_hex", "data_le_hex", "weight_bytes", "weights"}
    assert not forbidden.intersection(package)
    assert all(not forbidden.intersection(row) for row in package["tensors"])
    assert all(not path.endswith((".bin", ".rmpkg", ".safetensors", ".pt", ".pth")) for path in bundle)
    total = sum(len(data) for path, data in bundle.items() if path != "manifest-v1.json")
    assert total > package["payload_bytes"]  # evidence may be large, but is not concatenated weights
    concatenated_hashes = {hashlib.sha256(b"".join(bundle[p] for p in bundle if p != "manifest-v1.json")).hexdigest()}
    assert package["package_sha256"] not in concatenated_hashes


def test_slice10_future_templates_are_exact_false_predecessor_chain():
    bundle = read_model_runtime_evidence_bundle_v1(GOLDEN)
    schema = strict(bundle["future/schema-v1.json"])
    assert schema["gates"] == list(FUTURE_GATES_V1)
    assert schema["trust_binding"] == "exact-caller-trust+ordered-predecessor-bytes"
    assert schema["memory_claim_requires"] == ["requested_bytes", "physical_bytes", "rss_bytes", "resident_bytes", "copy_bytes"]
    predecessor = "PASS_MODELRUNTIME_V1_WINDOWS_TINY_FIXTURE_REFERENCE_SESSION_JOIN"
    predecessor_bytes = bundle["gate/candidate-v1.json"]
    for gate in FUTURE_GATES_V1:
        packet = strict(bundle[f"future/templates/{gate}.json"])
        assert packet == {
            "claim_satisfied": False, "environment": None, "errors": None,
            "gate": gate, "observations": None, "predecessor": predecessor,
            "predecessor_packet_sha256": hashlib.sha256(predecessor_bytes).hexdigest(),
            "schema": "relativity.model-runtime-future-gate/v1", "status": "NOT_RUN",
        }
        assert validate_future_model_runtime_packet_v1(MappingProxyType({"packet": bundle[f"future/templates/{gate}.json"]}), trust(), bundle) is False
        predecessor, predecessor_bytes = gate, bundle[f"future/templates/{gate}.json"]


@pytest.mark.parametrize("attack", (
    "missing", "extra", "reorder", "mutable", "manifest", "status", "claim",
    "tolerance", "semantic", "ownership", "ledger", "physical", "media", "source",
))
def test_slice10_rejects_inventory_reseal_semantic_and_false_claim_attacks(attack, tmp_path):
    original = read_model_runtime_evidence_bundle_v1(GOLDEN)
    candidate, reviewed, root = original, trust(), ROOT
    if attack == "missing": candidate = MappingProxyType({p: original[p] for p in REQUIRED_RELATIVE_PATHS_V1[:-1]})
    elif attack == "extra": candidate = MappingProxyType({**dict(original), "extra": b"x"})
    elif attack == "reorder": candidate = MappingProxyType({p: original[p] for p in reversed(REQUIRED_RELATIVE_PATHS_V1)})
    elif attack == "mutable": candidate = dict(original)
    elif attack == "manifest": reviewed = replace(reviewed, manifest_sha256="0" * 64)
    elif attack == "media": reviewed = replace(reviewed, artifacts=(replace(reviewed.artifacts[0], media_type="x/fake"), *reviewed.artifacts[1:]))
    elif attack == "source":
        root = tmp_path / "repo"
        for path, _ in REVIEWED_SOURCES_V1:
            target = root / path; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT / path).read_bytes())
        path = REVIEWED_SOURCES_V1[-1][0]; (root / path).write_bytes((root / path).read_bytes() + b"\n# substitution\n")
    else:
        path = {"status":"manifest-v1.json", "claim":"nonclaims-v1.json", "tolerance":"numerics/two-layer-prefill-v1.json",
                "semantic":"numerics/cached-decode-v1.json", "ownership":"resource/ownership-v1.json",
                "ledger":"resource/graphs-ledger-telemetry-v1.json", "physical":"runtime/multisession-v1.json"}[attack]
        value = strict(original[path])
        if attack == "status": value["status"] = "PASS"
        elif attack == "claim": value["claims"]["production"] = True
        elif attack == "tolerance": value["tolerance"]["abs"] = 1.0
        elif attack == "semantic": value["full_recompute_parity"] = False
        elif attack == "ownership": value["staging_lifetime"] = "ARENA"
        elif attack == "ledger": value["telemetry"]["successes"] += 1
        else: value["physical_single_copy"] = True
        candidate = mutate(original, path, canonical_json_bytes_v1(value))
    with pytest.raises((ModelRuntimeEvidenceErrorV1, TypeError, ValueError, OSError)):
        validate_model_runtime_evidence_bundle_v1(candidate, root, reviewed)


def test_slice10_validation_is_input_only_no_rebuild_generator_provider_subprocess_backend_or_allocation(monkeypatch):
    import subprocess
    import relativity_kernel_dsl.model_runtime_evidence_v1 as evidence
    forbidden = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("forbidden input-only side effect"))
    monkeypatch.setattr(evidence, "build_model_runtime_evidence_observations_v1", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for name in ("generate_tiny_model_package_v1", "RecordingModelProviderV1", "dispatch", "allocate", "native"):
        monkeypatch.setattr(evidence, name, forbidden, raising=False)
    assert validate_model_runtime_evidence_bundle_v1(read_model_runtime_evidence_bundle_v1(GOLDEN), ROOT, trust())
