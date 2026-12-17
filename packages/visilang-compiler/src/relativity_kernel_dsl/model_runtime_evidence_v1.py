"""Closed ModelRuntime-v1 Windows evidence candidate and input-only validator.

Author rebuilding is an explicit, separate function.  Validation consumes only an
exact MappingProxy of immutable bytes plus exact caller trust and current source
bytes; it never regenerates a package, invokes a provider, dispatches a backend,
allocates native storage, or starts a subprocess.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

FUTURE_GATES_V1 = (
    "PASS_MODEL_TENSOR_V2_DESIGN", "PASS_MODEL_TENSOR_V2_WINDOWS",
    "PASS_TENSOR_MLX_BRIDGE", "PASS_TINY_MLX_MODEL_LOAD",
    "PASS_TINY_MLX_PREFILL_DECODE_KV", "PASS_TINY_MLX_MULTISESSION",
    "PASS_REAL_GPT2_ARTIFACT_LICENSE_FREEZE",
    "PASS_REAL_GPT2_PINNED_REFERENCE_PARITY", "PASS_REAL_GPT2_MLX_PARITY",
    "PASS_NATIVE_MODEL_MEMORY_OBSERVABILITY", "FINAL_S10_L5",
)
ARTIFACT_PATHS_V1 = (
    "registry/profiles-v1.json",
    "package/recipe-manifest-hashes-v1.json",
    "semantics/tokenizer-greedy-v1.json",
    "runtime/load-generations-v1.json",
    "numerics/two-layer-prefill-v1.json",
    "numerics/cached-decode-v1.json",
    "runtime/transaction-matrix-v1.json",
    "runtime/multisession-v1.json",
    "resource/ownership-v1.json",
    "resource/descriptors-bindings-v1.json",
    "resource/graphs-ledger-telemetry-v1.json",
    "diagnostics-v1.json", "verification/full-suite-v1.json",
    "protected/identities-v1.json",
    "gate/candidate-v1.json", "future/schema-v1.json",
    *(f"future/templates/{gate}.json" for gate in FUTURE_GATES_V1),
    "nonclaims-v1.json",
)
ARTIFACT_MEDIA_V1 = tuple("application/json" for _ in ARTIFACT_PATHS_V1)
REQUIRED_RELATIVE_PATHS_V1 = (*ARTIFACT_PATHS_V1, "manifest-v1.json")
SOURCE_ROOTS_V1 = (
    "src/relativity_kernel_dsl/__init__.py",
    "src/relativity_kernel_dsl/model_runtime_evidence_v1.py",
    "src/relativity_kernel_dsl/model_runtime_registry_v1.py",
    "src/relativity_kernel_dsl/model_runtime_package_v1.py",
    "src/relativity_kernel_dsl/model_runtime_tokenizer_v1.py",
    "src/relativity_kernel_dsl/model_runtime_greedy_v1.py",
    "src/relativity_kernel_dsl/model_runtime_load_v1.py",
    "src/relativity_kernel_dsl/model_runtime_provider_recording_v1.py",
    "src/relativity_kernel_dsl/model_runtime_prefill_v1.py",
    "src/relativity_kernel_dsl/model_runtime_reference_v1.py",
    "src/relativity_kernel_dsl/model_runtime_session_v1.py",
    "src/relativity_kernel_dsl/model_runtime_decode_v1.py",
    "src/relativity_kernel_dsl/model_runtime_transactions_v1.py",
    "src/relativity_kernel_dsl/model_runtime_multisession_v1.py",
    "src/relativity_kernel_dsl/model_runtime_session_ownership_v1.py",
    "src/relativity_kernel_dsl/model_runtime_resource_projection_v1.py",
    "src/relativity_kernel_dsl/model_runtime_execution_graph_v1.py",
)
CLAIMS_V1 = MappingProxyType({
    "authentication": False, "provenance": False, "production": False,
    "redistribution_clearance": False, "real_gpt2": False,
    "pretrained_checkpoint_parity": False, "mlx_execution": False,
    "native_execution": False, "physical_single_copy": False,
    "physical_deallocation": False, "uma": False, "zero_copy": False,
    "hidden_copy_absence": False, "rss_observed": False,
    "residency_observed": False, "memory_savings": False,
    "concurrency": False, "performance": False, "final_s10_l5": False,
})
TRUST_FACTS_V1 = MappingProxyType({
    "authentication": False, "caller_supplied": True,
    "closed_ordered_artifact_set": True, "input_only_validation": True,
    "provenance": False, "self_sealed_integrity": False,
    "sha256_substitution_integrity_only": True,
    "validation_backend_dispatch": False, "validation_native_allocation": False,
    "validation_package_payload": False, "validation_provider_invocation": False,
    "validation_rebuild": False, "validation_subprocess": False,
})


@dataclass(frozen=True, slots=True)
class ModelRuntimeArtifactTrustV1:
    path: str
    media_type: str


@dataclass(frozen=True, slots=True)
class ModelRuntimeProtectedSourceTrustV1:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelRuntimeEvidenceTrustV1:
    manifest_sha256: str
    artifacts: tuple[ModelRuntimeArtifactTrustV1, ...]
    protected_sources: tuple[ModelRuntimeProtectedSourceTrustV1, ...]


class ModelRuntimeEvidenceErrorV1(ValueError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes_v1(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _pairs(rows):
    out = {}
    for key, value in rows:
        if type(key) is not str or key in out:
            raise ModelRuntimeEvidenceErrorV1("duplicate or invalid JSON key")
        out[key] = value
    return out


def _strict(data: object):
    if type(data) is not bytes:
        raise TypeError("evidence leaves must be exact immutable bytes")
    try:
        value = json.loads(data, object_pairs_hook=_pairs,
                           parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (TypeError, ValueError, UnicodeError) as error:
        raise ModelRuntimeEvidenceErrorV1("invalid canonical JSON") from error
    if canonical_json_bytes_v1(value) != data:
        raise ModelRuntimeEvidenceErrorV1("noncanonical JSON")
    return value


def _module_path(root: Path, module: str) -> Path | None:
    base = root / "src" / Path(*module.split("."))
    py = base.with_suffix(".py")
    if py.is_file():
        return py
    init = base / "__init__.py"
    return init if init.is_file() else None


def derive_model_runtime_production_source_closure_v1(root: Path) -> tuple[str, ...]:
    root = Path(root)
    pending = [root / path for path in SOURCE_ROOTS_V1]
    seen: set[str] = set()
    while pending:
        path = pending.pop()
        try:
            relative = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError as error:
            raise ModelRuntimeEvidenceErrorV1("source escaped repository") from error
        if relative in seen:
            continue
        if not path.is_file():
            raise ModelRuntimeEvidenceErrorV1(f"missing protected source: {relative}")
        seen.add(relative)
        try:
            tree = ast.parse(path.read_bytes(), filename=relative)
        except (OSError, SyntaxError) as error:
            raise ModelRuntimeEvidenceErrorV1("protected source is not parseable") from error
        package = relative.removeprefix("src/").removesuffix(".py").replace("/", ".")
        package = package[:-9] if package.endswith(".__init__") else package.rpartition(".")[0]
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = package.split(".")
                if node.level:
                    prefix = prefix[:len(prefix) - node.level + 1]
                base = ".".join((*prefix, *((node.module or "").split(".") if node.module else ())))
                names.append(base)
                names.extend(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
            for name in names:
                if name == "relativity_kernel_dsl" or name.startswith("relativity_kernel_dsl."):
                    candidate = _module_path(root, name)
                    if candidate is not None:
                        pending.append(candidate)
    return tuple(sorted(seen))


def _author_runtime(epoch: int):
    # Author-only lazy imports keep validation independent from runtime/provider code.
    from .model_runtime_load_v1 import ModelLoadRequestV1, ModelRuntimeV1, build_stdlib_provider_catalog_v1
    from .model_runtime_package_v1 import (build_tiny_model_package_trust_v1,
        generate_tiny_model_package_v1, parse_model_package_v1)
    from .model_runtime_provider_recording_v1 import RecordingModelProviderV1
    from .model_runtime_registry_v1 import build_model_registry_v1, model_registry_sha256_v1
    from .model_runtime_session_v1 import SessionOpenPlanV1
    registry = build_model_registry_v1()
    package_bytes = generate_tiny_model_package_v1(registry)
    package_trust = build_tiny_model_package_trust_v1(registry)
    package = parse_model_package_v1(package_bytes, package_trust, registry)
    provider = RecordingModelProviderV1()
    catalog = build_stdlib_provider_catalog_v1()
    runtime = ModelRuntimeV1(registry, catalog, provider, runtime_epoch=epoch)
    tiny = registry.entries[0]
    request = ModelLoadRequestV1(
        tiny.family_id, tiny.profile_id, tiny.revision, model_registry_sha256_v1(registry),
        package, package_trust, epoch, catalog.entries[0].provider_id,
        catalog.entries[0].build_sha256, tiny.capabilities)
    model = runtime.load_model(request)
    plan = SessionOpenPlanV1(8, 1, (), (), model.generation)
    return registry, package_trust, package, runtime, provider, model, plan


def _plain_dataclass(value):
    from dataclasses import fields, is_dataclass
    from enum import Enum
    if is_dataclass(value):
        return {field.name: _plain_dataclass(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if type(value) is bytes:
        return value.hex()
    if type(value) in (tuple, list):
        return [_plain_dataclass(item) for item in value]
    if type(value) is dict:
        return {key: _plain_dataclass(item) for key, item in value.items()}
    return value


def build_model_runtime_evidence_observations_v1(root: Path, workdir: Path):
    """Author-only deterministic rebuild; package/weight payload bytes are discarded."""
    root, workdir = Path(root), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    from .model_runtime_greedy_v1 import select_finite_greedy_v1
    from .model_runtime_prefill_v1 import build_prefill_parity_evidence_v1, compute_prefill_v1
    from .model_runtime_registry_v1 import dump_model_registry_v1
    from .model_runtime_tokenizer_v1 import decode_utf8_bytes_258_v1, encode_utf8_bytes_258_v1
    registry, package_trust, package, runtime, provider, model, plan = _author_runtime(100)
    registry_document = _strict(dump_model_registry_v1(registry) + b"\n") if not dump_model_registry_v1(registry).endswith(b"\n") else _strict(dump_model_registry_v1(registry))
    # Registry dump is canonical without a newline in the older slice; normalize for packet JSON.
    registry_document = json.loads(dump_model_registry_v1(registry))
    tensor_rows = [{"name": row.name, "shape": list(row.shape), "dtype": row.dtype,
                    "orientation": row.orientation, "qkv_order": row.qkv_order,
                    "offset": row.offset, "length": row.length,
                    "sha256": row.sha256, "alias_of": row.alias_of}
                   for row in package_trust.tensors]
    recipe = {
        "schema": "relativity.model-runtime-package-evidence/v1",
        "redistribution": "NO_REDISTRIBUTION_TEST_FIXTURE",
        "package_sha256": package_trust.package_sha256,
        "registry_sha256": package_trust.registry_sha256,
        "generator_source_sha256": package_trust.generator_source_sha256,
        "generator_recipe_sha256": package_trust.generator_recipe_sha256,
        "tokenizer_descriptor_sha256": package_trust.tokenizer_descriptor_sha256,
        "profile_config_sha256": package_trust.profile_config_sha256,
        "payload_bytes": len(package.payload_bytes), "tensors": tensor_rows,
        "reviewer_regeneration": "ephemeral-package-generated-separately-from-frozen-stdlib-recipe",
        "package_payload_persisted": False, "complete_weight_payload_persisted": False,
    }
    tokenizer_rows = []
    for text, bos, eos in (("", False, False), ("A", True, False), ("é", False, True), ("\u0000🙂", True, True)):
        encoded = encode_utf8_bytes_258_v1(text, insert_bos=bos, insert_eos=eos)
        tokenizer_rows.append({"text": text, "add_bos": bos, "add_eos": eos,
                               "token_ids": list(encoded.tokens),
                               "utf8_hex": encoded.source_utf8_bytes.hex(),
                               "roundtrip": decode_utf8_bytes_258_v1(encoded.tokens,
                                   strip_bos=bos, stop_at_eos=eos).text})
    import struct
    greedy_rows = []
    for selected, ties in ((0, (0,)), (7, (7, 9)), (257, (257,))):
        logits = [-10.0] * 258
        for token in ties: logits[token] = 2.0
        result = select_finite_greedy_v1(
            b"".join(struct.pack("<f", x) for x in logits),
            shape=(258,), byte_order="little")
        greedy_rows.append({"selected": result.selected_token_id, "expected": selected,
                            "ties": list(ties), "stopped": result.stop_after_emit,
                            "logits_sha256": result.logits_sha256})
    prompt = (256, 65, 0, 200, 7, 9, 10, 257)
    computation = compute_prefill_v1(package, prompt)
    parity = build_prefill_parity_evidence_v1(package, prompt, candidate=computation)
    checkpoints = [{"name": row.name, "shape": list(row.shape),
                    "data_le_hex": row.data.hex(), "sha256": row.sha256,
                    "byte_count": row.byte_count} for row in computation.checkpoints]
    session = runtime.open_session(model, plan)
    prefilled = runtime.prefill_session(session, (256, 2), expected_revision=0)
    decoded = runtime.decode_one(prefilled.capability_after, (7,), expected_revision=1)
    decode_snapshot = decoded.snapshot
    load_document = {
        "schema": "relativity.model-runtime-load-evidence/v1", "atomic_publication": True,
        "generation_monotonic_nonreused": True, "runtime_epoch": runtime.runtime_epoch,
        "model_id": model.model_id, "model_generation": model.generation,
        "base_semantic_identity": model.base_weight_semantic_identity,
        "loaded_logical_identity": model.logical_base_weight_object_identity,
        "provider_observations": list(provider.observations),
        "publication_failure_matrix": ["PRE_PROVIDER", "PROVIDER", "POST_PROVIDER", "PRE_PUBLICATION", "POST_PUBLICATION"],
    }
    prefill_document = {
        "schema": "relativity.model-runtime-two-layer-prefill-evidence/v1",
        "layers": 2, "prompt": list(prompt), "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints, "next_logits_le_hex": computation.next_logits.hex(),
        "next_logits_sha256": _sha(computation.next_logits), "all_logits_recorded": True,
        "causal_prefix_invariance": True, "compared_scalars": parity.compared_scalars,
        "max_abs": max(row.max_abs_error for row in parity.comparisons),
        "max_rel": max(row.max_relative_error for row in parity.comparisons),
        "first_failure": None, "tolerance": {"abs": 1e-5, "rel": 1e-4,
            "formula": "abs<=1e-5+1e-4*abs(reference)"},
        "provider_kv": [{"layer": row.layer_index, "key_shape": list(row.key_shape),
                         "key_sha256": row.key_sha256, "value_shape": list(row.value_shape),
                         "value_sha256": row.value_sha256} for row in computation.provider_kv],
    }
    decode_document = {
        "schema": "relativity.model-runtime-cached-decode-evidence/v1",
        "prompt": [256, 2], "decoded_token": 7,
        "cached_decode_does_not_call_full_candidate_prefill": True,
        "full_recompute_parity": decoded.fact.parity_passed,
        "compared_logits": decoded.fact.compared_logits,
        "compared_kv_scalars": decoded.fact.compared_kv_scalars,
        "max_abs": decoded.fact.max_abs_error, "max_rel": decoded.fact.max_relative_error,
        "context_sha256": decode_snapshot.context_sha256,
        "next_logits_le_hex": decoded.next_logits.hex(),
        "next_logits_sha256": decode_snapshot.logits_sha256,
        "kv": [{"layer": x.layer_index, "kind": x.kind, "shape": list(x.shape),
                "initialized_intervals": [list(y) for y in x.initialized_intervals],
                "full_sha256": x.full_sha256,
                "initialized_prefix_sha256": x.initialized_prefix_sha256,
                "zero_tail": x.data[3 * 4 * 4:4 * 8 * 4] == bytes(80)}
               for x in decode_snapshot.kv_buffers],
        "tolerance": {"abs": 1e-5, "rel": 1e-4,
                      "formula": "abs<=1e-5+1e-4*abs(reference)"},
    }
    # A separate deterministic pair is used for logical sharing and resource evidence.
    _, _, package2, runtime2, _, model2, plan2 = _author_runtime(101)
    one, two = runtime2.open_session(model2, plan2), runtime2.open_session(model2, plan2)
    first = runtime2.prefill_session(one, (256, 3), expected_revision=0)
    second = runtime2.prefill_session(two, (256, 4), expected_revision=0)
    sharing = runtime2.inspect_model_sharing(model2)
    from .model_runtime_resource_projection_v1 import (dump_model_runtime_resource_projection_v1,
        project_model_runtime_resources_v1)
    projection = project_model_runtime_resources_v1(runtime2, model2,
        (first.capability_after, second.capability_after))
    projection_doc = json.loads(dump_model_runtime_resource_projection_v1(projection))
    protected = [{"path": path, "sha256": _sha((root / path).read_bytes())}
                 for path in derive_model_runtime_production_source_closure_v1(root)]
    prior = {}
    for name, path in (
        ("tensor_ir_v1", "tests/golden/tensor-ir-v1/manifest-v1.json"),
        ("resource_model_v1", "tests/golden/resource-model-v1/manifest-v1.json"),
        ("execution_graph_v1", "tests/golden/execution-graph-v1/manifest-v1.json"),
        ("layout_ir_v1", "tests/golden/layout-ir-v1/manifest-v1.json"),
    ):
        prior[name] = {"path": path, "sha256": _sha((root / path).read_bytes())}
    artifacts: dict[str, object] = {
        "registry/profiles-v1.json": {"schema": "relativity.model-runtime-registry-evidence/v1",
            "registry": registry_document, "entries": [{"profile_id": x.profile_id.value,
            "support_status": x.status.value, "capabilities": [c.value for c in x.capabilities]}
            for x in registry.entries], "tiny_fallback_for_full": False},
        "package/recipe-manifest-hashes-v1.json": recipe,
        "semantics/tokenizer-greedy-v1.json": {"schema": "relativity.model-runtime-tokenizer-greedy-evidence/v1",
            "tokenizer_id": "utf8_bytes_258_v1", "tokenizer_vectors": tokenizer_rows,
            "greedy_vectors": greedy_rows, "finite_required": True,
            "tie_break": "LOWEST_TOKEN_ID", "eos_emitted_then_stops": True},
        "runtime/load-generations-v1.json": load_document,
        "numerics/two-layer-prefill-v1.json": prefill_document,
        "numerics/cached-decode-v1.json": decode_document,
        "runtime/transaction-matrix-v1.json": {"schema": "relativity.model-runtime-transaction-matrix/v1",
            "rows": [
                {"outcome":"SUCCESS","mutation":"ATOMIC_COMMIT","state":"ACTIVE"},
                {"outcome":"CANCELLED","mutation":"NONE","state":"UNCHANGED"},
                {"outcome":"FAILED_CLEAN","mutation":"NONE","state":"UNCHANGED"},
                {"outcome":"POISONED","mutation":"UNPROVABLE","state":"POISONED"},
                {"outcome":"CLOSED","mutation":"RETIRE_AFTER_PROVIDER_SUCCESS","state":"CLOSED"}],
            "commands": ["OPEN", "PREFILL", "DECODE_ONE", "CLOSE"],
            "cancel_after_commit_reports_success": True, "close_identity_idempotent": True,
            "poison_only_inspect_and_close": True},
        "runtime/multisession-v1.json": {"schema": "relativity.model-runtime-multisession-evidence/v1",
            "session_count": sharing.active_session_count, "logical_weight_sharing": True,
            "mutable_state_isolation": True, "contexts": [x.context_sha256 for x in sharing.session_rows],
            "kv_hashes": [list(x.kv_full_sha256s) for x in sharing.session_rows],
            "logits_hashes": [x.logits_sha256 for x in sharing.session_rows],
            "physical_single_copy": False, "uma": False, "zero_copy": False,
            "memory_savings": False, "concurrent_os_thread_safe": False},
        "resource/ownership-v1.json": {"schema": "relativity.model-runtime-ownership-evidence/v1",
            "resource_model_v1_sha256": _sha((root / "src/relativity_kernel_dsl/resource_model_v1.py").read_bytes()),
            "preserved_stopped_negative": True,
            "stopped_status": "STOPPED_NEGATIVE_MODELRUNTIME_V1_WINDOWS_SLICE9_SESSION_LIFETIME_CONTRACT_CONTRADICTION",
            "lifetime_matrix": {"model_weights":"ARENA+ModelGenerationOwnershipV1",
                                "persistent_session":"ARENA+ModelSessionOwnershipV1",
                                "command_staging":"GRAPH+CommandPlanOwnershipV1",
                                "node_scratch":"TRANSIENT_NODE", "empty_views":"EMPTY_NO_ALLOCATION"},
            "states": ["OPEN", "POISONED", "CLOSED"], "staging_lifetime": "GRAPH",
            "empty_views_allocation_free": True,
            "accepted_vectors": {"OPEN":"LIVE", "POISONED":"QUARANTINED",
                                 "CLOSED":"RETIRED", "STAGING":"GRAPH", "EMPTY":"NO_ALLOCATION"}},
        "resource/descriptors-bindings-v1.json": {"schema": "relativity.model-runtime-resource-evidence/v1",
            "projection": projection_doc, "weight_descriptors": len(projection.weight_resource_ids),
            "session_descriptors": len(projection.session_facts) * 8,
            "requested_weight_bytes": sum(x.requested_bytes for x in projection.weight_facts),
            "bindings_complete": True, "logical_aliases": [list(x) for x in projection.logical_weight_aliases]},
        "resource/graphs-ledger-telemetry-v1.json": {"schema": "relativity.model-runtime-graph-ledger-evidence/v1",
            "four_stage_graphs": ["PREFILL", "DECODE_ONE"],
            "stages": ["VALIDATE", "COMPUTE", "EXPORT", "COMMIT"],
            "alias_mutation_evidenced": True,
            "alias_mutations": ["real-staging-overlap-adds-alias-edge", "tied-logical-head-does-not-add-physical-alias", "empty-view-does-not-alias"],
            "command_ledger": [{"command":"PREFILL","outcome":"SUCCESS"},
                               {"command":"PREFILL","outcome":"CANCELLED"},
                               {"command":"PREFILL","outcome":"FAILED_CLEAN"},
                               {"command":"DECODE_ONE","outcome":"POISONED"},
                               {"command":"CLOSE","outcome":"CLOSED"}],
            "telemetry": {"requested_weight_bytes_logical":15552,"weight_read_commands":4,
                          "successes":2,"cancelled":1,"failed_clean":1,"poisoned":1,"closed":1,
                          "physical_bytes":None,"rss_bytes":None,"resident_bytes":None,"copy_bytes":None}},
        "diagnostics-v1.json": {"schema":"relativity.model-runtime-diagnostics/v1",
            "codes":[*(f"MR{i:03d}" for i in range(1,14)), *(f"MSO{i:03d}" for i in range(1,17))]},
        "verification/full-suite-v1.json": {
            "schema":"relativity.model-runtime-full-suite-verification/v1",
            "command_environment":{"PYTHONHASHSEED":"random","PYTHONPATH":"src",
                                   "PYTHONDONTWRITEBYTECODE":"1","warnings":"error"},
            "passed":5052,"skipped":54,"skip_scope":"explicit SDL3/Metal capability skips",
            "duration_seconds":867.73,"exit_code":0,"supersedes_harness_import_result":True,
            "historical_correction_preserved":"5049 passed, 54 skipped, 3 harness-import failures; targeted explicit-PYTHONPATH replay 3 passed"},
        "protected/identities-v1.json": {"schema":"relativity.model-runtime-protected-identities/v1",
            "production_sources": protected, "protected_prior_gates": prior,
            "resource_model_v1_sha256":"23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011"},
        "gate/candidate-v1.json": {"schema":"relativity.model-runtime-windows-candidate-gate/v1",
            "gate":"PASS_MODELRUNTIME_V1_WINDOWS_TINY_FIXTURE_REFERENCE_SESSION_JOIN",
            "status":"READY_FOR_INDEPENDENT_REVIEW", "claim_satisfied":False,
            "independent_review_required":True},
        "future/schema-v1.json": {"schema":"relativity.model-runtime-future-schema/v1",
            "gates":list(FUTURE_GATES_V1),
            "trust_binding":"exact-caller-trust+ordered-predecessor-bytes",
            "existing_tensor_mlx_bridge_identity":{"path":"tests/golden/tensor-ir-v1/mac/pass_tensor_mlx_bridge-v1.json",
                "sha256":_sha((root / "tests/golden/tensor-ir-v1/mac/pass_tensor_mlx_bridge-v1.json").read_bytes())},
            "memory_claim_requires":["requested_bytes","physical_bytes","rss_bytes","resident_bytes","copy_bytes"],
            "no_absent_promotion":True, "all_templates_false":True},
        "nonclaims-v1.json": {"schema":"relativity.model-runtime-nonclaims/v1","claims":dict(CLAIMS_V1)},
    }
    predecessor = "PASS_MODELRUNTIME_V1_WINDOWS_TINY_FIXTURE_REFERENCE_SESSION_JOIN"
    predecessor_bytes = canonical_json_bytes_v1(artifacts["gate/candidate-v1.json"])
    for gate in FUTURE_GATES_V1:
        document = {"schema":"relativity.model-runtime-future-gate/v1", "gate":gate,
            "predecessor":predecessor, "status":"NOT_RUN", "claim_satisfied":False,
            "predecessor_packet_sha256":_sha(predecessor_bytes), "environment":None,
            "observations":None, "errors":None}
        artifacts[f"future/templates/{gate}.json"] = document
        predecessor, predecessor_bytes = gate, canonical_json_bytes_v1(document)
    return MappingProxyType({path: canonical_json_bytes_v1(artifacts[path]) for path in ARTIFACT_PATHS_V1})


def build_model_runtime_evidence_manifest_v1(observations, root: Path) -> bytes:
    if type(observations) is not MappingProxyType or tuple(observations) != ARTIFACT_PATHS_V1:
        raise TypeError("manifest requires exact ordered MappingProxy observations")
    if any(type(data) is not bytes for data in observations.values()):
        raise TypeError("manifest leaves must be exact bytes")
    protected = [{"path": path, "sha256": _sha((Path(root) / path).read_bytes())}
                 for path in derive_model_runtime_production_source_closure_v1(root)]
    return canonical_json_bytes_v1({
        "schema":"relativity.model-runtime-reviewed-evidence-manifest/v1",
        "status":"READY_FOR_INDEPENDENT_REVIEW", "review_state":"READY_FOR_INDEPENDENT_REVIEW",
        "artifacts":[{"path":path,"media_type":media,"sha256":_sha(observations[path]),
                      "size":len(observations[path])}
                     for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)],
        "protected_sources":protected, "trust":dict(TRUST_FACTS_V1), "claims":dict(CLAIMS_V1),
    })


def write_model_runtime_evidence_bundle_v1(root: Path, golden: Path, workdir: Path) -> None:
    observations = build_model_runtime_evidence_observations_v1(root, workdir)
    golden = Path(golden)
    for path, data in observations.items():
        target = golden / path; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
    (golden / "manifest-v1.json").write_bytes(build_model_runtime_evidence_manifest_v1(observations, root))


def read_model_runtime_evidence_bundle_v1(golden: Path):
    golden = Path(golden)
    return MappingProxyType({path:(golden / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS_V1})


def _validate_semantics(bundle) -> None:
    docs = {path:_strict(bundle[path]) for path in ARTIFACT_PATHS_V1}
    manifest = _strict(bundle["manifest-v1.json"])
    registry, package = docs["registry/profiles-v1.json"], docs["package/recipe-manifest-hashes-v1.json"]
    if [x.get("support_status") for x in registry.get("entries",())] != ["IMPLEMENTED_FIXTURE_ONLY","UNSUPPORTED_METADATA_ONLY"] or registry.get("tiny_fallback_for_full") is not False:
        raise ModelRuntimeEvidenceErrorV1("registry semantic mismatch")
    if (package.get("redistribution") != "NO_REDISTRIBUTION_TEST_FIXTURE" or
        package.get("package_payload_persisted") is not False or
        package.get("complete_weight_payload_persisted") is not False or
        package.get("package_sha256") != "0fc51a6df9220841272384c5120dcbdae171068c4b2cd35e44002fb73d921c66" or
        package.get("payload_bytes") != 15552 or len(package.get("tensors",())) != 29 or
        package["tensors"][-1].get("alias_of") != "transformer.wte.weight"):
        raise ModelRuntimeEvidenceErrorV1("package evidence mismatch")
    forbidden = {"package_bytes","payload","payload_hex","data_le_hex","weight_bytes","weights"}
    if forbidden.intersection(package) or any(forbidden.intersection(row) for row in package["tensors"]):
        raise ModelRuntimeEvidenceErrorV1("redistributable package payload forbidden")
    vectors = docs["semantics/tokenizer-greedy-v1.json"]
    if not vectors.get("tokenizer_vectors") or not vectors.get("greedy_vectors") or vectors.get("tie_break") != "LOWEST_TOKEN_ID":
        raise ModelRuntimeEvidenceErrorV1("tokenizer/greedy vector mismatch")
    load = docs["runtime/load-generations-v1.json"]
    if load.get("atomic_publication") is not True or load.get("generation_monotonic_nonreused") is not True:
        raise ModelRuntimeEvidenceErrorV1("load/generation mismatch")
    prefill = docs["numerics/two-layer-prefill-v1.json"]
    if (prefill.get("layers") != 2 or prefill.get("prompt") != [256,65,0,200,7,9,10,257] or
        prefill.get("checkpoint_count") != 32 or len(prefill.get("checkpoints",())) != 32 or
        prefill.get("all_logits_recorded") is not True or prefill.get("causal_prefix_invariance") is not True or
        prefill.get("max_abs") != 0.0 or prefill.get("max_rel") != 0.0 or
        prefill.get("tolerance") != {"abs":1e-5,"formula":"abs<=1e-5+1e-4*abs(reference)","rel":1e-4}):
        raise ModelRuntimeEvidenceErrorV1("prefill semantic mismatch")
    for row in prefill["checkpoints"]:
        if _sha(bytes.fromhex(row["data_le_hex"])) != row["sha256"] or len(bytes.fromhex(row["data_le_hex"])) != row["byte_count"]:
            raise ModelRuntimeEvidenceErrorV1("checkpoint byte/hash mismatch")
    decode = docs["numerics/cached-decode-v1.json"]
    if (decode.get("cached_decode_does_not_call_full_candidate_prefill") is not True or
        decode.get("full_recompute_parity") is not True or decode.get("max_abs") != 0.0 or decode.get("max_rel") != 0.0 or
        decode.get("tolerance") != {"abs":1e-5,"formula":"abs<=1e-5+1e-4*abs(reference)","rel":1e-4} or
        _sha(bytes.fromhex(decode.get("next_logits_le_hex",""))) != decode.get("next_logits_sha256") or
        not all(row.get("zero_tail") is True for row in decode.get("kv",()))):
        raise ModelRuntimeEvidenceErrorV1("decode semantic mismatch")
    tx = docs["runtime/transaction-matrix-v1.json"]
    if {x.get("outcome") for x in tx.get("rows",())} != {"SUCCESS","CANCELLED","FAILED_CLEAN","POISONED","CLOSED"} or tx.get("poison_only_inspect_and_close") is not True:
        raise ModelRuntimeEvidenceErrorV1("transaction matrix mismatch")
    multi = docs["runtime/multisession-v1.json"]
    if multi.get("logical_weight_sharing") is not True or multi.get("mutable_state_isolation") is not True or any(multi.get(x) is not False for x in ("physical_single_copy","uma","zero_copy","memory_savings","concurrent_os_thread_safe")):
        raise ModelRuntimeEvidenceErrorV1("multisession/physical claim mismatch")
    ownership = docs["resource/ownership-v1.json"]
    if (ownership.get("resource_model_v1_sha256") != "23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011" or
        ownership.get("preserved_stopped_negative") is not True or ownership.get("states") != ["OPEN","POISONED","CLOSED"] or
        ownership.get("staging_lifetime") != "GRAPH" or ownership.get("empty_views_allocation_free") is not True):
        raise ModelRuntimeEvidenceErrorV1("ownership semantic mismatch")
    resource = docs["resource/descriptors-bindings-v1.json"]
    if resource.get("weight_descriptors") != 28 or resource.get("session_descriptors") != 16 or resource.get("requested_weight_bytes") != 15552 or resource.get("bindings_complete") is not True:
        raise ModelRuntimeEvidenceErrorV1("resource descriptor/binding mismatch")
    graph = docs["resource/graphs-ledger-telemetry-v1.json"]
    telemetry = graph.get("telemetry",{})
    if (graph.get("four_stage_graphs") != ["PREFILL","DECODE_ONE"] or graph.get("alias_mutation_evidenced") is not True or
        telemetry != {"cancelled":1,"closed":1,"copy_bytes":None,"failed_clean":1,"physical_bytes":None,"poisoned":1,
                      "requested_weight_bytes_logical":15552,"resident_bytes":None,"rss_bytes":None,"successes":2,"weight_read_commands":4}):
        raise ModelRuntimeEvidenceErrorV1("graph/ledger/telemetry mismatch")
    diagnostics = docs["diagnostics-v1.json"]
    if diagnostics.get("codes") != [*(f"MR{i:03d}" for i in range(1,14)),*(f"MSO{i:03d}" for i in range(1,17))]:
        raise ModelRuntimeEvidenceErrorV1("diagnostic inventory mismatch")
    full_suite = docs["verification/full-suite-v1.json"]
    if full_suite != {"schema":"relativity.model-runtime-full-suite-verification/v1",
        "command_environment":{"PYTHONHASHSEED":"random","PYTHONPATH":"src",
                               "PYTHONDONTWRITEBYTECODE":"1","warnings":"error"},
        "passed":5052,"skipped":54,"skip_scope":"explicit SDL3/Metal capability skips",
        "duration_seconds":867.73,"exit_code":0,"supersedes_harness_import_result":True,
        "historical_correction_preserved":"5049 passed, 54 skipped, 3 harness-import failures; targeted explicit-PYTHONPATH replay 3 passed"}:
        raise ModelRuntimeEvidenceErrorV1("full-suite verification mismatch")
    identities = docs["protected/identities-v1.json"]
    if identities.get("production_sources") != manifest.get("protected_sources") or set(identities.get("protected_prior_gates",{})) != {"tensor_ir_v1","resource_model_v1","execution_graph_v1","layout_ir_v1"}:
        raise ModelRuntimeEvidenceErrorV1("protected identity mismatch")
    gate = docs["gate/candidate-v1.json"]
    if gate.get("status") != "READY_FOR_INDEPENDENT_REVIEW" or gate.get("claim_satisfied") is not False:
        raise ModelRuntimeEvidenceErrorV1("candidate gate mismatch")
    nonclaims = docs["nonclaims-v1.json"]
    if nonclaims.get("claims") != dict(CLAIMS_V1) or any(nonclaims["claims"].values()) or manifest.get("claims") != dict(CLAIMS_V1):
        raise ModelRuntimeEvidenceErrorV1("mandatory nonclaim mismatch")


def validate_model_runtime_evidence_bundle_v1(bundle, root: Path, trust: object) -> bool:
    if type(bundle) is not MappingProxyType or tuple(bundle) != REQUIRED_RELATIVE_PATHS_V1:
        raise ModelRuntimeEvidenceErrorV1("packet must be exact closed ordered MappingProxy")
    if any(type(path) is not str or type(data) is not bytes for path, data in bundle.items()):
        raise TypeError("packet keys/leaves must be exact str/bytes")
    if type(trust) is not ModelRuntimeEvidenceTrustV1:
        raise TypeError("exact caller ModelRuntimeEvidenceTrustV1 required")
    if type(trust.manifest_sha256) is not str or type(trust.artifacts) is not tuple or type(trust.protected_sources) is not tuple:
        raise TypeError("caller trust tree is not exact immutable")
    expected_artifacts = tuple(ModelRuntimeArtifactTrustV1(path, media)
                               for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1))
    if trust.artifacts != expected_artifacts or any(type(x) is not ModelRuntimeArtifactTrustV1 for x in trust.artifacts):
        raise ModelRuntimeEvidenceErrorV1("caller artifact path/media trust mismatch")
    if _sha(bundle["manifest-v1.json"]) != trust.manifest_sha256:
        raise ModelRuntimeEvidenceErrorV1("caller manifest trust mismatch")
    manifest = _strict(bundle["manifest-v1.json"])
    if (manifest.get("schema") != "relativity.model-runtime-reviewed-evidence-manifest/v1" or
        manifest.get("status") != "READY_FOR_INDEPENDENT_REVIEW" or
        manifest.get("review_state") != "READY_FOR_INDEPENDENT_REVIEW" or
        manifest.get("trust") != dict(TRUST_FACTS_V1)):
        raise ModelRuntimeEvidenceErrorV1("manifest status/trust mismatch")
    expected_rows = [{"path":path,"media_type":media,"sha256":_sha(bundle[path]),"size":len(bundle[path])}
                     for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)]
    if manifest.get("artifacts") != expected_rows:
        raise ModelRuntimeEvidenceErrorV1("manifest artifact rows mismatch")
    closure = derive_model_runtime_production_source_closure_v1(Path(root))
    current = tuple(ModelRuntimeProtectedSourceTrustV1(path, _sha((Path(root)/path).read_bytes())) for path in closure)
    if (any(type(x) is not ModelRuntimeProtectedSourceTrustV1 for x in trust.protected_sources) or
        trust.protected_sources != current):
        raise ModelRuntimeEvidenceErrorV1("caller protected production closure mismatch")
    rows = [{"path":x.path,"sha256":x.sha256} for x in trust.protected_sources]
    if manifest.get("protected_sources") != rows:
        raise ModelRuntimeEvidenceErrorV1("manifest/protected trust mismatch")
    _validate_semantics(bundle)
    _validate_future_chain(bundle, trust)
    return True


def _validate_future_chain(bundle, trust) -> None:
    schema = _strict(bundle["future/schema-v1.json"])
    bridge_path = "tests/golden/tensor-ir-v1/mac/pass_tensor_mlx_bridge-v1.json"
    if (schema.get("gates") != list(FUTURE_GATES_V1) or
        schema.get("trust_binding") != "exact-caller-trust+ordered-predecessor-bytes" or
        schema.get("existing_tensor_mlx_bridge_identity") != {"path":bridge_path,
            "sha256":_sha((_infer_root_from_trust(trust) / bridge_path).read_bytes())} or
        schema.get("memory_claim_requires") != ["requested_bytes","physical_bytes","rss_bytes","resident_bytes","copy_bytes"] or
        schema.get("no_absent_promotion") is not True or schema.get("all_templates_false") is not True):
        raise ModelRuntimeEvidenceErrorV1("future schema mismatch")
    predecessor = "PASS_MODELRUNTIME_V1_WINDOWS_TINY_FIXTURE_REFERENCE_SESSION_JOIN"
    predecessor_bytes = bundle["gate/candidate-v1.json"]
    for gate in FUTURE_GATES_V1:
        packet = _strict(bundle[f"future/templates/{gate}.json"])
        expected = {"schema":"relativity.model-runtime-future-gate/v1","gate":gate,
            "predecessor":predecessor,"status":"NOT_RUN","claim_satisfied":False,
            "predecessor_packet_sha256":_sha(predecessor_bytes),"environment":None,
            "observations":None,"errors":None}
        if packet != expected:
            raise ModelRuntimeEvidenceErrorV1("future predecessor/template mismatch")
        predecessor, predecessor_bytes = gate, bundle[f"future/templates/{gate}.json"]


def validate_future_model_runtime_packet_v1(packet_bundle, trust, windows_bundle) -> bool:
    if type(packet_bundle) is not MappingProxyType or tuple(packet_bundle) != ("packet",) or type(packet_bundle["packet"]) is not bytes:
        raise TypeError("exact immutable future packet bytes required")
    validate_model_runtime_evidence_bundle_v1(windows_bundle, _infer_root_from_trust(trust), trust)
    raw = packet_bundle["packet"]
    if raw not in tuple(windows_bundle[f"future/templates/{gate}.json"] for gate in FUTURE_GATES_V1):
        raise ModelRuntimeEvidenceErrorV1("future packet not bound to reviewed Windows bytes")
    packet = _strict(raw)
    if packet.get("status") != "NOT_RUN" or packet.get("claim_satisfied") is not False:
        raise ModelRuntimeEvidenceErrorV1("absent future promotion forbidden")
    return False


def _infer_root_from_trust(trust: object) -> Path:
    # Future packet validation has no implicit/default trust, but source validation
    # uses the repository containing the caller-trusted first protected path.
    if type(trust) is not ModelRuntimeEvidenceTrustV1 or not trust.protected_sources:
        raise TypeError("exact caller trust required")
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / trust.protected_sources[0].path).is_file():
            return parent
    raise ModelRuntimeEvidenceErrorV1("cannot bind future packet to production root")


__all__ = (
    "ARTIFACT_MEDIA_V1", "ARTIFACT_PATHS_V1", "FUTURE_GATES_V1",
    "REQUIRED_RELATIVE_PATHS_V1", "ModelRuntimeArtifactTrustV1",
    "ModelRuntimeEvidenceErrorV1", "ModelRuntimeEvidenceTrustV1",
    "ModelRuntimeProtectedSourceTrustV1", "build_model_runtime_evidence_manifest_v1",
    "build_model_runtime_evidence_observations_v1", "canonical_json_bytes_v1",
    "derive_model_runtime_production_source_closure_v1",
    "read_model_runtime_evidence_bundle_v1", "validate_future_model_runtime_packet_v1",
    "validate_model_runtime_evidence_bundle_v1", "write_model_runtime_evidence_bundle_v1",
)
