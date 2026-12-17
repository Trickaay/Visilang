"""ResourceModel recording Slice 12: immutable reviewed candidate evidence.

The checked-in packet is input-only. Rebuilds happen in memory and must never
regenerate, bless, normalize, or repair reviewed bytes.
"""
from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1,
    dump_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    deterministic_alias_sets_v1, dump_physical_binding_snapshots_v1,
)
from relativity_kernel_dsl.resource_model_bvh_digit0_v1 import (
    BVHDigit0FailureStageV1, build_bvh_digit0_recording_trace_v1,
    validate_bvh_digit0_recording_trace_v1,
)
from relativity_kernel_dsl.resource_model_execution_graph_v1 import (
    dump_resource_model_execution_graph_resolution_v1,
    resolve_resource_model_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    RecordingResourceArenaV1, _RecordingBytesAdapterV1,
)
from relativity_kernel_dsl.resource_model_sync_state_v1 import (
    AllocationSyncSnapshotV1, SyncStatusV1, dump_allocation_sync_snapshot_v1,
    publish_write_v1,
)
from relativity_kernel_dsl.resource_model_telemetry_v1 import (
    OperationFactV1, dump_resource_model_telemetry_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
    dump_logical_resource_descriptor_v1,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/resource-model-v1"
ARTIFACT_PATHS = (
    "alias/execution-graph-v1.json",
    "alias/resolution-v1.json",
    "canonical/alias-trees-v1.json",
    "canonical/bindings-v1.json",
    "canonical/descriptors-v1.json",
    "canonical/sync-snapshots-v1.json",
    "digit0/failures-v1.json",
    "digit0/facts-v1.json",
    "digit0/graph-v1.json",
    "digit0/telemetry-v1.json",
    "digit0/tokens-v1.json",
    "digit0/trace-v1.json",
    "vectors/copy-v1.json",
    "vectors/diagnostic-inventory-v1.json",
    "vectors/map-v1.json",
    "vectors/submission-completion-v1.json",
    "vectors/telemetry-v1.json",
    "vectors/zero-v1.json",
    "bytes/final-morton-tmp-v1.bin",
    "bytes/final-prefix-cursor-v1.bin",
    "bytes/final-prim-index-tmp-v1.bin",
    "bytes/histogram-v1.bin",
    "bytes/prefix-validation-v1.bin",
    "bytes/uploaded-morton-v1.bin",
    "bytes/uploaded-prim-index-v1.bin",
)
REQUIRED_RELATIVE_PATHS = ARTIFACT_PATHS + ("manifest-v1.json",)
MANIFEST_SHA256 = "a9f19f990cfc46f68b35708a8dc24343ca1437ef54512a242861b1f08f2949ec"
DIAGNOSTIC_CODES = tuple(f"RM{number:03d}" for number in range(1, 19))
PROTECTED_PATHS = (
    "src/relativity_kernel_dsl/__init__.py",
    "src/relativity_kernel_dsl/execution_graph_v1.py",
    "src/relativity_kernel_dsl/execution_graph_hazards_v1.py",
    "src/relativity_kernel_dsl/execution_graph_resolver_v1.py",
    "tests/test_execution_graph_goldens_v1.py",
    "tests/test_poc0_golden.py",
    "tests/test_reduce_core_gate_v1.py",
    "tests/test_scan_core_gate_v1.py",
    "tests/test_compact_core_gate_v1.py",
    "tests/golden/segmented-reduce-contract-v1/manifest-v1.json",
    "tests/golden/scratch-contract-v1/manifest-v1.json",
    "tests/golden/execution-scope-contract-v1/manifest-v1.json",
    "tests/golden/synchronization-contract-v1/manifest-v1.json",
)
CLAIMS = {
    "metal_native_correctness": False,
    "shared_native_correctness": False,
    "private_native_correctness": False,
    "uma_residency": False,
    "zero_copy": False,
    "hidden_copy_absence": False,
    "overlap": False,
    "concurrency": False,
    "performance": False,
    "contention": False,
    "bandwidth": False,
    "automatic_placement": False,
    "channels": False,
    "public_cutover": False,
    "authentication": False,
    "provenance": False,
}
TRUST = {
    "reviewed_recording_evidence": True,
    "closed_ordered_artifact_set": True,
    "pure_rebuild_twice": True,
    "test_time_regeneration": False,
    "adapter_observation_during_validation": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
    "external_review_required": True,
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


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


def _strict_json(data: bytes) -> dict[str, object]:
    if type(data) is not bytes:
        raise TypeError("reviewed evidence must be exact immutable bytes")
    try:
        value = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicates,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if data != _canonical_json(value):
        raise ValueError("JSON evidence is not canonical bytes")
    return value


def _jsonable(value: object) -> object:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is bytes:
        return {"encoding": "hex", "size": len(value), "value": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    raise TypeError(f"unsupported exact evidence value: {type(value).__name__}")


def _alias_case():
    def logical(resource_id: str, length: int) -> LogicalResourceDescriptorV1:
        return LogicalResourceDescriptorV1(
            resource_id, resource_id, DTypeV1.U8, (length,),
            LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, AccessCapabilityV1.READ_WRITE,
            (MemoryDomainV1.HOST,), LifetimeV1.GRAPH,
            DeclarationOriginV1("reviewed-evidence", "resource-model-v1", 1, 1),
            ProvenanceReferenceV1("recording-simulation", resource_id),
        )
    descriptors = (logical("root", 64), logical("left", 32), logical("right", 32))
    snapshot = PhysicalBindingSnapshotV1(
        "alias-allocation", 1, "recording-alias", AdapterKindV1.RECORDING_BYTES,
        64, StorageModeV1.HOST, VisibilityV1.CPU, ReleaseOwnershipV1.ARENA_OWNED,
        1, 1, OpaqueHandleReferenceV1("recording-alias", "opaque", "alias-token"), (),
        (BindingV1("root", 0, 64, "tree", "root", None),
         BindingV1("left", 0, 32, "tree", "root", "root"),
         BindingV1("right", 16, 32, "tree", "root", "root")),
    )
    origin = lambda line: Origin("reviewed-evidence", "resource-model-v1", line, 1)
    graph = ExecutionGraphV1(
        "relativity.execution-graph/v1",
        tuple(ResourceDeclV1(item.resource_id, item.debug_name, origin(i + 1))
              for i, item in enumerate(descriptors)),
        (NodeV1("write-left", "write-left", "COMPUTE", "recording/write-left",
                (EffectV1("left", "WRITE"),), (), None, origin(10)),
         NodeV1("read-right", "read-right", "COMPUTE", "recording/read-right",
                (EffectV1("right", "READ"),), (), None, origin(11))),
    )
    return graph, descriptors, (snapshot,)


def _descriptor_document(trace) -> bytes:
    rows = [_strict_json(dump_logical_resource_descriptor_v1(item).encode("ascii"))
            for item in trace.descriptors]
    return _canonical_json({"schema": "relativity.resource-model.descriptor-set/v1",
                            "descriptors": rows})


def _sync_document(trace) -> bytes:
    rows = [_strict_json(dump_allocation_sync_snapshot_v1(item.sync_snapshot).encode("ascii"))
            for item in trace.final_resources]
    return _canonical_json({"schema": "relativity.resource-model.sync-snapshot-set/v1",
                            "snapshots": rows})


def _operation_vectors() -> dict[str, bytes]:
    unavailable = {"duration_ns": None, "reason": "RECORDING_NO_CLOCK"}
    return {
        "vectors/map-v1.json": _canonical_json({
            "schema": "relativity.resource-model.map-vectors/v1", "timing": unavailable,
            "cases": [
                {"name": "write-map-publish", "adapter_observed": False,
                 "before": "IDLE", "during": "MAPPED", "after": "IDLE",
                 "copy_legs": 0, "publication_delta": 1},
                {"name": "failed-unmap-poison", "adapter_observed": False,
                 "before": "MAPPED", "after": "POISONED", "publication_delta": 0},
            ]}),
        "vectors/submission-completion-v1.json": _canonical_json({
            "schema": "relativity.resource-model.submission-completion-vectors/v1",
            "timing": unavailable, "cases": [
                {"name": "submit-then-success", "submission": "IN_FLIGHT",
                 "completion": "SUCCEEDED", "publication_on_submit": False,
                 "publication_on_completion": True},
                {"name": "failed-possible-mutation", "completion": "FAILED",
                 "publication": False, "poison_mutating_ranges": True},
                {"name": "timeout", "completion": "PENDING", "state_changed": False},
            ]}),
        "vectors/copy-v1.json": _canonical_json({
            "schema": "relativity.resource-model.copy-vectors/v1", "timing": unavailable,
            "cases": [
                {"name": "copy", "legs": ["BUFFER_TO_BUFFER"], "hidden_legs": False},
                {"name": "host-upload", "legs": ["HOST_MATERIALIZE", "HOST_MAP_WRITE"],
                 "zero_copy": False},
                {"name": "host-download", "legs": ["HOST_OWNED_BYTES_COPY"],
                 "zero_copy": False},
            ]}),
        "vectors/zero-v1.json": _canonical_json({
            "schema": "relativity.resource-model.zero-vectors/v1",
            "cases": [{"shape": [0], "bytes": 0, "fact": "ZERO_NOOP",
                       "runtime_operations": 0, "adapter_observed": False},
                      {"shape": [2, 0, 3], "bytes": 0, "fact": "ZERO_NOOP",
                       "runtime_operations": 0, "adapter_observed": False}]}),
    }


def _artifact_observations() -> dict[str, bytes]:
    trace = build_bvh_digit0_recording_trace_v1()
    validate_bvh_digit0_recording_trace_v1(trace)
    graph, alias_descriptors, alias_snapshots = _alias_case()
    resolution = resolve_resource_model_execution_graph_v1(
        graph, alias_descriptors, alias_snapshots)
    # Independent pure state transition used by the evidence rebuild.
    initial = AllocationSyncSnapshotV1("pure-state", 1, 16, SyncStatusV1.IDLE,
                                      (), (), None, (), (), 0)
    pure_state, pure_fact = publish_write_v1(initial, 0, 16, MemoryDomainV1.HOST,
                                             "pure-writer")
    failures = tuple(build_bvh_digit0_recording_trace_v1(fail_at=stage)
                     for stage in BVHDigit0FailureStageV1)
    alias_trees = deterministic_alias_sets_v1(alias_descriptors, alias_snapshots)
    retained_operation_facts = tuple(
        fact for fact in trace.operation_ledger.facts if type(fact) is OperationFactV1
    )
    trace_operations = {operation.operation_id: operation for operation in trace.operations}
    documents: dict[str, bytes] = {
        "alias/execution-graph-v1.json": dump_execution_graph_v1(graph).encode("ascii"),
        "alias/resolution-v1.json": dump_resource_model_execution_graph_resolution_v1(resolution).encode("ascii"),
        "canonical/alias-trees-v1.json": _canonical_json({
            "schema": "relativity.resource-model.alias-trees/v1",
            "trees": _jsonable(alias_trees)}),
        "canonical/bindings-v1.json": dump_physical_binding_snapshots_v1(
            trace.descriptors, trace.bindings).encode("ascii"),
        "canonical/descriptors-v1.json": _descriptor_document(trace),
        "canonical/sync-snapshots-v1.json": _sync_document(trace),
        "digit0/failures-v1.json": _canonical_json({
            "schema": "relativity.resource-model.digit0-failures/v1",
            "failures": [_jsonable(item) for item in failures]}),
        "digit0/facts-v1.json": _canonical_json({
            "schema": "relativity.resource-model.digit0-facts/v1",
            "operation_ledger": _jsonable(trace.operation_ledger),
            "trace_operations": _jsonable(trace.operations),
            "final_resources": _jsonable(trace.final_resources),
            "pure_state": _jsonable(pure_state), "pure_fact": _jsonable(pure_fact)}),
        "digit0/graph-v1.json": _canonical_json({
            "schema": "relativity.resource-model.digit0-operation-graph/v1",
            "nodes": [{
                "transition_id": fact.transition_id,
                "id": fact.operation_id,
                "kind": fact.kind.value,
                "trace": (
                    {"node_id": trace_operations[fact.operation_id].node_id,
                     "dependencies": list(trace_operations[fact.operation_id].dependencies),
                     "accesses": _jsonable(trace_operations[fact.operation_id].accesses)}
                    if fact.operation_id in trace_operations else None
                ),
            } for fact in retained_operation_facts]}),
        "digit0/telemetry-v1.json": dump_resource_model_telemetry_v1(trace.telemetry).encode("ascii"),
        "digit0/tokens-v1.json": _canonical_json({
            "schema": "relativity.resource-model.digit0-tokens/v1",
            "tokens": _jsonable(trace.tokens)}),
        "digit0/trace-v1.json": _canonical_json({
            "schema": "relativity.resource-model.digit0-trace/v1",
            "trace": _jsonable(trace)}),
        "vectors/diagnostic-inventory-v1.json": _canonical_json({
            "schema": "relativity.resource-model.diagnostic-inventory/v1",
            "codes": list(DIAGNOSTIC_CODES),
            "implemented": list(DIAGNOSTIC_CODES[:12] + DIAGNOSTIC_CODES[14:17]),
            "reserved": ["RM013", "RM014", "RM018"]}),
        "vectors/telemetry-v1.json": _canonical_json({
            "schema": "relativity.resource-model.telemetry-vectors/v1",
            "telemetry": _strict_json(dump_resource_model_telemetry_v1(trace.telemetry).encode("ascii")),
            "timing_evidence": {"measured": False, "reason": "RECORDING_NO_CLOCK"},
            "hidden_copy_absence_established": False,
            "physical_residency_established": False}),
        "bytes/final-morton-tmp-v1.bin": trace.final_morton_tmp_bytes,
        "bytes/final-prefix-cursor-v1.bin": trace.final_prefix_cursor_bytes,
        "bytes/final-prim-index-tmp-v1.bin": trace.final_prim_index_tmp_bytes,
        "bytes/histogram-v1.bin": trace.histogram_bytes,
        "bytes/prefix-validation-v1.bin": trace.prefix_validation_bytes,
        "bytes/uploaded-morton-v1.bin": trace.uploaded_morton_bytes,
        "bytes/uploaded-prim-index-v1.bin": trace.uploaded_prim_index_bytes,
    }
    documents.update(_operation_vectors())
    assert all(type(value) is bytes for value in documents.values())
    return {path: documents[path] for path in ARTIFACT_PATHS}


def _read_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes()
                             for path in REQUIRED_RELATIVE_PATHS})


def _validate_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    if tuple(bundle.keys()) != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes
           for key, value in bundle.items()):
        raise TypeError("reviewed paths and evidence require exact immutable types")
    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if manifest.get("schema") != "relativity.resource-model-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest.get("status") != "PASS_RESOURCE_MODEL_V1_RECORDING_CONTRACT-candidate":
        raise ValueError("only candidate status is admissible")
    if manifest.get("review_state") != "READY_FOR_REVERIFICATION":
        raise ValueError("fresh independent reverification must remain explicit")
    if manifest.get("claims") != CLAIMS or manifest.get("trust") != TRUST:
        raise ValueError("manifest trust or mandatory nonclaim contract mismatch")
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list or [item.get("path") for item in artifacts
                                      if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if (type(item["path"]) is not str or type(item["sha256"]) is not str
                or type(item["size"]) is not int or type(item["media_type"]) is not str):
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha(bundle[path]):
            raise ValueError("artifact size/hash mismatch")
        if path.endswith(".json"):
            _strict_json(bundle[path])
    protected = manifest.get("protected_sources")
    if type(protected) is not list or [item.get("path") for item in protected
                                      if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected identity set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if (type(item) is not dict or set(item) != {"path", "sha256"}
                or any(type(item[key]) is not str for key in item)):
            raise TypeError("protected identity schema/type mismatch")
        if item["sha256"] != _sha((ROOT / path).read_bytes()):
            raise ValueError("protected ExecutionGraph/S4/shared identity mismatch")
    if _sha(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")


def _mutated_bundle(path: str, data: bytes) -> Mapping[str, bytes]:
    original = _read_bundle()
    return MappingProxyType({key: data if key == path else original[key]
                             for key in REQUIRED_RELATIVE_PATHS})


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix()
                     for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_hash_bound_candidate_with_all_mandatory_false_claims() -> None:
    bundle = _read_bundle()
    _validate_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "PASS_RESOURCE_MODEL_V1_RECORDING_CONTRACT-candidate"
    assert manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert manifest["claims"] == CLAIMS and not any(manifest["claims"].values())
    assert manifest["trust"] == TRUST


def test_digit0_retained_ledger_graph_and_telemetry_counts_close_independently() -> None:
    bundle = _read_bundle()
    facts_document = _strict_json(bundle["digit0/facts-v1.json"])
    graph_document = _strict_json(bundle["digit0/graph-v1.json"])
    telemetry_document = _strict_json(bundle["digit0/telemetry-v1.json"])
    ledger_rows = facts_document["operation_ledger"]["facts"]
    operation_rows = [row for row in ledger_rows if "before_statuses" in row]

    def counts(rows, key):
        result = {}
        for row in rows:
            kind = row[key]
            result[kind] = result.get(kind, 0) + 1
        return result

    fact_counts = counts(operation_rows, "kind")
    graph_counts = counts(graph_document["nodes"], "kind")
    telemetry_counts = {
        row["kind"]: row["count"] for row in telemetry_document["operation_counts"]
    }
    assert fact_counts == graph_counts == telemetry_counts
    assert fact_counts["HANDOFF"] == 2
    assert fact_counts["PUBLICATION"] == 7
    assert len(operation_rows) == len(graph_document["nodes"]) == sum(telemetry_counts.values())



def test_pure_descriptor_state_join_telemetry_trace_rebuild_twice_without_writes_or_change(monkeypatch) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns)
              for path in REQUIRED_RELATIVE_PATHS}
    def forbidden_write(*_args, **_kwargs):
        raise AssertionError("evidence rebuild must have no filesystem side effects")
    monkeypatch.setattr(Path, "write_bytes", forbidden_write)
    monkeypatch.setattr(Path, "write_text", forbidden_write)
    first = _artifact_observations()
    second = _artifact_observations()
    reviewed = _read_bundle()
    assert tuple(first) == ARTIFACT_PATHS and first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    assert _strict_json(first["vectors/diagnostic-inventory-v1.json"])["codes"] == list(DIAGNOSTIC_CODES)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns)
             for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def test_evidence_validation_never_observes_adapter(monkeypatch) -> None:
    def observed(*_args, **_kwargs):
        raise AssertionError("adapter observation forbidden during evidence validation")
    monkeypatch.setattr(_RecordingBytesAdapterV1, "expose", observed)
    monkeypatch.setattr(_RecordingBytesAdapterV1, "finish", observed)
    for name in ("map", "unmap", "submit_gpu_use", "complete", "copy",
                 "complete_copy", "upload", "download", "poll", "wait"):
        monkeypatch.setattr(RecordingResourceArenaV1, name, observed)
    _validate_bundle(_read_bundle())


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_bundle()
    if attack == "missing":
        candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added":
        candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered":
        candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash":
        candidate = _mutated_bundle("bytes/histogram-v1.bin", original["bytes/histogram-v1.bin"] + b"x")
    else:
        candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(candidate)


@pytest.mark.parametrize("attack", (
    "schema", "trust", "claim", "status", "review", "bool", "float",
    "duplicate", "nonfinite", "dishonest-residency", "hidden-copy", "timing"))
def test_manifest_rejects_schema_trust_forged_claim_type_duplicate_nonfinite_and_dishonest_attacks(attack: str) -> None:
    original = _read_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "claim": manifest["claims"]["metal_native_correctness"] = True
    elif attack == "status": manifest["status"] = "PASS_RESOURCE_MODEL_V1_RECORDING_CONTRACT"
    elif attack == "review": manifest["review_state"] = "APPROVED"
    elif attack == "bool": manifest["artifacts"][0]["size"] = True
    elif attack == "float": manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
    elif attack == "dishonest-residency": manifest["claims"]["uma_residency"] = True
    elif attack == "hidden-copy": manifest["claims"]["hidden_copy_absence"] = True
    elif attack == "timing": manifest["claims"]["performance"] = True
    if attack == "duplicate":
        data = original["manifest-v1.json"].replace(b'"schema":', b'"schema":"duplicate","schema":', 1)
    elif attack == "nonfinite":
        data = original["manifest-v1.json"].replace(b'"status":', b'"poison":NaN,"status":', 1)
    else:
        data = _canonical_json(manifest)
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated_bundle("manifest-v1.json", data))


def test_mutable_custom_forged_trace_and_diagnostic_inventory_are_rejected() -> None:
    original = _read_bundle()
    with pytest.raises(TypeError, match="read-only"):
        _validate_bundle(dict(original))
    mutable = dict(original)
    mutable["bytes/histogram-v1.bin"] = bytearray(mutable["bytes/histogram-v1.bin"])
    with pytest.raises(TypeError, match="immutable"):
        _validate_bundle(MappingProxyType(mutable))
    class IntSubclass(int):
        pass
    with pytest.raises(TypeError, match="non-exact"):
        _exact_json_node({"poison": IntSubclass(1)})
    trace = build_bvh_digit0_recording_trace_v1()
    with pytest.raises(ValueError, match="evidence mismatch"):
        validate_bvh_digit0_recording_trace_v1(replace(trace, handoff_count=3))
    inventory = _strict_json(original["vectors/diagnostic-inventory-v1.json"])
    inventory["codes"] = inventory["codes"][:-1]
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated_bundle("vectors/diagnostic-inventory-v1.json",
                                        _canonical_json(inventory)))
