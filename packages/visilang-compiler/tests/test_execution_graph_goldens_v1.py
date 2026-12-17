"""ExecutionGraph resolver Slice 11: immutable reviewed candidate evidence.

The checked-in packet is input-only. Rebuilds are performed in memory twice and
must never generate, bless, normalize, or repair reviewed evidence.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.execution_graph_bvh_scan_shadow_v1 import build_bvh_scan_shadow_v1
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    S4_CAPABILITY_CATALOG_V1,
    classify_and_measure_execution_graph_v1,
    dump_capability_catalog_v1,
    dump_resolution_telemetry_v1,
)
from relativity_kernel_dsl.execution_graph_hazards_v1 import derive_dependency_edges_v1
from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import (
    adapt_legacy_snapshot_v1,
    capture_legacy_frame_graph_v1,
)
from relativity_kernel_dsl.execution_graph_legacy_differential_v1 import (
    EXCLUDED_CASES_V1,
    EXHAUSTIVE_CASES_V1,
    RANDOM_CASES_V1,
    LegacyDifferentialEvidenceV1,
    check_legacy_differential_evidence_v1,
)
from relativity_kernel_dsl.execution_graph_resolver_v1 import (
    ExecutionGraphResolutionErrorV1,
    resolve_execution_graph_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    EXECUTION_GRAPH_DIAGNOSTIC_CODES_V1,
    EffectV1,
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    SCHEMA_V1,
    dump_execution_graph_v1,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/execution-graph-v1"
from _legacy_oracle import LEGACY_FRAME_GRAPH_LABEL, LEGACY_FRAME_GRAPH_SHA256, find_legacy_frame_graph, legacy_sha256, require_legacy_frame_graph
LEGACY_SOURCE_LABEL = LEGACY_FRAME_GRAPH_LABEL
LEGACY_SOURCE_SHA256 = LEGACY_FRAME_GRAPH_SHA256
REQUIRED_RELATIVE_PATHS = (
    "canonical/capability-catalog-v1.json",
    "canonical/edges-v1.json",
    "canonical/graph-v1.json",
    "canonical/stages-v1.json",
    "canonical/telemetry-v1.json",
    "legacy/basic-v1.json",
    "legacy/differential-v1.json",
    "manifest-v1.json",
    "real-bvh/n3-graph-v1.json",
    "real-bvh/n3-resolution-v1.json",
    "real-bvh/n3-telemetry-v1.json",
    "vectors/cycle-v1.json",
    "vectors/diagnostic-inventory-v1.json",
    "vectors/hazard-matrix-v1.json",
    "vectors/multi-reason-v1.json",
    "vectors/planner-v1.json",
)
ARTIFACT_PATHS = tuple(path for path in REQUIRED_RELATIVE_PATHS if path != "manifest-v1.json")
MANIFEST_SHA256 = "303e18da4747aa7625e96b94c654767aef7669a602424e1f1f1a03bb32771270"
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
    "tests/golden/synchronization-contract-v1/manifest-v1.json",
)
CLAIMS = {
    "executor": False,
    "same_stage_concurrency": False,
    "native": False,
    "runtime": False,
    "placement": False,
    "timing": False,
    "performance": False,
    "allocation": False,
    "residency": False,
    "zero_copy": False,
    "transfer": False,
    "application_migration": False,
    "public_cutover": False,
    "authentication": False,
    "provenance": False,
    "full_s4": False,
}
TRUST = {
    "reviewed_canonical_evidence": True,
    "closed_ordered_artifact_set": True,
    "native_resolver_rebuilt_twice": True,
    "bounded_differential_checked_twice": True,
    "legacy_source_identity_recovered": True,
    "test_time_regeneration": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
    "external_review_required": True,
}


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
    if canonical:
        compact = (json.dumps(value, ensure_ascii=True, allow_nan=False,
                              sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
        if data not in (_canonical_json(value), compact):
            raise ValueError("JSON evidence is not canonical bytes")
    return value


def _origin(index: int) -> Origin:
    return Origin("execution-graph-evidence", "tests/test_execution_graph_goldens_v1.py", index, 1)


def _graph(resources: tuple[str, ...], nodes: tuple[tuple[str, str, tuple[tuple[str, str], ...], tuple[str, ...]], ...]) -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA_V1,
        tuple(ResourceDeclV1(name, name, _origin(index + 1)) for index, name in enumerate(resources)),
        tuple(NodeV1(node_id, node_id, "COMPUTE", operation_ref,
                     tuple(EffectV1(resource, mode) for resource, mode in effects),
                     dependencies, None, _origin(100 + index))
              for index, (node_id, operation_ref, effects, dependencies) in enumerate(nodes)),
    )


def _canonical_graph() -> ExecutionGraphV1:
    return _graph(("input", "scratch", "output"), (
        ("load", "s4/execution-scope-v1", (("input", "WRITE"),), ()),
        ("reduce", "s4/reduce-v1", (("input", "READ"), ("scratch", "READ_WRITE")), ("load",)),
        ("scan", "s4/scan-v1", (("scratch", "READ"), ("output", "WRITE")), ("reduce",)),
        ("inspect", "s4/execution-scope-v1", (("output", "READ"),), ()),
    ))


def _edge_rows(resolution) -> list[dict[str, object]]:
    return [{"source_id": edge.source_id, "destination_id": edge.destination_id,
             "reasons": [{"kind": reason.kind, "resource_id": reason.resource_id} for reason in edge.reasons]}
            for edge in resolution.edges]


def _resolution_document(graph: ExecutionGraphV1) -> dict[str, object]:
    result = resolve_execution_graph_v1(graph)
    return {"edges": _edge_rows(result), "stages": [list(stage.node_ids) for stage in result.stages]}


def _hazard_matrix_document() -> bytes:
    rows = []
    for earlier in ("READ", "WRITE", "READ_WRITE"):
        for later in ("READ", "WRITE", "READ_WRITE"):
            graph = _graph(("r",), (
                ("earlier", "s4/execution-scope-v1", (("r", earlier),), ()),
                ("later", "s4/execution-scope-v1", (("r", later),), ()),
            ))
            rows.append({"earlier": earlier, "later": later,
                         "reasons": [reason.kind for edge in derive_dependency_edges_v1(graph) for reason in edge.reasons]})
    return _canonical_json({"schema": "relativity.execution-graph-hazard-matrix/v1", "rows": rows})


def _multi_reason_document() -> bytes:
    graph = _graph(("r0", "r1"), (
        ("a", "s4/execution-scope-v1", (("r0", "READ_WRITE"), ("r1", "READ_WRITE")), ()),
        ("b", "s4/execution-scope-v1", (("r0", "READ_WRITE"), ("r1", "READ_WRITE")), ("a",)),
    ))
    return _canonical_json({"schema": "relativity.execution-graph-multi-reason-vectors/v1",
                            "resolution": _resolution_document(graph)})


def _cycle_document() -> bytes:
    graph = _graph(("r",), (
        ("a", "s4/execution-scope-v1", (("r", "WRITE"),), ("b",)),
        ("b", "s4/execution-scope-v1", (("r", "WRITE"),), ()),
    ))
    with pytest.raises(ExecutionGraphResolutionErrorV1) as caught:
        resolve_execution_graph_v1(graph)
    error = caught.value
    return _canonical_json({
        "schema": "relativity.execution-graph-cycle-vectors/v1",
        "diagnostics": [asdict(item) for item in error.diagnostics],
        "residual_node_ids": list(error.residual_node_ids),
        "witness": {"node_ids": list(error.witness.node_ids),
                    "edges": _edge_rows(type("R", (), {"edges": error.witness.edges})())},
    })


def _planner_document() -> bytes:
    cases = (
        ("empty", _graph((), ())),
        ("independent", _graph(("r0", "r1"), (
            ("a", "s4/execution-scope-v1", (("r0", "READ"),), ()),
            ("b", "s4/execution-scope-v1", (("r1", "READ"),), ()),))),
        ("chain", _graph(("r",), (
            ("a", "s4/execution-scope-v1", (("r", "WRITE"),), ()),
            ("b", "s4/execution-scope-v1", (("r", "READ_WRITE"),), ()),
            ("c", "s4/execution-scope-v1", (("r", "READ"),), ()),))),
        ("diamond", _graph(("a", "b", "c"), (
            ("root", "s4/execution-scope-v1", (("a", "WRITE"),), ()),
            ("left", "s4/execution-scope-v1", (("a", "READ"), ("b", "WRITE")), ("root",)),
            ("right", "s4/execution-scope-v1", (("a", "READ"), ("c", "WRITE")), ("root",)),
            ("join", "s4/execution-scope-v1", (("b", "READ"), ("c", "READ")), ("left", "right")),))),
    )
    return _canonical_json({"schema": "relativity.execution-graph-planner-vectors/v1",
                            "cases": [{"name": name, **_resolution_document(graph)} for name, graph in cases]})


def _load_legacy_module():
    source = require_legacy_frame_graph()
    assert _sha(source.read_bytes()) == LEGACY_SOURCE_SHA256
    spec = importlib.util.spec_from_file_location("execution_graph_reviewed_legacy_frame_graph", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _legacy_basic_document() -> bytes:
    module = _load_legacy_module()
    graph = module.FrameGraph()
    graph.compute("produce", "k0", writes=("a", "a"))
    graph.compute("mix", "k1", reads=("a",), writes=("a", "b"))
    graph.render("present", "k2", reads=("b",), target="screen")
    live_stages = [[item.name for item in stage] for stage in graph.resolve()]
    live_candidates = sorted(graph.resident_only())
    adaptation = adapt_legacy_snapshot_v1(capture_legacy_frame_graph_v1(graph))
    native_stages = [list(stage.node_ids) for stage in adaptation.resolution.stages]
    assert native_stages == live_stages
    assert sorted(adaptation.resident_candidates) == live_candidates
    return _canonical_json({
        "schema": "relativity.execution-graph-legacy-basic-evidence/v1",
        "legacy_source": {"path": LEGACY_SOURCE_LABEL, "sha256": LEGACY_SOURCE_SHA256},
        "legacy_stages": live_stages, "native_stages": native_stages,
        "legacy_resident_candidates": live_candidates,
        "native_structural_candidate_ids": list(adaptation.resident_candidates),
        "resident_candidates_are_structural_telemetry_only": True,
    })


def _differential_document() -> bytes:
    evidence = LegacyDifferentialEvidenceV1(
        EXHAUSTIVE_CASES_V1, RANDOM_CASES_V1, EXCLUDED_CASES_V1, 0,
        "63fe7b6e5db1383966f54441758420476ff1c3b3603610b838816d63ee8b65ed",
        "80ecc695270d56d20802f603b23c26fcb42b1a845b8b7d1536dac6af2433ae24",
        "35ae8caa613df32e1ba9e1ae6f278e54520e311c7db1d034d62941b82a8c0359",
        "b4ea2baeb90c5e00b534cdb7bbe62572b227d88a65147fe80349196b3c98bee0",
        "8f54e449041f3791d66e61f72d8f87090d9efb40be5ac4af2ba0a89dd4b1ad30",
    )
    checked = check_legacy_differential_evidence_v1(evidence)
    return _canonical_json({"schema": "relativity.execution-graph-legacy-differential-evidence/v1",
                            **asdict(checked), "bounded": True, "live_source_sha256": LEGACY_SOURCE_SHA256})


def _diagnostic_inventory_document() -> bytes:
    try:
        adapt_legacy_snapshot_v1(object())  # type: ignore[arg-type]
    except ExecutionGraphValidationErrorV1 as error:
        assert len(error.diagnostics) == 1
        diagnostic = error.diagnostics[0]
    else:
        raise AssertionError("malformed legacy snapshot must raise EG013")
    return _canonical_json({
        "schema": "relativity.execution-graph-diagnostic-inventory/v1",
        "codes": list(EXECUTION_GRAPH_DIAGNOSTIC_CODES_V1),
        "legacy_malformed": asdict(diagnostic),
    })


def _artifact_observations() -> dict[str, bytes]:
    graph = _canonical_graph()
    capability = classify_and_measure_execution_graph_v1(graph, S4_CAPABILITY_CATALOG_V1)
    bvh = build_bvh_scan_shadow_v1()
    bvh_resolution = bvh.capability_resolution.resolution
    return {
        "canonical/capability-catalog-v1.json": dump_capability_catalog_v1(S4_CAPABILITY_CATALOG_V1).encode("ascii"),
        "canonical/edges-v1.json": _canonical_json({"schema": "relativity.execution-graph-edges/v1", "edges": _edge_rows(capability.resolution)}),
        "canonical/graph-v1.json": dump_execution_graph_v1(graph).encode("ascii"),
        "canonical/stages-v1.json": _canonical_json({"schema": "relativity.execution-graph-stages/v1", "stages": [list(s.node_ids) for s in capability.resolution.stages]}),
        "canonical/telemetry-v1.json": dump_resolution_telemetry_v1(capability.telemetry).encode("ascii"),
        "legacy/basic-v1.json": _legacy_basic_document(),
        "legacy/differential-v1.json": _differential_document(),
        "real-bvh/n3-graph-v1.json": dump_execution_graph_v1(bvh.graph).encode("ascii"),
        "real-bvh/n3-resolution-v1.json": _canonical_json({"schema": "relativity.execution-graph-bvh-resolution/v1", "n": 3, "n2": 5, "edges": _edge_rows(bvh_resolution), "stages": [list(s.node_ids) for s in bvh_resolution.stages]}),
        "real-bvh/n3-telemetry-v1.json": dump_resolution_telemetry_v1(bvh.capability_resolution.telemetry).encode("ascii"),
        "vectors/cycle-v1.json": _cycle_document(),
        "vectors/diagnostic-inventory-v1.json": _diagnostic_inventory_document(),
        "vectors/hazard-matrix-v1.json": _hazard_matrix_document(),
        "vectors/multi-reason-v1.json": _multi_reason_document(),
        "vectors/planner-v1.json": _planner_document(),
    }


def _read_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS})


def _validate_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    if tuple(bundle.keys()) != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes for key, value in bundle.items()):
        raise TypeError("reviewed evidence paths and bytes require exact immutable types")
    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if manifest.get("schema") != "relativity.execution-graph-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest.get("status") != "PASS_S5_EXECUTION_GRAPH_V1_RESOLVER_CONTRACT-candidate":
        raise ValueError("only candidate status is admissible before independent review")
    if manifest.get("review_state") != "READY_FOR_REVERIFICATION":
        raise ValueError("reviewer-fail correction must stop for reverification")
    if manifest.get("claims") != CLAIMS or manifest.get("trust") != TRUST:
        raise ValueError("manifest trust or nonclaim contract mismatch")
    legacy = manifest.get("recovered_legacy_source")
    if legacy != {"path": LEGACY_SOURCE_LABEL, "sha256": LEGACY_SOURCE_SHA256}:
        raise ValueError("recovered legacy source identity mismatch")
    live_source = find_legacy_frame_graph()
    if live_source is not None and _sha(live_source.read_bytes()) != LEGACY_SOURCE_SHA256:
        raise ValueError("live recovered legacy source hash mismatch")
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list or [item.get("path") for item in artifacts if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if type(item["path"]) is not str or type(item["sha256"]) is not str or type(item["size"]) is not int or type(item["media_type"]) is not str:
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha(bundle[path]):
            raise ValueError("artifact size/hash mismatch")
    protected = manifest.get("protected_sources")
    if type(protected) is not list or [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected identity set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"} or any(type(item[key]) is not str for key in item):
            raise TypeError("protected identity schema/type mismatch")
        if item["sha256"] != _sha((ROOT / path).read_bytes()):
            raise ValueError("protected POC0/Reduce/Scan/Compact/SegmentedReduce/Scratch/ExecutionScope/Synchronization/shared identity mismatch")
    if _sha(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")
    for path in ARTIFACT_PATHS:
        _strict_json(bundle[path])


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix() for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_hash_bound_candidate_with_explicit_nonclaims_and_review_stop() -> None:
    bundle = _read_bundle()
    _validate_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "PASS_S5_EXECUTION_GRAPH_V1_RESOLVER_CONTRACT-candidate"
    assert manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert manifest["claims"] == CLAIMS and not any(manifest["claims"].values())
    assert manifest["trust"] == TRUST


def test_native_resolver_evidence_and_bounded_checker_rebuild_twice_without_writes_or_change(monkeypatch) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    original_write_bytes, original_write_text = Path.write_bytes, Path.write_text
    def forbidden_write(*_args, **_kwargs):
        raise AssertionError("resolver evidence rebuild must have no filesystem side effects")
    monkeypatch.setattr(Path, "write_bytes", forbidden_write)
    monkeypatch.setattr(Path, "write_text", forbidden_write)
    first = _artifact_observations()
    second = _artifact_observations()
    monkeypatch.setattr(Path, "write_bytes", original_write_bytes)
    monkeypatch.setattr(Path, "write_text", original_write_text)
    reviewed = _read_bundle()
    assert tuple(first) == ARTIFACT_PATHS and first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    assert _strict_json(first["legacy/differential-v1.json"])["mismatch_count"] == 0
    bvh = _strict_json(first["real-bvh/n3-resolution-v1.json"])
    assert len(bvh["stages"]) == 33 and all(len(stage) == 1 for stage in bvh["stages"])
    assert len(bvh["edges"]) == 186
    telemetry = _strict_json(first["real-bvh/n3-telemetry-v1.json"])
    assert (telemetry["node_count"], telemetry["resource_count"], telemetry["edge_count"], telemetry["stage_count"]) == (33, 14, 186, 33)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def _mutated_bundle(path: str, data: bytes) -> Mapping[str, bytes]:
    original = _read_bundle()
    return MappingProxyType({key: (data if key == path else original[key]) for key in REQUIRED_RELATIVE_PATHS})


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_bundle()
    if attack == "missing": candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added": candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered": candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash": candidate = _mutated_bundle("vectors/planner-v1.json", original["vectors/planner-v1.json"] + b" ")
    else: candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "claim", "status", "review", "legacy", "bool", "float", "duplicate", "nonfinite"))
def test_manifest_rejects_schema_trust_forged_claim_type_duplicate_and_nonfinite_attacks(attack: str) -> None:
    original = _read_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "claim": manifest["claims"]["executor"] = True
    elif attack == "status": manifest["status"] = "PASS_S5_EXECUTION_GRAPH_V1_RESOLVER_CONTRACT"
    elif attack == "review": manifest["review_state"] = "APPROVED"
    elif attack == "legacy": manifest["recovered_legacy_source"]["sha256"] = "0" * 64
    elif attack == "bool": manifest["artifacts"][0]["size"] = True
    elif attack == "float": manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
    if attack == "duplicate": data = original["manifest-v1.json"].replace(b'  "schema":', b'  "schema": "duplicate",\n  "schema":', 1)
    elif attack == "nonfinite": data = original["manifest-v1.json"].replace(b'  "status":', b'  "poison": NaN,\n  "status":', 1)
    else: data = _canonical_json(manifest)
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated_bundle("manifest-v1.json", data))


def test_mutable_bundle_custom_type_and_forged_differential_evidence_are_rejected() -> None:
    original = _read_bundle()
    with pytest.raises(TypeError, match="read-only"):
        _validate_bundle(dict(original))
    mutable = dict(original)
    mutable["vectors/cycle-v1.json"] = bytearray(mutable["vectors/cycle-v1.json"])
    with pytest.raises(TypeError, match="immutable"):
        _validate_bundle(MappingProxyType(mutable))
    class IntSubclass(int):
        pass
    with pytest.raises(TypeError, match="non-exact"):
        _exact_json_node({"poison": IntSubclass(1)})
    valid = LegacyDifferentialEvidenceV1(
        EXHAUSTIVE_CASES_V1, RANDOM_CASES_V1, EXCLUDED_CASES_V1, 0,
        "63fe7b6e5db1383966f54441758420476ff1c3b3603610b838816d63ee8b65ed",
        "80ecc695270d56d20802f603b23c26fcb42b1a845b8b7d1536dac6af2433ae24",
        "35ae8caa613df32e1ba9e1ae6f278e54520e311c7db1d034d62941b82a8c0359",
        "b4ea2baeb90c5e00b534cdb7bbe62572b227d88a65147fe80349196b3c98bee0",
        "8f54e449041f3791d66e61f72d8f87090d9efb40be5ac4af2ba0a89dd4b1ad30")
    with pytest.raises(ValueError, match="mismatch"):
        check_legacy_differential_evidence_v1(replace(valid, mismatch_count=1))
