"""ExecutionGraph-v1 resolver Slice 9: reviewed capabilities and static telemetry."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json

import pytest

from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    ARTIFACT_ROUTE_UNAPPROVED,
    HEADLESS_CONTRACT_ONLY,
    HEADLESS_EXECUTABLE,
    S4_CAPABILITY_CATALOG_V1,
    TARGET_UNSUPPORTED,
    UNKNOWN_CAPABILITY,
    UNSUPPORTED,
    CapabilityCatalogEntryV1,
    CapabilityCatalogV1,
    CapabilityClassificationErrorV1,
    CapabilityIdentityV1,
    CapabilityStatusV1,
    ResolutionTelemetryV1,
    classify_and_measure_execution_graph_v1,
    dump_capability_catalog_v1,
    dump_resolution_telemetry_v1,
    hash_capability_catalog_v1,
    hash_resolution_telemetry_v1,
)
from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import (
    LegacyGraphSnapshotV1,
    LegacyPassSnapshotV1,
    adapt_legacy_snapshot_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    SCHEMA_V1,
)


def _origin(line: int) -> Origin:
    return Origin("test", "tests/slice9.eg", line, 1)


def _graph(operation_refs=("op/write", "op/read", "op/host")) -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA_V1,
        (ResourceDeclV1("a", "A", _origin(1)), ResourceDeclV1("b", "B", _origin(2))),
        (
            NodeV1("write", "Write", "COMPUTE", operation_refs[0],
                   (EffectV1("a", "WRITE"), EffectV1("b", "READ")), (), None, _origin(3)),
            NodeV1("read", "Read", "RENDER", operation_refs[1],
                   (EffectV1("a", "READ"), EffectV1("b", "READ_WRITE")), (), "b", _origin(4)),
            NodeV1("host", "Host", "HOST", operation_refs[2],
                   (EffectV1("a", "READ_WRITE"),), ("read",), None, _origin(5)),
        ),
    )


def _entry(operation_ref: str, status: str, reason=None, *, capability=None,
           route="private-headless", target="headless", evidence="1" * 64):
    identity = CapabilityIdentityV1(
        operation_ref, capability or f"cap/{operation_ref}", route, target
    )
    return CapabilityCatalogEntryV1(identity, status, reason, evidence)


def _catalog(*entries) -> CapabilityCatalogV1:
    return CapabilityCatalogV1(tuple(entries))


def test_exact_s4_catalog_fixes_reviewed_statuses_and_f64_metal_non_substitution():
    observed = {
        entry.identity.operation_ref: (
            entry.identity.capability, entry.identity.artifact_route,
            entry.identity.target, entry.status, entry.unsupported_reason,
        )
        for entry in S4_CAPABILITY_CATALOG_V1.entries
    }
    assert observed == {
        "s4/reduce-v1": ("reduce_region_unordered_v1", "reduce-v1-direct", "headless", HEADLESS_EXECUTABLE, None),
        "s4/scan-v1": ("scan_region_u32_add_v1", "scan-v1-direct", "headless", HEADLESS_EXECUTABLE, None),
        "s4/compact-v1": ("compact_region_u32_nonzero_v1", "compact-v1-direct", "headless", HEADLESS_EXECUTABLE, None),
        "s4/segmented-reduce-v1": ("segmented_reduce_csr_f64_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None),
        "s4/scratch-v1": ("scratch_workgroup_u32x256_serial_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None),
        "s4/execution-scope-v1": ("execution_scope_ir_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None),
        "s4/synchronization-v1": ("synchronization_cooperative_histogram_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None),
        "s4/segmented-reduce-v1/f64-metal": ("segmented_reduce_csr_f64_v1", "metal", "metal-f64", UNSUPPORTED, TARGET_UNSUPPORTED),
    }
    graph = _graph(("s4/segmented-reduce-v1/f64-metal", "s4/segmented-reduce-v1", "s4/reduce-v1"))
    result = classify_and_measure_execution_graph_v1(graph, S4_CAPABILITY_CATALOG_V1)
    assert tuple((row.node_id, row.status, row.unsupported_reason)
                 for row in result.classifications) == (
        ("write", UNSUPPORTED, TARGET_UNSUPPORTED),
        ("read", HEADLESS_CONTRACT_ONLY, None),
        ("host", HEADLESS_EXECUTABLE, None),
    )
    assert result.classifications[0].evidence.identity.capability == "segmented_reduce_csr_f64_v1"
    assert "f32" not in dump_capability_catalog_v1(S4_CAPABILITY_CATALOG_V1).lower()


def test_classification_is_catalog_derived_unknown_defaults_unsupported_and_node_names_cannot_assert_status():
    graph = _graph((HEADLESS_EXECUTABLE, "op/known", "op/unknown"))
    catalog = _catalog(
        _entry(HEADLESS_EXECUTABLE, HEADLESS_CONTRACT_ONLY),
        _entry("op/known", UNSUPPORTED, ARTIFACT_ROUTE_UNAPPROVED),
    )
    result = classify_and_measure_execution_graph_v1(graph, catalog)
    assert tuple((row.status, row.unsupported_reason) for row in result.classifications) == (
        (HEADLESS_CONTRACT_ONLY, None),
        (UNSUPPORTED, ARTIFACT_ROUTE_UNAPPROVED),
        (UNSUPPORTED, UNKNOWN_CAPABILITY),
    )
    assert tuple(d.code for d in result.diagnostics) == ("EG014", "EG014")
    assert result.diagnostics[0].path == "graph.nodes[1].operation_ref"
    assert result.classifications[2].evidence.catalog_entry_sha256 is None


def test_all_statuses_and_unsupported_reasons_have_structured_eg014_evidence():
    graph = _graph(("op/exec", "op/target", "op/route"))
    result = classify_and_measure_execution_graph_v1(graph, _catalog(
        _entry("op/exec", HEADLESS_EXECUTABLE),
        _entry("op/target", UNSUPPORTED, TARGET_UNSUPPORTED),
        _entry("op/route", UNSUPPORTED, ARTIFACT_ROUTE_UNAPPROVED),
    ))
    assert result.telemetry.status_counts == (
        CapabilityStatusV1(HEADLESS_EXECUTABLE, 1),
        CapabilityStatusV1(HEADLESS_CONTRACT_ONLY, 0),
        CapabilityStatusV1(UNSUPPORTED, 2),
    )
    assert tuple(d.code for d in result.diagnostics) == ("EG014", "EG014")
    for row in result.classifications:
        assert row.evidence.node_id == row.node_id
        assert row.evidence.catalog_sha256 == hash_capability_catalog_v1(result.catalog)


def test_static_telemetry_contains_only_declaration_facts_and_no_rar_or_dynamic_claims():
    graph = _graph()
    result = classify_and_measure_execution_graph_v1(graph, _catalog(
        _entry("op/write", HEADLESS_EXECUTABLE),
        _entry("op/read", HEADLESS_CONTRACT_ONLY),
        _entry("op/host", UNSUPPORTED, TARGET_UNSUPPORTED),
    ))
    telemetry = result.telemetry
    assert tuple(field.name for field in fields(ResolutionTelemetryV1)) == (
        "node_count", "resource_count", "edge_count", "stage_count", "nodes_per_stage",
        "reason_counts", "node_kind_counts", "status_counts", "resource_participants",
        "legacy_candidate_ids",
    )
    assert (telemetry.node_count, telemetry.resource_count, telemetry.edge_count,
            telemetry.stage_count, telemetry.nodes_per_stage) == (3, 2, 3, 3, (1, 1, 1))
    assert tuple((x.name, x.count) for x in telemetry.reason_counts) == (
        ("RAW", 2), ("WAR", 2), ("WAW", 1), ("EXPLICIT", 1),
    )
    assert tuple((x.name, x.count) for x in telemetry.node_kind_counts) == (
        ("COMPUTE", 1), ("RENDER", 1), ("HOST", 1),
    )
    assert tuple((x.resource_id, x.reader_node_ids, x.writer_node_ids,
                  x.has_host_reader, x.has_host_writer) for x in telemetry.resource_participants) == (
        ("a", ("read", "host"), ("write", "host"), True, True),
        ("b", ("write", "read"), ("read",), False, False),
    )
    document = json.loads(dump_resolution_telemetry_v1(telemetry))
    forbidden = ("rar", "timing", "concurrency", "residency", "transfer", "bytes",
                 "allocation", "duration", "latency")
    lowered = json.dumps(document, sort_keys=True).lower()
    assert all(word not in lowered for word in forbidden)


def test_legacy_candidate_ids_are_absent_normally_and_present_only_from_exact_adaptation():
    graph = _graph()
    catalog = _catalog()
    assert classify_and_measure_execution_graph_v1(graph, catalog).telemetry.legacy_candidate_ids == ()
    snapshot = LegacyGraphSnapshotV1((
        LegacyPassSnapshotV1("w", "compute", (), ("x",), None, True),
        LegacyPassSnapshotV1("r", "compute", ("x",), (), None, True),
    ))
    adaptation = adapt_legacy_snapshot_v1(snapshot)
    result = classify_and_measure_execution_graph_v1(
        adaptation.graph, catalog, legacy_adaptation=adaptation
    )
    assert result.telemetry.legacy_candidate_ids == ("x",)
    with pytest.raises(ValueError, match="same exact graph"):
        classify_and_measure_execution_graph_v1(graph, catalog, legacy_adaptation=adaptation)


def test_catalog_and_nested_records_are_exact_frozen_slotted_owned_and_duplicate_free():
    identity = CapabilityIdentityV1("op/a", "cap/a", "route/a", "target/a")
    entry = CapabilityCatalogEntryV1(identity, HEADLESS_EXECUTABLE, None, "a" * 64)
    catalog = CapabilityCatalogV1((entry,))
    for value in (identity, entry, catalog):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(value)[0].name, None)
    with pytest.raises(TypeError):
        CapabilityCatalogV1([entry])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alias"):
        CapabilityCatalogV1((entry, entry))
    with pytest.raises(ValueError, match="duplicate operation_ref"):
        CapabilityCatalogV1((entry, _entry("op/a", HEADLESS_CONTRACT_ONLY)))
    with pytest.raises(ValueError):
        CapabilityCatalogEntryV1(identity, HEADLESS_EXECUTABLE, TARGET_UNSUPPORTED, "a" * 64)
    with pytest.raises(ValueError):
        CapabilityCatalogEntryV1(identity, UNSUPPORTED, None, "a" * 64)


def test_hostile_subclasses_mutable_nested_types_and_forged_catalog_fail_as_eg014_before_resolution():
    class TupleSubclass(tuple):
        pass
    class EntrySubclass(CapabilityCatalogEntryV1):
        pass

    entry = _entry("op/write", HEADLESS_EXECUTABLE)
    forged = object.__new__(CapabilityCatalogV1)
    object.__setattr__(forged, "entries", TupleSubclass((entry,)))
    with pytest.raises(CapabilityClassificationErrorV1) as caught:
        classify_and_measure_execution_graph_v1(_graph(), forged)
    assert caught.value.diagnostics[0].code == "EG014"
    assert caught.value.diagnostics[0].path == "catalog"
    assert caught.value.evidence.catalog_sha256 is None

    forged2 = object.__new__(CapabilityCatalogV1)
    object.__setattr__(forged2, "entries", (object.__new__(EntrySubclass),))
    with pytest.raises(CapabilityClassificationErrorV1):
        classify_and_measure_execution_graph_v1(_graph(), forged2)


def test_catalog_forgery_mutation_and_unknown_promotion_are_fail_closed():
    catalog = _catalog(_entry("op/write", HEADLESS_EXECUTABLE))
    forged = object.__new__(CapabilityCatalogEntryV1)
    object.__setattr__(forged, "identity", catalog.entries[0].identity)
    object.__setattr__(forged, "status", "HEADLESS_EXECUTABLE")
    object.__setattr__(forged, "unsupported_reason", UNKNOWN_CAPABILITY)
    object.__setattr__(forged, "evidence_sha256", "1" * 64)
    bad_catalog = object.__new__(CapabilityCatalogV1)
    object.__setattr__(bad_catalog, "entries", (forged,))
    with pytest.raises(CapabilityClassificationErrorV1):
        classify_and_measure_execution_graph_v1(_graph(), bad_catalog)

    unknown = classify_and_measure_execution_graph_v1(_graph(("missing", "missing2", "missing3")), catalog)
    assert all(row.status == UNSUPPORTED for row in unknown.classifications)
    assert all(row.unsupported_reason == UNKNOWN_CAPABILITY for row in unknown.classifications)


def test_varied_catalog_status_reason_and_hash_never_change_edges_or_stages():
    graph = _graph()
    catalogs = (
        _catalog(),
        _catalog(_entry("op/write", HEADLESS_EXECUTABLE, evidence="0" * 64)),
        _catalog(_entry("op/write", HEADLESS_CONTRACT_ONLY, evidence="1" * 64)),
        _catalog(_entry("op/write", UNSUPPORTED, TARGET_UNSUPPORTED, evidence="2" * 64)),
        _catalog(_entry("op/write", UNSUPPORTED, ARTIFACT_ROUTE_UNAPPROVED, evidence="3" * 64)),
    )
    results = tuple(classify_and_measure_execution_graph_v1(graph, catalog) for catalog in catalogs)
    assert len({result.resolution.edges for result in results}) == 1
    assert len({result.resolution.stages for result in results}) == 1
    assert len({result.telemetry.nodes_per_stage for result in results}) == 1
    assert len({result.telemetry.edge_count for result in results}) == 1


def test_catalog_and_telemetry_json_and_hash_are_canonical_deterministic_ascii():
    catalog = _catalog(_entry("op/é", HEADLESS_CONTRACT_ONLY, capability="cap/é"))
    graph = _graph(("op/é", "unknown/β", "unknown/γ"))
    first = classify_and_measure_execution_graph_v1(graph, catalog)
    second = classify_and_measure_execution_graph_v1(graph, catalog)
    catalog_json = dump_capability_catalog_v1(catalog)
    telemetry_json = dump_resolution_telemetry_v1(first.telemetry)
    assert catalog_json.endswith("\n") and telemetry_json.endswith("\n")
    assert catalog_json.isascii() and telemetry_json.isascii()
    assert json.dumps(json.loads(catalog_json), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n" == catalog_json
    assert first == second
    assert hash_capability_catalog_v1(catalog) == hashlib.sha256(catalog_json.encode("ascii")).hexdigest()
    assert hash_resolution_telemetry_v1(first.telemetry) == hashlib.sha256(telemetry_json.encode("ascii")).hexdigest()
