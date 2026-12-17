"""ResourceModel recording Slice 8: physical-alias ExecutionGraph join."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import json

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import (
    DependencyEdgeV1,
    DependencyReasonV1,
)
from relativity_kernel_dsl.execution_graph_resolver_v1 import (
    ExecutionGraphResolutionErrorV1,
    resolve_execution_graph_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    dump_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterEvidenceKindV1,
    AdapterEvidenceV1,
    AdapterKindV1,
    BindingV1,
    OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1,
    StorageModeV1,
    VisibilityV1,
)
from relativity_kernel_dsl.resource_model_execution_graph_v1 import (
    AliasDependencyReasonV1,
    ResourceModelDependencyEdgeV1,
    ResourceModelExecutionGraphResolutionErrorV1,
    ResourceModelExecutionGraphResolutionV1,
    dump_resource_model_execution_graph_resolution_v1,
    resolve_resource_model_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1,
    DeclarationOriginV1,
    DTypeV1,
    LayoutV1,
    LifetimeV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    ProvenanceReferenceV1,
    ResourceModelValidationErrorV1,
)

SCHEMA = "relativity.execution-graph/v1"
_MATRIX = (
    ("READ", "READ", ()),
    ("READ", "WRITE", ("ALIAS_WAR",)),
    ("READ", "READ_WRITE", ("ALIAS_WAR",)),
    ("WRITE", "READ", ("ALIAS_RAW",)),
    ("WRITE", "WRITE", ("ALIAS_WAW",)),
    ("WRITE", "READ_WRITE", ("ALIAS_RAW", "ALIAS_WAW")),
    ("READ_WRITE", "READ", ("ALIAS_RAW",)),
    ("READ_WRITE", "WRITE", ("ALIAS_WAR", "ALIAS_WAW")),
    ("READ_WRITE", "READ_WRITE", ("ALIAS_RAW", "ALIAS_WAR", "ALIAS_WAW")),
)


def _logical(resource_id: str, length: int) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (length,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST,), LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "execution-graph-alias-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/resource-alias-v1.rfrk", line, 1)


def _graph(
    resource_ids: tuple[str, ...],
    earlier_resource: str,
    later_resource: str,
    earlier_mode: str,
    later_mode: str,
    *,
    reverse_explicit: bool = False,
    same_resource_extra: tuple[str, str, str] | None = None,
) -> ExecutionGraphV1:
    earlier_effects = [EffectV1(earlier_resource, earlier_mode)]
    later_effects = [EffectV1(later_resource, later_mode)]
    if same_resource_extra is not None:
        resource_id, first_mode, second_mode = same_resource_extra
        earlier_effects.append(EffectV1(resource_id, first_mode))
        later_effects.append(EffectV1(resource_id, second_mode))
    return ExecutionGraphV1(
        SCHEMA,
        tuple(ResourceDeclV1(r, r.title(), _origin(i + 1)) for i, r in enumerate(resource_ids)),
        (
            NodeV1("earlier", "Earlier", "COMPUTE", "operations/earlier", tuple(earlier_effects),
                   ("later",) if reverse_explicit else (), None, _origin(20)),
            NodeV1("later", "Later", "COMPUTE", "operations/later", tuple(later_effects),
                   (), None, _origin(21)),
        ),
    )


def _snapshot(allocation: str, generation: int, token: str, *bindings: BindingV1,
              evidence: tuple[AdapterEvidenceV1, ...] = ()) -> PhysicalBindingSnapshotV1:
    capacity = max((b.offset_bytes + b.length_bytes for b in bindings), default=0)
    return PhysicalBindingSnapshotV1(
        allocation, generation, "recording-0", AdapterKindV1.RECORDING_BYTES,
        capacity, StorageModeV1.HOST, VisibilityV1.CPU,
        ReleaseOwnershipV1.ARENA_OWNED, 1, 1,
        OpaqueHandleReferenceV1("recording-0", "buffer", token), evidence, tuple(bindings),
    )


def _case(relation: str, earlier_mode: str, later_mode: str):
    if relation == "EXACT":
        ids = ("root", "view")
        descriptors = (_logical("root", 32), _logical("view", 32))
        bindings = (
            BindingV1("root", 8, 32, "g", "root", None),
            BindingV1("view", 8, 32, "g", "root", "root"),
        )
        effect_ids = ("root", "view")
        overlap = (8, 32)
    elif relation == "PARTIAL":
        ids = ("root", "left", "right")
        descriptors = (_logical("root", 64), _logical("left", 32), _logical("right", 32))
        bindings = (
            BindingV1("root", 0, 64, "g", "root", None),
            BindingV1("left", 0, 32, "g", "root", "root"),
            BindingV1("right", 16, 32, "g", "root", "root"),
        )
        effect_ids = ("left", "right")
        overlap = (16, 16)
    elif relation == "CONTAINS":
        ids = ("root", "view")
        descriptors = (_logical("root", 64), _logical("view", 16))
        bindings = (
            BindingV1("root", 0, 64, "g", "root", None),
            BindingV1("view", 16, 16, "g", "root", "root"),
        )
        effect_ids = ("root", "view")
        overlap = (16, 16)
    else:
        ids = ("root", "view")
        descriptors = (_logical("root", 64), _logical("view", 16))
        bindings = (
            BindingV1("root", 0, 64, "g", "root", None),
            BindingV1("view", 16, 16, "g", "root", "root"),
        )
        effect_ids = ("view", "root")
        overlap = (16, 16)
    graph = _graph(ids, *effect_ids, earlier_mode, later_mode)
    snapshots = (_snapshot("allocation-7", 3, "one", *bindings),)
    return graph, descriptors, snapshots, effect_ids, overlap


def _alias(kind: str, earlier_resource: str, later_resource: str,
           overlap: tuple[int, int]) -> AliasDependencyReasonV1:
    return AliasDependencyReasonV1(
        kind, earlier_resource, later_resource, "allocation-7", 3, overlap[0], overlap[1]
    )


@pytest.mark.parametrize("relation", ("EXACT", "PARTIAL", "CONTAINS", "CONTAINED_BY"))
@pytest.mark.parametrize(("earlier_mode", "later_mode", "kinds"), _MATRIX)
def test_alias_hazard_matrix_across_every_nonempty_interval_relation(
    relation: str, earlier_mode: str, later_mode: str, kinds: tuple[str, ...]
):
    graph, descriptors, snapshots, effect_ids, overlap = _case(
        relation, earlier_mode, later_mode
    )
    result = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    expected_reasons = tuple(_alias(kind, *effect_ids, overlap) for kind in kinds)
    expected_edges = () if not kinds else (
        ResourceModelDependencyEdgeV1("earlier", "later", expected_reasons),
    )
    assert result.edges == expected_edges
    assert tuple(stage.node_ids for stage in result.stages) == (
        (("earlier", "later"),) if not kinds else (("earlier",), ("later",))
    )


@pytest.mark.parametrize("layout", ("DISJOINT", "TOUCHING", "DIFFERENT_ALLOCATION", "DIFFERENT_GENERATION"))
def test_nonoverlap_and_different_authoritative_allocation_keys_add_no_alias(layout: str):
    evidence = (AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, "TRUE"),)
    if layout in {"DISJOINT", "TOUCHING"}:
        descriptors = (_logical("root", 64), _logical("a", 16), _logical("b", 16))
        graph = _graph(("root", "a", "b"), "a", "b", "WRITE", "READ")
        offset = 32 if layout == "DISJOINT" else 16
        snapshots = (_snapshot(
            "allocation", 1, "same",
            BindingV1("root", 0, 64, "g", "root", None),
            BindingV1("a", 0, 16, "g", "root", "root"),
            BindingV1("b", offset, 16, "g", "root", "root"),
        ),)
    else:
        descriptors = (_logical("a", 16), _logical("b", 16))
        graph = _graph(("a", "b"), "a", "b", "WRITE", "READ")
        generation = 2 if layout == "DIFFERENT_GENERATION" else 1
        snapshots = (
            _snapshot("left", 1, "same", BindingV1("a", 0, 16, None, None, None), evidence=evidence),
            _snapshot("right", generation, "same", BindingV1("b", 0, 16, None, None, None), evidence=evidence),
        )
    result = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    assert result.edges == ()
    assert tuple(stage.node_ids for stage in result.stages) == (("earlier", "later"),)


def test_multiple_alias_pairs_union_canonically_after_unchanged_base_reasons():
    ids = ("base", "root", "a", "b")
    descriptors = tuple(_logical(r, 16 if r != "root" else 64) for r in ids)
    graph = _graph(
        ids, "a", "b", "READ_WRITE", "READ_WRITE",
        same_resource_extra=("base", "READ_WRITE", "READ_WRITE"),
    )
    snapshots = (
        _snapshot("base-allocation", 1, "base", BindingV1("base", 0, 16, None, None, None)),
        _snapshot(
            "allocation-7", 3, "alias",
            BindingV1("root", 0, 64, "g", "root", None),
            BindingV1("a", 0, 16, "g", "root", "root"),
            BindingV1("b", 8, 16, "g", "root", "root"),
        ),
    )
    base = resolve_execution_graph_v1(graph)
    result = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    assert base.edges[0].reasons == (
        DependencyReasonV1("RAW", "base"),
        DependencyReasonV1("WAR", "base"),
        DependencyReasonV1("WAW", "base"),
    )
    assert result.edges == (
        ResourceModelDependencyEdgeV1(
            "earlier", "later", base.edges[0].reasons + (
                _alias("ALIAS_RAW", "a", "b", (8, 8)),
                _alias("ALIAS_WAR", "a", "b", (8, 8)),
                _alias("ALIAS_WAW", "a", "b", (8, 8)),
            ),
        ),
    )


def test_two_allocations_contribute_multiple_alias_reasons_in_kind_then_resource_order():
    ids = ("root-1", "a", "b", "root-2", "c", "d")
    descriptors = tuple(_logical(resource_id, 32 if resource_id.startswith("root") else 16)
                        for resource_id in ids)
    graph = ExecutionGraphV1(
        SCHEMA,
        tuple(ResourceDeclV1(r, r, _origin(i + 1)) for i, r in enumerate(ids)),
        (
            NodeV1("earlier", "Earlier", "COMPUTE", "operations/earlier",
                   (EffectV1("c", "READ_WRITE"), EffectV1("a", "READ_WRITE")),
                   (), None, _origin(20)),
            NodeV1("later", "Later", "COMPUTE", "operations/later",
                   (EffectV1("d", "READ_WRITE"), EffectV1("b", "READ_WRITE")),
                   (), None, _origin(21)),
        ),
    )
    snapshots = (
        _snapshot(
            "allocation-7", 3, "one",
            BindingV1("root-1", 0, 32, "g1", "root-1", None),
            BindingV1("a", 0, 16, "g1", "root-1", "root-1"),
            BindingV1("b", 8, 16, "g1", "root-1", "root-1"),
        ),
        _snapshot(
            "allocation-8", 4, "two",
            BindingV1("root-2", 0, 32, "g2", "root-2", None),
            BindingV1("c", 0, 16, "g2", "root-2", "root-2"),
            BindingV1("d", 8, 16, "g2", "root-2", "root-2"),
        ),
    )
    reasons = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots).edges[0].reasons
    assert tuple((reason.kind, reason.earlier_resource_id, reason.later_resource_id)
                 for reason in reasons) == (
        ("ALIAS_RAW", "a", "b"), ("ALIAS_RAW", "c", "d"),
        ("ALIAS_WAR", "a", "b"), ("ALIAS_WAR", "c", "d"),
        ("ALIAS_WAW", "a", "b"), ("ALIAS_WAW", "c", "d"),
    )


def test_forward_explicit_and_alias_reason_share_one_edge_with_explicit_first():
    graph, descriptors, snapshots, _, _ = _case("CONTAINS", "WRITE", "READ")
    object.__setattr__(graph.nodes[1], "depends_on", ("earlier",))
    edge = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots).edges[0]
    assert type(edge) is ResourceModelDependencyEdgeV1
    assert edge.reasons == (
        DependencyReasonV1("EXPLICIT", None),
        _alias("ALIAS_RAW", "root", "view", (16, 16)),
    )


def test_explicit_reason_coexists_byte_for_byte_and_reverse_explicit_forms_deterministic_cycle():
    graph, descriptors, snapshots, _, _ = _case("PARTIAL", "WRITE", "READ")
    object.__setattr__(graph.nodes[0], "depends_on", ("later",))
    with pytest.raises(ResourceModelExecutionGraphResolutionErrorV1) as caught:
        resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    error = caught.value
    assert error.diagnostics[0].code == "EG012"
    assert error.witness.node_ids == ("earlier", "later", "earlier")
    assert error.witness.edges == (
        ResourceModelDependencyEdgeV1(
            "earlier", "later", (_alias("ALIAS_RAW", "left", "right", (16, 16)),)
        ),
        DependencyEdgeV1("later", "earlier", (DependencyReasonV1("EXPLICIT", None),)),
    )
    assert str(error) == "EG012: graph.nodes: cycle detected: earlier -> later -> earlier"


def test_ping_pong_equal_handles_on_distinct_allocations_never_create_false_alias():
    descriptors = (_logical("ping", 16), _logical("pong", 16))
    graph = _graph(("ping", "pong"), "ping", "pong", "WRITE", "READ")
    evidence = (AdapterEvidenceV1(AdapterEvidenceKindV1.HANDLE_IDENTITY_NONAUTHORITATIVE, "TRUE"),)
    snapshots = (
        _snapshot("ping-allocation", 1, "same", BindingV1("ping", 0, 16, None, None, None), evidence=evidence),
        _snapshot("pong-allocation", 1, "same", BindingV1("pong", 0, 16, None, None, None), evidence=evidence),
    )
    assert resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots).edges == ()


def test_no_overlap_preserves_existing_s5_edges_stages_and_static_telemetry_exactly():
    descriptors = (_logical("shared", 16), _logical("other", 16))
    graph = _graph(
        ("shared", "other"), "shared", "shared", "WRITE", "READ"
    )
    snapshots = (
        _snapshot("shared", 1, "shared", BindingV1("shared", 0, 16, None, None, None)),
        _snapshot("other", 1, "other", BindingV1("other", 0, 16, None, None, None)),
    )
    before_graph = dump_execution_graph_v1(graph)
    base = resolve_execution_graph_v1(graph)
    joined = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    assert joined.edges == base.edges
    assert all(type(edge) is DependencyEdgeV1 for edge in joined.edges)
    assert joined.stages == base.stages
    assert joined.resident_candidates is base.resident_candidates == ()
    assert joined.capability_statuses is base.capability_statuses == ()
    assert dump_execution_graph_v1(graph) == before_graph


def test_catalog_mismatch_is_rm015_and_binding_validation_fails_before_graph_resolution():
    graph = _graph(("a", "b"), "a", "b", "WRITE", "READ")
    descriptors = (_logical("a", 16), _logical("c", 16))
    snapshots = (
        _snapshot("a", 1, "a", BindingV1("a", 0, 16, None, None, None)),
        _snapshot("c", 1, "c", BindingV1("c", 0, 16, None, None, None)),
    )
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    assert caught.value.diagnostic.code == "RM015"
    assert caught.value.diagnostic.path == "logical_descriptors"

    valid_descriptors = (_logical("a", 16), _logical("b", 16))
    forged = _snapshot("allocation", 1, "one", BindingV1("a", 0, 16, None, None, None))
    object.__setattr__(forged, "generation", 0)
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        resolve_resource_model_execution_graph_v1(graph, valid_descriptors, (forged,))
    assert caught.value.diagnostic.code != "RM015"


def test_same_allocation_stale_generation_is_rejected_not_treated_as_nonalias():
    descriptors = (_logical("root", 32), _logical("view", 16))
    graph = _graph(("root", "view"), "root", "view", "WRITE", "READ")
    snapshots = (
        _snapshot("allocation", 1, "same", BindingV1("root", 0, 32, "g", "root", None)),
        _snapshot("allocation", 2, "same", BindingV1("view", 0, 16, "g", "root", "root")),
    )
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    assert caught.value.diagnostic.code in {"RM002", "RM006", "RM007"}


def test_alias_reason_edge_resolution_and_cycle_records_are_exact_frozen_slotted_values():
    reason = _alias("ALIAS_RAW", "root", "view", (8, 16))
    edge = ResourceModelDependencyEdgeV1("a", "b", (reason,))
    assert tuple(field.name for field in fields(AliasDependencyReasonV1)) == (
        "kind", "earlier_resource_id", "later_resource_id", "allocation_id", "generation",
        "overlap_offset_bytes", "overlap_length_bytes",
    )
    assert tuple(field.name for field in fields(ResourceModelDependencyEdgeV1)) == (
        "source_id", "destination_id", "reasons",
    )
    assert not hasattr(reason, "__dict__") and not hasattr(edge, "__dict__")
    with pytest.raises(FrozenInstanceError):
        reason.kind = "ALIAS_WAR"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        edge.reasons = ()  # type: ignore[misc]
    for bad_kind in ("RAW", "ALIAS_RAR", "alias_raw", ""):
        with pytest.raises((TypeError, ValueError)):
            AliasDependencyReasonV1(bad_kind, "a", "b", "allocation", 1, 0, 1)


def test_join_is_deterministic_canonical_json_and_concurrent_without_execution_surface():
    graph, descriptors, snapshots, _, _ = _case("PARTIAL", "READ_WRITE", "READ_WRITE")
    expected = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    expected_json = dump_resource_model_execution_graph_resolution_v1(expected)
    assert json.loads(expected_json)["edges"][0]["reasons"][0] == {
        "allocation_id": "allocation-7", "earlier_resource_id": "left", "generation": 3,
        "kind": "ALIAS_RAW", "later_resource_id": "right", "overlap_length_bytes": 16,
        "overlap_offset_bytes": 16,
    }
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(
            lambda _: resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots),
            range(128),
        ))
    assert observed == (expected,) * 128
    assert all(result is not expected for result in observed)
    assert {dump_resource_model_execution_graph_resolution_v1(result) for result in observed} == {expected_json}

    module = __import__("relativity_kernel_dsl.resource_model_execution_graph_v1", fromlist=("*",))
    package = __import__("relativity_kernel_dsl", fromlist=("*",))
    assert not hasattr(package, "resolve_resource_model_execution_graph_v1")
    assert {"execute", "dispatch", "submit", "wait", "Adapter", "TelemetryV1"}.isdisjoint(vars(module))
    assert type(expected) is ResourceModelExecutionGraphResolutionV1


def test_logical_snapshot_and_binding_tuple_permutations_do_not_override_graph_declaration_order():
    graph, descriptors, snapshots, _, _ = _case("PARTIAL", "READ_WRITE", "READ_WRITE")
    expected = resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    snapshot = snapshots[0]
    permuted_snapshot = PhysicalBindingSnapshotV1(
        snapshot.allocation_id, snapshot.generation, snapshot.adapter_id, snapshot.adapter_kind,
        snapshot.requested_capacity_bytes, snapshot.storage_mode, snapshot.visibility,
        snapshot.release_ownership, snapshot.requested_alignment,
        snapshot.adapter_required_alignment, snapshot.handle_reference,
        snapshot.adapter_evidence, tuple(reversed(snapshot.bindings)),
    )
    observed = resolve_resource_model_execution_graph_v1(
        graph, tuple(reversed(descriptors)), (permuted_snapshot,)
    )
    assert observed == expected
    assert dump_resource_model_execution_graph_resolution_v1(observed) == (
        dump_resource_model_execution_graph_resolution_v1(expected)
    )
