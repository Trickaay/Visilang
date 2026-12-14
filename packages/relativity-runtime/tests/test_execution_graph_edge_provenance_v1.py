"""ExecutionGraph-v1 resolver Slice 4: multi-resource edge provenance union."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import (
    DependencyEdgeV1,
    DependencyReasonV1,
    derive_dependency_edges_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
)


SCHEMA = "relativity.execution-graph/v1"


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/edge-provenance-v1.rfrk", line, 1)


def _graph(
    resource_ids: tuple[str, ...],
    nodes: tuple[tuple[str, tuple[tuple[str, str], ...], tuple[str, ...]], ...],
) -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA,
        tuple(ResourceDeclV1(resource_id, resource_id.title(), _origin(index + 1))
              for index, resource_id in enumerate(resource_ids)),
        tuple(
            NodeV1(
                node_id,
                node_id.title(),
                "COMPUTE",
                f"operations/{node_id}-v1",
                tuple(EffectV1(resource_id, mode) for resource_id, mode in effects),
                depends_on,
                None,
                _origin(20 + index),
            )
            for index, (node_id, effects, depends_on) in enumerate(nodes)
        ),
    )


def _reads(mode: str) -> bool:
    return mode in {"READ", "READ_WRITE"}


def _writes(mode: str) -> bool:
    return mode in {"WRITE", "READ_WRITE"}


def _independent_expected(graph: ExecutionGraphV1) -> tuple[DependencyEdgeV1, ...]:
    """Recompute the contract without using production derivation helpers."""
    node_positions = {node.id: index for index, node in enumerate(graph.nodes)}
    modes = {
        node.id: {effect.resource_id: effect.mode for effect in node.effects}
        for node in graph.nodes
    }
    reasons_by_pair: dict[tuple[str, str], list[DependencyReasonV1]] = {}

    for destination in graph.nodes:
        for source_id in destination.depends_on:
            reasons_by_pair.setdefault((source_id, destination.id), []).append(
                DependencyReasonV1("EXPLICIT", None)
            )

    for destination_index, destination in enumerate(graph.nodes):
        for source in graph.nodes[:destination_index]:
            pair = (source.id, destination.id)
            for kind in ("RAW", "WAR", "WAW"):
                for resource in graph.resources:
                    source_mode = modes[source.id].get(resource.id)
                    destination_mode = modes[destination.id].get(resource.id)
                    if source_mode is None or destination_mode is None:
                        continue
                    is_hazard = (
                        kind == "RAW" and _writes(source_mode) and _reads(destination_mode)
                        or kind == "WAR" and _reads(source_mode) and _writes(destination_mode)
                        or kind == "WAW" and _writes(source_mode) and _writes(destination_mode)
                    )
                    if is_hazard:
                        reasons_by_pair.setdefault(pair, []).append(
                            DependencyReasonV1(kind, resource.id)
                        )

    return tuple(
        DependencyEdgeV1(source_id, destination_id, tuple(reasons_by_pair[(source_id, destination_id)]))
        for source_id, destination_id in sorted(
            reasons_by_pair,
            key=lambda pair: (node_positions[pair[1]], node_positions[pair[0]]),
        )
    )


def test_multiple_resources_union_same_and_different_hazards_in_canonical_order():
    graph = _graph(
        ("alpha", "beta", "gamma", "delta"),
        (
            ("source", (("delta", "READ_WRITE"), ("gamma", "READ"),
                        ("beta", "WRITE"), ("alpha", "WRITE")), ()),
            ("destination", (("gamma", "WRITE"), ("alpha", "READ"),
                             ("delta", "READ_WRITE"), ("beta", "READ")), ()),
        ),
    )

    observed = derive_dependency_edges_v1(graph)
    assert observed == (
        DependencyEdgeV1(
            "source",
            "destination",
            (
                DependencyReasonV1("RAW", "alpha"),
                DependencyReasonV1("RAW", "beta"),
                DependencyReasonV1("RAW", "delta"),
                DependencyReasonV1("WAR", "gamma"),
                DependencyReasonV1("WAR", "delta"),
                DependencyReasonV1("WAW", "delta"),
            ),
        ),
    )
    assert observed == _independent_expected(graph)


def test_explicit_and_all_hazard_classes_coexist_on_one_edge():
    graph = _graph(
        ("shared",),
        (
            ("producer", (("shared", "READ_WRITE"),), ()),
            ("consumer", (("shared", "READ_WRITE"),), ("producer",)),
        ),
    )

    observed = derive_dependency_edges_v1(graph)
    assert observed == (
        DependencyEdgeV1(
            "producer",
            "consumer",
            (
                DependencyReasonV1("EXPLICIT", None),
                DependencyReasonV1("RAW", "shared"),
                DependencyReasonV1("WAR", "shared"),
                DependencyReasonV1("WAW", "shared"),
            ),
        ),
    )
    assert observed == _independent_expected(graph)


def test_rar_resource_adds_no_reason_but_another_resource_hazard_remains_mandatory():
    graph = _graph(
        ("rar", "hazard"),
        (
            ("first", (("rar", "READ"), ("hazard", "WRITE")), ()),
            ("second", (("rar", "READ"), ("hazard", "READ")), ()),
        ),
    )
    expected = (
        DependencyEdgeV1("first", "second", (DependencyReasonV1("RAW", "hazard"),)),
    )
    assert derive_dependency_edges_v1(graph) == expected
    assert derive_dependency_edges_v1(graph) == _independent_expected(graph)


def test_effect_and_dependency_tuple_permutations_do_not_change_canonical_edges():
    resources = ("left", "right")
    graph_a = _graph(
        resources,
        (
            ("a", (("right", "WRITE"), ("left", "WRITE")), ()),
            ("b", (("right", "READ"), ("left", "READ")), ("a",)),
            ("c", (), ()),
            ("d", (), ("c", "a")),
        ),
    )
    graph_b = _graph(
        resources,
        (
            ("a", (("left", "WRITE"), ("right", "WRITE")), ()),
            ("b", (("left", "READ"), ("right", "READ")), ("a",)),
            ("c", (), ()),
            ("d", (), ("a", "c")),
        ),
    )

    expected = (
        DependencyEdgeV1(
            "a", "b",
            (
                DependencyReasonV1("EXPLICIT", None),
                DependencyReasonV1("RAW", "left"),
                DependencyReasonV1("RAW", "right"),
            ),
        ),
        DependencyEdgeV1("a", "d", (DependencyReasonV1("EXPLICIT", None),)),
        DependencyEdgeV1("c", "d", (DependencyReasonV1("EXPLICIT", None),)),
    )
    assert derive_dependency_edges_v1(graph_a) == expected
    assert derive_dependency_edges_v1(graph_b) == expected
    assert expected == _independent_expected(graph_a) == _independent_expected(graph_b)


def test_reverse_explicit_edge_and_forward_hazard_both_survive_without_cycle_rejection():
    graph = _graph(
        ("shared",),
        (
            ("earlier", (("shared", "WRITE"),), ("later",)),
            ("later", (("shared", "READ"),), ()),
        ),
    )

    observed = derive_dependency_edges_v1(graph)
    assert observed == (
        DependencyEdgeV1("later", "earlier", (DependencyReasonV1("EXPLICIT", None),)),
        DependencyEdgeV1("earlier", "later", (DependencyReasonV1("RAW", "shared"),)),
    )
    assert observed == _independent_expected(graph)


def test_direct_all_pairs_hazards_are_retained_without_last_writer_reduction():
    graph = _graph(
        ("shared",),
        tuple((node_id, (("shared", "WRITE"),), ()) for node_id in ("first", "second", "third")),
    )
    expected = tuple(
        DependencyEdgeV1(source, destination, (DependencyReasonV1("WAW", "shared"),))
        for source, destination in (
            ("first", "second"),
            ("first", "third"),
            ("second", "third"),
        )
    )
    assert derive_dependency_edges_v1(graph) == expected
    assert expected == _independent_expected(graph)


def test_reason_types_enforce_explicit_without_resource_and_hazards_with_resource():
    explicit = DependencyReasonV1("EXPLICIT", None)
    raw = DependencyReasonV1("RAW", "shared")
    assert tuple(field.name for field in fields(DependencyReasonV1)) == ("kind", "resource_id")
    assert type(explicit) is DependencyReasonV1 and explicit.resource_id is None
    assert type(raw.resource_id) is str
    assert not hasattr(explicit, "__dict__")
    with pytest.raises(FrozenInstanceError):
        explicit.resource_id = "shared"  # type: ignore[misc]

    for kind in ("RAW", "WAR", "WAW"):
        with pytest.raises((TypeError, ValueError)):
            DependencyReasonV1(kind, None)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        DependencyReasonV1("EXPLICIT", "shared")
    for kind in ("RAR", "explicit", ""):
        with pytest.raises((TypeError, ValueError)):
            DependencyReasonV1(kind, None)  # type: ignore[arg-type]


def test_provenance_derivation_is_deterministic_and_concurrent():
    graph = _graph(
        ("a", "b"),
        (
            ("n0", (("a", "READ_WRITE"), ("b", "WRITE")), ("n2",)),
            ("n1", (("a", "READ_WRITE"), ("b", "READ")), ("n0",)),
            ("n2", (("a", "WRITE"), ("b", "WRITE")), ("n1",)),
        ),
    )
    expected = _independent_expected(graph)

    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: derive_dependency_edges_v1(graph), range(128)))

    assert observed == (expected,) * 128
    assert all(result is not expected for result in observed)
