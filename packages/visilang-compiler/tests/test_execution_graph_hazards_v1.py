"""ExecutionGraph-v1 resolver Slice 3 historical hazard coverage."""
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
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
)


SCHEMA = "relativity.execution-graph/v1"
_HAZARD_MATRIX = (
    ("READ", "READ", ()),
    ("READ", "WRITE", ("WAR",)),
    ("READ", "READ_WRITE", ("WAR",)),
    ("WRITE", "READ", ("RAW",)),
    ("WRITE", "WRITE", ("WAW",)),
    ("WRITE", "READ_WRITE", ("RAW", "WAW")),
    ("READ_WRITE", "READ", ("RAW",)),
    ("READ_WRITE", "WRITE", ("WAR", "WAW")),
    ("READ_WRITE", "READ_WRITE", ("RAW", "WAR", "WAW")),
)


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/hazards-v1.rfrk", line, 1)


def _resource(resource_id: str, line: int) -> ResourceDeclV1:
    return ResourceDeclV1(resource_id, resource_id.title(), _origin(line))


def _node(
    node_id: str,
    effect: EffectV1,
    *,
    display_name: str | None = None,
    depends_on: tuple[str, ...] = (),
    line: int,
) -> NodeV1:
    return NodeV1(
        node_id,
        display_name or node_id.title(),
        "COMPUTE",
        f"operations/{node_id}-v1",
        (effect,),
        depends_on,
        None,
        _origin(line),
    )


def _two_node_graph(
    earlier_mode: str,
    later_mode: str,
    *,
    earlier_resource: str = "shared",
    later_resource: str = "shared",
    earlier_id: str = "earlier",
    later_id: str = "later",
    earlier_depends_on: tuple[str, ...] = (),
) -> ExecutionGraphV1:
    resource_ids = tuple(dict.fromkeys((earlier_resource, later_resource)))
    return ExecutionGraphV1(
        SCHEMA,
        tuple(_resource(resource_id, index + 1) for index, resource_id in enumerate(resource_ids)),
        (
            _node(
                earlier_id,
                EffectV1(earlier_resource, earlier_mode),
                depends_on=earlier_depends_on,
                line=10,
            ),
            _node(later_id, EffectV1(later_resource, later_mode), line=11),
        ),
    )


@pytest.mark.parametrize(("earlier_mode", "later_mode", "reason_kinds"), _HAZARD_MATRIX)
def test_complete_two_node_single_resource_hazard_matrix(
    earlier_mode: str,
    later_mode: str,
    reason_kinds: tuple[str, ...],
):
    observed = derive_dependency_edges_v1(_two_node_graph(earlier_mode, later_mode))
    expected = () if not reason_kinds else (
        DependencyEdgeV1(
            "earlier",
            "later",
            tuple(DependencyReasonV1(kind, "shared") for kind in reason_kinds),
        ),
    )
    assert observed == expected


@pytest.mark.parametrize(("earlier_mode", "later_mode", "reason_kinds"), _HAZARD_MATRIX)
def test_disjoint_resources_never_create_a_hazard_edge(
    earlier_mode: str,
    later_mode: str,
    reason_kinds: tuple[str, ...],
):
    del reason_kinds
    graph = _two_node_graph(
        earlier_mode,
        later_mode,
        earlier_resource="left",
        later_resource="right",
    )
    assert derive_dependency_edges_v1(graph) == ()


def test_reason_and_edge_records_are_exact_frozen_slotted_tuple_owned_values():
    reasons = (
        DependencyReasonV1("RAW", "shared"),
        DependencyReasonV1("WAR", "shared"),
        DependencyReasonV1("WAW", "shared"),
    )
    edge = DependencyEdgeV1("source", "destination", reasons)

    assert tuple(field.name for field in fields(DependencyReasonV1)) == ("kind", "resource_id")
    assert tuple(field.name for field in fields(DependencyEdgeV1)) == (
        "source_id", "destination_id", "reasons",
    )
    assert not hasattr(edge, "__dict__")
    assert all(not hasattr(reason, "__dict__") for reason in reasons)
    assert type(edge.reasons) is tuple
    with pytest.raises(FrozenInstanceError):
        edge.source_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        reasons[0].kind = "WAR"  # type: ignore[misc]

    class StringSubclass(str):
        pass

    class TupleSubclass(tuple):
        pass

    class Throwing:
        def __getattribute__(self, name: str):
            raise RuntimeError(name)

        def __hash__(self):
            raise RuntimeError("hash")

        def __eq__(self, other: object):
            raise RuntimeError("equality")

        def __repr__(self):
            raise RuntimeError("repr")

    for bad_kind in ("RAR", "raw", "", StringSubclass("RAW"), Throwing()):
        with pytest.raises((TypeError, ValueError)):
            DependencyReasonV1(bad_kind, "shared")  # type: ignore[arg-type]
    for bad_resource in ("", "/absolute", StringSubclass("shared"), Throwing()):
        with pytest.raises((TypeError, ValueError)):
            DependencyReasonV1("RAW", bad_resource)  # type: ignore[arg-type]
    for bad_id in ("", "/absolute", StringSubclass("source"), Throwing()):
        with pytest.raises((TypeError, ValueError)):
            DependencyEdgeV1(bad_id, "destination", ())  # type: ignore[arg-type]
    for bad_reasons in ([], TupleSubclass(()), (object(),)):
        with pytest.raises((TypeError, ValueError)):
            DependencyEdgeV1("source", "destination", bad_reasons)  # type: ignore[arg-type]


def test_one_edge_carries_reasons_in_raw_war_waw_order_and_edges_follow_node_declarations():
    graph = ExecutionGraphV1(
        SCHEMA,
        (_resource("shared", 1),),
        tuple(
            _node(node_id, EffectV1("shared", "READ_WRITE"), line=10 + index)
            for index, node_id in enumerate(("z-last-lexically", "middle", "a-first-lexically"))
        ),
    )
    observed = derive_dependency_edges_v1(graph)
    assert tuple((edge.source_id, edge.destination_id) for edge in observed) == (
        ("z-last-lexically", "middle"),
        ("z-last-lexically", "a-first-lexically"),
        ("middle", "a-first-lexically"),
    )
    assert all(
        tuple(reason.kind for reason in edge.reasons) == ("RAW", "WAR", "WAW")
        for edge in observed
    )
    assert all(tuple(reason.resource_id for reason in edge.reasons) == ("shared",) * 3 for edge in observed)


def test_hazard_direction_uses_declaration_order_while_reverse_explicit_edge_survives():
    graph = _two_node_graph(
        "WRITE",
        "READ",
        earlier_id="z-source",
        later_id="a-destination",
        earlier_depends_on=("a-destination",),
    )
    object.__setattr__(graph.nodes[0], "display_name", "ZZZ")
    object.__setattr__(graph.nodes[1], "display_name", "AAA")

    assert derive_dependency_edges_v1(graph) == (
        DependencyEdgeV1(
            "a-destination",
            "z-source",
            (DependencyReasonV1("EXPLICIT", None),),
        ),
        DependencyEdgeV1(
            "z-source",
            "a-destination",
            (DependencyReasonV1("RAW", "shared"),),
        ),
    )


def test_derivation_validates_first_and_fails_closed_without_hostile_protocol_calls():
    malformed = _two_node_graph("WRITE", "READ")
    object.__setattr__(malformed, "nodes", list(malformed.nodes))
    with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
        derive_dependency_edges_v1(malformed)
    assert caught.value.diagnostics[0].code == "EG001"

    class Throwing:
        def __getattribute__(self, name: str):
            raise RuntimeError(name)

        def __hash__(self):
            raise RuntimeError("hash")

        def __eq__(self, other: object):
            raise RuntimeError("equality")

        def __repr__(self):
            raise RuntimeError("repr")

    hostile = _two_node_graph("WRITE", "READ")
    object.__setattr__(hostile.nodes[0], "effects", (Throwing(),))
    with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
        derive_dependency_edges_v1(hostile)
    assert caught.value.diagnostics[0].code == "EG001"


def test_derivation_is_pure_deterministic_and_concurrent():
    graph = _two_node_graph("READ_WRITE", "READ_WRITE")
    expected = derive_dependency_edges_v1(graph)

    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: derive_dependency_edges_v1(graph), range(128)))

    assert observed == (expected,) * 128
    assert all(result is not expected for result in observed)


def test_slice3_module_has_no_stages_cycles_legacy_or_public_export():
    module = __import__("relativity_kernel_dsl.execution_graph_hazards_v1", fromlist=("*",))
    forbidden_fragments = ("stage", "cycle", "legacy", "resolve", "executor")
    assert not any(
        fragment in name.lower()
        for name in vars(module)
        for fragment in forbidden_fragments
    )

    package = __import__("relativity_kernel_dsl", fromlist=("*",))
    assert not hasattr(package, "derive_dependency_edges_v1")
