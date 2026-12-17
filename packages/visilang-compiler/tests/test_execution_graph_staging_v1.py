"""ExecutionGraph-v1 resolver Slice 5: stable maximal-wave staging."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyEdgeV1
from relativity_kernel_dsl.execution_graph_resolver_v1 import (
    ExecutionGraphResolutionErrorV1,
    ResolutionV1,
    StageV1,
    resolve_execution_graph_v1,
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


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/staging-v1.rfrk", line, 1)


def _graph(
    nodes: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...],
    resource_ids: tuple[str, ...] = (),
    *,
    displays: tuple[str, ...] | None = None,
    kinds: tuple[str, ...] | None = None,
) -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA,
        tuple(ResourceDeclV1(resource_id, resource_id.title(), _origin(index + 1))
              for index, resource_id in enumerate(resource_ids)),
        tuple(
            NodeV1(
                node_id,
                displays[index] if displays is not None else f"Node {index}",
                kinds[index] if kinds is not None else "COMPUTE",
                f"operations/position-{index}-v1",
                tuple(EffectV1(resource_id, mode) for resource_id, mode in effects),
                dependencies,
                None,
                _origin(20 + index),
            )
            for index, (node_id, dependencies, effects) in enumerate(nodes)
        ),
    )


def _stage_ids(resolution: ResolutionV1) -> tuple[tuple[str, ...], ...]:
    return tuple(stage.node_ids for stage in resolution.stages)


def _independent_maximal_waves(
    graph: ExecutionGraphV1, edges: tuple[DependencyEdgeV1, ...]
) -> tuple[tuple[str, ...], ...]:
    """Independent literal Kahn oracle indexed only by declaration position."""
    positions = {node.id: index for index, node in enumerate(graph.nodes)}
    remaining = {node.id for node in graph.nodes}
    incoming = {node.id: set() for node in graph.nodes}
    outgoing = {node.id: set() for node in graph.nodes}
    for edge in edges:
        incoming[edge.destination_id].add(edge.source_id)
        outgoing[edge.source_id].add(edge.destination_id)

    waves: list[tuple[str, ...]] = []
    while remaining:
        wave = tuple(
            sorted(
                (node_id for node_id in remaining if not (incoming[node_id] & remaining)),
                key=positions.__getitem__,
            )
        )
        if not wave:
            raise AssertionError("oracle received a cyclic graph")
        waves.append(wave)
        remaining.difference_update(wave)
    return tuple(waves)


def _assert_acyclic_contract(graph: ExecutionGraphV1, expected: tuple[tuple[str, ...], ...]) -> ResolutionV1:
    resolution = resolve_execution_graph_v1(graph)
    assert type(resolution) is ResolutionV1
    assert type(resolution.edges) is tuple
    assert type(resolution.stages) is tuple
    assert all(type(edge) is DependencyEdgeV1 for edge in resolution.edges)
    assert all(type(stage) is StageV1 and type(stage.node_ids) is tuple for stage in resolution.stages)
    assert _stage_ids(resolution) == expected
    assert resolution.resident_candidates == ()
    assert resolution.capability_statuses == ()

    flattened = tuple(node_id for stage in resolution.stages for node_id in stage.node_ids)
    assert len(flattened) == len(set(flattened)) == len(graph.nodes)
    assert set(flattened) == {node.id for node in graph.nodes}
    stage_by_node = {
        node_id: stage_index
        for stage_index, stage in enumerate(resolution.stages)
        for node_id in stage.node_ids
    }
    assert all(stage_by_node[edge.source_id] < stage_by_node[edge.destination_id]
               for edge in resolution.edges)
    assert _stage_ids(resolution) == _independent_maximal_waves(graph, resolution.edges)
    return resolution


def test_stage_and_resolution_records_are_exact_frozen_slotted_tuple_records():
    stage = StageV1(("z", "a"))
    resolution = ResolutionV1((), (stage,), (), ())
    assert tuple(field.name for field in fields(StageV1)) == ("node_ids",)
    assert tuple(field.name for field in fields(ResolutionV1)) == (
        "edges", "stages", "resident_candidates", "capability_statuses",
    )
    assert not hasattr(stage, "__dict__") and not hasattr(resolution, "__dict__")
    with pytest.raises(FrozenInstanceError):
        stage.node_ids = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        resolution.stages = ()  # type: ignore[misc]
    for invalid in ((), ["a"], (1,), ("",), ("a", "a")):
        with pytest.raises((TypeError, ValueError)):
            StageV1(invalid)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ResolutionV1([], (), (), ())  # type: ignore[arg-type]


def test_empty_and_all_independent_nodes_form_zero_and_one_maximal_stage():
    _assert_acyclic_contract(_graph(()), ())
    graph = _graph((("z-last-lexically", (), ()), ("a-first-lexically", (), ()), ("m", (), ())))
    _assert_acyclic_contract(graph, (("z-last-lexically", "a-first-lexically", "m"),))


@pytest.mark.parametrize(
    ("nodes", "expected"),
    (
        (
            (("a", (), ()), ("b", ("a",), ()), ("c", ("b",), ()), ("d", ("c",), ())),
            (("a",), ("b",), ("c",), ("d",)),
        ),
        (
            (("root", (), ()), ("left", ("root",), ()), ("right", ("root",), ()),
             ("join", ("left", "right"), ())),
            (("root",), ("left", "right"), ("join",)),
        ),
        (
            (("left", (), ()), ("right", (), ()), ("join", ("right", "left"), ()),
             ("tail", ("join",), ())),
            (("left", "right"), ("join",), ("tail",)),
        ),
        (
            (("a0", (), ()), ("b0", (), ()), ("a1", ("a0",), ()), ("b1", ("b0",), ()),
             ("a2", ("a1",), ()), ("free", (), ())),
            (("a0", "b0", "free"), ("a1", "b1"), ("a2",)),
        ),
    ),
)
def test_chain_diamond_fork_join_and_disconnected_chains_use_entire_zero_indegree_wave(
    nodes: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...],
    expected: tuple[tuple[str, ...], ...],
):
    _assert_acyclic_contract(_graph(nodes), expected)


def test_explicit_and_hazard_edges_jointly_determine_maximal_waves():
    graph = _graph(
        (
            ("write", (), (("shared", "WRITE"),)),
            ("free", (), ()),
            ("read", (), (("shared", "READ"),)),
            ("explicit", ("free",), ()),
            ("join", ("read", "explicit"), ()),
        ),
        ("shared",),
    )
    resolution = _assert_acyclic_contract(
        graph, (("write", "free"), ("read", "explicit"), ("join",))
    )
    assert {(edge.source_id, edge.destination_id) for edge in resolution.edges} == {
        ("write", "read"), ("free", "explicit"), ("read", "join"), ("explicit", "join")
    }


def test_direct_all_pairs_hazards_are_not_reduced_and_force_singleton_waves():
    graph = _graph(
        tuple((node_id, (), (("shared", "WRITE"),)) for node_id in ("third-name", "first-name", "second-name")),
        ("shared",),
    )
    resolution = _assert_acyclic_contract(
        graph, (("third-name",), ("first-name",), ("second-name",))
    )
    assert tuple((edge.source_id, edge.destination_id) for edge in resolution.edges) == (
        ("third-name", "first-name"),
        ("third-name", "second-name"),
        ("first-name", "second-name"),
    )


def test_only_declared_node_position_breaks_ties_across_metadata_and_tuple_permutations():
    nodes_a = (
        ("z", (), (("right", "READ"), ("left", "READ"))),
        ("a", (), ()),
        ("m", ("a", "z"), (("right", "READ"), ("left", "READ"))),
        ("b", (), ()),
    )
    nodes_b = (
        ("z", (), (("left", "READ"), ("right", "READ"))),
        ("a", (), ()),
        ("m", ("z", "a"), (("left", "READ"), ("right", "READ"))),
        ("b", (), ()),
    )
    graph_a = _graph(nodes_a, ("left", "right"), displays=("Zulu", "Alpha", "Mike", "Beta"),
                     kinds=("HOST", "COMPUTE", "HOST", "HOST"))
    graph_b = _graph(nodes_b, ("left", "right"), displays=("0", "9", "!", "~"),
                     kinds=("COMPUTE", "HOST", "HOST", "COMPUTE"))
    expected = (("z", "a", "b"), ("m",))
    assert _stage_ids(resolve_execution_graph_v1(graph_a)) == expected
    assert _stage_ids(resolve_execution_graph_v1(graph_b)) == expected

    renamed = _graph((("9", (), ()), ("0", (), ()), ("-", (), ())))
    assert _stage_ids(resolve_execution_graph_v1(renamed)) == (("9", "0", "-"),)


def test_resolver_validates_before_deriving_edges_or_stages():
    malformed = _graph((("node", (), ()),))
    object.__setattr__(malformed, "resources", [])
    with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
        resolve_execution_graph_v1(malformed)
    assert caught.value.diagnostics[0].code == "EG001"
    assert not hasattr(caught.value, "stages") and not hasattr(caught.value, "edges")


def test_cycle_raises_one_deterministic_eg012_error_without_partial_resolution():
    graph = _graph((("z", ("a",), ()), ("a", ("z",), ()), ("free", (), ())))
    observed = []
    for _ in range(4):
        with pytest.raises(ExecutionGraphResolutionErrorV1) as caught:
            resolve_execution_graph_v1(graph)
        error = caught.value
        assert type(error) is ExecutionGraphResolutionErrorV1
        assert not hasattr(error, "__dict__")
        assert error.residual_node_ids == ("z", "a")
        assert error.diagnostics[0].code == "EG012"
        assert error.witness.node_ids == ("z", "a", "z")
        assert not hasattr(error, "stages") and not hasattr(error, "resolution")
        observed.append((str(error), error.residual_node_ids, error.witness))
    assert observed == [observed[0]] * 4
    assert "EG012" in observed[0][0]


def test_resolution_is_fresh_deterministic_and_safe_under_concurrent_calls():
    graph = _graph(
        (("root", (), ()), ("left", ("root",), ()), ("right", ("root",), ()),
         ("join", ("right", "left"), ())),
    )
    expected = resolve_execution_graph_v1(graph)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: resolve_execution_graph_v1(graph), range(128)))
    assert observed == (expected,) * 128
    assert all(result is not expected for result in observed)
    assert all(result.stages is not expected.stages for result in observed)


def test_fresh_process_hash_seed_does_not_change_stage_or_edge_order():
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import json
from relativity_kernel_dsl.execution_graph_v1 import ExecutionGraphV1, NodeV1, Origin
from relativity_kernel_dsl.execution_graph_resolver_v1 import resolve_execution_graph_v1
origin=lambda line: Origin("source", "graphs/subprocess.rfrk", line, 1)
def node(node_id, dependencies, line):
    return NodeV1(node_id, node_id[::-1], "HOST", "operations/op", (), dependencies, None, origin(line))
graph=ExecutionGraphV1("relativity.execution-graph/v1", (), (
    node("z", (), 1), node("a", (), 2), node("join", ("a", "z"), 3), node("m", (), 4)))
result=resolve_execution_graph_v1(graph)
print(json.dumps({"stages":[list(stage.node_ids) for stage in result.stages],
                  "edges":[[edge.source_id, edge.destination_id] for edge in result.edges]},
                 separators=(",", ":"), sort_keys=True))
'''
    outputs = []
    for seed in ("0", "1", "7", "99", "random"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = seed
        source_path = str(repo_root / "src")
        environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
        completed = subprocess.run(
            [sys.executable, "-c", script], cwd=repo_root, env=environment,
            check=True, capture_output=True, text=True,
        )
        outputs.append(completed.stdout)
    assert outputs == [outputs[0]] * len(outputs)
    assert json.loads(outputs[0]) == {
        "edges": [["z", "join"], ["a", "join"]],
        "stages": [["z", "a", "m"], ["join"]],
    }


def test_slice5_resolver_remains_private_and_has_no_runtime_clock_or_adapter_surface():
    package = __import__("relativity_kernel_dsl", fromlist=("*",))
    module = __import__("relativity_kernel_dsl.execution_graph_resolver_v1", fromlist=("*",))
    assert "resolve_execution_graph_v1" not in vars(package)
    forbidden = {
        "Executor", "Adapter", "Clock", "dispatch", "execute", "submit", "wait",
        "CapabilityV1", "TelemetryV1",
    }
    assert forbidden.isdisjoint(vars(module))
