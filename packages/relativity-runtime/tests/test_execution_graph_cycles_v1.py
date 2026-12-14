"""ExecutionGraph-v1 resolver Slice 6: deterministic EG012 cycle witnesses."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyEdgeV1, DependencyReasonV1
from relativity_kernel_dsl.execution_graph_resolver_v1 import (
    CycleWitnessV1,
    ExecutionGraphResolutionErrorV1,
    resolve_execution_graph_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphDiagnosticV1,
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
)

SCHEMA = "relativity.execution-graph/v1"


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/cycles-v1.rfrk", line, 1)


def _graph(
    nodes: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...],
    resources: tuple[str, ...] = (),
    *,
    displays: tuple[str, ...] | None = None,
    kinds: tuple[str, ...] | None = None,
) -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA,
        tuple(ResourceDeclV1(r, r.title(), _origin(i + 1)) for i, r in enumerate(resources)),
        tuple(
            NodeV1(
                node_id,
                displays[i] if displays else node_id.title(),
                kinds[i] if kinds else "COMPUTE",
                f"operations/{i}",
                tuple(EffectV1(resource_id, mode) for resource_id, mode in effects),
                dependencies,
                None,
                _origin(20 + i),
            )
            for i, (node_id, dependencies, effects) in enumerate(nodes)
        ),
    )


def _failure(graph: ExecutionGraphV1) -> ExecutionGraphResolutionErrorV1:
    with pytest.raises(ExecutionGraphResolutionErrorV1) as caught:
        resolve_execution_graph_v1(graph)
    error = caught.value
    assert type(error) is ExecutionGraphResolutionErrorV1
    assert len(error.diagnostics) == 1
    assert type(error.diagnostics[0]) is ExecutionGraphDiagnosticV1
    assert error.diagnostics[0].code == "EG012"
    assert type(error.witness) is CycleWitnessV1
    assert not hasattr(error, "stages") and not hasattr(error, "resolution")
    return error


def _edge(source: str, destination: str, *reasons: tuple[str, str | None]) -> DependencyEdgeV1:
    return DependencyEdgeV1(
        source, destination, tuple(DependencyReasonV1(kind, resource) for kind, resource in reasons)
    )


def test_cycle_records_are_exact_frozen_slotted_and_error_carries_one_eg012_diagnostic():
    witness = CycleWitnessV1(
        ("a", "b", "a"),
        (_edge("a", "b", ("EXPLICIT", None)), _edge("b", "a", ("EXPLICIT", None))),
    )
    diagnostic = ExecutionGraphDiagnosticV1("EG012", "graph.nodes", "cycle detected: a -> b -> a")
    error = ExecutionGraphResolutionErrorV1((diagnostic,), witness, ("a", "b"))
    assert tuple(field.name for field in fields(CycleWitnessV1)) == ("node_ids", "edges")
    assert not hasattr(witness, "__dict__") and not hasattr(error, "__dict__")
    assert error.diagnostics == (diagnostic,)
    assert error.witness == witness
    assert error.residual_node_ids == ("a", "b")
    assert str(error) == "EG012: graph.nodes: cycle detected: a -> b -> a"
    with pytest.raises(FrozenInstanceError):
        witness.node_ids = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        error.witness = witness  # type: ignore[misc]


def test_two_node_explicit_cycle_is_closed_and_declaration_ordered():
    error = _failure(_graph((("z", ("a",), ()), ("a", ("z",), ()))))
    assert error.residual_node_ids == ("z", "a")
    assert error.witness.node_ids == ("z", "a", "z")
    assert error.witness.edges == (
        _edge("z", "a", ("EXPLICIT", None)),
        _edge("a", "z", ("EXPLICIT", None)),
    )


def test_three_plus_cycle_returns_first_back_edge_closed_path():
    error = _failure(_graph(
        (("a", ("d",), ()), ("b", ("a",), ()), ("c", ("b",), ()), ("d", ("c",), ()))
    ))
    assert error.witness.node_ids == ("a", "b", "c", "d", "a")


def test_reverse_explicit_edge_against_automatic_hazard_preserves_both_edge_reasons():
    error = _failure(_graph(
        (("earlier", ("later",), (("shared", "WRITE"),)),
         ("later", (), (("shared", "READ"),))),
        ("shared",),
    ))
    assert error.witness.node_ids == ("earlier", "later", "earlier")
    assert error.witness.edges == (
        _edge("earlier", "later", ("RAW", "shared")),
        _edge("later", "earlier", ("EXPLICIT", None)),
    )


def test_acyclic_prefix_and_suffix_are_not_in_residual_or_witness():
    error = _failure(_graph(
        (("prefix", (), ()), ("a", ("b", "prefix"), ()), ("b", ("a",), ()),
         ("suffix", ("b",), ()), ("free", (), ()))
    ))
    assert error.residual_node_ids == ("a", "b", "suffix")
    assert error.witness.node_ids == ("a", "b", "a")
    assert "prefix" not in error.witness.node_ids and "suffix" not in error.witness.node_ids


def test_multiple_cycles_choose_dfs_start_and_successors_only_by_declaration_order():
    graph = _graph((
        ("start", ("late", "early"), ()),
        ("early", ("start",), ()),
        ("late", ("start",), ()),
        ("other-a", ("other-b",), ()),
        ("other-b", ("other-a",), ()),
    ))
    # Successors of start are early then late by node declaration, despite dependency tuple order.
    assert _failure(graph).witness.node_ids == ("start", "early", "start")


def test_witness_edges_include_complete_canonical_multi_reason_resource_provenance():
    graph = _graph(
        (
            ("a", ("b",), (("r2", "READ_WRITE"), ("r1", "READ_WRITE"))),
            ("b", ("a",), (("r1", "READ_WRITE"), ("r2", "READ_WRITE"))),
        ),
        ("r1", "r2"),
    )
    error = _failure(graph)
    assert error.witness.edges == (
        _edge("a", "b", ("EXPLICIT", None), ("RAW", "r1"), ("RAW", "r2"),
              ("WAR", "r1"), ("WAR", "r2"), ("WAW", "r1"), ("WAW", "r2")),
        _edge("b", "a", ("EXPLICIT", None)),
    )


@pytest.mark.parametrize(
    ("displays", "kinds", "effects_a", "effects_b", "deps_a", "deps_b"),
    (
        (("Zulu", "Alpha"), ("HOST", "COMPUTE"), (("r2", "READ"), ("r1", "READ")),
         (("r2", "WRITE"), ("r1", "WRITE")), ("a",), ("z",)),
        (("!", "~"), ("COMPUTE", "HOST"), (("r1", "READ"), ("r2", "READ")),
         (("r1", "WRITE"), ("r2", "WRITE")), ("a",), ("z",)),
    ),
)
def test_ids_names_kinds_effect_and_dependency_permutations_do_not_change_selection_or_reasons(
    displays, kinds, effects_a, effects_b, deps_a, deps_b
):
    error = _failure(_graph(
        (("z", deps_a, effects_a), ("a", deps_b, effects_b)),
        ("r1", "r2"), displays=displays, kinds=kinds,
    ))
    assert error.witness.node_ids == ("z", "a", "z")
    assert error.witness.edges[0].reasons == (
        DependencyReasonV1("EXPLICIT", None),
        DependencyReasonV1("WAR", "r1"),
        DependencyReasonV1("WAR", "r2"),
    )


def test_self_dependency_remains_eg009_validation_not_eg012():
    with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
        resolve_execution_graph_v1(_graph((("self", ("self",), ()),)))
    assert caught.value.diagnostics[0].code == "EG009"
    assert not isinstance(caught.value, ExecutionGraphResolutionErrorV1)


def test_witness_constructor_rejects_open_missing_wrong_empty_or_noncanonical_edges():
    good_ab = _edge("a", "b", ("EXPLICIT", None))
    good_ba = _edge("b", "a", ("EXPLICIT", None))
    attacks = (
        (("a", "b"), (good_ab,)),
        (("a", "b", "a"), (good_ab,)),
        (("a", "b", "a"), (good_ba, good_ab)),
        (("a", "b", "a"), (DependencyEdgeV1("a", "b", ()), good_ba)),
        (("a", "b", "a"), (_edge("a", "b", ("RAW", "r"), ("EXPLICIT", None)), good_ba)),
        (("a", "b", "a"), (_edge("a", "b", ("RAW", "r"), ("RAW", "r")), good_ba)),
        (("a", "b", "a", "b", "a"), (good_ab, good_ba, good_ab, good_ba)),
    )
    for node_ids, edges in attacks:
        with pytest.raises((TypeError, ValueError)):
            CycleWitnessV1(node_ids, edges)


def test_error_revalidates_exact_witness_diagnostic_and_residual_membership_fail_closed():
    witness = CycleWitnessV1(
        ("a", "b", "a"),
        (_edge("a", "b", ("EXPLICIT", None)), _edge("b", "a", ("EXPLICIT", None))),
    )
    diagnostic = ExecutionGraphDiagnosticV1("EG012", "graph.nodes", "cycle")
    class DiagnosticSubclass(ExecutionGraphDiagnosticV1):
        pass
    class WitnessSubclass(CycleWitnessV1):
        pass
    witness_subclass = object.__new__(WitnessSubclass)
    object.__setattr__(witness_subclass, "node_ids", witness.node_ids)
    object.__setattr__(witness_subclass, "edges", witness.edges)
    attacks = (
        ((), witness, ("a", "b")),
        ((ExecutionGraphDiagnosticV1("EG011", "x", "wrong"),), witness, ("a", "b")),
        ((DiagnosticSubclass("EG012", "x", "cycle"),), witness, ("a", "b")),
        ((diagnostic,), witness_subclass, ("a", "b")),
        ((diagnostic,), witness, ("a",)),
        ((diagnostic,), witness, ["a", "b"]),
    )
    for diagnostics, candidate, residual in attacks:
        with pytest.raises((TypeError, ValueError)):
            ExecutionGraphResolutionErrorV1(diagnostics, candidate, residual)  # type: ignore[arg-type]


def test_hostile_forged_mutable_cycle_and_throwing_witnesses_are_rejected_without_protocol_calls():
    good = CycleWitnessV1(
        ("a", "b", "a"),
        (_edge("a", "b", ("EXPLICIT", None)), _edge("b", "a", ("EXPLICIT", None))),
    )
    diagnostic = ExecutionGraphDiagnosticV1("EG012", "graph.nodes", "cycle")
    forged = object.__new__(CycleWitnessV1)
    object.__setattr__(forged, "node_ids", ["a", "b", "a"])
    object.__setattr__(forged, "edges", good.edges)
    cyclic = object.__new__(CycleWitnessV1)
    object.__setattr__(cyclic, "node_ids", ("a", "b", "a"))
    object.__setattr__(cyclic, "edges", (cyclic,))
    class Throwing:
        def __getattribute__(self, name):
            raise AssertionError("hostile protocol consulted")
        def __eq__(self, other):
            raise AssertionError("hostile equality consulted")
        def __hash__(self):
            raise AssertionError("hostile hash consulted")
    for candidate in (forged, cyclic, Throwing(), [good]):
        with pytest.raises((TypeError, ValueError)):
            ExecutionGraphResolutionErrorV1((diagnostic,), candidate, ("a", "b"))  # type: ignore[arg-type]


def test_cycle_failures_are_fresh_deterministic_and_safe_under_concurrent_calls():
    graph = _graph((("z", ("a",), ()), ("a", ("z",), ()), ("free", (), ())))
    expected = _failure(graph)
    def call(_):
        try:
            resolve_execution_graph_v1(graph)
        except ExecutionGraphResolutionErrorV1 as error:
            return error
        raise AssertionError("cycle unexpectedly resolved")
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(call, range(128)))
    assert all((e.diagnostics, e.witness, e.residual_node_ids) ==
               (expected.diagnostics, expected.witness, expected.residual_node_ids) for e in observed)
    assert all(e is not expected and e.witness is not expected.witness for e in observed)


def test_fresh_process_hash_seed_does_not_change_cycle_diagnostic_or_witness():
    repo_root = Path(__file__).resolve().parents[1]
    script = r'''
import json
from relativity_kernel_dsl.execution_graph_v1 import ExecutionGraphV1, NodeV1, Origin
from relativity_kernel_dsl.execution_graph_resolver_v1 import ExecutionGraphResolutionErrorV1, resolve_execution_graph_v1
o=lambda n: Origin("source", "graphs/subprocess.rfrk", n, 1)
n=lambda i,d,p: NodeV1(i,i[::-1],"HOST","operations/op",(),d,None,o(p))
g=ExecutionGraphV1("relativity.execution-graph/v1",(),(n("z",("m","a"),1),n("a",("z",),2),n("m",("z",),3)))
try: resolve_execution_graph_v1(g)
except ExecutionGraphResolutionErrorV1 as e:
 print(json.dumps({"diagnostic":[e.diagnostics[0].code,e.diagnostics[0].path,e.diagnostics[0].message],
 "residual":e.residual_node_ids,"nodes":e.witness.node_ids,
 "edges":[[x.source_id,x.destination_id,[[r.kind,r.resource_id] for r in x.reasons]] for x in e.witness.edges]},sort_keys=True,separators=(",",":")))
'''
    outputs = []
    for seed in ("0", "1", "7", "99", "random"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        outputs.append(subprocess.run(
            [sys.executable, "-c", script], cwd=repo_root, env=env,
            check=True, capture_output=True, text=True,
        ).stdout)
    assert outputs == [outputs[0]] * len(outputs)
    assert json.loads(outputs[0])["nodes"] == ["z", "a", "z"]


def test_slice6_remains_private_and_has_no_legacy_capability_runtime_or_partial_result_surface():
    package = __import__("relativity_kernel_dsl", fromlist=("*",))
    module = __import__("relativity_kernel_dsl.execution_graph_resolver_v1", fromlist=("*",))
    assert "CycleWitnessV1" not in vars(package)
    forbidden = {"Legacy", "Adapter", "CapabilityV1", "TelemetryV1", "Executor", "execute", "dispatch"}
    assert forbidden.isdisjoint(vars(module))
