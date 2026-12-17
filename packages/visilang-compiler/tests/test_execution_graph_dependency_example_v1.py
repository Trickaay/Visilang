"""A small, versioned, read-only dependency example for the visual-language atlas.

This fixture answers one editor question with the *existing* ExecutionGraph-v1
resolver: can four operations read the same checked value independently? It builds
one seven-node shape (produce -> check -> r1..r4, plus an independent node) and
three single-change variants, resolves each with `resolve_execution_graph_v1`, and
emits a canonical, versioned JSON document the atlas can read offline. The test
reproduces that document in memory and asserts the exact staging, edges, dependency
reasons and cycle witness for every case.

Scope and honesty (per PIPELINE_REVIEW_08):
  * No new grammar, scheduler, GPU dispatch, or encoding; only the resolver that
    already exists under relativity_kernel_dsl is exercised.
  * The graph layer resolves data-dependency *structure* after a successful check.
    It does not supply typed argument roles (N, a, r), argument types, value
    identities, or proof that a check succeeded -- a `checked` resource flowing to
    the readers is structural, not evidence of a passed Verify. The emitted
    document marks those as requiring the language contract rather than implying
    them. Those typed checks are deliberately outside this probe.
  * The example lives outside the reviewed-evidence packet
    (tests/golden/execution-graph-v1); it adds nothing to that hash-bound tree.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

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

SCHEMA = "relativity.execution-graph/v1"
EXAMPLE_SCHEMA = "relativity.execution-graph-dependency-example/v1"
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/dependency-example-v1.json"

# Every case shares this seven-node shape and these seven resources. Only the one
# change named per case differs. Declaration order is fixed; `independent` is
# declared last on purpose, to show that declaration order is not a dependency.
_RESOURCE_IDS = ("candidate", "checked", "out1", "out2", "out3", "out4", "other")


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/dependency-example-v1.rfrk", line, 1)


def _build_case(case: str) -> ExecutionGraphV1:
    """Build the seven-node graph for one case.

    baseline  -- the shape unchanged: four independent readers of `checked`.
    conflict  -- r3 writes out1 instead of out3 (a write-after-write on out1).
    explicit  -- out3 restored, r3 made to explicitly depend on r1.
    cycle     -- baseline shape but check made to depend on r4 (a back edge).
    """
    if case not in ("baseline", "conflict", "explicit", "cycle"):
        raise ValueError(f"unknown case {case!r}")

    r3_write = "out1" if case == "conflict" else "out3"
    r3_depends = ("r1",) if case == "explicit" else ()
    check_depends = ("r4",) if case == "cycle" else ()

    # (node_id, depends_on, ((resource_id, mode), ...))
    spec = (
        ("produce", (), (("candidate", "WRITE"),)),
        ("check", check_depends, (("candidate", "READ"), ("checked", "WRITE"))),
        ("r1", (), (("checked", "READ"), ("out1", "WRITE"))),
        ("r2", (), (("checked", "READ"), ("out2", "WRITE"))),
        ("r3", r3_depends, (("checked", "READ"), (r3_write, "WRITE"))),
        ("r4", (), (("checked", "READ"), ("out4", "WRITE"))),
        ("independent", (), (("other", "WRITE"),)),
    )
    resources = tuple(
        ResourceDeclV1(resource_id, resource_id.title(), _origin(index + 1))
        for index, resource_id in enumerate(_RESOURCE_IDS)
    )
    nodes = tuple(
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
        for index, (node_id, depends_on, effects) in enumerate(spec)
    )
    return ExecutionGraphV1(SCHEMA, resources, nodes)


def _edge_document(edge) -> dict:
    return {
        "source": edge.source_id,
        "destination": edge.destination_id,
        "reasons": [
            {"kind": reason.kind, "resource_id": reason.resource_id}
            for reason in edge.reasons
        ],
    }


_CASES = (
    ("baseline", "The four readers share one checked value independently.",
     "Four direct readers in one stage; D and E expand to the same result."),
    ("conflict", "r3 writes out1 instead of out3, colliding with r1's write.",
     "The four-way group breaks and the write conflict is shown."),
    ("explicit", "out3 restored; r3 is made to explicitly depend on r1.",
     "Same staging as the conflict, but the reason is EXPLICIT, not WAW."),
    ("cycle", "check is made to depend on r4, closing a back edge.",
     "The cycle is shown with a witness; no parallel group is offered."),
)


def _case_document(case: str, description: str, editor_preserves: str) -> dict:
    graph = _build_case(case)
    entry = {
        "name": case,
        "description": description,
        "editor_preserves": editor_preserves,
        "graph": json.loads(dump_execution_graph_v1(graph)),
    }
    try:
        resolution = resolve_execution_graph_v1(graph)
    except ExecutionGraphResolutionErrorV1 as error:
        entry["resolution"] = None
        entry["diagnostic"] = {
            "code": error.diagnostics[0].code,
            "witness": list(error.witness.node_ids),
            "witness_edges": [_edge_document(edge) for edge in error.witness.edges],
            "residual": list(error.residual_node_ids),
        }
    else:
        entry["resolution"] = {
            "stages": [list(stage.node_ids) for stage in resolution.stages],
            "edges": [_edge_document(edge) for edge in resolution.edges],
        }
        entry["diagnostic"] = None
    return entry


def build_dependency_example_document() -> dict:
    """Assemble the full versioned inspection document for all four cases."""
    return {
        "schema": EXAMPLE_SCHEMA,
        "title": "Dependency example: four independent readers of a checked value",
        "availability": {
            "supplied_by_graph": [
                "node_identities",
                "operation_refs",
                "resource_ids",
                "read_write_effects",
                "dependency_edges",
                "dependency_reasons",
                "candidate_stages",
            ],
            "requires_language_contract": [
                "typed_argument_roles",
                "argument_types",
                "value_identities",
                "validation_success",
                "argument_order_check",
            ],
            "note": (
                "The graph layer resolves data-dependency structure after a "
                "successful check. The presence of the 'checked' resource is a "
                "structural flow, not evidence that Verify succeeded. The typed "
                "input roles (N, a, r) collapse to one opaque input at this layer; "
                "detecting a swapped N and a, or a failed Verify supplying no "
                "checked value, requires the language contract and is outside this "
                "graph probe."
            ),
        },
        "cases": [
            _case_document(case, description, editor_preserves)
            for case, description, editor_preserves in _CASES
        ],
    }


def canonical_document_bytes() -> bytes:
    """Deterministic ASCII JSON: the exact bytes of the versioned fixture."""
    text = json.dumps(
        build_dependency_example_document(),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ) + "\n"
    return text.encode("ascii")


# ---- offline reproduction ----------------------------------------------------

def test_fixture_reproduces_byte_for_byte_offline() -> None:
    assert FIXTURE_PATH.is_file(), f"missing versioned fixture at {FIXTURE_PATH}"
    assert FIXTURE_PATH.read_bytes() == canonical_document_bytes()


def test_document_is_versioned_and_marks_unavailable_typed_facts() -> None:
    document = build_dependency_example_document()
    assert document["schema"] == EXAMPLE_SCHEMA
    availability = document["availability"]
    # The graph layer must not claim to supply what only the language contract can.
    assert set(availability["supplied_by_graph"]).isdisjoint(
        availability["requires_language_contract"])
    for required in ("typed_argument_roles", "validation_success", "argument_order_check"):
        assert required in availability["requires_language_contract"]
    assert [case["name"] for case in document["cases"]] == [
        "baseline", "conflict", "explicit", "cycle"]


# ---- the review's discriminating table, asserted against the live resolver ----

def _resolution(case: str):
    return resolve_execution_graph_v1(_build_case(case))


def _edges(resolution):
    return {
        (edge.source_id, edge.destination_id): tuple(
            (reason.kind, reason.resource_id) for reason in edge.reasons)
        for edge in resolution.edges
    }


def test_baseline_has_three_stages_four_readers_and_five_raw_edges() -> None:
    resolution = _resolution("baseline")
    stages = [list(stage.node_ids) for stage in resolution.stages]
    assert stages == [["produce", "independent"], ["check"], ["r1", "r2", "r3", "r4"]]
    # independent is declared last yet stages first: grouping follows edges, not order.
    assert "independent" in stages[0]
    edges = _edges(resolution)
    assert edges == {
        ("produce", "check"): (("RAW", "candidate"),),
        ("check", "r1"): (("RAW", "checked"),),
        ("check", "r2"): (("RAW", "checked"),),
        ("check", "r3"): (("RAW", "checked"),),
        ("check", "r4"): (("RAW", "checked"),),
    }
    assert len(edges) == 5
    assert all(reason == (("RAW", reason[0][1]),) for reason in edges.values())


def test_conflict_breaks_the_group_with_a_waw_on_out1() -> None:
    resolution = _resolution("conflict")
    stages = [list(stage.node_ids) for stage in resolution.stages]
    assert stages == [["produce", "independent"], ["check"], ["r1", "r2", "r4"], ["r3"]]
    assert _edges(resolution)[("r1", "r3")] == (("WAW", "out1"),)


def test_explicit_shares_conflict_staging_but_differs_only_in_reason() -> None:
    conflict = [list(stage.node_ids) for stage in _resolution("conflict").stages]
    explicit_resolution = _resolution("explicit")
    explicit_stages = [list(stage.node_ids) for stage in explicit_resolution.stages]
    assert explicit_stages == conflict  # stages alone cannot distinguish the two
    assert _edges(explicit_resolution)[("r1", "r3")] == (("EXPLICIT", None),)


def test_cycle_reports_eg012_with_a_closed_check_r4_check_witness() -> None:
    with pytest.raises(ExecutionGraphResolutionErrorV1) as caught:
        _resolution("cycle")
    error = caught.value
    assert error.diagnostics[0].code == "EG012"
    assert error.witness.node_ids == ("check", "r4", "check")
    witness_edges = {
        (edge.source_id, edge.destination_id): tuple(
            (reason.kind, reason.resource_id) for reason in edge.reasons)
        for edge in error.witness.edges
    }
    assert witness_edges == {
        ("check", "r4"): (("RAW", "checked"),),
        ("r4", "check"): (("EXPLICIT", None),),
    }
    assert error.residual_node_ids == ("check", "r1", "r2", "r3", "r4")
