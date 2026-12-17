"""ExecutionGraph-v1 resolver Slice 1: frozen records and canonical dumps only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    dump_execution_graph_v1,
)


SCHEMA = "relativity.execution-graph/v1"


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/sample.rfrk", line, 1)


def _sample_graph() -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA,
        (
            ResourceDeclV1("positions", "Positions", _origin(1)),
            ResourceDeclV1("color", "Color", _origin(2)),
        ),
        (
            NodeV1(
                "integrate",
                "Integrate",
                "COMPUTE",
                "kernels/integrate-v1",
                (
                    EffectV1("positions", "READ_WRITE"),
                    EffectV1("color", "WRITE"),
                ),
                (),
                None,
                _origin(3),
            ),
            NodeV1(
                "present",
                "Present",
                "RENDER",
                "render/present-v1",
                (EffectV1("color", "READ_WRITE"),),
                ("integrate",),
                "color",
                _origin(4),
            ),
        ),
    )


def _record_ids(value: object, active: set[int] | None = None):
    active = set() if active is None else active
    if type(value) is tuple:
        for item in value:
            yield from _record_ids(item, active)
        return
    if not is_dataclass(value):
        return
    identity = id(value)
    assert identity not in active, "record graph must be acyclic"
    active.add(identity)
    yield identity
    for field in fields(value):
        yield from _record_ids(getattr(value, field.name), active)
    active.remove(identity)


def test_records_have_exact_fields_frozen_slots_and_tuple_collections():
    graph = _sample_graph()
    expected_fields = {
        Origin: ("kind", "source_id", "line", "column"),
        ResourceDeclV1: ("id", "display_name", "origin"),
        EffectV1: ("resource_id", "mode"),
        NodeV1: (
            "id", "display_name", "kind", "operation_ref", "effects",
            "depends_on", "target_resource", "origin",
        ),
        ExecutionGraphV1: ("schema", "resources", "nodes"),
    }
    for record_type, names in expected_fields.items():
        assert tuple(field.name for field in fields(record_type)) == names
    records = tuple(_record_ids(graph))
    assert records and len(records) == len(set(records))
    assert all(not hasattr(record, "__dict__") for record in (
        graph, *graph.resources, *graph.nodes, *graph.nodes[0].effects,
    ))
    assert type(graph.resources) is tuple
    assert type(graph.nodes) is tuple
    assert all(type(node.effects) is tuple and type(node.depends_on) is tuple for node in graph.nodes)
    with pytest.raises(FrozenInstanceError):
        graph.schema = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        graph.nodes[0].operation_ref = "changed"  # type: ignore[misc]


def test_empty_graph_dump_is_exact_canonical_deterministic_json():
    graph = ExecutionGraphV1(SCHEMA, (), ())
    expected = '{"nodes":[],"resources":[],"schema":"relativity.execution-graph/v1"}\n'
    assert dump_execution_graph_v1(graph) == expected
    assert tuple(dump_execution_graph_v1(graph) for _ in range(32)) == (expected,) * 32


def test_well_formed_graph_dump_is_exact_canonical_deterministic_json():
    graph = _sample_graph()
    expected_document = {
        "schema": SCHEMA,
        "resources": [
            {
                "id": "positions",
                "display_name": "Positions",
                "origin": {"kind": "source", "source_id": "graphs/sample.rfrk", "line": 1, "column": 1},
            },
            {
                "id": "color",
                "display_name": "Color",
                "origin": {"kind": "source", "source_id": "graphs/sample.rfrk", "line": 2, "column": 1},
            },
        ],
        "nodes": [
            {
                "id": "integrate",
                "display_name": "Integrate",
                "kind": "COMPUTE",
                "operation_ref": "kernels/integrate-v1",
                "effects": [
                    {"resource_id": "positions", "mode": "READ_WRITE"},
                    {"resource_id": "color", "mode": "WRITE"},
                ],
                "depends_on": [],
                "target_resource": None,
                "origin": {"kind": "source", "source_id": "graphs/sample.rfrk", "line": 3, "column": 1},
            },
            {
                "id": "present",
                "display_name": "Present",
                "kind": "RENDER",
                "operation_ref": "render/present-v1",
                "effects": [{"resource_id": "color", "mode": "READ_WRITE"}],
                "depends_on": ["integrate"],
                "target_resource": "color",
                "origin": {"kind": "source", "source_id": "graphs/sample.rfrk", "line": 4, "column": 1},
            },
        ],
    }
    expected = json.dumps(
        expected_document, ensure_ascii=True, allow_nan=False,
        separators=(",", ":"), sort_keys=True,
    ) + "\n"
    observed = dump_execution_graph_v1(graph)
    assert observed == expected
    assert observed == json.dumps(
        json.loads(observed), ensure_ascii=True, allow_nan=False,
        separators=(",", ":"), sort_keys=True,
    ) + "\n"


class _StringSubclass(str):
    pass


class _TupleSubclass(tuple):
    pass


class _Throwing:
    def __getattribute__(self, name: str):
        raise RuntimeError(f"hostile getattr: {name}")

    def __hash__(self):
        raise RuntimeError("hostile hash")

    def __eq__(self, other: object):
        raise RuntimeError("hostile equality")

    def __str__(self):
        raise RuntimeError("hostile string conversion")


@pytest.mark.parametrize("bad_id", ("", "/absolute", "\\absolute", "C:/absolute", "a/../b", "bad\x00id"))
def test_constructor_rejects_nonstable_ids(bad_id: str):
    with pytest.raises((TypeError, ValueError)):
        ResourceDeclV1(bad_id, "Resource", _origin(1))
    with pytest.raises((TypeError, ValueError)):
        EffectV1(bad_id, "READ")
    with pytest.raises((TypeError, ValueError)):
        NodeV1(bad_id, "Node", "HOST", "host/noop", (), (), None, _origin(2))
    with pytest.raises((TypeError, ValueError)):
        NodeV1("node", "Node", "HOST", "host/noop", (), (bad_id,), None, _origin(2))


def test_constructor_rejects_subclasses_mutable_collections_custom_objects_and_invalid_literals():
    origin = _origin(1)
    hostile = _Throwing()
    with pytest.raises(TypeError):
        Origin("source", _StringSubclass("graph.rfrk"), 1, 1)
    with pytest.raises(TypeError):
        ResourceDeclV1(_StringSubclass("r"), "Resource", origin)
    with pytest.raises(TypeError):
        EffectV1("r", _StringSubclass("READ"))
    with pytest.raises(TypeError):
        NodeV1("n", "Node", "HOST", "host/noop", [], (), None, _origin(2))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NodeV1("n", "Node", "HOST", "host/noop", (), _TupleSubclass(()), None, _origin(2))
    with pytest.raises(TypeError):
        ExecutionGraphV1(SCHEMA, [], ())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ExecutionGraphV1(SCHEMA, (), _TupleSubclass(()))
    for candidate in (hostile, Path("callable/or/path"), lambda: None):
        with pytest.raises(TypeError):
            NodeV1("n", "Node", "HOST", candidate, (), (), None, _origin(2))  # type: ignore[arg-type]
        with pytest.raises(ExecutionGraphValidationErrorV1):
            dump_execution_graph_v1(candidate)  # type: ignore[arg-type]
    for kind in ("compute", "COPY", _StringSubclass("COMPUTE")):
        with pytest.raises((TypeError, ValueError)):
            NodeV1("n", "Node", kind, "host/noop", (), (), None, _origin(2))  # type: ignore[arg-type]
    for mode in ("READWRITE", "read", _StringSubclass("READ")):
        with pytest.raises((TypeError, ValueError)):
            EffectV1("r", mode)  # type: ignore[arg-type]


def test_operation_ref_is_only_an_exact_nonempty_immutable_string_identity():
    for operation_ref in ("opaque", "kernels/integrate-v1", "looks/like/a/path.py"):
        node = NodeV1("n", "Node", "COMPUTE", operation_ref, (), (), None, _origin(1))
        assert type(node.operation_ref) is str and node.operation_ref == operation_ref
    for operation_ref in ("", _StringSubclass("opaque"), "bad\x00ref"):
        with pytest.raises((TypeError, ValueError)):
            NodeV1("n", "Node", "COMPUTE", operation_ref, (), (), None, _origin(1))


def test_constructor_rejects_record_aliases_and_cycles_and_dump_adds_slice2_validation():
    shared_origin = _origin(1)
    resource = ResourceDeclV1("r", "Resource", shared_origin)
    node = NodeV1("n", "Node", "HOST", "host/noop", (), (), None, shared_origin)
    with pytest.raises(ValueError, match="alias|cycle"):
        ExecutionGraphV1(SCHEMA, (resource,), (node,))

    shared_effect = EffectV1("r", "READ")
    with pytest.raises(ValueError, match="alias|cycle"):
        NodeV1("n", "Node", "HOST", "host/noop", (shared_effect, shared_effect), (), None, _origin(2))

    cyclic_origin = _origin(3)
    object.__setattr__(cyclic_origin, "source_id", cyclic_origin)
    with pytest.raises((TypeError, ValueError), match="alias|cycle|source_id"):
        ResourceDeclV1("r", "Resource", cyclic_origin)

    # Constructors retain the Slice 1 declaration-only seam; dump performs the
    # Slice 2 semantic validation and reports the first declaration-order defect.
    graph = ExecutionGraphV1(
        SCHEMA,
        (
            ResourceDeclV1("r", "First", _origin(4)),
            ResourceDeclV1("r", "Second", _origin(5)),
        ),
        (
            NodeV1("n", "Render", "RENDER", "render/noop", (), ("unknown",), "unknown", _origin(6)),
            NodeV1("n", "Again", "HOST", "host/noop", (EffectV1("unknown", "READ"),), (), None, _origin(7)),
        ),
    )
    with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
        dump_execution_graph_v1(graph)
    assert caught.value.diagnostics[0].code == "EG002"


def test_dump_revalidates_forged_mutable_aliased_cyclic_and_hostile_graphs():
    mutable = _sample_graph()
    object.__setattr__(mutable, "nodes", list(mutable.nodes))
    with pytest.raises(ExecutionGraphValidationErrorV1):
        dump_execution_graph_v1(mutable)

    aliased = _sample_graph()
    object.__setattr__(aliased.nodes[1], "origin", aliased.nodes[0].origin)
    with pytest.raises(ExecutionGraphValidationErrorV1, match="alias|cycle"):
        dump_execution_graph_v1(aliased)

    cyclic = _sample_graph()
    object.__setattr__(cyclic.nodes[0], "origin", cyclic)
    with pytest.raises(ExecutionGraphValidationErrorV1, match="alias|cycle|origin"):
        dump_execution_graph_v1(cyclic)

    hostile = _sample_graph()
    object.__setattr__(hostile.nodes[0], "effects", (_Throwing(),))
    with pytest.raises(ExecutionGraphValidationErrorV1):
        dump_execution_graph_v1(hostile)


def test_slice1_surface_excludes_resolver_runtime_and_deferred_descriptors():
    forbidden = {
        "enabled", "author_index", "callable", "path", "handle", "descriptor",
        "edges", "stages", "capability", "telemetry", "resolver", "executor",
    }
    for record_type in (Origin, ResourceDeclV1, EffectV1, NodeV1, ExecutionGraphV1):
        assert forbidden.isdisjoint(field.name for field in fields(record_type))
