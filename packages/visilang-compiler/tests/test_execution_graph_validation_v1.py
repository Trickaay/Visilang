"""ExecutionGraph-v1 resolver Slice 2: hostile fail-closed validation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields

import pytest

from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphDiagnosticV1,
    ExecutionGraphV1,
    ExecutionGraphValidationErrorV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    dump_execution_graph_v1,
    validate_execution_graph_v1,
)


SCHEMA = "relativity.execution-graph/v1"


def _origin(line: int) -> Origin:
    return Origin("source", "graphs/validation-v1.rfrk", line, 1)


def _resource(resource_id: str, line: int = 1) -> ResourceDeclV1:
    return ResourceDeclV1(resource_id, resource_id.title(), _origin(line))


def _node(
    node_id: str,
    *,
    kind: str = "COMPUTE",
    effects: tuple[EffectV1, ...] = (),
    depends_on: tuple[str, ...] = (),
    target_resource: str | None = None,
    line: int = 10,
) -> NodeV1:
    return NodeV1(
        node_id,
        node_id.title(),
        kind,
        f"operations/{node_id}-v1",
        effects,
        depends_on,
        target_resource,
        _origin(line),
    )


def _valid_graph() -> ExecutionGraphV1:
    return ExecutionGraphV1(
        SCHEMA,
        (_resource("input", 1), _resource("target", 2)),
        (
            _node("prepare", effects=(EffectV1("input", "READ"), EffectV1("target", "WRITE"))),
            _node(
                "present",
                kind="RENDER",
                effects=(EffectV1("target", "READ_WRITE"),),
                depends_on=("prepare",),
                target_resource="target",
                line=11,
            ),
        ),
    )


def _forge_field(record: object, field: str, value: object) -> object:
    object.__setattr__(record, field, value)
    return record


def _forge_subclass(record: object, subclass: type[object]) -> object:
    forged = object.__new__(subclass)
    for field in fields(type(record)):
        object.__setattr__(forged, field.name, getattr(record, field.name))
    return forged


def _assert_diagnostic(candidate: object, code: str) -> ExecutionGraphDiagnosticV1:
    observed: list[tuple[type[BaseException], str, tuple[ExecutionGraphDiagnosticV1, ...]]] = []
    for action in (validate_execution_graph_v1, dump_execution_graph_v1):
        for _ in range(2):
            with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
                action(candidate)  # type: ignore[arg-type]
            error = caught.value
            assert type(error) is ExecutionGraphValidationErrorV1
            assert type(error.diagnostics) is tuple and len(error.diagnostics) == 1
            diagnostic = error.diagnostics[0]
            assert type(diagnostic) is ExecutionGraphDiagnosticV1
            assert not hasattr(diagnostic, "__dict__")
            assert tuple(field.name for field in fields(diagnostic)) == ("code", "path", "message")
            assert diagnostic.code == code
            assert type(diagnostic.path) is str and diagnostic.path
            assert type(diagnostic.message) is str and diagnostic.message
            observed.append((type(error), str(error), error.diagnostics))
    assert observed == [observed[0]] * 4
    return observed[0][2][0]


def test_validation_diagnostic_and_error_are_frozen_slotted_and_exact():
    diagnostic = _assert_diagnostic(
        ExecutionGraphV1(SCHEMA, (_resource("r"), _resource("r", 2)), ()),
        "EG002",
    )
    with pytest.raises(FrozenInstanceError):
        diagnostic.code = "changed"  # type: ignore[misc]
    assert not hasattr(diagnostic, "__dict__")
    error = ExecutionGraphValidationErrorV1((diagnostic,))
    assert not hasattr(error, "__dict__")
    with pytest.raises(FrozenInstanceError):
        error.diagnostics = ()  # type: ignore[misc]
    for invalid in ((), (object(),), [diagnostic]):
        with pytest.raises(TypeError):
            ExecutionGraphValidationErrorV1(invalid)  # type: ignore[arg-type]


def test_eg001_rejects_malformed_graph_schema_records_exact_types_aliases_and_cycles():
    attacks: list[object] = [object(), "graph", None]

    for field, value in (
        ("schema", "wrong.schema/v1"),
        ("schema", type("StringSubclass", (str,), {})(SCHEMA)),
        ("resources", []),
        ("resources", type("TupleSubclass", (tuple,), {})(())),
        ("nodes", []),
    ):
        attacks.append(_forge_field(_valid_graph(), field, value))

    attacks.append(_forge_field(_valid_graph().resources[0], "origin", object()))
    attacks.append(_forge_field(_valid_graph(), "resources", (object(),)))
    attacks.append(_forge_field(_valid_graph(), "nodes", (object(),)))

    shared = _valid_graph()
    object.__setattr__(shared.nodes[1], "origin", shared.nodes[0].origin)
    attacks.append(shared)

    cyclic = _valid_graph()
    object.__setattr__(cyclic.nodes[0], "origin", cyclic)
    attacks.append(cyclic)

    class GraphSubclass(ExecutionGraphV1):
        __slots__ = ()

    class ResourceSubclass(ResourceDeclV1):
        __slots__ = ()

    class NodeSubclass(NodeV1):
        __slots__ = ()

    class EffectSubclass(EffectV1):
        __slots__ = ()

    class OriginSubclass(Origin):
        __slots__ = ()

    base = _valid_graph()
    attacks.append(_forge_subclass(base, GraphSubclass))

    nested_resource = _valid_graph()
    object.__setattr__(
        nested_resource, "resources",
        (_forge_subclass(nested_resource.resources[0], ResourceSubclass), nested_resource.resources[1]),
    )
    attacks.append(nested_resource)

    nested_node = _valid_graph()
    object.__setattr__(
        nested_node, "nodes",
        (_forge_subclass(nested_node.nodes[0], NodeSubclass), nested_node.nodes[1]),
    )
    attacks.append(nested_node)

    nested_effect = _valid_graph()
    object.__setattr__(
        nested_effect.nodes[0], "effects",
        (_forge_subclass(nested_effect.nodes[0].effects[0], EffectSubclass), nested_effect.nodes[0].effects[1]),
    )
    attacks.append(nested_effect)

    nested_origin = _valid_graph()
    object.__setattr__(
        nested_origin.nodes[0], "origin",
        _forge_subclass(nested_origin.nodes[0].origin, OriginSubclass),
    )
    attacks.append(nested_origin)

    for candidate in attacks:
        _assert_diagnostic(candidate, "EG001")


def test_eg002_and_eg003_reject_duplicate_ids_in_tuple_declaration_order():
    duplicate_resources = ExecutionGraphV1(
        SCHEMA,
        (_resource("z", 1), _resource("a", 2), _resource("z", 3), _resource("a", 4)),
        (),
    )
    diagnostic = _assert_diagnostic(duplicate_resources, "EG002")
    assert diagnostic.path == "graph.resources[2].id"
    assert "z" in diagnostic.message

    duplicate_nodes = ExecutionGraphV1(
        SCHEMA,
        (),
        (_node("z"), _node("a", line=11), _node("z", line=12), _node("a", line=13)),
    )
    diagnostic = _assert_diagnostic(duplicate_nodes, "EG003")
    assert diagnostic.path == "graph.nodes[2].id"
    assert "z" in diagnostic.message


def test_eg004_unknown_effect_resource_and_eg005_duplicate_effect_require_read_write():
    unknown = ExecutionGraphV1(
        SCHEMA, (_resource("r"),),
        (_node("n", effects=(EffectV1("missing", "READ"),)),),
    )
    diagnostic = _assert_diagnostic(unknown, "EG004")
    assert diagnostic.path == "graph.nodes[0].effects[0].resource_id"

    for modes in (("READ", "READ"), ("WRITE", "WRITE"), ("READ", "WRITE"), ("READ_WRITE", "READ")):
        duplicate = ExecutionGraphV1(
            SCHEMA, (_resource("r"),),
            (_node("n", effects=tuple(EffectV1("r", mode) for mode in modes)),),
        )
        diagnostic = _assert_diagnostic(duplicate, "EG005")
        assert diagnostic.path == "graph.nodes[0].effects[1].resource_id"
        assert "READ_WRITE" in diagnostic.message


def test_eg006_rejects_raw_invalid_or_subclassed_access_modes_without_hostile_protocols():
    class StringSubclass(str):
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

    for bad_mode in ("read", "READWRITE", "", StringSubclass("READ"), Throwing(), True, 1):
        candidate = ExecutionGraphV1(
            SCHEMA, (_resource("r"),),
            (_node("n", effects=(EffectV1("r", "READ"),)),),
        )
        object.__setattr__(candidate.nodes[0].effects[0], "mode", bad_mode)
        _assert_diagnostic(candidate, "EG006")


def test_eg007_eg008_and_eg009_dependencies_are_fail_closed_but_cross_node_cycles_are_deferred():
    unknown = ExecutionGraphV1(SCHEMA, (), (_node("n", depends_on=("missing",)),))
    assert _assert_diagnostic(unknown, "EG007").path == "graph.nodes[0].depends_on[0]"

    duplicate = ExecutionGraphV1(
        SCHEMA, (), (_node("a"), _node("b", depends_on=("a", "a"), line=11)),
    )
    assert _assert_diagnostic(duplicate, "EG008").path == "graph.nodes[1].depends_on[1]"

    self_dependency = ExecutionGraphV1(SCHEMA, (), (_node("self", depends_on=("self",)),))
    assert _assert_diagnostic(self_dependency, "EG009").path == "graph.nodes[0].depends_on[0]"

    # EG012 cycle witnesses are Slice 6. A non-self cycle remains accepted here.
    deferred_cycle = ExecutionGraphV1(
        SCHEMA, (), (_node("a", depends_on=("b",)), _node("b", depends_on=("a",), line=11)),
    )
    validate_execution_graph_v1(deferred_cycle)
    assert dump_execution_graph_v1(deferred_cycle).endswith("\n")


def test_eg010_rejects_invalid_kinds_operation_refs_ids_and_origins_after_forging():
    attacks: list[object] = []
    for field, value in (
        ("id", ""),
        ("id", "/absolute"),
        ("display_name", type("StringSubclass", (str,), {})("Node")),
        ("kind", "compute"),
        ("kind", "COPY"),
        ("operation_ref", ""),
        ("operation_ref", "bad\x00ref"),
        ("operation_ref", object()),
        ("target_resource", "/absolute"),
    ):
        graph = _valid_graph()
        object.__setattr__(graph.nodes[0], field, value)
        attacks.append(graph)

    for field, value in (("kind", ""), ("source_id", "/absolute"), ("line", True), ("line", 0), ("column", 0)):
        graph = _valid_graph()
        object.__setattr__(graph.nodes[0].origin, field, value)
        attacks.append(graph)

    resource = _valid_graph()
    object.__setattr__(resource.resources[0], "id", "a/../b")
    attacks.append(resource)

    dependency = _valid_graph()
    object.__setattr__(dependency.nodes[1], "depends_on", (type("StringSubclass", (str,), {})("prepare"),))
    attacks.append(dependency)

    for candidate in attacks:
        _assert_diagnostic(candidate, "EG010")


def test_eg011_render_target_must_be_known_and_have_write_or_read_write_effect():
    resources = (_resource("r"),)
    attacks = (
        _node("render", kind="RENDER", target_resource=None),
        _node("render", kind="RENDER", target_resource="missing"),
        _node("render", kind="RENDER", target_resource="r", effects=()),
        _node("render", kind="RENDER", target_resource="r", effects=(EffectV1("r", "READ"),)),
    )
    for node in attacks:
        diagnostic = _assert_diagnostic(ExecutionGraphV1(SCHEMA, resources, (node,)), "EG011")
        assert diagnostic.path == "graph.nodes[0].target_resource"

    for mode in ("WRITE", "READ_WRITE"):
        graph = ExecutionGraphV1(
            SCHEMA, resources,
            (_node("render", kind="RENDER", target_resource="r", effects=(EffectV1("r", mode),)),),
        )
        validate_execution_graph_v1(graph)


def test_empty_and_well_formed_graph_validate_and_dump_deterministically_under_concurrency():
    empty = ExecutionGraphV1(SCHEMA, (), ())
    graph = _valid_graph()
    validate_execution_graph_v1(empty)
    validate_execution_graph_v1(graph)
    expected = (dump_execution_graph_v1(empty), dump_execution_graph_v1(graph))

    def validate_and_dump(index: int) -> str:
        candidate = (empty, graph)[index % 2]
        validate_execution_graph_v1(candidate)
        return dump_execution_graph_v1(candidate)

    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(validate_and_dump, range(128)))
    assert observed == tuple(expected[index % 2] for index in range(128))


def test_slice2_surface_does_not_derive_edges_stages_or_deferred_contracts():
    forbidden = {
        "EdgeV1", "StageV1", "ResolvedExecutionGraphV1", "resolve_execution_graph_v1",
        "Legacy", "Capability", "Telemetry", "Executor",
    }
    module = __import__("relativity_kernel_dsl.execution_graph_v1", fromlist=("*",))
    assert forbidden.isdisjoint(vars(module))
