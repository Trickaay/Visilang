"""Private ExecutionGraph-v1 records, validation, and canonical serialization.

This Slice 2 module owns immutable declarations and fail-closed graph validation.
It deliberately contains no resolver, edges, stages, cycle witnesses, adapter,
runtime, capability classification, telemetry, descriptors, or execution seam.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
import json
import re


SCHEMA_V1 = "relativity.execution-graph/v1"
EXECUTION_GRAPH_DIAGNOSTIC_CODES_V1 = (
    "EG001", "EG002", "EG003", "EG004", "EG005", "EG006", "EG007",
    "EG008", "EG009", "EG010", "EG011", "EG012", "EG013", "EG014",
)
_NODE_KINDS = frozenset(("COMPUTE", "RENDER", "HOST"))
_EFFECT_MODES = frozenset(("READ", "WRITE", "READ_WRITE"))
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True, slots=True)
class Origin:
    kind: str
    source_id: str
    line: int
    column: int | None

    def __post_init__(self) -> None:
        _validate_owned_tree(self)


@dataclass(frozen=True, slots=True)
class ResourceDeclV1:
    id: str
    display_name: str
    origin: Origin

    def __post_init__(self) -> None:
        _validate_owned_tree(self)


@dataclass(frozen=True, slots=True)
class EffectV1:
    resource_id: str
    mode: str

    def __post_init__(self) -> None:
        _validate_owned_tree(self)


@dataclass(frozen=True, slots=True)
class NodeV1:
    id: str
    display_name: str
    kind: str
    operation_ref: str
    effects: tuple[EffectV1, ...]
    depends_on: tuple[str, ...]
    target_resource: str | None
    origin: Origin

    def __post_init__(self) -> None:
        _validate_owned_tree(self)


@dataclass(frozen=True, slots=True)
class ExecutionGraphV1:
    schema: str
    resources: tuple[ResourceDeclV1, ...]
    nodes: tuple[NodeV1, ...]

    def __post_init__(self) -> None:
        _validate_owned_tree(self)


@dataclass(frozen=True, slots=True)
class ExecutionGraphDiagnosticV1:
    """One deterministic private validation diagnostic."""

    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or type(self.path) is not str or type(self.message) is not str:
            raise TypeError("diagnostic fields must be exact strings")
        if not self.code or not self.path or not self.message:
            raise ValueError("diagnostic fields must be nonempty")


class ExecutionGraphValidationErrorV1(ValueError):
    """Deterministic immutable carrier for one exact graph diagnostic."""

    __slots__ = ("diagnostics", "_locked")

    def __init__(self, diagnostics: tuple[ExecutionGraphDiagnosticV1, ...]) -> None:
        if (
            type(diagnostics) is not tuple
            or len(diagnostics) != 1
            or type(diagnostics[0]) is not ExecutionGraphDiagnosticV1
        ):
            raise TypeError("diagnostics must be one exact ExecutionGraphDiagnosticV1 tuple")
        object.__setattr__(self, "diagnostics", diagnostics)
        diagnostic = diagnostics[0]
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to field of frozen validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


def _type_error(field: str, expected: str) -> None:
    raise TypeError(f"{field} must be {expected}")


def _exact_string(value: object, field: str, *, nonempty: bool = True) -> str:
    if type(value) is not str:
        _type_error(field, "an exact string")
    if nonempty and not value:
        raise ValueError(f"{field} must be nonempty")
    if "\x00" in value:
        raise ValueError(f"{field} must be NUL-free")
    return value


def _stable_id(value: object, field: str) -> str:
    identifier = _exact_string(value, field)
    normalized = identifier.replace("\\", "/")
    if (
        identifier.startswith(("/", "\\"))
        or _DRIVE_PREFIX.match(identifier) is not None
        or ".." in normalized.split("/")
    ):
        raise ValueError(f"{field} must be stable and relative")
    return identifier


def _display_name(value: object, field: str) -> None:
    _exact_string(value, field)


def _enter_record(
    value: object,
    expected: type[object],
    field: str,
    seen: set[int],
    active: set[int],
) -> int:
    if type(value) is not expected:
        _type_error(field, f"an exact {expected.__name__} record")
    identity = id(value)
    if identity in active:
        raise ValueError("record cycle is not allowed")
    if identity in seen:
        raise ValueError("record alias is not allowed")
    seen.add(identity)
    active.add(identity)
    return identity


def _leave_record(identity: int, active: set[int]) -> None:
    active.remove(identity)


def _validate_origin(
    value: object, field: str, seen: set[int], active: set[int]
) -> None:
    identity = _enter_record(value, Origin, field, seen, active)
    origin = value
    _exact_string(origin.kind, f"{field}.kind")  # type: ignore[union-attr]
    _stable_id(origin.source_id, f"{field}.source_id")  # type: ignore[union-attr]
    if type(origin.line) is not int or origin.line < 1:  # type: ignore[union-attr]
        _type_error(f"{field}.line", "an exact positive integer")
    if origin.column is not None and (  # type: ignore[union-attr]
        type(origin.column) is not int or origin.column < 1  # type: ignore[union-attr]
    ):
        _type_error(f"{field}.column", "None or an exact positive integer")
    _leave_record(identity, active)


def _validate_resource(
    value: object, field: str, seen: set[int], active: set[int]
) -> None:
    identity = _enter_record(value, ResourceDeclV1, field, seen, active)
    resource = value
    _stable_id(resource.id, f"{field}.id")  # type: ignore[union-attr]
    _display_name(resource.display_name, f"{field}.display_name")  # type: ignore[union-attr]
    _validate_origin(resource.origin, f"{field}.origin", seen, active)  # type: ignore[union-attr]
    _leave_record(identity, active)


def _validate_effect(
    value: object, field: str, seen: set[int], active: set[int]
) -> None:
    identity = _enter_record(value, EffectV1, field, seen, active)
    effect = value
    _stable_id(effect.resource_id, f"{field}.resource_id")  # type: ignore[union-attr]
    mode = _exact_string(effect.mode, f"{field}.mode")  # type: ignore[union-attr]
    if mode not in _EFFECT_MODES:
        raise ValueError(f"{field}.mode must be READ, WRITE, or READ_WRITE")
    _leave_record(identity, active)


def _validate_node(
    value: object, field: str, seen: set[int], active: set[int]
) -> None:
    identity = _enter_record(value, NodeV1, field, seen, active)
    node = value
    _stable_id(node.id, f"{field}.id")  # type: ignore[union-attr]
    _display_name(node.display_name, f"{field}.display_name")  # type: ignore[union-attr]
    kind = _exact_string(node.kind, f"{field}.kind")  # type: ignore[union-attr]
    if kind not in _NODE_KINDS:
        raise ValueError(f"{field}.kind must be COMPUTE, RENDER, or HOST")
    _exact_string(node.operation_ref, f"{field}.operation_ref")  # type: ignore[union-attr]
    if type(node.effects) is not tuple:  # type: ignore[union-attr]
        _type_error(f"{field}.effects", "an exact tuple")
    for index, effect in enumerate(node.effects):  # type: ignore[union-attr]
        _validate_effect(effect, f"{field}.effects[{index}]", seen, active)
    if type(node.depends_on) is not tuple:  # type: ignore[union-attr]
        _type_error(f"{field}.depends_on", "an exact tuple")
    for index, dependency in enumerate(node.depends_on):  # type: ignore[union-attr]
        _stable_id(dependency, f"{field}.depends_on[{index}]")
    if node.target_resource is not None:  # type: ignore[union-attr]
        _stable_id(node.target_resource, f"{field}.target_resource")  # type: ignore[union-attr]
    _validate_origin(node.origin, f"{field}.origin", seen, active)  # type: ignore[union-attr]
    _leave_record(identity, active)


def _validate_graph(
    value: object, field: str, seen: set[int], active: set[int]
) -> None:
    identity = _enter_record(value, ExecutionGraphV1, field, seen, active)
    graph = value
    schema = _exact_string(graph.schema, f"{field}.schema")  # type: ignore[union-attr]
    if schema != SCHEMA_V1:
        raise ValueError(f"{field}.schema must be {SCHEMA_V1!r}")
    if type(graph.resources) is not tuple:  # type: ignore[union-attr]
        _type_error(f"{field}.resources", "an exact tuple")
    for index, resource in enumerate(graph.resources):  # type: ignore[union-attr]
        _validate_resource(resource, f"{field}.resources[{index}]", seen, active)
    if type(graph.nodes) is not tuple:  # type: ignore[union-attr]
        _type_error(f"{field}.nodes", "an exact tuple")
    for index, node in enumerate(graph.nodes):  # type: ignore[union-attr]
        _validate_node(node, f"{field}.nodes[{index}]", seen, active)
    _leave_record(identity, active)


def _validate_owned_tree(value: object) -> None:
    seen: set[int] = set()
    active: set[int] = set()
    record_type = type(value)
    if record_type is Origin:
        _validate_origin(value, "origin", seen, active)
    elif record_type is ResourceDeclV1:
        _validate_resource(value, "resource", seen, active)
    elif record_type is EffectV1:
        _validate_effect(value, "effect", seen, active)
    elif record_type is NodeV1:
        _validate_node(value, "node", seen, active)
    elif record_type is ExecutionGraphV1:
        _validate_graph(value, "graph", seen, active)
    else:
        _type_error("value", "an exact ExecutionGraph-v1 record")


def _validation_fail(code: str, path: str, message: str) -> None:
    raise ExecutionGraphValidationErrorV1((ExecutionGraphDiagnosticV1(code, path, message),))


def _validation_record(
    value: object,
    expected: type[object],
    path: str,
    seen: set[int],
    active: set[int],
) -> int:
    if type(value) is not expected:
        _validation_fail("EG001", path, f"expected exact {expected.__name__} record")
    identity = id(value)
    if identity in active:
        _validation_fail("EG001", path, "record cycle is not allowed")
    if identity in seen:
        _validation_fail("EG001", path, "shared record alias is not allowed")
    seen.add(identity)
    active.add(identity)
    return identity


def _validation_string(value: object, path: str, *, stable: bool = False) -> str:
    if type(value) is not str or not value or "\x00" in value:
        _validation_fail("EG010", path, "expected exact nonempty NUL-free string")
    if stable:
        normalized = value.replace("\\", "/")
        if (
            value.startswith(("/", "\\"))
            or _DRIVE_PREFIX.match(value) is not None
            or ".." in normalized.split("/")
        ):
            _validation_fail("EG010", path, "identifier must be stable and relative")
    return value


def _validation_origin(
    value: object, path: str, seen: set[int], active: set[int]
) -> None:
    identity = _validation_record(value, Origin, path, seen, active)
    _validation_string(value.kind, f"{path}.kind")  # type: ignore[union-attr]
    _validation_string(value.source_id, f"{path}.source_id", stable=True)  # type: ignore[union-attr]
    if type(value.line) is not int or value.line < 1:  # type: ignore[union-attr]
        _validation_fail("EG010", f"{path}.line", "expected exact positive integer")
    if value.column is not None and (  # type: ignore[union-attr]
        type(value.column) is not int or value.column < 1  # type: ignore[union-attr]
    ):
        _validation_fail("EG010", f"{path}.column", "expected None or exact positive integer")
    active.remove(identity)


def _validation_resource(
    value: object, path: str, seen: set[int], active: set[int]
) -> None:
    identity = _validation_record(value, ResourceDeclV1, path, seen, active)
    _validation_string(value.id, f"{path}.id", stable=True)  # type: ignore[union-attr]
    _validation_string(value.display_name, f"{path}.display_name")  # type: ignore[union-attr]
    _validation_origin(value.origin, f"{path}.origin", seen, active)  # type: ignore[union-attr]
    active.remove(identity)


def _validation_effect(
    value: object, path: str, seen: set[int], active: set[int]
) -> None:
    identity = _validation_record(value, EffectV1, path, seen, active)
    _validation_string(value.resource_id, f"{path}.resource_id", stable=True)  # type: ignore[union-attr]
    mode = value.mode  # type: ignore[union-attr]
    if type(mode) is not str or mode not in _EFFECT_MODES:
        _validation_fail("EG006", f"{path}.mode", "access mode must be READ, WRITE, or READ_WRITE")
    active.remove(identity)


def _validation_node(
    value: object, path: str, seen: set[int], active: set[int]
) -> None:
    identity = _validation_record(value, NodeV1, path, seen, active)
    _validation_string(value.id, f"{path}.id", stable=True)  # type: ignore[union-attr]
    _validation_string(value.display_name, f"{path}.display_name")  # type: ignore[union-attr]
    kind = _validation_string(value.kind, f"{path}.kind")  # type: ignore[union-attr]
    if kind not in _NODE_KINDS:
        _validation_fail("EG010", f"{path}.kind", "kind must be COMPUTE, RENDER, or HOST")
    _validation_string(value.operation_ref, f"{path}.operation_ref")  # type: ignore[union-attr]
    if type(value.effects) is not tuple:  # type: ignore[union-attr]
        _validation_fail("EG001", f"{path}.effects", "expected exact tuple")
    for index, effect in enumerate(value.effects):  # type: ignore[union-attr]
        _validation_effect(effect, f"{path}.effects[{index}]", seen, active)
    if type(value.depends_on) is not tuple:  # type: ignore[union-attr]
        _validation_fail("EG001", f"{path}.depends_on", "expected exact tuple")
    for index, dependency in enumerate(value.depends_on):  # type: ignore[union-attr]
        _validation_string(dependency, f"{path}.depends_on[{index}]", stable=True)
    target = value.target_resource  # type: ignore[union-attr]
    if target is not None:
        _validation_string(target, f"{path}.target_resource", stable=True)
    _validation_origin(value.origin, f"{path}.origin", seen, active)  # type: ignore[union-attr]
    active.remove(identity)


def validate_execution_graph_v1(graph: ExecutionGraphV1) -> None:
    """Fail closed over Slice 2 structure and references in declaration order."""
    seen: set[int] = set()
    active: set[int] = set()
    try:
        identity = _validation_record(graph, ExecutionGraphV1, "graph", seen, active)
        if type(graph.schema) is not str or graph.schema != SCHEMA_V1:
            _validation_fail("EG001", "graph.schema", f"schema must be {SCHEMA_V1!r}")
        if type(graph.resources) is not tuple:
            _validation_fail("EG001", "graph.resources", "expected exact tuple")
        for index, resource in enumerate(graph.resources):
            _validation_resource(resource, f"graph.resources[{index}]", seen, active)
        if type(graph.nodes) is not tuple:
            _validation_fail("EG001", "graph.nodes", "expected exact tuple")
        for index, node in enumerate(graph.nodes):
            _validation_node(node, f"graph.nodes[{index}]", seen, active)
        active.remove(identity)

        resource_positions: dict[str, int] = {}
        for index, resource in enumerate(graph.resources):
            if resource.id in resource_positions:
                _validation_fail(
                    "EG002", f"graph.resources[{index}].id",
                    f"duplicate resource id {resource.id!r}",
                )
            resource_positions[resource.id] = index

        node_positions: dict[str, int] = {}
        for index, node in enumerate(graph.nodes):
            if node.id in node_positions:
                _validation_fail(
                    "EG003", f"graph.nodes[{index}].id", f"duplicate node id {node.id!r}",
                )
            node_positions[node.id] = index

        resource_ids = frozenset(resource_positions)
        node_ids = frozenset(node_positions)
        for node_index, node in enumerate(graph.nodes):
            effect_positions: dict[str, int] = {}
            effect_modes: dict[str, str] = {}
            for effect_index, effect in enumerate(node.effects):
                effect_path = f"graph.nodes[{node_index}].effects[{effect_index}]"
                if effect.resource_id not in resource_ids:
                    _validation_fail(
                        "EG004", f"{effect_path}.resource_id",
                        f"unknown effect resource {effect.resource_id!r}",
                    )
                if effect.resource_id in effect_positions:
                    _validation_fail(
                        "EG005", f"{effect_path}.resource_id",
                        f"duplicate effect resource {effect.resource_id!r}; use one READ_WRITE effect",
                    )
                effect_positions[effect.resource_id] = effect_index
                effect_modes[effect.resource_id] = effect.mode

            dependency_positions: dict[str, int] = {}
            for dependency_index, dependency in enumerate(node.depends_on):
                dependency_path = f"graph.nodes[{node_index}].depends_on[{dependency_index}]"
                if dependency not in node_ids:
                    _validation_fail(
                        "EG007", dependency_path, f"unknown dependency {dependency!r}",
                    )
                if dependency in dependency_positions:
                    _validation_fail(
                        "EG008", dependency_path, f"duplicate dependency {dependency!r}",
                    )
                if dependency == node.id:
                    _validation_fail("EG009", dependency_path, "self dependency is not allowed")
                dependency_positions[dependency] = dependency_index

            if node.kind == "RENDER":
                target = node.target_resource
                if (
                    target is None
                    or target not in resource_ids
                    or effect_modes.get(target) not in {"WRITE", "READ_WRITE"}
                ):
                    _validation_fail(
                        "EG011", f"graph.nodes[{node_index}].target_resource",
                        "render target must be a known resource with one WRITE or READ_WRITE effect",
                    )
    except ExecutionGraphValidationErrorV1:
        raise
    except Exception as exc:
        raise ExecutionGraphValidationErrorV1((ExecutionGraphDiagnosticV1(
            "EG001", "graph", "malformed ExecutionGraph-v1 record tree",
        ),)) from exc


def _origin_document(origin: Origin) -> dict[str, object]:
    return {
        "kind": origin.kind,
        "source_id": origin.source_id,
        "line": origin.line,
        "column": origin.column,
    }


def dump_execution_graph_v1(graph: ExecutionGraphV1) -> str:
    """Return canonical compact ASCII JSON after fail-closed Slice 2 validation."""
    validate_execution_graph_v1(graph)
    document = {
        "schema": graph.schema,
        "resources": [
            {
                "id": resource.id,
                "display_name": resource.display_name,
                "origin": _origin_document(resource.origin),
            }
            for resource in graph.resources
        ],
        "nodes": [
            {
                "id": node.id,
                "display_name": node.display_name,
                "kind": node.kind,
                "operation_ref": node.operation_ref,
                "effects": [
                    {"resource_id": effect.resource_id, "mode": effect.mode}
                    for effect in node.effects
                ],
                "depends_on": list(node.depends_on),
                "target_resource": node.target_resource,
                "origin": _origin_document(node.origin),
            }
            for node in graph.nodes
        ],
    }
    return json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ) + "\n"
