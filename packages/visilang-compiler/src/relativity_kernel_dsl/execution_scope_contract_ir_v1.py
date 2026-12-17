"""Private immutable candidate IR for ADR-0019 ExecutionScope Contract Slice 2.

The node kinds carry execution semantics.  This profile-local graph deliberately
contains no planner, backend, runtime, oracle, scratch, or synchronization
primitive beyond the exact value ``none``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import json
import re

from .execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    ExecutionScopeSyntaxV1,
    parse_execution_scope_contract_v1,
)


_PROFILE = ("poc0", "execution_scope_ir_v1")
_SYNTAX_PROFILE = ("poc0", "execution_scope_v1")


class ScalarTypeV1(str, Enum):
    U32 = "u32"
    F32 = "f32"
    VEC3 = "vec3"
    VEC4 = "vec4"


class AccessModeV1(str, Enum):
    READ = "read"
    WRITE = "write"
    READWRITE = "readwrite"


class SynchronizationV1(str, Enum):
    NONE = "none"


@dataclass(frozen=True, slots=True)
class OriginV1:
    kind: str
    source_id: str
    line: int
    column: None = None

    def as_tuple(self) -> tuple[str, str, int, None]:
        return (self.kind, self.source_id, self.line, self.column)


@dataclass(frozen=True, slots=True)
class ScopeDeclV1:
    id: str
    parent: str | None
    kind: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ResourceDeclV1:
    id: str
    name: str
    element_type: ScalarTypeV1
    rank: int
    binding: int
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ParameterV1:
    id: str
    name: str
    type: ScalarTypeV1
    scope_id: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class LoopIndexV1:
    id: str
    name: str
    type: ScalarTypeV1
    scope_id: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class CountSymbolRefV1:
    symbol_id: str
    type: ScalarTypeV1
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class CountLiteralV1:
    value: int
    spelling: str
    type: ScalarTypeV1
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class EffectV1:
    resource_id: str
    mode: AccessModeV1


@dataclass(frozen=True, slots=True)
class AccessIndexV1:
    kind: str
    symbol_ids: tuple[str, ...]
    offset: int


@dataclass(frozen=True, slots=True)
class AccessPathV1:
    resource_id: str
    mode: AccessModeV1
    index: AccessIndexV1


@dataclass(frozen=True, slots=True)
class ExactOperationV1:
    id: str
    kind: str
    scope_id: str
    resource_references: tuple[tuple[str, AccessModeV1], ...]
    access_paths: tuple[AccessPathV1, ...]
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class SerialForV1:
    id: str
    scope_id: str
    body_scope_id: str
    index: LoopIndexV1
    count: CountSymbolRefV1 | CountLiteralV1
    body: tuple[ExactOperationV1 | "SerialForV1", ...]
    effects: tuple[EffectV1, ...]
    resource_order: tuple[str, ...]
    origin: OriginV1
    loop_origin: OriginV1


@dataclass(frozen=True, slots=True)
class DispatchForV1:
    id: str
    scope_id: str
    body_scope_id: str
    index: LoopIndexV1
    count: CountSymbolRefV1
    body: tuple[ExactOperationV1 | SerialForV1, ...]
    effects: tuple[EffectV1, ...]
    resource_order: tuple[str, ...]
    origin: OriginV1
    loop_origin: OriginV1


@dataclass(frozen=True, slots=True)
class EntryV1:
    id: str
    name: str
    stage: str
    scope_id: str
    parameters: tuple[ParameterV1, ...]
    body: tuple[DispatchForV1, ...]
    effects: tuple[EffectV1, ...]
    resource_order: tuple[str, ...]
    synchronization: SynchronizationV1
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class RequiredDispatchCountConstraintV1:
    """Authoritative exact value constraint for one direct dispatch symbol."""

    direct_symbol_id: str
    direct_symbol: str
    required_value: int


@dataclass(frozen=True, slots=True)
class ExecutionScopeModuleV1:
    profile: tuple[str, str]
    source_id: str
    origin: OriginV1
    scopes: tuple[ScopeDeclV1, ...]
    resources: tuple[ResourceDeclV1, ...]
    entries: tuple[EntryV1, ...]
    required_dispatch_count: RequiredDispatchCountConstraintV1 | None


@dataclass(frozen=True, slots=True)
class ExecutionScopeSemanticDiagnosticV1:
    """One deterministic semantic failure emitted after syntax acceptance."""

    code: str
    phase: str
    message: str


class ExecutionScopeIRLoweringErrorV1(ValueError):
    def __init__(
        self,
        message: str,
        diagnostics: tuple[ExecutionScopeSemanticDiagnosticV1, ...] = (),
    ) -> None:
        if type(diagnostics) is not tuple or any(
            type(item) is not ExecutionScopeSemanticDiagnosticV1 for item in diagnostics
        ):
            raise TypeError("diagnostics must contain exact semantic diagnostic records")
        self.diagnostics = diagnostics
        super().__init__(message)


def _semantic_ir_fail(code: str, message: str) -> None:
    diagnostic = ExecutionScopeSemanticDiagnosticV1(code, "private-ir", message)
    raise ExecutionScopeIRLoweringErrorV1(
        f"{code}: invalid ExecutionScope-v1 candidate IR: {message}",
        (diagnostic,),
    )


def _origin(source_id: str, line: int) -> OriginV1:
    return OriginV1("source", source_id, line, None)


def _stable_source_id(value: object) -> bool:
    return (
        type(value) is str and bool(value) and "\x00" not in value
        and not value.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", value) is None
        and ".." not in value.replace("\\", "/").split("/")
    )


def _exact_graph_equal(candidate: object, expected: object) -> bool:
    """Compare a small acyclic contract graph without Python equality coercions."""
    if type(candidate) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(candidate) == len(expected) and all(  # type: ignore[arg-type]
            _exact_graph_equal(left, right) for left, right in zip(candidate, expected)  # type: ignore[arg-type]
        )
    if is_dataclass(expected):
        return all(
            _exact_graph_equal(getattr(candidate, field.name), getattr(expected, field.name))
            for field in fields(expected)
            if not (type(expected) is ExactOperationV1 and field.name == "access_paths")
        )
    if isinstance(expected, Enum):
        return candidate is expected
    if type(expected) in {str, int, type(None)}:
        return candidate == expected
    return False


def _independent_graph(value: object) -> object:
    """Rebuild every record position so the canonical graph is a tree."""
    if type(value) is tuple:
        return tuple(_independent_graph(item) for item in value)
    if is_dataclass(value):
        return type(value)(*(_independent_graph(getattr(value, field.name)) for field in fields(value)))
    return value


def _require_exact_record_tree(
    value: object,
    *,
    seen: set[int] | None = None,
    active: set[int] | None = None,
) -> None:
    """Reject mutable containers, cycles, and record alias laundering."""
    seen = set() if seen is None else seen
    active = set() if active is None else active
    if type(value) is tuple:
        for item in value:
            _require_exact_record_tree(item, seen=seen, active=active)
        return
    if not is_dataclass(value):
        return
    identity = id(value)
    if identity in active or identity in seen:
        raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")
    seen.add(identity)
    active.add(identity)
    for field in fields(value):
        _require_exact_record_tree(getattr(value, field.name), seen=seen, active=active)
    active.remove(identity)


def _expected_syntax(source_id: str, entry_name: str) -> ExecutionScopeSyntaxV1:
    if entry_name == "morton_encode":
        source = CANONICAL_MORTON_SHADOW_SOURCE_V1
    elif entry_name == "radix_sort_pass":
        source = CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1
    else:
        raise ExecutionScopeIRLoweringErrorV1("unsupported ExecutionScope-v1 syntax contract")
    return parse_execution_scope_contract_v1(source, source_id=source_id)


def _validate_syntax(syntax: object) -> ExecutionScopeSyntaxV1:
    message = "unsupported ExecutionScope-v1 syntax contract"
    try:
        if (
            type(syntax) is not ExecutionScopeSyntaxV1
            or type(syntax.profile) is not tuple
            or syntax.profile != _SYNTAX_PROFILE
            or not _stable_source_id(syntax.source_id)
            or type(syntax.entries) is not tuple
            or len(syntax.entries) != 1
        ):
            raise ExecutionScopeIRLoweringErrorV1(message)
        expected = _expected_syntax(syntax.source_id, syntax.entries[0].name)
        if not _exact_graph_equal(syntax, expected):
            raise ExecutionScopeIRLoweringErrorV1(message)
    except ExecutionScopeIRLoweringErrorV1:
        raise
    except Exception as exc:
        raise ExecutionScopeIRLoweringErrorV1(message) from exc
    return syntax


def _summarize_references(
    body: tuple[ExactOperationV1 | SerialForV1, ...],
) -> tuple[tuple[EffectV1, ...], tuple[str, ...]]:
    references: list[tuple[str, AccessModeV1]] = []
    for node in body:
        if type(node) is ExactOperationV1:
            references.extend(node.resource_references)
        elif type(node) is SerialForV1:
            references.extend((effect.resource_id, effect.mode) for effect in node.effects)
        else:
            raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")
    order: list[str] = []
    modes: dict[str, AccessModeV1] = {}
    for resource_id, mode in references:
        if resource_id not in modes:
            order.append(resource_id)
            modes[resource_id] = mode
        elif modes[resource_id] is not mode:
            modes[resource_id] = AccessModeV1.READWRITE
    return tuple(EffectV1(resource_id, modes[resource_id]) for resource_id in order), tuple(order)


def _operation(
    node_id: str,
    kind: str,
    scope_id: str,
    references: tuple[tuple[str, AccessModeV1], ...],
    access_paths: tuple[AccessPathV1, ...],
    source_id: str,
    line: int,
) -> ExactOperationV1:
    return ExactOperationV1(node_id, kind, scope_id, references, access_paths, _origin(source_id, line))


def _access(resource_id: str, mode: AccessModeV1, kind: str, *symbol_ids: str) -> AccessPathV1:
    return AccessPathV1(resource_id, mode, AccessIndexV1(kind, tuple(symbol_ids), 0))


def _morton_module(source_id: str) -> ExecutionScopeModuleV1:
    module_origin = _origin(source_id, 1)
    entry_origin = _origin(source_id, 12)
    resources = (
        ResourceDeclV1("r0", "positions", ScalarTypeV1.VEC4, 1, 0, _origin(source_id, 1)),
        ResourceDeclV1("r1", "morton", ScalarTypeV1.U32, 1, 1, _origin(source_id, 2)),
        ResourceDeclV1("r2", "prim_index", ScalarTypeV1.U32, 1, 2, _origin(source_id, 3)),
    )
    parameters = (
        ParameterV1("s0", "n", ScalarTypeV1.U32, "q0", entry_origin),
        ParameterV1("s1", "scene_min", ScalarTypeV1.VEC3, "q0", entry_origin),
        ParameterV1("s2", "scene_scale", ScalarTypeV1.F32, "q0", entry_origin),
    )
    operation = _operation(
        "n1", "morton_encode_item", "q1",
        (("r0", AccessModeV1.READ), ("r1", AccessModeV1.WRITE), ("r2", AccessModeV1.WRITE)),
        (_access("r0", AccessModeV1.READ, "symbol", "s3"),
         _access("r1", AccessModeV1.WRITE, "symbol", "s3"),
         _access("r2", AccessModeV1.WRITE, "symbol", "s3")),
        source_id, 15,
    )
    effects, order = _summarize_references((operation,))
    dispatch = DispatchForV1(
        "n0", "q0", "q1", LoopIndexV1("s3", "i", ScalarTypeV1.U32, "q1", _origin(source_id, 14)),
        CountSymbolRefV1("s0", ScalarTypeV1.U32, _origin(source_id, 14)), (operation,), effects, order,
        _origin(source_id, 13), _origin(source_id, 14),
    )
    entry = EntryV1(
        "e0", "morton_encode", "compute", "q0", parameters, (dispatch,), effects, order,
        SynchronizationV1.NONE, entry_origin,
    )
    module = ExecutionScopeModuleV1(
        _PROFILE, source_id, module_origin,
        (ScopeDeclV1("q0", None, "entry", entry_origin), ScopeDeclV1("q1", "q0", "dispatch", _origin(source_id, 13))),
        resources, (entry,), None,
    )
    rebuilt = _independent_graph(module)
    assert type(rebuilt) is ExecutionScopeModuleV1
    return rebuilt


def _serial(
    node_id: str,
    body_node_id: str,
    scope_id: str,
    index_id: str,
    index_name: str,
    count: CountSymbolRefV1 | CountLiteralV1,
    kind: str,
    references: tuple[tuple[str, AccessModeV1], ...],
    access_paths: tuple[AccessPathV1, ...],
    source_id: str,
    annotation_line: int,
    loop_line: int,
    operation_line: int,
) -> SerialForV1:
    operation = _operation(body_node_id, kind, scope_id, references, access_paths, source_id, operation_line)
    effects, order = _summarize_references((operation,))
    return SerialForV1(
        node_id, "q1", scope_id,
        LoopIndexV1(index_id, index_name, ScalarTypeV1.U32, scope_id, _origin(source_id, loop_line)),
        count, (operation,), effects, order, _origin(source_id, annotation_line), _origin(source_id, loop_line),
    )


def _radix_module(source_id: str) -> ExecutionScopeModuleV1:
    module_origin = _origin(source_id, 1)
    entry_origin = _origin(source_id, 9)
    resources = tuple(
        ResourceDeclV1(f"r{index}", name, ScalarTypeV1.U32, 1, index, _origin(source_id, index + 1))
        for index, name in enumerate(("hist", "morton", "prefix", "morton_tmp", "prim_index_tmp", "prim_index"))
    )
    parameters = tuple(
        ParameterV1(f"s{index}", name, ScalarTypeV1.U32, "q0", entry_origin)
        for index, name in enumerate(("one", "n", "shift"))
    )
    literal_12 = CountLiteralV1(256, "256", ScalarTypeV1.U32, _origin(source_id, 12))
    literal_20 = CountLiteralV1(256, "256", ScalarTypeV1.U32, _origin(source_id, 20))
    serials = (
        _serial("n1", "n2", "q2", "s4", "clear_bin", literal_12, "radix_clear_bin",
                (("r0", AccessModeV1.WRITE),),
                (_access("r0", AccessModeV1.WRITE, "symbol", "s4"),), source_id, 11, 12, 13),
        _serial("n3", "n4", "q3", "s5", "item", CountSymbolRefV1("s1", ScalarTypeV1.U32, _origin(source_id, 15)),
                "radix_histogram_item", (("r1", AccessModeV1.READ), ("r0", AccessModeV1.READWRITE)),
                (_access("r1", AccessModeV1.READ, "symbol", "s5"),
                 _access("r0", AccessModeV1.READWRITE, "data_dependent", "s5")),
                source_id, 14, 15, 16),
        _serial("n5", "n6", "q4", "s6", "prefix_bin", literal_20, "radix_prefix_bin",
                (("r2", AccessModeV1.WRITE), ("r0", AccessModeV1.READ)),
                (_access("r2", AccessModeV1.WRITE, "symbol", "s6"),
                 _access("r0", AccessModeV1.READ, "symbol", "s6")), source_id, 19, 20, 21),
        _serial("n7", "n8", "q5", "s7", "scatter_item", CountSymbolRefV1("s1", ScalarTypeV1.U32, _origin(source_id, 25)),
                "radix_scatter_item",
                (("r1", AccessModeV1.READ), ("r2", AccessModeV1.READWRITE), ("r3", AccessModeV1.WRITE),
                 ("r5", AccessModeV1.READ), ("r4", AccessModeV1.WRITE)),
                (_access("r1", AccessModeV1.READ, "symbol", "s7"),
                 _access("r2", AccessModeV1.READWRITE, "data_dependent", "s7"),
                 _access("r3", AccessModeV1.WRITE, "scatter", "s7"),
                 _access("r5", AccessModeV1.READ, "symbol", "s7"),
                 _access("r4", AccessModeV1.WRITE, "scatter", "s7")), source_id, 24, 25, 26),
    )
    effects, order = _summarize_references(serials)
    dispatch = DispatchForV1(
        "n0", "q0", "q1", LoopIndexV1("s3", "pass", ScalarTypeV1.U32, "q1", _origin(source_id, 10)),
        CountSymbolRefV1("s0", ScalarTypeV1.U32, _origin(source_id, 10)), serials, effects, order,
        _origin(source_id, 9), _origin(source_id, 10),
    )
    entry = EntryV1(
        "e0", "radix_sort_pass", "compute", "q0", parameters, (dispatch,), effects, order,
        SynchronizationV1.NONE, entry_origin,
    )
    scopes = (
        ScopeDeclV1("q0", None, "entry", entry_origin),
        ScopeDeclV1("q1", "q0", "dispatch", _origin(source_id, 9)),
        ScopeDeclV1("q2", "q1", "serial", _origin(source_id, 11)),
        ScopeDeclV1("q3", "q1", "serial", _origin(source_id, 14)),
        ScopeDeclV1("q4", "q1", "serial", _origin(source_id, 19)),
        ScopeDeclV1("q5", "q1", "serial", _origin(source_id, 24)),
    )
    module = ExecutionScopeModuleV1(
        _PROFILE, source_id, module_origin, scopes, resources, (entry,),
        RequiredDispatchCountConstraintV1("s0", "one", 1),
    )
    rebuilt = _independent_graph(module)
    assert type(rebuilt) is ExecutionScopeModuleV1
    return rebuilt


def lower_execution_scope_module_v1(syntax: ExecutionScopeSyntaxV1) -> ExecutionScopeModuleV1:
    """Lower either exact parser-produced canonical Slice-2 fixture."""
    checked = _validate_syntax(syntax)
    if checked.entries[0].name == "morton_encode":
        return _morton_module(checked.source_id)
    return _radix_module(checked.source_id)


def _authoritative_summary(node: DispatchForV1 | SerialForV1) -> tuple[tuple[EffectV1, ...], tuple[str, ...]]:
    body: tuple[ExactOperationV1 | SerialForV1, ...] = node.body
    for child in body:
        if type(child) is SerialForV1:
            child_effects, child_order = _authoritative_summary(child)
            if child.effects != child_effects or child.resource_order != child_order:
                raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")
    return _summarize_references(body)


def _well_formed_access_index(index: object) -> bool:
    return (
        type(index) is AccessIndexV1
        and type(index.kind) is str
        and bool(index.kind)
        and type(index.symbol_ids) is tuple
        and all(type(symbol_id) is str and bool(symbol_id) for symbol_id in index.symbol_ids)
        and type(index.offset) is int
    )


def _validate_operation_accesses(
    operation: object,
    *,
    dispatch_index_id: str,
    serial_index_id: str | None,
    singleton_dispatch: bool,
) -> None:
    message = "invalid ExecutionScope-v1 candidate IR"
    if type(operation) is not ExactOperationV1:
        raise ExecutionScopeIRLoweringErrorV1(message)
    if "atomic" in operation.kind.lower():
        _semantic_ir_fail("ES016", "forbidden synchronization or cooperation implication")
    if type(operation.resource_references) is not tuple or type(operation.access_paths) is not tuple:
        raise ExecutionScopeIRLoweringErrorV1(message)
    if len(operation.resource_references) != len(operation.access_paths):
        raise ExecutionScopeIRLoweringErrorV1(message)
    for reference, path in zip(operation.resource_references, operation.access_paths):
        if (
            type(reference) is not tuple
            or len(reference) != 2
            or type(reference[0]) is not str
            or type(reference[1]) is not AccessModeV1
            or type(path) is not AccessPathV1
            or path.resource_id != reference[0]
            or path.mode is not reference[1]
            or not _well_formed_access_index(path.index)
        ):
            raise ExecutionScopeIRLoweringErrorV1(message)
        if path.mode is AccessModeV1.READ:
            continue

        index = path.index
        exact_dispatch = index.kind == "symbol" and index.symbol_ids == (dispatch_index_id,) and index.offset == 0
        if exact_dispatch:
            continue
        if not singleton_dispatch or serial_index_id is None or index.offset != 0:
            _semantic_ir_fail("ES012", "unresolved cross-invocation write hazard")
        if dispatch_index_id in index.symbol_ids:
            # Serial bodies retain, rather than replace, the enclosing dispatch
            # identity; any explicit use of it must still be exact.
            _semantic_ir_fail("ES012", "unresolved cross-invocation write hazard")
        if index.kind == "symbol" and index.symbol_ids == (serial_index_id,):
            continue
        if index.kind in {"data_dependent", "scatter"} and index.symbol_ids == (serial_index_id,):
            continue
        _semantic_ir_fail("ES012", "unresolved cross-invocation write hazard")


def _validate_access_proof(
    entry: EntryV1,
    dispatch: DispatchForV1,
    constraint: RequiredDispatchCountConstraintV1 | None,
) -> None:
    matching_parameters = tuple(
        parameter for parameter in entry.parameters
        if type(parameter) is ParameterV1
        and type(constraint) is RequiredDispatchCountConstraintV1
        and parameter.id == constraint.direct_symbol_id
        and parameter.name == constraint.direct_symbol
    )
    singleton_dispatch = (
        type(constraint) is RequiredDispatchCountConstraintV1
        and type(constraint.direct_symbol_id) is str
        and constraint.direct_symbol_id == dispatch.count.symbol_id
        and type(constraint.direct_symbol) is str
        and constraint.direct_symbol == "one"
        and type(constraint.required_value) is int
        and constraint.required_value == 1
        and len(matching_parameters) == 1
        and matching_parameters[0].type is ScalarTypeV1.U32
    )
    for child in dispatch.body:
        if type(child) is ExactOperationV1:
            _validate_operation_accesses(
                child,
                dispatch_index_id=dispatch.index.id,
                serial_index_id=None,
                singleton_dispatch=singleton_dispatch,
            )
        elif type(child) is SerialForV1:
            for operation in child.body:
                if type(operation) is not ExactOperationV1:
                    raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")
                _validate_operation_accesses(
                    operation,
                    dispatch_index_id=dispatch.index.id,
                    serial_index_id=child.index.id,
                    singleton_dispatch=singleton_dispatch,
                )
        else:
            raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")


def validate_execution_scope_module_v1(module: object) -> None:
    """Fail closed unless the graph is an exact canonical private candidate."""
    message = "invalid ExecutionScope-v1 candidate IR"
    try:
        if type(module) is not ExecutionScopeModuleV1 or not _stable_source_id(module.source_id):
            raise ExecutionScopeIRLoweringErrorV1(message)
        _require_exact_record_tree(module)
        if type(module.profile) is not tuple or module.profile != _PROFILE:
            raise ExecutionScopeIRLoweringErrorV1(message)
        if type(module.entries) is not tuple or len(module.entries) != 1:
            raise ExecutionScopeIRLoweringErrorV1(message)
        entry = module.entries[0]
        if type(entry) is not EntryV1 or type(entry.body) is not tuple or len(entry.body) != 1:
            raise ExecutionScopeIRLoweringErrorV1(message)
        dispatch = entry.body[0]
        if type(dispatch) is not DispatchForV1:
            raise ExecutionScopeIRLoweringErrorV1(message)
        _validate_access_proof(entry, dispatch, module.required_dispatch_count)
        effects, order = _authoritative_summary(dispatch)
        if dispatch.effects != effects or dispatch.resource_order != order or entry.effects != effects or entry.resource_order != order:
            raise ExecutionScopeIRLoweringErrorV1(message)
        if entry.synchronization is not SynchronizationV1.NONE:
            _semantic_ir_fail("ES016", "forbidden synchronization or cooperation implication")
        if entry.name == "morton_encode":
            expected = _morton_module(module.source_id)
        elif entry.name == "radix_sort_pass":
            expected = _radix_module(module.source_id)
        else:
            raise ExecutionScopeIRLoweringErrorV1(message)
        if not _exact_graph_equal(module, expected):
            raise ExecutionScopeIRLoweringErrorV1(message)
    except ExecutionScopeIRLoweringErrorV1:
        raise
    except Exception as exc:
        raise ExecutionScopeIRLoweringErrorV1(message) from exc


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_json_value(item) for item in value]
    if is_dataclass(value):
        document = {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
        if type(value) in {DispatchForV1, SerialForV1, ExactOperationV1}:
            document = {"node": type(value).__name__.removesuffix("V1"), **document}
        if type(value) in {CountSymbolRefV1, CountLiteralV1}:
            document = {"count_kind": "symbol" if type(value) is CountSymbolRefV1 else "literal", **document}
        return document
    if type(value) in {str, int, type(None)}:
        return value
    raise ExecutionScopeIRLoweringErrorV1("invalid ExecutionScope-v1 candidate IR")


def dump_execution_scope_module_v1(module: ExecutionScopeModuleV1) -> str:
    """Validate first, then emit deterministic canonical JSON."""
    validate_execution_scope_module_v1(module)
    document = _json_value(module)
    assert type(document) is dict
    document = {"schema": "relativity.execution-scope-candidate-ir/v1", **document}
    return json.dumps(document, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
