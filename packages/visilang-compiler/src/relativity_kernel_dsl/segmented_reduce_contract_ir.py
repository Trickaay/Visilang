"""Profile-local immutable candidate IR for ADR-0017 Contract Slice 1.

This is deliberately separate from the shared TypedIR, backends, and adapters.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re

from .segmented_reduce_frontend import (
    SegmentedReduceEntry,
    SegmentedReduceField,
    SegmentedReduceParameter,
    SegmentedReduceStatement,
    SegmentedReduceSyntax,
)


_PROFILE = ("poc0", "segmented_reduce_csr_f64_add_source_v1")


class ScalarType(str, Enum):
    U32 = "u32"
    F64 = "f64"


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"


class Stage(str, Enum):
    COMPUTE = "compute"


class Operator(str, Enum):
    ADD = "add"


class Layout(str, Enum):
    CSR_OFFSETS = "csr_offsets"


class Scope(str, Enum):
    DISPATCH = "dispatch"


class Order(str, Enum):
    SOURCE = "source"


class EmptyPolicy(str, Enum):
    IDENTITY = "identity"


class DispatchPolicy(str, Enum):
    FIXED_ONE_WORKGROUP = "fixed_one_workgroup"


@dataclass(frozen=True, slots=True)
class Origin:
    kind: str
    source_id: str
    line: int
    column: int | None

    def as_tuple(self) -> tuple[str, str, int, int | None]:
        return (self.kind, self.source_id, self.line, self.column)


@dataclass(frozen=True, slots=True)
class ScopeDeclV1:
    id: str
    parent: str | None
    origin: Origin


@dataclass(frozen=True, slots=True)
class ResourceDeclV1:
    id: str
    name: str
    element_type: ScalarType
    rank: int
    origin: Origin


@dataclass(frozen=True, slots=True)
class CountParameterV1:
    id: str
    name: str
    type: ScalarType
    scope_id: str
    origin: Origin


@dataclass(frozen=True, slots=True)
class CountRefV1:
    id: str
    type: ScalarType
    symbol_id: str
    origin: Origin


@dataclass(frozen=True, slots=True)
class EffectV1:
    resource_id: str
    mode: AccessMode


@dataclass(frozen=True, slots=True)
class ComputeProtocolV1:
    dispatch_symbol: None
    policy: DispatchPolicy
    workgroups: tuple[int, int, int]
    local_size: tuple[int, int, int]
    active_invocation: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SegmentedReduceRegion:
    id: str
    origin: Origin
    scope_id: str
    input_resource: str
    offsets_resource: str
    output_resource: str
    value_count: CountRefV1
    segment_count: CountRefV1
    value_type: ScalarType
    operator: Operator
    identity: str
    layout: Layout
    scope: Scope
    order: Order
    empty: EmptyPolicy
    effects: tuple[EffectV1, ...]
    resource_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EntryV1:
    id: str
    name: str
    stage: Stage
    scope_id: str
    parameters: tuple[CountParameterV1, ...]
    body: tuple[SegmentedReduceRegion, ...]
    effects: tuple[EffectV1, ...]
    resource_order: tuple[str, ...]
    protocol: ComputeProtocolV1
    origin: Origin


@dataclass(frozen=True, slots=True)
class SegmentedReduceModuleV1:
    profile: tuple[str, str]
    source_id: str
    origin: Origin
    scopes: tuple[ScopeDeclV1, ...]
    resources: tuple[ResourceDeclV1, ...]
    entries: tuple[EntryV1, ...]


class SegmentedReduceLoweringError(ValueError):
    pass


def _source_origin(source_id: str, line: int) -> Origin:
    return Origin("source", source_id, line, None)


def _stable_source_id(value: object) -> bool:
    return (
        type(value) is str and bool(value) and "\x00" not in value
        and not value.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", value) is None
        and ".." not in value.replace("\\", "/").split("/")
    )


def lower_segmented_reduce_module_v1(syntax: SegmentedReduceSyntax) -> SegmentedReduceModuleV1:
    """Lower only the exact parser-produced profile-local syntax graph."""
    if type(syntax) is not SegmentedReduceSyntax:
        raise TypeError("lower_segmented_reduce_module_v1 requires an exact SegmentedReduceSyntax")
    expected_fields = (
        ("contributions", "f64[]", 1),
        ("segment_offsets", "u32[]", 2),
        ("segment_sums", "f64[]", 3),
    )
    if (
        type(syntax.profile) is not tuple
        or syntax.profile != _PROFILE
        or any(type(item) is not str for item in syntax.profile)
        or not _stable_source_id(syntax.source_id)
        or type(syntax.fields) is not tuple
        or len(syntax.fields) != 3
        or any(type(field) is not SegmentedReduceField for field in syntax.fields)
        or any(
            type(field.name) is not str or type(field.type) is not str or type(field.line) is not int
            for field in syntax.fields
        )
        or tuple((field.name, field.type, field.line) for field in syntax.fields) != expected_fields
        or type(syntax.entries) is not tuple
        or len(syntax.entries) != 1
        or type(syntax.entries[0]) is not SegmentedReduceEntry
    ):
        raise SegmentedReduceLoweringError("unsupported SegmentedReduce-v1 syntax contract")
    syntax_entry = syntax.entries[0]
    if (
        type(syntax_entry.name) is not str
        or type(syntax_entry.line) is not int
        or (syntax_entry.name, syntax_entry.line) != ("fmm_segmented_sum_v1", 5)
        or type(syntax_entry.parameters) is not tuple
        or len(syntax_entry.parameters) != 2
        or any(type(parameter) is not SegmentedReduceParameter for parameter in syntax_entry.parameters)
        or any(
            type(parameter.name) is not str or type(parameter.type) is not str
            for parameter in syntax_entry.parameters
        )
        or tuple((parameter.name, parameter.type) for parameter in syntax_entry.parameters)
        != (("value_count", "u32"), ("segment_count", "u32"))
        or type(syntax_entry.statement) is not SegmentedReduceStatement
        or type(syntax_entry.statement.line) is not int
        or type(syntax_entry.statement.words) is not tuple
        or any(
            type(word) is not tuple or len(word) != 2 or any(type(item) is not str for item in word)
            for word in syntax_entry.statement.words
        )
        or syntax_entry.statement.line != 6
        or syntax_entry.statement.words
        != (
            ("input", "contributions"),
            ("offsets", "segment_offsets"),
            ("output", "segment_sums"),
            ("value_count", "value_count"),
            ("segment_count", "segment_count"),
            ("type", "f64"),
            ("operator", "add"),
            ("identity", "0.0"),
            ("layout", "csr_offsets"),
            ("scope", "dispatch"),
            ("order", "source"),
            ("empty", "identity"),
        )
    ):
        raise SegmentedReduceLoweringError("unsupported SegmentedReduce-v1 entry contract")

    source_id = syntax.source_id
    resources = (
        ResourceDeclV1("r0", "contributions", ScalarType.F64, 1, _source_origin(source_id, 1)),
        ResourceDeclV1("r1", "segment_offsets", ScalarType.U32, 1, _source_origin(source_id, 2)),
        ResourceDeclV1("r2", "segment_sums", ScalarType.F64, 1, _source_origin(source_id, 3)),
    )
    scope = ScopeDeclV1("q0", None, _source_origin(source_id, 1))
    parameters = (
        CountParameterV1("s0", "value_count", ScalarType.U32, "q0", _source_origin(source_id, 5)),
        CountParameterV1("s1", "segment_count", ScalarType.U32, "q0", _source_origin(source_id, 5)),
    )
    effects = (
        EffectV1("r0", AccessMode.READ),
        EffectV1("r1", AccessMode.READ),
        EffectV1("r2", AccessMode.WRITE),
    )
    resource_order = ("r0", "r1", "r2")
    statement_origin = _source_origin(source_id, 6)
    region = SegmentedReduceRegion(
        "n0",
        statement_origin,
        "q0",
        "r0",
        "r1",
        "r2",
        CountRefV1("n1", ScalarType.U32, "s0", statement_origin),
        CountRefV1("n2", ScalarType.U32, "s1", statement_origin),
        ScalarType.F64,
        Operator.ADD,
        "0.0",
        Layout.CSR_OFFSETS,
        Scope.DISPATCH,
        Order.SOURCE,
        EmptyPolicy.IDENTITY,
        effects,
        resource_order,
    )
    entry = EntryV1(
        "e0",
        "fmm_segmented_sum_v1",
        Stage.COMPUTE,
        "q0",
        parameters,
        (region,),
        effects,
        resource_order,
        ComputeProtocolV1(None, DispatchPolicy.FIXED_ONE_WORKGROUP, (1, 1, 1), (64, 1, 1), (0, 0, 0)),
        _source_origin(source_id, 5),
    )
    return SegmentedReduceModuleV1(
        _PROFILE,
        source_id,
        _source_origin(source_id, 1),
        (scope,),
        resources,
        (entry,),
    )


def _expected_segmented_reduce_contract(source_id: str) -> SegmentedReduceModuleV1:
    """Independently recompute the one admissible candidate graph."""
    origins = tuple(_source_origin(source_id, line) for line in (1, 2, 3, 5, 6))
    resource_origins = origins[:3]
    entry_origin, statement_origin = origins[3:]
    resources = (
        ResourceDeclV1("r0", "contributions", ScalarType.F64, 1, resource_origins[0]),
        ResourceDeclV1("r1", "segment_offsets", ScalarType.U32, 1, resource_origins[1]),
        ResourceDeclV1("r2", "segment_sums", ScalarType.F64, 1, resource_origins[2]),
    )
    effects = (
        EffectV1("r0", AccessMode.READ),
        EffectV1("r1", AccessMode.READ),
        EffectV1("r2", AccessMode.WRITE),
    )
    resource_order = ("r0", "r1", "r2")
    parameters = (
        CountParameterV1("s0", "value_count", ScalarType.U32, "q0", entry_origin),
        CountParameterV1("s1", "segment_count", ScalarType.U32, "q0", entry_origin),
    )
    region = SegmentedReduceRegion(
        "n0", statement_origin, "q0", "r0", "r1", "r2",
        CountRefV1("n1", ScalarType.U32, "s0", statement_origin),
        CountRefV1("n2", ScalarType.U32, "s1", statement_origin),
        ScalarType.F64, Operator.ADD, "0.0", Layout.CSR_OFFSETS, Scope.DISPATCH,
        Order.SOURCE, EmptyPolicy.IDENTITY, effects, resource_order,
    )
    entry = EntryV1(
        "e0", "fmm_segmented_sum_v1", Stage.COMPUTE, "q0", parameters, (region,),
        effects, resource_order,
        ComputeProtocolV1(
            None, DispatchPolicy.FIXED_ONE_WORKGROUP, (1, 1, 1), (64, 1, 1), (0, 0, 0)
        ),
        entry_origin,
    )
    return SegmentedReduceModuleV1(
        _PROFILE, source_id, resource_origins[0],
        (ScopeDeclV1("q0", None, resource_origins[0]),), resources, (entry,),
    )


def _validate_segmented_reduce_contract(module: object) -> None:
    """Fail closed unless *module* is the exact private ADR-0017 graph."""
    message = "invalid SegmentedReduce-v1 candidate IR"
    try:
        if type(module) is not SegmentedReduceModuleV1:
            raise SegmentedReduceLoweringError(message)
        if not _stable_source_id(module.source_id):
            raise SegmentedReduceLoweringError(message)
        if type(module.profile) is not tuple or module.profile != _PROFILE:
            raise SegmentedReduceLoweringError(message)
        if any(type(item) is not str for item in module.profile):
            raise SegmentedReduceLoweringError(message)
        if any(type(value) is not tuple for value in (
            module.profile, module.scopes, module.resources, module.entries,
        )):
            raise SegmentedReduceLoweringError(message)
        if len(module.scopes) != 1 or len(module.resources) != 3 or len(module.entries) != 1:
            raise SegmentedReduceLoweringError(message)
        scope = module.scopes[0]
        r0, r1, r2 = module.resources
        entry = module.entries[0]
        if type(scope) is not ScopeDeclV1 or any(type(item) is not ResourceDeclV1 for item in (r0, r1, r2)):
            raise SegmentedReduceLoweringError(message)
        if type(entry) is not EntryV1:
            raise SegmentedReduceLoweringError(message)
        if any(type(value) is not tuple for value in (
            entry.parameters, entry.body, entry.effects, entry.resource_order,
        )):
            raise SegmentedReduceLoweringError(message)
        if len(entry.parameters) != 2 or len(entry.body) != 1:
            raise SegmentedReduceLoweringError(message)
        s0, s1 = entry.parameters
        region = entry.body[0]
        if any(type(item) is not CountParameterV1 for item in (s0, s1)):
            raise SegmentedReduceLoweringError(message)
        if type(region) is not SegmentedReduceRegion or type(entry.protocol) is not ComputeProtocolV1:
            raise SegmentedReduceLoweringError(message)
        if any(type(value) is not tuple for value in (
            region.effects, region.resource_order, entry.protocol.workgroups,
            entry.protocol.local_size, entry.protocol.active_invocation,
        )):
            raise SegmentedReduceLoweringError(message)
        if any(type(item) is not EffectV1 for item in (*region.effects, *entry.effects)):
            raise SegmentedReduceLoweringError(message)
        if type(region.value_count) is not CountRefV1 or type(region.segment_count) is not CountRefV1:
            raise SegmentedReduceLoweringError(message)
        string_values = (
            module.source_id, scope.id, *(value for item in module.resources for value in (item.id, item.name)),
            entry.id, entry.name, entry.scope_id,
            *(value for item in entry.parameters for value in (item.id, item.name, item.scope_id)),
            region.id, region.scope_id, region.input_resource, region.offsets_resource,
            region.output_resource, region.identity, region.value_count.id,
            region.value_count.symbol_id, region.segment_count.id, region.segment_count.symbol_id,
            *region.resource_order, *entry.resource_order,
            *(item.resource_id for item in region.effects),
            *(item.resource_id for item in entry.effects),
        )
        if any(type(value) is not str for value in string_values):
            raise SegmentedReduceLoweringError(message)
        if any(type(item.rank) is not int for item in module.resources):
            raise SegmentedReduceLoweringError(message)
        origins = (
            module.origin, scope.origin, *(item.origin for item in module.resources), entry.origin,
            *(item.origin for item in entry.parameters), region.origin,
            region.value_count.origin, region.segment_count.origin,
        )
        if any(type(origin) is not Origin for origin in origins):
            raise SegmentedReduceLoweringError(message)
        if any(
            type(origin.kind) is not str or type(origin.source_id) is not str
            or type(origin.line) is not int or origin.column is not None
            for origin in origins
        ):
            raise SegmentedReduceLoweringError(message)
        enum_values = (
            *(item.element_type for item in module.resources), *(item.type for item in entry.parameters),
            region.value_count.type, region.segment_count.type, entry.stage, region.value_type,
            region.operator, region.layout, region.scope, region.order, region.empty,
            *(item.mode for item in region.effects), *(item.mode for item in entry.effects),
            entry.protocol.policy,
        )
        enum_types = (
            ScalarType, ScalarType, ScalarType, ScalarType, ScalarType, ScalarType, ScalarType,
            Stage, ScalarType, Operator, Layout, Scope, Order, EmptyPolicy,
            AccessMode, AccessMode, AccessMode, AccessMode, AccessMode, AccessMode, DispatchPolicy,
        )
        if len(enum_values) != len(enum_types) or any(
                type(value) is not expected_type for value, expected_type in zip(enum_values, enum_types)):
            raise SegmentedReduceLoweringError(message)
        integer_tuples = (
            entry.protocol.workgroups, entry.protocol.local_size, entry.protocol.active_invocation,
        )
        if any(len(value) != 3 or any(type(item) is not int for item in value) for value in integer_tuples):
            raise SegmentedReduceLoweringError(message)
        expected = _expected_segmented_reduce_contract(module.source_id)
        if module != expected:
            raise SegmentedReduceLoweringError(message)
    except SegmentedReduceLoweringError:
        raise
    except Exception as exc:
        raise SegmentedReduceLoweringError(message) from exc


def _origin_json(origin: Origin) -> dict[str, object]:
    return {
        "kind": origin.kind,
        "source_id": origin.source_id,
        "line": origin.line,
        "column": origin.column,
    }


def _effect_json(effect: EffectV1) -> dict[str, str]:
    return {"resource_id": effect.resource_id, "mode": effect.mode.value}


def _count_ref_json(reference: CountRefV1) -> dict[str, object]:
    return {
        "id": reference.id,
        "type": reference.type.value,
        "symbol_id": reference.symbol_id,
        "origin": _origin_json(reference.origin),
    }


def dump_segmented_reduce_module_v1(module: SegmentedReduceModuleV1) -> str:
    """Return deterministic canonical JSON for the exact candidate IR graph."""
    _validate_segmented_reduce_contract(module)
    entry = module.entries[0]
    region = entry.body[0]
    document = {
        "schema": "relativity.segmented-reduce-candidate-ir/v1",
        "profile": list(module.profile),
        "source_id": module.source_id,
        "origin": _origin_json(module.origin),
        "scopes": [
            {"id": scope.id, "parent": scope.parent, "origin": _origin_json(scope.origin)}
            for scope in module.scopes
        ],
        "resources": [
            {
                "id": resource.id,
                "name": resource.name,
                "element_type": resource.element_type.value,
                "rank": resource.rank,
                "origin": _origin_json(resource.origin),
            }
            for resource in module.resources
        ],
        "entries": [
            {
                "id": entry.id,
                "name": entry.name,
                "stage": entry.stage.value,
                "scope_id": entry.scope_id,
                "parameters": [
                    {
                        "id": parameter.id,
                        "name": parameter.name,
                        "type": parameter.type.value,
                        "scope_id": parameter.scope_id,
                        "origin": _origin_json(parameter.origin),
                    }
                    for parameter in entry.parameters
                ],
                "body": [
                    {
                        "kind": "segmented_reduce",
                        "id": region.id,
                        "origin": _origin_json(region.origin),
                        "scope_id": region.scope_id,
                        "input_resource": region.input_resource,
                        "offsets_resource": region.offsets_resource,
                        "output_resource": region.output_resource,
                        "value_count": _count_ref_json(region.value_count),
                        "segment_count": _count_ref_json(region.segment_count),
                        "value_type": region.value_type.value,
                        "operator": region.operator.value,
                        "identity": region.identity,
                        "layout": region.layout.value,
                        "scope": region.scope.value,
                        "order": region.order.value,
                        "empty": region.empty.value,
                        "effects": [_effect_json(effect) for effect in region.effects],
                        "resource_order": list(region.resource_order),
                    }
                ],
                "effects": [_effect_json(effect) for effect in entry.effects],
                "resource_order": list(entry.resource_order),
                "protocol": {
                    "dispatch_symbol": entry.protocol.dispatch_symbol,
                    "policy": entry.protocol.policy.value,
                    "workgroups": list(entry.protocol.workgroups),
                    "local_size": list(entry.protocol.local_size),
                    "active_invocation": list(entry.protocol.active_invocation),
                },
                "origin": _origin_json(entry.origin),
            }
        ],
    }
    return json.dumps(
        document,
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
        separators=(",", ": "),
    ) + "\n"
