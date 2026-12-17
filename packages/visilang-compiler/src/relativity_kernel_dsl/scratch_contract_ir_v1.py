"""Private immutable candidate IR for ADR-0018 Scratch Contract Slices 2-3.

This module is deliberately profile-local and does not import shared TypedIR,
backend, oracle, or runtime code.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re

from .scratch_contract_frontend_v1 import (
    ScratchDeclarationV1 as SyntaxScratchDeclarationV1,
    ScratchEntryV1 as SyntaxEntryV1,
    ScratchFieldV1,
    ScratchOriginV1,
    ScratchParameterV1,
    ScratchSyntaxV1,
    SerialHistogramStatementV1,
    SerialInvocationZeroProtocolV1,
)


_PROFILE = ("poc0", "scratch_workgroup_u32x256_serial_v1")
_STATEMENT_WORDS = (
    ("scratch", "bins"), ("hist", "hist"), ("morton", "morton"),
    ("one", "one"), ("n", "n"), ("shift", "shift"),
    ("local_size", "64"), ("workgroups", "1"), ("invocation", "0"),
)


class ScalarType(str, Enum):
    U32 = "u32"


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"


class ScratchAccessMode(str, Enum):
    READ = "read"
    WRITE = "write"
    READWRITE = "readwrite"


class ScratchInitialization(str, Enum):
    UNDEFINED_THEN_EXPLICIT = "undefined_then_explicit"


class ScratchAddressSpace(str, Enum):
    WORKGROUP = "workgroup"


class ScratchLifetime(str, Enum):
    WORKGROUP_EXECUTION = "workgroup_execution"


class HistogramIndexProof(str, Enum):
    MASKED_U8_UNSIGNED = "masked_u8_unsigned"


class Stage(str, Enum):
    COMPUTE = "compute"


@dataclass(frozen=True, slots=True)
class OriginV1:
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
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ResourceDeclV1:
    id: str
    name: str
    element_type: ScalarType
    rank: int
    binding: int
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ScratchDeclV1:
    id: str
    name: str
    element_type: ScalarType
    rank: int
    extent: int
    byte_length: int
    element_alignment: int
    scope_id: str
    address_space: ScratchAddressSpace
    lifetime: ScratchLifetime
    access: ScratchAccessMode
    initialization: ScratchInitialization
    binding: None
    allocation_id: None
    origin: OriginV1
    source_origin: OriginV1


@dataclass(frozen=True, slots=True)
class ParameterV1:
    id: str
    name: str
    type: ScalarType
    scope_id: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ExternalEffectV1:
    resource_id: str
    mode: AccessMode


@dataclass(frozen=True, slots=True)
class ScratchEffectV1:
    scratch_id: str
    mode: ScratchAccessMode


@dataclass(frozen=True, slots=True)
class ScratchInitializeElementV1:
    id: str
    scope_id: str
    scratch_id: str
    invocation: tuple[int, int, int]
    index: int
    value: int
    conditional: bool
    definite: bool
    reads_scratch: bool
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class SourceOrderHistogramLoopV1:
    id: str
    scope_id: str
    invocation: tuple[int, int, int]
    morton_resource: str
    scratch_id: str
    n_symbol: str
    shift_symbol: str
    index_proof: HistogramIndexProof
    index_signed: bool
    index_lower: int
    index_upper: int
    requires_complete_initialization: bool
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class CopyAllScratchBinsV1:
    id: str
    scope_id: str
    invocation: tuple[int, int, int]
    scratch_id: str
    hist_resource: str
    extent: int
    requires_complete_initialization: bool
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class SerialProtocolV1:
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    active_invocation: tuple[int, int, int]
    uses_barrier: bool
    uses_atomic: bool
    uses_subgroup: bool


@dataclass(frozen=True, slots=True)
class SerialHistogramRegionV1:
    id: str
    scope_id: str
    hist_resource: str
    morton_resource: str
    scratch_id: str
    one_symbol: str
    n_symbol: str
    shift_symbol: str
    operations: tuple[ScratchInitializeElementV1 | SourceOrderHistogramLoopV1 | CopyAllScratchBinsV1, ...]
    initialization_independent_of_n: bool
    external_effects: tuple[ExternalEffectV1, ...]
    external_order: tuple[str, ...]
    scratch_effects: tuple[ScratchEffectV1, ...]
    scratch_order: tuple[str, ...]
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class EntryV1:
    id: str
    name: str
    stage: Stage
    scope_id: str
    parameters: tuple[ParameterV1, ...]
    body: tuple[SerialHistogramRegionV1, ...]
    external_effects: tuple[ExternalEffectV1, ...]
    binding_order: tuple[str, ...]
    scratch_effects: tuple[ScratchEffectV1, ...]
    scratch_order: tuple[str, ...]
    protocol: SerialProtocolV1
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class ScratchModuleV1:
    profile: tuple[str, str]
    source_id: str
    origin: OriginV1
    scopes: tuple[ScopeDeclV1, ...]
    resources: tuple[ResourceDeclV1, ...]
    scratch: tuple[ScratchDeclV1, ...]
    entries: tuple[EntryV1, ...]


class ScratchLoweringErrorV1(ValueError):
    pass


def _origin(kind: str, source_id: str, line: int) -> OriginV1:
    return OriginV1(kind, source_id, line, None)


def _stable_source_id(value: object) -> bool:
    return (
        type(value) is str and bool(value) and "\x00" not in value
        and not value.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", value) is None
        and ".." not in value.replace("\\", "/").split("/")
    )


def _validate_syntax(syntax: object) -> ScratchSyntaxV1:
    message = "unsupported Scratch-v1 syntax contract"
    try:
        if type(syntax) is not ScratchSyntaxV1:
            raise ScratchLoweringErrorV1(message)
        if (
            type(syntax.profile) is not tuple or syntax.profile != _PROFILE
            or any(type(value) is not str for value in syntax.profile)
            or not _stable_source_id(syntax.source_id)
            or type(syntax.fields) is not tuple or len(syntax.fields) != 2
            or any(type(field) is not ScratchFieldV1 for field in syntax.fields)
            or type(syntax.entries) is not tuple or len(syntax.entries) != 1
            or type(syntax.entries[0]) is not SyntaxEntryV1
            or type(syntax.origin) is not ScratchOriginV1
        ):
            raise ScratchLoweringErrorV1(message)
        source_id = syntax.source_id
        expected_fields = (
            ("hist", "u32[]", 0, ("source", source_id, 1, None)),
            ("morton", "u32[]", 1, ("source", source_id, 2, None)),
        )
        if tuple((field.name, field.type, field.binding, field.origin.as_tuple())
                 for field in syntax.fields) != expected_fields:
            raise ScratchLoweringErrorV1(message)
        if any(
            type(field.name) is not str or type(field.type) is not str
            or type(field.binding) is not int or type(field.origin) is not ScratchOriginV1
            for field in syntax.fields
        ):
            raise ScratchLoweringErrorV1(message)
        entry = syntax.entries[0]
        if (
            type(entry.name) is not str or entry.name != "radix_histogram_scratch_v1"
            or type(entry.stage) is not str or entry.stage != "compute"
            or type(entry.origin) is not ScratchOriginV1
            or entry.origin.as_tuple() != ("source", source_id, 4, None)
            or type(entry.parameters) is not tuple or len(entry.parameters) != 3
            or any(type(parameter) is not ScratchParameterV1 for parameter in entry.parameters)
            or tuple((parameter.name, parameter.type, parameter.origin.as_tuple())
                     for parameter in entry.parameters) != (
                         ("one", "u32", ("source", source_id, 4, None)),
                         ("n", "u32", ("source", source_id, 4, None)),
                         ("shift", "u32", ("source", source_id, 4, None)),
                     )
            or type(entry.scratch) is not SyntaxScratchDeclarationV1
            or (entry.scratch.name, entry.scratch.element_type, entry.scratch.rank,
                entry.scratch.extent, entry.scratch.origin.as_tuple()) != (
                    "bins", "u32", 1, 256, ("source", source_id, 5, None)
                )
            or type(entry.statement) is not SerialHistogramStatementV1
            or type(entry.statement.words) is not tuple
            or entry.statement.words != _STATEMENT_WORDS
            or entry.statement.origin.as_tuple() != ("source", source_id, 6, None)
            or type(entry.protocol) is not SerialInvocationZeroProtocolV1
            or (entry.protocol.local_size, entry.protocol.workgroups,
                entry.protocol.active_invocation, entry.protocol.origin.as_tuple()) != (
                    (64, 1, 1), (1, 1, 1), (0, 0, 0),
                    ("source", source_id, 6, None),
                )
        ):
            raise ScratchLoweringErrorV1(message)
        tuple_values = (
            entry.parameters, entry.statement.words, entry.protocol.local_size,
            entry.protocol.workgroups, entry.protocol.active_invocation,
        )
        if any(type(value) is not tuple for value in tuple_values):
            raise ScratchLoweringErrorV1(message)
        origins = (
            syntax.origin, *(field.origin for field in syntax.fields), entry.origin,
            *(parameter.origin for parameter in entry.parameters), entry.scratch.origin,
            entry.statement.origin, entry.protocol.origin,
        )
        if any(
            type(origin) is not ScratchOriginV1 or type(origin.kind) is not str
            or type(origin.source_id) is not str or type(origin.line) is not int
            or origin.column is not None
            for origin in origins
        ):
            raise ScratchLoweringErrorV1(message)
        if syntax.origin.as_tuple() != ("source", source_id, 1, None):
            raise ScratchLoweringErrorV1(message)
    except ScratchLoweringErrorV1:
        raise
    except Exception as exc:
        raise ScratchLoweringErrorV1(message) from exc
    return syntax


def _expected_module(source_id: str) -> ScratchModuleV1:
    module_origin = _origin("source", source_id, 1)
    entry_origin = _origin("source", source_id, 4)
    scratch_source_origin = _origin("source", source_id, 5)
    statement_origin = _origin("source", source_id, 6)
    resources = (
        ResourceDeclV1("r0", "hist", ScalarType.U32, 1, 0, module_origin),
        ResourceDeclV1("r1", "morton", ScalarType.U32, 1, 1, _origin("source", source_id, 2)),
    )
    scratch = ScratchDeclV1(
        "t0", "bins", ScalarType.U32, 1, 256, 1024, 4, "q0",
        ScratchAddressSpace.WORKGROUP, ScratchLifetime.WORKGROUP_EXECUTION,
        ScratchAccessMode.READWRITE, ScratchInitialization.UNDEFINED_THEN_EXPLICIT,
        None, None, _origin("synthetic", source_id, 5), scratch_source_origin,
    )
    parameters = (
        ParameterV1("s0", "one", ScalarType.U32, "q0", entry_origin),
        ParameterV1("s1", "n", ScalarType.U32, "q0", entry_origin),
        ParameterV1("s2", "shift", ScalarType.U32, "q0", entry_origin),
    )
    external_effects = (
        ExternalEffectV1("r0", AccessMode.WRITE),
        ExternalEffectV1("r1", AccessMode.READ),
    )
    scratch_effects = (
        ScratchEffectV1("t0", ScratchAccessMode.WRITE),
        ScratchEffectV1("t0", ScratchAccessMode.READ),
    )
    operation_origin = _origin("synthetic", source_id, 6)
    operations = tuple(
        ScratchInitializeElementV1(
            f"n{index + 1}", "q0", "t0", (0, 0, 0), index, 0,
            False, True, False, operation_origin,
        )
        for index in range(256)
    ) + (
        SourceOrderHistogramLoopV1(
            "n257", "q0", (0, 0, 0), "r1", "t0", "s1", "s2",
            HistogramIndexProof.MASKED_U8_UNSIGNED, False, 0, 255, True,
            operation_origin,
        ),
        CopyAllScratchBinsV1(
            "n258", "q0", (0, 0, 0), "t0", "r0", 256, True,
            operation_origin,
        ),
    )
    region = SerialHistogramRegionV1(
        "n0", "q0", "r0", "r1", "t0", "s0", "s1", "s2",
        operations, True,
        external_effects, ("r0", "r1"), scratch_effects, ("t0", "t0"),
        statement_origin,
    )
    entry = EntryV1(
        "e0", "radix_histogram_scratch_v1", Stage.COMPUTE, "q0", parameters,
        (region,), external_effects, ("r0", "r1"), scratch_effects,
        ("t0", "t0"),
        SerialProtocolV1((64, 1, 1), (1, 1, 1), (0, 0, 0), False, False, False),
        entry_origin,
    )
    return ScratchModuleV1(
        _PROFILE, source_id, module_origin,
        (ScopeDeclV1("q0", None, entry_origin),), resources, (scratch,), (entry,),
    )


def lower_scratch_module_v1(syntax: ScratchSyntaxV1) -> ScratchModuleV1:
    """Lower only the exact parser-produced Scratch-v1 syntax graph."""
    checked = _validate_syntax(syntax)
    return _expected_module(checked.source_id)


def _validate_scratch_module_v1(module: object) -> None:
    """Independently fail closed unless *module* is the exact private graph."""
    message = "invalid Scratch-v1 candidate IR"
    try:
        if type(module) is not ScratchModuleV1 or not _stable_source_id(module.source_id):
            raise ScratchLoweringErrorV1(message)
        if type(module.profile) is not tuple or module.profile != _PROFILE:
            raise ScratchLoweringErrorV1(message)
        tuple_values = (module.profile, module.scopes, module.resources, module.scratch, module.entries)
        if any(type(value) is not tuple for value in tuple_values):
            raise ScratchLoweringErrorV1(message)
        if (len(module.scopes), len(module.resources), len(module.scratch), len(module.entries)) != (1, 2, 1, 1):
            raise ScratchLoweringErrorV1(message)
        scope, = module.scopes
        r0, r1 = module.resources
        scratch, = module.scratch
        entry, = module.entries
        if (
            type(scope) is not ScopeDeclV1
            or any(type(resource) is not ResourceDeclV1 for resource in (r0, r1))
            or type(scratch) is not ScratchDeclV1 or type(entry) is not EntryV1
        ):
            raise ScratchLoweringErrorV1(message)
        nested_tuples = (
            entry.parameters, entry.body, entry.external_effects, entry.binding_order,
            entry.scratch_effects, entry.scratch_order, entry.protocol.local_size,
            entry.protocol.workgroups, entry.protocol.active_invocation,
        )
        if any(type(value) is not tuple for value in nested_tuples):
            raise ScratchLoweringErrorV1(message)
        if len(entry.parameters) != 3 or len(entry.body) != 1:
            raise ScratchLoweringErrorV1(message)
        region, = entry.body
        if type(region) is not SerialHistogramRegionV1 or type(entry.protocol) is not SerialProtocolV1:
            raise ScratchLoweringErrorV1(message)
        if any(type(value) is not tuple for value in (
            region.operations, region.external_effects, region.external_order,
            region.scratch_effects, region.scratch_order,
        )):
            raise ScratchLoweringErrorV1(message)
        if len(region.operations) != 258:
            raise ScratchLoweringErrorV1(message)
        initializers = region.operations[:256]
        histogram = region.operations[256]
        copy = region.operations[257]
        if (
            any(type(operation) is not ScratchInitializeElementV1 for operation in initializers)
            or type(histogram) is not SourceOrderHistogramLoopV1
            or type(copy) is not CopyAllScratchBinsV1
        ):
            raise ScratchLoweringErrorV1(message)
        if any(
            type(operation.invocation) is not tuple
            or operation.invocation != (0, 0, 0)
            or any(type(value) is not int for value in operation.invocation)
            or type(operation.index) is not int or operation.index != index
            or type(operation.value) is not int or operation.value != 0
            or type(operation.conditional) is not bool or operation.conditional
            or type(operation.definite) is not bool or not operation.definite
            or type(operation.reads_scratch) is not bool or operation.reads_scratch
            or (operation.id, operation.scope_id, operation.scratch_id)
               != (f"n{index + 1}", "q0", "t0")
            for index, operation in enumerate(initializers)
        ):
            raise ScratchLoweringErrorV1(message)
        if (
            type(histogram.invocation) is not tuple or histogram.invocation != (0, 0, 0)
            or any(type(value) is not int for value in histogram.invocation)
            or (histogram.id, histogram.scope_id, histogram.morton_resource,
                histogram.scratch_id, histogram.n_symbol, histogram.shift_symbol)
               != ("n257", "q0", "r1", "t0", "s1", "s2")
            or type(histogram.index_proof) is not HistogramIndexProof
            or histogram.index_proof is not HistogramIndexProof.MASKED_U8_UNSIGNED
            or type(histogram.index_signed) is not bool or histogram.index_signed
            or type(histogram.index_lower) is not int or histogram.index_lower != 0
            or type(histogram.index_upper) is not int or histogram.index_upper != 255
            or type(histogram.requires_complete_initialization) is not bool
            or not histogram.requires_complete_initialization
            or type(copy.invocation) is not tuple or copy.invocation != (0, 0, 0)
            or any(type(value) is not int for value in copy.invocation)
            or (copy.id, copy.scope_id, copy.scratch_id, copy.hist_resource)
               != ("n258", "q0", "t0", "r0")
            or type(copy.extent) is not int or copy.extent != 256
            or type(copy.requires_complete_initialization) is not bool
            or not copy.requires_complete_initialization
            or type(region.initialization_independent_of_n) is not bool
            or not region.initialization_independent_of_n
        ):
            raise ScratchLoweringErrorV1(message)
        if any(type(value) is not ParameterV1 for value in entry.parameters):
            raise ScratchLoweringErrorV1(message)
        if any(type(value) is not ExternalEffectV1 for value in (*entry.external_effects, *region.external_effects)):
            raise ScratchLoweringErrorV1(message)
        if any(type(value) is not ScratchEffectV1 for value in (*entry.scratch_effects, *region.scratch_effects)):
            raise ScratchLoweringErrorV1(message)
        origins = (
            module.origin, scope.origin, r0.origin, r1.origin, scratch.origin,
            scratch.source_origin, entry.origin, *(value.origin for value in entry.parameters),
            region.origin, *(operation.origin for operation in region.operations),
        )
        if any(
            type(origin) is not OriginV1 or type(origin.kind) is not str
            or type(origin.source_id) is not str or type(origin.line) is not int
            or origin.column is not None
            for origin in origins
        ):
            raise ScratchLoweringErrorV1(message)
        if any(type(value) is not str for value in (
            module.source_id, scope.id, r0.id, r0.name, r1.id, r1.name,
            scratch.id, scratch.name, scratch.scope_id, entry.id, entry.name,
            entry.scope_id, *(item for value in entry.parameters for item in (value.id, value.name, value.scope_id)),
            region.id, region.scope_id, region.hist_resource, region.morton_resource,
            region.scratch_id, region.one_symbol, region.n_symbol, region.shift_symbol,
            *entry.binding_order, *entry.scratch_order, *region.external_order,
            *region.scratch_order,
        )):
            raise ScratchLoweringErrorV1(message)
        enum_values_and_types = (
            (r0.element_type, ScalarType), (r1.element_type, ScalarType),
            (scratch.element_type, ScalarType), (scratch.access, ScratchAccessMode),
            (scratch.initialization, ScratchInitialization),
            (scratch.address_space, ScratchAddressSpace), (scratch.lifetime, ScratchLifetime),
            (entry.stage, Stage),
            *((parameter.type, ScalarType) for parameter in entry.parameters),
            *((effect.mode, AccessMode) for effect in (*entry.external_effects, *region.external_effects)),
            *((effect.mode, ScratchAccessMode) for effect in (*entry.scratch_effects, *region.scratch_effects)),
        )
        if any(type(value) is not expected for value, expected in enum_values_and_types):
            raise ScratchLoweringErrorV1(message)
        integer_values = (
            r0.rank, r0.binding, r1.rank, r1.binding, scratch.rank, scratch.extent,
            scratch.byte_length, scratch.element_alignment,
            *entry.protocol.local_size, *entry.protocol.workgroups,
            *entry.protocol.active_invocation,
        )
        if any(type(value) is not int for value in integer_values):
            raise ScratchLoweringErrorV1(message)
        if (
            type(entry.protocol.uses_barrier) is not bool
            or type(entry.protocol.uses_atomic) is not bool
            or type(entry.protocol.uses_subgroup) is not bool
        ):
            raise ScratchLoweringErrorV1(message)
        if module != _expected_module(module.source_id):
            raise ScratchLoweringErrorV1(message)
    except ScratchLoweringErrorV1:
        raise
    except Exception as exc:
        raise ScratchLoweringErrorV1(message) from exc


def validate_scratch_module_v1(module: object) -> None:
    """Public validation seam for the private Scratch-v1 candidate graph."""
    _validate_scratch_module_v1(module)


def _origin_json(origin: OriginV1) -> dict[str, object]:
    return {"kind": origin.kind, "source_id": origin.source_id, "line": origin.line, "column": origin.column}


def _external_effect_json(effect: ExternalEffectV1) -> dict[str, str]:
    return {"resource_id": effect.resource_id, "mode": effect.mode.value}


def _scratch_effect_json(effect: ScratchEffectV1) -> dict[str, str]:
    return {"scratch_id": effect.scratch_id, "mode": effect.mode.value}


def _operation_json(operation: object) -> dict[str, object]:
    if type(operation) is ScratchInitializeElementV1:
        return {
            "kind": "scratch_initialize_element", "id": operation.id,
            "scope_id": operation.scope_id, "scratch_id": operation.scratch_id,
            "invocation": list(operation.invocation), "index": operation.index,
            "value": operation.value, "conditional": operation.conditional,
            "definite": operation.definite, "reads_scratch": operation.reads_scratch,
            "origin": _origin_json(operation.origin),
        }
    if type(operation) is SourceOrderHistogramLoopV1:
        return {
            "kind": "source_order_histogram_loop", "id": operation.id,
            "scope_id": operation.scope_id, "invocation": list(operation.invocation),
            "morton_resource": operation.morton_resource, "scratch_id": operation.scratch_id,
            "n_symbol": operation.n_symbol, "shift_symbol": operation.shift_symbol,
            "index_proof": operation.index_proof.value, "index_signed": operation.index_signed,
            "index_lower": operation.index_lower, "index_upper": operation.index_upper,
            "requires_complete_initialization": operation.requires_complete_initialization,
            "origin": _origin_json(operation.origin),
        }
    if type(operation) is CopyAllScratchBinsV1:
        return {
            "kind": "copy_all_scratch_bins", "id": operation.id,
            "scope_id": operation.scope_id, "invocation": list(operation.invocation),
            "scratch_id": operation.scratch_id, "hist_resource": operation.hist_resource,
            "extent": operation.extent,
            "requires_complete_initialization": operation.requires_complete_initialization,
            "origin": _origin_json(operation.origin),
        }
    raise ScratchLoweringErrorV1("invalid Scratch-v1 candidate IR")


def dump_scratch_module_v1(module: ScratchModuleV1) -> str:
    """Return deterministic canonical JSON for the exact private candidate IR."""
    _validate_scratch_module_v1(module)
    entry = module.entries[0]
    region = entry.body[0]
    document = {
        "schema": "relativity.scratch-candidate-ir/v1",
        "profile": list(module.profile),
        "source_id": module.source_id,
        "origin": _origin_json(module.origin),
        "scopes": [
            {"id": scope.id, "parent": scope.parent, "origin": _origin_json(scope.origin)}
            for scope in module.scopes
        ],
        "resources": [
            {"id": resource.id, "name": resource.name,
             "element_type": resource.element_type.value, "rank": resource.rank,
             "binding": resource.binding, "origin": _origin_json(resource.origin)}
            for resource in module.resources
        ],
        "scratch": [
            {"id": value.id, "name": value.name, "element_type": value.element_type.value,
             "rank": value.rank, "extent": value.extent, "byte_length": value.byte_length,
             "element_alignment": value.element_alignment, "scope_id": value.scope_id,
             "address_space": value.address_space.value, "lifetime": value.lifetime.value,
             "access": value.access.value, "initialization": value.initialization.value,
             "binding": value.binding, "allocation_id": value.allocation_id,
             "origin": _origin_json(value.origin),
             "source_origin": _origin_json(value.source_origin)}
            for value in module.scratch
        ],
        "entries": [{
            "id": entry.id, "name": entry.name, "stage": entry.stage.value,
            "scope_id": entry.scope_id,
            "parameters": [
                {"id": parameter.id, "name": parameter.name, "type": parameter.type.value,
                 "scope_id": parameter.scope_id, "origin": _origin_json(parameter.origin)}
                for parameter in entry.parameters
            ],
            "body": [{
                "kind": "serial_histogram", "id": region.id, "scope_id": region.scope_id,
                "hist_resource": region.hist_resource, "morton_resource": region.morton_resource,
                "scratch_id": region.scratch_id, "one_symbol": region.one_symbol,
                "n_symbol": region.n_symbol, "shift_symbol": region.shift_symbol,
                "operations": [_operation_json(value) for value in region.operations],
                "initialization_independent_of_n": region.initialization_independent_of_n,
                "external_effects": [_external_effect_json(value) for value in region.external_effects],
                "external_order": list(region.external_order),
                "scratch_effects": [_scratch_effect_json(value) for value in region.scratch_effects],
                "scratch_order": list(region.scratch_order), "origin": _origin_json(region.origin),
            }],
            "external_effects": [_external_effect_json(value) for value in entry.external_effects],
            "binding_order": list(entry.binding_order),
            "scratch_effects": [_scratch_effect_json(value) for value in entry.scratch_effects],
            "scratch_order": list(entry.scratch_order),
            "protocol": {
                "local_size": list(entry.protocol.local_size),
                "workgroups": list(entry.protocol.workgroups),
                "active_invocation": list(entry.protocol.active_invocation),
                "uses_barrier": entry.protocol.uses_barrier,
                "uses_atomic": entry.protocol.uses_atomic,
                "uses_subgroup": entry.protocol.uses_subgroup,
            },
            "origin": _origin_json(entry.origin),
        }],
    }
    return json.dumps(document, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n"
