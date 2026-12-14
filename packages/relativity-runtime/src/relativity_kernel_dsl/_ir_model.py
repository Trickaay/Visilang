"""Immutable backend-neutral model for the bounded POC0 TypedIR.

This module intentionally imports neither the source AST nor a backend.  Every
collection in the object graph is a tuple and every record is frozen/slotted.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


class OriginKind(str, Enum):
    UNKNOWN = "unknown"
    SOURCE = "source"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True, slots=True)
class Origin:
    kind: OriginKind
    source_id: str | None = None
    line: int | None = None
    column: int | None = None


UNKNOWN_ORIGIN = Origin(OriginKind.UNKNOWN)
SYNTHETIC_ORIGIN = Origin(OriginKind.SYNTHETIC)


class TypeKind(str, Enum):
    VOID = "void"
    BOOL = "bool"
    I32 = "i32"
    U32 = "u32"
    F32 = "f32"
    VEC2 = "vec2"
    VEC3 = "vec3"
    VEC4 = "vec4"
    BUFFER = "buffer"


@dataclass(frozen=True, slots=True)
class IRType:
    kind: TypeKind
    element: IRType | None = None
    rank: int | None = None


VOID = IRType(TypeKind.VOID)
BOOL = IRType(TypeKind.BOOL)
I32 = IRType(TypeKind.I32)
U32 = IRType(TypeKind.U32)
F32 = IRType(TypeKind.F32)
VEC2 = IRType(TypeKind.VEC2)
VEC3 = IRType(TypeKind.VEC3)
VEC4 = IRType(TypeKind.VEC4)


def buffer_type(element: IRType) -> IRType:
    return IRType(TypeKind.BUFFER, element=element, rank=1)


@dataclass(frozen=True, slots=True)
class ResourceId:
    value: str


@dataclass(frozen=True, slots=True)
class FunctionId:
    value: str


@dataclass(frozen=True, slots=True)
class EntryId:
    value: str


@dataclass(frozen=True, slots=True)
class SymbolId:
    value: str


@dataclass(frozen=True, slots=True)
class NodeId:
    value: str


@dataclass(frozen=True, slots=True)
class ScopeId:
    value: str


class ResourceKind(str, Enum):
    FIELD = "field"
    LEGACY_FOLD = "legacy_fold"
    REDUCTION_RESULT = "reduction_result"


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"
    READWRITE = "readwrite"


class Stage(str, Enum):
    COMPUTE = "compute"
    FRAGMENT = "fragment"


class SymbolKind(str, Enum):
    PARAMETER = "parameter"
    LOCAL = "local"
    LOOP_INDEX = "loop_index"
    PROTOCOL = "protocol"


class ReductionOperator(str, Enum):
    MIN = "min"
    MAX = "max"
    ADD = "add"


class ReductionScope(str, Enum):
    DISPATCH = "dispatch"


class ReductionOrder(str, Enum):
    UNORDERED = "unordered"


class ReductionInitialization(str, Enum):
    HOST_PER_DISPATCH = "host_per_dispatch"


class ReductionSynchronization(str, Enum):
    ATOMIC = "atomic"


class ScanMode(str, Enum):
    EXCLUSIVE = "exclusive"
    INCLUSIVE = "inclusive"


class ScanOperator(str, Enum):
    ADD = "add"


class ScanScope(str, Enum):
    DISPATCH = "dispatch"


class ScanOrder(str, Enum):
    FORWARD = "forward"


class ScanInitialization(str, Enum):
    IDENTITY = "identity"


class ScanOverflow(str, Enum):
    WRAP_U32 = "wrap_u32"


class CompactPredicate(str, Enum):
    NONZERO_U32 = "nonzero_u32"


class CompactScope(str, Enum):
    DISPATCH = "dispatch"


class CompactOrder(str, Enum):
    SOURCE = "source"


@dataclass(frozen=True, slots=True)
class ResourceDecl:
    id: ResourceId
    display_name: str
    type: IRType
    kind: ResourceKind
    origin: Origin
    combine_operator: str | None = None
    identity: tuple[str, ...] | None = None
    component_count: int | None = None
    host_initialized: bool = False


@dataclass(frozen=True, slots=True)
class SymbolDecl:
    id: SymbolId
    display_name: str
    type: IRType
    kind: SymbolKind
    scope: ScopeId
    origin: Origin


@dataclass(frozen=True, slots=True)
class ScopeDecl:
    id: ScopeId
    parent: ScopeId | None
    origin: Origin


@dataclass(frozen=True, slots=True)
class Effect:
    resource: ResourceId
    mode: AccessMode


# Expressions -----------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Constant:
    id: NodeId
    type: IRType
    origin: Origin
    literal: str


@dataclass(frozen=True, slots=True)
class ValueRef:
    id: NodeId
    type: IRType
    origin: Origin
    symbol: SymbolId


@dataclass(frozen=True, slots=True)
class Unary:
    id: NodeId
    type: IRType
    origin: Origin
    operator: str
    operand: Expression


@dataclass(frozen=True, slots=True)
class Binary:
    id: NodeId
    type: IRType
    origin: Origin
    operator: str
    left: Expression
    right: Expression


@dataclass(frozen=True, slots=True)
class Cast:
    id: NodeId
    type: IRType
    origin: Origin
    value: Expression


@dataclass(frozen=True, slots=True)
class Construct:
    id: NodeId
    type: IRType
    origin: Origin
    values: tuple[Expression, ...]


@dataclass(frozen=True, slots=True)
class Intrinsic:
    id: NodeId
    type: IRType
    origin: Origin
    name: str
    arguments: tuple[Expression, ...]


@dataclass(frozen=True, slots=True)
class Swizzle:
    id: NodeId
    type: IRType
    origin: Origin
    base: Expression
    components: str


@dataclass(frozen=True, slots=True)
class Load:
    id: NodeId
    type: IRType
    origin: Origin
    resource: ResourceId
    index: Expression


@dataclass(frozen=True, slots=True)
class Call:
    id: NodeId
    type: IRType
    origin: Origin
    function: FunctionId
    arguments: tuple[Expression, ...]


@dataclass(frozen=True, slots=True)
class AtomicAdd:
    id: NodeId
    type: IRType
    origin: Origin
    resource: ResourceId
    index: Expression
    value: Expression


Expression: TypeAlias = Constant | ValueRef | Unary | Binary | Cast | Construct | Intrinsic | Swizzle | Load | Call | AtomicAdd


# Operations/control -----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Let:
    id: NodeId
    origin: Origin
    scope: ScopeId
    symbol: SymbolDecl
    value: Expression
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class SetLocal:
    id: NodeId
    origin: Origin
    scope: ScopeId
    symbol: SymbolId
    value: Expression
    operator: str | None
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class Store:
    id: NodeId
    origin: Origin
    scope: ScopeId
    resource: ResourceId
    index: Expression
    value: Expression
    operator: str | None
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class Evaluate:
    id: NodeId
    origin: Origin
    scope: ScopeId
    value: Expression
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class If:
    id: NodeId
    origin: Origin
    scope: ScopeId
    condition: Expression
    then_scope: ScopeId
    then_body: tuple[Operation, ...]
    else_scope: ScopeId
    else_body: tuple[Operation, ...]
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class SerialFor:
    id: NodeId
    origin: Origin
    scope: ScopeId
    body_scope: ScopeId
    index: SymbolDecl
    count: Expression
    body: tuple[Operation, ...]
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class ParallelFor:
    id: NodeId
    origin: Origin
    scope: ScopeId
    body_scope: ScopeId
    index: SymbolDecl
    count: Expression
    body: tuple[Operation, ...]
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class Return:
    id: NodeId
    origin: Origin
    scope: ScopeId
    value: Expression
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class LegacyFold:
    id: NodeId
    origin: Origin
    scope: ScopeId
    resource: ResourceId
    value: Expression
    effects: tuple[Effect, ...]


@dataclass(frozen=True, slots=True)
class ReductionIdentity:
    type: IRType
    lanes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReduceOutput:
    resource: ResourceId
    type: IRType
    operator: ReductionOperator
    identity: ReductionIdentity
    value: Expression
    origin: Origin


@dataclass(frozen=True, slots=True)
class ReduceRegion:
    id: NodeId
    origin: Origin
    scope: ScopeId
    body_scope: ScopeId
    index: SymbolDecl
    count: Expression
    outputs: tuple[ReduceOutput, ...]
    scope_kind: ReductionScope
    ordering: ReductionOrder
    initialization: ReductionInitialization
    synchronization: ReductionSynchronization
    effects: tuple[Effect, ...]
    resource_order: tuple[ResourceId, ...]


@dataclass(frozen=True, slots=True)
class ScanIdentity:
    type: IRType
    literal: str


@dataclass(frozen=True, slots=True)
class ScanRegion:
    id: NodeId
    origin: Origin
    scope: ScopeId
    input_resource: ResourceId
    output_resource: ResourceId
    count: Expression
    type: IRType
    mode: ScanMode
    operator: ScanOperator
    identity: ScanIdentity
    scope_kind: ScanScope
    order: ScanOrder
    initialization: ScanInitialization
    overflow: ScanOverflow
    effects: tuple[Effect, ...]
    resource_order: tuple[ResourceId, ...]


@dataclass(frozen=True, slots=True)
class CompactRegion:
    id: NodeId
    origin: Origin
    scope: ScopeId
    input_resource: ResourceId
    selector_resource: ResourceId
    output_resource: ResourceId
    result_count_resource: ResourceId
    count: Expression
    type: IRType
    selector_type: IRType
    predicate: CompactPredicate
    scope_kind: CompactScope
    order: CompactOrder
    effects: tuple[Effect, ...]
    resource_order: tuple[ResourceId, ...]


Operation: TypeAlias = Let | SetLocal | Store | Evaluate | If | SerialFor | ParallelFor | Return | LegacyFold | ReduceRegion | ScanRegion | CompactRegion


@dataclass(frozen=True, slots=True)
class Function:
    id: FunctionId
    display_name: str
    return_type: IRType
    scope: ScopeId
    parameters: tuple[SymbolDecl, ...]
    body: tuple[Operation, ...]
    effects: tuple[Effect, ...]
    resource_order: tuple[ResourceId, ...]
    origin: Origin


@dataclass(frozen=True, slots=True)
class ComputeProtocol:
    dispatch_symbol: SymbolId | None
    local_size: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class FragmentProtocol:
    frag_coord: SymbolDecl
    out_color: SymbolDecl


@dataclass(frozen=True, slots=True)
class Entry:
    id: EntryId
    display_name: str
    stage: Stage
    scope: ScopeId
    parameters: tuple[SymbolDecl, ...]
    body: tuple[Operation, ...]
    effects: tuple[Effect, ...]
    resource_order: tuple[ResourceId, ...]
    protocol: ComputeProtocol | FragmentProtocol
    origin: Origin


@dataclass(frozen=True, slots=True)
class IRModule:
    resources: tuple[ResourceDecl, ...]
    functions: tuple[Function, ...]
    entries: tuple[Entry, ...]
    scopes: tuple[ScopeDecl, ...]
    source_id: str
    origin: Origin
    capabilities: tuple[str, ...] = ("poc0", "legacy_fold")


@dataclass(frozen=True, slots=True)
class IRDiagnostic:
    code: str
    message: str
    node: NodeId | None = None
