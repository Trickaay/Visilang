"""Private immutable ADR-0020 Synchronization-v1 candidate IR (Slice 2 only).

This profile-local module lowers the exact Slice-1 syntax into a phase/atomic/
barrier graph and validates/dumps that graph.  It deliberately contains no
static arithmetic proof, interleaving machine, model checker, oracle, backend,
or runtime claim.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import json
import re

from .synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    SynchronizationSyntaxV1,
    parse_synchronization_contract_v1,
)

_PROFILE = ("poc0", "synchronization_workgroup_histogram_u32x256_ir_v1")


class ScalarTypeV1(str, Enum):
    U32 = "u32"


class AccessModeV1(str, Enum):
    READ = "read"
    WRITE = "write"


class ScratchAccessModeV1(str, Enum):
    ORDINARY_WRITE = "ordinary_write"
    ATOMIC_RMW = "atomic_rmw"
    ORDINARY_READ = "ordinary_read"


class ScratchAddressSpaceV1(str, Enum):
    WORKGROUP = "workgroup"


class ScratchLifetimeV1(str, Enum):
    STATIC = "static"


class MemoryScopeV1(str, Enum):
    WORKGROUP = "workgroup"


class AtomicMemoryOrderV1(str, Enum):
    RELAXED = "relaxed"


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
class WorkgroupScratchDeclV1:
    id: str
    name: str
    element_type: ScalarTypeV1
    rank: int
    extent: int
    byte_length: int
    element_alignment: int
    scope_id: str
    address_space: ScratchAddressSpaceV1
    lifetime: ScratchLifetimeV1
    atomic_object: bool
    atomic_rmw_capable: bool
    binding: None
    allocation_id: None
    origin: OriginV1
    source_origin: OriginV1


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
class ExternalEffectV1:
    resource_id: str
    mode: AccessModeV1


@dataclass(frozen=True, slots=True)
class ScratchEffectV1:
    scratch_id: str
    mode: ScratchAccessModeV1


@dataclass(frozen=True, slots=True)
class OrdinaryScratchStoreU32V1:
    id: str
    scope_id: str
    scratch_id: str
    index_expression: str
    value: int
    access: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class GuardedMortonReadU32V1:
    id: str
    scope_id: str
    resource_id: str
    item_expression: str
    guard: str
    result_symbol: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class MortonKeyU8V1:
    id: str
    scope_id: str
    resource_id: str
    item_symbol: str
    shift_symbol: str
    key_expression: str
    result_symbol: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class WorkgroupAtomicAddU32V1:
    id: str
    scope_id: str
    scratch_id: str
    key_symbol: str
    delta: int
    result_used: bool
    memory_order: AtomicMemoryOrderV1
    arithmetic: str
    pointer_scope: MemoryScopeV1
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class OrdinaryScratchLoadU32V1:
    id: str
    scope_id: str
    scratch_id: str
    index_expression: str
    result_symbol: str
    access: str
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class UniqueExternalStoreU32V1:
    id: str
    scope_id: str
    resource_id: str
    index_expression: str
    value_symbol: str
    unique_writer: bool
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class WorkgroupBarrierV1:
    id: str
    scope_id: str
    barrier_id: str
    spelling: str
    arguments: tuple[()]
    result_used: bool
    convergent: bool
    participants: tuple[int, ...]
    execution_scope: MemoryScopeV1
    memory_domain: tuple[str, ...]
    visibility: str
    ordering: str
    origin: OriginV1


SynchronizationOperationV1 = (
    OrdinaryScratchStoreU32V1
    | GuardedMortonReadU32V1
    | MortonKeyU8V1
    | WorkgroupAtomicAddU32V1
    | OrdinaryScratchLoadU32V1
    | UniqueExternalStoreU32V1
)


@dataclass(frozen=True, slots=True)
class SerialForV1:
    id: str
    scope_id: str
    body_scope_id: str
    phase_id: str
    index: LoopIndexV1
    count: CountLiteralV1
    body: tuple[SynchronizationOperationV1, ...]
    external_effects: tuple[ExternalEffectV1, ...]
    external_order: tuple[str, ...]
    scratch_effects: tuple[ScratchEffectV1, ...]
    scratch_order: tuple[str, ...]
    origin: OriginV1
    loop_origin: OriginV1


@dataclass(frozen=True, slots=True)
class DispatchForV1:
    id: str
    scope_id: str
    body_scope_id: str
    index: LoopIndexV1
    count: CountSymbolRefV1
    required_count: int
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    lane_mapping: str
    lane_local_bijection: bool
    body: tuple[SerialForV1 | WorkgroupBarrierV1, ...]
    external_effects: tuple[ExternalEffectV1, ...]
    external_order: tuple[str, ...]
    scratch_effects: tuple[ScratchEffectV1, ...]
    scratch_order: tuple[str, ...]
    origin: OriginV1
    loop_origin: OriginV1


@dataclass(frozen=True, slots=True)
class PhaseV1:
    id: str
    serial_node_id: str
    kind: str


@dataclass(frozen=True, slots=True)
class PhaseEdgeV1:
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class ConvergenceSummaryV1:
    barriers: tuple[str, ...]
    participants: tuple[int, ...]
    execution_scope: MemoryScopeV1
    memory_domain: tuple[str, ...]
    visibility: str
    ordering: str


@dataclass(frozen=True, slots=True)
class UniqueWriterSummaryV1:
    resource_id: str
    index_expression: str
    lane_symbol: str
    stripe_symbol: str
    extent: int


@dataclass(frozen=True, slots=True)
class EntryV1:
    id: str
    name: str
    stage: str
    scope_id: str
    parameters: tuple[ParameterV1, ...]
    body: tuple[DispatchForV1, ...]
    phases: tuple[PhaseV1, ...]
    phase_edges: tuple[PhaseEdgeV1, ...]
    external_effects: tuple[ExternalEffectV1, ...]
    external_order: tuple[str, ...]
    scratch_effects: tuple[ScratchEffectV1, ...]
    scratch_order: tuple[str, ...]
    convergence: ConvergenceSummaryV1
    unique_writers: tuple[UniqueWriterSummaryV1, ...]
    origin: OriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationModuleV1:
    profile: tuple[str, str]
    source_id: str
    origin: OriginV1
    scopes: tuple[ScopeDeclV1, ...]
    resources: tuple[ResourceDeclV1, ...]
    scratch: tuple[WorkgroupScratchDeclV1, ...]
    entries: tuple[EntryV1, ...]


class SynchronizationIRLoweringErrorV1(ValueError):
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


def _exact_graph_equal(candidate: object, expected: object) -> bool:
    if type(candidate) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(candidate) == len(expected) and all(  # type: ignore[arg-type]
            _exact_graph_equal(left, right)
            for left, right in zip(candidate, expected)  # type: ignore[arg-type]
        )
    if is_dataclass(expected):
        return all(
            _exact_graph_equal(getattr(candidate, field.name), getattr(expected, field.name))
            for field in fields(expected)
        )
    if isinstance(expected, Enum):
        return candidate is expected
    if type(expected) in {str, int, bool, type(None)}:
        return candidate == expected
    return False


def _validate_syntax(syntax: object) -> SynchronizationSyntaxV1:
    message = "unsupported Synchronization-v1 syntax contract"
    try:
        if type(syntax) is not SynchronizationSyntaxV1 or not _stable_source_id(syntax.source_id):
            raise SynchronizationIRLoweringErrorV1(message)
        expected = parse_synchronization_contract_v1(
            CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=syntax.source_id
        )
        if not _exact_graph_equal(syntax, expected):
            raise SynchronizationIRLoweringErrorV1(message)
    except SynchronizationIRLoweringErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationIRLoweringErrorV1(message) from exc
    return syntax


def _operation_effects(
    operation: SynchronizationOperationV1,
) -> tuple[tuple[ExternalEffectV1, ...], tuple[ScratchEffectV1, ...]]:
    if type(operation) in {GuardedMortonReadU32V1, MortonKeyU8V1}:
        return (ExternalEffectV1(operation.resource_id, AccessModeV1.READ),), ()
    if type(operation) is UniqueExternalStoreU32V1:
        return (ExternalEffectV1(operation.resource_id, AccessModeV1.WRITE),), ()
    if type(operation) is OrdinaryScratchStoreU32V1:
        return (), (ScratchEffectV1(operation.scratch_id, ScratchAccessModeV1.ORDINARY_WRITE),)
    if type(operation) is WorkgroupAtomicAddU32V1:
        return (), (ScratchEffectV1(operation.scratch_id, ScratchAccessModeV1.ATOMIC_RMW),)
    if type(operation) is OrdinaryScratchLoadU32V1:
        return (), (ScratchEffectV1(operation.scratch_id, ScratchAccessModeV1.ORDINARY_READ),)
    raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")


def _dedupe_effects(effects: tuple[object, ...], identity_name: str) -> tuple[object, ...]:
    result: list[object] = []
    seen: set[tuple[str, object]] = set()
    for effect in effects:
        identity = getattr(effect, identity_name)
        key = (identity, effect.mode)
        if key not in seen:
            seen.add(key)
            result.append(effect)
    return tuple(result)


def _serial_summaries(
    serial: SerialForV1,
) -> tuple[
    tuple[ExternalEffectV1, ...], tuple[str, ...],
    tuple[ScratchEffectV1, ...], tuple[str, ...],
]:
    external: tuple[ExternalEffectV1, ...] = ()
    scratch: tuple[ScratchEffectV1, ...] = ()
    for operation in serial.body:
        operation_external, operation_scratch = _operation_effects(operation)
        external += operation_external
        scratch += operation_scratch
    external = _dedupe_effects(external, "resource_id")  # type: ignore[assignment]
    scratch = _dedupe_effects(scratch, "scratch_id")  # type: ignore[assignment]
    return (
        external,
        tuple(effect.resource_id for effect in external),
        scratch,
        tuple(effect.scratch_id for effect in scratch),
    )


def _dispatch_summaries(
    dispatch: DispatchForV1,
) -> tuple[
    tuple[ExternalEffectV1, ...], tuple[str, ...],
    tuple[ScratchEffectV1, ...], tuple[str, ...],
]:
    external: tuple[ExternalEffectV1, ...] = ()
    scratch: tuple[ScratchEffectV1, ...] = ()
    for node in dispatch.body:
        if type(node) is SerialForV1:
            child = _serial_summaries(node)
            if (
                node.external_effects != child[0] or node.external_order != child[1]
                or node.scratch_effects != child[2] or node.scratch_order != child[3]
            ):
                raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
            external += child[0]
            scratch += child[2]
        elif type(node) is not WorkgroupBarrierV1:
            raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
    external = _dedupe_effects(external, "resource_id")  # type: ignore[assignment]
    scratch = _dedupe_effects(scratch, "scratch_id")  # type: ignore[assignment]
    return (
        external,
        tuple(effect.resource_id for effect in external),
        scratch,
        tuple(effect.scratch_id for effect in scratch),
    )


def _phase_summaries(dispatch: DispatchForV1) -> tuple[tuple[PhaseV1, ...], tuple[PhaseEdgeV1, ...]]:
    init, b0, count, b1, publish = dispatch.body
    if not (
        type(init) is SerialForV1 and type(b0) is WorkgroupBarrierV1
        and type(count) is SerialForV1 and type(b1) is WorkgroupBarrierV1
        and type(publish) is SerialForV1
    ):
        raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
    phases = tuple(PhaseV1(loop.phase_id, loop.id, kind) for loop, kind in (
        (init, "init"), (count, "count"), (publish, "publish")
    ))
    edges = (
        PhaseEdgeV1(init.phase_id, b0.barrier_id),
        PhaseEdgeV1(b0.barrier_id, count.phase_id),
        PhaseEdgeV1(count.phase_id, b1.barrier_id),
        PhaseEdgeV1(b1.barrier_id, publish.phase_id),
    )
    return phases, edges


def _convergence_summary(dispatch: DispatchForV1) -> ConvergenceSummaryV1:
    barriers = tuple(node for node in dispatch.body if type(node) is WorkgroupBarrierV1)
    if len(barriers) != 2 or any(not barrier.convergent for barrier in barriers):
        raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
    first, second = barriers
    shared = (
        first.participants, first.execution_scope, first.memory_domain,
        first.visibility, first.ordering,
    )
    if shared != (
        second.participants, second.execution_scope, second.memory_domain,
        second.visibility, second.ordering,
    ):
        raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
    return ConvergenceSummaryV1(
        tuple(barrier.barrier_id for barrier in barriers),
        first.participants, first.execution_scope, first.memory_domain,
        first.visibility, first.ordering,
    )


def _unique_writer_summaries(dispatch: DispatchForV1) -> tuple[UniqueWriterSummaryV1, ...]:
    publish = dispatch.body[-1]
    if type(publish) is not SerialForV1:
        raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")
    stores = tuple(operation for operation in publish.body if type(operation) is UniqueExternalStoreU32V1)
    return tuple(
        UniqueWriterSummaryV1(
            store.resource_id, store.index_expression, dispatch.index.id,
            publish.index.id, 256,
        )
        for store in stores if store.unique_writer
    )


def _serial(
    node_id: str,
    scope_id: str,
    phase_id: str,
    index_id: str,
    body: tuple[SynchronizationOperationV1, ...],
    source_id: str,
    annotation_line: int,
    loop_line: int,
) -> SerialForV1:
    provisional = SerialForV1(
        node_id, "q1", scope_id, phase_id,
        LoopIndexV1(index_id, "stripe", ScalarTypeV1.U32, scope_id, _origin("source", source_id, loop_line)),
        CountLiteralV1(4, "4", ScalarTypeV1.U32, _origin("source", source_id, loop_line)),
        body, (), (), (), (), _origin("source", source_id, annotation_line),
        _origin("source", source_id, loop_line),
    )
    external, external_order, scratch, scratch_order = _serial_summaries(provisional)
    return SerialForV1(
        node_id, "q1", scope_id, phase_id, provisional.index, provisional.count,
        body, external, external_order, scratch, scratch_order,
        provisional.origin, provisional.loop_origin,
    )


def _expected_module(source_id: str) -> SynchronizationModuleV1:
    source = lambda line: _origin("source", source_id, line)
    synthetic = lambda line: _origin("synthetic", source_id, line)
    resources = (
        ResourceDeclV1("r0", "hist", ScalarTypeV1.U32, 1, 0, source(1)),
        ResourceDeclV1("r1", "morton", ScalarTypeV1.U32, 1, 1, source(2)),
    )
    scratch = WorkgroupScratchDeclV1(
        "t0", "bins", ScalarTypeV1.U32, 1, 256, 1024, 4, "q0",
        ScratchAddressSpaceV1.WORKGROUP, ScratchLifetimeV1.STATIC,
        False, True, None, None, synthetic(7), source(7),
    )
    parameters = tuple(
        ParameterV1(f"s{index}", name, ScalarTypeV1.U32, "q0", source(5))
        for index, name in enumerate(("lanes", "n", "shift"))
    )
    init = _serial(
        "n1", "q2", "p0_init", "s4",
        (OrdinaryScratchStoreU32V1(
            "n2", "q2", "t0", "lane+stripe*64", 0, "ordinary", source(13)
        ),), source_id, 10, 11,
    )
    b0 = WorkgroupBarrierV1(
        "n3", "q1", "B0", "workgroup_barrier", (), False, True,
        tuple(range(64)), MemoryScopeV1.WORKGROUP, ("t0",),
        "workgroup", "acquire_release", source(15),
    )
    count = _serial(
        "n4", "q3", "p1_count", "s5",
        (
            GuardedMortonReadU32V1(
                "n5", "q3", "r1", "lane+stripe*64", "item<n", "morton_item", source(20)
            ),
            MortonKeyU8V1(
                "n6", "q3", "r1", "morton_item", "s2",
                "(morton[item]>>shift)&0xFFu", "key", source(21),
            ),
            WorkgroupAtomicAddU32V1(
                "n7", "q3", "t0", "key", 1, False, AtomicMemoryOrderV1.RELAXED,
                "modulo_u32", MemoryScopeV1.WORKGROUP, source(22),
            ),
        ), source_id, 17, 18,
    )
    b1 = WorkgroupBarrierV1(
        "n8", "q1", "B1", "workgroup_barrier", (), False, True,
        tuple(range(64)), MemoryScopeV1.WORKGROUP, ("t0",),
        "workgroup", "acquire_release", source(24),
    )
    publish = _serial(
        "n9", "q4", "p2_publish", "s6",
        (
            OrdinaryScratchLoadU32V1(
                "n10", "q4", "t0", "lane+stripe*64", "bin_value", "ordinary", source(28)
            ),
            UniqueExternalStoreU32V1(
                "n11", "q4", "r0", "lane+stripe*64", "bin_value", True, source(28)
            ),
        ), source_id, 26, 27,
    )
    entry_origin = source(4)
    provisional = DispatchForV1(
        "n0", "q0", "q1",
        LoopIndexV1("s3", "lane", ScalarTypeV1.U32, "q1", source(9)),
        CountSymbolRefV1("s0", ScalarTypeV1.U32, source(9)),
        64, (64, 1, 1), (1, 1, 1), "local_invocation_index", True,
        (init, b0, count, b1, publish), (), (), (), (), source(8), source(9),
    )
    external, external_order, scratch_effects, scratch_order = _dispatch_summaries(provisional)
    dispatch = DispatchForV1(
        provisional.id, provisional.scope_id, provisional.body_scope_id,
        provisional.index, provisional.count, provisional.required_count,
        provisional.local_size, provisional.workgroups, provisional.lane_mapping,
        provisional.lane_local_bijection, provisional.body,
        external, external_order, scratch_effects, scratch_order,
        provisional.origin, provisional.loop_origin,
    )
    phases, phase_edges = _phase_summaries(dispatch)
    entry = EntryV1(
        "e0", "radix_histogram_cooperative_v1", "compute", "q0", parameters,
        (dispatch,), phases, phase_edges, external, external_order,
        scratch_effects, scratch_order, _convergence_summary(dispatch),
        _unique_writer_summaries(dispatch), entry_origin,
    )
    scopes = (
        ScopeDeclV1("q0", None, "entry", entry_origin),
        ScopeDeclV1("q1", "q0", "dispatch", source(8)),
        ScopeDeclV1("q2", "q1", "serial", source(10)),
        ScopeDeclV1("q3", "q1", "serial", source(17)),
        ScopeDeclV1("q4", "q1", "serial", source(26)),
    )
    return SynchronizationModuleV1(
        _PROFILE, source_id, source(1), scopes, resources, (scratch,), (entry,)
    )


def lower_synchronization_module_v1(syntax: SynchronizationSyntaxV1) -> SynchronizationModuleV1:
    """Lower only the exact parser-produced Synchronization-v1 syntax graph."""
    checked = _validate_syntax(syntax)
    return _expected_module(checked.source_id)


def validate_synchronization_module_v1(module: object) -> None:
    """Fail closed unless all exact structure and summaries recompute canonically."""
    message = "invalid Synchronization-v1 candidate IR"
    try:
        if type(module) is not SynchronizationModuleV1 or not _stable_source_id(module.source_id):
            raise SynchronizationIRLoweringErrorV1(message)
        if type(module.entries) is not tuple or len(module.entries) != 1:
            raise SynchronizationIRLoweringErrorV1(message)
        entry = module.entries[0]
        if type(entry) is not EntryV1 or type(entry.body) is not tuple or len(entry.body) != 1:
            raise SynchronizationIRLoweringErrorV1(message)
        dispatch = entry.body[0]
        if type(dispatch) is not DispatchForV1:
            raise SynchronizationIRLoweringErrorV1(message)
        summaries = _dispatch_summaries(dispatch)
        if (
            dispatch.external_effects != summaries[0] or dispatch.external_order != summaries[1]
            or dispatch.scratch_effects != summaries[2] or dispatch.scratch_order != summaries[3]
            or entry.external_effects != summaries[0] or entry.external_order != summaries[1]
            or entry.scratch_effects != summaries[2] or entry.scratch_order != summaries[3]
        ):
            raise SynchronizationIRLoweringErrorV1(message)
        phases, edges = _phase_summaries(dispatch)
        if entry.phases != phases or entry.phase_edges != edges:
            raise SynchronizationIRLoweringErrorV1(message)
        if entry.convergence != _convergence_summary(dispatch):
            raise SynchronizationIRLoweringErrorV1(message)
        if entry.unique_writers != _unique_writer_summaries(dispatch):
            raise SynchronizationIRLoweringErrorV1(message)
        expected = _expected_module(module.source_id)
        if not _exact_graph_equal(module, expected):
            raise SynchronizationIRLoweringErrorV1(message)
    except SynchronizationIRLoweringErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationIRLoweringErrorV1(message) from exc


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_json_value(item) for item in value]
    if is_dataclass(value):
        document = {
            field.name: _json_value(getattr(value, field.name))
            for field in fields(value)
        }
        if type(value) in {
            DispatchForV1, SerialForV1, WorkgroupBarrierV1,
            OrdinaryScratchStoreU32V1, GuardedMortonReadU32V1, MortonKeyU8V1,
            WorkgroupAtomicAddU32V1, OrdinaryScratchLoadU32V1,
            UniqueExternalStoreU32V1,
        }:
            document = {"node": type(value).__name__.removesuffix("V1"), **document}
        return document
    if type(value) in {str, int, bool, type(None)}:
        return value
    raise SynchronizationIRLoweringErrorV1("invalid Synchronization-v1 candidate IR")


def dump_synchronization_module_v1(module: SynchronizationModuleV1) -> str:
    """Validate first, then emit deterministic dense canonical JSON."""
    validate_synchronization_module_v1(module)
    document = _json_value(module)
    assert type(document) is dict
    document = {"schema": "relativity.synchronization-candidate-ir/v1", **document}
    return json.dumps(
        document, ensure_ascii=True, allow_nan=False,
        separators=(",", ":"), sort_keys=True,
    ) + "\n"
