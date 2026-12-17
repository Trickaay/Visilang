"""Static arithmetic, phase, and convergence proof for ADR-0020 Slice 3.

This module validates the exact private Slice-2 IR before deriving immutable
proof evidence.  It uses symbolic identities plus finite domain enumeration;
it is not an execution semantics, scheduler, model checker, backend, or oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import json

from .synchronization_contract_ir_v1 import (
    DispatchForV1,
    OrdinaryScratchLoadU32V1,
    OrdinaryScratchStoreU32V1,
    SerialForV1,
    SynchronizationModuleV1,
    UniqueExternalStoreU32V1,
    WorkgroupAtomicAddU32V1,
    WorkgroupBarrierV1,
    validate_synchronization_module_v1,
)

_PROFILE = ("poc0", "synchronization_static_proof_u32x256_v1")
_ERROR = "invalid Synchronization-v1 static proof candidate"


@dataclass(frozen=True, slots=True)
class LaneStripeMappingEvidenceV1:
    lane_min: int
    lane_max: int
    stripe_min: int
    stripe_max: int
    expression: str
    extent: int
    symbolic_inverse: str
    symbolic_injective: bool
    symbolic_surjective: bool
    enumerated_pairs: int
    enumerated_bins: tuple[int, ...]
    init_hit_counts: tuple[int, ...]
    publish_hit_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ItemCoverageEvidenceV1:
    n: int
    covered_items: tuple[int, ...]
    hit_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BoundedItemEvidenceV1:
    expression: str
    guard: str
    n_min: int
    n_max: int
    coverage_by_n: tuple[ItemCoverageEvidenceV1, ...]


@dataclass(frozen=True, slots=True)
class KeyRangeEvidenceV1:
    expression: str
    mask: int
    minimum: int
    maximum: int
    enumerated_mask_domain: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AtomicEvidenceV1:
    phase_id: str
    operation_count: int
    target: str
    delta: int
    result_used: bool
    all_count_scratch_accesses_atomic: bool
    no_atomic_outside_count: bool


@dataclass(frozen=True, slots=True)
class PhaseConvergenceEvidenceV1:
    graph: tuple[str, ...]
    barriers: tuple[str, ...]
    direct_unconditional: bool
    participants: tuple[int, ...]
    participant_hits_b0: tuple[int, ...]
    participant_hits_b1: tuple[int, ...]
    no_early_exit_or_trap: bool
    no_divergent_bypass: bool
    ordinary_access_phases: tuple[str, ...]
    atomic_access_phases: tuple[str, ...]
    two_barriers_sufficient: bool
    no_third_barrier_needed: bool
    no_later_scratch_consumer: bool


@dataclass(frozen=True, slots=True)
class ResourcePreconditionEvidenceV1:
    lanes_required: int
    n_min: int
    n_max: int
    shift_values: tuple[int, ...]
    morton_minimum: str
    hist_minimum: int
    scratch_extent: int
    scratch_bytes: int
    scratch_alignment: int
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    preconditions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SynchronizationStaticProofV1:
    profile: tuple[str, str]
    source_id: str
    mapping: LaneStripeMappingEvidenceV1
    items: BoundedItemEvidenceV1
    keys: KeyRangeEvidenceV1
    atomic: AtomicEvidenceV1
    phases: PhaseConvergenceEvidenceV1
    resources: ResourcePreconditionEvidenceV1


class SynchronizationStaticProofErrorV1(ValueError):
    pass


def _hits(values: tuple[int, ...], extent: int) -> tuple[int, ...]:
    counts = [0] * extent
    for value in values:
        if type(value) is not int or not 0 <= value < extent:
            raise SynchronizationStaticProofErrorV1(_ERROR)
        counts[value] += 1
    return tuple(counts)


def _lane_stripe_values(stripes: int) -> tuple[int, ...]:
    return tuple(lane + 64 * stripe for lane in range(64) for stripe in range(stripes))


def _mapping_evidence(
    init: SerialForV1, publish: SerialForV1,
) -> LaneStripeMappingEvidenceV1:
    init_store, = init.body
    publish_load, publish_store = publish.body
    if not (
        type(init_store) is OrdinaryScratchStoreU32V1
        and type(publish_load) is OrdinaryScratchLoadU32V1
        and type(publish_store) is UniqueExternalStoreU32V1
        and init.count.value == 4 and publish.count.value == 4
        and init_store.index_expression == "lane+stripe*64"
        and publish_load.index_expression == "lane+stripe*64"
        and publish_store.index_expression == "lane+stripe*64"
    ):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    values = _lane_stripe_values(4)
    init_hits = _hits(values, 256)
    publish_hits = _hits(values, 256)

    # For b=lane+64*stripe, Euclidean division by 64 is a unique inverse
    # over lane in [0,63] and stripe in [0,3].
    inverse_holds = all(
        (value % 64, value // 64) == (lane, stripe)
        for lane in range(64) for stripe in range(4)
        for value in (lane + 64 * stripe,)
    )
    injective = inverse_holds and len(set(values)) == len(values)
    surjective = set(values) == set(range(256))
    if not (injective and surjective and init_hits == (1,) * 256 and publish_hits == (1,) * 256):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    return LaneStripeMappingEvidenceV1(
        0, 63, 0, 3, "lane+64*stripe", 256,
        "lane=bin%64;stripe=bin//64", injective, surjective,
        len(values), tuple(sorted(values)), init_hits, publish_hits,
    )


def _item_evidence(count: SerialForV1) -> BoundedItemEvidenceV1:
    read = count.body[0]
    if count.count.value != 4 or read.item_expression != "lane+stripe*64" or read.guard != "item<n":
        raise SynchronizationStaticProofErrorV1(_ERROR)
    candidates = _lane_stripe_values(4)
    evidence: list[ItemCoverageEvidenceV1] = []
    for n in range(257):
        guarded = tuple(sorted(item for item in candidates if item < n))
        hits = _hits(guarded, n) if n else ()
        if guarded != tuple(range(n)) or hits != (1,) * n:
            raise SynchronizationStaticProofErrorV1(_ERROR)
        evidence.append(ItemCoverageEvidenceV1(n, guarded, hits))
    return BoundedItemEvidenceV1(
        "lane+64*stripe", "item<n", 0, 256, tuple(evidence)
    )


def _key_evidence(count: SerialForV1) -> KeyRangeEvidenceV1:
    key = count.body[1]
    if key.key_expression != "(morton[item]>>shift)&0xFFu":
        raise SynchronizationStaticProofErrorV1(_ERROR)
    domain = tuple(sorted({value & 0xFF for value in range(1024)}))
    if domain != tuple(range(256)) or any(not 0 <= value <= 255 for value in domain):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    return KeyRangeEvidenceV1(key.key_expression, 0xFF, 0, 255, domain)


def _atomic_evidence(
    init: SerialForV1, count: SerialForV1, publish: SerialForV1,
) -> AtomicEvidenceV1:
    count_scratch = tuple(
        operation for operation in count.body
        if type(operation) in {
            OrdinaryScratchStoreU32V1, OrdinaryScratchLoadU32V1,
            WorkgroupAtomicAddU32V1,
        }
    )
    atomics = tuple(operation for operation in count.body if type(operation) is WorkgroupAtomicAddU32V1)
    outside_atomics = tuple(
        operation for phase in (init, publish) for operation in phase.body
        if type(operation) is WorkgroupAtomicAddU32V1
    )
    if len(atomics) != 1:
        raise SynchronizationStaticProofErrorV1(_ERROR)
    atomic, = atomics
    all_atomic = count_scratch == atomics
    no_outside = not outside_atomics
    if not (
        atomic.scratch_id == "t0" and atomic.key_symbol == "key"
        and atomic.delta == 1 and atomic.result_used is False
        and all_atomic and no_outside
    ):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    return AtomicEvidenceV1(
        count.phase_id, 1, "t0[key]", 1, False, all_atomic, no_outside
    )


def _phase_evidence(dispatch: DispatchForV1) -> PhaseConvergenceEvidenceV1:
    init, b0, count, b1, publish = dispatch.body
    if not (
        type(init) is SerialForV1 and type(b0) is WorkgroupBarrierV1
        and type(count) is SerialForV1 and type(b1) is WorkgroupBarrierV1
        and type(publish) is SerialForV1
    ):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    graph = (init.phase_id, b0.barrier_id, count.phase_id, b1.barrier_id, publish.phase_id)
    participants = tuple(range(64))
    direct = (
        graph == ("p0_init", "B0", "p1_count", "B1", "p2_publish")
        and b0.participants == participants and b1.participants == participants
        and b0.convergent is True and b1.convergent is True
    )
    hits_b0 = tuple(b0.participants.count(lane) for lane in participants)
    hits_b1 = tuple(b1.participants.count(lane) for lane in participants)
    exact_node_types = all(type(node) in {SerialForV1, WorkgroupBarrierV1} for node in dispatch.body)
    no_bypass = direct and exact_node_types and hits_b0 == (1,) * 64 and hits_b1 == (1,) * 64

    ordinary_phases = tuple(
        phase.phase_id for phase in (init, count, publish)
        if any(type(operation) in {OrdinaryScratchStoreU32V1, OrdinaryScratchLoadU32V1}
               for operation in phase.body)
    )
    atomic_phases = tuple(
        phase.phase_id for phase in (init, count, publish)
        if any(type(operation) is WorkgroupAtomicAddU32V1 for operation in phase.body)
    )
    later_nodes = dispatch.body[5:]
    no_later_consumer = not any(
        type(operation) in {
            OrdinaryScratchStoreU32V1, OrdinaryScratchLoadU32V1,
            WorkgroupAtomicAddU32V1,
        }
        for node in later_nodes if type(node) is SerialForV1
        for operation in node.body
    )
    sufficient = (
        no_bypass
        and ordinary_phases == ("p0_init", "p2_publish")
        and atomic_phases == ("p1_count",)
        and no_later_consumer
    )
    if not sufficient:
        raise SynchronizationStaticProofErrorV1(_ERROR)
    return PhaseConvergenceEvidenceV1(
        graph, (b0.barrier_id, b1.barrier_id), direct, participants,
        hits_b0, hits_b1, exact_node_types, no_bypass,
        ordinary_phases, atomic_phases, sufficient, no_later_consumer,
        no_later_consumer,
    )


def _resource_evidence(module: SynchronizationModuleV1, dispatch: DispatchForV1) -> ResourcePreconditionEvidenceV1:
    scratch, = module.scratch
    if not (
        dispatch.required_count == 64 and dispatch.local_size == (64, 1, 1)
        and dispatch.workgroups == (1, 1, 1)
        and scratch.extent == 256 and scratch.byte_length == 1024
        and scratch.element_alignment == 4
    ):
        raise SynchronizationStaticProofErrorV1(_ERROR)
    return ResourcePreconditionEvidenceV1(
        64, 0, 256, (0, 8, 16, 24), "n", 256,
        256, 1024, 4, (64, 1, 1), (1, 1, 1),
        ("lanes==64", "0<=n<=256", "shift in {0,8,16,24}",
         "len(morton)>=n", "len(hist)>=256"),
    )


def prove_synchronization_static_v1(module: object) -> SynchronizationStaticProofV1:
    """Validate exact IR first, then recompute finite static proof evidence."""
    try:
        validate_synchronization_module_v1(module)
        if type(module) is not SynchronizationModuleV1:
            raise SynchronizationStaticProofErrorV1(_ERROR)
        entry, = module.entries
        dispatch, = entry.body
        if type(dispatch) is not DispatchForV1:
            raise SynchronizationStaticProofErrorV1(_ERROR)
        init, _b0, count, _b1, publish = dispatch.body
        if not all(type(phase) is SerialForV1 for phase in (init, count, publish)):
            raise SynchronizationStaticProofErrorV1(_ERROR)
        return SynchronizationStaticProofV1(
            _PROFILE, module.source_id,
            _mapping_evidence(init, publish),
            _item_evidence(count),
            _key_evidence(count),
            _atomic_evidence(init, count, publish),
            _phase_evidence(dispatch),
            _resource_evidence(module, dispatch),
        )
    except SynchronizationStaticProofErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationStaticProofErrorV1(_ERROR) from exc


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_json_value(item) for item in value]
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if type(value) in {str, int, bool, type(None)}:
        return value
    raise SynchronizationStaticProofErrorV1(_ERROR)


def dump_synchronization_static_proof_v1(module: object) -> str:
    """Recompute from validated IR and emit deterministic canonical JSON."""
    proof = prove_synchronization_static_v1(module)
    document = _json_value(proof)
    if type(document) is not dict:
        raise SynchronizationStaticProofErrorV1(_ERROR)
    document = {"schema": "relativity.synchronization-static-proof/v1", **document}
    return json.dumps(
        document, ensure_ascii=True, allow_nan=False,
        separators=(",", ":"), sort_keys=True,
    ) + "\n"
