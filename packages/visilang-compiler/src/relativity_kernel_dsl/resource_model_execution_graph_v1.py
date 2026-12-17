"""Private ResourceModel-v1 join for conservative ExecutionGraph alias hazards.

Slice 8 validates an immutable logical/physical resource catalog, preserves the
existing whole-resource resolver provenance, and adds ordering only where two
different logical resources occupy overlapping nonempty intervals of the same
authoritative allocation generation.  This module performs no execution and
makes no concurrency, residency, adapter, or telemetry claim.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
import json
import re

from .execution_graph_hazards_v1 import (
    DependencyEdgeV1,
    DependencyReasonV1,
    derive_dependency_edges_v1,
)
from .execution_graph_resolver_v1 import StageV1
from .execution_graph_v1 import (
    ExecutionGraphDiagnosticV1,
    ExecutionGraphV1,
    validate_execution_graph_v1,
)
from .resource_model_binding_v1 import (
    BindingV1,
    PhysicalBindingSnapshotV1,
    intervals_overlap_v1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    LogicalResourceDescriptorV1,
    ResourceModelDiagnosticV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
)

_ALIAS_REASON_KINDS = frozenset(("ALIAS_RAW", "ALIAS_WAR", "ALIAS_WAW"))
_ALIAS_KIND_RANK = {"ALIAS_RAW": 0, "ALIAS_WAR": 1, "ALIAS_WAW": 2}
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _stable_id(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be an exact string")
    if not value:
        raise ValueError(f"{field} must be nonempty")
    if "\x00" in value:
        raise ValueError(f"{field} must be NUL-free")
    normalized = value.replace("\\", "/")
    if value.startswith(("/", "\\")) or _DRIVE_PREFIX.match(value) or ".." in normalized.split("/"):
        raise ValueError(f"{field} must be stable and relative")
    return value


def _exact_u64(value: object, field: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an exact u64 integer")
    minimum = 1 if positive else 0
    if not minimum <= value <= U64_MAX:
        raise ValueError(f"{field} must be an exact {'positive ' if positive else ''}u64 integer")
    return value


def _rm015(path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1("RM015", path, message))


@dataclass(frozen=True, slots=True)
class AliasDependencyReasonV1:
    """Exact provenance for one cross-logical-resource physical hazard."""

    kind: str
    earlier_resource_id: str
    later_resource_id: str
    allocation_id: str
    generation: int
    overlap_offset_bytes: int
    overlap_length_bytes: int

    def __post_init__(self) -> None:
        if type(self.kind) is not str:
            raise TypeError("kind must be an exact string")
        if self.kind not in _ALIAS_REASON_KINDS:
            raise ValueError("kind must be ALIAS_RAW, ALIAS_WAR, or ALIAS_WAW")
        _stable_id(self.earlier_resource_id, "earlier_resource_id")
        _stable_id(self.later_resource_id, "later_resource_id")
        if self.earlier_resource_id == self.later_resource_id:
            raise ValueError("alias reason must name two different logical resources")
        _stable_id(self.allocation_id, "allocation_id")
        _exact_u64(self.generation, "generation", positive=True)
        start = _exact_u64(self.overlap_offset_bytes, "overlap_offset_bytes")
        length = _exact_u64(self.overlap_length_bytes, "overlap_length_bytes", positive=True)
        if start > U64_MAX - length:
            raise ValueError("overlap interval end exceeds u64")


ReasonV1 = DependencyReasonV1 | AliasDependencyReasonV1


def _validate_joined_reasons(reasons: object) -> tuple[ReasonV1, ...]:
    if type(reasons) is not tuple:
        raise TypeError("reasons must be an exact tuple")
    if not reasons:
        raise ValueError("reasons must be nonempty")
    seen_records: set[int] = set()
    alias_started = False
    previous_alias_key: tuple[int, int, int] | None = None
    seen_aliases: set[tuple[object, ...]] = set()
    for reason in reasons:
        if type(reason) not in {DependencyReasonV1, AliasDependencyReasonV1}:
            raise TypeError("reasons must contain exact base or alias reason records")
        identity = id(reason)
        if identity in seen_records:
            raise ValueError("reason record alias is not allowed")
        seen_records.add(identity)
        if type(reason) is DependencyReasonV1:
            if alias_started:
                raise ValueError("base reasons must precede alias reasons")
            continue
        alias_started = True
        alias = reason
        alias_identity = (
            alias.kind, alias.earlier_resource_id, alias.later_resource_id,
            alias.allocation_id, alias.generation, alias.overlap_offset_bytes,
            alias.overlap_length_bytes,
        )
        if alias_identity in seen_aliases:
            raise ValueError("alias reasons must be duplicate-free")
        seen_aliases.add(alias_identity)
        # Constructor-level ordering can validate kind, then the caller's resource
        # declaration positions are validated by the resolver before construction.
        key = (_ALIAS_KIND_RANK[alias.kind], 0, 0)
        if previous_alias_key is not None and key < previous_alias_key:
            raise ValueError("alias reasons must be ordered ALIAS_RAW, ALIAS_WAR, ALIAS_WAW")
        previous_alias_key = key
    return reasons


@dataclass(frozen=True, slots=True)
class ResourceModelDependencyEdgeV1:
    """One pair edge containing preserved base reasons followed by alias reasons."""

    source_id: str
    destination_id: str
    reasons: tuple[ReasonV1, ...]

    def __post_init__(self) -> None:
        _stable_id(self.source_id, "source_id")
        _stable_id(self.destination_id, "destination_id")
        if self.source_id == self.destination_id:
            raise ValueError("dependency edge must connect two different nodes")
        _validate_joined_reasons(self.reasons)
        if not any(type(reason) is AliasDependencyReasonV1 for reason in self.reasons):
            raise ValueError("ResourceModelDependencyEdgeV1 must contain an alias reason")


@dataclass(frozen=True, slots=True)
class ResourceModelCycleWitnessV1:
    node_ids: tuple[str, ...]
    edges: tuple[DependencyEdgeV1 | ResourceModelDependencyEdgeV1, ...]

    def __post_init__(self) -> None:
        if type(self.node_ids) is not tuple or len(self.node_ids) < 3:
            raise TypeError("node_ids must be an exact closed non-self-cycle tuple")
        if self.node_ids[0] != self.node_ids[-1] or len(set(self.node_ids[:-1])) != len(self.node_ids) - 1:
            raise ValueError("node_ids must be one simple closed cycle")
        for node_id in self.node_ids:
            _stable_id(node_id, "node_ids item")
        if type(self.edges) is not tuple or len(self.edges) != len(self.node_ids) - 1:
            raise TypeError("edges must be one exact edge per closed cycle step")
        seen: set[int] = set()
        for index, edge in enumerate(self.edges):
            if type(edge) not in {DependencyEdgeV1, ResourceModelDependencyEdgeV1}:
                raise TypeError("witness edges must be exact base or joined edge records")
            if id(edge) in seen:
                raise ValueError("witness edge record alias is not allowed")
            seen.add(id(edge))
            if (edge.source_id, edge.destination_id) != (self.node_ids[index], self.node_ids[index + 1]):
                raise ValueError("witness edge must match its closed node step")
            if not edge.reasons:
                raise ValueError("witness edge must retain complete provenance")


@dataclass(frozen=True, slots=True)
class ResourceModelExecutionGraphResolutionV1:
    edges: tuple[DependencyEdgeV1 | ResourceModelDependencyEdgeV1, ...]
    stages: tuple[StageV1, ...]
    resident_candidates: tuple[str, ...]
    capability_statuses: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.edges) is not tuple or type(self.stages) is not tuple:
            raise TypeError("edges and stages must be exact tuples")
        if type(self.resident_candidates) is not tuple or type(self.capability_statuses) is not tuple:
            raise TypeError("static telemetry placeholders must be exact tuples")
        if self.resident_candidates or self.capability_statuses:
            raise ValueError("static telemetry placeholders must remain empty")
        if any(type(edge) not in {DependencyEdgeV1, ResourceModelDependencyEdgeV1} for edge in self.edges):
            raise TypeError("edges must contain exact base or joined edge records")
        if any(type(stage) is not StageV1 for stage in self.stages):
            raise TypeError("stages must contain exact StageV1 records")


class ResourceModelExecutionGraphResolutionErrorV1(ValueError):
    """Immutable EG012 carrier for a cycle introduced or retained by the join."""

    __slots__ = ("diagnostics", "witness", "residual_node_ids", "_locked")

    def __init__(
        self,
        diagnostics: tuple[ExecutionGraphDiagnosticV1, ...],
        witness: ResourceModelCycleWitnessV1,
        residual_node_ids: tuple[str, ...],
    ) -> None:
        if (type(diagnostics) is not tuple or len(diagnostics) != 1
                or type(diagnostics[0]) is not ExecutionGraphDiagnosticV1
                or diagnostics[0].code != "EG012"):
            raise TypeError("diagnostics must contain one exact EG012 diagnostic")
        if type(witness) is not ResourceModelCycleWitnessV1:
            raise TypeError("witness must be an exact ResourceModelCycleWitnessV1")
        if type(residual_node_ids) is not tuple or not residual_node_ids:
            raise TypeError("residual_node_ids must be a nonempty exact tuple")
        residual: set[str] = set()
        for node_id in residual_node_ids:
            _stable_id(node_id, "residual_node_ids item")
            if node_id in residual:
                raise ValueError("residual_node_ids must be duplicate-free")
            residual.add(node_id)
        if any(node_id not in residual for node_id in witness.node_ids[:-1]):
            raise ValueError("every witness node must be residual")
        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "witness", witness)
        object.__setattr__(self, "residual_node_ids", residual_node_ids)
        diagnostic = diagnostics[0]
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen resolution error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


def _reads(mode: str) -> bool:
    return mode in {"READ", "READ_WRITE"}


def _writes(mode: str) -> bool:
    return mode in {"WRITE", "READ_WRITE"}


def _hazard(kind: str, earlier_mode: str, later_mode: str) -> bool:
    return (
        kind == "ALIAS_RAW" and _writes(earlier_mode) and _reads(later_mode)
        or kind == "ALIAS_WAR" and _reads(earlier_mode) and _writes(later_mode)
        or kind == "ALIAS_WAW" and _writes(earlier_mode) and _writes(later_mode)
    )


def _binding_index(
    snapshots: tuple[PhysicalBindingSnapshotV1, ...],
) -> dict[str, tuple[PhysicalBindingSnapshotV1, BindingV1]]:
    return {
        binding.resource_id: (snapshot, binding)
        for snapshot in snapshots
        for binding in snapshot.bindings
    }


def _first_cycle_witness(
    node_ids: tuple[str, ...],
    edges: tuple[DependencyEdgeV1 | ResourceModelDependencyEdgeV1, ...],
    residual_node_ids: tuple[str, ...],
) -> ResourceModelCycleWitnessV1:
    residual = frozenset(residual_node_ids)
    edge_by_pair = {(edge.source_id, edge.destination_id): edge for edge in edges}
    successors = {
        source: tuple(destination for destination in node_ids
                      if destination in residual and (source, destination) in edge_by_pair)
        for source in residual_node_ids
    }
    state = {node_id: 0 for node_id in residual_node_ids}
    stack: list[str] = []
    positions: dict[str, int] = {}

    def visit(source: str) -> ResourceModelCycleWitnessV1 | None:
        state[source] = 1
        positions[source] = len(stack)
        stack.append(source)
        for destination in successors[source]:
            if state[destination] == 0:
                found = visit(destination)
                if found is not None:
                    return found
            elif state[destination] == 1:
                start = positions[destination]
                closed = tuple(stack[start:] + [destination])
                return ResourceModelCycleWitnessV1(
                    closed,
                    tuple(edge_by_pair[(closed[i], closed[i + 1])] for i in range(len(closed) - 1)),
                )
        stack.pop()
        del positions[source]
        state[source] = 2
        return None

    for node_id in residual_node_ids:
        if state[node_id] == 0:
            found = visit(node_id)
            if found is not None:
                return found
    raise AssertionError("Kahn stall must contain a directed cycle")


def resolve_resource_model_execution_graph_v1(
    graph: ExecutionGraphV1,
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...],
    snapshots: tuple[PhysicalBindingSnapshotV1, ...],
) -> ResourceModelExecutionGraphResolutionV1:
    """Purely join validated graph effects with conservative physical hazards."""
    validate_execution_graph_v1(graph)
    exact_snapshots = validate_physical_binding_snapshots_v1(logical_descriptors, snapshots)
    graph_resource_ids = tuple(resource.id for resource in graph.resources)
    descriptor_resource_ids = tuple(descriptor.resource_id for descriptor in logical_descriptors)
    if frozenset(graph_resource_ids) != frozenset(descriptor_resource_ids):
        _rm015(
            "logical_descriptors",
            "resource ids must exactly match ExecutionGraphV1 resources",
        )

    node_positions = {node.id: index for index, node in enumerate(graph.nodes)}
    resource_positions = {resource_id: index for index, resource_id in enumerate(graph_resource_ids)}
    bindings = _binding_index(exact_snapshots)
    base_edges = derive_dependency_edges_v1(graph)
    base_by_pair = {(edge.source_id, edge.destination_id): edge for edge in base_edges}
    aliases_by_pair: dict[tuple[str, str], list[AliasDependencyReasonV1]] = {}

    for later_index in range(1, len(graph.nodes)):
        later_node = graph.nodes[later_index]
        for earlier_index in range(later_index):
            earlier_node = graph.nodes[earlier_index]
            pair = (earlier_node.id, later_node.id)
            candidates: list[tuple[int, int, str, str, str, PhysicalBindingSnapshotV1, BindingV1, BindingV1]] = []
            for earlier_effect in earlier_node.effects:
                earlier_snapshot, earlier_binding = bindings[earlier_effect.resource_id]
                if earlier_binding.length_bytes == 0:
                    continue
                for later_effect in later_node.effects:
                    if earlier_effect.resource_id == later_effect.resource_id:
                        continue
                    later_snapshot, later_binding = bindings[later_effect.resource_id]
                    if later_binding.length_bytes == 0:
                        continue
                    if (earlier_snapshot.allocation_id, earlier_snapshot.generation) != (
                        later_snapshot.allocation_id, later_snapshot.generation
                    ):
                        continue
                    if not intervals_overlap_v1(
                        earlier_binding.offset_bytes, earlier_binding.length_bytes,
                        later_binding.offset_bytes, later_binding.length_bytes,
                    ):
                        continue
                    candidates.append((
                        resource_positions[earlier_effect.resource_id],
                        resource_positions[later_effect.resource_id],
                        earlier_effect.mode, later_effect.mode,
                        earlier_effect.resource_id, earlier_snapshot,
                        earlier_binding, later_binding,
                    ))
            candidates.sort(key=lambda item: (item[0], item[1]))
            for kind in ("ALIAS_RAW", "ALIAS_WAR", "ALIAS_WAW"):
                for _, _, earlier_mode, later_mode, earlier_resource_id, snapshot, earlier_binding, later_binding in candidates:
                    if not _hazard(kind, earlier_mode, later_mode):
                        continue
                    overlap_start = max(earlier_binding.offset_bytes, later_binding.offset_bytes)
                    overlap_end = min(
                        earlier_binding.offset_bytes + earlier_binding.length_bytes,
                        later_binding.offset_bytes + later_binding.length_bytes,
                    )
                    aliases_by_pair.setdefault(pair, []).append(AliasDependencyReasonV1(
                        kind, earlier_resource_id, later_binding.resource_id,
                        snapshot.allocation_id, snapshot.generation,
                        overlap_start, overlap_end - overlap_start,
                    ))

    all_pairs = set(base_by_pair) | set(aliases_by_pair)
    edges: list[DependencyEdgeV1 | ResourceModelDependencyEdgeV1] = []
    for pair in sorted(all_pairs, key=lambda item: (node_positions[item[1]], node_positions[item[0]])):
        alias_reasons = tuple(aliases_by_pair.get(pair, ()))
        base = base_by_pair.get(pair)
        if not alias_reasons:
            if base is None:
                raise AssertionError("edge pair without provenance")
            edges.append(base)
        else:
            base_reasons = () if base is None else base.reasons
            edges.append(ResourceModelDependencyEdgeV1(pair[0], pair[1], base_reasons + alias_reasons))
    exact_edges = tuple(edges)

    node_ids = tuple(node.id for node in graph.nodes)
    indegrees = {node_id: 0 for node_id in node_ids}
    outgoing: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in exact_edges:
        indegrees[edge.destination_id] += 1
        outgoing[edge.source_id].append(edge.destination_id)
    remaining = set(node_ids)
    stages: list[StageV1] = []
    while remaining:
        wave = tuple(node_id for node_id in node_ids if node_id in remaining and indegrees[node_id] == 0)
        if not wave:
            residual = tuple(node_id for node_id in node_ids if node_id in remaining)
            witness = _first_cycle_witness(node_ids, exact_edges, residual)
            diagnostic = ExecutionGraphDiagnosticV1(
                "EG012", "graph.nodes", "cycle detected: " + " -> ".join(witness.node_ids)
            )
            raise ResourceModelExecutionGraphResolutionErrorV1((diagnostic,), witness, residual)
        stages.append(StageV1(wave))
        remaining.difference_update(wave)
        for source in wave:
            for destination in outgoing[source]:
                indegrees[destination] -= 1
    return ResourceModelExecutionGraphResolutionV1(exact_edges, tuple(stages), (), ())


def _reason_document(reason: ReasonV1) -> dict[str, object]:
    if type(reason) is DependencyReasonV1:
        return {"kind": reason.kind, "resource_id": reason.resource_id}
    return {
        "kind": reason.kind,
        "earlier_resource_id": reason.earlier_resource_id,
        "later_resource_id": reason.later_resource_id,
        "allocation_id": reason.allocation_id,
        "generation": reason.generation,
        "overlap_offset_bytes": reason.overlap_offset_bytes,
        "overlap_length_bytes": reason.overlap_length_bytes,
    }


def dump_resource_model_execution_graph_resolution_v1(
    resolution: ResourceModelExecutionGraphResolutionV1,
) -> str:
    """Return canonical ASCII/newline JSON for a completed Slice 8 resolution."""
    if type(resolution) is not ResourceModelExecutionGraphResolutionV1:
        raise TypeError("resolution must be an exact ResourceModelExecutionGraphResolutionV1")
    payload = {
        "edges": [
            {
                "source_id": edge.source_id,
                "destination_id": edge.destination_id,
                "reasons": [_reason_document(reason) for reason in edge.reasons],
            }
            for edge in resolution.edges
        ],
        "stages": [list(stage.node_ids) for stage in resolution.stages],
        "resident_candidates": list(resolution.resident_candidates),
        "capability_statuses": list(resolution.capability_statuses),
    }
    return json.dumps(
        payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ) + "\n"


__all__ = (
    "AliasDependencyReasonV1",
    "ResourceModelCycleWitnessV1",
    "ResourceModelDependencyEdgeV1",
    "ResourceModelExecutionGraphResolutionErrorV1",
    "ResourceModelExecutionGraphResolutionV1",
    "dump_resource_model_execution_graph_resolution_v1",
    "resolve_resource_model_execution_graph_v1",
)
