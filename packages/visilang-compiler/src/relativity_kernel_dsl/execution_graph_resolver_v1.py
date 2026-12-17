"""Private ExecutionGraph-v1 stable resolver with deterministic cycle evidence.

Slice 6 validates declarations, derives exact dependency edges, computes legal
parallel-candidate stages for acyclic graphs, and reports deterministic closed
cycle witnesses.  It does not execute nodes, claim concurrency, or use adapters.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
import re

from .execution_graph_hazards_v1 import (
    DependencyEdgeV1,
    DependencyReasonV1,
    derive_dependency_edges_v1,
)
from .execution_graph_v1 import (
    ExecutionGraphDiagnosticV1,
    ExecutionGraphV1,
    validate_execution_graph_v1,
)


_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _stable_id(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be an exact string")
    if not value:
        raise ValueError(f"{field} must be nonempty")
    if "\x00" in value:
        raise ValueError(f"{field} must be NUL-free")
    normalized = value.replace("\\", "/")
    if (
        value.startswith(("/", "\\"))
        or _DRIVE_PREFIX.match(value) is not None
        or ".." in normalized.split("/")
    ):
        raise ValueError(f"{field} must be stable and relative")
    return value


@dataclass(frozen=True, slots=True)
class StageV1:
    """One ordered wave of legal parallel candidates, not a concurrency claim."""

    node_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.node_ids) is not tuple:
            raise TypeError("node_ids must be an exact tuple")
        if not self.node_ids:
            raise ValueError("node_ids must be nonempty")
        seen: set[str] = set()
        for node_id in self.node_ids:
            _stable_id(node_id, "node_ids item")
            if node_id in seen:
                raise ValueError("node_ids must not contain duplicates")
            seen.add(node_id)


@dataclass(frozen=True, slots=True)
class ResolutionV1:
    """Immutable Slice 5 result with reserved empty static telemetry fields."""

    edges: tuple[DependencyEdgeV1, ...]
    stages: tuple[StageV1, ...]
    resident_candidates: tuple[str, ...]
    capability_statuses: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.edges) is not tuple:
            raise TypeError("edges must be an exact tuple")
        if type(self.stages) is not tuple:
            raise TypeError("stages must be an exact tuple")
        if type(self.resident_candidates) is not tuple:
            raise TypeError("resident_candidates must be an exact tuple")
        if type(self.capability_statuses) is not tuple:
            raise TypeError("capability_statuses must be an exact tuple")
        if self.resident_candidates or self.capability_statuses:
            raise ValueError("static telemetry placeholders must remain empty in Slice 5")

        seen_edges: set[int] = set()
        for edge in self.edges:
            if type(edge) is not DependencyEdgeV1:
                raise TypeError("edges must contain exact DependencyEdgeV1 records")
            identity = id(edge)
            if identity in seen_edges:
                raise ValueError("edge record alias is not allowed")
            seen_edges.add(identity)

        seen_stages: set[int] = set()
        seen_nodes: set[str] = set()
        for stage in self.stages:
            if type(stage) is not StageV1:
                raise TypeError("stages must contain exact StageV1 records")
            identity = id(stage)
            if identity in seen_stages:
                raise ValueError("stage record alias is not allowed")
            seen_stages.add(identity)
            for node_id in stage.node_ids:
                if node_id in seen_nodes:
                    raise ValueError("a node id may occur in only one stage")
                seen_nodes.add(node_id)


def _validate_cycle_witness(witness: object) -> None:
    if type(witness) is not CycleWitnessV1:
        raise TypeError("witness must be an exact CycleWitnessV1 record")
    if type(witness.node_ids) is not tuple:
        raise TypeError("witness node_ids must be an exact tuple")
    if len(witness.node_ids) < 3:
        raise ValueError("witness node_ids must be a closed non-self cycle")
    for node_id in witness.node_ids:
        _stable_id(node_id, "witness node_ids item")
    if witness.node_ids[0] != witness.node_ids[-1]:
        raise ValueError("witness node_ids must be a closed non-self cycle")
    interior = witness.node_ids[:-1]
    seen_nodes: set[str] = set()
    for node_id in interior:
        if node_id in seen_nodes:
            raise ValueError("witness cycle nodes must be unique except for closure")
        seen_nodes.add(node_id)

    if type(witness.edges) is not tuple:
        raise TypeError("witness edges must be an exact tuple")
    if len(witness.edges) != len(witness.node_ids) - 1:
        raise ValueError("witness must contain exactly one edge per closed step")
    seen_edges: set[int] = set()
    for index, edge in enumerate(witness.edges):
        if type(edge) is not DependencyEdgeV1:
            raise TypeError("witness edges must contain exact DependencyEdgeV1 records")
        identity = id(edge)
        if identity in seen_edges:
            raise ValueError("witness edge record alias is not allowed")
        seen_edges.add(identity)
        _stable_id(edge.source_id, "witness edge source_id")
        _stable_id(edge.destination_id, "witness edge destination_id")
        if type(edge.reasons) is not tuple:
            raise TypeError("witness edge reasons must be an exact tuple")
        if (edge.source_id, edge.destination_id) != (
            witness.node_ids[index], witness.node_ids[index + 1]
        ):
            raise ValueError("each witness edge must match its closed node step")
        if not edge.reasons:
            raise ValueError("each witness edge must retain complete reasons")
        previous_rank = -1
        seen_reasons: set[tuple[str, str | None]] = set()
        seen_reason_records: set[int] = set()
        for reason in edge.reasons:
            if type(reason) is not DependencyReasonV1:
                raise TypeError("witness reasons must contain exact DependencyReasonV1 records")
            reason_identity = id(reason)
            if reason_identity in seen_reason_records:
                raise ValueError("witness reason record alias is not allowed")
            seen_reason_records.add(reason_identity)
            if type(reason.kind) is not str or reason.kind not in {"EXPLICIT", "RAW", "WAR", "WAW"}:
                raise ValueError("witness reason kind is invalid")
            if reason.kind == "EXPLICIT":
                if reason.resource_id is not None:
                    raise ValueError("EXPLICIT witness reason must not name a resource")
            else:
                _stable_id(reason.resource_id, "witness reason resource_id")
            rank = {"EXPLICIT": 0, "RAW": 1, "WAR": 2, "WAW": 3}[reason.kind]
            key = (reason.kind, reason.resource_id)
            if rank < previous_rank or key in seen_reasons:
                raise ValueError("witness edge reasons must be exact and canonical")
            previous_rank = rank
            seen_reasons.add(key)


@dataclass(frozen=True, slots=True)
class CycleWitnessV1:
    """One simple closed directed cycle with complete canonical edge provenance."""

    node_ids: tuple[str, ...]
    edges: tuple[DependencyEdgeV1, ...]

    def __post_init__(self) -> None:
        _validate_cycle_witness(self)


class ExecutionGraphResolutionErrorV1(ValueError):
    """Immutable carrier for one EG012 diagnostic and its closed witness."""

    __slots__ = ("diagnostics", "witness", "residual_node_ids", "_locked")

    def __init__(
        self,
        diagnostics: tuple[ExecutionGraphDiagnosticV1, ...],
        witness: CycleWitnessV1,
        residual_node_ids: tuple[str, ...],
    ) -> None:
        if (
            type(diagnostics) is not tuple
            or len(diagnostics) != 1
            or type(diagnostics[0]) is not ExecutionGraphDiagnosticV1
        ):
            raise TypeError("diagnostics must be one exact ExecutionGraphDiagnosticV1 tuple")
        if any(
            type(value) is not str or not value
            for value in (diagnostics[0].code, diagnostics[0].path, diagnostics[0].message)
        ):
            raise TypeError("diagnostic fields must be exact nonempty strings")
        if diagnostics[0].code != "EG012":
            raise ValueError("resolution diagnostic code must be EG012")
        _validate_cycle_witness(witness)
        if type(residual_node_ids) is not tuple or not residual_node_ids:
            raise TypeError("residual_node_ids must be a nonempty exact tuple")
        residual: set[str] = set()
        for node_id in residual_node_ids:
            _stable_id(node_id, "residual_node_ids item")
            if node_id in residual:
                raise ValueError("residual_node_ids must not contain duplicates")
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
            raise FrozenInstanceError("cannot assign to field of frozen resolution error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


def _first_cycle_witness(
    node_ids: tuple[str, ...],
    edges: tuple[DependencyEdgeV1, ...],
    residual_node_ids: tuple[str, ...],
) -> CycleWitnessV1:
    """Return the first DFS back-edge cycle under declaration-only ordering."""
    residual = frozenset(residual_node_ids)
    edge_by_pair = {(edge.source_id, edge.destination_id): edge for edge in edges}
    successors = {
        source_id: tuple(
            destination_id for destination_id in node_ids
            if destination_id in residual and (source_id, destination_id) in edge_by_pair
        )
        for source_id in residual_node_ids
    }
    state = {node_id: 0 for node_id in residual_node_ids}
    stack: list[str] = []
    stack_positions: dict[str, int] = {}

    def visit(source_id: str) -> CycleWitnessV1 | None:
        state[source_id] = 1
        stack_positions[source_id] = len(stack)
        stack.append(source_id)
        for destination_id in successors[source_id]:
            if state[destination_id] == 0:
                found = visit(destination_id)
                if found is not None:
                    return found
            elif state[destination_id] == 1:
                start = stack_positions[destination_id]
                closed_nodes = tuple(stack[start:] + [destination_id])
                cycle_edges = tuple(
                    edge_by_pair[(closed_nodes[index], closed_nodes[index + 1])]
                    for index in range(len(closed_nodes) - 1)
                )
                return CycleWitnessV1(closed_nodes, cycle_edges)
        stack.pop()
        del stack_positions[source_id]
        state[source_id] = 2
        return None

    for node_id in residual_node_ids:
        if state[node_id] == 0:
            found = visit(node_id)
            if found is not None:
                return found
    raise AssertionError("Kahn stall must contain a directed cycle")


def resolve_execution_graph_v1(graph: ExecutionGraphV1) -> ResolutionV1:
    """Validate, derive exact edges, and emit stable maximal Kahn waves.

    Every wave contains all nodes whose incoming sources have already been
    removed.  Wave order is solely the node tuple declaration order.  A cycle
    raises one deterministic structured failure and returns no partial result;
    the first declaration-ordered DFS back edge supplies a closed EG012 witness.
    """
    validate_execution_graph_v1(graph)
    edges = derive_dependency_edges_v1(graph)

    node_ids = tuple(node.id for node in graph.nodes)
    indegrees = {node_id: 0 for node_id in node_ids}
    outgoing: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    for edge in edges:
        indegrees[edge.destination_id] += 1
        outgoing[edge.source_id].append(edge.destination_id)

    remaining = set(node_ids)
    stages: list[StageV1] = []
    while remaining:
        wave = tuple(
            node_id for node_id in node_ids
            if node_id in remaining and indegrees[node_id] == 0
        )
        if not wave:
            residual = tuple(node_id for node_id in node_ids if node_id in remaining)
            witness = _first_cycle_witness(node_ids, edges, residual)
            diagnostic = ExecutionGraphDiagnosticV1(
                "EG012",
                "graph.nodes",
                "cycle detected: " + " -> ".join(witness.node_ids),
            )
            raise ExecutionGraphResolutionErrorV1((diagnostic,), witness, residual)
        stages.append(StageV1(wave))
        for source_id in wave:
            remaining.remove(source_id)
        for source_id in wave:
            for destination_id in outgoing[source_id]:
                indegrees[destination_id] -= 1

    return ResolutionV1(edges, tuple(stages), (), ())
