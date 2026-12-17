"""Private ExecutionGraph-v1 dependency edge provenance derivation.

Slice 4 unions explicit dependencies with mandatory whole-resource RAW, WAR,
and WAW hazards. It deliberately contains no staging or cycle rejection.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .execution_graph_v1 import ExecutionGraphV1, validate_execution_graph_v1


_REASON_KINDS = frozenset(("EXPLICIT", "RAW", "WAR", "WAW"))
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
class DependencyReasonV1:
    kind: str
    resource_id: str | None

    def __post_init__(self) -> None:
        if type(self.kind) is not str:
            raise TypeError("kind must be an exact string")
        if self.kind not in _REASON_KINDS:
            raise ValueError("kind must be EXPLICIT, RAW, WAR, or WAW")
        if self.kind == "EXPLICIT":
            if self.resource_id is not None:
                raise ValueError("EXPLICIT reason resource_id must be None")
        else:
            if self.resource_id is None:
                raise ValueError("hazard reason resource_id must be present")
            _stable_id(self.resource_id, "resource_id")


@dataclass(frozen=True, slots=True)
class DependencyEdgeV1:
    source_id: str
    destination_id: str
    reasons: tuple[DependencyReasonV1, ...]

    def __post_init__(self) -> None:
        _stable_id(self.source_id, "source_id")
        _stable_id(self.destination_id, "destination_id")
        if type(self.reasons) is not tuple:
            raise TypeError("reasons must be an exact tuple")
        seen: set[int] = set()
        for reason in self.reasons:
            if type(reason) is not DependencyReasonV1:
                raise TypeError("reasons must contain exact DependencyReasonV1 records")
            identity = id(reason)
            if identity in seen:
                raise ValueError("reason record alias is not allowed")
            seen.add(identity)


def _reads(mode: str) -> bool:
    return mode == "READ" or mode == "READ_WRITE"


def _writes(mode: str) -> bool:
    return mode == "WRITE" or mode == "READ_WRITE"


def derive_dependency_edges_v1(graph: ExecutionGraphV1) -> tuple[DependencyEdgeV1, ...]:
    """Derive immutable explicit and mandatory hazard provenance edges.

    Validation is completed before any effect indexing. Edges are ordered by
    destination declaration and then source declaration. Within each edge,
    EXPLICIT precedes RAW, WAR, WAW; hazard resources retain declaration order.
    """
    validate_execution_graph_v1(graph)

    resource_ids = tuple(resource.id for resource in graph.resources)
    node_modes = tuple(
        {effect.resource_id: effect.mode for effect in node.effects}
        for node in graph.nodes
    )
    node_positions = {node.id: index for index, node in enumerate(graph.nodes)}
    reasons_by_pair: dict[tuple[str, str], list[DependencyReasonV1]] = {}

    for destination in graph.nodes:
        for source_id in destination.depends_on:
            reasons_by_pair.setdefault((source_id, destination.id), []).append(
                DependencyReasonV1("EXPLICIT", None)
            )

    for destination_index in range(1, len(graph.nodes)):
        destination = graph.nodes[destination_index]
        later_modes = node_modes[destination_index]
        for source_index in range(destination_index):
            source = graph.nodes[source_index]
            earlier_modes = node_modes[source_index]
            pair = (source.id, destination.id)

            for kind in ("RAW", "WAR", "WAW"):
                for resource_id in resource_ids:
                    earlier_mode = earlier_modes.get(resource_id)
                    later_mode = later_modes.get(resource_id)
                    if earlier_mode is None or later_mode is None:
                        continue
                    hazard = (
                        kind == "RAW" and _writes(earlier_mode) and _reads(later_mode)
                        or kind == "WAR" and _reads(earlier_mode) and _writes(later_mode)
                        or kind == "WAW" and _writes(earlier_mode) and _writes(later_mode)
                    )
                    if hazard:
                        reasons_by_pair.setdefault(pair, []).append(
                            DependencyReasonV1(kind, resource_id)
                        )

    return tuple(
        DependencyEdgeV1(source_id, destination_id, tuple(reasons_by_pair[(source_id, destination_id)]))
        for source_id, destination_id in sorted(
            reasons_by_pair,
            key=lambda pair: (node_positions[pair[1]], node_positions[pair[0]]),
        )
    )
