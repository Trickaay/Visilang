"""Private bounded adapter from one captured legacy FrameGraph snapshot.

The adapter is deliberately structural: it performs no import, filesystem access,
execution, allocation, residency, or stale-cache consultation.  The legacy source uses exact string kinds ``compute`` and ``render`` (no PassKind
enum and no host pass).  Legacy render targets are metadata rather than declared
writes.  Each native RENDER node therefore receives a private, pass-local anchor
target rather than turning that legacy metadata into a resource effect.  Anchors
cannot add cross-pass hazards or legacy resident candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .execution_graph_resolver_v1 import ResolutionV1, resolve_execution_graph_v1
from .execution_graph_v1 import (
    EffectV1,
    ExecutionGraphDiagnosticV1,
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    ResourceDeclV1,
    SCHEMA_V1,
    validate_execution_graph_v1,
)


_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_FRAME_GRAPH_SLOTS = ("passes", "_order_cache", "_cache_key")
_PASS_SLOTS = (
    "name", "kind", "kernel", "reads", "writes", "target",
    "uniforms", "groups", "enabled",
)
_KIND_TO_NATIVE = {"compute": "COMPUTE", "render": "RENDER"}


def _malformed_legacy_snapshot(exc: Exception) -> None:
    raise ExecutionGraphValidationErrorV1((ExecutionGraphDiagnosticV1(
        "EG013", "legacy", "malformed legacy snapshot",
    ),)) from exc


def _exact_string(value: object, field: str, *, stable: bool = False) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be an exact string")
    if not value:
        raise ValueError(f"{field} must be nonempty")
    if "\x00" in value:
        raise ValueError(f"{field} must be NUL-free")
    if stable:
        normalized = value.replace("\\", "/")
        if (
            value.startswith(("/", "\\"))
            or _DRIVE_PREFIX.match(value) is not None
            or ".." in normalized.split("/")
        ):
            raise ValueError(f"{field} must be stable and relative")
    return value


def _exact_resource_tuple(value: object, field: str) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{field} must be an exact tuple")
    for index, resource_id in enumerate(value):
        _exact_string(resource_id, f"{field}[{index}]", stable=True)
    return value


def _validate_pass_snapshot(value: object, field: str) -> None:
    if type(value) is not LegacyPassSnapshotV1:
        raise TypeError(f"{field} must be an exact LegacyPassSnapshotV1 record")
    _exact_string(value.name, f"{field}.name", stable=True)
    kind = _exact_string(value.kind, f"{field}.kind")
    if kind not in _KIND_TO_NATIVE:
        raise ValueError(f"{field}.kind must be compute or render")
    _exact_resource_tuple(value.reads, f"{field}.reads")
    _exact_resource_tuple(value.writes, f"{field}.writes")
    if value.target is not None:
        _exact_string(value.target, f"{field}.target")
    if type(value.enabled) is not bool:
        raise TypeError(f"{field}.enabled must be an exact bool")


@dataclass(frozen=True, slots=True)
class LegacyPassSnapshotV1:
    """Exact immutable copy of the six scheduling-relevant legacy pass fields."""

    name: str
    kind: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    target: str | None
    enabled: bool

    def __post_init__(self) -> None:
        _validate_pass_snapshot(self, "legacy_pass")


@dataclass(frozen=True, slots=True)
class LegacyGraphSnapshotV1:
    """One immutable declaration-ordered copy, including disabled passes."""

    passes: tuple[LegacyPassSnapshotV1, ...]

    def __post_init__(self) -> None:
        if type(self.passes) is not tuple:
            raise TypeError("passes must be an exact tuple")
        seen_records: set[int] = set()
        for index, pass_ in enumerate(self.passes):
            _validate_pass_snapshot(pass_, f"passes[{index}]")
            identity = id(pass_)
            if identity in seen_records:
                raise ValueError("legacy pass snapshot alias is not allowed")
            seen_records.add(identity)


def _validate_snapshot(snapshot: object) -> None:
    if type(snapshot) is not LegacyGraphSnapshotV1:
        raise TypeError("snapshot must be an exact LegacyGraphSnapshotV1 record")
    if type(snapshot.passes) is not tuple:
        raise TypeError("snapshot.passes must be an exact tuple")
    seen_records: set[int] = set()
    active_names: set[str] = set()
    for index, pass_ in enumerate(snapshot.passes):
        _validate_pass_snapshot(pass_, f"snapshot.passes[{index}]")
        identity = id(pass_)
        if identity in seen_records:
            raise ValueError("legacy pass snapshot alias is not allowed")
        seen_records.add(identity)
        if pass_.enabled:
            if pass_.name in active_names:
                raise ValueError(f"duplicate active pass name {pass_.name!r}")
            active_names.add(pass_.name)


@dataclass(frozen=True, slots=True)
class LegacyAdaptationV1:
    """Native graph/resolution plus structural legacy resident candidates only."""

    graph: ExecutionGraphV1
    resolution: ResolutionV1
    resident_candidates: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.graph) is not ExecutionGraphV1:
            raise TypeError("graph must be an exact ExecutionGraphV1 record")
        if type(self.resolution) is not ResolutionV1:
            raise TypeError("resolution must be an exact ResolutionV1 record")
        validate_execution_graph_v1(self.graph)
        if type(self.resident_candidates) is not tuple:
            raise TypeError("resident_candidates must be an exact tuple")
        known = {resource.id for resource in self.graph.resources}
        seen: set[str] = set()
        for resource_id in self.resident_candidates:
            _exact_string(resource_id, "resident_candidates item", stable=True)
            if resource_id not in known or resource_id in seen:
                raise ValueError("resident_candidates must be unique known resources")
            seen.add(resource_id)


def _source_shape(value: object, expected_name: str, expected_slots: tuple[str, ...]) -> bool:
    try:
        return type(value).__name__ == expected_name and tuple(type(value).__slots__) == expected_slots
    except Exception:
        return False


def _capture_legacy_frame_graph_v1(obj: object) -> LegacyGraphSnapshotV1:
    if not _source_shape(obj, "FrameGraph", _FRAME_GRAPH_SLOTS):
        raise TypeError("obj must be an exact supported legacy FrameGraph")
    try:
        passes = obj.passes  # type: ignore[attr-defined]
    except Exception as exc:
        raise TypeError("obj must be an exact supported legacy FrameGraph") from exc
    if type(passes) is not list:
        raise TypeError("legacy FrameGraph passes must be an exact list")

    snapshots: list[LegacyPassSnapshotV1] = []
    seen_source_records: set[int] = set()
    active_names: set[str] = set()
    for index, pass_ in enumerate(passes):
        if not _source_shape(pass_, "Pass", _PASS_SLOTS):
            raise TypeError(f"legacy FrameGraph passes[{index}] must be an exact legacy Pass")
        identity = id(pass_)
        if identity in seen_source_records:
            raise ValueError("legacy source pass alias is not allowed")
        seen_source_records.add(identity)
        try:
            snapshot = LegacyPassSnapshotV1(
                pass_.name, pass_.kind, pass_.reads, pass_.writes, pass_.target, pass_.enabled
            )
        except (TypeError, ValueError):
            raise
        except Exception as exc:
            raise TypeError(f"legacy FrameGraph passes[{index}] is malformed") from exc
        if snapshot.enabled:
            if snapshot.name in active_names:
                raise ValueError(f"duplicate active pass name {snapshot.name!r}")
            active_names.add(snapshot.name)
        snapshots.append(snapshot)
    return LegacyGraphSnapshotV1(tuple(snapshots))


def capture_legacy_frame_graph_v1(obj: object) -> LegacyGraphSnapshotV1:
    """Copy one exact live legacy shape or raise one deterministic EG013."""
    try:
        return _capture_legacy_frame_graph_v1(obj)
    except Exception as exc:
        _malformed_legacy_snapshot(exc)


def _first_observations(active: tuple[LegacyPassSnapshotV1, ...]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for pass_ in active:
        for resource_id in pass_.reads + pass_.writes:
            if resource_id not in seen:
                seen.add(resource_id)
                ordered.append(resource_id)
    return tuple(ordered)


def adapt_legacy_snapshot_v1(snapshot: LegacyGraphSnapshotV1) -> LegacyAdaptationV1:
    """Normalize one snapshot, resolve it natively, and retain structural telemetry."""
    try:
        _validate_snapshot(snapshot)
    except Exception as exc:
        _malformed_legacy_snapshot(exc)
    active = tuple(pass_ for pass_ in snapshot.passes if pass_.enabled)
    observed_resources = _first_observations(active)
    render_anchors = {
        index: f"legacy-render-anchor/{index:08d}"
        for index, pass_ in enumerate(active) if pass_.kind == "render"
    }
    resources = observed_resources + tuple(render_anchors.values())
    origins_source = "legacy/frame_graph.py"

    graph = ExecutionGraphV1(
        SCHEMA_V1,
        tuple(
            ResourceDeclV1(
                resource_id,
                resource_id,
                Origin("legacy-frame-graph", origins_source, index + 1, 1),
            )
            for index, resource_id in enumerate(resources)
        ),
        tuple(
            NodeV1(
                pass_.name,
                pass_.name,
                _KIND_TO_NATIVE[pass_.kind],
                f"legacy-frame-graph/{pass_.kind}",
                tuple(
                    EffectV1(
                        resource_id,
                        "READ_WRITE" if resource_id in set(pass_.reads) and resource_id in set(pass_.writes)
                        else "READ" if resource_id in set(pass_.reads) else "WRITE",
                    )
                    for resource_id in resources
                    if resource_id in set(pass_.reads) or resource_id in set(pass_.writes)
                ) + ((EffectV1(render_anchors[index], "WRITE"),)
                     if index in render_anchors else ()),
                (),
                render_anchors.get(index),
                Origin("legacy-frame-graph", origins_source, len(resources) + index + 1, 1),
            )
            for index, pass_ in enumerate(active)
        ),
    )
    resolution = resolve_execution_graph_v1(graph)
    written = {resource_id for pass_ in active for resource_id in pass_.writes}
    read = {resource_id for pass_ in active for resource_id in pass_.reads}
    resident_candidates = tuple(
        resource_id for resource_id in observed_resources
        if resource_id in written and resource_id in read
    )
    return LegacyAdaptationV1(graph, resolution, resident_candidates)
