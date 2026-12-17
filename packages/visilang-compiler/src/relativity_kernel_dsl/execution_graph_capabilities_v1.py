"""Private Slice 9 reviewed capability classification and static graph facts.

The supplied catalog is the sole authority for capability status.  Classification
cannot influence dependency derivation or staging.  This module has no executor,
preflight, dispatch, allocation, placement, transfer, or runtime seam.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
import hashlib
import json
import re

from .execution_graph_resolver_v1 import ResolutionV1, resolve_execution_graph_v1
from .execution_graph_v1 import (
    ExecutionGraphDiagnosticV1,
    ExecutionGraphV1,
    validate_execution_graph_v1,
)


HEADLESS_EXECUTABLE = "HEADLESS_EXECUTABLE"
HEADLESS_CONTRACT_ONLY = "HEADLESS_CONTRACT_ONLY"
UNSUPPORTED = "UNSUPPORTED"
UNKNOWN_CAPABILITY = "UNKNOWN_CAPABILITY"
TARGET_UNSUPPORTED = "TARGET_UNSUPPORTED"
ARTIFACT_ROUTE_UNAPPROVED = "ARTIFACT_ROUTE_UNAPPROVED"

_STATUSES = (HEADLESS_EXECUTABLE, HEADLESS_CONTRACT_ONLY, UNSUPPORTED)
_UNSUPPORTED_REASONS = (
    UNKNOWN_CAPABILITY, TARGET_UNSUPPORTED, ARTIFACT_ROUTE_UNAPPROVED,
)
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _exact_string(value: object, field: str, *, stable: bool = False) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be an exact string")
    if not value or "\x00" in value:
        raise ValueError(f"{field} must be nonempty and NUL-free")
    if stable:
        normalized = value.replace("\\", "/")
        if (value.startswith(("/", "\\")) or _DRIVE_PREFIX.match(value)
                or ".." in normalized.split("/")):
            raise ValueError(f"{field} must be stable and relative")
    return value


def _count(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise TypeError(f"{field} must be an exact nonnegative integer")
    return value


@dataclass(frozen=True, slots=True)
class CapabilityIdentityV1:
    operation_ref: str
    capability: str
    artifact_route: str
    target: str

    def __post_init__(self) -> None:
        _exact_string(self.operation_ref, "identity.operation_ref", stable=True)
        _exact_string(self.capability, "identity.capability", stable=True)
        _exact_string(self.artifact_route, "identity.artifact_route", stable=True)
        _exact_string(self.target, "identity.target", stable=True)


@dataclass(frozen=True, slots=True)
class CapabilityCatalogEntryV1:
    identity: CapabilityIdentityV1
    status: str
    unsupported_reason: str | None
    evidence_sha256: str

    def __post_init__(self) -> None:
        _validate_entry(self, "entry", set())


def _validate_identity(value: object, field: str) -> None:
    if type(value) is not CapabilityIdentityV1:
        raise TypeError(f"{field} must be an exact CapabilityIdentityV1 record")
    _exact_string(value.operation_ref, f"{field}.operation_ref", stable=True)
    _exact_string(value.capability, f"{field}.capability", stable=True)
    _exact_string(value.artifact_route, f"{field}.artifact_route", stable=True)
    _exact_string(value.target, f"{field}.target", stable=True)


def _validate_entry(value: object, field: str, seen_nested: set[int]) -> None:
    if type(value) is not CapabilityCatalogEntryV1:
        raise TypeError(f"{field} must be an exact CapabilityCatalogEntryV1 record")
    identity_id = id(value.identity)
    if identity_id in seen_nested:
        raise ValueError("catalog nested record alias is not allowed")
    seen_nested.add(identity_id)
    _validate_identity(value.identity, f"{field}.identity")
    if type(value.status) is not str or value.status not in _STATUSES:
        raise ValueError(f"{field}.status is invalid")
    if value.status == UNSUPPORTED:
        if type(value.unsupported_reason) is not str or value.unsupported_reason not in _UNSUPPORTED_REASONS:
            raise ValueError(f"{field}.unsupported_reason is required for UNSUPPORTED")
    elif value.unsupported_reason is not None:
        raise ValueError(f"{field}.unsupported_reason is only valid for UNSUPPORTED")
    if type(value.evidence_sha256) is not str or not _SHA256.fullmatch(value.evidence_sha256):
        raise ValueError(f"{field}.evidence_sha256 must be one lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class CapabilityCatalogV1:
    entries: tuple[CapabilityCatalogEntryV1, ...]

    def __post_init__(self) -> None:
        _validate_catalog(self)


def _validate_catalog(value: object) -> None:
    if type(value) is not CapabilityCatalogV1:
        raise TypeError("catalog must be an exact CapabilityCatalogV1 record")
    if type(value.entries) is not tuple:
        raise TypeError("catalog.entries must be an exact tuple")
    seen_entries: set[int] = set()
    seen_nested: set[int] = set()
    operation_refs: set[str] = set()
    for index, entry in enumerate(value.entries):
        identity = id(entry)
        if identity in seen_entries:
            raise ValueError("catalog entry alias is not allowed")
        seen_entries.add(identity)
        _validate_entry(entry, f"catalog.entries[{index}]", seen_nested)
        operation_ref = entry.identity.operation_ref
        if operation_ref in operation_refs:
            raise ValueError(f"duplicate operation_ref {operation_ref!r}")
        operation_refs.add(operation_ref)


def _identity_document(identity: CapabilityIdentityV1) -> dict[str, str]:
    return {
        "artifact_route": identity.artifact_route,
        "capability": identity.capability,
        "operation_ref": identity.operation_ref,
        "target": identity.target,
    }


def _entry_document(entry: CapabilityCatalogEntryV1) -> dict[str, object]:
    return {
        "evidence_sha256": entry.evidence_sha256,
        "identity": _identity_document(entry.identity),
        "status": entry.status,
        "unsupported_reason": entry.unsupported_reason,
    }


def _canonical(document: object) -> str:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ) + "\n"


def dump_capability_catalog_v1(catalog: CapabilityCatalogV1) -> str:
    _validate_catalog(catalog)
    return _canonical({"entries": [_entry_document(entry) for entry in catalog.entries]})


def hash_capability_catalog_v1(catalog: CapabilityCatalogV1) -> str:
    return hashlib.sha256(dump_capability_catalog_v1(catalog).encode("ascii")).hexdigest()


def _entry_sha256(entry: CapabilityCatalogEntryV1) -> str:
    return hashlib.sha256(_canonical(_entry_document(entry)).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class CapabilityEvidenceV1:
    node_id: str
    identity: CapabilityIdentityV1
    catalog_sha256: str
    catalog_entry_sha256: str | None

    def __post_init__(self) -> None:
        _exact_string(self.node_id, "evidence.node_id", stable=True)
        _validate_identity(self.identity, "evidence.identity")
        if type(self.catalog_sha256) is not str or not _SHA256.fullmatch(self.catalog_sha256):
            raise ValueError("evidence.catalog_sha256 must be one lowercase SHA-256")
        if self.catalog_entry_sha256 is not None and (
            type(self.catalog_entry_sha256) is not str
            or not _SHA256.fullmatch(self.catalog_entry_sha256)
        ):
            raise ValueError("evidence.catalog_entry_sha256 must be None or lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class NodeCapabilityClassificationV1:
    node_id: str
    status: str
    unsupported_reason: str | None
    evidence: CapabilityEvidenceV1

    def __post_init__(self) -> None:
        _exact_string(self.node_id, "classification.node_id", stable=True)
        if type(self.evidence) is not CapabilityEvidenceV1:
            raise TypeError("classification.evidence must be exact CapabilityEvidenceV1")
        if self.evidence.node_id != self.node_id:
            raise ValueError("classification evidence node must match")
        if self.status not in _STATUSES or type(self.status) is not str:
            raise ValueError("classification.status is invalid")
        if self.status == UNSUPPORTED:
            if self.unsupported_reason not in _UNSUPPORTED_REASONS or type(self.unsupported_reason) is not str:
                raise ValueError("unsupported classification requires a reason")
        elif self.unsupported_reason is not None:
            raise ValueError("supported classification cannot have an unsupported reason")


@dataclass(frozen=True, slots=True)
class NamedCountV1:
    name: str
    count: int

    def __post_init__(self) -> None:
        _exact_string(self.name, "count.name")
        _count(self.count, "count.count")


@dataclass(frozen=True, slots=True)
class CapabilityStatusV1:
    name: str
    count: int

    def __post_init__(self) -> None:
        if type(self.name) is not str or self.name not in _STATUSES:
            raise ValueError("status count name is invalid")
        _count(self.count, "status count")


@dataclass(frozen=True, slots=True)
class ResourceParticipantsV1:
    resource_id: str
    reader_node_ids: tuple[str, ...]
    writer_node_ids: tuple[str, ...]
    has_host_reader: bool
    has_host_writer: bool

    def __post_init__(self) -> None:
        _exact_string(self.resource_id, "participants.resource_id", stable=True)
        for field, values in (("reader_node_ids", self.reader_node_ids),
                              ("writer_node_ids", self.writer_node_ids)):
            if type(values) is not tuple:
                raise TypeError(f"participants.{field} must be an exact tuple")
            seen: set[str] = set()
            for value in values:
                _exact_string(value, f"participants.{field} item", stable=True)
                if value in seen:
                    raise ValueError(f"participants.{field} must be duplicate-free")
                seen.add(value)
        if type(self.has_host_reader) is not bool or type(self.has_host_writer) is not bool:
            raise TypeError("HOST participant flags must be exact bools")


@dataclass(frozen=True, slots=True)
class ResolutionTelemetryV1:
    node_count: int
    resource_count: int
    edge_count: int
    stage_count: int
    nodes_per_stage: tuple[int, ...]
    reason_counts: tuple[NamedCountV1, ...]
    node_kind_counts: tuple[NamedCountV1, ...]
    status_counts: tuple[CapabilityStatusV1, ...]
    resource_participants: tuple[ResourceParticipantsV1, ...]
    legacy_candidate_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in ("node_count", "resource_count", "edge_count", "stage_count"):
            _count(getattr(self, field), f"telemetry.{field}")
        if type(self.nodes_per_stage) is not tuple or any(type(x) is not int or x < 1 for x in self.nodes_per_stage):
            raise TypeError("telemetry.nodes_per_stage must be an exact tuple of positive integers")
        expected_names = (
            (self.reason_counts, ("RAW", "WAR", "WAW", "EXPLICIT"), NamedCountV1),
            (self.node_kind_counts, ("COMPUTE", "RENDER", "HOST"), NamedCountV1),
            (self.status_counts, _STATUSES, CapabilityStatusV1),
        )
        for values, names, exact_type in expected_names:
            if type(values) is not tuple or tuple(type(x) for x in values) != (exact_type,) * len(names):
                raise TypeError("telemetry count vectors must contain exact records")
            if tuple(x.name for x in values) != names:
                raise ValueError("telemetry count vectors must have canonical names")
        if type(self.resource_participants) is not tuple or any(
            type(x) is not ResourceParticipantsV1 for x in self.resource_participants
        ):
            raise TypeError("telemetry.resource_participants must contain exact records")
        if type(self.legacy_candidate_ids) is not tuple:
            raise TypeError("telemetry.legacy_candidate_ids must be an exact tuple")
        seen: set[str] = set()
        for value in self.legacy_candidate_ids:
            _exact_string(value, "telemetry.legacy_candidate_ids item", stable=True)
            if value in seen:
                raise ValueError("legacy candidate ids must be duplicate-free")
            seen.add(value)
        if len(self.nodes_per_stage) != self.stage_count or sum(self.nodes_per_stage) != self.node_count:
            raise ValueError("stage counts must agree with node counts")
        if len(self.resource_participants) != self.resource_count:
            raise ValueError("resource participant count must agree")
        if sum(x.count for x in self.node_kind_counts) != self.node_count:
            raise ValueError("node kind counts must agree")
        if sum(x.count for x in self.status_counts) != self.node_count:
            raise ValueError("status counts must agree")


def _telemetry_document(value: ResolutionTelemetryV1) -> dict[str, object]:
    return {
        "edge_count": value.edge_count,
        "legacy_candidate_ids": list(value.legacy_candidate_ids),
        "node_count": value.node_count,
        "node_kind_counts": {x.name: x.count for x in value.node_kind_counts},
        "nodes_per_stage": list(value.nodes_per_stage),
        "reason_counts": {x.name: x.count for x in value.reason_counts},
        "resource_count": value.resource_count,
        "resource_participants": [
            {
                "has_host_reader": x.has_host_reader,
                "has_host_writer": x.has_host_writer,
                "reader_node_ids": list(x.reader_node_ids),
                "resource_id": x.resource_id,
                "writer_node_ids": list(x.writer_node_ids),
            }
            for x in value.resource_participants
        ],
        "stage_count": value.stage_count,
        "status_counts": {x.name: x.count for x in value.status_counts},
    }


def dump_resolution_telemetry_v1(value: ResolutionTelemetryV1) -> str:
    if type(value) is not ResolutionTelemetryV1:
        raise TypeError("telemetry must be an exact ResolutionTelemetryV1 record")
    value.__post_init__()
    return _canonical(_telemetry_document(value))


def hash_resolution_telemetry_v1(value: ResolutionTelemetryV1) -> str:
    return hashlib.sha256(dump_resolution_telemetry_v1(value).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class MalformedCapabilityEvidenceV1:
    catalog_sha256: str | None

    def __post_init__(self) -> None:
        if self.catalog_sha256 is not None and (
            type(self.catalog_sha256) is not str or not _SHA256.fullmatch(self.catalog_sha256)
        ):
            raise ValueError("malformed evidence hash is invalid")


class CapabilityClassificationErrorV1(ValueError):
    __slots__ = ("diagnostics", "evidence", "_locked")

    def __init__(self, diagnostic: ExecutionGraphDiagnosticV1,
                 evidence: MalformedCapabilityEvidenceV1) -> None:
        if type(diagnostic) is not ExecutionGraphDiagnosticV1 or diagnostic.code != "EG014":
            raise TypeError("classification error requires one exact EG014 diagnostic")
        if type(evidence) is not MalformedCapabilityEvidenceV1:
            raise TypeError("classification error evidence has wrong type")
        object.__setattr__(self, "diagnostics", (diagnostic,))
        object.__setattr__(self, "evidence", evidence)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
        elif getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen classification error")
        else:
            object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class CapabilityResolutionV1:
    catalog: CapabilityCatalogV1
    resolution: ResolutionV1
    classifications: tuple[NodeCapabilityClassificationV1, ...]
    diagnostics: tuple[ExecutionGraphDiagnosticV1, ...]
    telemetry: ResolutionTelemetryV1

    def __post_init__(self) -> None:
        if type(self.catalog) is not CapabilityCatalogV1:
            raise TypeError("result catalog has wrong type")
        if type(self.resolution) is not ResolutionV1:
            raise TypeError("result resolution has wrong type")
        if type(self.classifications) is not tuple or any(
            type(x) is not NodeCapabilityClassificationV1 for x in self.classifications
        ):
            raise TypeError("result classifications have wrong type")
        if type(self.diagnostics) is not tuple or any(
            type(x) is not ExecutionGraphDiagnosticV1 or x.code != "EG014" for x in self.diagnostics
        ):
            raise TypeError("result diagnostics have wrong type")
        if type(self.telemetry) is not ResolutionTelemetryV1:
            raise TypeError("result telemetry has wrong type")


def _catalog_or_eg014(catalog: object) -> tuple[CapabilityCatalogV1, str]:
    try:
        _validate_catalog(catalog)
        return catalog, hash_capability_catalog_v1(catalog)  # type: ignore[arg-type]
    except Exception as exc:
        if isinstance(exc, CapabilityClassificationErrorV1):
            raise
        diagnostic = ExecutionGraphDiagnosticV1(
            "EG014", "catalog", "malformed immutable capability catalog",
        )
        raise CapabilityClassificationErrorV1(
            diagnostic, MalformedCapabilityEvidenceV1(None),
        ) from exc


def _unknown_identity(operation_ref: str) -> CapabilityIdentityV1:
    return CapabilityIdentityV1(operation_ref, "unknown-capability", "unapproved-route", "unknown-target")


def classify_and_measure_execution_graph_v1(
    graph: ExecutionGraphV1,
    catalog: CapabilityCatalogV1,
    *,
    legacy_adaptation: object | None = None,
) -> CapabilityResolutionV1:
    """Resolve independently, then classify and summarize immutable declarations."""
    validate_execution_graph_v1(graph)
    exact_catalog, catalog_sha256 = _catalog_or_eg014(catalog)

    # Dependency shape is completely resolved before and independently of catalog use.
    resolution = resolve_execution_graph_v1(graph)
    by_operation = {entry.identity.operation_ref: entry for entry in exact_catalog.entries}
    classifications: list[NodeCapabilityClassificationV1] = []
    diagnostics: list[ExecutionGraphDiagnosticV1] = []
    for index, node in enumerate(graph.nodes):
        entry = by_operation.get(node.operation_ref)
        if entry is None:
            identity = _unknown_identity(node.operation_ref)
            status = UNSUPPORTED
            reason = UNKNOWN_CAPABILITY
            entry_hash = None
        else:
            identity = entry.identity
            status = entry.status
            reason = entry.unsupported_reason
            entry_hash = _entry_sha256(entry)
        evidence = CapabilityEvidenceV1(
            node.id, identity, catalog_sha256, entry_hash,
        )
        classifications.append(NodeCapabilityClassificationV1(node.id, status, reason, evidence))
        if status == UNSUPPORTED:
            diagnostics.append(ExecutionGraphDiagnosticV1(
                "EG014", f"graph.nodes[{index}].operation_ref",
                f"capability classification is UNSUPPORTED: {reason}",
            ))

    legacy_candidates: tuple[str, ...] = ()
    if legacy_adaptation is not None:
        from .execution_graph_legacy_adapter_v1 import LegacyAdaptationV1
        if type(legacy_adaptation) is not LegacyAdaptationV1:
            raise TypeError("legacy_adaptation must be an exact LegacyAdaptationV1 record")
        if legacy_adaptation.graph is not graph:
            raise ValueError("legacy adaptation must contain the same exact graph")
        legacy_candidates = legacy_adaptation.resident_candidates

    reason_counts = {name: 0 for name in ("RAW", "WAR", "WAW", "EXPLICIT")}
    for edge in resolution.edges:
        for reason in edge.reasons:
            reason_counts[reason.kind] += 1
    kind_counts = {name: 0 for name in ("COMPUTE", "RENDER", "HOST")}
    for node in graph.nodes:
        kind_counts[node.kind] += 1
    status_counts = {name: 0 for name in _STATUSES}
    for row in classifications:
        status_counts[row.status] += 1

    participants = []
    for resource in graph.resources:
        readers = tuple(node.id for node in graph.nodes for effect in node.effects
                        if effect.resource_id == resource.id and effect.mode in {"READ", "READ_WRITE"})
        writers = tuple(node.id for node in graph.nodes for effect in node.effects
                        if effect.resource_id == resource.id and effect.mode in {"WRITE", "READ_WRITE"})
        host_ids = {node.id for node in graph.nodes if node.kind == "HOST"}
        participants.append(ResourceParticipantsV1(
            resource.id, readers, writers,
            any(node_id in host_ids for node_id in readers),
            any(node_id in host_ids for node_id in writers),
        ))

    telemetry = ResolutionTelemetryV1(
        len(graph.nodes), len(graph.resources), len(resolution.edges), len(resolution.stages),
        tuple(len(stage.node_ids) for stage in resolution.stages),
        tuple(NamedCountV1(name, reason_counts[name]) for name in ("RAW", "WAR", "WAW", "EXPLICIT")),
        tuple(NamedCountV1(name, kind_counts[name]) for name in ("COMPUTE", "RENDER", "HOST")),
        tuple(CapabilityStatusV1(name, status_counts[name]) for name in _STATUSES),
        tuple(participants), legacy_candidates,
    )
    return CapabilityResolutionV1(
        exact_catalog, resolution, tuple(classifications), tuple(diagnostics), telemetry,
    )


def _s4_entry(operation_ref: str, capability: str, route: str, target: str,
              status: str, reason: str | None, evidence: str) -> CapabilityCatalogEntryV1:
    return CapabilityCatalogEntryV1(
        CapabilityIdentityV1(operation_ref, capability, route, target),
        status, reason, evidence,
    )


# Exact private S4 classification snapshot.  Hashes bind separately reviewed local
# evidence identities; they are substitution-integrity values, not provenance.
S4_CAPABILITY_CATALOG_V1 = CapabilityCatalogV1((
    _s4_entry("s4/reduce-v1", "reduce_region_unordered_v1", "reduce-v1-direct", "headless", HEADLESS_EXECUTABLE, None, "01111cd49d74e3fc67ed48792edfa5052c8fc5fdfc62cb1364de4ed5d32b2a61"),
    _s4_entry("s4/scan-v1", "scan_region_u32_add_v1", "scan-v1-direct", "headless", HEADLESS_EXECUTABLE, None, "00174c1c8d16fe65d882e68a2adb4592410d9474ef5fb0a34fbd2be6c2d7ac8d"),
    _s4_entry("s4/compact-v1", "compact_region_u32_nonzero_v1", "compact-v1-direct", "headless", HEADLESS_EXECUTABLE, None, "8463b69101e57885cc2721d51a7658543435118bf599708830ac538fbfd28720"),
    _s4_entry("s4/segmented-reduce-v1", "segmented_reduce_csr_f64_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None, "b0b829108f38fb82f21434dc2d3144f4e98690a07599af3dbf363529ce9e533f"),
    _s4_entry("s4/scratch-v1", "scratch_workgroup_u32x256_serial_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None, "dc76bdc9568ca97871fd66c1d777f4315279fa2fe9ec9b91bc397828913df516"),
    _s4_entry("s4/execution-scope-v1", "execution_scope_ir_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None, "279280370039ff86d0d7de264985198208724d201350858e37b529c04e57a568"),
    _s4_entry("s4/synchronization-v1", "synchronization_cooperative_histogram_v1", "contract-only", "headless", HEADLESS_CONTRACT_ONLY, None, "8da0b4bef5535ecf63a12ccc0d01be2b7fd7b58da96e1225991e68b5b9f2ca1c"),
    _s4_entry("s4/segmented-reduce-v1/f64-metal", "segmented_reduce_csr_f64_v1", "metal", "metal-f64", UNSUPPORTED, TARGET_UNSUPPORTED, "b0b829108f38fb82f21434dc2d3144f4e98690a07599af3dbf363529ce9e533f"),
))
