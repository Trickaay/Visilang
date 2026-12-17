"""TensorIR-v1 Slice 13 static ExecutionGraph and ResourceModel alias join.

This module records a declaration-complete HOST/COMPUTE graph.  Capability facts
are companion evidence only: no node dispatches a backend and COMPUTE never means
MLX execution.  Physical snapshots are deterministic headless recording facts,
not forged MLX allocations, native handles, residency, or performance evidence.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import json

from .execution_graph_capabilities_v1 import (
    HEADLESS_CONTRACT_ONLY, HEADLESS_EXECUTABLE, UNSUPPORTED,
)
from .execution_graph_resolver_v1 import ResolutionV1, resolve_execution_graph_v1
from .execution_graph_v1 import (
    EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1, SCHEMA_V1,
    validate_execution_graph_v1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_execution_graph_v1 import (
    AliasDependencyReasonV1, ResourceModelDependencyEdgeV1,
    ResourceModelExecutionGraphResolutionV1,
    resolve_resource_model_execution_graph_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)
from .tensor_ir_v1 import (
    TensorConstantV1, TensorIRDiagnosticV1, TensorOperationV1, TensorParameterV1,
    TensorValueIdV1,
)
from .tensor_mlx_source_v1 import (
    TensorMLXSourceArtifactV1, dump_tensor_mlx_source_artifact_v1,
    validate_tensor_mlx_source_artifact_v1,
)
from .tensor_resource_projection_v1 import (
    TensorResourceProjectionResultV1, dump_tensor_resource_projection_v1,
    validate_tensor_resource_projection_v1,
)
from .tensor_router_v1 import (
    SupportedTensorRouteV1, TensorCapabilityCatalogV1, UnsupportedTensorRouteV1,
    dump_tensor_capability_catalog_v1, dump_tensor_route_result_v1,
)
from .tensor_shapes_v1 import BoundTensorProgramV1, dump_bound_tensor_program_v1

TENSOR_EXECUTION_GRAPH_SCHEMA_V1 = "relativity.tensor-execution-graph-projection/v1"
HEADLESS_RECORDING_ONLY = "HEADLESS_RECORDING_ONLY"
HEADLESS_NOT_EXECUTED = "HEADLESS_NOT_EXECUTED"
_NONCLAIMS = (
    "NO_MLX_EXECUTION", "NO_MODEL_RUNTIME", "NO_NATIVE_EXECUTION",
    "NO_PERFORMANCE", "NO_UMA", "NO_ZERO_COPY",
)
_ADAPTER_ID = "tensor-execution-graph-v1"


@dataclass(frozen=True, slots=True)
class TensorGraphValueMapV1:
    value_id: TensorValueIdV1
    tensor_resource_id: str
    producer_node_id: str
    host_input_resource_id: str | None
    host_export_resource_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TensorGraphCapabilityRowV1:
    node_id: str
    role: str
    capability_status: str
    route_status: str


@dataclass(frozen=True, slots=True)
class TensorExecutionGraphProjectionV1:
    schema: str
    module_sha256: str
    program_sha256: str
    resource_projection_sha256: str
    source_artifact_sha256: str | None
    route_decision_sha256: str
    graph: ExecutionGraphV1
    resolution: ResolutionV1
    node_value_map: tuple[TensorGraphValueMapV1, ...]
    capability_rows: tuple[TensorGraphCapabilityRowV1, ...]
    resource_model_descriptors: tuple[LogicalResourceDescriptorV1, ...]
    physical_bindings: tuple[PhysicalBindingSnapshotV1, ...]
    planned_unmaterialized_resource_ids: tuple[str, ...]
    resource_model_alias_resolution: ResourceModelExecutionGraphResolutionV1
    nonclaims: tuple[str, ...]


class TensorExecutionGraphErrorV1(ValueError):
    """Atomic TIR015 carrier; no partial graph is returned."""

    def __init__(self, message: str):
        self.diagnostics = (TensorIRDiagnosticV1("TIR015", message),)
        super().__init__(f"TIR015: {message}")


def _fail(message: str) -> None:
    raise TensorExecutionGraphErrorV1(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clone_descriptor(value: LogicalResourceDescriptorV1) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(
        value.resource_id, value.debug_name, value.dtype, tuple(value.shape), value.layout,
        value.access_capability, tuple(value.permitted_domains), value.lifetime,
        DeclarationOriginV1(value.origin.kind, value.origin.source_id,
                            value.origin.line, value.origin.column),
        ProvenanceReferenceV1(value.provenance.kind, value.provenance.reference),
    )


def _clone_snapshot(value: PhysicalBindingSnapshotV1) -> PhysicalBindingSnapshotV1:
    handle = value.handle_reference
    return PhysicalBindingSnapshotV1(
        value.allocation_id, value.generation, value.adapter_id, value.adapter_kind,
        value.requested_capacity_bytes, value.storage_mode, value.visibility,
        value.release_ownership, value.requested_alignment,
        value.adapter_required_alignment,
        None if handle is None else OpaqueHandleReferenceV1(
            handle.adapter_id, handle.namespace, handle.token),
        tuple(type(item)(item.kind, item.value) for item in value.adapter_evidence),
        tuple(BindingV1(item.resource_id, item.offset_bytes, item.length_bytes,
                        item.alias_group_id, item.alias_root_resource_id,
                        item.view_parent_resource_id) for item in value.bindings),
    )


def _host_resource_id(kind: str, module_sha: str, name: str, ordinal: int | None = None) -> str:
    if ordinal is None:
        return f"tensor-host-{kind}:{module_sha}:{name}"
    return f"tensor-host-{kind}:{module_sha}:{ordinal}:{name}"


def _host_descriptor(resource_id: str, nbytes: int, access: AccessCapabilityV1,
                     source_id: str, kind: str) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, DTypeV1.U8, (nbytes,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, access,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU), LifetimeV1.GRAPH,
        DeclarationOriginV1(kind, source_id, 1, None),
        ProvenanceReferenceV1("tensor-canonical-host-bytes/v1", resource_id),
    )


def _recording_snapshot(resource_id: str, nbytes: int, ordinal: int) -> PhysicalBindingSnapshotV1:
    binding = BindingV1(resource_id, 0, nbytes, None, None, None)
    if nbytes == 0:
        return PhysicalBindingSnapshotV1(
            None, None, None, None, 0, None, None, None, 1, 1, None, (), (binding,))
    allocation = f"tensor-graph-recording-allocation:{ordinal}:{resource_id}"
    return PhysicalBindingSnapshotV1(
        allocation, ordinal + 1, _ADAPTER_ID, AdapterKindV1.RECORDING_BYTES,
        nbytes, StorageModeV1.HOST, VisibilityV1.CPU_GPU,
        ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
        OpaqueHandleReferenceV1(
            _ADAPTER_ID, "headless-recording-buffer",
            f"tensor-graph-recording-handle:{ordinal}:{resource_id}"),
        (), (binding,),
    )


def _validate_inputs(program: object, oracle: object, projection: object,
                     catalog: object, route: object,
                     source: object | None) -> tuple[BoundTensorProgramV1, TensorResourceProjectionResultV1,
                                                     SupportedTensorRouteV1 | UnsupportedTensorRouteV1,
                                                     TensorMLXSourceArtifactV1 | None]:
    if type(program) is not BoundTensorProgramV1:
        _fail("bound program must be exact BoundTensorProgramV1")
    try:
        program_bytes = dump_bound_tensor_program_v1(program)
    except Exception:
        _fail("bound program is stale, mutable, subclassed, aliased, or malformed")
    if _sha(program.original_module_canonical_bytes) != program.module_sha256:
        _fail("bound module identity is stale")
    if type(projection) is not TensorResourceProjectionResultV1:
        _fail("resource projection must be exact TensorResourceProjectionResultV1")
    if validate_tensor_resource_projection_v1(program, oracle, projection):
        _fail("resource projection is not authoritative for the exact program/oracle")
    try:
        projection_bytes = dump_tensor_resource_projection_v1(projection)
    except Exception:
        _fail("resource projection is stale, mutable, subclassed, aliased, or malformed")
    if projection.module_sha256 != program.module_sha256 or projection.program_sha256 != _sha(program_bytes):
        _fail("resource projection module/program identity is stale")
    declarations = program.bound_module.parameters + program.bound_module.constants + program.bound_module.operations
    if (len(projection.rows) != len(declarations)
            or tuple(row.value_id.value for row in projection.rows)
               != tuple(item.id.value for item in declarations)
            or len({row.resource_id for row in projection.rows}) != len(projection.rows)
            or projection.ordered_result_ids != tuple(item.value_id for item in program.bound_module.results)):
        _fail("resource projection values, resources, or ordered results are stale")
    for declaration, row in zip(declarations, projection.rows):
        if (row.module_sha256 != projection.module_sha256
                or row.program_sha256 != projection.program_sha256
                or row.artifact_sha256 != projection.artifact_sha256
                or row.descriptor.resource_id != row.resource_id
                or row.descriptor.dtype is not DTypeV1.U8
                or row.descriptor.shape != (row.tensor_nbytes,)):
            _fail("resource projection row identity or U8 descriptor is stale")
    if type(route) not in (SupportedTensorRouteV1, UnsupportedTensorRouteV1):
        _fail("route decision must be an exact supported or unsupported result")
    if type(catalog) is not TensorCapabilityCatalogV1:
        _fail("capability catalog must be exact TensorCapabilityCatalogV1")
    try:
        catalog_bytes = dump_tensor_capability_catalog_v1(catalog)
        dump_tensor_route_result_v1(route)
    except Exception:
        _fail("route decision is stale, mutable, subclassed, aliased, or malformed")
    if route.module_sha256 != program.module_sha256 or route.program_sha256 != _sha(program_bytes):
        _fail("route decision module/program identity is stale")
    if route.catalog_sha256 != _sha(catalog_bytes):
        _fail("route decision capability catalog identity is stale")
    exact_source = None
    if source is not None:
        if type(source) is not TensorMLXSourceArtifactV1:
            _fail("source artifact must be exact TensorMLXSourceArtifactV1")
        if type(route) is not SupportedTensorRouteV1:
            _fail("unsupported route cannot bind a source artifact")
        if source.capability_decision != route:
            _fail("source artifact route decision is stale")
        if not validate_tensor_mlx_source_artifact_v1(
                program.bound_module, program, catalog, route, source):
            _fail("source artifact is not authoritative for exact program/catalog/route")
        exact_source = source
    return program, projection, route, exact_source


def _compute_status(route: SupportedTensorRouteV1 | UnsupportedTensorRouteV1,
                    operation_name: str, projection_row: object) -> str:
    if type(route) is UnsupportedTensorRouteV1:
        return UNSUPPORTED
    if route.selected_route in {"STDLIB_REFERENCE", "STDLIB_REFERENCE_FALLBACK"}:
        if ((route.artifact is not None
             and operation_name in route.artifact.omitted_operation_ids)
                or getattr(projection_row, "binding_status", None).value
                   == "PLANNED_UNMATERIALIZED"):
            return HEADLESS_NOT_EXECUTED
        return HEADLESS_EXECUTABLE
    if route.selected_route == "MLX":
        return HEADLESS_CONTRACT_ONLY
    return UNSUPPORTED


def _origin(declaration: object, kind: str) -> Origin:
    source = declaration.origin
    return Origin(kind, source.source_id, source.line, source.column)


def _derive(program: BoundTensorProgramV1, projection: TensorResourceProjectionResultV1,
            route: SupportedTensorRouteV1 | UnsupportedTensorRouteV1,
            source: TensorMLXSourceArtifactV1 | None) -> TensorExecutionGraphProjectionV1:
    module = program.bound_module
    rows = projection.rows
    row_by_name = {row.value_id.value: row for row in rows}
    input_declarations = module.parameters + module.constants
    output_names = tuple(item.value_id.value for item in module.results)

    input_resource_ids = {
        item.id.value: _host_resource_id("input", program.module_sha256, item.id.value)
        for item in input_declarations
    }
    export_resource_ids: dict[str, list[str]] = {name: [] for name in row_by_name}
    ordered_exports = []
    for ordinal, name in enumerate(output_names):
        resource_id = _host_resource_id("export", program.module_sha256, name, ordinal)
        export_resource_ids[name].append(resource_id)
        ordered_exports.append(resource_id)

    graph_resources = [
        ResourceDeclV1(row.resource_id, row.value_id.value,
                       Origin("TENSOR_U8_RESOURCE", module.origin.source_id,
                              module.origin.line, module.origin.column))
        for row in rows
    ]
    graph_resources.extend(
        ResourceDeclV1(input_resource_ids[item.id.value], item.id.value,
                       _origin(item, "TENSOR_CANONICAL_HOST_INPUT"))
        for item in input_declarations
    )
    for ordinal, result in enumerate(module.results):
        declaration = next(item for item in module.operations if item.id == result.value_id)
        graph_resources.append(ResourceDeclV1(
            ordered_exports[ordinal], result.value_id.value,
            _origin(declaration, "TENSOR_CANONICAL_HOST_EXPORT")))

    nodes: list[NodeV1] = []
    capabilities: list[TensorGraphCapabilityRowV1] = []
    producer: dict[str, str] = {}
    route_status = f"{route.selected_route}:{route.reason_code}"
    for declaration in input_declarations:
        name = declaration.id.value
        node_id = f"tensor-prep:{name}"
        nodes.append(NodeV1(
            node_id, f"Prepare {name}", "HOST", "tensor/v1/HOST_PREPARE",
            (EffectV1(input_resource_ids[name], "READ"),
             EffectV1(row_by_name[name].resource_id, "WRITE")),
            (), None, _origin(declaration, "TENSOR_HOST_PREPARE")))
        capabilities.append(TensorGraphCapabilityRowV1(
            node_id, "PREPARE", HEADLESS_RECORDING_ONLY, route_status))
        producer[name] = node_id

    for operation in module.operations:
        name = operation.id.value
        node_id = f"tensor-op:{name}"
        operand_names = tuple(dict.fromkeys(item.value for item in operation.operands))
        dependencies = tuple(dict.fromkeys(producer[item] for item in operand_names))
        effects = tuple(EffectV1(row_by_name[item].resource_id, "READ")
                        for item in operand_names) + (
                            EffectV1(row_by_name[name].resource_id, "WRITE"),)
        nodes.append(NodeV1(
            node_id, name, "COMPUTE", f"tensor/v1/{operation.opcode.value}",
            effects, dependencies, None, _origin(operation, "TENSOR_COMPUTE")))
        capabilities.append(TensorGraphCapabilityRowV1(
            node_id, "COMPUTE", _compute_status(route, name, row_by_name[name]), route_status))
        producer[name] = node_id

    for ordinal, result in enumerate(module.results):
        name = result.value_id.value
        declaration = next(item for item in module.operations if item.id == result.value_id)
        node_id = f"tensor-export:{ordinal}:{name}"
        nodes.append(NodeV1(
            node_id, f"Export {name}", "HOST", "tensor/v1/HOST_EXPORT",
            (EffectV1(row_by_name[name].resource_id, "READ"),
             EffectV1(ordered_exports[ordinal], "WRITE")),
            (producer[name],), None, _origin(declaration, "TENSOR_HOST_EXPORT")))
        capabilities.append(TensorGraphCapabilityRowV1(
            node_id, "EXPORT", HEADLESS_RECORDING_ONLY, route_status))

    graph = ExecutionGraphV1(SCHEMA_V1, tuple(graph_resources), tuple(nodes))
    validate_execution_graph_v1(graph)
    resolution = resolve_execution_graph_v1(graph)

    descriptors: list[LogicalResourceDescriptorV1] = []
    snapshots: list[PhysicalBindingSnapshotV1] = []
    for ordinal, row in enumerate(rows):
        descriptors.append(_clone_descriptor(row.descriptor))
        if row.binding is not None:
            snapshots.append(_clone_snapshot(row.binding))
    base = len(rows)
    for index, declaration in enumerate(input_declarations):
        row = row_by_name[declaration.id.value]
        resource_id = input_resource_ids[declaration.id.value]
        descriptors.append(_host_descriptor(
            resource_id, row.tensor_nbytes, AccessCapabilityV1.READ,
            declaration.origin.source_id, "TENSOR_CANONICAL_HOST_INPUT"))
        snapshots.append(_recording_snapshot(resource_id, row.tensor_nbytes, base + index))
    base += len(input_declarations)
    for ordinal, result in enumerate(module.results):
        row = row_by_name[result.value_id.value]
        resource_id = ordered_exports[ordinal]
        declaration = next(item for item in module.operations if item.id == result.value_id)
        descriptors.append(_host_descriptor(
            resource_id, row.tensor_nbytes, AccessCapabilityV1.WRITE,
            declaration.origin.source_id, "TENSOR_CANONICAL_HOST_EXPORT"))
        snapshots.append(_recording_snapshot(resource_id, row.tensor_nbytes, base + ordinal))
    exact_descriptors = tuple(descriptors)
    exact_snapshots = tuple(snapshots)
    planned_unmaterialized = tuple(row.resource_id for row in rows if row.binding is None)
    alias_resolution = _resolve_materialized_aliases(
        graph, resolution, exact_descriptors, exact_snapshots, planned_unmaterialized)

    maps = tuple(TensorGraphValueMapV1(
        TensorValueIdV1(row.value_id.value), row.resource_id, producer[row.value_id.value],
        input_resource_ids.get(row.value_id.value),
        tuple(export_resource_ids[row.value_id.value])) for row in rows)
    source_sha = None if source is None else _sha(dump_tensor_mlx_source_artifact_v1(source))
    return TensorExecutionGraphProjectionV1(
        TENSOR_EXECUTION_GRAPH_SCHEMA_V1, program.module_sha256,
        _sha(dump_bound_tensor_program_v1(program)),
        _sha(dump_tensor_resource_projection_v1(projection)), source_sha,
        _sha(dump_tensor_route_result_v1(route)), graph, resolution, maps,
        tuple(capabilities), exact_descriptors, exact_snapshots, planned_unmaterialized,
        alias_resolution,
        _NONCLAIMS,
    )


def _resolve_materialized_aliases(graph, resolution, descriptors, snapshots, planned):
    if not planned:
        return resolve_resource_model_execution_graph_v1(graph, descriptors, snapshots)
    planned_set = frozenset(planned)
    materialized_descriptors = tuple(
        descriptor for descriptor in descriptors
        if descriptor.resource_id not in planned_set)
    materialized_graph = ExecutionGraphV1(
        graph.schema,
        tuple(resource for resource in graph.resources if resource.id not in planned_set),
        tuple(replace(node, effects=tuple(
            effect for effect in node.effects if effect.resource_id not in planned_set))
              for node in graph.nodes),
    )
    joined = resolve_resource_model_execution_graph_v1(
        materialized_graph, materialized_descriptors, snapshots)
    aliases = {
        (edge.source_id, edge.destination_id): tuple(
            reason for reason in edge.reasons if type(reason) is AliasDependencyReasonV1)
        for edge in joined.edges
        if any(type(reason) is AliasDependencyReasonV1 for reason in edge.reasons)
    }
    if not aliases:
        return ResourceModelExecutionGraphResolutionV1(
            resolution.edges, resolution.stages, (), ())
    base = {(edge.source_id, edge.destination_id): edge for edge in resolution.edges}
    positions = {node.id: index for index, node in enumerate(graph.nodes)}
    edges = []
    for pair in sorted(set(base) | set(aliases),
                       key=lambda item: (positions[item[1]], positions[item[0]])):
        if pair not in aliases:
            edges.append(base[pair])
            continue
        base_reasons = () if pair not in base else base[pair].reasons
        edges.append(ResourceModelDependencyEdgeV1(
            pair[0], pair[1], base_reasons + aliases[pair]))
    return ResourceModelExecutionGraphResolutionV1(
        tuple(edges), joined.stages, (), ())


def derive_tensor_execution_graph_v1(
    bound_program: object, oracle_result: object, resource_projection: object,
    capability_catalog: object, route_decision: object,
    source_artifact: object | None = None,
) -> TensorExecutionGraphProjectionV1:
    """Derive the complete static graph and exact baseline ResourceModel join."""
    try:
        program, projection, route, source = _validate_inputs(
            bound_program, oracle_result, resource_projection, capability_catalog,
            route_decision, source_artifact)
        return _derive(program, projection, route, source)
    except TensorExecutionGraphErrorV1:
        raise
    except Exception as exc:
        _fail(f"tensor execution graph derivation failed closed: {type(exc).__name__}")


def _exact_equal_owned(candidate: object, expected: object,
                       seen: set[int]) -> bool:
    if type(candidate) is not type(expected):
        return False
    if is_dataclass(expected) and not isinstance(expected, type):
        identity = id(candidate)
        if identity in seen:
            return False
        seen.add(identity)
        return all(_exact_equal_owned(getattr(candidate, field.name),
                                      getattr(expected, field.name), seen)
                   for field in fields(expected))
    if type(expected) is tuple:
        return len(candidate) == len(expected) and all(
            _exact_equal_owned(left, right, seen)
            for left, right in zip(candidate, expected))
    if isinstance(expected, Enum):
        return candidate is expected
    return candidate == expected


def validate_tensor_execution_graph_projection_v1(
    bound_program: object, oracle_result: object, resource_projection: object,
    capability_catalog: object, route_decision: object,
    source_artifact: object | None, candidate: object,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Independently reconstruct every Slice-13 fact and reject all stale trees."""
    try:
        program, projection, route, source = _validate_inputs(
            bound_program, oracle_result, resource_projection, capability_catalog,
            route_decision, source_artifact)
        expected = _derive(program, projection, route, source)
        if not _exact_equal_owned(candidate, expected, set()):
            return (TensorIRDiagnosticV1(
                "TIR015", "tensor graph projection is stale, mutable, subclassed, aliased, or noncanonical"),)
        return ()
    except TensorExecutionGraphErrorV1 as exc:
        return exc.diagnostics
    except Exception as exc:
        return (TensorIRDiagnosticV1(
            "TIR015", f"tensor graph validation failed closed: {type(exc).__name__}"),)


def resolve_tensor_execution_graph_aliases_v1(
    projection: object, descriptors: object, snapshots: object,
) -> ResourceModelExecutionGraphResolutionV1:
    """Re-resolve an explicit physical mutant; never hide or synthesize alias reasons."""
    if type(projection) is not TensorExecutionGraphProjectionV1:
        _fail("alias join requires exact TensorExecutionGraphProjectionV1")
    if type(descriptors) is not tuple or type(snapshots) is not tuple:
        _fail("alias join descriptors and snapshots must be exact tuples")
    try:
        return _resolve_materialized_aliases(
            projection.graph, projection.resolution, descriptors, snapshots,
            projection.planned_unmaterialized_resource_ids)
    except Exception as exc:
        if isinstance(exc, TensorExecutionGraphErrorV1):
            raise
        raise


def _plain(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    if type(value) is bytes:
        return {"bytes_hex": value.hex()}
    if type(value) in (str, int, bool) or value is None:
        return value
    raise TypeError(f"noncanonical tensor graph value: {type(value).__name__}")


def dump_tensor_execution_graph_projection_v1(value: object) -> bytes:
    """Return canonical compact ASCII bytes with one trailing LF."""
    if type(value) is not TensorExecutionGraphProjectionV1:
        _fail("dump requires exact TensorExecutionGraphProjectionV1")
    # Constructor invariants of protected contracts plus an owned-tree pass close
    # mutable/subclass/alias substitutions before serialization.
    validate_execution_graph_v1(value.graph)
    if not _exact_equal_owned(value, value, set()):
        _fail("dump requires an exact immutable nonaliased projection tree")
    return json.dumps(_plain(value), ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


__all__ = (
    "HEADLESS_CONTRACT_ONLY", "HEADLESS_EXECUTABLE", "HEADLESS_NOT_EXECUTED",
    "HEADLESS_RECORDING_ONLY", "TENSOR_EXECUTION_GRAPH_SCHEMA_V1", "UNSUPPORTED",
    "TensorExecutionGraphErrorV1", "TensorExecutionGraphProjectionV1",
    "TensorGraphCapabilityRowV1", "TensorGraphValueMapV1",
    "derive_tensor_execution_graph_v1", "dump_tensor_execution_graph_projection_v1",
    "resolve_tensor_execution_graph_aliases_v1",
    "validate_tensor_execution_graph_projection_v1",
)
