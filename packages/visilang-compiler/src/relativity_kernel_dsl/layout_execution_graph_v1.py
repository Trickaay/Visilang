"""LayoutIR-v1 Slice 8 derived physical ExecutionGraph evidence.

This module derives a separate immutable PACK -> COMPUTE -> UNPACK graph and
static contract evidence.  It does not mutate TypedIR or a logical graph, and it
contains no executor, dispatch, allocation, native-runtime, or performance seam.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import json

from . import _ir_model as M
from ._ir_dump import dump_module as dump_typed_ir_module
from .execution_graph_capabilities_v1 import HEADLESS_CONTRACT_ONLY
from .execution_graph_v1 import (
    EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1, SCHEMA_V1,
    dump_execution_graph_v1, validate_execution_graph_v1,
)
from .layout_ir_v1 import LayoutIRDiagnosticV1, LayoutIRModuleV1, ResolvedLayoutDomainsV1
from .layout_physical_plan_v1 import PhysicalLayoutPlanV1
from .layout_resource_projection_v1 import (
    LayoutResourceProjectionErrorV1, LayoutResourceProjectionResultV1,
    project_layout_resources_v1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_execution_graph_v1 import (
    ResourceModelExecutionGraphResolutionV1,
    dump_resource_model_execution_graph_resolution_v1,
    resolve_resource_model_execution_graph_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)

_SCHEMA = "relativity.derived-layout-graph/v1"
_ROLES = ("PACK", "COMPUTE", "UNPACK")
_NODE_IDS = ("layout_pack", "layout_compute", "layout_unpack")


@dataclass(frozen=True, slots=True)
class LayoutGraphNodeEvidenceV1:
    node_id: str
    role: str
    capability_status: str
    zero_runtime_operation: bool


@dataclass(frozen=True, slots=True)
class DerivedLayoutGraphV1:
    schema: str
    entry_id: M.EntryId
    typed_ir_sha256: str
    physical_plan_identity: str
    graph: ExecutionGraphV1
    resolution: ResourceModelExecutionGraphResolutionV1
    node_evidence: tuple[LayoutGraphNodeEvidenceV1, ...]


class LayoutExecutionGraphErrorV1(ValueError):
    """Fail-closed Slice-8 diagnostic carrier; no partial graph is returned."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _fail(code: str, message: str) -> None:
    raise LayoutExecutionGraphErrorV1((LayoutIRDiagnosticV1(code, message),))


def _mode(mode: M.AccessMode) -> str:
    try:
        return {
            M.AccessMode.READ: "READ",
            M.AccessMode.WRITE: "WRITE",
            M.AccessMode.READWRITE: "READ_WRITE",
        }[mode]
    except Exception:
        _fail("LAY011", "physical effect mode is malformed")


def _writes(mode: M.AccessMode) -> bool:
    return mode in (M.AccessMode.WRITE, M.AccessMode.READWRITE)


def _host_input(resource_id: M.ResourceId) -> str:
    return f"logical-host:{resource_id.value}:v0"


def _host_output(resource_id: M.ResourceId) -> str:
    return f"logical-host:{resource_id.value}:v1"


def _exact_equal(candidate: object, expected: object) -> bool:
    """Exact recursive equality that rejects bool/int and subclass confusion."""
    if type(candidate) is not type(expected):
        return False
    if is_dataclass(expected):
        return all(_exact_equal(getattr(candidate, field.name), getattr(expected, field.name))
                   for field in fields(expected))
    if type(expected) is tuple:
        return len(candidate) == len(expected) and all(  # type: ignore[arg-type]
            _exact_equal(left, right) for left, right in zip(candidate, expected)  # type: ignore[arg-type]
        )
    if isinstance(expected, Enum):
        return candidate is expected
    return candidate == expected


def _validate_projection_candidate(
    candidate: object, expected: LayoutResourceProjectionResultV1,
) -> LayoutResourceProjectionResultV1:
    if type(candidate) is not LayoutResourceProjectionResultV1:
        _fail("LAY011", "projection must be exact LayoutResourceProjectionResultV1")
    try:
        validate_physical_binding_snapshots_v1(
            candidate.logical_descriptors, candidate.physical_bindings)
    except Exception:
        _fail("LAY016", "supplied ResourceModel descriptors or bindings are malformed")
    if not _exact_equal(candidate.logical_descriptors, expected.logical_descriptors) or not _exact_equal(
            candidate.physical_bindings, expected.physical_bindings):
        _fail("LAY016", "supplied ResourceModel descriptors or bindings are stale")
    if not _exact_equal(candidate, expected):
        _fail("LAY011", "supplied physical effect projection is stale or forged")
    return candidate


def _canonical_descriptors_and_bindings(
    plan: PhysicalLayoutPlanV1,
    projection: LayoutResourceProjectionResultV1,
) -> tuple[tuple[LogicalResourceDescriptorV1, ...], tuple[PhysicalBindingSnapshotV1, ...]]:
    access_by_id = {access.resource_id: access for access in plan.accesses}
    logical_modes = {effect.resource: effect.mode for effect in projection.logical_effects}
    descriptors: list[LogicalResourceDescriptorV1] = []
    bindings: list[PhysicalBindingSnapshotV1] = []

    def add(resource_id: str, capacity: int, capability: AccessCapabilityV1) -> None:
        descriptors.append(LogicalResourceDescriptorV1(
            resource_id, resource_id, DTypeV1.U8, (capacity,),
            LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, capability,
            (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY), LifetimeV1.GRAPH,
            DeclarationOriginV1("LAYOUT_CANONICAL_HOST", "layout-slice8", 1, None),
            ProvenanceReferenceV1("layout-canonical-host/v1", resource_id),
        ))
        binding = BindingV1(resource_id, 0, capacity, None, None, None)
        if capacity == 0:
            bindings.append(PhysicalBindingSnapshotV1(
                None, None, None, None, 0, None, None, None, 1, 1, None, (), (binding,)))
        else:
            allocation = f"layout-host-allocation:{resource_id}"
            bindings.append(PhysicalBindingSnapshotV1(
                allocation, 1, "layout-execution-graph-v1", AdapterKindV1.RECORDING_BYTES,
                capacity, StorageModeV1.HOST, VisibilityV1.CPU_GPU,
                ReleaseOwnershipV1.ARENA_OWNED, 1, 1,
                OpaqueHandleReferenceV1("layout-execution-graph-v1", "recording-buffer", allocation),
                (), (binding,),
            ))

    for access in plan.accesses:
        add(_host_input(access.resource_id), access.logical_extent * access.slot_size,
            AccessCapabilityV1.READ)
    for effect in projection.logical_effects:
        if _writes(effect.mode):
            access = access_by_id[effect.resource]
            add(_host_output(effect.resource), access.logical_extent * access.slot_size,
                AccessCapabilityV1.WRITE)
    return tuple(descriptors) + projection.logical_descriptors, tuple(bindings) + projection.physical_bindings


def _derive(
    module: M.IRModule,
    entry_id: M.EntryId,
    plan: PhysicalLayoutPlanV1,
    projection: LayoutResourceProjectionResultV1,
) -> DerivedLayoutGraphV1:
    entry = next(item for item in module.entries if item.id == entry_id)
    input_ids = tuple(_host_input(access.resource_id) for access in plan.accesses)
    output_effects = tuple(effect for effect in projection.logical_effects if _writes(effect.mode))
    output_ids = tuple(_host_output(effect.resource) for effect in output_effects)
    physical_ids = tuple(buffer.id for buffer in plan.buffers)
    source_id = module.source_id

    resources = (
        tuple(ResourceDeclV1(resource_id, resource_id,
                             Origin("LAYOUT_CANONICAL_HOST", source_id, 1, None))
              for resource_id in input_ids + output_ids)
        + tuple(ResourceDeclV1(buffer.id, buffer.id,
                               Origin("LAYOUT_PHYSICAL_BUFFER", source_id, 1, None))
                for buffer in plan.buffers)
    )
    pack_effects = (
        tuple(EffectV1(resource_id, "READ") for resource_id in input_ids)
        + tuple(EffectV1(resource_id, "WRITE") for resource_id in physical_ids)
    )
    compute_effects = tuple(EffectV1(effect.buffer_id, _mode(effect.mode))
                            for effect in projection.physical_effects)
    access_by_id = {access.resource_id: access for access in plan.accesses}
    unpack_effects: list[EffectV1] = []
    seen_unpack: set[str] = set()
    for effect in output_effects:
        access = access_by_id[effect.resource]
        for resource_id in (
            access.buffer_id,
            None if access.permutation is None else access.permutation.physical_to_logical_buffer_id,
        ):
            if resource_id is not None and resource_id not in seen_unpack:
                unpack_effects.append(EffectV1(resource_id, "READ"))
                seen_unpack.add(resource_id)
    unpack_effects.extend(EffectV1(_host_output(effect.resource), "WRITE")
                          for effect in output_effects)
    graph = ExecutionGraphV1(SCHEMA_V1, resources, (
        NodeV1("layout_pack", "Layout Pack", "HOST", "layout/v1/pack",
               pack_effects, (), None, Origin("LAYOUT_PACK", source_id, 1, None)),
        NodeV1("layout_compute", "Layout Compute", "COMPUTE", f"layout/v1/compute/{entry.id.value}",
               compute_effects, ("layout_pack",), None,
               Origin("LAYOUT_COMPUTE", source_id, 1, None)),
        NodeV1("layout_unpack", "Layout Unpack", "HOST", "layout/v1/unpack",
               tuple(unpack_effects), ("layout_compute",), None,
               Origin("LAYOUT_UNPACK", source_id, 1, None)),
    ))
    descriptors, bindings = _canonical_descriptors_and_bindings(plan, projection)
    try:
        resolution = resolve_resource_model_execution_graph_v1(graph, descriptors, bindings)
    except Exception:
        _fail("LAY016", "derived graph failed ResourceModel alias-hazard resolution")
    zero = all(buffer.capacity_bytes == 0 for buffer in plan.buffers)
    evidence = tuple(LayoutGraphNodeEvidenceV1(node_id, role, HEADLESS_CONTRACT_ONLY, zero)
                     for node_id, role in zip(_NODE_IDS, _ROLES))
    typed_sha = hashlib.sha256(dump_typed_ir_module(module).encode("utf-8")).hexdigest()
    identity = f"{plan.resolution_sha256}:{plan.requests_sha256}"
    return DerivedLayoutGraphV1(
        _SCHEMA, entry_id, typed_sha, identity, graph, resolution, evidence)


def _reconstruct(
    module: object, entry_id: object, closure_function_ids: object,
    layout_ir: object, resolved: object, plan: object, projection: object,
) -> DerivedLayoutGraphV1:
    if type(module) is not M.IRModule or type(entry_id) is not M.EntryId:
        _fail("LAY011", "TypedIR module and selected entry id must be exact")
    if type(layout_ir) is not LayoutIRModuleV1 or type(resolved) is not ResolvedLayoutDomainsV1:
        _fail("LAY011", "LayoutIR and resolved domains must be exact")
    if type(plan) is not PhysicalLayoutPlanV1:
        _fail("LAY011", "physical plan must be exact PhysicalLayoutPlanV1")
    try:
        expected_projection = project_layout_resources_v1(
            module, entry_id, closure_function_ids, layout_ir, resolved, plan)
    except LayoutResourceProjectionErrorV1 as exc:
        code = exc.diagnostics[0].code
        _fail(code if code in {"LAY011", "LAY016"} else "LAY011",
              "upstream physical projection inputs are stale or malformed")
    exact_projection = _validate_projection_candidate(projection, expected_projection)
    try:
        return _derive(module, entry_id, plan, exact_projection)
    except LayoutExecutionGraphErrorV1:
        raise
    except Exception:
        _fail("LAY017", "physical ExecutionGraph derivation failed closed")


def derive_layout_execution_graph_v1(
    module: object, entry_id: object, closure_function_ids: object,
    layout_ir: object, resolved: object, plan: object, projection: object,
) -> DerivedLayoutGraphV1:
    """Independently derive the complete immutable physical graph or fail closed."""
    return _reconstruct(module, entry_id, closure_function_ids, layout_ir, resolved, plan, projection)


def validate_derived_layout_graph_v1(
    candidate: object,
    module: object, entry_id: object, closure_function_ids: object,
    layout_ir: object, resolved: object, plan: object, projection: object,
) -> DerivedLayoutGraphV1:
    """Reconstruct all Slice-8 facts and reject omissions, substitutions, or forgery."""
    expected = _reconstruct(module, entry_id, closure_function_ids, layout_ir, resolved, plan, projection)
    if type(candidate) is not DerivedLayoutGraphV1:
        _fail("LAY017", "candidate must be exact DerivedLayoutGraphV1")
    try:
        validate_execution_graph_v1(candidate.graph)
    except Exception:
        _fail("LAY017", "candidate physical graph is malformed")
    if not _exact_equal(candidate, expected):
        _fail("LAY017", "candidate physical graph, stages, or companion evidence is noncanonical")
    return candidate


def _evidence_document(row: LayoutGraphNodeEvidenceV1) -> dict[str, object]:
    return {
        "capability_status": row.capability_status,
        "node_id": row.node_id,
        "role": row.role,
        "zero_runtime_operation": row.zero_runtime_operation,
    }


def dump_derived_layout_graph_v1(value: DerivedLayoutGraphV1) -> str:
    """Canonical ASCII/newline JSON; this serializer makes no execution claim."""
    if type(value) is not DerivedLayoutGraphV1:
        raise TypeError("value must be exact DerivedLayoutGraphV1")
    validate_execution_graph_v1(value.graph)
    document = {
        "entry_id": value.entry_id.value,
        "graph": json.loads(dump_execution_graph_v1(value.graph)),
        "node_evidence": [_evidence_document(row) for row in value.node_evidence],
        "physical_plan_identity": value.physical_plan_identity,
        "resolution": json.loads(dump_resource_model_execution_graph_resolution_v1(value.resolution)),
        "schema": value.schema,
        "typed_ir_sha256": value.typed_ir_sha256,
    }
    return json.dumps(document, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")) + "\n"


__all__ = (
    "HEADLESS_CONTRACT_ONLY", "DerivedLayoutGraphV1", "LayoutExecutionGraphErrorV1",
    "LayoutGraphNodeEvidenceV1", "derive_layout_execution_graph_v1",
    "dump_derived_layout_graph_v1", "validate_derived_layout_graph_v1",
)
