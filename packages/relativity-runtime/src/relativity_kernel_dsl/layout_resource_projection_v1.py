"""LayoutIR-v1 Slice 7 physical effect and ResourceModel projection.

This module records a deterministic headless projection only.  It creates no
ExecutionGraph and performs no native allocation, submission, or execution.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from . import _ir_model as M
from ._ir_dump import dump_module as dump_typed_ir_module
from ._ir_validation import _Validator as _TypedIRValidator
from ._ir_validation import validate_module as validate_typed_ir_module
from .layout_ir_v1 import (
    LayoutIRDiagnosticV1, LayoutIRModuleV1, ResolvedLayoutDomainsV1,
    dump_layout_ir_v1, validate_layout_ir_v1,
)
from .layout_physical_plan_v1 import (
    MemberLayoutV1, PermutationPlanV1, PhysicalAccessPlanV1,
    PhysicalBufferPlanV1, PhysicalLayoutPlanV1, RecordLayoutV1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)

_SCHEMA = "relativity.layout-resource-projection/v1"
_ADAPTER_ID = "layout-resource-projection-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ABI = {
    M.TypeKind.I32: (4, 4, 4), M.TypeKind.U32: (4, 4, 4),
    M.TypeKind.F32: (4, 4, 4), M.TypeKind.VEC2: (8, 8, 8),
    M.TypeKind.VEC3: (12, 16, 16), M.TypeKind.VEC4: (16, 16, 16),
}


@dataclass(frozen=True, slots=True)
class PhysicalEffectReasonV1:
    logical_resource_id: M.ResourceId
    logical_mode: M.AccessMode
    role: str


@dataclass(frozen=True, slots=True)
class PhysicalEffectProjectionV1:
    buffer_id: str
    mode: M.AccessMode
    reasons: tuple[PhysicalEffectReasonV1, ...]


@dataclass(frozen=True, slots=True)
class LayoutResourceProjectionResultV1:
    schema: str
    entry_id: M.EntryId
    closure_function_ids: tuple[M.FunctionId, ...]
    logical_effects: tuple[M.Effect, ...]
    logical_resource_order: tuple[M.ResourceId, ...]
    physical_effects: tuple[PhysicalEffectProjectionV1, ...]
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...]
    physical_bindings: tuple[PhysicalBindingSnapshotV1, ...]


class LayoutResourceProjectionErrorV1(ValueError):
    """Fail-closed Slice-7 error; no partial projection is returned."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _fail(code: str, message: str) -> None:
    raise LayoutResourceProjectionErrorV1((LayoutIRDiagnosticV1(code, message),))


def _calls(value: object, output: list[M.FunctionId]) -> None:
    if type(value) is M.Call:
        output.append(value.function)
    if type(value) is tuple:
        for item in value:
            _calls(item, output)
        return
    record_types = (
        M.Constant, M.ValueRef, M.Unary, M.Binary, M.Cast, M.Construct, M.Intrinsic,
        M.Swizzle, M.Load, M.Call, M.AtomicAdd, M.Let, M.SetLocal, M.Store,
        M.Evaluate, M.If, M.SerialFor, M.ParallelFor, M.Return, M.LegacyFold,
        M.ReduceRegion, M.ReduceOutput, M.ScanRegion, M.CompactRegion,
    )
    if type(value) in record_types:
        for name in value.__dataclass_fields__:
            _calls(getattr(value, name), output)


def _reachable(module: M.IRModule, entry: M.Entry) -> tuple[M.FunctionId, ...]:
    functions = {item.id: item for item in module.functions}
    pending: list[M.FunctionId] = []
    _calls(entry.body, pending)
    reached: set[M.FunctionId] = set()
    while pending:
        function_id = pending.pop(0)
        if function_id in reached:
            continue
        function = functions.get(function_id)
        if function is None:
            _fail("LAY011", "selected entry reaches an unknown helper")
        reached.add(function_id)
        _calls(function.body, pending)
    return tuple(item.id for item in module.functions if item.id in reached)


def _logical_effects(module: M.IRModule, entry: M.Entry) -> tuple[M.Effect, ...]:
    validator = _TypedIRValidator(module)
    diagnostics = validator.validate()
    if diagnostics:
        _fail("LAY011", "TypedIR must validate exactly before physical effect projection")
    computed = validator.body_effects(entry.body, set())
    used_folds: set[M.ResourceId] = set()

    def note_folds(body: tuple[M.Operation, ...]) -> None:
        for operation in body:
            if type(operation) is M.LegacyFold:
                used_folds.add(operation.resource)
            elif type(operation) is M.If:
                note_folds(operation.then_body)
                note_folds(operation.else_body)
            elif type(operation) in (M.SerialFor, M.ParallelFor):
                note_folds(operation.body)

    note_folds(entry.body)
    declarations = tuple(
        M.Effect(item.id, M.AccessMode.WRITE) for item in module.resources
        if item.kind is M.ResourceKind.LEGACY_FOLD and item.id in used_folds
    )
    if declarations:
        from ._ir_validation import _merge
        computed = _merge(declarations, computed)
    return computed


def _exact_plan_root(plan: object) -> PhysicalLayoutPlanV1:
    if type(plan) is not PhysicalLayoutPlanV1:
        _fail("LAY011", "physical plan must be exact PhysicalLayoutPlanV1")
    if (plan.schema != "relativity.physical-layout/v1" or plan.endian != "little" or
            type(plan.buffers) is not tuple or type(plan.accesses) is not tuple or
            type(plan.canonical_content_order) is not tuple or
            type(plan.logical_resource_order) is not tuple or
            any(type(item) is not M.ResourceId for item in plan.canonical_content_order) or
            any(type(item) is not M.ResourceId for item in plan.logical_resource_order)):
        _fail("LAY011", "physical plan root is malformed")
    return plan


def _abi(resource: M.ResourceDecl) -> tuple[int, int, int]:
    element = resource.type.element
    if element is None or element.kind not in _ABI:
        _fail("LAY011", "physical access refers to an unsupported logical ABI")
    return _ABI[element.kind]


def _valid_permutation(permutation: object, extent: int,
                       buffers: dict[str, PhysicalBufferPlanV1]) -> bool:
    if type(permutation) is not PermutationPlanV1:
        return False
    try:
        l2p = permutation.logical_to_physical
        p2l = permutation.physical_to_logical
        if (permutation.schema != "relativity.layout-permutation/v1" or
                type(permutation.bundle_id) is not str or permutation.extent != extent or
                type(l2p) is not tuple or type(p2l) is not tuple or
                len(l2p) != extent or len(p2l) != extent or
                any(type(item) is not int for item in l2p + p2l) or
                sorted(l2p) != list(range(extent)) or sorted(p2l) != list(range(extent)) or
                not all(p2l[l2p[index]] == index for index in range(extent)) or
                type(permutation.u32_morton_keys_sha256) is not str or
                not _SHA256.fullmatch(permutation.u32_morton_keys_sha256) or
                type(permutation.permutation_sha256) is not str or
                not _SHA256.fullmatch(permutation.permutation_sha256)):
            return False
        canonical = json.dumps(
            {"logical_to_physical": list(l2p), "physical_to_logical": list(p2l)},
            ensure_ascii=True, allow_nan=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
        if hashlib.sha256(canonical).hexdigest() != permutation.permutation_sha256:
            return False
        for buffer_id in (permutation.logical_to_physical_buffer_id,
                          permutation.physical_to_logical_buffer_id):
            buffer = buffers.get(buffer_id)
            if (buffer is None or buffer.layout != "PERMUTATION_U32" or
                    buffer.owner_id != permutation.bundle_id or buffer.extent != extent or
                    buffer.element_stride != 4 or buffer.alignment != 4 or
                    buffer.capacity_bytes != extent * 4 or buffer.empty is not (extent == 0) or
                    buffer.allocation_identity is not None or buffer.record_layout is not None):
                return False
        return permutation.logical_to_physical_buffer_id != permutation.physical_to_logical_buffer_id
    except Exception:
        return False


def _validate_plan(module: M.IRModule, layout_ir: LayoutIRModuleV1,
                   resolved: ResolvedLayoutDomainsV1, plan: PhysicalLayoutPlanV1,
                   logical_order: tuple[M.ResourceId, ...]) -> None:
    typed_sha = hashlib.sha256(dump_typed_ir_module(module).encode("utf-8")).hexdigest()
    layout_sha = hashlib.sha256(dump_layout_ir_v1(layout_ir, module).encode("ascii")).hexdigest()
    if (plan.typed_ir_sha256 != typed_sha or plan.layout_ir_sha256 != layout_sha or
            plan.resolution_sha256 != resolved.resolution_sha256 or
            plan.logical_resource_order != logical_order):
        _fail("LAY011", "physical plan identity, effect, or logical order is stale")
    if any(type(value) is not str or not _SHA256.fullmatch(value) for value in (
            plan.typed_ir_sha256, plan.layout_ir_sha256, plan.resolution_sha256,
            plan.requests_sha256)):
        _fail("LAY011", "physical plan hashes are malformed")

    buffers: dict[str, PhysicalBufferPlanV1] = {}
    for item in plan.buffers:
        if (type(item) is not PhysicalBufferPlanV1 or type(item.id) is not str or not item.id or
                item.id in buffers or type(item.layout) is not str or type(item.owner_id) is not str or
                any(type(value) is not int or value < 0 for value in (
                    item.extent, item.element_stride, item.alignment, item.capacity_bytes)) or
                type(item.empty) is not bool or item.empty is not (item.capacity_bytes == 0) or
                item.allocation_identity is not None):
            _fail("LAY011", "physical buffer plan is malformed or duplicated")
        buffers[item.id] = item

    resources = {item.id: item for item in module.resources}
    domain_extents = dict(zip(resolved.domain_ids, resolved.extents))
    logical_domains = {
        resource_id: domain_extents[bundle.domain_id]
        for bundle in layout_ir.bundles for _, resource_id in bundle.members
    }
    logical_domains.update({
        field.resource_id: domain_extents[field.domain_id]
        for field in layout_ir.standalone_fields
    })
    expected_resource_sequence = tuple(
        resource_id for bundle in layout_ir.bundles for _, resource_id in bundle.members
    ) + tuple(item.resource_id for item in layout_ir.standalone_fields)
    if (len(plan.accesses) != len(expected_resource_sequence) or
            tuple(getattr(item, "resource_id", None) for item in plan.accesses) !=
            expected_resource_sequence or
            plan.canonical_content_order != expected_resource_sequence):
        _fail("LAY011", "physical accesses omit, duplicate, or reorder logical mappings")

    used_payload_buffers: set[str] = set()
    used_metadata_buffers: set[str] = set()
    bundle_permutations: dict[str, PermutationPlanV1] = {}
    bundle_by_resource = {
        resource_id: bundle for bundle in layout_ir.bundles for _, resource_id in bundle.members
    }
    for access in plan.accesses:
        if (type(access) is not PhysicalAccessPlanV1 or type(access.resource_id) is not M.ResourceId or
                type(access.buffer_id) is not str or
                any(type(value) is not int or value < 0 for value in (
                    access.base_offset, access.element_stride, access.payload_size,
                    access.slot_size, access.alignment, access.logical_extent))):
            _fail("LAY011", "physical access fields must be exact nonnegative records")
        buffer = buffers.get(access.buffer_id)
        resource = resources.get(access.resource_id)
        extent = logical_domains.get(access.resource_id)
        if buffer is None or resource is None or extent is None or access.logical_extent != extent:
            _fail("LAY011", "physical access mapping is missing or stale")
        payload, slot, alignment = _abi(resource)
        if (access.payload_size, access.slot_size, access.alignment) != (payload, slot, alignment):
            _fail("LAY011", "physical access ABI is stale")
        if buffer.extent != extent or buffer.capacity_bytes != extent * buffer.element_stride:
            _fail("LAY011", "physical access capacity/extent is stale")
        record = buffer.record_layout
        if record is None:
            if (access.base_offset != 0 or access.element_stride != slot or
                    buffer.element_stride != slot or buffer.alignment != alignment or
                    buffer.record_layout is not None or buffer.layout not in {"DENSE", "SOA", "MORTON_SOA"}):
                _fail("LAY011", "dense/SoA physical access mapping is noncanonical")
        else:
            if type(record) is not RecordLayoutV1 or buffer.layout not in {"AOS", "MORTON_AOS"}:
                _fail("LAY011", "AoS record mapping is malformed")
            member = next((item for item in record.members
                           if type(item) is MemberLayoutV1 and item.resource_id == access.resource_id), None)
            if (member is None or access.base_offset != member.offset or
                    access.element_stride != record.stride or buffer.element_stride != record.stride or
                    (member.payload_size, member.slot_size, member.alignment) !=
                    (payload, slot, alignment)):
                _fail("LAY011", "AoS member access mapping is stale")
        used_payload_buffers.add(buffer.id)
        bundle = bundle_by_resource.get(access.resource_id)
        morton = buffer.layout.startswith("MORTON_")
        if morton:
            if bundle is None or not _valid_permutation(access.permutation, extent, buffers):
                _fail("LAY011", "Morton access or required metadata mapping is malformed")
            previous = bundle_permutations.setdefault(bundle.id, access.permutation)
            if previous is not access.permutation:
                _fail("LAY011", "Morton bundle members must share one exact permutation")
            used_metadata_buffers.update((access.permutation.logical_to_physical_buffer_id,
                                          access.permutation.physical_to_logical_buffer_id))
        elif access.permutation is not None:
            _fail("LAY011", "non-Morton access cannot carry a permutation")

    if set(buffers) != used_payload_buffers | used_metadata_buffers:
        _fail("LAY011", "physical plan contains omitted, extra, or unbound buffers")


def _merge_mode(left: M.AccessMode, right: M.AccessMode) -> M.AccessMode:
    return left if left is right else M.AccessMode.READWRITE


def _project_effects(effects: tuple[M.Effect, ...],
                     accesses: dict[M.ResourceId, PhysicalAccessPlanV1]
                     ) -> tuple[PhysicalEffectProjectionV1, ...]:
    order: list[str] = []
    modes: dict[str, M.AccessMode] = {}
    reasons: dict[str, list[PhysicalEffectReasonV1]] = {}

    def add(buffer_id: str, mode: M.AccessMode, reason: PhysicalEffectReasonV1) -> None:
        if buffer_id not in modes:
            order.append(buffer_id)
            modes[buffer_id] = mode
            reasons[buffer_id] = []
        else:
            modes[buffer_id] = _merge_mode(modes[buffer_id], mode)
        reasons[buffer_id].append(reason)

    for effect in effects:
        access = accesses.get(effect.resource)
        if access is None:
            _fail("LAY011", "logical effect has no exact physical access mapping")
        if access.permutation is not None:
            add(access.permutation.logical_to_physical_buffer_id, M.AccessMode.READ,
                PhysicalEffectReasonV1(effect.resource, effect.mode,
                                       "LOGICAL_TO_PHYSICAL_METADATA"))
        add(access.buffer_id, effect.mode,
            PhysicalEffectReasonV1(effect.resource, effect.mode, "PAYLOAD"))
    return tuple(PhysicalEffectProjectionV1(
        buffer_id, modes[buffer_id], tuple(reasons[buffer_id])) for buffer_id in order)


def _descriptor(buffer: PhysicalBufferPlanV1, mode: M.AccessMode | None,
                plan: PhysicalLayoutPlanV1, module: M.IRModule) -> LogicalResourceDescriptorV1:
    capability = {
        M.AccessMode.READ: AccessCapabilityV1.READ,
        M.AccessMode.WRITE: AccessCapabilityV1.WRITE,
        M.AccessMode.READWRITE: AccessCapabilityV1.READ_WRITE,
        None: AccessCapabilityV1.READ,
    }[mode]
    return LogicalResourceDescriptorV1(
        buffer.id, buffer.id, DTypeV1.U8, (buffer.capacity_bytes,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, capability,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY),
        LifetimeV1.GRAPH,
        DeclarationOriginV1("LAYOUT_PHYSICAL_BUFFER", module.source_id, 1, None),
        ProvenanceReferenceV1(
            "physical-layout-plan/v1", f"{plan.requests_sha256}#{buffer.id}"),
    )


def _binding(buffer: PhysicalBufferPlanV1) -> PhysicalBindingSnapshotV1:
    binding = BindingV1(buffer.id, 0, buffer.capacity_bytes, None, None, None)
    if buffer.capacity_bytes == 0:
        return PhysicalBindingSnapshotV1(
            None, None, None, None, 0, None, None, None, 1, 1, None, (), (binding,))
    allocation = f"layout-allocation:{buffer.id}"
    return PhysicalBindingSnapshotV1(
        allocation, 1, _ADAPTER_ID, AdapterKindV1.RECORDING_BYTES,
        buffer.capacity_bytes, StorageModeV1.HOST, VisibilityV1.CPU_GPU,
        ReleaseOwnershipV1.ARENA_OWNED, buffer.alignment, buffer.alignment,
        OpaqueHandleReferenceV1(_ADAPTER_ID, "recording-buffer", allocation), (),
        (binding,),
    )


def project_layout_resources_v1(
    module: object,
    entry_id: object,
    closure_function_ids: object,
    layout_ir: object,
    resolved: object,
    plan: object,
) -> LayoutResourceProjectionResultV1:
    """Recompute logical effects, project them, and derive recording bindings."""
    try:
        if type(module) is not M.IRModule or validate_typed_ir_module(module):
            _fail("LAY011", "TypedIR input must be one exact independently valid module")
        if type(entry_id) is not M.EntryId or type(closure_function_ids) is not tuple or any(
                type(item) is not M.FunctionId for item in closure_function_ids):
            _fail("LAY011", "entry and reachable closure selectors must be exact immutable ids")
        if len(set(closure_function_ids)) != len(closure_function_ids):
            _fail("LAY011", "reachable closure ids must be duplicate-free")
        entry = next((item for item in module.entries if item.id == entry_id), None)
        if entry is None:
            _fail("LAY011", "selected entry is not exactly owned by the module")
        if closure_function_ids != _reachable(module, entry):
            _fail("LAY011", "selected reachable helper closure is stale or incomplete")
        if type(layout_ir) is not LayoutIRModuleV1 or validate_layout_ir_v1(layout_ir, module):
            _fail("LAY011", "LayoutIR input must map the exact validated TypedIR")
        if type(resolved) is not ResolvedLayoutDomainsV1 or resolved.entry_id != entry_id:
            _fail("LAY011", "resolved domains must select the exact entry")
        if (resolved.typed_ir_sha256 != layout_ir.typed_ir_sha256 or
                resolved.layout_ir_sha256 != hashlib.sha256(
                    dump_layout_ir_v1(layout_ir, module).encode("ascii")).hexdigest()):
            _fail("LAY011", "resolved domain identity is stale")
        exact_plan = _exact_plan_root(plan)
        effects = _logical_effects(module, entry)
        logical_order = tuple(item.resource for item in effects)
        if entry.effects != effects or entry.resource_order != logical_order:
            _fail("LAY011", "stored TypedIR effects or resource_order are stale")
        _validate_plan(module, layout_ir, resolved, exact_plan, logical_order)
        access_by_resource = {item.resource_id: item for item in exact_plan.accesses}
        physical_effects = _project_effects(effects, access_by_resource)
        mode_by_buffer = {item.buffer_id: item.mode for item in physical_effects}
        descriptors = tuple(_descriptor(
            buffer, mode_by_buffer.get(buffer.id), exact_plan, module)
            for buffer in exact_plan.buffers)
        bindings = tuple(_binding(buffer) for buffer in exact_plan.buffers)
        try:
            if validate_physical_binding_snapshots_v1(descriptors, bindings) != bindings:
                _fail("LAY016", "ResourceModel validation did not preserve exact bindings")
        except LayoutResourceProjectionErrorV1:
            raise
        except Exception:
            _fail("LAY016", "derived descriptors or bindings failed ResourceModel validation")
        return LayoutResourceProjectionResultV1(
            _SCHEMA, entry_id, closure_function_ids, effects, logical_order,
            physical_effects, descriptors, bindings)
    except LayoutResourceProjectionErrorV1:
        raise
    except Exception:
        _fail("LAY011", "layout resource projection failed closed")


__all__ = (
    "LayoutResourceProjectionErrorV1", "LayoutResourceProjectionResultV1",
    "PhysicalEffectProjectionV1", "PhysicalEffectReasonV1",
    "project_layout_resources_v1",
)
