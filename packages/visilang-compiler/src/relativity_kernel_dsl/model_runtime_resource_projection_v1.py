"""Deterministic ResourceModel-v1 projection for private ModelRuntime-v1."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any

from .model_runtime_session_ownership_v1 import (
    ModelGenerationOwnershipV1, ModelSessionOwnershipV1,
    PersistentResourceOwnershipEntryV1, PersistentResourceRoleV1,
    build_model_session_ownership_v1, capability_digest_v1, validate_model_session_ownership_v1,
    validate_projection_ownership_catalog_v1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1, StorageModeV1, VisibilityV1, validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DTypeV1, DeclarationOriginV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)


@dataclass(frozen=True, slots=True)
class ModelRuntimeWeightFactV1:
    tensor_name: str
    resource_id: str
    requested_bytes: int
    dtype: str
    shape: tuple[int, ...]
    sha256: str
    orientation: str


@dataclass(frozen=True, slots=True)
class ModelRuntimeSessionResourceFactsV1:
    capability: object
    revision: int
    context_resource_id: str
    kv_resource_ids: tuple[str, ...]
    logits_resource_id: str
    adapter_resource_id: str
    memory_resource_id: str
    context_companion_dtype: str
    context_companion_shape: tuple[int, ...]
    kv_companion_dtype: str
    kv_companion_shape: tuple[int, ...]
    logits_companion_dtype: str
    logits_companion_shape: tuple[int, ...]
    context_initialized_ranges: tuple[tuple[int, int], ...]
    kv_initialized_ranges: tuple[tuple[tuple[int, int], ...], ...]
    ownership: ModelSessionOwnershipV1


@dataclass(frozen=True, slots=True)
class ModelRuntimeResourceProjectionV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    weight_facts: tuple[ModelRuntimeWeightFactV1, ...]
    weight_resource_ids: tuple[str, ...]
    logical_weight_aliases: tuple[tuple[str, str], ...]
    session_facts: tuple[ModelRuntimeSessionResourceFactsV1, ...]
    model_ownership: ModelGenerationOwnershipV1
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...]
    physical_snapshots: tuple[PhysicalBindingSnapshotV1, ...]
    ownership_catalog_sha256: str
    projection_sha256: str


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _descriptor(resource_id: str, dtype: DTypeV1, shape: tuple[int, ...], access: AccessCapabilityV1,
                lifetime: LifetimeV1, role: str) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(resource_id, role, dtype, shape,
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, access, (MemoryDomainV1.HOST,), lifetime,
        DeclarationOriginV1("MODEL_RUNTIME_V1", "model-runtime-slice9", 1, None),
        ProvenanceReferenceV1("MODEL_RUNTIME_ROLE", role))


def _snapshot(resource_id: str, length: int, allocation_id: str | None, generation: int | None) -> PhysicalBindingSnapshotV1:
    binding = BindingV1(resource_id, 0, length, None, None, None)
    if length == 0:
        return PhysicalBindingSnapshotV1(None, None, None, None, 0, None, None, None,
                                         1, 1, None, (), (binding,))
    return PhysicalBindingSnapshotV1(allocation_id, generation, "model-runtime-recording-v1",
        AdapterKindV1.RECORDING_BYTES, length, StorageModeV1.HOST, VisibilityV1.CPU,
        ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
        OpaqueHandleReferenceV1("model-runtime-recording-v1", "logical-allocation", allocation_id or ""),
        (), (binding,))


def _payload(projection: ModelRuntimeResourceProjectionV1, *, hashes: bool = True) -> dict[str, object]:
    return {
        "runtime_epoch": projection.runtime_epoch, "model_id": projection.model_id,
        "model_generation": projection.model_generation,
        "weights": [[f.tensor_name, f.resource_id, f.requested_bytes, f.sha256] for f in projection.weight_facts],
        "aliases": projection.logical_weight_aliases,
        "sessions": [[f.capability.session_id, f.capability.generation, f.revision,
                      f.context_resource_id, f.kv_resource_ids, f.logits_resource_id,
                      f.adapter_resource_id, f.memory_resource_id, f.context_companion_dtype,
                      f.context_companion_shape, f.kv_companion_dtype, f.kv_companion_shape,
                      f.logits_companion_dtype, f.logits_companion_shape, f.context_initialized_ranges,
                      f.kv_initialized_ranges, f.ownership.owner_capability_digest,
                      f.ownership.ownership_state.value] for f in projection.session_facts],
        "model_ownership": [projection.model_ownership.runtime_epoch, projection.model_ownership.model_id,
                            projection.model_ownership.model_generation, projection.model_ownership.model_arena_id,
                            projection.model_ownership.resource_ids, projection.model_ownership.allocation_keys,
                            projection.model_ownership.ownership_sha256],
        "descriptors": [[d.resource_id, d.dtype.value, d.shape, d.access_capability.value, d.lifetime.value]
                        for d in projection.logical_descriptors],
        "snapshots": [[s.allocation_id, s.generation, s.requested_capacity_bytes,
                       [[b.resource_id, b.offset_bytes, b.length_bytes] for b in s.bindings]]
                      for s in projection.physical_snapshots],
        "ownership_catalog_sha256": projection.ownership_catalog_sha256 if hashes else "",
    }


def project_model_runtime_resources_v1(runtime: Any, model: Any,
                                       sessions: tuple[object, ...]) -> ModelRuntimeResourceProjectionV1:
    from .model_runtime_session_ownership_v1 import _fail
    if type(sessions) is not tuple or not sessions:
        _fail("MSO001", "sessions", "must be a nonempty exact tuple")
    if runtime._models.get(getattr(model, "model_id", None)) is not model:
        _fail("MSO002", "model", "model generation is not runtime-authoritative")
    package = runtime._packages[model.model_id]
    descriptors: list[LogicalResourceDescriptorV1] = []
    snapshots: list[PhysicalBindingSnapshotV1] = []
    weight_facts: list[ModelRuntimeWeightFactV1] = []
    weight_ids: list[str] = []
    for index, tensor in enumerate(t for t in package.tensors if t.alias_of is None):
        rid = f"model/{model.model_id}/{model.generation}/weight/{index:02d}"
        weight_ids.append(rid)
        weight_facts.append(ModelRuntimeWeightFactV1(tensor.name, rid, tensor.length, tensor.dtype,
                                                     tensor.shape, tensor.sha256, tensor.orientation))
        descriptors.append(_descriptor(rid, DTypeV1.U8, (tensor.length,), AccessCapabilityV1.READ,
                                       LifetimeV1.ARENA, "MODEL_WEIGHT"))
        snapshots.append(_snapshot(rid, tensor.length,
            f"runtime:{runtime.runtime_epoch}:model:{model.model_id}:{model.generation}:weight:{index}", 1))
    model_keys = tuple((s.allocation_id, s.generation) for s in snapshots)
    model_arena = f"runtime:{runtime.runtime_epoch}:model:{model.model_id}:{model.generation}:arena"
    model_hash = _sha([runtime.runtime_epoch, model.model_id, model.generation, model_arena, weight_ids, model_keys])
    model_owner = ModelGenerationOwnershipV1(runtime.runtime_epoch, model.model_id, model.generation,
                                             model_arena, tuple(weight_ids), model_keys, model_hash)
    session_rows: list[ModelRuntimeSessionResourceFactsV1] = []
    pending_entries: list[tuple[object, tuple[PersistentResourceOwnershipEntryV1, ...], dict[str, object]]] = []
    for capability in sessions:
        sid = getattr(capability, "session_id", -1); gen = getattr(capability, "generation", -1)
        ids = (f"session/{sid}/{gen}/context",) + tuple(f"session/{sid}/{gen}/kv/{i}" for i in range(4)) + (f"session/{sid}/{gen}/logits",)
        roles = (PersistentResourceRoleV1.SESSION_CONTEXT,) + (PersistentResourceRoleV1.SESSION_KV,) * 4 + (PersistentResourceRoleV1.SESSION_LOGITS,)
        sizes = (32, 256, 256, 256, 256, 1032)
        entries = []
        for rid, role, size in zip(ids, roles, sizes):
            allocation = f"runtime:{runtime.runtime_epoch}:session:{sid}:{gen}:allocation:{role.value}:{rid.rsplit('/',1)[-1]}"
            descriptors.append(_descriptor(rid, DTypeV1.U8, (size,), AccessCapabilityV1.READ_WRITE,
                                           LifetimeV1.ARENA, role.value))
            snapshots.append(_snapshot(rid, size, allocation, 1))
            entries.append(PersistentResourceOwnershipEntryV1(rid, role, allocation, 1, None))  # type: ignore[arg-type]
        adapter, memory = f"session/{sid}/{gen}/adapter-empty", f"session/{sid}/{gen}/memory-empty"
        for rid in (adapter, memory):
            descriptors.append(_descriptor(rid, DTypeV1.U8, (0,), AccessCapabilityV1.READ_WRITE,
                                           LifetimeV1.GRAPH, "EMPTY_VIEW")); snapshots.append(_snapshot(rid, 0, None, None))
        record = runtime._sessions.get(sid)
        snapshot = record.snapshot if record is not None else runtime._closed_sessions[sid][2].snapshot
        initialized = () if snapshot is None else tuple(k.initialized_intervals for k in snapshot.kv_buffers)
        data = dict(capability=capability, revision=capability.revision, context_resource_id=ids[0],
                    kv_resource_ids=ids[1:5], logits_resource_id=ids[5], adapter_resource_id=adapter,
                    memory_resource_id=memory, context_companion_dtype="U32", context_companion_shape=(8,),
                    kv_companion_dtype="F32", kv_companion_shape=(2, 8, 4), logits_companion_dtype="F32",
                    logits_companion_shape=(258,), context_initialized_ranges=(() if capability.revision == 0 else ((0, snapshot.valid_length * 4),)),
                    kv_initialized_ranges=initialized)
        pending_entries.append((capability, tuple(entries), data))
    provisional = ModelRuntimeResourceProjectionV1(runtime.runtime_epoch, model.model_id, model.generation,
        tuple(weight_facts), tuple(weight_ids), (("lm_head.weight", weight_ids[0]),), (), model_owner,
        tuple(descriptors), tuple(snapshots), "", "")
    base_hash = _sha(_payload(provisional, hashes=False))
    rows = []
    for capability, entries, data in pending_entries:
        owner = build_model_session_ownership_v1(runtime, model, capability, entries, base_hash)
        rows.append(ModelRuntimeSessionResourceFactsV1(**data, ownership=owner))
    ownership_hash = _sha([model_owner.ownership_sha256] + [r.ownership.owner_capability_digest for r in rows])
    projection = replace(provisional, session_facts=tuple(rows), ownership_catalog_sha256=ownership_hash)
    projection = replace(projection, projection_sha256=_sha(_payload(projection)))
    # Bind ownership to the final projection identity.
    rows = [replace(r, ownership=replace(r.ownership, projection_sha256=projection.projection_sha256)) for r in projection.session_facts]
    projection = replace(projection, session_facts=tuple(rows))
    validate_model_runtime_resource_projection_v1(runtime, model, sessions, projection)
    return projection


def validate_model_runtime_resource_projection_v1(runtime: Any, model: Any, sessions: tuple[object, ...],
                                                  projection: object) -> None:
    from .model_runtime_session_ownership_v1 import _fail
    if type(projection) is not ModelRuntimeResourceProjectionV1:
        _fail("MSO001", "projection", "must be exact ModelRuntimeResourceProjectionV1")
    p = projection
    # Ownership is intentionally the first externally callable validation seam.
    if len(p.session_facts) != len(sessions):
        _fail("MSO004", "projection.session_facts", "session ownership coverage mismatch")
    for capability, facts in zip(sessions, p.session_facts):
        if type(facts) is not ModelRuntimeSessionResourceFactsV1:
            _fail("MSO001", "projection.session_facts", "session facts must be exact")
        validate_model_session_ownership_v1(runtime, model, capability, facts.ownership)
    validate_projection_ownership_catalog_v1(p)
    if any(f.ownership.projection_sha256 != p.projection_sha256 for f in p.session_facts):
        _fail("MSO014", "projection_sha256", "ownership/projection hash join mismatch")
    if len(p.weight_facts) != 28 or len(p.weight_resource_ids) != 28 or len(set(p.weight_resource_ids)) != 28:
        _fail("MSO004", "weight_resource_ids", "exact model weight coverage required")
    if p.logical_weight_aliases != (("lm_head.weight", p.weight_resource_ids[0]),):
        _fail("MSO011", "logical_weight_aliases", "only the tied lm_head semantic alias is allowed")
    descriptor_ids = tuple(d.resource_id for d in p.logical_descriptors)
    binding_ids = tuple(b.resource_id for s in p.physical_snapshots for b in s.bindings)
    expected_ids = p.weight_resource_ids + tuple(
        rid for f in p.session_facts for rid in
        ((f.context_resource_id,) + f.kv_resource_ids + (f.logits_resource_id,
                                                         f.adapter_resource_id, f.memory_resource_id)))
    if descriptor_ids != expected_ids or binding_ids != expected_ids or len(descriptor_ids) != len(set(descriptor_ids)):
        _fail("MSO004", "logical_descriptors", "resource IDs must be unique")
    expected_weight_names = tuple(t.name for t in runtime._packages[model.model_id].tensors if t.alias_of is None)
    if (any(type(f) is not ModelRuntimeWeightFactV1 for f in p.weight_facts)
            or tuple(f.tensor_name for f in p.weight_facts) != expected_weight_names
            or p.model_ownership.resource_ids != p.weight_resource_ids
            or p.model_ownership.allocation_keys != tuple((s.allocation_id, s.generation)
                                                           for s in p.physical_snapshots[:28])):
        _fail("MSO004", "weight_facts", "model ownership coverage is not authoritative")
    for facts in p.session_facts:
        persistent = (facts.context_resource_id,) + facts.kv_resource_ids + (facts.logits_resource_id,)
        by_id = {d.resource_id: d for d in p.logical_descriptors}
        if any(by_id[r].lifetime is not LifetimeV1.ARENA for r in persistent):
            _fail("MSO005", "logical_descriptors", "persistent session resources require ARENA")
        if (facts.capability is not next((c for c in sessions if c.session_id == facts.capability.session_id), None)
                or facts.revision != facts.capability.revision
                or facts.ownership.owner_capability_digest != capability_digest_v1(facts.capability)
                or tuple(e.resource_id for e in facts.ownership.persistent_resource_entries) != persistent):
            _fail("MSO004", "session_facts", "session coverage is not authoritative")
        empty = (facts.adapter_resource_id, facts.memory_resource_id)
        if any(by_id[r].logical_byte_length != 0 for r in empty):
            _fail("MSO012", "logical_descriptors", "EMPTY views must remain zero length")
    owned_arena_ids = set(p.model_ownership.resource_ids)
    owned_arena_ids.update(e.resource_id for f in p.session_facts
                           for e in f.ownership.persistent_resource_entries)
    arena_ids = {d.resource_id for d in p.logical_descriptors if d.lifetime is LifetimeV1.ARENA}
    if arena_ids != owned_arena_ids:
        _fail("MSO005", "logical_descriptors", "bare ARENA is invalid at the model seam")
    owner_key_sets = [set(p.model_ownership.allocation_keys)] + [
        {(e.allocation_id, e.allocation_generation) for e in f.ownership.persistent_resource_entries}
        for f in p.session_facts]
    if any(owner_key_sets[i].intersection(owner_key_sets[j])
           for i in range(len(owner_key_sets)) for j in range(i + 1, len(owner_key_sets))):
        _fail("MSO010", "physical_snapshots", "allocation-generation reuse crosses owners")
    for facts in p.session_facts:
        for empty in (facts.adapter_resource_id, facts.memory_resource_id):
            snap = next(s for s in p.physical_snapshots if s.bindings[0].resource_id == empty)
            if any(x is not None for x in (snap.allocation_id, snap.generation, snap.adapter_id,
                                           snap.adapter_kind, snap.storage_mode, snap.visibility,
                                           snap.release_ownership, snap.handle_reference)):
                _fail("MSO012", "physical_snapshots", "EMPTY views cannot claim allocation facts")
    try:
        validate_physical_binding_snapshots_v1(p.logical_descriptors, p.physical_snapshots)
    except Exception as exc:
        _fail("MSO012" if "EMPTY" in str(exc) else "MSO011", "physical_snapshots", str(exc))
    if _sha(_payload(replace(p, projection_sha256=""))) != p.projection_sha256:
        _fail("MSO014", "projection_sha256", "projection hash mismatch")


def dump_model_runtime_resource_projection_v1(projection: ModelRuntimeResourceProjectionV1) -> str:
    return json.dumps(_payload(projection), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


__all__ = tuple(name for name in globals() if name.endswith("V1") or name.startswith(("project_", "validate_", "dump_")))
