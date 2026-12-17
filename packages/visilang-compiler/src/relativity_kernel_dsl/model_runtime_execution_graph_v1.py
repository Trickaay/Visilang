"""Headless ModelRuntime-v1 command graph, resolution join, ledger, and telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from typing import Any

from .execution_graph_v1 import EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1
from .model_runtime_resource_projection_v1 import ModelRuntimeResourceProjectionV1
from .model_runtime_session_ownership_v1 import (
    CommandPlanOwnershipV1, validate_projection_ownership_catalog_v1,
)
from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
    ReleaseOwnershipV1, StorageModeV1, VisibilityV1, validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DTypeV1, DeclarationOriginV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
)
from .resource_model_execution_graph_v1 import resolve_resource_model_execution_graph_v1

_PLAN_SEQUENCE = itertools.count(1)


class ModelRuntimeResourceGraphErrorV1(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ModelRuntimeCommandPlanV1:
    projection: ModelRuntimeResourceProjectionV1
    command: str
    session_id: int
    token_ids: tuple[int, ...]
    plan_generation: int
    plan_ownership: CommandPlanOwnershipV1
    staging_kv_resource_ids: tuple[str, ...]
    staging_logits_resource_id: str
    graph: ExecutionGraphV1
    logical_descriptors: tuple[LogicalResourceDescriptorV1, ...]
    physical_snapshots: tuple[PhysicalBindingSnapshotV1, ...]
    projection_sha256: str
    ownership_catalog_sha256: str
    plan_sha256: str
    execution_class: str
    native_execution: bool


@dataclass(frozen=True, slots=True)
class ModelRuntimeCommandLedgerV1:
    command: str
    outcome: str
    provider_outcome: str
    runtime_epoch: int
    model_id: int
    model_generation: int
    session_id: int
    session_generation: int
    revision_before: int
    revision_after: int
    token_ids: tuple[int, ...]
    token_position: int | None
    context_sha256: str
    kv_full_sha256s: tuple[str, ...]
    kv_initialized_prefix_sha256s: tuple[str, ...]
    logits_sha256: str
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    provider_operation: str
    provider_session_serial: int
    provider_command_serial: int
    compared_logits: int
    compared_kv_scalars: int
    max_abs_error: float
    max_relative_error: float
    parity_passed: bool
    physical_single_copy: bool
    uma: bool
    zero_copy: bool
    native_execution: bool
    projection_sha256: str
    ownership_catalog_sha256: str
    plan_sha256: str | None
    resolution_sha256: str | None
    requested_weight_bytes: int
    claims: tuple[str, ...]
    transaction_fact_sequence: int
    ledger_sha256: str


@dataclass(frozen=True, slots=True)
class ModelRuntimeResourceGraphTelemetryV1:
    requested_weight_bytes_logical: int
    weight_read_commands: int
    successes: int
    cancelled: int
    failed_clean: int
    poisoned: int
    closed: int
    physical_bytes: None
    rss_bytes: None
    resident_bytes: None
    copy_bytes: None
    native_execution: bool


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, default=str).encode()).hexdigest()


def _descriptor(rid: str, size: int) -> LogicalResourceDescriptorV1:
    return LogicalResourceDescriptorV1(rid, "COMMAND_STAGING", DTypeV1.U8, (size,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1, AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST,), LifetimeV1.GRAPH,
        DeclarationOriginV1("MODEL_RUNTIME_V1", "model-runtime-slice9", 1, None),
        ProvenanceReferenceV1("MODEL_RUNTIME_ROLE", "COMMAND_STAGING"))


def _snapshot(rid: str, size: int, allocation: str) -> PhysicalBindingSnapshotV1:
    return PhysicalBindingSnapshotV1(allocation, 1, "model-runtime-recording-v1",
        AdapterKindV1.RECORDING_BYTES, size, StorageModeV1.HOST, VisibilityV1.CPU,
        ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
        OpaqueHandleReferenceV1("model-runtime-recording-v1", "command-plan", allocation), (),
        (BindingV1(rid, 0, size, None, None, None),))


def _plan_document(plan: ModelRuntimeCommandPlanV1) -> object:
    return [plan.command, plan.session_id, plan.token_ids, plan.plan_generation,
            plan.projection_sha256, plan.ownership_catalog_sha256,
            plan.plan_ownership.ownership_sha256,
            [[n.id, n.operation_ref, [[e.resource_id, e.mode] for e in n.effects], n.depends_on]
             for n in plan.graph.nodes],
            [plan.plan_ownership.runtime_epoch, plan.plan_ownership.model_id,
             plan.plan_ownership.model_generation, plan.plan_ownership.session_id,
             plan.plan_ownership.session_generation, plan.plan_ownership.plan_generation,
             plan.plan_ownership.plan_arena_id, plan.plan_ownership.resource_ids,
             plan.plan_ownership.allocation_keys, plan.plan_ownership.ownership_sha256],
            [[d.resource_id, d.debug_name, d.dtype.value, d.shape, d.layout.value,
              d.access_capability.value, tuple(x.value for x in d.permitted_domains), d.lifetime.value,
              d.origin.source_id, d.origin.line, d.origin.column,
              d.provenance.kind, d.provenance.reference] for d in plan.logical_descriptors],
            [[s.allocation_id, s.generation, s.adapter_id, getattr(s.adapter_kind, "value", None),
              s.requested_capacity_bytes, getattr(s.storage_mode, "value", None),
              getattr(s.visibility, "value", None), getattr(s.release_ownership, "value", None),
              s.requested_alignment, s.adapter_required_alignment,
              [[b.resource_id, b.offset_bytes, b.length_bytes, b.alias_group_id,
                b.alias_root_resource_id, b.view_parent_resource_id] for b in s.bindings]]
             for s in plan.physical_snapshots]]


def build_model_runtime_command_plan_v1(projection: ModelRuntimeResourceProjectionV1, session_id: int,
                                        command: str, token_ids: tuple[int, ...]) -> ModelRuntimeCommandPlanV1:
    if type(projection) is not ModelRuntimeResourceProjectionV1 or type(token_ids) is not tuple:
        raise ModelRuntimeResourceGraphErrorV1("MSO001: command plan inputs must be exact")
    validate_projection_ownership_catalog_v1(projection)
    if command not in {"PREFILL", "DECODE_ONE"}:
        raise ModelRuntimeResourceGraphErrorV1("MSO005: unsupported command class")
    rows = [r for r in projection.session_facts if r.capability.session_id == session_id]
    if len(rows) != 1 or rows[0].ownership.projection_sha256 != projection.projection_sha256:
        raise ModelRuntimeResourceGraphErrorV1("MSO014: ownership must validate before planning")
    row = rows[0]
    if row.ownership.ownership_state.value not in {"OPEN"}:
        raise ModelRuntimeResourceGraphErrorV1("MSO013: retired or quarantined state cannot enter a plan")
    generation = next(_PLAN_SEQUENCE)
    prefix = f"runtime/{projection.runtime_epoch}/session/{session_id}/{row.capability.generation}/plan/{generation}"
    staging = tuple(f"{prefix}/staging-kv/{i}" for i in range(4)); logits = f"{prefix}/staging-logits"
    sizes = (256, 256, 256, 256, 1032)
    descriptors = projection.logical_descriptors + tuple(_descriptor(r, s) for r, s in zip(staging + (logits,), sizes))
    allocations = tuple(f"{prefix}/allocation/{i}" for i in range(5))
    snapshots = projection.physical_snapshots + tuple(_snapshot(r, s, a) for r, s, a in zip(staging + (logits,), sizes, allocations))
    owner_hash = _sha([projection.runtime_epoch, projection.model_id, projection.model_generation,
                       session_id, row.capability.generation, generation, prefix, staging, logits, allocations])
    owner = CommandPlanOwnershipV1(projection.runtime_epoch, projection.model_id, projection.model_generation,
        session_id, row.capability.generation, generation, prefix, staging + (logits,),
        tuple((a, 1) for a in allocations), owner_hash)
    resource_ids = tuple(d.resource_id for d in descriptors)
    resources = tuple(ResourceDeclV1(r, r, Origin("MODEL_RUNTIME_V1", "model-runtime-slice9", 1, None)) for r in resource_ids)
    persistent = (row.context_resource_id,) + row.kv_resource_ids + (row.logits_resource_id,)
    validate_effects = tuple(EffectV1(r, "READ") for r in persistent)
    compute_effects = tuple(EffectV1(r, "READ") for r in projection.weight_resource_ids + persistent) + tuple(EffectV1(r, "WRITE") for r in staging + (logits,))
    export_effects = (EffectV1(logits, "READ"),)
    commit_effects = tuple(EffectV1(r, "READ") for r in staging + (logits,)) + tuple(EffectV1(r, "WRITE") for r in persistent)
    ops = (("HOST_VALIDATE_" + command, validate_effects), ("COMPUTE_MODEL_" + command, compute_effects),
           ("HOST_EXPORT_NEXT_LOGITS", export_effects), ("HOST_COMMIT_SESSION", commit_effects))
    nodes = []
    for i, (op, effects) in enumerate(ops):
        nid = f"{prefix}/node/{i}"
        nodes.append(NodeV1(nid, op, "COMPUTE" if i == 1 else "HOST", op, effects,
                            () if i == 0 else (nodes[i-1].id,), None,
                            Origin("MODEL_RUNTIME_V1", "model-runtime-slice9", i + 1, None)))
    graph = ExecutionGraphV1("relativity.execution-graph/v1", resources, tuple(nodes))
    provisional = ModelRuntimeCommandPlanV1(projection, command, session_id, token_ids, generation, owner, staging, logits,
        graph, descriptors, snapshots, projection.projection_sha256, projection.ownership_catalog_sha256,
        "", "HEADLESS_REFERENCE_ONLY", False)
    return ModelRuntimeCommandPlanV1(projection, command, session_id, token_ids, generation, owner, staging, logits,
        graph, descriptors, snapshots, projection.projection_sha256, projection.ownership_catalog_sha256,
        _sha(_plan_document(provisional)), "HEADLESS_REFERENCE_ONLY", False)


def _resolution_hash(resolution: object) -> str:
    return _sha([[e.source_id, e.destination_id,
                  [[getattr(r, "kind", ""), getattr(r, "resource_id", None)] for r in e.reasons]]
                 for e in resolution.edges] + [[s.node_ids] for s in resolution.stages])


def bind_model_runtime_command_ledger_v1(runtime: Any, plan: ModelRuntimeCommandPlanV1 | None,
                                         resolution: object | None, result: object) -> ModelRuntimeCommandLedgerV1:
    cap_before = result.capability_before or result.capability_after
    cap_after = result.capability_after
    if plan is not None:
        validate_projection_ownership_catalog_v1(plan.projection)
        if type(plan.plan_ownership) is not CommandPlanOwnershipV1:
            raise ModelRuntimeResourceGraphErrorV1("MSO001: plan ownership must be exact")
        if plan.session_id != cap_before.session_id:
            raise ModelRuntimeResourceGraphErrorV1("MSO014: plan/result session mismatch")
        requested = sum(s.requested_capacity_bytes for s in plan.physical_snapshots[:28])
        projection_hash, ownership_hash, plan_hash = plan.projection_sha256, plan.ownership_catalog_sha256, plan.plan_sha256
        resolution_hash = _resolution_hash(resolution)
    else:
        requested = 0; projection_hash = ownership_hash = "CLOSE_TOMBSTONE"; plan_hash = resolution_hash = None
    provider = getattr(result.fact, "provider_outcome", None)
    provider_outcome = provider.value if hasattr(provider, "value") else "SUCCESS"
    sequence = getattr(result.fact, "fact_sequence", 0)
    snapshot = result.snapshot
    token_ids = (() if plan is None else plan.token_ids)
    fact = result.fact
    command_name = getattr(result.command, "value", result.command) or "CLOSE"
    session_fact = next((f for f in reversed(runtime._session_ledger)
                         if getattr(f, "session_id", None) == cap_after.session_id
                         and getattr(f, "revision_after", None) == cap_after.revision
                         and getattr(f, "command", None) == command_name), None)
    evidence_fact = session_fact if session_fact is not None else fact
    token_position = getattr(evidence_fact, "token_position", None)
    if token_position is None and snapshot is not None and token_ids and result.outcome == "SUCCESS":
        token_position = snapshot.valid_length - 1
    context_hash = getattr(snapshot, "context_sha256", hashlib.sha256(b"").hexdigest())
    kv_full = tuple(getattr(x, "full_sha256", "") for x in getattr(snapshot, "kv_buffers", ()))
    kv_prefix = tuple(getattr(x, "initialized_prefix_sha256", "") for x in getattr(snapshot, "kv_buffers", ()))
    logits_hash = getattr(snapshot, "logits_sha256", hashlib.sha256(b"").hexdigest())
    evidence = [token_ids, token_position, context_hash, kv_full, kv_prefix, logits_hash,
                getattr(snapshot, "provider_id", ""), getattr(snapshot, "provider_build_sha256", ""),
                getattr(snapshot, "provider_source_sha256", ""), getattr(evidence_fact, "provider_operation", ""),
                getattr(evidence_fact, "provider_session_serial", 0), getattr(evidence_fact, "provider_command_serial", 0),
                getattr(evidence_fact, "compared_logits", 0), getattr(evidence_fact, "compared_kv_scalars", 0),
                getattr(evidence_fact, "max_abs_error", 0.0), getattr(evidence_fact, "max_relative_error", 0.0),
                getattr(evidence_fact, "parity_passed", False), False, False, False, False]
    fields = [command_name, result.outcome,
              provider_outcome, runtime.runtime_epoch, cap_after.model_id, cap_after.model_generation,
              cap_after.session_id, cap_after.generation, cap_before.revision,
              cap_after.revision, *evidence, projection_hash, ownership_hash, plan_hash,
              resolution_hash, requested, ("LOGICAL_LIFECYCLE_ATTRIBUTION_ONLY",), sequence]
    digest = _sha(fields)
    return ModelRuntimeCommandLedgerV1(fields[0], result.outcome, provider_outcome, runtime.runtime_epoch,
        cap_after.model_id, cap_after.model_generation, cap_after.session_id, cap_after.generation,
        cap_before.revision, cap_after.revision, *evidence, projection_hash, ownership_hash, plan_hash,
        resolution_hash, requested, ("LOGICAL_LIFECYCLE_ATTRIBUTION_ONLY",), sequence, digest)


def validate_model_runtime_command_bundle_v1(runtime: Any, plan: ModelRuntimeCommandPlanV1,
                                             resolution: object, result: object,
                                             ledger: ModelRuntimeCommandLedgerV1) -> None:
    if type(plan) is not ModelRuntimeCommandPlanV1 or type(ledger) is not ModelRuntimeCommandLedgerV1:
        raise ModelRuntimeResourceGraphErrorV1("MSO001: bundle records must be exact")
    validate_projection_ownership_catalog_v1(plan.projection)
    if type(plan.plan_ownership) is not CommandPlanOwnershipV1:
        raise ModelRuntimeResourceGraphErrorV1("MSO001: plan ownership must validate first")
    staging = frozenset(plan.plan_ownership.resource_ids)
    rows = tuple(r for r in plan.projection.session_facts if r.capability.session_id == plan.session_id)
    if len(rows) != 1:
        raise ModelRuntimeResourceGraphErrorV1("MSO014: plan session is not projection-authoritative")
    row = rows[0]
    if (plan.command not in {"PREFILL", "DECODE_ONE"} or type(plan.token_ids) is not tuple
            or any(type(t) is not int or not 0 <= t <= 257 for t in plan.token_ids)
            or (plan.command == "DECODE_ONE" and len(plan.token_ids) != 1)
            or (plan.command == "PREFILL" and not 1 <= len(plan.token_ids) <= 8)
            or plan.projection_sha256 != plan.projection.projection_sha256
            or plan.ownership_catalog_sha256 != plan.projection.ownership_catalog_sha256):
        raise ModelRuntimeResourceGraphErrorV1("MSO014: command/token/session/projection join mismatch")
    prefix = (f"runtime/{plan.projection.runtime_epoch}/session/{plan.session_id}/"
              f"{row.capability.generation}/plan/{plan.plan_generation}")
    expected_staging = tuple(f"{prefix}/staging-kv/{i}" for i in range(4))
    expected_logits = f"{prefix}/staging-logits"
    expected_allocations = tuple(f"{prefix}/allocation/{i}" for i in range(5))
    expected_owner_hash = _sha([plan.projection.runtime_epoch, plan.projection.model_id,
        plan.projection.model_generation, plan.session_id, row.capability.generation,
        plan.plan_generation, prefix, expected_staging, expected_logits, expected_allocations])
    expected_owner = CommandPlanOwnershipV1(plan.projection.runtime_epoch, plan.projection.model_id,
        plan.projection.model_generation, plan.session_id, row.capability.generation,
        plan.plan_generation, prefix, expected_staging + (expected_logits,),
        tuple((a, 1) for a in expected_allocations), expected_owner_hash)
    expected_descriptors = plan.projection.logical_descriptors + tuple(
        _descriptor(r, s) for r, s in zip(expected_staging + (expected_logits,),
                                          (256, 256, 256, 256, 1032)))
    expected_snapshots = plan.projection.physical_snapshots + tuple(
        _snapshot(r, s, a) for r, s, a in zip(expected_staging + (expected_logits,),
                                               (256, 256, 256, 256, 1032), expected_allocations))
    if (plan.plan_ownership != expected_owner or plan.staging_kv_resource_ids != expected_staging
            or plan.staging_logits_resource_id != expected_logits
            or plan.logical_descriptors != expected_descriptors or plan.physical_snapshots != expected_snapshots):
        raise ModelRuntimeResourceGraphErrorV1("MSO015: plan ownership or GRAPH storage is not exact")
    try:
        validate_physical_binding_snapshots_v1(plan.logical_descriptors, plan.physical_snapshots)
    except Exception as exc:
        raise ModelRuntimeResourceGraphErrorV1(f"MSO011: binding join failed: {exc}") from exc
    keys: dict[tuple[str, int], str] = {}
    for snapshot in plan.physical_snapshots:
        if snapshot.allocation_id is None:
            continue
        key = (snapshot.allocation_id, snapshot.generation)
        for binding in snapshot.bindings:
            prior = keys.get(key)
            if prior is not None and prior != binding.resource_id:
                raise ModelRuntimeResourceGraphErrorV1("MSO011: alias crosses resource owner/class")
            keys[key] = binding.resource_id
            if binding.resource_id in staging and key not in plan.plan_ownership.allocation_keys:
                raise ModelRuntimeResourceGraphErrorV1("MSO010: staging allocation is not plan-owned")
    if plan.native_execution or any(d.lifetime is LifetimeV1.TRANSIENT_NODE for d in plan.logical_descriptors):
        raise ModelRuntimeResourceGraphErrorV1("MSO015: cross-node storage must be GRAPH, never TRANSIENT_NODE")
    unhashed = ModelRuntimeCommandPlanV1(plan.projection, plan.command, plan.session_id, plan.token_ids,
        plan.plan_generation, plan.plan_ownership, plan.staging_kv_resource_ids,
        plan.staging_logits_resource_id, plan.graph, plan.logical_descriptors, plan.physical_snapshots,
        plan.projection_sha256, plan.ownership_catalog_sha256, "", plan.execution_class, plan.native_execution)
    if plan.plan_sha256 != _sha(_plan_document(unhashed)):
        raise ModelRuntimeResourceGraphErrorV1("MSO014: plan hash mismatch")
    persistent = (row.context_resource_id,) + row.kv_resource_ids + (row.logits_resource_id,)
    expected_effects = (
        tuple(EffectV1(r, "READ") for r in persistent),
        tuple(EffectV1(r, "READ") for r in plan.projection.weight_resource_ids + persistent) +
            tuple(EffectV1(r, "WRITE") for r in expected_staging + (expected_logits,)),
        (EffectV1(expected_logits, "READ"),),
        tuple(EffectV1(r, "READ") for r in expected_staging + (expected_logits,)) +
            tuple(EffectV1(r, "WRITE") for r in persistent),
    )
    expected_ops = ("HOST_VALIDATE_" + plan.command, "COMPUTE_MODEL_" + plan.command,
                    "HOST_EXPORT_NEXT_LOGITS", "HOST_COMMIT_SESSION")
    nodes = plan.graph.nodes
    if (len(nodes) != 4 or tuple(n.operation_ref for n in nodes) != expected_ops
            or tuple(n.effects for n in nodes) != expected_effects
            or tuple(n.depends_on for n in nodes) != ((), (nodes[0].id,), (nodes[1].id,), (nodes[2].id,))):
        raise ModelRuntimeResourceGraphErrorV1("MSO014: exact four-node command graph required")
    try:
        expected_resolution = resolve_resource_model_execution_graph_v1(
            plan.graph, plan.logical_descriptors, plan.physical_snapshots)
    except Exception as exc:
        raise ModelRuntimeResourceGraphErrorV1(f"MSO014: resolver join failed: {exc}") from exc
    if resolution != expected_resolution:
        raise ModelRuntimeResourceGraphErrorV1("MSO014: resolution is not the exact existing-resolver result")
    if tuple(s.node_ids for s in resolution.stages) != tuple((n.id,) for n in plan.graph.nodes):
        raise ModelRuntimeResourceGraphErrorV1("MSO014: resolution staging mismatch")
    forbidden = {"PHYSICAL_SINGLE_COPY", "PHYSICAL_RELEASE", "RESIDENT", "UMA", "ZERO_COPY", "NATIVE_EXECUTION", "MEMORY_SAVINGS"}
    if forbidden.intersection(ledger.claims):
        raise ModelRuntimeResourceGraphErrorV1("MSO016: unsupported physical/native/memory claim")
    expected = bind_model_runtime_command_ledger_v1(runtime, plan, resolution, result)
    if ledger != expected:
        raise ModelRuntimeResourceGraphErrorV1("MSO014: ledger hash join mismatch")


def derive_model_runtime_resource_graph_telemetry_v1(ledgers: tuple[ModelRuntimeCommandLedgerV1, ...]) -> ModelRuntimeResourceGraphTelemetryV1:
    if type(ledgers) is not tuple or any(type(x) is not ModelRuntimeCommandLedgerV1 for x in ledgers):
        raise ModelRuntimeResourceGraphErrorV1("MSO001: telemetry requires exact ledgers")
    requested = max((x.requested_weight_bytes for x in ledgers), default=0)
    return ModelRuntimeResourceGraphTelemetryV1(requested, sum(x.plan_sha256 is not None for x in ledgers),
        sum(x.outcome == "SUCCESS" for x in ledgers), sum(x.outcome == "CANCELLED" for x in ledgers),
        sum(x.outcome == "FAILED_CLEAN" for x in ledgers), sum(x.outcome == "POISONED" for x in ledgers),
        sum(x.outcome == "SUCCESS" and x.command == "CLOSE" for x in ledgers), None, None, None, None, False)


def dump_model_runtime_command_ledger_v1(ledger: ModelRuntimeCommandLedgerV1) -> str:
    return json.dumps({name: getattr(ledger, name) for name in ledger.__dataclass_fields__},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


__all__ = tuple(name for name in globals() if name.endswith("V1") or name.startswith(("build_", "bind_", "validate_", "derive_", "dump_")))
