"""Authoritative logical ownership join for private ModelRuntime-v1 resources."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from enum import Enum
import hashlib
import json
from typing import Any

from .model_runtime_session_v1 import SessionCapabilityV1, SessionStateV1

SCHEMA_V1 = "relativity.model-runtime.session-ownership/v1"
MSO_DIAGNOSTIC_CODES_V1 = tuple(f"MSO{i:03d}" for i in range(1, 17))


@dataclass(frozen=True, slots=True)
class ModelSessionOwnershipDiagnosticV1:
    code: str
    path: str
    message: str


class ModelSessionOwnershipErrorV1(ValueError):
    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ModelSessionOwnershipDiagnosticV1) -> None:
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value); return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen ownership error")
        object.__setattr__(self, name, value)


class PersistentResourceRoleV1(str, Enum):
    SESSION_CONTEXT = "SESSION_CONTEXT"
    SESSION_KV = "SESSION_KV"
    SESSION_LOGITS = "SESSION_LOGITS"


class PersistentResourceStatusV1(str, Enum):
    LIVE = "LIVE"
    QUARANTINED = "QUARANTINED"
    RETIRED = "RETIRED"


class OwnershipStateV1(str, Enum):
    OPEN = "OPEN"
    POISONED = "POISONED"
    CLOSED = "CLOSED"


@dataclass(frozen=True, slots=True)
class PersistentResourceOwnershipEntryV1:
    resource_id: str
    role: PersistentResourceRoleV1
    allocation_id: str
    allocation_generation: int
    status: PersistentResourceStatusV1


@dataclass(frozen=True, slots=True)
class ModelGenerationOwnershipV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    model_arena_id: str
    resource_ids: tuple[str, ...]
    allocation_keys: tuple[tuple[str, int], ...]
    ownership_sha256: str


@dataclass(frozen=True, slots=True)
class CommandPlanOwnershipV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    session_id: int
    session_generation: int
    plan_generation: int
    plan_arena_id: str
    resource_ids: tuple[str, ...]
    allocation_keys: tuple[tuple[str, int], ...]
    ownership_sha256: str


@dataclass(frozen=True, slots=True)
class ModelSessionOwnershipV1:
    schema: str
    runtime_epoch: int
    model_id: int
    model_generation: int
    session_id: int
    session_generation: int
    session_arena_id: str
    owner_capability_digest: str
    observed_revision: int
    observed_session_state: str
    ownership_state: OwnershipStateV1
    opened_fact_sequence: int
    closed_revision: int | None
    close_fact_sequence: int | None
    persistent_resource_entries: tuple[PersistentResourceOwnershipEntryV1, ...]
    projection_sha256: str


def _fail(code: str, path: str, message: str) -> None:
    raise ModelSessionOwnershipErrorV1(ModelSessionOwnershipDiagnosticV1(code, path, message))


def _sha(document: object) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def capability_digest_v1(capability: SessionCapabilityV1) -> str:
    return _sha([capability.runtime_epoch, capability.model_id, capability.model_generation,
                 capability.logical_base_weight_object_identity, capability.base_weight_semantic_identity,
                 capability.session_id, capability.generation, capability.revision, capability.state.value])


def _document(value: ModelSessionOwnershipV1) -> dict[str, object]:
    return {
        "schema": value.schema, "runtime_epoch": value.runtime_epoch, "model_id": value.model_id,
        "model_generation": value.model_generation, "session_id": value.session_id,
        "session_generation": value.session_generation, "session_arena_id": value.session_arena_id,
        "owner_capability_digest": value.owner_capability_digest,
        "observed_revision": value.observed_revision,
        "observed_session_state": value.observed_session_state,
        "ownership_state": value.ownership_state.value,
        "opened_fact_sequence": value.opened_fact_sequence,
        "closed_revision": value.closed_revision, "close_fact_sequence": value.close_fact_sequence,
        "persistent_resource_entries": [
            {"resource_id": e.resource_id, "role": e.role.value, "allocation_id": e.allocation_id,
             "allocation_generation": e.allocation_generation, "status": e.status.value}
            for e in value.persistent_resource_entries],
        "projection_sha256": value.projection_sha256,
    }


def dump_model_session_ownership_v1(value: ModelSessionOwnershipV1) -> str:
    if type(value) is not ModelSessionOwnershipV1:
        _fail("MSO001", "ownership", "must be an exact ModelSessionOwnershipV1")
    return json.dumps(_document(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def build_model_session_ownership_v1(runtime: Any, model: Any, capability: SessionCapabilityV1,
                                     entries: tuple[PersistentResourceOwnershipEntryV1, ...],
                                     projection_sha256: str) -> ModelSessionOwnershipV1:
    live = runtime._sessions.get(capability.session_id)
    closed = runtime._closed_sessions.get(capability.session_id)
    if live is not None and live.capability is capability:
        state = OwnershipStateV1.POISONED if capability.state is SessionStateV1.POISONED else OwnershipStateV1.OPEN
        status = PersistentResourceStatusV1.QUARANTINED if state is OwnershipStateV1.POISONED else PersistentResourceStatusV1.LIVE
        close_revision = close_sequence = None
    elif closed is not None and closed[1] is capability:
        state, status = OwnershipStateV1.CLOSED, PersistentResourceStatusV1.RETIRED
        close_revision = capability.revision
        close_sequence = closed[2].fact.fact_sequence
    else:
        _fail("MSO003", "capability", "capability is copied, stale, foreign, or superseded")
    normalized = tuple(PersistentResourceOwnershipEntryV1(e.resource_id, e.role, e.allocation_id,
                                                            e.allocation_generation, status) for e in entries)
    opened = next((f.fact_sequence for f in runtime._session_ledger
                   if getattr(f, "command", None) == "OPEN" and getattr(f, "session_id", None) == capability.session_id), 0)
    return ModelSessionOwnershipV1(
        SCHEMA_V1, runtime.runtime_epoch, model.model_id, model.generation,
        capability.session_id, capability.generation,
        f"runtime:{runtime.runtime_epoch}:model:{model.model_id}:{model.generation}:session:{capability.session_id}:{capability.generation}:arena",
        capability_digest_v1(capability), capability.revision, capability.state.value, state, opened,
        close_revision, close_sequence, normalized, projection_sha256)


def validate_model_session_ownership_v1(runtime: Any, model: Any, capability: object,
                                        ownership: object) -> None:
    if type(ownership) is not ModelSessionOwnershipV1:
        _fail("MSO001", "ownership", "must be an exact frozen ownership record")
    o = ownership
    if (type(o.schema) is not str or o.schema != SCHEMA_V1
            or any(type(x) is not int for x in (o.runtime_epoch, o.model_id, o.model_generation,
                                                o.session_id, o.session_generation, o.observed_revision,
                                                o.opened_fact_sequence))
            or type(o.session_arena_id) is not str or type(o.owner_capability_digest) is not str
            or type(o.observed_session_state) is not str or type(o.ownership_state) is not OwnershipStateV1
            or (o.closed_revision is not None and type(o.closed_revision) is not int)
            or (o.close_fact_sequence is not None and type(o.close_fact_sequence) is not int)
            or type(o.persistent_resource_entries) is not tuple or type(o.projection_sha256) is not str):
        _fail("MSO001", "ownership", "ownership tree is malformed")
    if (o.runtime_epoch, o.model_id, o.model_generation, o.session_id, o.session_generation) != (
            runtime.runtime_epoch, model.model_id, model.generation,
            getattr(capability, "session_id", None), getattr(capability, "generation", None)):
        _fail("MSO002", "ownership.session_arena_id", "arena does not bind exact generations")
    expected_arena = f"runtime:{o.runtime_epoch}:model:{o.model_id}:{o.model_generation}:session:{o.session_id}:{o.session_generation}:arena"
    if o.session_arena_id != expected_arena:
        _fail("MSO002", "ownership.session_arena_id", "arena identity is not exact")
    live = runtime._sessions.get(o.session_id)
    closed = runtime._closed_sessions.get(o.session_id)
    authoritative = live.capability if live is not None else closed[1] if closed is not None else None
    if type(capability) is not SessionCapabilityV1 or capability is not authoritative:
        _fail("MSO003", "capability", "capability identity is not runtime-authoritative")
    if o.owner_capability_digest != capability_digest_v1(capability) or o.observed_revision != capability.revision:
        _fail("MSO003", "capability", "capability digest or revision is stale")
    if o.observed_session_state != capability.state.value:
        _fail("MSO006", "observed_session_state", "observed state contradicts authoritative capability")
    entries = o.persistent_resource_entries
    if any(type(e) is not PersistentResourceOwnershipEntryV1 for e in entries):
        _fail("MSO001", "persistent_resource_entries", "entries must be exact and unaliased")
    if len({id(e) for e in entries}) != len(entries):
        _fail("MSO001", "persistent_resource_entries", "entry alias is forbidden")
    for e in entries:
        if (type(e.resource_id) is not str or type(e.role) is not PersistentResourceRoleV1
                or type(e.allocation_id) is not str or type(e.allocation_generation) is not int
                or type(e.status) is not PersistentResourceStatusV1 or not e.resource_id
                or not e.allocation_id or e.allocation_generation < 1):
            _fail("MSO001", "persistent_resource_entries", "entry fields require exact closed types")
    roles = tuple(e.role for e in entries)
    expected_roles = ((PersistentResourceRoleV1.SESSION_CONTEXT,) +
                      (PersistentResourceRoleV1.SESSION_KV,) * 4 +
                      (PersistentResourceRoleV1.SESSION_LOGITS,))
    if len(entries) != 6 or roles != expected_roles:
        _fail("MSO004", "persistent_resource_entries", "coverage must be one context, four K/V, one logits")
    if len({e.resource_id for e in entries}) != 6 or len({(e.allocation_id, e.allocation_generation) for e in entries}) != 6:
        _fail("MSO010", "persistent_resource_entries", "resource/allocation identities must be unique")
    if o.ownership_state is OwnershipStateV1.OPEN:
        if live is None or capability.state not in {SessionStateV1.FRESH, SessionStateV1.ACTIVE} or any(e.status is not PersistentResourceStatusV1.LIVE for e in entries) or o.closed_revision is not None or o.close_fact_sequence is not None:
            _fail("MSO006", "ownership_state", "OPEN contradicts authoritative live state")
    elif o.ownership_state is OwnershipStateV1.POISONED:
        if live is None or capability.state is not SessionStateV1.POISONED or any(e.status is not PersistentResourceStatusV1.QUARANTINED for e in entries):
            _fail("MSO007", "ownership_state", "POISONED must remain owned and quarantined")
    elif o.ownership_state is OwnershipStateV1.CLOSED:
        if closed is None or closed[1] is not capability or capability.state is not SessionStateV1.CLOSED or any(e.status is not PersistentResourceStatusV1.RETIRED for e in entries):
            _fail("MSO008", "ownership_state", "CLOSED requires exact successful tombstone")
        if o.closed_revision != capability.revision or o.close_fact_sequence != closed[2].fact.fact_sequence:
            _fail("MSO009", "close_fact_sequence", "retirement lacks exact successful close fact")
    else:
        _fail("MSO001", "ownership_state", "ownership state is nonexact")
    opened = tuple(f for f in runtime._session_ledger
                   if getattr(f, "command", None) == "OPEN" and getattr(f, "session_id", None) == o.session_id)
    if (len(opened) != 1 or type(o.opened_fact_sequence) is not int
            or o.opened_fact_sequence != opened[0].fact_sequence):
        _fail("MSO009", "opened_fact_sequence", "opening fact is not exact")


def validate_projection_ownership_catalog_v1(projection: object) -> None:
    """Validate the ownership half of a projection without invoking RM/graph seams."""
    model_owner = getattr(projection, "model_ownership", None)
    rows = getattr(projection, "session_facts", None)
    if type(model_owner) is not ModelGenerationOwnershipV1 or type(rows) is not tuple:
        _fail("MSO001", "projection.ownership", "ownership catalog records must be exact")
    if (any(type(x) is not int for x in (model_owner.runtime_epoch, model_owner.model_id,
                                         model_owner.model_generation))
            or type(model_owner.model_arena_id) is not str
            or type(model_owner.resource_ids) is not tuple
            or type(model_owner.allocation_keys) is not tuple
            or type(model_owner.ownership_sha256) is not str
            or any(type(x) is not str for x in model_owner.resource_ids)
            or any(type(k) is not tuple or len(k) != 2 or type(k[0]) is not str or type(k[1]) is not int
                   for k in model_owner.allocation_keys)):
        _fail("MSO001", "projection.model_ownership", "model owner fields require exact types")
    if (model_owner.runtime_epoch, model_owner.model_id, model_owner.model_generation) != (
            getattr(projection, "runtime_epoch", None), getattr(projection, "model_id", None),
            getattr(projection, "model_generation", None)):
        _fail("MSO002", "projection.model_ownership", "model owner generations mismatch")
    expected_arena = (f"runtime:{model_owner.runtime_epoch}:model:{model_owner.model_id}:"
                      f"{model_owner.model_generation}:arena")
    expected_hash = _sha([model_owner.runtime_epoch, model_owner.model_id, model_owner.model_generation,
                          expected_arena, list(model_owner.resource_ids), list(model_owner.allocation_keys)])
    if (model_owner.model_arena_id != expected_arena or len(model_owner.resource_ids) != 28
            or len(set(model_owner.resource_ids)) != 28 or len(set(model_owner.allocation_keys)) != 28
            or model_owner.ownership_sha256 != expected_hash):
        _fail("MSO010", "projection.model_ownership", "model allocations must be unique")
    for row in rows:
        owner = getattr(row, "ownership", None)
        capability = getattr(row, "capability", None)
        if type(owner) is not ModelSessionOwnershipV1 or type(capability) is not SessionCapabilityV1:
            _fail("MSO001", "projection.session_ownership", "session owner/capability must be exact")
        if owner.owner_capability_digest != capability_digest_v1(capability):
            _fail("MSO003", "projection.session_ownership", "capability digest mismatch")
        if owner.projection_sha256 != getattr(projection, "projection_sha256", None):
            _fail("MSO014", "projection.session_ownership", "ownership/projection hash mismatch")


__all__ = tuple(name for name in globals() if name.endswith("V1") or name.startswith(("build_", "validate_", "dump_", "capability_")))
