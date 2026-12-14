"""ModelRuntime-v1 Slice 8 logical model sharing and session-isolation evidence.

This module inspects one serial runtime from its private authoritative records.
It proves logical read-only identity joins and mutable-state non-aliasing only;
it makes no physical-copy, UMA, zero-copy, memory-saving, or OS-thread claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

from .model_runtime_load_v1 import LoadedModelStatusV1
from .model_runtime_session_v1 import (
    ProviderSessionCapabilityV1, SessionErrorV1, SessionStateV1, _snapshot,
)


@dataclass(frozen=True, slots=True)
class ModelAliasEntryV1:
    left_session_id: int
    right_session_id: int
    shared_read_only_aliases: tuple[str, ...]
    mutable_aliases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionIsolationRowV1:
    session_id: int
    session_generation: int
    revision: int
    state: SessionStateV1
    model_id: int
    model_generation: int
    base_semantic_identity: str
    loaded_logical_weight_object_identity: str
    provider_loaded_capability_identity: str
    provider_id: str
    provider_session_identity: str
    provider_session_serial: int
    context_owner_identity: str
    context_object_identity: str
    context_sha256: str
    kv_owner_identities: tuple[str, ...]
    kv_object_identities: tuple[str, ...]
    kv_full_sha256s: tuple[str, ...]
    kv_initialized_prefix_sha256s: tuple[str, ...]
    logits_owner_identity: str
    logits_object_identity: str
    logits_sha256: str
    adapter_capability: str
    adapter_allocation_identity: None
    adapter_handle: None
    adapter_bytes: int
    memory_capability: str
    memory_allocation_identity: None
    memory_handle: None
    memory_bytes: int
    session_ledger_cursor: tuple[int, ...]
    transaction_ledger_cursor: tuple[int, ...]
    provider_command_serials: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ModelSharingSnapshotV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    base_semantic_identity: str
    loaded_logical_weight_object_identity: str
    provider_loaded_capability_identity: str
    package_payload_sha256: str
    runtime_model_record_count: int
    runtime_package_record_count: int
    active_session_count: int
    session_rows: tuple[SessionIsolationRowV1, ...]
    alias_matrix: tuple[ModelAliasEntryV1, ...]
    logical_read_only_weight_sharing: bool
    physical_single_copy: bool
    uma: bool
    zero_copy: bool
    memory_savings: bool
    concurrent_os_thread_safe: bool
    claims: tuple[str, ...]


def _fail(code: str, message: str) -> None:
    raise SessionErrorV1(code, message)


def _provider_loaded_identity(provider: object) -> str:
    return f"{provider.base_weight_semantic_identity}:{provider.provider_token}"


def _storage_identity(value: object) -> int:
    while type(value) is memoryview:
        value = value.obj
    return id(value)


def _object_label(owner: str) -> str:
    return owner + ":object"


def _validate_false_claims(value: object) -> None:
    names = ("physical_single_copy", "uma", "zero_copy", "memory_savings",
             "concurrent_os_thread_safe")
    claims = tuple(getattr(value, name, None) for name in names)
    if any(type(claim) is not bool for claim in claims) or any(claims):
        _fail("MR012", "multisession evidence asserted an unproved physical, memory, or concurrency claim")


def _inspect(runtime: Any, model_capability: object) -> ModelSharingSnapshotV1:
    try:
        model = runtime._exact_current(model_capability)
    except Exception as exc:
        if getattr(exc, "diagnostics", None):
            _fail("MR010", exc.diagnostics[0].message)
        _fail("MR010", "loaded model capability is not exact and live")
    if model.status is not LoadedModelStatusV1.OPEN:
        _fail("MR010", "sharing inspection requires exact live OPEN loaded model")
    if (len(runtime._models) != 1 or len(runtime._packages) != 1
            or model.model_id not in runtime._packages
            or model.model_id not in runtime._provider_caps):
        _fail("MR010", "logical weight sharing requires exactly one runtime model/package record")
    package = runtime._packages[model.model_id]
    provider_loaded = runtime._provider_caps[model.model_id]
    loaded_claims = (provider_loaded.physical_single_copy, provider_loaded.uma,
                     provider_loaded.zero_copy)
    if any(type(claim) is not bool for claim in loaded_claims) or any(loaded_claims):
        _fail("MR012", "provider loaded-model capability asserted a false physical claim")
    if (provider_loaded.base_weight_semantic_identity != model.base_weight_semantic_identity
            or provider_loaded.provider_id != model.provider_id
            ):
        _fail("MR010", "provider loaded-model capability is not bound to loaded logical identity")
    provider_loaded_identity = _provider_loaded_identity(provider_loaded)
    records = tuple(runtime._sessions[key] for key in sorted(runtime._sessions)
                    if runtime._sessions[key].model.model_id == model.model_id)
    if runtime._active_session_counts.get(model.model_id) != len(records):
        _fail("MR010", "active-session count table does not equal authoritative live records")
    if len(records) > 8:
        _fail("MR007", "authoritative live-session budget exceeds eight")

    session_ids: set[int] = set()
    generations: set[int] = set()
    provider_tokens: set[str] = set()
    provider_serials: set[int] = set()
    context_storages: set[int] = set()
    kv_storages: set[int] = set()
    logits_storages: set[int] = set()
    all_mutable_storages: set[int] = set()
    all_owner_ids: set[str] = set()
    rows: list[SessionIsolationRowV1] = []

    for key, record in zip(sorted(runtime._sessions), records):
        cap = record.capability
        provider = record.provider_capability
        if (key != cap.session_id or cap.session_id in session_ids or cap.generation in generations
                or cap.runtime_epoch != runtime.runtime_epoch or cap.model_id != model.model_id
                or cap.model_generation != model.generation or record.model is not model
                or record.package is not package
                or cap.base_weight_semantic_identity != model.base_weight_semantic_identity
                or cap.logical_base_weight_object_identity != model.logical_base_weight_object_identity
                or cap.state is SessionStateV1.CLOSED):
            _fail("MR010", "session identity/model/generation binding is forged, duplicated, or closed")
        if type(provider) is not ProviderSessionCapabilityV1:
            _fail("MR010", "provider session capability must have exact runtime-owned type")
        provider_claims = (provider.physical_single_copy, provider.uma, provider.zero_copy)
        if any(type(claim) is not bool for claim in provider_claims) or any(provider_claims):
            _fail("MR012", "provider session capability asserted a false physical claim")
        if (runtime._provider_session_caps.get(cap.session_id) is not provider
                or provider.provider_id != model.provider_id
                or provider.provider_model_token != provider_loaded.provider_token
                or provider.provider_session_token in provider_tokens
                or provider.serial in provider_serials):
            _fail("MR010", "provider session identity is stale, duplicated, cross-model, or cross-session")
        if (type(record.tokens) is tuple or not isinstance(record.tokens, tuple)
                or len(record.tokens) != record.valid_length):
            _fail("MR010", "context must be an independently owned immutable tuple object")
        if (len(record.kv_buffers) != 4 or any(type(item) not in (bytearray, memoryview)
                                               for item in record.kv_buffers)
                or type(record.next_logits) not in (bytearray, memoryview)):
            _fail("MR010", "mutable K/V and logits storage requires exact owned buffers")
        context_storage = _storage_identity(record.tokens)
        kv_ids = tuple(_storage_identity(item) for item in record.kv_buffers)
        logits_storage = _storage_identity(record.next_logits)
        current_mutable = kv_ids + (logits_storage,)
        if (context_storage in context_storages or len(set(kv_ids)) != 4
                or any(item in all_mutable_storages for item in current_mutable)
                or logits_storage in logits_storages):
            _fail("MR010", "mutable/context object, bytearray, or memoryview storage aliases another session")
        expected_context_owner = f"session:{cap.session_id}:generation:{cap.generation}:context"
        expected_kv_owners = tuple(
            f"session:{cap.session_id}:generation:{cap.generation}:layer:{index // 2}:{'K' if index % 2 == 0 else 'V'}"
            for index in range(4)
        )
        expected_logits_owner = f"session:{cap.session_id}:generation:{cap.generation}:logits"
        owners = (record.context_owner_identity,) + tuple(record.kv_owner_identities) + (record.logits_owner_identity,)
        if (record.context_owner_identity != expected_context_owner
                or tuple(record.kv_owner_identities) != expected_kv_owners
                or record.logits_owner_identity != expected_logits_owner
                or len(set(owners)) != 6 or any(owner in all_owner_ids for owner in owners)):
            _fail("MR010", "session mutable owner metadata is wrong, duplicated, or cross-attributed")
        if record.adapter_capability != "NONE" or record.memory_capability != "NONE":
            _fail("MR010", "Slice 8 permits only explicit NONE adapter and memory capabilities")
        recomputed = _snapshot(record)
        if record.snapshot != recomputed:
            _fail("MR010", "session mutation is not reflected exactly in its own immutable snapshot")
        facts = tuple(fact for fact in runtime._session_ledger
                      if getattr(fact, "session_id", None) == cap.session_id)
        if any(any(type(claim) is not bool or claim for claim in (
            fact.physical_single_copy, fact.uma, fact.zero_copy
        )) for fact in facts):
            _fail("MR012", "session ledger asserted a false physical sharing claim")
        if not facts or any(
            fact.model_id != model.model_id or fact.model_generation != model.generation
            or fact.session_generation != cap.generation
            or fact.logical_base_weight_object_identity != model.logical_base_weight_object_identity
            or fact.base_weight_semantic_identity != model.base_weight_semantic_identity
            or fact.provider_session_serial != provider.serial
            for fact in facts
        ):
            _fail("MR010", "session ledger facts are missing or cross-attributed")
        if facts[-1].revision_after != cap.revision:
            _fail("MR010", "session ledger cursor does not reach current revision")
        transaction_facts = tuple(
            fact.fact_sequence for fact in runtime._transaction_ledger
            if getattr(fact, "session_id", None) == cap.session_id
        )
        provider_commands = tuple(
            fact.provider_command_serial for fact in facts if fact.provider_command_serial
        )
        row = SessionIsolationRowV1(
            cap.session_id, cap.generation, cap.revision, cap.state, model.model_id,
            model.generation, model.base_weight_semantic_identity,
            model.logical_base_weight_object_identity, provider_loaded_identity,
            provider.provider_id, provider.provider_session_token, provider.serial,
            record.context_owner_identity, _object_label(record.context_owner_identity),
            recomputed.context_sha256, tuple(record.kv_owner_identities),
            tuple(_object_label(owner) for owner in record.kv_owner_identities),
            tuple(item.full_sha256 for item in recomputed.kv_buffers),
            tuple(item.initialized_prefix_sha256 for item in recomputed.kv_buffers),
            record.logits_owner_identity, _object_label(record.logits_owner_identity),
            recomputed.logits_sha256, "NONE", None, None, 0, "NONE", None, None, 0,
            tuple(fact.fact_sequence for fact in facts), transaction_facts, provider_commands,
        )
        rows.append(row)
        session_ids.add(cap.session_id); generations.add(cap.generation)
        provider_tokens.add(provider.provider_session_token); provider_serials.add(provider.serial)
        context_storages.add(context_storage); kv_storages.update(kv_ids)
        logits_storages.add(logits_storage); all_mutable_storages.update(current_mutable)
        all_owner_ids.update(owners)

    live_ids = {record.capability.session_id for record in records}
    if any(getattr(fact, "session_id", None) not in live_ids
           for fact in runtime._session_ledger
           if getattr(fact, "model_id", None) == model.model_id
           and getattr(fact, "session_id", None) is not None
           and getattr(fact, "state_after", None) is not SessionStateV1.CLOSED
           and getattr(fact, "session_id", None) not in runtime._closed_sessions):
        _fail("MR010", "session ledger contains a cross-attributed live fact")

    shared = ("loaded_model_capability", "validated_package_payload",
              "provider_loaded_model_capability", "logical_base_weights")
    aliases = tuple(ModelAliasEntryV1(left.session_id, right.session_id, shared, ())
                    for index, left in enumerate(rows) for right in rows[index + 1:])
    return ModelSharingSnapshotV1(
        runtime.runtime_epoch, model.model_id, model.generation,
        model.base_weight_semantic_identity, model.logical_base_weight_object_identity,
        provider_loaded_identity, package.package_sha256, len(runtime._models),
        len(runtime._packages), len(rows), tuple(rows), aliases, True,
        False, False, False, False, False,
        ("LOGICAL_READ_ONLY_WEIGHT_IDENTITY", "SERIAL_SINGLE_OWNER_RUNTIME",
         "NO_PHYSICAL_SINGLE_COPY_CLAIM", "NO_UMA_CLAIM", "NO_ZERO_COPY_CLAIM",
         "NO_MEMORY_SAVINGS_CLAIM", "NO_CONCURRENT_OS_THREAD_CLAIM"),
    )


def inspect_model_sharing_v1(runtime: Any, model_capability: object) -> ModelSharingSnapshotV1:
    return _inspect(runtime, model_capability)


def validate_model_sharing_v1(runtime: Any, model_capability: object,
                              evidence: object) -> ModelSharingSnapshotV1:
    if type(evidence) is not ModelSharingSnapshotV1:
        _fail("MR010", "sharing evidence must have exact immutable ModelSharingSnapshotV1 type")
    _validate_false_claims(evidence)
    recomputed = _inspect(runtime, model_capability)
    if evidence != recomputed:
        _fail("MR010", "sharing evidence does not equal recomputation from runtime internals")
    return evidence


__all__ = (
    "ModelAliasEntryV1", "ModelSharingSnapshotV1", "SessionIsolationRowV1",
    "inspect_model_sharing_v1", "validate_model_sharing_v1",
)
