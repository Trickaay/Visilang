"""ModelRuntime-v1 Slice 6 fixed-capacity session/KV transactions."""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from .model_runtime_load_v1 import (
    U64_MAX_V1, LoadedModelCapabilityV1, LoadedModelStatusV1, ModelLoadErrorV1,
)

_CAPACITY = 8
_BUFFER_BYTES = 2 * _CAPACITY * 4 * 4
_ATOL = 1.0e-5
_RTOL = 1.0e-4


class _OwnedContextTupleV1(tuple):
    """A distinct immutable empty context object for each session."""

    __slots__ = ()

    def __new__(cls, values: tuple[int, ...] = ()):
        return tuple.__new__(cls, values)


@dataclass(frozen=True, slots=True)
class SessionDiagnosticV1:
    code: str
    message: str


class SessionErrorV1(ValueError):
    __slots__ = ("diagnostics", "result")

    def __init__(self, code: str, message: str):
        self.diagnostics = (SessionDiagnosticV1(code, message),)
        self.result = None
        super().__init__(f"{code}: {message}")


class SessionStateV1(str, Enum):
    FRESH = "FRESH"
    ACTIVE = "ACTIVE"
    POISONED = "POISONED"
    CLOSED = "CLOSED"


@dataclass(frozen=True, slots=True)
class SessionOpenPlanV1:
    context_capacity: int
    batch_size: int
    adapter_view: tuple[()]
    memory_view: tuple[()]
    expected_model_generation: int


@dataclass(frozen=True, slots=True)
class SessionCapabilityV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    logical_base_weight_object_identity: str
    base_weight_semantic_identity: str
    session_id: int
    generation: int
    revision: int
    state: SessionStateV1


@dataclass(frozen=True, slots=True)
class ProviderSessionCapabilityV1:
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    provider_model_token: str
    provider_session_token: str
    serial: int
    capacity: int
    batch_size: int
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class ProviderSessionCommandV1:
    operation: str
    provider_session_serial: int
    command_serial: int
    computation: object
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class SessionKVBufferSnapshotV1:
    layer_index: int
    kind: str
    shape: tuple[int, int, int]
    data: bytes
    initialized_intervals: tuple[tuple[int, int], ...]
    full_sha256: str
    initialized_prefix_sha256: str
    owned_buffer_identity: str


@dataclass(frozen=True, slots=True)
class SessionSnapshotV1:
    runtime_epoch: int
    model_id: int
    model_generation: int
    logical_base_weight_object_identity: str
    base_weight_semantic_identity: str
    session_id: int
    session_generation: int
    revision: int
    state: SessionStateV1
    capacity: int
    batch_size: int
    token_ids: tuple[int, ...]
    valid_length: int
    context_sha256: str
    kv_buffers: tuple[SessionKVBufferSnapshotV1, ...]
    next_logits: bytes
    logits_sha256: str
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class SessionLedgerFactV1:
    fact_sequence: int
    command: str
    runtime_epoch: int
    model_id: int
    model_generation: int
    logical_base_weight_object_identity: str
    base_weight_semantic_identity: str
    session_id: int
    session_generation: int
    revision_before: int
    revision_after: int
    state_before: SessionStateV1
    state_after: SessionStateV1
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


@dataclass(frozen=True, slots=True)
class SessionCommandResultV1:
    capability_before: SessionCapabilityV1 | None
    capability_after: SessionCapabilityV1
    snapshot: SessionSnapshotV1 | None
    next_logits: bytes | None
    fact: object
    outcome: str = "SUCCESS"
    command: object = None
    success: bool = True


class _SessionRecordV1:
    __slots__ = ("capability", "model", "package", "provider_capability", "tokens",
                 "valid_length", "kv_buffers", "next_logits", "snapshot", "evidence",
                 "context_owner_identity", "kv_owner_identities", "logits_owner_identity",
                 "adapter_capability", "memory_capability")

    def __init__(self, capability: SessionCapabilityV1, model: LoadedModelCapabilityV1,
                 package: object, provider_capability: ProviderSessionCapabilityV1):
        self.capability = capability
        self.model = model
        self.package = package
        self.provider_capability = provider_capability
        sid = capability.session_id
        generation = capability.generation
        self.tokens: tuple[int, ...] = _OwnedContextTupleV1()
        self.valid_length = 0
        self.kv_buffers = tuple(bytearray(_BUFFER_BYTES) for _ in range(4))
        self.next_logits = bytearray()
        self.snapshot: SessionSnapshotV1 | None = None
        self.evidence: object | None = None
        self.context_owner_identity = f"session:{sid}:generation:{generation}:context"
        self.kv_owner_identities = tuple(
            f"session:{sid}:generation:{generation}:layer:{index // 2}:{'K' if index % 2 == 0 else 'V'}"
            for index in range(4)
        )
        self.logits_owner_identity = f"session:{sid}:generation:{generation}:logits"
        self.adapter_capability = "NONE"
        self.memory_capability = "NONE"


def _fail(code: str, message: str) -> None:
    raise SessionErrorV1(code, message)


def _context_hash(tokens: tuple[int, ...]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<H", token) for token in tokens)).hexdigest()


def _prefix_bytes(blob: bytes | bytearray, length: int) -> bytes:
    return b"".join(bytes(blob[((head * _CAPACITY + position) * 4) * 4:
                               ((head * _CAPACITY + position + 1) * 4) * 4])
                    for head in range(2) for position in range(length))


def _tail_is_zero(blob: bytes | bytearray, length: int) -> bool:
    for head in range(2):
        start = ((head * _CAPACITY + length) * 4) * 4
        end = ((head + 1) * _CAPACITY * 4) * 4
        if bytes(blob[start:end]) != bytes(end - start):
            return False
    return True


def _snapshot(record: _SessionRecordV1) -> SessionSnapshotV1:
    cap = record.capability
    kv = []
    for index, buffer in enumerate(record.kv_buffers):
        data = bytes(buffer)
        prefix = _prefix_bytes(buffer, record.valid_length)
        kv.append(SessionKVBufferSnapshotV1(
            index // 2, "K" if index % 2 == 0 else "V", (2, 8, 4), data,
            ((0, record.valid_length),) if record.valid_length else (),
            hashlib.sha256(data).hexdigest(), hashlib.sha256(prefix).hexdigest(),
            record.kv_owner_identities[index],
        ))
    provider = record.provider_capability
    return SessionSnapshotV1(
        cap.runtime_epoch, cap.model_id, cap.model_generation,
        cap.logical_base_weight_object_identity, cap.base_weight_semantic_identity,
        cap.session_id, cap.generation, cap.revision, cap.state, 8, 1,
        record.tokens, record.valid_length, _context_hash(record.tokens), tuple(kv),
        bytes(record.next_logits), hashlib.sha256(record.next_logits).hexdigest(),
        provider.provider_id, provider.provider_build_sha256, provider.provider_source_sha256,
        False, False, False,
    )


def _validate_provider_claims(value: object) -> None:
    claims = (getattr(value, "physical_single_copy", None), getattr(value, "uma", None),
              getattr(value, "zero_copy", None))
    if any(type(claim) is not bool for claim in claims) or any(claims):
        _fail("MR012", "provider session result asserted an unproved or nonexact physical claim")


def _exact_session(runtime: Any, capability: object) -> _SessionRecordV1:
    if type(capability) is not SessionCapabilityV1:
        _fail("MR010", "session capability must have exact runtime-issued type")
    record = runtime._sessions.get(capability.session_id)
    if (record is None or record.capability is not capability
            or capability.runtime_epoch != runtime.runtime_epoch):
        _fail("MR010", "session capability is stale, copied, foreign, or superseded")
    model = runtime._models.get(capability.model_id)
    if (model is not record.model or model.generation != capability.model_generation
            or model.status is not LoadedModelStatusV1.OPEN):
        _fail("MR010", "session is not bound to the exact live model generation")
    return record


def _validate_tail(record: _SessionRecordV1) -> None:
    if (len(record.kv_buffers) != 4 or any(type(blob) is not bytearray or len(blob) != _BUFFER_BYTES
                                          for blob in record.kv_buffers)
            or any(not _tail_is_zero(blob, record.valid_length) for blob in record.kv_buffers)):
        _fail("MR011", "fixed-capacity K/V ownership, size, or zero tail was mutated")


def open_session_v1(runtime: Any, model_capability: object, plan: object) -> SessionCapabilityV1:
    if runtime._next_session_id > U64_MAX_V1:
        _fail("MR010", "session identity/generation sequence is exhausted")
    try:
        model = runtime._exact_current(model_capability)
    except ModelLoadErrorV1 as exc:
        _fail("MR010", exc.diagnostics[0].message)
    if model.status is not LoadedModelStatusV1.OPEN:
        _fail("MR010", "open session requires exact live OPEN model")
    if type(plan) is not SessionOpenPlanV1:
        _fail("MR010", "open plan must be exact SessionOpenPlanV1")
    if (type(plan.context_capacity) is not int or plan.context_capacity != 8
            or type(plan.batch_size) is not int or plan.batch_size != 1
            or type(plan.adapter_view) is not tuple or plan.adapter_view != ()
            or type(plan.memory_view) is not tuple or plan.memory_view != ()): 
        _fail("MR007", "session plan must be exact capacity 8, batch 1, and empty views")
    if type(plan.expected_model_generation) is not int or plan.expected_model_generation != model.generation:
        _fail("MR010", "session plan expected model generation is stale")
    live_count = sum(record.model.model_id == model.model_id for record in runtime._sessions.values())
    if runtime._active_session_counts.get(model.model_id, 0) != live_count:
        _fail("MR010", "live-session count table does not match exact runtime records")
    if live_count >= 8:
        _fail("MR007", "maximum eight live sessions for model reached")
    provider_model = runtime._provider_caps[model.model_id]
    try:
        raw = runtime._provider.open_session(provider_model, plan)
    except Exception as exc:
        _fail("MR011", f"provider open session failed: {type(exc).__name__}")
    if type(raw) is not ProviderSessionCapabilityV1:
        _fail("MR011", "provider open returned nonexact capability")
    _validate_provider_claims(raw)
    if (raw.provider_id != model.provider_id or raw.provider_build_sha256 != model.provider_build_sha256
            or raw.provider_source_sha256 != model.provider_source_sha256
            or raw.provider_model_token != provider_model.provider_token
            or type(raw.provider_session_token) is not str or not raw.provider_session_token
            or type(raw.serial) is not int or raw.serial < 1 or raw.capacity != 8 or raw.batch_size != 1):
        _fail("MR011", "provider session capability does not bind exact open plan/model")
    sid = runtime._next_session_id
    cap = SessionCapabilityV1(runtime.runtime_epoch, model.model_id, model.generation,
                              model.logical_base_weight_object_identity,
                              model.base_weight_semantic_identity, sid, sid, 0,
                              SessionStateV1.FRESH)
    record = _SessionRecordV1(cap, model, runtime._packages[model.model_id], raw)
    record.snapshot = _snapshot(record)
    fact = _fact(runtime, record, "OPEN", 0, 0, SessionStateV1.FRESH,
                 SessionStateV1.FRESH, None, "open_session", raw.serial, 0,
                 0, 0, 0.0, 0.0, True)
    runtime._sessions = {**runtime._sessions, sid: record}
    runtime._provider_session_caps = {**runtime._provider_session_caps, sid: raw}
    runtime._active_session_counts[model.model_id] = live_count + 1
    runtime._session_ledger = runtime._session_ledger + (fact,)
    runtime._next_session_id = sid + 1
    return cap


def inspect_session_v1(runtime: Any, capability: object) -> SessionCapabilityV1:
    record = _exact_session(runtime, capability)
    if record.capability.state is SessionStateV1.POISONED:
        _fail("MR010", "poisoned session permits only inspect_evidence and close")
    return record.capability


def snapshot_session_v1(runtime: Any, capability: object) -> SessionSnapshotV1:
    record = _exact_session(runtime, capability)
    if record.capability.state is SessionStateV1.POISONED:
        _fail("MR010", "poisoned session snapshot is nonauthoritative; use inspect_evidence")
    assert record.snapshot is not None
    return record.snapshot


def _fixed_from_staging(rows: bytes, length: int) -> bytearray:
    output = bytearray(_BUFFER_BYTES)
    row_bytes = 4 * 4
    for head in range(2):
        source = head * length * row_bytes
        target = head * _CAPACITY * row_bytes
        output[target:target + length * row_bytes] = rows[source:source + length * row_bytes]
    return output


def _metrics(left: bytes, right: bytes) -> tuple[float, float, int, bool]:
    lv = tuple(x for (x,) in struct.iter_unpack("<f", left))
    rv = tuple(x for (x,) in struct.iter_unpack("<f", right))
    if len(lv) != len(rv) or any(not math.isfinite(x) for x in lv + rv):
        return math.inf, math.inf, min(len(lv), len(rv)), False
    max_abs = 0.0; max_rel = 0.0; passed = True
    for a, b in zip(lv, rv):
        difference = abs(a - b)
        relative = difference / max(abs(b), 1.1754943508222875e-38)
        max_abs = max(max_abs, difference); max_rel = max(max_rel, relative)
        if difference > _ATOL + _RTOL * abs(b):
            passed = False
    return max_abs, max_rel, len(lv), passed


def _reference_metrics(buffers: tuple[bytearray, ...], logits: bytes, reference: object,
                       length: int) -> tuple[float, float, int, int]:
    max_abs = 0.0; max_rel = 0.0; compared_kv = 0
    abs_error, rel_error, compared_logits, passed = _metrics(logits, reference.next_logits)
    max_abs = max(max_abs, abs_error); max_rel = max(max_rel, rel_error)
    if not passed or compared_logits != 258:
        _fail("MR011", "cached/full reference next-logit parity failed")
    for layer in range(2):
        ref = reference.provider_kv[layer]
        for index, expected in ((layer * 2, ref.key_rows), (layer * 2 + 1, ref.value_rows)):
            actual = _prefix_bytes(buffers[index], length)
            a, r, count, ok = _metrics(actual, expected)
            max_abs = max(max_abs, a); max_rel = max(max_rel, r); compared_kv += count
            if not ok or count != 2 * length * 4:
                _fail("MR011", "cached/full reference committed K/V parity failed")
    return max_abs, max_rel, compared_logits, compared_kv


def _provider_command(runtime: Any, record: _SessionRecordV1, operation: str,
                      computation: object) -> ProviderSessionCommandV1:
    method = runtime._provider.prefill if operation == "prefill" else runtime._provider.decode_one
    try:
        result = method(record.provider_capability, computation)
    except Exception as exc:
        _fail("MR011", f"provider {operation} failed: {type(exc).__name__}")
    if type(result) is not ProviderSessionCommandV1:
        _fail("MR011", f"provider {operation} returned nonexact command")
    _validate_provider_claims(result)
    if (result.operation != operation or result.provider_session_serial != record.provider_capability.serial
            or type(result.command_serial) is not int or result.command_serial < 1):
        _fail("MR011", f"provider {operation} command facts do not bind session")
    return result


def _fact(runtime: Any, record: _SessionRecordV1, command: str, before: int, after: int,
          state_before: SessionStateV1, state_after: SessionStateV1, position: int | None,
          operation: str, provider_session_serial: int, provider_command_serial: int,
          compared_logits: int, compared_kv: int, max_abs: float, max_rel: float,
          passed: bool) -> SessionLedgerFactV1:
    snapshot = record.snapshot if record.snapshot is not None else _snapshot(record)
    return SessionLedgerFactV1(
        len(runtime._session_ledger) + 1, command, runtime.runtime_epoch,
        record.model.model_id, record.model.generation,
        record.model.logical_base_weight_object_identity,
        record.model.base_weight_semantic_identity, record.capability.session_id,
        record.capability.generation, before, after, state_before, state_after, position,
        snapshot.context_sha256, tuple(item.full_sha256 for item in snapshot.kv_buffers),
        tuple(item.initialized_prefix_sha256 for item in snapshot.kv_buffers),
        snapshot.logits_sha256, record.provider_capability.provider_id,
        record.provider_capability.provider_build_sha256,
        record.provider_capability.provider_source_sha256, operation,
        provider_session_serial, provider_command_serial, compared_logits, compared_kv,
        max_abs, max_rel, passed, False, False, False,
    )


def prefill_session_v1(runtime: Any, capability: object, token_ids: object, *,
                       expected_revision: object) -> SessionCommandResultV1:
    record = _exact_session(runtime, capability)
    if record.capability.state is not SessionStateV1.FRESH or record.capability.revision != 0:
        _fail("MR010", "prefill requires exact FRESH revision zero session")
    if type(expected_revision) is not int or expected_revision != 0:
        _fail("MR010", "prefill expected revision is stale")
    if type(token_ids) is not tuple or not 1 <= len(token_ids) <= 8:
        _fail("MR007", "prefill tokens must be exact nonempty tuple length 1..8")
    if any(type(token) is not int or not 0 <= token <= 257 for token in token_ids):
        _fail("MR010", "prefill token IDs must be exact integers in 0..257")
    _validate_tail(record)
    from .model_runtime_prefill_v1 import build_prefill_parity_evidence_v1, compute_prefill_v1
    from .model_runtime_reference_v1 import compute_reference_prefill_v1
    try:
        candidate = compute_prefill_v1(record.package, token_ids)
        reference = compute_reference_prefill_v1(record.package, token_ids)
        evidence = build_prefill_parity_evidence_v1(record.package, token_ids,
                                                     candidate=candidate, reference=reference)
    except Exception as exc:
        code = getattr(exc, "diagnostics", (SessionDiagnosticV1("MR011", ""),))[0].code
        _fail("MR007" if code == "MR007" else "MR011", "prefill staging/parity failed closed")
    provider = _provider_command(runtime, record, "prefill", candidate)
    if provider.computation is not candidate:
        _fail("MR011", "provider prefill changed validated staging object")
    buffers = tuple(item for staged in candidate.provider_kv
                    for item in (_fixed_from_staging(staged.key_rows, len(token_ids)),
                                 _fixed_from_staging(staged.value_rows, len(token_ids))))
    max_abs = max(item.max_abs_error for item in evidence.comparisons)
    max_rel = max(item.max_relative_error for item in evidence.comparisons)
    compared_logits = 258
    compared_kv = 4 * len(token_ids) * 8
    after = SessionCapabilityV1(
        capability.runtime_epoch, capability.model_id, capability.model_generation,
        capability.logical_base_weight_object_identity, capability.base_weight_semantic_identity,
        capability.session_id, capability.generation, 1, SessionStateV1.ACTIVE,
    )
    record.capability = after; record.tokens = _OwnedContextTupleV1(token_ids); record.valid_length = len(token_ids)
    record.kv_buffers = buffers; record.next_logits = bytearray(candidate.next_logits)
    record.snapshot = _snapshot(record); record.evidence = None
    fact = _fact(runtime, record, "PREFILL", 0, 1, SessionStateV1.FRESH,
                 SessionStateV1.ACTIVE, len(token_ids) - 1, "prefill",
                 provider.provider_session_serial, provider.command_serial, compared_logits,
                 compared_kv, max_abs, max_rel, True)
    runtime._session_ledger = runtime._session_ledger + (fact,)
    return SessionCommandResultV1(capability, after, record.snapshot, bytes(record.next_logits), fact)


def decode_one_v1(runtime: Any, capability: object, token_ids: object, *,
                  expected_revision: object) -> SessionCommandResultV1:
    record = _exact_session(runtime, capability)
    if record.capability.state is not SessionStateV1.ACTIVE:
        _fail("MR010", "decode_one requires exact ACTIVE session")
    if type(expected_revision) is not int or expected_revision != capability.revision:
        _fail("MR010", "decode_one expected revision is stale")
    if type(token_ids) is not tuple or len(token_ids) != 1:
        _fail("MR007", "decode_one requires exact one-token tuple")
    token = token_ids[0]
    if type(token) is not int or not 0 <= token <= 257:
        _fail("MR010", "decode_one token must be exact integer in 0..257")
    if record.valid_length >= 8:
        _fail("MR007", "fixed context capacity exhausted")
    if capability.revision >= U64_MAX_V1:
        _fail("MR010", "session revision sequence exhausted")
    _validate_tail(record)
    from .model_runtime_decode_v1 import CachedDecodeCandidateV1, compute_cached_decode_one_v1
    from .model_runtime_reference_v1 import compute_reference_prefill_v1
    try:
        candidate = compute_cached_decode_one_v1(record.package, token, record.valid_length,
                                                 tuple(record.kv_buffers))
    except Exception:
        _fail("MR011", "cached candidate computation failed closed")
    provider = _provider_command(runtime, record, "decode_one", candidate)
    candidate = provider.computation
    if (type(candidate) is not CachedDecodeCandidateV1 or candidate.package_sha256 != record.package.package_sha256
            or candidate.token_id != token or candidate.position != record.valid_length
            or type(candidate.layer_key_rows) is not tuple or type(candidate.layer_value_rows) is not tuple
            or len(candidate.layer_key_rows) != 2 or len(candidate.layer_value_rows) != 2
            or any(type(row) is not bytes or len(row) != 32 for row in candidate.layer_key_rows + candidate.layer_value_rows)
            or type(candidate.next_logits) is not bytes or len(candidate.next_logits) != 258 * 4
            or candidate.used_cache_positions != record.valid_length or candidate.delegated_full_prefill is not False):
        _fail("MR011", "cached provider candidate bindings/layout are invalid")
    _validate_provider_claims(candidate)
    buffers = tuple(bytearray(blob) for blob in record.kv_buffers)
    position = record.valid_length
    for layer in range(2):
        for buffer_index, row in ((layer * 2, candidate.layer_key_rows[layer]),
                                  (layer * 2 + 1, candidate.layer_value_rows[layer])):
            for head in range(2):
                target = ((head * 8 + position) * 4) * 4
                buffers[buffer_index][target:target + 16] = row[head * 16:(head + 1) * 16]
    tokens = record.tokens + (token,)
    try:
        reference = compute_reference_prefill_v1(record.package, tokens)
    except Exception:
        _fail("MR011", "independent full recomputation failed")
    max_abs, max_rel, compared_logits, compared_kv = _reference_metrics(
        buffers, candidate.next_logits, reference, len(tokens))
    after = SessionCapabilityV1(
        capability.runtime_epoch, capability.model_id, capability.model_generation,
        capability.logical_base_weight_object_identity, capability.base_weight_semantic_identity,
        capability.session_id, capability.generation, capability.revision + 1,
        SessionStateV1.ACTIVE,
    )
    record.capability = after; record.tokens = _OwnedContextTupleV1(tokens); record.valid_length = len(tokens)
    record.kv_buffers = buffers; record.next_logits = bytearray(candidate.next_logits)
    record.snapshot = _snapshot(record); record.evidence = None
    fact = _fact(runtime, record, "DECODE_ONE", capability.revision, after.revision,
                 SessionStateV1.ACTIVE, SessionStateV1.ACTIVE, position, "decode_one",
                 provider.provider_session_serial, provider.command_serial, compared_logits,
                 compared_kv, max_abs, max_rel, True)
    runtime._session_ledger = runtime._session_ledger + (fact,)
    return SessionCommandResultV1(capability, after, record.snapshot, bytes(record.next_logits), fact)


def _transaction_result(runtime: Any, control: object, kind: str, before: object,
                        after: object, snapshot: object, *, provider_observed: bool,
                        model_id: int, session_id: int | None, revision_before: int | None,
                        revision_after: int | None, authoritative: bool,
                        next_logits: bytes | None = None) -> object:
    from .model_runtime_transactions_v1 import (
        CommandCancelledV1, CommandFailedCleanV1, CommandPoisonedV1, CommandSuccessV1,
        append_resolution_v1,
    )
    fact = append_resolution_v1(
        runtime, control, outcome=kind, model_id=model_id, session_id=session_id,
        revision_before=revision_before, revision_after=revision_after,
        provider_observed=provider_observed, authoritative_state=authoritative,
    )
    if kind == "SUCCESS":
        return CommandSuccessV1(before, after, snapshot, next_logits, fact,
                                "SUCCESS", control.command, True)
    record_type = {"CANCELLED": CommandCancelledV1,
                   "FAILED_CLEAN": CommandFailedCleanV1, "POISONED": CommandPoisonedV1}[kind]
    return record_type(kind, control.command, before, after, snapshot, None, fact, False)


def _authoritative_poison_snapshot(record: _SessionRecordV1,
                                   poisoned: SessionCapabilityV1) -> SessionSnapshotV1:
    prior = record.snapshot
    assert prior is not None
    emptied = tuple(replace(item, initialized_intervals=(),
                            initialized_prefix_sha256=hashlib.sha256(b"").hexdigest())
                    for item in prior.kv_buffers)
    return replace(prior, revision=poisoned.revision, state=SessionStateV1.POISONED,
                   kv_buffers=emptied, next_logits=b"",
                   logits_sha256=hashlib.sha256(b"").hexdigest())


def _poison(runtime: Any, record: _SessionRecordV1) -> tuple[SessionCapabilityV1, object]:
    from .model_runtime_transactions_v1 import SessionEvidenceV1
    if record.capability.state is SessionStateV1.POISONED:
        assert record.evidence is not None
        return record.capability, record.evidence
    old = record.capability
    poisoned = replace(old, revision=old.revision + 1, state=SessionStateV1.POISONED)
    quarantine = record.snapshot
    authoritative = _authoritative_poison_snapshot(record, poisoned)
    record.capability = poisoned
    record.snapshot = authoritative
    record.evidence = SessionEvidenceV1(poisoned, authoritative, quarantine, False)
    return poisoned, record.evidence


def inspect_evidence_v1(runtime: Any, capability: object) -> object:
    from .model_runtime_transactions_v1 import SessionEvidenceV1
    record = _exact_session(runtime, capability)
    assert record.snapshot is not None
    if record.evidence is None:
        record.evidence = SessionEvidenceV1(record.capability, record.snapshot,
                                            record.snapshot, True)
    return record.evidence


def _observe_prefill(runtime: Any, record: _SessionRecordV1, token_ids: tuple[int, ...],
                     control: object) -> object:
    from .model_runtime_prefill_v1 import compute_prefill_v1
    candidate = compute_prefill_v1(record.package, token_ids)
    return runtime._provider.prefill(record.provider_capability, candidate,
                                     provider_outcome=control.provider_outcome,
                                     partial_layers=control.partial_layers)


def _observe_decode(runtime: Any, record: _SessionRecordV1, token: int,
                    control: object) -> object:
    from .model_runtime_decode_v1 import compute_cached_decode_one_v1
    candidate = compute_cached_decode_one_v1(record.package, token, record.valid_length,
                                             tuple(record.kv_buffers))
    return runtime._provider.decode_one(record.provider_capability, candidate,
                                        provider_outcome=control.provider_outcome,
                                        partial_layers=control.partial_layers)


def open_session_transaction_v1(runtime: Any, model_capability: object, plan: object,
                                control: object) -> object:
    from .model_runtime_transactions_v1 import (
        CancellationObservationV1, CommandNameV1, CommandStageV1, ProviderOutcomeV1,
        validate_control_v1,
    )
    try:
        control = validate_control_v1(control, CommandNameV1.OPEN, CommandStageV1.OPEN_COMMIT)
    except (TypeError, ValueError) as exc:
        _fail("MR010", str(exc).split(": ", 1)[-1])
    model = runtime._exact_current(model_capability)
    if control.cancellation is CancellationObservationV1.BEFORE_PROVIDER:
        return _transaction_result(runtime, control, "CANCELLED", None, None, None,
                                   provider_observed=False, model_id=model.model_id,
                                   session_id=None, revision_before=None, revision_after=None,
                                   authoritative=True)
    if (control.stage is CommandStageV1.OPEN_VALIDATION
            and control.provider_outcome is not ProviderOutcomeV1.SUCCESS):
        return _transaction_result(runtime, control, "FAILED_CLEAN", None, None, None,
                                   provider_observed=False, model_id=model.model_id,
                                   session_id=None, revision_before=None, revision_after=None,
                                   authoritative=True)
    post_provider_failure = (control.provider_outcome is not ProviderOutcomeV1.SUCCESS
                             or control.cancellation is CancellationObservationV1.BEFORE_COMMIT)
    if post_provider_failure:
        provider_observed = control.stage is not CommandStageV1.OPEN_VALIDATION
        raw = None
        if provider_observed:
            try:
                raw = runtime._provider.open_session(
                    runtime._provider_caps[model.model_id], plan,
                    provider_outcome=control.provider_outcome,
                    partial_layers=control.partial_layers)
            except Exception:
                raw = None
        if control.cancellation is CancellationObservationV1.BEFORE_COMMIT:
            kind = "CANCELLED"
        elif control.provider_outcome is ProviderOutcomeV1.FAILED_CLEAN:
            kind = "FAILED_CLEAN"
        else:
            kind = "POISONED" if provider_observed else "FAILED_CLEAN"
        if type(raw) is ProviderSessionCapabilityV1:
            try:
                runtime._provider.close_session(raw)
            except Exception:
                pass
        return _transaction_result(runtime, control, kind, None, None, None,
                                   provider_observed=provider_observed, model_id=model.model_id,
                                   session_id=None, revision_before=None, revision_after=None,
                                   authoritative=kind != "POISONED")
    cap = open_session_v1(runtime, model_capability, plan)
    snap = runtime._sessions[cap.session_id].snapshot
    return _transaction_result(runtime, control, "SUCCESS", None, cap, snap,
                               provider_observed=True, model_id=model.model_id,
                               session_id=cap.session_id, revision_before=None,
                               revision_after=cap.revision, authoritative=True)


def _session_transaction(runtime: Any, capability: object, token_ids: object,
                         expected_revision: object, control: object, *, decode: bool) -> object:
    from .model_runtime_transactions_v1 import (
        CancellationObservationV1, CommandNameV1, CommandStageV1, ProviderOutcomeV1,
        validate_control_v1,
    )
    command = CommandNameV1.DECODE if decode else CommandNameV1.PREFILL
    default = CommandStageV1.DECODE_COMMIT if decode else CommandStageV1.PREFILL_COMMIT
    try:
        control = validate_control_v1(control, command, default)
    except (TypeError, ValueError) as exc:
        _fail("MR010", str(exc).split(": ", 1)[-1])
    record = _exact_session(runtime, capability)
    if record.capability.state is SessionStateV1.POISONED:
        _fail("MR010", "poisoned session permits only inspect_evidence and close")
    before_snapshot = record.snapshot
    validation_stage = (CommandStageV1.DECODE_VALIDATION if decode
                        else CommandStageV1.PREFILL_VALIDATION)
    if control.cancellation is CancellationObservationV1.BEFORE_PROVIDER:
        return _transaction_result(runtime, control, "CANCELLED", capability, capability,
                                   before_snapshot, provider_observed=False,
                                   model_id=capability.model_id, session_id=capability.session_id,
                                   revision_before=capability.revision,
                                   revision_after=capability.revision, authoritative=True)
    if (control.stage is validation_stage
            and control.provider_outcome is not ProviderOutcomeV1.SUCCESS):
        return _transaction_result(runtime, control, "FAILED_CLEAN", capability, capability,
                                   before_snapshot, provider_observed=False,
                                   model_id=capability.model_id, session_id=capability.session_id,
                                   revision_before=capability.revision,
                                   revision_after=capability.revision, authoritative=True)
    must_abort = (control.provider_outcome is not ProviderOutcomeV1.SUCCESS
                  or control.cancellation is CancellationObservationV1.BEFORE_COMMIT)
    if must_abort:
        provider_observed = control.stage is not validation_stage
        if provider_observed:
            try:
                if decode:
                    _observe_decode(runtime, record, token_ids[0], control)
                else:
                    _observe_prefill(runtime, record, token_ids, control)
            except Exception:
                pass
        if control.cancellation is CancellationObservationV1.BEFORE_COMMIT:
            kind = "CANCELLED"
        elif control.provider_outcome is ProviderOutcomeV1.FAILED_CLEAN:
            kind = "FAILED_CLEAN"
        else:
            kind = "POISONED" if provider_observed else "FAILED_CLEAN"
        after = capability; snapshot = before_snapshot; authoritative = True
        if kind == "POISONED":
            after, evidence = _poison(runtime, record)
            snapshot = evidence.snapshot; authoritative = False
        return _transaction_result(runtime, control, kind, capability, after, snapshot,
                                   provider_observed=provider_observed,
                                   model_id=capability.model_id, session_id=capability.session_id,
                                   revision_before=capability.revision,
                                   revision_after=after.revision, authoritative=authoritative)
    legacy = (decode_one_v1(runtime, capability, token_ids, expected_revision=expected_revision)
              if decode else prefill_session_v1(runtime, capability, token_ids,
                                                expected_revision=expected_revision))
    return _transaction_result(runtime, control, "SUCCESS", capability,
                               legacy.capability_after, legacy.snapshot,
                               provider_observed=True, model_id=capability.model_id,
                               session_id=capability.session_id,
                               revision_before=capability.revision,
                               revision_after=legacy.capability_after.revision,
                               authoritative=True, next_logits=legacy.next_logits)


def prefill_session_transaction_v1(runtime: Any, capability: object, token_ids: object, *,
                                   expected_revision: object, control: object) -> object:
    return _session_transaction(runtime, capability, token_ids, expected_revision, control,
                                decode=False)


def decode_one_transaction_v1(runtime: Any, capability: object, token_ids: object, *,
                              expected_revision: object, control: object) -> object:
    return _session_transaction(runtime, capability, token_ids, expected_revision, control,
                                decode=True)


__all__ = (
    "ProviderSessionCapabilityV1", "ProviderSessionCommandV1", "SessionCapabilityV1",
    "SessionCommandResultV1", "SessionDiagnosticV1", "SessionErrorV1",
    "SessionKVBufferSnapshotV1", "SessionLedgerFactV1", "SessionOpenPlanV1",
    "SessionSnapshotV1", "SessionStateV1",
)
