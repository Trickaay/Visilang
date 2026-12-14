"""ChannelV1 recording Slice 14: closed immutable candidate packet.

Checked-in golden bytes are validation inputs only.  Rebuilds are pure/in-memory;
this module contains no regeneration or blessing path.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from enum import Enum
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

import pytest

from relativity_kernel_dsl.channel_v1 import dump_channel_binding_set_v1, dump_channel_descriptor_v1
from relativity_kernel_dsl.channel_v1_ledger_v1 import (
    aggregate_channel_telemetry_v1,
    build_channel_telemetry_ledger_v1,
    dump_channel_telemetry_v1,
)
from relativity_kernel_dsl.channel_v1_model_check_v1 import run_channel_v1_model_check_v1
from relativity_kernel_dsl.channel_v1_recording_v1 import (
    ChannelCompletionDispositionV1,
    ChannelCursorSkippedPublicationFactV1,
    ChannelPublicationDroppedFactV1,
    ChannelRecordingMachineV1,
    ChannelWaitOutcomeV1,
)
from relativity_kernel_dsl.channel_v1_state_v1 import (
    SlotStateV1,
    dump_channel_snapshot_v1,
    initial_channel_snapshot_v1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    ByteRangeV1,
    CompletionStatusV1,
    MapModeV1,
    RecordingResourceArenaV1,
    _RecordingBytesAdapterV1,
)
from test_channel_v1_submit_v1 import _channel, _reserve
from test_channel_v1_zero_size_v1 import _zero_channel

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/channel-v1"
DIAGNOSTIC_CODES = tuple(f"CH{number:03d}" for number in range(1, 19))
ARTIFACT_PATHS = (
    "canonical/bindings-v1.json",
    "canonical/descriptor-v1.json",
    "canonical/final-snapshot-v1.json",
    "canonical/initial-snapshot-v1.json",
    "trace/directed-14-step-v1.json",
    "trace/ledger-v1.json",
    "trace/publication-history-v1.json",
    "trace/telemetry-v1.json",
    "trace/tokens-v1.json",
    "vectors/diagnostic-inventory-v1.json",
    "vectors/model-check-v1.json",
    "vectors/payloads-v1.json",
    "vectors/wait-close-v1.json",
    "vectors/zero-trace-v1.json",
    "bytes/frame-1-v1.bin",
    "bytes/frame-2-v1.bin",
    "bytes/frame-3-v1.bin",
    "bytes/frame-4-v1.bin",
    "bytes/frame-5-v1.bin",
    "bytes/frame-6-v1.bin",
)
REQUIRED_RELATIVE_PATHS = ARTIFACT_PATHS + ("manifest-v1.json",)
MANIFEST_SHA256 = "db0a1c6a843f59211ebaa83adf1887b25cbbc1a1762a1e55b0f68c48287e7033"
PROTECTED_PATHS = (
    "src/relativity_kernel_dsl/execution_graph_v1.py",
    "src/relativity_kernel_dsl/execution_graph_resolver_v1.py",
    "src/relativity_kernel_dsl/resource_model_v1.py",
    "src/relativity_kernel_dsl/resource_model_recording_arena_v1.py",
    "tests/golden/execution-graph-v1/manifest-v1.json",
    "tests/golden/resource-model-v1/manifest-v1.json",
    "tests/golden/segmented-reduce-contract-v1/manifest-v1.json",
    "tests/golden/scratch-contract-v1/manifest-v1.json",
    "tests/golden/execution-scope-contract-v1/manifest-v1.json",
    "tests/golden/synchronization-contract-v1/manifest-v1.json",
)
CLAIMS = {
    "recording_contract": True,
    "native_runtime": False,
    "native_metal": False,
    "native_shared_memory": False,
    "uma_residency": False,
    "zero_copy": False,
    "hidden_copy_absence": False,
    "overlap": False,
    "concurrency": False,
    "thread_safety": False,
    "real_wait": False,
    "timing": False,
    "performance": False,
    "authentication": False,
    "provenance": False,
    "public_cutover": False,
}
TRUST = {
    "reviewed_recording_evidence": True,
    "closed_ordered_artifact_set": True,
    "clean_room_payload_oracle": True,
    "pure_rebuild_twice": True,
    "test_time_regeneration": False,
    "adapter_observation_during_validation": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
    "external_review_required": True,
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False,
                       sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("duplicate or non-string JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant forbidden: {value}")


def _exact_json_node(value: object) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number forbidden")
        return
    if type(value) is list:
        for item in value:
            _exact_json_node(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON keys must be exact strings")
            _exact_json_node(item)
        return
    raise TypeError("JSON evidence contains a non-exact custom or mutable node")


def _strict_json(data: bytes) -> dict[str, object]:
    if type(data) is not bytes:
        raise TypeError("reviewed evidence must be exact immutable bytes")
    try:
        value = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicates,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if data != _canonical_json(value):
        raise ValueError("JSON evidence is not canonical bytes")
    return value


def _jsonable(value: object) -> object:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is bytes:
        return {"encoding": "hex", "size": len(value), "sha256": _sha(value), "value": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if type(value) is tuple:
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    raise TypeError(f"unsupported exact evidence value: {type(value).__name__}")


# CLEAN-ROOM PAYLOAD ORACLE: stdlib arithmetic/packing only; no candidate helper.
def _payload_oracle(frame: int) -> bytes:
    if type(frame) is not int or not 1 <= frame <= 6:
        raise TypeError("frame must be an exact directed-workload frame")
    base_morton = (0x00010203, 0x10203040, 0xF0E0D0C0)
    morton = tuple((value + frame) & 0xFFFFFFFF for value in base_morton)
    assert morton == tuple(sorted(morton))
    return struct.pack("<6I", *morton, 1, 0, 2)


def _write_payload(machine: ChannelRecordingMachineV1, arena: RecordingResourceArenaV1,
                   frame: int):
    lease = _reserve(machine)
    assert lease.frame_sequence == frame
    handle = arena.handle_for(lease.resource_id)
    mapped = arena.map(handle, ByteRangeV1(0, 24), MapModeV1.WRITE)
    mapped.view[:] = _payload_oracle(frame)
    arena.unmap(mapped.lease)
    submitted = machine.producer_submit(lease, ())
    assert submitted.submission is not None
    return submitted


def _step(index: int, action: str, before: object, after: object, facts: tuple[object, ...], **evidence: object):
    return {
        "step": index,
        "action": action,
        "before_sha256": _sha(_canonical_json(_jsonable(before))),
        "after_sha256": _sha(_canonical_json(_jsonable(after))),
        "facts": _jsonable(facts),
        "evidence": _jsonable(tuple(sorted(evidence.items()))),
    }


def _directed_workload():
    machine, arena = _channel()
    initial = machine.snapshot
    steps = []
    tokens = []
    payload_observations = []

    before = machine.snapshot; f1 = _write_payload(machine, arena, 1)
    tokens.append(f1.token); steps.append(_step(1, "submit-frame-1", before, machine.snapshot, f1.facts))
    before = machine.snapshot; f2 = _write_payload(machine, arena, 2)
    tokens.append(f2.token); steps.append(_step(2, "submit-frame-2", before, machine.snapshot, f2.facts))
    before = machine.snapshot; done2 = machine.complete_producer(f2.submission, CompletionStatusV1.SUCCEEDED)
    payload_observations.append((2, arena.bytes_for_testing(arena.handle_for(f2.submission.resource_id), ByteRangeV1(0, 24))))
    steps.append(_step(3, "complete-frame-2-publish", before, machine.snapshot, done2.facts))
    before = machine.snapshot; stale1 = machine.complete_producer(f1.submission, CompletionStatusV1.SUCCEEDED)
    steps.append(_step(4, "complete-frame-1-stale", before, machine.snapshot, stale1.facts))
    before = machine.snapshot; held2 = machine.consumer_acquire()
    assert held2.view is not None and held2.view.tobytes() == _payload_oracle(2)
    steps.append(_step(5, "acquire-hold-frame-2", before, machine.snapshot, held2.facts,
                       payload_sha256=_sha(held2.view.tobytes())))

    before = machine.snapshot; f3 = _write_payload(machine, arena, 3); tokens.append(f3.token)
    done3 = machine.complete_producer(f3.submission, CompletionStatusV1.SUCCEEDED)
    payload_observations.append((3, arena.bytes_for_testing(arena.handle_for(f3.submission.resource_id), ByteRangeV1(0, 24))))
    steps.append(_step(6, "submit-complete-frame-3-publish", before, machine.snapshot, f3.facts + done3.facts))
    before = machine.snapshot; f4 = _write_payload(machine, arena, 4); tokens.append(f4.token)
    done4 = machine.complete_producer(f4.submission, CompletionStatusV1.SUCCEEDED)
    payload_observations.append((4, arena.bytes_for_testing(arena.handle_for(f4.submission.resource_id), ByteRangeV1(0, 24))))
    steps.append(_step(7, "submit-complete-frame-4-drop-frame-3", before, machine.snapshot, f4.facts + done4.facts))
    before = machine.snapshot; f5 = _write_payload(machine, arena, 5); tokens.append(f5.token)
    failed5 = machine.complete_producer(f5.submission, CompletionStatusV1.FAILED, mutation_possible=True)
    steps.append(_step(8, "submit-fail-frame-5-poison-slot-2", before, machine.snapshot, f5.facts + failed5.facts,
                       fallback_frame=machine.snapshot.slots[machine.snapshot.current_slot_index].frame_sequence))
    before = machine.snapshot; blocked = machine.producer_reserve()
    steps.append(_step(9, "producer-backpressure", before, machine.snapshot, blocked.facts,
                       wait_ticket=blocked.wait_ticket))
    before = machine.snapshot; released2 = machine.consumer_release(held2.lease)
    wait = machine.resolve_wait(blocked.wait_ticket, ChannelWaitOutcomeV1.READY)
    steps.append(_step(10, "release-frame-2-and-resolve-free-slot-wait", before, machine.snapshot,
                       released2.facts + wait.facts, wait=wait))
    before = machine.snapshot; f6 = _write_payload(machine, arena, 6); tokens.append(f6.token)
    done6 = machine.complete_producer(f6.submission, CompletionStatusV1.SUCCEEDED)
    payload_observations.append((6, arena.bytes_for_testing(arena.handle_for(f6.submission.resource_id), ByteRangeV1(0, 24))))
    steps.append(_step(11, "submit-complete-frame-6-drop-frame-4", before, machine.snapshot, f6.facts + done6.facts))
    before = machine.snapshot; acquired6 = machine.consumer_acquire()
    assert acquired6.view is not None and acquired6.view.tobytes() == _payload_oracle(6)
    steps.append(_step(12, "acquire-frame-6-skip-publications-2-3", before, machine.snapshot, acquired6.facts,
                       payload_sha256=_sha(acquired6.view.tobytes())))
    before = machine.snapshot; released6 = machine.consumer_release(acquired6.lease)
    steps.append(_step(13, "release-frame-6", before, machine.snapshot, released6.facts))
    before = machine.snapshot; draining = machine.begin_close(); closed = machine.try_finish_close()
    steps.append(_step(14, "drain-close", before, machine.snapshot, draining.facts + closed.facts,
                       close_category=closed.category))

    assert tuple(item["step"] for item in steps) == tuple(range(1, 15))
    assert tuple(item.frame_sequence for item in machine.publication_history) == (2, 3, 4, 6)
    drops = tuple(f for f in machine.ledger if type(f) is ChannelPublicationDroppedFactV1)
    skips = tuple(f for f in machine.ledger if type(f) is ChannelCursorSkippedPublicationFactV1)
    assert tuple((f.publication_sequence, f.frame_sequence) for f in drops) == ((2, 3), (3, 4))
    assert tuple((f.publication_sequence, f.frame_sequence) for f in skips) == ((2, 3), (3, 4))
    assert machine.snapshot.slots[2].state is SlotStateV1.RETIRED
    ledger = build_channel_telemetry_ledger_v1(machine)
    telemetry = aggregate_channel_telemetry_v1(ledger)
    assert (telemetry.frames_reserved, telemetry.submissions, telemetry.completions) == (6, 6, 6)
    assert (telemetry.frames_stale, telemetry.frames_failed_poisoned, telemetry.poison_events) == (1, 1, 1)
    assert (telemetry.publications, telemetry.deliveries) == (4, 2)
    assert (telemetry.drops_supersession, telemetry.skips, telemetry.reserve_not_ready) == (2, 2, 1)
    assert telemetry.runtime_copy_legs == telemetry.runtime_handoffs == 0
    return machine, arena, initial, tuple(steps), tuple(tokens), tuple(payload_observations), ledger, telemetry


def _zero_trace_document() -> bytes:
    machine, arena, counter = _zero_channel()
    initial = machine.snapshot
    submitted = machine.producer_submit(_reserve(machine), ())
    acquired = machine.consumer_acquire()
    machine.consumer_release(acquired.lease)
    begin = machine.begin_close(); closed = machine.try_finish_close()
    telemetry = aggregate_channel_telemetry_v1(build_channel_telemetry_ledger_v1(machine))
    assert counter.calls == 0 and arena.runtime_operation_count_for_testing() == 0
    return _canonical_json({
        "schema": "relativity.channel.zero-trace-evidence/v1",
        "initial": _jsonable(initial), "facts": _jsonable(machine.ledger),
        "submit": _jsonable(submitted), "close": _jsonable(begin.facts + closed.facts),
        "final": _jsonable(machine.snapshot), "telemetry": _jsonable(telemetry),
        "runtime_operations": 0, "adapter_observed": False,
    })


def _artifact_observations() -> dict[str, bytes]:
    machine, _arena, initial, steps, tokens, payloads, ledger, telemetry = _directed_workload()
    model = run_channel_v1_model_check_v1()
    payload_rows = [{"frame": frame, "size": len(payload), "sha256": _sha(payload),
                     "hex": payload.hex(), "morton": list(struct.unpack("<3I", payload[:12])),
                     "stable_indices": list(struct.unpack("<3I", payload[12:]))}
                    for frame, payload in ((f, _payload_oracle(f)) for f in range(1, 7))]
    docs = {
        "canonical/bindings-v1.json": dump_channel_binding_set_v1(machine.binding_set).encode("ascii"),
        "canonical/descriptor-v1.json": dump_channel_descriptor_v1(machine.binding_set.descriptor).encode("ascii"),
        "canonical/final-snapshot-v1.json": dump_channel_snapshot_v1(machine.snapshot, machine.binding_set).encode("ascii"),
        "canonical/initial-snapshot-v1.json": dump_channel_snapshot_v1(initial, machine.binding_set).encode("ascii"),
        "trace/directed-14-step-v1.json": _canonical_json({
            "schema": "relativity.channel.directed-recording-trace/v1", "step_count": 14,
            "steps": list(steps), "published_frames": [2, 3, 4, 6], "delivered_frames": [2, 6],
            "dropped_frames": [3, 4], "skipped_publications": [2, 3], "stale_frames": [1],
            "failed_poisoned_frames": [5], "poisoned_slot": 2,
            "declared_channel_payload_copy_legs": [], "timing_ns": None,
        }),
        "trace/ledger-v1.json": _canonical_json({"schema": "relativity.channel.complete-ledger/v1", "ledger": _jsonable(ledger)}),
        "trace/publication-history-v1.json": _canonical_json({
            "schema": "relativity.channel.publication-history/v1",
            "history": _jsonable(machine.publication_history),
            "publication_payloads": [{"frame": frame, "sha256": _sha(data), "size": len(data)} for frame, data in payloads],
        }),
        "trace/telemetry-v1.json": dump_channel_telemetry_v1(telemetry).encode("ascii"),
        "trace/tokens-v1.json": _canonical_json({"schema": "relativity.channel.completion-tokens/v1", "tokens": _jsonable(tokens)}),
        "vectors/diagnostic-inventory-v1.json": _canonical_json({
            "schema": "relativity.channel.diagnostic-inventory/v1", "codes": list(DIAGNOSTIC_CODES),
            "implemented": list(DIAGNOSTIC_CODES), "reserved": [],
        }),
        "vectors/model-check-v1.json": _canonical_json({
            "schema": "relativity.channel.model-check-evidence/v1", "bounded": True,
            "evidence": _jsonable(model), "witnesses": _jsonable(model.mutant_witnesses),
        }),
        "vectors/payloads-v1.json": _canonical_json({
            "schema": "relativity.channel.payload-vectors/v1", "oracle": "clean-room-stdlib-u32le/v1",
            "slot_count": 3, "payload_bytes": 24, "rows": payload_rows,
        }),
        "vectors/wait-close-v1.json": _canonical_json({
            "schema": "relativity.channel.wait-close-evidence/v1",
            "wait": steps[9], "close": steps[13], "real_clock_observed": False,
            "duration_ns": None, "duration_unavailable_reason": "INJECTED_OUTCOME_NO_CLOCK",
        }),
        "vectors/zero-trace-v1.json": _zero_trace_document(),
    }
    docs.update({f"bytes/frame-{frame}-v1.bin": _payload_oracle(frame) for frame in range(1, 7)})
    assert tuple(docs) == ARTIFACT_PATHS
    return docs


def _read_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS})


def _validate_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    if tuple(bundle.keys()) != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes for key, value in bundle.items()):
        raise TypeError("reviewed paths and evidence require exact immutable types")
    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if set(manifest) != {"schema", "status", "review_state", "claims", "trust", "artifacts", "protected_sources"}:
        raise ValueError("manifest schema keys mismatch")
    if manifest["schema"] != "relativity.channel-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    if manifest["status"] != "READY_FOR_REVERIFICATION":
        raise ValueError("corrected packet must remain pending independent reverification")
    if manifest["review_state"] != "READY_FOR_REVERIFICATION":
        raise ValueError("author must stop for fresh independent reverification")
    if manifest["claims"] != CLAIMS or manifest["trust"] != TRUST:
        raise ValueError("manifest trust or mandatory claim boundary mismatch")
    artifacts = manifest["artifacts"]
    if type(artifacts) is not list or [item.get("path") for item in artifacts if type(item) is dict] != list(ARTIFACT_PATHS):
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}:
            raise ValueError("manifest artifact schema mismatch")
        if any(type(item[key]) is not expected for key, expected in (("path", str), ("sha256", str), ("size", int), ("media_type", str))):
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha(bundle[path]):
            raise ValueError("artifact size/hash mismatch")
        if path.endswith(".json"):
            _strict_json(bundle[path])
    protected = manifest["protected_sources"]
    if type(protected) is not list or [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected identity set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"} or any(type(item[key]) is not str for key in item):
            raise TypeError("protected identity schema/type mismatch")
        if item["sha256"] != _sha((ROOT / path).read_bytes()):
            raise ValueError("protected ResourceModel/ExecutionGraph/S4 identity mismatch")
    schema_by_path = {
        "canonical/bindings-v1.json": "relativity.channel.binding-set/v1",
        "canonical/descriptor-v1.json": "relativity.channel/v1",
        "canonical/final-snapshot-v1.json": "relativity.channel.snapshot/v1",
        "canonical/initial-snapshot-v1.json": "relativity.channel.snapshot/v1",
        "trace/directed-14-step-v1.json": "relativity.channel.directed-recording-trace/v1",
        "trace/ledger-v1.json": "relativity.channel.complete-ledger/v1",
        "trace/publication-history-v1.json": "relativity.channel.publication-history/v1",
        "trace/telemetry-v1.json": "relativity.channel.telemetry/v1",
        "trace/tokens-v1.json": "relativity.channel.completion-tokens/v1",
        "vectors/diagnostic-inventory-v1.json": "relativity.channel.diagnostic-inventory/v1",
        "vectors/model-check-v1.json": "relativity.channel.model-check-evidence/v1",
        "vectors/payloads-v1.json": "relativity.channel.payload-vectors/v1",
        "vectors/wait-close-v1.json": "relativity.channel.wait-close-evidence/v1",
        "vectors/zero-trace-v1.json": "relativity.channel.zero-trace-evidence/v1",
    }
    for path, schema in schema_by_path.items():
        if _strict_json(bundle[path]).get("schema") != schema:
            raise ValueError("artifact schema mismatch")
    directed = _strict_json(bundle["trace/directed-14-step-v1.json"])
    ledger = _strict_json(bundle["trace/ledger-v1.json"])["ledger"]
    history = _strict_json(bundle["trace/publication-history-v1.json"])
    telemetry = _strict_json(bundle["trace/telemetry-v1.json"])
    tokens = _strict_json(bundle["trace/tokens-v1.json"])
    diagnostics = _strict_json(bundle["vectors/diagnostic-inventory-v1.json"])
    model = _strict_json(bundle["vectors/model-check-v1.json"])
    payloads = _strict_json(bundle["vectors/payloads-v1.json"])
    zero = _strict_json(bundle["vectors/zero-trace-v1.json"])
    wait_close = _strict_json(bundle["vectors/wait-close-v1.json"])
    if directed["step_count"] != 14 or [row.get("step") for row in directed["steps"]] != list(range(1, 15)):
        raise ValueError("directed trace inventory/order mismatch")
    if directed["declared_channel_payload_copy_legs"] != [] or telemetry["runtime_copy_legs"] != 0:
        raise ValueError("channel payload-copy lie")
    if directed["published_frames"] != [2, 3, 4, 6] or directed["delivered_frames"] != [2, 6]:
        raise ValueError("publication/delivery evidence mismatch")
    if directed["dropped_frames"] != [3, 4] or directed["skipped_publications"] != [2, 3]:
        raise ValueError("drop/skip evidence mismatch")
    if directed["stale_frames"] != [1] or directed["failed_poisoned_frames"] != [5] or directed["poisoned_slot"] != 2:
        raise ValueError("stale/failure/fallback evidence mismatch")
    exact_telemetry = {
        "frames_reserved": 6, "submissions": 6, "completions": 6,
        "frames_stale": 1, "frames_failed_poisoned": 1, "poison_events": 1,
        "publications": 4, "deliveries": 2, "drops_supersession": 2, "skips": 2,
        "reserve_not_ready": 1, "waits_ready": 1, "drops_shutdown": 0,
        "runtime_copy_legs": 0, "runtime_handoffs": 0,
    }
    if any(telemetry.get(key) != value for key, value in exact_telemetry.items()):
        raise ValueError("fact-derived telemetry mismatch")
    fact_kinds = [row.get("kind") for row in ledger["facts"]]
    if (fact_kinds.count("PUBLICATION"), fact_kinds.count("CONSUMER_ACQUIRE"),
            fact_kinds.count("PUBLICATION_DROPPED"), fact_kinds.count("CURSOR_SKIPPED_PUBLICATION"),
            fact_kinds.count("SUCCEEDED_STALE"), fact_kinds.count("SLOT_POISONED")) != (4, 2, 2, 2, 1, 1):
        raise ValueError("complete ledger classifications mismatch")
    if [row.get("fact_id") for row in ledger["facts"]] != list(range(1, len(ledger["facts"]) + 1)):
        raise ValueError("complete ledger fact order/gap mismatch")
    if [row["frame_sequence"] for row in history["history"]] != [2, 3, 4, 6]:
        raise ValueError("publication history mismatch")
    if type(tokens["tokens"]) is not list or len(tokens["tokens"]) != 6:
        raise ValueError("completion token inventory mismatch")
    if diagnostics != {"schema": "relativity.channel.diagnostic-inventory/v1", "codes": list(DIAGNOSTIC_CODES),
                       "implemented": list(DIAGNOSTIC_CODES), "reserved": []}:
        raise ValueError("CH001-CH018 diagnostic inventory mismatch")
    evidence = model["evidence"]
    if evidence["status"] != "COMPLETE" or evidence["candidate_sha256"] != evidence["reference_sha256"] or len(model["witnesses"]) != 24:
        raise ValueError("bounded model-check evidence/witness mismatch")
    if zero["runtime_operations"] != 0 or zero["adapter_observed"] is not False:
        raise ValueError("semantic zero trace mismatch")
    if wait_close["real_clock_observed"] is not False or wait_close["duration_ns"] is not None:
        raise ValueError("wait/close recording boundary mismatch")
    if payloads["slot_count"] != 3 or payloads["payload_bytes"] != 24:
        raise ValueError("payload workload shape mismatch")
    for row in payloads["rows"]:
        frame = row["frame"]
        data = bundle[f"bytes/frame-{frame}-v1.bin"]
        if data != _payload_oracle(frame) or row["sha256"] != _sha(data) or row["size"] != 24 or row["hex"] != data.hex():
            raise ValueError("payload bytes/hash/oracle mismatch")
    if _sha(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")


def _mutated_bundle(path: str, data: bytes) -> Mapping[str, bytes]:
    original = _read_bundle()
    return MappingProxyType({key: data if key == path else original[key] for key in REQUIRED_RELATIVE_PATHS})


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix() for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_hash_bound_correction_and_stops_for_independent_reverification() -> None:
    bundle = _read_bundle(); _validate_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["status"] == "READY_FOR_REVERIFICATION"
    assert manifest["review_state"] == "READY_FOR_REVERIFICATION"
    assert manifest["claims"] == CLAIMS and manifest["claims"]["recording_contract"] is True
    assert not any(value for key, value in CLAIMS.items() if key != "recording_contract")


def test_clean_room_payload_oracle_and_exact_nonzero_bytes_hashes() -> None:
    source = inspect.getsource(_payload_oracle)
    assert "relativity_kernel_dsl" not in source and "channel_v1" not in source
    bundle = _read_bundle(); _validate_bundle(bundle)
    for frame in range(1, 7):
        data = bundle[f"bytes/frame-{frame}-v1.bin"]
        assert len(data) == 24 and data == _payload_oracle(frame)
        morton, indices = struct.unpack("<3I", data[:12]), struct.unpack("<3I", data[12:])
        assert morton == tuple(sorted(morton)) and indices == (1, 0, 2)


def test_directed_workload_ledger_telemetry_payloads_model_wait_close_and_zero_rebuild_twice_without_writes(monkeypatch) -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    def forbidden_write(*_args, **_kwargs):
        raise AssertionError("evidence rebuild must have no filesystem side effects")
    monkeypatch.setattr(Path, "write_bytes", forbidden_write)
    monkeypatch.setattr(Path, "write_text", forbidden_write)
    first = _artifact_observations(); second = _artifact_observations(); reviewed = _read_bundle()
    assert first == second and tuple(first) == ARTIFACT_PATHS
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def test_validation_is_input_only_and_never_observes_adapter(monkeypatch) -> None:
    def observed(*_args, **_kwargs):
        raise AssertionError("adapter observation forbidden during evidence validation")
    monkeypatch.setattr(_RecordingBytesAdapterV1, "expose", observed)
    monkeypatch.setattr(_RecordingBytesAdapterV1, "finish", observed)
    for name in ("map", "unmap", "submit_gpu_use", "complete", "copy", "complete_copy", "upload", "download", "poll", "wait"):
        monkeypatch.setattr(RecordingResourceArenaV1, name, observed)
    _validate_bundle(_read_bundle())


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_bundle()
    if attack == "missing": candidate = MappingProxyType({key: original[key] for key in REQUIRED_RELATIVE_PATHS[:-1]})
    elif attack == "added": candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered": candidate = MappingProxyType({key: original[key] for key in reversed(REQUIRED_RELATIVE_PATHS)})
    elif attack == "artifact-hash": candidate = _mutated_bundle("bytes/frame-6-v1.bin", original["bytes/frame-6-v1.bin"][:-1] + b"x")
    else: candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "type", "mutable", "status", "native", "shared", "overlap", "zero-copy", "performance"))
def test_manifest_rejects_schema_trust_type_mutability_and_claim_lies(attack: str) -> None:
    original = _read_bundle(); manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema": manifest["schema"] += ".forged"
    elif attack == "trust": manifest["trust"]["test_time_regeneration"] = True
    elif attack == "type": manifest["artifacts"][0]["size"] = True
    elif attack == "status": manifest["status"] = "PASS_CHANNEL_V1_RECORDING_CONTRACT"
    elif attack in {"native", "shared", "overlap", "zero-copy", "performance"}:
        key = {"native": "native_runtime", "shared": "native_shared_memory", "overlap": "overlap", "zero-copy": "zero_copy", "performance": "performance"}[attack]
        manifest["claims"][key] = True
    if attack == "mutable":
        with pytest.raises(TypeError, match="read-only"):
            _validate_bundle(dict(original))
        return
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated_bundle("manifest-v1.json", _canonical_json(manifest)))


@pytest.mark.parametrize("attack", ("drop", "skip", "telemetry", "payload", "copy"))
def test_directed_packet_rejects_forged_drop_skip_telemetry_payload_and_copy_evidence(attack: str) -> None:
    original = _read_bundle()
    path = "trace/directed-14-step-v1.json"
    doc = _strict_json(original[path])
    if attack == "drop": doc["dropped_frames"] = [3]
    elif attack == "skip": doc["skipped_publications"] = [3, 2]
    elif attack == "copy": doc["declared_channel_payload_copy_legs"] = ["FORGED_ZERO_COPY"]
    elif attack == "telemetry":
        path = "trace/telemetry-v1.json"; doc = _strict_json(original[path]); doc["publications"] = 5
    else:
        path = "vectors/payloads-v1.json"; doc = _strict_json(original[path]); doc["rows"][5]["sha256"] = "0" * 64
    with pytest.raises((TypeError, ValueError)):
        _validate_bundle(_mutated_bundle(path, _canonical_json(doc)))


def test_custom_mutable_duplicate_nonfinite_and_protected_identity_attacks_fail_closed() -> None:
    original = _read_bundle()
    mutable = dict(original); mutable["bytes/frame-1-v1.bin"] = bytearray(mutable["bytes/frame-1-v1.bin"])
    with pytest.raises(TypeError, match="immutable"):
        _validate_bundle(MappingProxyType(mutable))
    class IntSubclass(int): pass
    with pytest.raises(TypeError, match="non-exact"):
        _exact_json_node({"forged": IntSubclass(1)})
    duplicate = original["manifest-v1.json"].replace(b'"schema":', b'"schema":"duplicate","schema":', 1)
    nonfinite = original["manifest-v1.json"].replace(b'"status":', b'"poison":NaN,"status":', 1)
    for data in (duplicate, nonfinite):
        with pytest.raises((TypeError, ValueError)):
            _validate_bundle(_mutated_bundle("manifest-v1.json", data))
    manifest = _strict_json(original["manifest-v1.json"])
    manifest["protected_sources"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="protected"):
        _validate_bundle(_mutated_bundle("manifest-v1.json", _canonical_json(manifest)))
