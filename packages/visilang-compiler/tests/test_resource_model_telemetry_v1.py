from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import json

import pytest

from relativity_kernel_dsl.resource_model_v1 import ResourceModelValidationErrorV1, U64_MAX
from relativity_kernel_dsl.resource_model_telemetry_v1 import (
    AllocationFactV1,
    AllocationSnapshotEvidenceV1,
    AllocationStatusV1,
    CopyLegEvidenceV1,
    CopyLegKindV1,
    CopyLegTelemetryV1,
    DurationEvidenceV1,
    DurationTelemetryV1,
    OperationFactV1,
    OperationKindV1,
    OutcomeV1,
    SCHEMA_RESOURCE_MODEL_TELEMETRY_V1,
    TelemetryLedgerV1,
    aggregate_resource_model_telemetry_v1,
    dump_resource_model_telemetry_v1,
    empty_resource_model_telemetry_v1,
    validate_resource_model_telemetry_v1,
)


def _duration(value: int | None = None, reason: str | None = "CLOCK_UNAVAILABLE") -> DurationEvidenceV1:
    return DurationEvidenceV1(value, None if value is not None else reason)


def _allocation(tid: int, allocation_id: str, capacity: int, outcome: OutcomeV1 = OutcomeV1.SUCCEEDED,
                *, duration: DurationEvidenceV1 | None = None) -> AllocationFactV1:
    return AllocationFactV1(
        tid, "arena", "adapter", allocation_id, 1, capacity, outcome,
        duration or _duration(),
    )


def _operation(tid: int, operation_id: str, kind: OperationKindV1, outcome: OutcomeV1,
               keys: tuple[tuple[str, int], ...] = (),
               before: tuple[AllocationStatusV1, ...] = (),
               after: tuple[AllocationStatusV1, ...] = (),
               legs: tuple[CopyLegKindV1, ...] = (),
               duration: DurationEvidenceV1 | None = None) -> OperationFactV1:
    return OperationFactV1(
        tid, "arena", "adapter", operation_id, kind, outcome, keys, before, after,
        legs, duration or _duration(),
    )


def _leg(tid: int, operation_id: str, kind: CopyLegKindV1, count: int,
         outcome: OutcomeV1 = OutcomeV1.SUCCEEDED,
         *, duration: DurationEvidenceV1 | None = None) -> CopyLegEvidenceV1:
    return CopyLegEvidenceV1(
        tid, "arena", "adapter", operation_id, kind, count, outcome,
        duration or _duration(),
    )


def _snapshot(allocation_id: str, capacity: int, status: AllocationStatusV1) -> AllocationSnapshotEvidenceV1:
    return AllocationSnapshotEvidenceV1(
        "arena", "adapter", allocation_id, 1, capacity, status,
    )


def _ledger(facts: tuple[object, ...], snapshots: tuple[AllocationSnapshotEvidenceV1, ...]) -> TelemetryLedgerV1:
    return TelemetryLedgerV1("arena", "adapter", facts, snapshots)


def _assert_rm016(call) -> None:
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == "RM016"


def test_records_are_exact_frozen_slotted_evidence_and_duration_never_fakes_unavailable_zero():
    assert tuple(field.name for field in fields(DurationEvidenceV1)) == (
        "duration_ns", "unavailable_reason",
    )
    fact = _allocation(1, "a", 8)
    with pytest.raises(FrozenInstanceError):
        fact.requested_capacity_bytes = 9  # type: ignore[misc]
    assert not hasattr(fact, "__dict__")
    assert _duration(0, None).duration_ns == 0
    for bad in (
        DurationEvidenceV1(None, None),
        DurationEvidenceV1(None, ""),
        DurationEvidenceV1(None, "timing0"),
        DurationEvidenceV1(0, "CLOCK_UNAVAILABLE"),
        DurationEvidenceV1(-1, None),
        DurationEvidenceV1(True, None),
    ):
        _assert_rm016(lambda bad=bad: aggregate_resource_model_telemetry_v1(
            _ledger((replace(fact, duration=bad),), (_snapshot("a", 8, AllocationStatusV1.LIVE),))
        ))


def test_hand_calculated_differential_sequence_counts_only_observed_requested_and_payload_facts():
    facts = (
        _allocation(1, "host", 16, duration=_duration(5, None)),
        _allocation(2, "gpu", 32),
        _allocation(3, "failed", 64, OutcomeV1.FAILED),
        _operation(4, "map", OperationKindV1.MAP, OutcomeV1.SUCCEEDED,
                   (("host", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.MAPPED,),
                   duration=_duration(0, None)),
        _operation(5, "unmap", OperationKindV1.UNMAP, OutcomeV1.SUCCEEDED,
                   (("host", 1),), (AllocationStatusV1.MAPPED,), (AllocationStatusV1.LIVE,)),
        _operation(6, "upload", OperationKindV1.UPLOAD, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,),
                   (CopyLegKindV1.HOST_MATERIALIZE, CopyLegKindV1.BUFFER_TO_BUFFER)),
        _leg(7, "upload", CopyLegKindV1.HOST_MATERIALIZE, 7),
        _leg(8, "upload", CopyLegKindV1.BUFFER_TO_BUFFER, 7),
        _operation(9, "submit-ok", OperationKindV1.SUBMIT, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.IN_FLIGHT,)),
        _operation(10, "wait-timeout", OperationKindV1.WAIT, OutcomeV1.TIMED_OUT,
                   (("gpu", 1),), (AllocationStatusV1.IN_FLIGHT,), (AllocationStatusV1.IN_FLIGHT,)),
        _operation(11, "complete-ok", OperationKindV1.COMPLETE, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.IN_FLIGHT,), (AllocationStatusV1.LIVE,)),
        _operation(12, "publish", OperationKindV1.PUBLICATION, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,)),
        _operation(13, "copy-direct", OperationKindV1.COPY, OutcomeV1.SUCCEEDED,
                   (("host", 1), ("gpu", 1)),
                   (AllocationStatusV1.LIVE, AllocationStatusV1.LIVE),
                   (AllocationStatusV1.LIVE, AllocationStatusV1.LIVE),
                   (CopyLegKindV1.BUFFER_TO_BUFFER,)),
        _leg(14, "copy-direct", CopyLegKindV1.BUFFER_TO_BUFFER, 4),
        _operation(15, "download", OperationKindV1.DOWNLOAD, OutcomeV1.FAILED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,),
                   (CopyLegKindV1.BUFFER_TO_HOST_STAGING, CopyLegKindV1.HOST_OWNED_BYTES_COPY)),
        _leg(16, "download", CopyLegKindV1.BUFFER_TO_HOST_STAGING, 6),
        _leg(17, "download", CopyLegKindV1.HOST_OWNED_BYTES_COPY, 6, OutcomeV1.FAILED),
        _operation(18, "submit-fail", OperationKindV1.SUBMIT, OutcomeV1.FAILED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,)),
        _operation(19, "submit-2", OperationKindV1.SUBMIT, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.IN_FLIGHT,)),
        _operation(20, "complete-fail", OperationKindV1.COMPLETE, OutcomeV1.FAILED,
                   (("gpu", 1),), (AllocationStatusV1.IN_FLIGHT,), (AllocationStatusV1.LIVE,)),
        _operation(21, "poison", OperationKindV1.POISON, OutcomeV1.SUCCEEDED,
                   (("gpu", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.POISONED,)),
        _operation(22, "handoff", OperationKindV1.HANDOFF, OutcomeV1.SUCCEEDED,
                   (("host", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,)),
        _operation(23, "noop", OperationKindV1.ZERO_NOOP, OutcomeV1.SUCCEEDED),
        _operation(24, "map-not-ready", OperationKindV1.MAP, OutcomeV1.NOT_READY,
                   (("host", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,)),
        _operation(25, "release", OperationKindV1.RELEASE, OutcomeV1.SUCCEEDED,
                   (("host", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.RELEASED,)),
    )
    telemetry = aggregate_resource_model_telemetry_v1(_ledger(
        facts,
        (_snapshot("gpu", 32, AllocationStatusV1.POISONED),
         _snapshot("host", 16, AllocationStatusV1.RELEASED)),
    ))
    assert telemetry.schema == SCHEMA_RESOURCE_MODEL_TELEMETRY_V1
    assert telemetry.requested_bytes_allocated == 48
    assert telemetry.peak_live_requested_capacity == 48
    assert dict(telemetry.operation_counts) == {
        "COMPLETE": 2, "COPY": 1, "DOWNLOAD": 1, "HANDOFF": 1, "MAP": 2,
        "POISON": 1, "PUBLICATION": 1, "RELEASE": 1, "SUBMIT": 3,
        "UNMAP": 1, "UPLOAD": 1, "WAIT": 1,
    }

    assert telemetry.zero_noop_count == 1
    by_leg = {row.kind.value: row for row in telemetry.adapter_payload_copy_legs}
    assert (by_leg["BUFFER_TO_BUFFER"].succeeded_count,
            by_leg["BUFFER_TO_BUFFER"].succeeded_bytes) == (2, 11)
    assert (by_leg["BUFFER_TO_HOST_STAGING"].succeeded_count,
            by_leg["BUFFER_TO_HOST_STAGING"].succeeded_bytes) == (1, 6)
    assert (by_leg["HOST_OWNED_BYTES_COPY"].failed_count,
            by_leg["HOST_OWNED_BYTES_COPY"].failed_bytes) == (1, 6)
    assert telemetry.host_materialization.succeeded_bytes == 7
    assert telemetry.transition_outcomes == (11, 3, 1, 1)
    assert (telemetry.map_count, telemetry.unmap_count, telemetry.submission_count,
            telemetry.completion_count, telemetry.wait_count, telemetry.handoff_count,
            telemetry.publication_count, telemetry.poison_count, telemetry.release_count) == (
                2, 1, 3, 2, 1, 1, 1, 1, 1,
            )
    assert telemetry.allocation_statuses == (
        _snapshot("gpu", 32, AllocationStatusV1.POISONED),
        _snapshot("host", 16, AllocationStatusV1.RELEASED),
    )
    assert telemetry.durations.measured_count == 2
    assert telemetry.durations.total_duration_ns == 5
    assert telemetry.durations.unavailable_count == 23
    assert telemetry.durations.unavailable_reasons == ("CLOCK_UNAVAILABLE",)
    encoded = dump_resource_model_telemetry_v1(telemetry)
    assert encoded.endswith("\n")
    assert json.loads(encoded)["unsupported_claims"] == [
        "contention", "driver_bytes", "hidden_copies", "overlap", "performance",
        "physical_residency",
    ]
    assert "zero_copy" not in encoded.lower()


def test_staged_copy_failure_legs_are_counted_honestly_and_host_materialization_is_separate():
    facts = (
        _allocation(1, "a", 8), _allocation(2, "b", 8),
        _operation(3, "staged", OperationKindV1.COPY, OutcomeV1.FAILED,
                   (("a", 1), ("b", 1)),
                   (AllocationStatusV1.LIVE, AllocationStatusV1.LIVE),
                   (AllocationStatusV1.LIVE, AllocationStatusV1.LIVE),
                   (CopyLegKindV1.HOST_MATERIALIZE, CopyLegKindV1.HOST_MAP_WRITE,
                    CopyLegKindV1.BUFFER_TO_BUFFER)),
        _leg(4, "staged", CopyLegKindV1.HOST_MATERIALIZE, 8),
        _leg(5, "staged", CopyLegKindV1.HOST_MAP_WRITE, 8),
        _leg(6, "staged", CopyLegKindV1.BUFFER_TO_BUFFER, 8, OutcomeV1.FAILED),
    )
    got = aggregate_resource_model_telemetry_v1(_ledger(
        facts, (_snapshot("a", 8, AllocationStatusV1.LIVE),
                _snapshot("b", 8, AllocationStatusV1.LIVE))))
    assert got.host_materialization.succeeded_bytes == 8
    rows = {item.kind: item for item in got.adapter_payload_copy_legs}
    assert rows[CopyLegKindV1.HOST_MAP_WRITE].succeeded_bytes == 8
    assert rows[CopyLegKindV1.BUFFER_TO_BUFFER].failed_bytes == 8


@pytest.mark.parametrize("mutation", ["drop", "reorder", "duplicate", "id-gap", "identity", "snapshot"])
def test_complete_ordered_ledger_rejects_mutation_drop_reorder_duplicate_and_forged_identity(mutation):
    facts = (
        _allocation(1, "a", 8),
        _operation(2, "map", OperationKindV1.MAP, OutcomeV1.SUCCEEDED,
                   (("a", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.MAPPED,)),
        _operation(3, "unmap", OperationKindV1.UNMAP, OutcomeV1.SUCCEEDED,
                   (("a", 1),), (AllocationStatusV1.MAPPED,), (AllocationStatusV1.LIVE,)),
    )
    snapshots = (_snapshot("a", 8, AllocationStatusV1.LIVE),)
    if mutation == "drop":
        facts = facts[:1] + facts[2:]
    elif mutation == "reorder":
        facts = (facts[1], facts[0], facts[2])
    elif mutation == "duplicate":
        facts = (facts[0], facts[1], facts[1])
    elif mutation == "id-gap":
        facts = (facts[0], replace(facts[1], transition_id=3), replace(facts[2], transition_id=4))
    elif mutation == "identity":
        facts = (facts[0], replace(facts[1], arena_id="other"), facts[2])
    else:
        snapshots = (_snapshot("a", 9, AllocationStatusV1.LIVE),)
    _assert_rm016(lambda: aggregate_resource_model_telemetry_v1(_ledger(facts, snapshots)))


@pytest.mark.parametrize("bad_facts", [
    lambda facts: facts + (_operation(4, "second-map", OperationKindV1.MAP, OutcomeV1.SUCCEEDED,
                                     (("a", 1),), (AllocationStatusV1.LIVE,),
                                     (AllocationStatusV1.MAPPED,)),),
    lambda facts: facts + (_operation(4, "complete", OperationKindV1.COMPLETE, OutcomeV1.SUCCEEDED,
                                     (("a", 1),), (AllocationStatusV1.LIVE,),
                                     (AllocationStatusV1.LIVE,)),),
    lambda facts: facts + (_operation(4, "release", OperationKindV1.RELEASE, OutcomeV1.FAILED,
                                     (("a", 1),), (AllocationStatusV1.LIVE,),
                                     (AllocationStatusV1.RELEASED,)),),
])
def test_impossible_state_transitions_are_rm016(bad_facts):
    base = (
        _allocation(1, "a", 8),
        _operation(2, "map", OperationKindV1.MAP, OutcomeV1.SUCCEEDED,
                   (("a", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.MAPPED,)),
        _operation(3, "unmap", OperationKindV1.UNMAP, OutcomeV1.SUCCEEDED,
                   (("a", 1),), (AllocationStatusV1.MAPPED,), (AllocationStatusV1.LIVE,)),
    )
    _assert_rm016(lambda: aggregate_resource_model_telemetry_v1(
        _ledger(bad_facts(base), (_snapshot("a", 8, AllocationStatusV1.LIVE),))))


def test_hidden_extra_missing_reordered_and_foreign_copy_legs_are_rm016():
    base = (
        _allocation(1, "a", 8),
        _operation(2, "copy", OperationKindV1.COPY, OutcomeV1.SUCCEEDED,
                   (("a", 1),), (AllocationStatusV1.LIVE,), (AllocationStatusV1.LIVE,),
                   (CopyLegKindV1.HOST_MAP_WRITE, CopyLegKindV1.BUFFER_TO_BUFFER)),
        _leg(3, "copy", CopyLegKindV1.HOST_MAP_WRITE, 8),
        _leg(4, "copy", CopyLegKindV1.BUFFER_TO_BUFFER, 8),
    )
    variants = (
        base[:-1],
        base + (_leg(5, "copy", CopyLegKindV1.BUFFER_TO_BUFFER, 8),),
        base[:2] + (base[3], base[2]),
        base[:2] + (replace(base[2], operation_id="forged"), base[3]),
    )
    for facts in variants:
        _assert_rm016(lambda facts=facts: aggregate_resource_model_telemetry_v1(
            _ledger(facts, (_snapshot("a", 8, AllocationStatusV1.LIVE),))))


def test_u64_overflow_bool_subclasses_mutable_custom_and_throwing_inputs_fail_closed_rm016():
    class IntSubclass(int):
        pass
    class TupleSubclass(tuple):
        pass
    class Custom:
        pass
    class Throwing:
        def __getattribute__(self, name):
            raise RuntimeError("must not escape")

    valid = _allocation(1, "a", 8)
    cases = (
        _ledger((_allocation(1, "a", U64_MAX), _allocation(2, "b", 1)),
                (_snapshot("a", U64_MAX, AllocationStatusV1.LIVE),
                 _snapshot("b", 1, AllocationStatusV1.LIVE))),
        _ledger((replace(valid, transition_id=True),), (_snapshot("a", 8, AllocationStatusV1.LIVE),)),
        _ledger((replace(valid, requested_capacity_bytes=IntSubclass(8)),),
                (_snapshot("a", 8, AllocationStatusV1.LIVE),)),
        TelemetryLedgerV1("arena", "adapter", [valid], (_snapshot("a", 8, AllocationStatusV1.LIVE),)),  # type: ignore[arg-type]
        TelemetryLedgerV1("arena", "adapter", TupleSubclass((valid,)),
                          (_snapshot("a", 8, AllocationStatusV1.LIVE),)),
        TelemetryLedgerV1("arena", "adapter", (Custom(),), ()),
        TelemetryLedgerV1("arena", "adapter", (Throwing(),), ()),
    )
    for case in cases:
        _assert_rm016(lambda case=case: aggregate_resource_model_telemetry_v1(case))


def test_enabled_false_returns_the_exact_empty_value_without_observing_ledger_and_enabled_is_exact_bool():
    class Throwing:
        def __getattribute__(self, name):
            raise AssertionError("disabled aggregation observed operations")
    expected = empty_resource_model_telemetry_v1()
    assert aggregate_resource_model_telemetry_v1(Throwing(), enabled=False) is expected  # type: ignore[arg-type]
    assert expected.enabled is False
    assert expected.requested_bytes_allocated == 0
    assert expected.peak_live_requested_capacity is None
    assert expected.allocation_statuses == ()
    assert expected.durations.total_duration_ns is None
    _assert_rm016(lambda: aggregate_resource_model_telemetry_v1(_ledger((), ()), enabled=1))  # type: ignore[arg-type]


def test_dump_rejects_forged_exact_class_telemetry_fail_closed_rm016():
    valid = aggregate_resource_model_telemetry_v1(_ledger(
        (_allocation(1, "a", 8),),
        (_snapshot("a", 8, AllocationStatusV1.LIVE),),
    ))
    assert validate_resource_model_telemetry_v1(valid) is valid
    forged = [
        replace(valid, enabled="false"),
        replace(valid, requested_bytes_allocated=-1),
        replace(valid, transition_outcomes=(True, 0, 0, 0)),
        replace(valid, operation_counts=(("MAP", True),)),
        replace(valid, operation_counts=(("NOT_A_KIND", 1),)),
        replace(valid, operation_counts=(("MAP", 1), ("MAP", 1))),
        replace(valid, adapter_payload_copy_legs=(
            CopyLegTelemetryV1(CopyLegKindV1.BUFFER_TO_BUFFER, True, 1, 0, 0),
        )),
        replace(valid, host_materialization=CopyLegTelemetryV1(
            CopyLegKindV1.BUFFER_TO_BUFFER, 0, 0, 0, 0,
        )),
        replace(valid, allocation_statuses=(replace(
            valid.allocation_statuses[0], status="LIVE"),
        )),
        replace(valid, durations=DurationTelemetryV1(0, -1, 0, ())),
        replace(valid, durations=DurationTelemetryV1(0, None, 1, ())),
        replace(valid, durations=DurationTelemetryV1(0, None, 0, ("bad", "bad"))),
    ]
    object.__setattr__(valid, "publication_count", True)
    forged.append(valid)
    for value in forged:
        _assert_rm016(lambda value=value: dump_resource_model_telemetry_v1(value))



def test_json_and_concurrent_aggregation_are_deterministic_and_pure():
    ledger = _ledger((_allocation(1, "z", 8),), (_snapshot("z", 8, AllocationStatusV1.LIVE),))
    expected = aggregate_resource_model_telemetry_v1(ledger)
    encoded = dump_resource_model_telemetry_v1(expected)
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = tuple(pool.map(lambda _: aggregate_resource_model_telemetry_v1(ledger), range(128)))
        payloads = tuple(pool.map(lambda _: dump_resource_model_telemetry_v1(expected), range(128)))
    assert all(item == expected for item in results)
    assert all(item == encoded for item in payloads)
    assert json.dumps(json.loads(encoded), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n" == encoded


def test_module_exposes_no_runtime_instrumentation_or_unsupported_metrics():
    import relativity_kernel_dsl.resource_model_telemetry_v1 as module
    forbidden = {
        "instrument", "resident", "residency", "driver_bytes", "hidden_copy",
        "contention", "overlap", "performance", "clock", "timer",
    }
    assert not any(any(term in name.lower() for term in forbidden) for name in module.__all__)
