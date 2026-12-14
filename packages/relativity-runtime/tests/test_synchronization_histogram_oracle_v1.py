"""Synchronization Contract Slice 6: exact oracle and corrected-BVH parity."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import importlib
from pathlib import Path
import random
import struct

import pytest

from relativity_kernel_dsl.scratch_histogram_oracle_v1 import (
    radix_histogram_oracle_v1 as scratch_histogram_oracle_v1,
    trace_corrected_bvh_histograms_v1 as scratch_corrected_bvh_trace_v1,
)
from relativity_kernel_dsl.synchronization_abstract_machine_v1 import (
    WeakeningModeV1,
    generate_weakened_counterexample_v1,
)
from relativity_kernel_dsl.synchronization_histogram_oracle_v1 import (
    CooperativeHistogramEvidenceV1,
    CooperativeScheduleEvidenceV1,
    CorrectedBVHInputV1,
    CorrectedBVHParityEvidenceV1,
    HistogramInputV1,
    HistogramOracleEvidenceV1,
    SynchronizationHistogramOracleErrorV1,
    histogram_oracle_v1,
    trace_cooperative_histogram_v1,
    trace_corrected_bvh_histograms_v1,
    validate_cooperative_histogram_evidence_v1,
    validate_corrected_bvh_parity_evidence_v1,
    validate_histogram_oracle_evidence_v1,
)
from relativity_kernel_dsl.synchronization_model_check_v1 import (
    ReducedProtocolConfigV1,
    TerminalOutcomeV1,
    explore_full_v1,
)
from test_bvh_scan_v1_host import Buffer, RecordingRenderer

SHIFTS = (0, 8, 16, 24)
U32_MAX = 0xFFFFFFFF
BOUNDARIES = (0, 1, 63, 64, 65, 255, 256)
FULL_SIZE_CLAIM = "full_size_adversarial_schedules_non_exhaustive"
REDUCED_CLAIM = "slice5_enumerated_reduced_models_separate"
ERROR = "invalid Synchronization-v1 histogram oracle candidate"


def _recording_histogram(keys: tuple[int, ...], shift: int) -> bytes:
    renderer = RecordingRenderer(1, 1)
    histogram = Buffer("hist", 1024, False)
    morton = Buffer("morton", len(keys) * 4, False)
    morton.data = struct.pack(f"<{len(keys)}I", *keys)
    renderer.dispatch_compute(
        "radix_histogram_pass", [], [], (1, 1, 1),
        uniform_bytes=struct.pack("<iii", 1, len(keys), shift),
        storage_buffers=(histogram, morton),
    )
    assert renderer.events[-1] == ("dispatch_complete", "radix_histogram_pass")
    return histogram.data


def _base_keys() -> tuple[int, ...]:
    return tuple(
        ((index * 0x9E3779B1) ^ (index << 17) ^ 0xA5A5A5A5) & U32_MAX
        for index in range(256)
    )


def _workloads() -> tuple[tuple[str, tuple[int, ...]], ...]:
    rng = random.Random(0x600DCAFE)
    return (
        ("all-equal-contention", (0xA5A5A5A5,) * 256),
        ("repeated-prefixes", tuple(((index % 8) << 24) | ((index % 4) << 8) | (index % 2) for index in range(256))),
        ("alternating", tuple((0x00000000, U32_MAX)[index & 1] for index in range(256))),
        ("full-range", tuple(index * 0x01010101 for index in range(256))),
        ("random", tuple(rng.getrandbits(32) for _ in range(256))),
    )


def _positions(seed: int, n: int) -> tuple[tuple[float, float, float], ...]:
    rng = random.Random(seed)
    rows = [
        (rng.uniform(-90.0, 70.0), rng.uniform(-30.0, 110.0), rng.uniform(-55.0, 45.0))
        for _ in range(n)
    ]
    rows[7] = rows[0]
    if n > 17:
        rows[::17] = [rows[1]] * len(rows[::17])
    return tuple(rows)


def _radii(seed: int, n: int) -> tuple[float, ...]:
    rng = random.Random(seed ^ 0xA518)
    return tuple(rng.uniform(0.0, 2.0) for _ in range(n))


def _walk(value: object):
    if type(value) is tuple:
        for item in value:
            yield from _walk(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk(getattr(value, field.name))


@pytest.mark.parametrize("n", BOUNDARIES)
@pytest.mark.parametrize("shift", SHIFTS)
def test_clean_room_oracle_is_exact_256_bins_1024_bytes_sum_and_capacity_safe(n: int, shift: int) -> None:
    active = _base_keys()[:n]
    capacity = active + (0xDEADBEEF, 0xFEEDFACE)
    before = capacity
    result = histogram_oracle_v1(capacity, n, shift)
    scratch = scratch_histogram_oracle_v1(active, n, shift)

    assert type(result) is HistogramOracleEvidenceV1
    assert type(result.input) is HistogramInputV1
    assert result.input.morton is capacity and capacity is before and capacity == before
    assert result.input.n == n and result.input.shift == shift and result.input.capacity == n + 2
    assert type(result.bins) is tuple and len(result.bins) == 256
    assert all(type(value) is int and 0 <= value <= U32_MAX for value in result.bins)
    assert result.bins == scratch.bins
    assert type(result.little_endian_bytes) is bytes
    assert len(result.little_endian_bytes) == 1024
    assert result.little_endian_bytes == scratch.little_endian_bytes == struct.pack("<256I", *result.bins)
    assert result.checked_sum == sum(result.bins) == n
    assert result.all_bins_checked is True and result.input_unchanged is True
    assert result.claim == "independent_clean_room_u32_histogram_oracle"
    validate_histogram_oracle_evidence_v1(result)


@pytest.mark.parametrize("n", BOUNDARIES)
@pytest.mark.parametrize("shift", SHIFTS)
def test_canonical_slice4_many_schedules_match_every_oracle_bin_and_protocol_invariant(n: int, shift: int) -> None:
    evidence = trace_cooperative_histogram_v1(_base_keys(), n, shift, schedule_count=8)
    assert type(evidence) is CooperativeHistogramEvidenceV1
    assert evidence.oracle == histogram_oracle_v1(_base_keys(), n, shift)
    assert len(evidence.schedules) == evidence.schedule_count == 8
    assert {run.scheduler_kind for run in evidence.schedules} == {"lane_permutation", "operation_seed"}
    for run in evidence.schedules:
        assert type(run) is CooperativeScheduleEvidenceV1
        assert run.histogram == evidence.oracle.bins
        assert run.little_endian_bytes == evidence.oracle.little_endian_bytes
        assert len(run.histogram) == 256 and len(run.little_endian_bytes) == 1024
        assert run.checked_sum == n
        assert run.external_write_indices == tuple(range(256))
        assert len(set(run.external_write_indices)) == 256
        assert run.barrier_epochs == (("B0", 0, 1, 64), ("B1", 1, 2, 64))
        assert run.atomic_count == n
        assert run.claim == FULL_SIZE_CLAIM
    assert evidence.all_schedules_equal_oracle is True
    assert evidence.full_size_exhaustive is False
    assert evidence.claim == FULL_SIZE_CLAIM
    assert evidence.reduced_model_check_claim == REDUCED_CLAIM
    assert evidence.native_runtime_used is False and evidence.performance_claimed is False
    validate_cooperative_histogram_evidence_v1(evidence)


@pytest.mark.parametrize("shift", SHIFTS)
@pytest.mark.parametrize("name,keys", _workloads())
def test_contention_prefix_alternating_full_range_and_random_workloads_are_schedule_independent(
    name: str, keys: tuple[int, ...], shift: int,
) -> None:
    evidence = trace_cooperative_histogram_v1(keys, 256, shift, schedule_count=6)
    assert evidence.workload == name
    assert all(run.histogram == evidence.oracle.bins for run in evidence.schedules)
    assert all(run.atomic_count == 256 and run.checked_sum == 256 for run in evidence.schedules)
    if name == "all-equal-contention":
        digit = (keys[0] >> shift) & 0xFF
        assert evidence.oracle.bins[digit] == 256
        assert sum(value != 0 for value in evidence.oracle.bins) == 1


@pytest.mark.parametrize("n", (8, 65))
def test_real_corrected_spheres_independently_derive_morton_and_match_scratch_recording_exact_bytes(n: int) -> None:
    positions = _positions(0x5CA18 + n, n)
    radii = _radii(0x5CA18 + n, n)
    evidence = trace_corrected_bvh_histograms_v1(positions, radii, schedule_count=6)
    scratch = scratch_corrected_bvh_trace_v1(positions, radii)

    assert type(evidence) is CorrectedBVHParityEvidenceV1
    assert type(evidence.input) is CorrectedBVHInputV1
    assert evidence.input.positions is positions and evidence.input.radii is radii
    assert evidence.morton_keys == scratch.morton_keys
    assert type(evidence.morton_keys) is tuple and len(evidence.morton_keys) == n
    assert all(type(key) is int and 0 <= key <= U32_MAX for key in evidence.morton_keys)
    assert evidence.shifts == SHIFTS
    assert tuple(run.input.shift for run in evidence.passes) == SHIFTS
    for cooperative, serial in zip(evidence.passes, scratch.passes):
        assert cooperative.oracle.bins == serial.bins
        assert cooperative.oracle.little_endian_bytes == serial.little_endian_bytes
        assert cooperative.oracle.little_endian_bytes == _recording_histogram(evidence.morton_keys, cooperative.input.shift)
        assert all(schedule.histogram == serial.bins for schedule in cooperative.schedules)
    assert evidence.corrected_sphere_morton_derived_independently is True
    assert evidence.scratch_serial_parity_claimed is False
    assert evidence.recording_host_parity_claimed is False
    assert evidence.native_runtime_used is False and evidence.performance_claimed is False
    assert evidence.claim == "corrected_bvh_inputs_and_cooperative_histograms_only"
    validate_corrected_bvh_parity_evidence_v1(evidence)


def test_oracle_and_corrected_tracer_ignore_poisoned_helpers_emitters_and_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    scratch = importlib.import_module("relativity_kernel_dsl.scratch_histogram_oracle_v1")
    artifact = importlib.import_module("relativity_kernel_dsl.scratch_contract_artifact_v1")
    morton_shadow = importlib.import_module("relativity_kernel_dsl.execution_scope_morton_shadow_v1")

    def poison(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("poisoned helper/emitter/host was observed")

    monkeypatch.setattr(scratch, "radix_histogram_oracle_v1", poison)
    monkeypatch.setattr(scratch, "_expand_bits_clean_room", poison)
    monkeypatch.setattr(artifact, "_emit_glsl", poison)
    monkeypatch.setattr(morton_shadow, "_expand_bits", poison)
    monkeypatch.setattr(RecordingRenderer, "dispatch_compute", poison)

    oracle = histogram_oracle_v1((0, 1, 1, U32_MAX), 4, 0)
    assert (oracle.bins[0], oracle.bins[1], oracle.bins[255]) == (1, 2, 1)
    trace = trace_corrected_bvh_histograms_v1(_positions(8, 8), _radii(8, 8), schedule_count=2)
    assert len(trace.morton_keys) == 8 and all(run.all_schedules_equal_oracle for run in trace.passes)

    module_path = Path(importlib.import_module(
        "relativity_kernel_dsl.synchronization_histogram_oracle_v1"
    ).__file__)
    source = module_path.read_text(encoding="utf-8")
    for forbidden in (
        "scratch_histogram_oracle_v1", "scratch_contract_artifact_v1", "RecordingRenderer",
        "execution_scope_morton_shadow_v1", "numpy", "gpu_bvh", "compiler", "backend",
    ):
        assert forbidden not in source


def test_slice4_and_slice5_weakenings_remain_counterexamples_and_cannot_false_pass_oracle_validation() -> None:
    valid = trace_cooperative_histogram_v1((0, 0), 2, 0, schedule_count=2)
    for mode in WeakeningModeV1:
        slice4 = generate_weakened_counterexample_v1(mode)
        with pytest.raises(SynchronizationHistogramOracleErrorV1, match=ERROR):
            validate_cooperative_histogram_evidence_v1(slice4)

        config = ReducedProtocolConfigV1(2, 2, 1, 2, (0, 0), mode, 200_000)
        slice5 = explore_full_v1(config)
        assert slice5.counterexample is not None
        assert slice5.outcomes != (TerminalOutcomeV1.CORRECT,)
        with pytest.raises(SynchronizationHistogramOracleErrorV1, match=ERROR):
            validate_cooperative_histogram_evidence_v1(slice5)

    assert valid.all_schedules_equal_oracle is True
    validate_cooperative_histogram_evidence_v1(valid)


def test_records_are_recursively_frozen_slotted_tuple_bytes_only_and_claims_are_separated() -> None:
    evidence = trace_corrected_bvh_histograms_v1(_positions(65, 65), _radii(65, 65), schedule_count=2)
    records = tuple(_walk(evidence))
    assert records and all(not hasattr(record, "__dict__") for record in records)
    assert all(
        type(getattr(record, field.name)) not in {list, dict, set, bytearray, memoryview}
        for record in records for field in fields(record)
    )
    with pytest.raises(FrozenInstanceError):
        evidence.morton_keys = ()
    for run in evidence.passes:
        assert run.claim == FULL_SIZE_CLAIM
        assert run.reduced_model_check_claim == REDUCED_CLAIM
        assert run.full_size_exhaustive is False


@pytest.mark.parametrize(
    "morton,n,shift",
    (
        ([], 0, 0), (bytearray(), 0, 0), (memoryview(b""), 0, 0),
        ((True,), 1, 0), ((-1,), 1, 0), ((2**32,), 1, 0),
        ((), True, 0), ((), -1, 0), ((), 257, 0), ((), 1, 0),
        ((), 0, True), ((), 0, -8), ((), 0, 1), ((), 0, 32),
    ),
)
def test_exact_type_bool_mutable_non_u32_and_capacity_inputs_fail_closed(
    morton: object, n: object, shift: object,
) -> None:
    with pytest.raises(SynchronizationHistogramOracleErrorV1):
        histogram_oracle_v1(morton, n, shift)  # type: ignore[arg-type]
    with pytest.raises(SynchronizationHistogramOracleErrorV1):
        trace_cooperative_histogram_v1(morton, n, shift, schedule_count=2)  # type: ignore[arg-type]


@pytest.mark.parametrize("schedule_count", (True, 0, 257, 1.0, "2"))
def test_schedule_count_exact_type_bool_and_capacity_fail_closed(schedule_count: object) -> None:
    with pytest.raises(SynchronizationHistogramOracleErrorV1):
        trace_cooperative_histogram_v1((), 0, 0, schedule_count=schedule_count)  # type: ignore[arg-type]


def test_mutated_mutable_mistyped_alias_and_forged_evidence_fail_closed() -> None:
    oracle = histogram_oracle_v1((0, 1), 2, 0)
    cooperative = trace_cooperative_histogram_v1((0, 1), 2, 0, schedule_count=2)
    corrected = trace_corrected_bvh_histograms_v1(_positions(8, 8), _radii(8, 8), schedule_count=2)
    cyclic_oracle = replace(oracle)
    object.__setattr__(cyclic_oracle, "input", cyclic_oracle)

    oracle_attacks = (
        object(), cyclic_oracle, replace(oracle, checked_sum=True), replace(oracle, bins=list(oracle.bins)),
        replace(oracle, bins=(2,) + oracle.bins[1:]),
        replace(oracle, little_endian_bytes=oracle.input.morton),
        replace(oracle, claim="forged"),
    )
    for attack in oracle_attacks:
        with pytest.raises(SynchronizationHistogramOracleErrorV1, match=ERROR):
            validate_histogram_oracle_evidence_v1(attack)

    schedule = cooperative.schedules[0]
    cooperative_attacks = (
        object(), replace(cooperative, schedule_count=True),
        replace(cooperative, schedules=list(cooperative.schedules)),
        replace(cooperative, schedules=(replace(schedule, atomic_count=True), *cooperative.schedules[1:])),
        replace(cooperative, schedules=(replace(schedule, external_write_indices=(0,) * 256), *cooperative.schedules[1:])),
        replace(cooperative, full_size_exhaustive=True),
        replace(cooperative, oracle=replace(cooperative.oracle, checked_sum=0)),
    )
    for attack in cooperative_attacks:
        with pytest.raises(SynchronizationHistogramOracleErrorV1, match=ERROR):
            validate_cooperative_histogram_evidence_v1(attack)

    corrected_attacks = (
        object(), replace(corrected, morton_keys=list(corrected.morton_keys)),
        replace(corrected, passes=list(corrected.passes)),
        replace(corrected, morton_keys=(True, *corrected.morton_keys[1:])),
        replace(corrected, corrected_sphere_morton_derived_independently=False),
        replace(corrected, scratch_serial_parity_claimed=True),
    )
    for attack in corrected_attacks:
        with pytest.raises(SynchronizationHistogramOracleErrorV1, match=ERROR):
            validate_corrected_bvh_parity_evidence_v1(attack)


def test_corrected_sphere_input_mutability_alias_bool_nonfinite_radius_and_capacity_fail_closed() -> None:
    good_positions = ((0.0, 0.0, 0.0),)
    bad_inputs = (
        ([], ()), ((), ()), (good_positions, []), (good_positions, ()),
        (((0.0, 0.0, True),), (0.0,)), (((0.0, 0.0, float("nan")),), (0.0,)),
        (good_positions, (True,)), (good_positions, (-1.0,)),
        (((0.0, 0.0, 0.0),) * 257, (0.0,) * 257),
    )
    for positions, radii in bad_inputs:
        with pytest.raises(SynchronizationHistogramOracleErrorV1):
            trace_corrected_bvh_histograms_v1(positions, radii, schedule_count=2)  # type: ignore[arg-type]
