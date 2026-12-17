"""Strict-TDD Slice 5: independent Scratch-v1 histogram oracle and bounded tracer."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
from pathlib import Path
import random
import struct

import numpy as np
import pytest

from relativity_kernel_dsl.scratch_histogram_oracle_v1 import (
    ScratchHistogramEvidenceV1,
    ScratchHistogramOracleErrorV1,
    ScratchHistogramOracleResultV1,
    ScratchHistogramTraceV1,
    radix_histogram_oracle_v1,
    trace_corrected_bvh_histograms_v1,
)
from test_bvh_scan_v1_host import Buffer, RecordingRenderer


SHIFTS = (0, 8, 16, 24)


def _recording_host_histogram(keys: tuple[int, ...], shift: int) -> bytes:
    renderer = RecordingRenderer(1, 1)
    hist = Buffer("hist", 1024, False)
    morton = Buffer("morton", len(keys) * 4, False)
    morton.data = struct.pack(f"<{len(keys)}I", *keys)
    renderer.dispatch_compute(
        "radix_histogram_pass", [], [], (1, 1, 1),
        uniform_bytes=struct.pack("<iii", 1, len(keys), shift),
        storage_buffers=(hist, morton),
    )
    assert renderer.events[-1] == ("dispatch_complete", "radix_histogram_pass")
    return hist.data


def _positions(seed: int, n: int) -> tuple[tuple[float, float, float], ...]:
    rng = random.Random(seed)
    rows = [
        (rng.uniform(-90.0, 70.0), rng.uniform(-30.0, 110.0), rng.uniform(-55.0, 45.0))
        for _ in range(n)
    ]
    if n > 7:
        rows[7] = rows[0]
    if n > 17:
        rows[::17] = [rows[1]] * len(rows[::17])
    return tuple(rows)


def _radii(seed: int, n: int) -> tuple[float, ...]:
    rng = random.Random(seed ^ 0xA518)
    return tuple(rng.uniform(0.0, 2.0) for _ in range(n))


def test_oracle_exact_recurrence_frozen_bytes_and_evidence() -> None:
    keys = (0x00000000, 0x000000FF, 0x123456FF, 0xFFFFFFFF, 0x00000000)
    before = keys
    result = radix_histogram_oracle_v1(keys, 5, 0)

    assert type(result) is ScratchHistogramOracleResultV1
    assert type(result.bins) is tuple and len(result.bins) == 256
    assert result.bins[0] == 2 and result.bins[255] == 3
    assert all(value == 0 for value in result.bins[1:255])
    assert result.little_endian_bytes == struct.pack("<256I", *result.bins)
    assert len(result.little_endian_bytes) == 1024
    assert keys is before and keys == before
    assert type(result.evidence) is ScratchHistogramEvidenceV1
    assert (
        result.evidence.n,
        result.evidence.shift,
        result.evidence.input_kind,
        result.evidence.active_invocation,
        result.evidence.cleared_bins,
        result.evidence.source_order_increments,
        result.evidence.copied_bins,
        result.evidence.checked_sum,
    ) == (5, 0, "tuple_u32", (0, 0, 0), 256, 5, 256, 5)
    assert (
        result.evidence.all_bins_validated
        and result.evidence.no_untouched_sentinels
        and result.evidence.input_unchanged
        and result.evidence.modulo_u32_recurrence
    )
    with pytest.raises(FrozenInstanceError):
        result.evidence.shift = 8


def test_exact_little_endian_bytes_input_has_no_alias_or_mutation() -> None:
    source = struct.pack("<4I", 0x01020304, 0x01020304, 0xAABBCCDD, 0xFFFFFFFF)
    snapshot = bytes(source)
    result = radix_histogram_oracle_v1(source, 4, 24)
    assert source == snapshot and result.evidence.input_kind == "little_endian_u32_bytes"
    assert result.bins[0x01] == 2 and result.bins[0xAA] == 1 and result.bins[0xFF] == 1
    assert result.little_endian_bytes is not source
    assert not hasattr(result, "__dict__") and not hasattr(result.evidence, "__dict__")


@pytest.mark.parametrize("n", (0, 1, 8, 63, 64, 65, 255, 256))
@pytest.mark.parametrize("shift", SHIFTS)
def test_all_bins_are_exact_u32_and_checked_sum_is_n(n: int, shift: int) -> None:
    keys = tuple(((i * 0x9E3779B1) ^ (i << 24) ^ 0xDEADBEEF) & 0xFFFFFFFF for i in range(n))
    result = radix_histogram_oracle_v1(keys, n, shift)
    assert all(type(value) is int and 0 <= value <= 0xFFFFFFFF for value in result.bins)
    assert sum(result.bins) == n == result.evidence.checked_sum
    assert result.evidence.no_untouched_sentinels


@pytest.mark.parametrize("bad", (None, [], bytearray(4), memoryview(bytes(4)), (np.uint32(1),), (True,), (-1,), (2**32,)))
def test_input_type_bool_non_u32_and_mutable_aliases_fail_closed(bad: object) -> None:
    n = 1 if isinstance(bad, tuple) and len(bad) == 1 else 0
    with pytest.raises(ScratchHistogramOracleErrorV1):
        radix_histogram_oracle_v1(bad, n, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("keys", "n", "shift"),
    (
        ((), True, 0), ((), -1, 0), ((), 257, 0), ((), 1, 0),
        (bytes(3), 0, 0), (bytes(4), 0, 0), (tuple(range(257)), 257, 0),
        ((), 0, True), ((), 0, -8), ((), 0, 1), ((), 0, 32),
    ),
)
def test_n_length_shift_and_oversize_fail_closed(keys: tuple[int, ...] | bytes, n: object, shift: object) -> None:
    with pytest.raises(ScratchHistogramOracleErrorV1):
        radix_histogram_oracle_v1(keys, n, shift)  # type: ignore[arg-type]


def test_oracle_is_independent_when_production_emissions_and_host_emulation_are_poisoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = importlib.import_module("relativity_kernel_dsl.scratch_contract_artifact_v1")

    def poisoned(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production histogram helper/source emulation is poisoned")

    monkeypatch.setattr(artifact, "_emit_glsl", poisoned)
    monkeypatch.setattr(RecordingRenderer, "dispatch_compute", poisoned)
    result = radix_histogram_oracle_v1((0, 1, 1, 0xFFFFFFFF), 4, 0)
    assert result.bins[0] == 1 and result.bins[1] == 2 and result.bins[255] == 1

    module_path = Path(importlib.import_module(
        "relativity_kernel_dsl.scratch_histogram_oracle_v1"
    ).__file__)
    source = module_path.read_text(encoding="utf-8")
    assert "numpy" not in source
    assert "scratch_contract_artifact_v1" not in source
    assert "bvh_pipeline_scan_v1_downstream" not in source
    assert "RecordingRenderer" not in source


@pytest.mark.parametrize(
    ("name", "positions", "radii"),
    (
        ("n1", ((1.25, -2.5, 7.0),), (0.5,)),
        ("equal-n8", ((3.0, 3.0, 3.0),) * 8, (0.0,) * 8),
        ("repeated-prefix-n8", tuple((float(i), float(i % 2), float(i % 3)) for i in range(8)), (0.25,) * 8),
        *((f"random-n{n}", _positions(0x5CA18 + n, n), _radii(0x5CA18 + n, n))
          for n in (8, 63, 64, 65, 255, 256)),
    ),
)
def test_bounded_clean_room_tracer_matches_existing_serial_recording_host_exact_bytes(
    name: str,
    positions: tuple[tuple[float, float, float], ...],
    radii: tuple[float, ...],
) -> None:
    trace = trace_corrected_bvh_histograms_v1(positions, radii)
    assert type(trace) is ScratchHistogramTraceV1
    assert trace.workload == name.split("-n", 1)[0] or name.startswith("random-") or name == "n1"
    assert type(trace.morton_keys) is tuple and len(trace.morton_keys) == len(positions)
    assert trace.shifts == SHIFTS
    assert len(trace.passes) == 4
    if name == "equal-n8":
        assert len(set(trace.morton_keys)) == 1
    if name == "repeated-prefix-n8":
        assert len(set(trace.morton_keys)) == 8
        assert len(set(key >> 24 for key in trace.morton_keys)) < 8
    for shift, result in zip(SHIFTS, trace.passes):
        assert result.evidence.shift == shift
        assert result.little_endian_bytes == _recording_host_histogram(trace.morton_keys, shift)
    assert (
        trace.scratch_private_array_behaviorally_equivalent
        and trace.scratch_workgroup_array_behaviorally_equivalent
        and trace.histogram_ssbo_behaviorally_equivalent
    )
    assert not trace.pipeline_simplification_claimed
    assert not trace.performance_claimed
    assert not trace.cooperative_execution_claimed
    assert not trace.native_runtime_used


def test_clean_room_tracer_rejects_mutable_malformed_or_out_of_bound_workloads() -> None:
    good_position = ((0.0, 0.0, 0.0),)
    for positions, radii in (
        ([], ()), ((), ()), (good_position, []), (good_position, (0.0, 1.0)),
        (((0.0, 0.0, True),), (0.0,)), (((0.0, 0.0, float("nan")),), (0.0,)),
        (good_position, (True,)), (good_position, (-1.0,)),
        (((0.0, 0.0, 0.0),) * 257, (0.0,) * 257),
    ):
        with pytest.raises(ScratchHistogramOracleErrorV1):
            trace_corrected_bvh_histograms_v1(positions, radii)  # type: ignore[arg-type]
