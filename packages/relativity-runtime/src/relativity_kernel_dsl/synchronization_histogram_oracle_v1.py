"""Independent exact histogram oracle and cooperative Slice-4 tracer.

This add-only private Slice-6 module computes expected u32 histograms without
using an emitter, host emulation, numerical package, or pre-existing histogram
helper.  It invokes the canonical Slice-4 abstract machine only after deriving
that expectation.  Full-size runs are deterministic adversarial samples, never
an exhaustive proof.  Reduced exhaustive evidence remains the separate Slice-5
claim recorded in each cooperative result.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import math
import random
import struct

from .synchronization_abstract_machine_v1 import run_synchronization_abstract_machine_v1

_U32_MAX = 0xFFFFFFFF
_SHIFTS = (0, 8, 16, 24)
_LANES = 64
_BINS = 256
_ERROR = "invalid Synchronization-v1 histogram oracle candidate"
_ORACLE_CLAIM = "independent_clean_room_u32_histogram_oracle"
_FULL_SIZE_CLAIM = "full_size_adversarial_schedules_non_exhaustive"
_REDUCED_CLAIM = "slice5_enumerated_reduced_models_separate"
_BVH_CLAIM = "corrected_bvh_inputs_and_cooperative_histograms_only"


class SynchronizationHistogramOracleErrorV1(ValueError):
    """An exact input, derived value, or frozen evidence graph failed closed."""


@dataclass(frozen=True, slots=True)
class HistogramInputV1:
    morton: tuple[int, ...]
    n: int
    shift: int
    capacity: int


@dataclass(frozen=True, slots=True)
class HistogramOracleEvidenceV1:
    input: HistogramInputV1
    bins: tuple[int, ...]
    little_endian_bytes: bytes
    checked_sum: int
    all_bins_checked: bool
    input_unchanged: bool
    claim: str


@dataclass(frozen=True, slots=True)
class CooperativeScheduleEvidenceV1:
    scheduler_index: int
    scheduler_kind: str
    scheduler_seed: int | None
    lane_order: tuple[int, ...]
    histogram: tuple[int, ...]
    little_endian_bytes: bytes
    checked_sum: int
    external_write_indices: tuple[int, ...]
    barrier_epochs: tuple[tuple[str, int, int, int], ...]
    atomic_count: int
    claim: str


@dataclass(frozen=True, slots=True)
class CooperativeHistogramEvidenceV1:
    input: HistogramInputV1
    workload: str
    oracle: HistogramOracleEvidenceV1
    schedule_count: int
    schedules: tuple[CooperativeScheduleEvidenceV1, ...]
    all_schedules_equal_oracle: bool
    full_size_exhaustive: bool
    claim: str
    reduced_model_check_claim: str
    native_runtime_used: bool
    performance_claimed: bool


@dataclass(frozen=True, slots=True)
class CorrectedBVHInputV1:
    positions: tuple[tuple[float, float, float], ...]
    radii: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CorrectedBVHParityEvidenceV1:
    input: CorrectedBVHInputV1
    morton_keys: tuple[int, ...]
    shifts: tuple[int, int, int, int]
    passes: tuple[
        CooperativeHistogramEvidenceV1,
        CooperativeHistogramEvidenceV1,
        CooperativeHistogramEvidenceV1,
        CooperativeHistogramEvidenceV1,
    ]
    corrected_sphere_morton_derived_independently: bool
    scratch_serial_parity_claimed: bool
    recording_host_parity_claimed: bool
    native_runtime_used: bool
    performance_claimed: bool
    claim: str


def _fail() -> None:
    raise SynchronizationHistogramOracleErrorV1(_ERROR)


def _checked_input(morton: object, n: object, shift: object) -> HistogramInputV1:
    if type(morton) is not tuple:
        _fail()
    if any(type(value) is not int or not 0 <= value <= _U32_MAX for value in morton):
        _fail()
    if type(n) is not int or not 0 <= n <= 256 or len(morton) < n:
        _fail()
    if type(shift) is not int or shift not in _SHIFTS:
        _fail()
    return HistogramInputV1(morton, n, shift, len(morton))


def histogram_oracle_v1(
    morton: tuple[int, ...], n: int, shift: int,
) -> HistogramOracleEvidenceV1:
    """Derive all 256 bins directly from the immutable active u32 prefix."""
    checked = _checked_input(morton, n, shift)
    snapshot = tuple(checked.morton)
    sentinel = object()
    bins: list[int | object] = [sentinel] * _BINS
    for index in range(_BINS):
        bins[index] = 0
    if any(value is sentinel for value in bins):
        _fail()
    for source_index in range(checked.n):
        digit = (checked.morton[source_index] >> checked.shift) & 0xFF
        current = bins[digit]
        if type(current) is not int:
            _fail()
        bins[digit] = (current + 1) & _U32_MAX
    frozen = tuple(bins)
    if len(frozen) != _BINS or any(type(value) is not int or not 0 <= value <= _U32_MAX for value in frozen):
        _fail()
    exact_bins = tuple(int(value) for value in frozen)
    checked_sum = sum(exact_bins)
    unchanged = checked.morton == snapshot
    if checked_sum != checked.n or not unchanged:
        _fail()
    result = HistogramOracleEvidenceV1(
        checked, exact_bins, struct.pack("<256I", *exact_bins), checked_sum,
        True, True, _ORACLE_CLAIM,
    )
    validate_histogram_oracle_evidence_v1(result)
    return result


def _bit_reverse_six(value: int) -> int:
    result = 0
    for _ in range(6):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def _canonical_schedule(index: int) -> tuple[str, int | None, tuple[int, ...]]:
    if index == 0:
        return "lane_permutation", None, tuple(range(_LANES))
    if index == 1:
        return "lane_permutation", None, tuple(reversed(range(_LANES)))
    if index == 2:
        return "lane_permutation", None, tuple(range(0, _LANES, 2)) + tuple(range(1, _LANES, 2))
    if index == 3:
        return "operation_seed", 0x600D0003, tuple(range(_LANES))
    if index == 4:
        return "lane_permutation", None, tuple(sorted(range(_LANES), key=_bit_reverse_six))
    if index == 5:
        return "operation_seed", 0xFFFFFFFF, tuple(range(_LANES))
    if index & 1:
        return "operation_seed", (0xA5A50000 ^ index) & _U32_MAX, tuple(range(_LANES))
    order = list(range(_LANES))
    random.Random(0xC001D00D ^ index).shuffle(order)
    return "lane_permutation", None, tuple(order)


def _workload(morton: tuple[int, ...], n: int) -> str:
    values = morton[:n]
    if n == 0:
        return "empty"
    if len(set(values)) == 1:
        return "all-equal-contention"
    if n > 1 and len(set(values)) == 2 and all(values[index] == values[index & 1] for index in range(n)):
        return "alternating"
    if n == 256 and values == tuple(index * 0x01010101 for index in range(256)):
        return "full-range"
    if len(set(values)) < n:
        return "repeated-prefixes"
    if n == 256:
        return "random"
    return "boundary"


def trace_cooperative_histogram_v1(
    morton: tuple[int, ...], n: int, shift: int, *, schedule_count: int = 16,
) -> CooperativeHistogramEvidenceV1:
    """Compare deterministic full-size Slice-4 schedules with the clean-room oracle."""
    checked = _checked_input(morton, n, shift)
    if type(schedule_count) is not int or not 1 <= schedule_count <= 256:
        _fail()
    oracle = histogram_oracle_v1(checked.morton, checked.n, checked.shift)
    runs: list[CooperativeScheduleEvidenceV1] = []
    for index in range(schedule_count):
        kind, seed, lane_order = _canonical_schedule(index)
        if kind == "operation_seed":
            machine = run_synchronization_abstract_machine_v1(
                checked.morton, checked.n, checked.shift, seed=seed,
            )
        else:
            machine = run_synchronization_abstract_machine_v1(
                checked.morton, checked.n, checked.shift, schedule=lane_order,
            )
        writes = machine.final_state.external_writes
        write_indices = tuple(write.index for write in writes)
        epochs = tuple(
            (epoch.barrier, epoch.before, epoch.after, len(epoch.arriving_lanes))
            for epoch in machine.epochs
        )
        atomics = tuple(event for event in machine.events if event.operation == "atomic_add")
        histogram_bytes = struct.pack("<256I", *machine.histogram)
        if (
            machine.histogram != oracle.bins
            or histogram_bytes != oracle.little_endian_bytes
            or sum(machine.histogram) != checked.n
            or write_indices != tuple(range(_BINS))
            or len(set(write_indices)) != _BINS
            or epochs != (("B0", 0, 1, 64), ("B1", 1, 2, 64))
            or len(atomics) != checked.n
        ):
            _fail()
        runs.append(CooperativeScheduleEvidenceV1(
            index, kind, seed, lane_order, machine.histogram, histogram_bytes,
            sum(machine.histogram), write_indices, epochs, len(atomics), _FULL_SIZE_CLAIM,
        ))
    result = CooperativeHistogramEvidenceV1(
        checked, _workload(checked.morton, checked.n), oracle, schedule_count,
        tuple(runs), True, False, _FULL_SIZE_CLAIM, _REDUCED_CLAIM, False, False,
    )
    return result


def _f32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc


def _f32_sub(left: float, right: float) -> float:
    return _f32(_f32(left) - _f32(right))


def _f32_add(left: float, right: float) -> float:
    return _f32(_f32(left) + _f32(right))


def _f32_mul(left: float, right: float) -> float:
    return _f32(_f32(left) * _f32(right))


def _f32_div(left: float, right: float) -> float:
    return _f32(_f32(left) / _f32(right))


def _expand_bits(value: int) -> int:
    expanded = (value * 0x00010001) & 0xFF0000FF
    expanded = (expanded * 0x00000101) & 0x0F00F00F
    expanded = (expanded * 0x00000011) & 0xC30C30C3
    return (expanded * 0x00000005) & 0x49249249


def _checked_corrected_input(positions: object, radii: object) -> CorrectedBVHInputV1:
    if type(positions) is not tuple or type(radii) is not tuple:
        _fail()
    if not 1 <= len(positions) <= 256 or len(radii) != len(positions):
        _fail()
    for row in positions:
        if (
            type(row) is not tuple or len(row) != 3
            or any(type(value) is not float or not math.isfinite(value) for value in row)
        ):
            _fail()
    if any(type(value) is not float or not math.isfinite(value) or value < 0.0 for value in radii):
        _fail()
    return CorrectedBVHInputV1(positions, radii)


def _derive_corrected_morton(input_record: CorrectedBVHInputV1) -> tuple[int, ...]:
    rows = tuple(tuple(_f32(value) for value in row) for row in input_record.positions)
    radii = tuple(_f32(value) for value in input_record.radii)
    scene_min = tuple(
        min(_f32_sub(row[axis], radius) for row, radius in zip(rows, radii))
        for axis in range(3)
    )
    scene_max = tuple(
        max(_f32_add(row[axis], radius) for row, radius in zip(rows, radii))
        for axis in range(3)
    )
    extent = max(_f32_sub(scene_max[axis], scene_min[axis]) for axis in range(3))
    if not math.isfinite(extent) or extent < 0.0:
        _fail()
    scale = _f32_div(1023.0, extent) if extent > _f32(1.0e-9) else _f32(1.0)
    if not math.isfinite(scale) or scale <= 0.0:
        _fail()
    result: list[int] = []
    for row in rows:
        coordinates = tuple(
            _f32_mul(_f32_sub(row[axis], scene_min[axis]), scale)
            for axis in range(3)
        )
        x, y, z = tuple(int(min(max(value, _f32(0.0)), _f32(1023.0))) for value in coordinates)
        result.append(((_expand_bits(x) << 2) | (_expand_bits(y) << 1) | _expand_bits(z)) & _U32_MAX)
    return tuple(result)


def trace_corrected_bvh_histograms_v1(
    positions: tuple[tuple[float, float, float], ...], radii: tuple[float, ...],
    *, schedule_count: int = 16,
) -> CorrectedBVHParityEvidenceV1:
    """Derive corrected-sphere Morton keys independently and trace four digit passes."""
    checked = _checked_corrected_input(positions, radii)
    if type(schedule_count) is not int or not 1 <= schedule_count <= 256:
        _fail()
    before = (checked.positions, checked.radii)
    keys = _derive_corrected_morton(checked)
    if before != (checked.positions, checked.radii):
        _fail()
    passes = tuple(
        trace_cooperative_histogram_v1(keys, len(keys), shift, schedule_count=schedule_count)
        for shift in _SHIFTS
    )
    result = CorrectedBVHParityEvidenceV1(
        checked, keys, _SHIFTS, passes, True, False, False, False, False, _BVH_CLAIM,  # type: ignore[arg-type]
    )
    return result


def _exact_graph_equal(candidate: object, expected: object, active: set[int] | None = None) -> bool:
    if active is None:
        active = set()
    if type(candidate) is not type(expected):
        return False
    if type(expected) is tuple:
        marker = id(candidate)
        if marker in active:
            return False
        active.add(marker)
        try:
            return len(candidate) == len(expected) and all(
                _exact_graph_equal(left, right, active) for left, right in zip(candidate, expected)
            )
        finally:
            active.remove(marker)
    if is_dataclass(expected):
        marker = id(candidate)
        if marker in active:
            return False
        active.add(marker)
        try:
            return all(
                _exact_graph_equal(getattr(candidate, field.name), getattr(expected, field.name), active)
                for field in fields(expected)
            )
        finally:
            active.remove(marker)
    if isinstance(expected, Enum):
        return candidate is expected
    return type(expected) in {str, int, bool, bytes, float, type(None)} and candidate == expected


def validate_histogram_oracle_evidence_v1(candidate: object) -> None:
    """Recompute and reject any mutable, mistyped, aliased, or forged oracle graph."""
    try:
        if type(candidate) is not HistogramOracleEvidenceV1 or type(candidate.input) is not HistogramInputV1:
            _fail()
        checked = _checked_input(candidate.input.morton, candidate.input.n, candidate.input.shift)
        if candidate.input.capacity != len(candidate.input.morton) or type(candidate.input.capacity) is not int:
            _fail()
        expected_bins = [0] * _BINS
        for value in checked.morton[:checked.n]:
            expected_bins[(value >> checked.shift) & 0xFF] = (
                expected_bins[(value >> checked.shift) & 0xFF] + 1
            ) & _U32_MAX
        frozen = tuple(expected_bins)
        expected = HistogramOracleEvidenceV1(
            checked, frozen, struct.pack("<256I", *frozen), sum(frozen),
            True, True, _ORACLE_CLAIM,
        )
        if not _exact_graph_equal(candidate, expected):
            _fail()
    except SynchronizationHistogramOracleErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc


def validate_cooperative_histogram_evidence_v1(candidate: object) -> None:
    """Replay the canonical schedule set and reject any weakened or forged graph."""
    try:
        if type(candidate) is not CooperativeHistogramEvidenceV1:
            _fail()
        if type(candidate.schedule_count) is not int or not 1 <= candidate.schedule_count <= 256:
            _fail()
        expected = trace_cooperative_histogram_v1(
            candidate.input.morton, candidate.input.n, candidate.input.shift,
            schedule_count=candidate.schedule_count,
        )
        if not _exact_graph_equal(candidate, expected):
            _fail()
    except RecursionError as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc
    except SynchronizationHistogramOracleErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc


def validate_corrected_bvh_parity_evidence_v1(candidate: object) -> None:
    """Re-derive corrected Morton keys and all cooperative pass evidence."""
    try:
        if type(candidate) is not CorrectedBVHParityEvidenceV1 or type(candidate.input) is not CorrectedBVHInputV1:
            _fail()
        schedule_counts = tuple(run.schedule_count for run in candidate.passes)
        if len(schedule_counts) != 4 or len(set(schedule_counts)) != 1:
            _fail()
        expected = trace_corrected_bvh_histograms_v1(
            candidate.input.positions, candidate.input.radii,
            schedule_count=schedule_counts[0],
        )
        if not _exact_graph_equal(candidate, expected):
            _fail()
    except RecursionError as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc
    except SynchronizationHistogramOracleErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationHistogramOracleErrorV1(_ERROR) from exc


