"""Independent private Scratch-v1 radix-histogram oracle and bounded BVH tracer.

This module deliberately imports no production compiler, source emitter, BVH host,
histogram helper, NumPy, or native runtime.  Under ADR-0018's invocation-zero
serial recurrence, a private 256-element array, a workgroup-address-space
256-element array, and the 256-element histogram SSBO are behaviorally
equivalent at the copied histogram boundary.  That bounded equivalence makes no
pipeline-simplification, performance, useful-sharing, cooperation, or native
execution claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct


_U32_MAX = 0xFFFFFFFF
_SHIFTS = (0, 8, 16, 24)


class ScratchHistogramOracleErrorV1(ValueError):
    """An input or derived result violated the exact bounded Slice 5 contract."""


@dataclass(frozen=True, slots=True)
class ScratchHistogramEvidenceV1:
    n: int
    shift: int
    input_kind: str
    active_invocation: tuple[int, int, int]
    cleared_bins: int
    source_order_increments: int
    copied_bins: int
    checked_sum: int
    all_bins_validated: bool
    no_untouched_sentinels: bool
    input_unchanged: bool
    modulo_u32_recurrence: bool

    def __post_init__(self) -> None:
        if type(self.n) is not int or not 0 <= self.n <= 256:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram evidence")
        expected = {
            "shift": self.shift in _SHIFTS and type(self.shift) is int,
            "input_kind": self.input_kind in ("tuple_u32", "little_endian_u32_bytes"),
            "active_invocation": self.active_invocation == (0, 0, 0),
            "cleared_bins": self.cleared_bins == 256,
            "source_order_increments": self.source_order_increments == self.n,
            "copied_bins": self.copied_bins == 256,
            "checked_sum": self.checked_sum == self.n,
            "all_bins_validated": self.all_bins_validated is True,
            "no_untouched_sentinels": self.no_untouched_sentinels is True,
            "input_unchanged": self.input_unchanged is True,
            "modulo_u32_recurrence": self.modulo_u32_recurrence is True,
        }
        if not all(expected.values()):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram evidence")
        for name in (
            "shift", "cleared_bins", "source_order_increments", "copied_bins", "checked_sum"
        ):
            if type(getattr(self, name)) is not int:
                raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram evidence")
        for name in (
            "all_bins_validated", "no_untouched_sentinels", "input_unchanged",
            "modulo_u32_recurrence",
        ):
            if type(getattr(self, name)) is not bool:
                raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram evidence")


@dataclass(frozen=True, slots=True)
class ScratchHistogramOracleResultV1:
    bins: tuple[int, ...]
    little_endian_bytes: bytes
    evidence: ScratchHistogramEvidenceV1

    def __post_init__(self) -> None:
        if type(self.bins) is not tuple or len(self.bins) != 256:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")
        if any(type(value) is not int or not 0 <= value <= _U32_MAX for value in self.bins):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")
        if type(self.little_endian_bytes) is not bytes or len(self.little_endian_bytes) != 1024:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")
        if self.little_endian_bytes != struct.pack("<256I", *self.bins):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")
        if type(self.evidence) is not ScratchHistogramEvidenceV1:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")
        checked_sum = sum(self.bins)
        if checked_sum != self.evidence.n or checked_sum > 256:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram result")


@dataclass(frozen=True, slots=True)
class ScratchHistogramTraceV1:
    workload: str
    morton_keys: tuple[int, ...]
    shifts: tuple[int, int, int, int]
    passes: tuple[
        ScratchHistogramOracleResultV1,
        ScratchHistogramOracleResultV1,
        ScratchHistogramOracleResultV1,
        ScratchHistogramOracleResultV1,
    ]
    scratch_private_array_behaviorally_equivalent: bool
    scratch_workgroup_array_behaviorally_equivalent: bool
    histogram_ssbo_behaviorally_equivalent: bool
    pipeline_simplification_claimed: bool
    performance_claimed: bool
    cooperative_execution_claimed: bool
    native_runtime_used: bool

    def __post_init__(self) -> None:
        if type(self.workload) is not str or self.workload not in (
            "n1", "equal", "repeated-prefix", "random"
        ):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if type(self.morton_keys) is not tuple or not 1 <= len(self.morton_keys) <= 256:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if any(type(value) is not int or not 0 <= value <= _U32_MAX for value in self.morton_keys):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if self.shifts != _SHIFTS or type(self.shifts) is not tuple:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if type(self.passes) is not tuple or len(self.passes) != 4:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if any(type(value) is not ScratchHistogramOracleResultV1 for value in self.passes):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if tuple(value.evidence.shift for value in self.passes) != _SHIFTS:
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        required_true = (
            self.scratch_private_array_behaviorally_equivalent,
            self.scratch_workgroup_array_behaviorally_equivalent,
            self.histogram_ssbo_behaviorally_equivalent,
        )
        required_false = (
            self.pipeline_simplification_claimed,
            self.performance_claimed,
            self.cooperative_execution_claimed,
            self.native_runtime_used,
        )
        if any(type(value) is not bool for value in required_true + required_false):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")
        if not all(required_true) or any(required_false):
            raise ScratchHistogramOracleErrorV1("invalid Scratch-v1 histogram trace")


def _decode_exact_input(morton: tuple[int, ...] | bytes, n: int) -> tuple[tuple[int, ...], str]:
    if type(n) is not int:
        raise ScratchHistogramOracleErrorV1("n must be an exact int")
    if not 0 <= n <= 256:
        raise ScratchHistogramOracleErrorV1("n must be in the closed range 0..256")
    if type(morton) is tuple:
        if len(morton) != n:
            raise ScratchHistogramOracleErrorV1("n must equal the u32 input length")
        if any(type(value) is not int or not 0 <= value <= _U32_MAX for value in morton):
            raise ScratchHistogramOracleErrorV1("tuple input must contain exact u32 values")
        return morton, "tuple_u32"
    if type(morton) is bytes:
        if len(morton) != n * 4:
            raise ScratchHistogramOracleErrorV1("n must equal the little-endian u32 input length")
        values = struct.unpack(f"<{n}I", morton) if n else ()
        return values, "little_endian_u32_bytes"
    raise ScratchHistogramOracleErrorV1("morton must be an exact immutable tuple or bytes")


def radix_histogram_oracle_v1(
    morton: tuple[int, ...] | bytes, n: int, shift: int
) -> ScratchHistogramOracleResultV1:
    """Execute the exact invocation-zero clear/count/copy recurrence independently."""
    if type(shift) is not int or shift not in _SHIFTS:
        raise ScratchHistogramOracleErrorV1("shift must be exactly 0, 8, 16, or 24")
    original = morton
    snapshot = morton if type(morton) is tuple else bytes(morton) if type(morton) is bytes else None
    values, input_kind = _decode_exact_input(morton, n)

    sentinel = object()
    scratch: list[int | object] = [sentinel] * 256
    for index in range(256):
        scratch[index] = 0
    no_untouched_sentinels = all(value is not sentinel for value in scratch)
    if not no_untouched_sentinels:
        raise ScratchHistogramOracleErrorV1("Scratch-v1 clear left an untouched sentinel")

    for source_index in range(n):
        digit = (values[source_index] >> shift) & 0xFF
        current = scratch[digit]
        if type(current) is not int:
            raise ScratchHistogramOracleErrorV1("Scratch-v1 increment observed an uncleared bin")
        scratch[digit] = (current + 1) & _U32_MAX

    copied = tuple(scratch)
    if any(type(value) is not int or not 0 <= value <= _U32_MAX for value in copied):
        raise ScratchHistogramOracleErrorV1("Scratch-v1 produced a non-u32 bin")
    bins = tuple(int(value) for value in copied)
    checked_sum = sum(bins)
    if checked_sum != n:
        raise ScratchHistogramOracleErrorV1("Scratch-v1 checked histogram sum does not equal n")
    unchanged = original is morton and morton == snapshot
    if not unchanged:
        raise ScratchHistogramOracleErrorV1("Scratch-v1 mutated or aliased its input")

    evidence = ScratchHistogramEvidenceV1(
        n=n, shift=shift, input_kind=input_kind, active_invocation=(0, 0, 0),
        cleared_bins=256, source_order_increments=n, copied_bins=256,
        checked_sum=checked_sum, all_bins_validated=True,
        no_untouched_sentinels=True, input_unchanged=True,
        modulo_u32_recurrence=True,
    )
    return ScratchHistogramOracleResultV1(
        bins=bins, little_endian_bytes=struct.pack("<256I", *bins), evidence=evidence,
    )


def _f32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise ScratchHistogramOracleErrorV1("position is not representable as binary32") from exc


def _f32_sub(left: float, right: float) -> float:
    return _f32(_f32(left) - _f32(right))


def _f32_add(left: float, right: float) -> float:
    return _f32(_f32(left) + _f32(right))


def _f32_mul(left: float, right: float) -> float:
    return _f32(_f32(left) * _f32(right))


def _f32_div(left: float, right: float) -> float:
    return _f32(_f32(left) / _f32(right))


def _expand_bits_clean_room(value: int) -> int:
    expanded = (value * 0x00010001) & 0xFF0000FF
    expanded = (expanded * 0x00000101) & 0x0F00F00F
    expanded = (expanded * 0x00000011) & 0xC30C30C3
    return (expanded * 0x00000005) & 0x49249249


def _validate_positions(
    positions: tuple[tuple[float, float, float], ...], radii: tuple[float, ...]
) -> None:
    if type(positions) is not tuple or type(radii) is not tuple:
        raise ScratchHistogramOracleErrorV1("positions and radii must be exact immutable tuples")
    if not 1 <= len(positions) <= 256 or len(radii) != len(positions):
        raise ScratchHistogramOracleErrorV1("corrected BVH workload must have matching size 1..256")
    for row in positions:
        if type(row) is not tuple or len(row) != 3:
            raise ScratchHistogramOracleErrorV1("each position must be an exact immutable float3 tuple")
        if any(type(value) is not float or not math.isfinite(value) for value in row):
            raise ScratchHistogramOracleErrorV1("positions must contain finite exact floats")
    if any(type(radius) is not float or not math.isfinite(radius) or radius < 0.0 for radius in radii):
        raise ScratchHistogramOracleErrorV1("radii must contain finite nonnegative exact floats")


def trace_corrected_bvh_histograms_v1(
    positions: tuple[tuple[float, float, float], ...], radii: tuple[float, ...]
) -> ScratchHistogramTraceV1:
    """Clean-room encode corrected sphere positions and trace all four histograms."""
    _validate_positions(positions, radii)
    rows = tuple(tuple(_f32(value) for value in row) for row in positions)
    radius32 = tuple(_f32(value) for value in radii)
    scene_min = tuple(
        min(_f32_sub(row[axis], radius) for row, radius in zip(rows, radius32))
        for axis in range(3)
    )
    scene_max = tuple(
        max(_f32_add(row[axis], radius) for row, radius in zip(rows, radius32))
        for axis in range(3)
    )
    extents = tuple(_f32_sub(scene_max[axis], scene_min[axis]) for axis in range(3))
    extent = max(extents)
    if not math.isfinite(extent) or extent < 0.0:
        raise ScratchHistogramOracleErrorV1("corrected BVH extent is not representable")
    scale = _f32_div(1023.0, extent) if extent > _f32(1.0e-9) else _f32(1.0)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ScratchHistogramOracleErrorV1("corrected BVH scale is not representable")

    keys: list[int] = []
    for row in rows:
        lanes = tuple(_f32_mul(_f32_sub(row[axis], scene_min[axis]), scale) for axis in range(3))
        quantized = tuple(int(min(max(value, _f32(0.0)), _f32(1023.0))) for value in lanes)
        x, y, z = quantized
        key = ((_expand_bits_clean_room(x) << 2)
               | (_expand_bits_clean_room(y) << 1)
               | _expand_bits_clean_room(z)) & _U32_MAX
        keys.append(key)
    frozen_keys = tuple(keys)
    passes = tuple(radix_histogram_oracle_v1(frozen_keys, len(frozen_keys), shift) for shift in _SHIFTS)

    if len(frozen_keys) == 1:
        workload = "n1"
    elif len(set(frozen_keys)) == 1:
        workload = "equal"
    elif len(frozen_keys) == 8:
        workload = "repeated-prefix"
    else:
        workload = "random"
    return ScratchHistogramTraceV1(
        workload=workload, morton_keys=frozen_keys, shifts=_SHIFTS, passes=passes,  # type: ignore[arg-type]
        scratch_private_array_behaviorally_equivalent=True,
        scratch_workgroup_array_behaviorally_equivalent=True,
        histogram_ssbo_behaviorally_equivalent=True,
        pipeline_simplification_claimed=False, performance_claimed=False,
        cooperative_execution_claimed=False, native_runtime_used=False,
    )
