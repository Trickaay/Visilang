"""Independent CSR source-order binary64 oracle for ADR-0017 Slice 3.

This private module deliberately has no dependency on production FMM, NumPy,
shared TypedIR, a backend, or a runtime.  Inputs and evidence are bytes-owned or
exact immutable Python records only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct


_U32_MAX = 0xFFFF_FFFF
MAX_VALUE_COUNT = 1_000_000
MAX_SEGMENT_COUNT = 1_000_000


@dataclass(frozen=True, slots=True)
class SegmentedReduceOracleInput:
    """Exact immutable inputs for one bounded scalar-f64 CSR reduction."""

    value_count: int
    segment_count: int
    contributions: tuple[float, ...] | bytes
    segment_offsets: tuple[int, ...] | bytes


@dataclass(frozen=True, slots=True)
class SegmentedReduceOracleEvidence:
    """Exact values and their canonical little-endian binary64 representation."""

    segment_sums: tuple[float, ...]
    segment_sums_le: bytes


class SegmentedReduceOracleError(ValueError):
    """The input cannot produce valid finite ADR-0017 oracle evidence."""


def _validate_count(name: str, value: object, bound: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact nonbool int")
    if value < 0 or value > _U32_MAX:
        raise ValueError(f"{name} must fit u32")
    if value > bound:
        raise ValueError(f"{name} exceeds the bounded oracle dimension")
    return value


def _decode_contributions(value: object, value_count: int) -> tuple[float, ...]:
    if type(value) is tuple:
        if len(value) != value_count:
            raise ValueError("contributions length must equal value_count")
        if any(type(item) is not float for item in value):
            raise TypeError("contributions tuple must contain exact Python floats")
        contributions = tuple(item for item in value)
    elif type(value) is bytes:
        expected_bytes = value_count * 8
        if len(value) != expected_bytes:
            raise ValueError("contributions bytes length must equal value_count * 8")
        contributions = tuple(item[0] for item in struct.iter_unpack("<d", value))
    else:
        raise TypeError("contributions must be exact bytes or an exact tuple of Python floats")
    if any(not math.isfinite(item) for item in contributions):
        raise SegmentedReduceOracleError("non-finite input contribution is forbidden")
    return contributions


def _decode_offsets(value: object, segment_count: int) -> tuple[int, ...]:
    required_count = segment_count + 1
    if type(value) is tuple:
        if len(value) != required_count:
            raise ValueError("segment_offsets length must equal segment_count + 1")
        if any(type(item) is not int for item in value):
            raise TypeError("segment_offsets tuple must contain exact nonbool u32 ints")
        if any(item < 0 or item > _U32_MAX for item in value):
            raise ValueError("segment_offsets entries must fit u32")
        offsets = tuple(item for item in value)
    elif type(value) is bytes:
        expected_bytes = required_count * 4
        if len(value) != expected_bytes:
            raise ValueError("segment_offsets bytes length must equal (segment_count + 1) * 4")
        offsets = tuple(item[0] for item in struct.iter_unpack("<I", value))
    else:
        raise TypeError("segment_offsets must be exact bytes or an exact tuple of u32 ints")
    return offsets


def _validate_csr(offsets: tuple[int, ...], value_count: int) -> None:
    if offsets[0] != 0:
        raise SegmentedReduceOracleError("CSR segment_offsets must begin at zero")
    previous = offsets[0]
    for offset in offsets:
        if offset > value_count:
            raise SegmentedReduceOracleError("CSR segment_offsets entries must not exceed value_count")
        if offset < previous:
            raise SegmentedReduceOracleError("CSR segment_offsets must be nondecreasing")
        previous = offset
    if offsets[-1] != value_count:
        raise SegmentedReduceOracleError("CSR final segment_offset must equal value_count")


def _binary64(value: float) -> float:
    """Materialize one little-endian binary64 RNE operation result."""
    return struct.unpack("<d", struct.pack("<d", value))[0]


def segmented_reduce_binary64_oracle(inputs: object) -> SegmentedReduceOracleEvidence:
    """Fold every CSR segment from exact +0.0 in source order.

    Every addition is explicitly packed and unpacked as binary64.  All input
    validation completes before folding, and no evidence is returned if an
    input or intermediate/final result is non-finite.
    """
    if type(inputs) is not SegmentedReduceOracleInput:
        raise TypeError("oracle requires an exact SegmentedReduceOracleInput")

    value_count = _validate_count("value_count", inputs.value_count, MAX_VALUE_COUNT)
    segment_count = _validate_count("segment_count", inputs.segment_count, MAX_SEGMENT_COUNT)
    contributions = _decode_contributions(inputs.contributions, value_count)
    offsets = _decode_offsets(inputs.segment_offsets, segment_count)
    _validate_csr(offsets, value_count)

    results: list[float] = []
    for segment_index in range(segment_count):
        accumulator = struct.unpack("<d", b"\x00" * 8)[0]
        start = offsets[segment_index]
        stop = offsets[segment_index + 1]
        for contribution_index in range(start, stop):
            accumulator = _binary64(accumulator + contributions[contribution_index])
            if not math.isfinite(accumulator):
                raise SegmentedReduceOracleError(
                    "non-finite result from binary64 addition is forbidden"
                )
        results.append(accumulator)

    segment_sums = tuple(results)
    segment_sums_le = b"".join(struct.pack("<d", value) for value in segment_sums)
    return SegmentedReduceOracleEvidence(segment_sums, segment_sums_le)


__all__ = (
    "MAX_SEGMENT_COUNT",
    "MAX_VALUE_COUNT",
    "SegmentedReduceOracleError",
    "SegmentedReduceOracleEvidence",
    "SegmentedReduceOracleInput",
    "segmented_reduce_binary64_oracle",
)
