"""Contract Slice 3: independent CSR sequential-binary64 oracle."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
import random
import struct

import pytest

from relativity_kernel_dsl.segmented_reduce_oracle import (
    MAX_SEGMENT_COUNT,
    MAX_VALUE_COUNT,
    SegmentedReduceOracleEvidence,
    SegmentedReduceOracleInput,
    segmented_reduce_binary64_oracle,
)


def _f64(value: float) -> float:
    return struct.unpack("<d", struct.pack("<d", value))[0]


def _bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _independent_recurrence(
    contributions: tuple[float, ...], offsets: tuple[int, ...]
) -> tuple[float, ...]:
    outputs: list[float] = []
    for start, stop in zip(offsets, offsets[1:]):
        accumulator = struct.unpack("<d", b"\x00" * 8)[0]
        for index in range(start, stop):
            accumulator = struct.unpack(
                "<d", struct.pack("<d", accumulator + contributions[index])
            )[0]
        outputs.append(accumulator)
    return tuple(outputs)


def _run(
    contributions: tuple[float, ...] | bytes,
    offsets: tuple[int, ...] | bytes,
    *,
    value_count: int | None = None,
    segment_count: int | None = None,
) -> SegmentedReduceOracleEvidence:
    if value_count is None:
        value_count = len(contributions) if type(contributions) is tuple else len(contributions) // 8
    if segment_count is None:
        segment_count = (len(offsets) if type(offsets) is tuple else len(offsets) // 4) - 1
    return segmented_reduce_binary64_oracle(
        SegmentedReduceOracleInput(value_count, segment_count, contributions, offsets)
    )


def test_ordinary_empty_and_repeated_zero_length_segments_are_exact() -> None:
    evidence = _run((1.25, 2.5, -0.75, 8.0), (0, 2, 2, 3, 4, 4))
    assert type(evidence) is SegmentedReduceOracleEvidence
    assert evidence.segment_sums == (3.75, 0.0, -0.75, 8.0, 0.0)
    assert tuple(_bits(value) for value in evidence.segment_sums) == (
        0x400E000000000000,
        0,
        0xBFE8000000000000,
        0x4020000000000000,
        0,
    )
    assert evidence.segment_sums_le == struct.pack("<5d", *evidence.segment_sums)
    assert type(evidence.segment_sums) is tuple
    assert type(evidence.segment_sums_le) is bytes


def test_zero_segments_zero_values_and_empty_identity_are_positive_zero() -> None:
    zero = _run((), (0, 0, 0))
    assert tuple(_bits(value) for value in zero.segment_sums) == (0, 0)
    none = _run((), (0,))
    assert none.segment_sums == ()
    assert none.segment_sums_le == b""


def test_signed_zero_follows_actual_sequential_add_raw_bits() -> None:
    evidence = _run((-0.0, -0.0, +0.0, -0.0), (0, 1, 2, 3, 4))
    expected = _independent_recurrence((-0.0, -0.0, +0.0, -0.0), (0, 1, 2, 3, 4))
    assert tuple(_bits(value) for value in evidence.segment_sums) == tuple(
        _bits(value) for value in expected
    )
    assert tuple(_bits(value) for value in evidence.segment_sums) == (0, 0, 0, 0)


def test_source_order_exposes_cancellation_and_nonassociation() -> None:
    contributions = (1.0e16, 1.0, -1.0e16, 1.0e16, -1.0e16, 1.0)
    evidence = _run(contributions, (0, 3, 6))
    assert evidence.segment_sums == (0.0, 1.0)
    assert evidence.segment_sums != (math.fsum(contributions[:3]), math.fsum(contributions[3:]))


def test_smallest_subnormal_is_folded_without_flush_to_zero() -> None:
    smallest = struct.unpack("<d", struct.pack("<Q", 1))[0]
    evidence = _run((smallest, smallest, -smallest), (0, 2, 3))
    assert tuple(_bits(value) for value in evidence.segment_sums) == (2, 0x8000000000000001)


def test_exact_little_endian_bytes_inputs_and_outputs_are_supported() -> None:
    contribution_bytes = struct.pack("<4d", 1.0, -2.0, 4.5, 0.5)
    offset_bytes = struct.pack("<4I", 0, 2, 2, 4)
    evidence = _run(contribution_bytes, offset_bytes)
    assert evidence.segment_sums == (-1.0, 0.0, 5.0)
    assert evidence.segment_sums_le == struct.pack("<3d", -1.0, 0.0, 5.0)
    assert evidence.segment_sums_le is not contribution_bytes


def test_randomized_csr_matches_independent_explicit_binary64_recurrence() -> None:
    rng = random.Random(0x5E6D_64)
    for _ in range(256):
        value_count = rng.randrange(0, 65)
        segment_count = rng.randrange(0, 33) if value_count == 0 else rng.randrange(1, 33)
        contributions = tuple(
            _f64(math.ldexp(rng.uniform(-1.0, 1.0), rng.randrange(-1020, 900)))
            for _ in range(value_count)
        )
        if segment_count == 0:
            offsets = (0,)
        else:
            cuts = sorted(rng.randrange(value_count + 1) for _ in range(segment_count - 1))
            offsets = (0, *cuts, value_count)
        expected = _independent_recurrence(contributions, offsets)
        evidence = _run(contributions, offsets)
        assert tuple(_bits(value) for value in evidence.segment_sums) == tuple(
            _bits(value) for value in expected
        )
        assert evidence.segment_sums_le == b"".join(
            struct.pack("<d", value) for value in expected
        )


@pytest.mark.parametrize("bad", (True, False, 0.0, "0", None, object()))
@pytest.mark.parametrize("field", ("value_count", "segment_count"))
def test_counts_require_exact_nonbool_u32(field: str, bad: object) -> None:
    values: dict[str, object] = {
        "value_count": 0,
        "segment_count": 0,
        "contributions": (),
        "segment_offsets": (0,),
    }
    values[field] = bad
    with pytest.raises(TypeError, match=field):
        segmented_reduce_binary64_oracle(SegmentedReduceOracleInput(**values))


@pytest.mark.parametrize(
    ("value_count", "segment_count"),
    ((-1, 0), (0, -1), (0x1_0000_0000, 0), (0, 0x1_0000_0000)),
)
def test_counts_must_fit_u32(value_count: int, segment_count: int) -> None:
    with pytest.raises(ValueError, match="u32"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(value_count, segment_count, (), (0,))
        )


def test_dimensions_are_bounded_before_input_lengths_are_observed() -> None:
    class Throwing:
        def __getattribute__(self, _name: str) -> object:
            raise RuntimeError("must not inspect hostile input")

    with pytest.raises(ValueError, match="bounded"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(MAX_VALUE_COUNT + 1, 0, Throwing(), Throwing())
        )
    with pytest.raises(ValueError, match="bounded"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(0, MAX_SEGMENT_COUNT + 1, Throwing(), Throwing())
        )


@pytest.mark.parametrize(
    "contributions",
    ([1.0], bytearray(8), memoryview(b"\x00" * 8), (1,), (True,), (object(),)),
)
def test_contributions_reject_mutable_nonfloat_and_observable_inputs(contributions: object) -> None:
    with pytest.raises(TypeError, match="contributions"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(1, 1, contributions, (0, 1))
        )


def test_contributions_reject_subclasses_and_malformed_bytes() -> None:
    class FloatSubclass(float):
        pass

    class TupleSubclass(tuple):
        pass

    class BytesSubclass(bytes):
        pass

    for contributions in (
        (FloatSubclass(1.0),),
        TupleSubclass((1.0,)),
        BytesSubclass(struct.pack("<d", 1.0)),
        b"\x00" * 7,
        b"\x00" * 16,
    ):
        with pytest.raises((TypeError, ValueError), match="contributions"):
            segmented_reduce_binary64_oracle(
                SegmentedReduceOracleInput(1, 1, contributions, (0, 1))
            )


@pytest.mark.parametrize(
    "offsets",
    ([0], bytearray(4), memoryview(b"\x00" * 4), (False,), (0.0,), (object(),)),
)
def test_offsets_reject_mutable_non_u32_and_observable_inputs(offsets: object) -> None:
    with pytest.raises(TypeError, match="segment_offsets"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(0, 0, (), offsets)
        )


@pytest.mark.parametrize(
    "offsets",
    (
        (),
        (1, 1),
        (0, 2, 1),
        (0, 0, 2),
        (0, 0x1_0000_0000),
        b"\x00" * 3,
        b"\x00" * 8,
    ),
)
def test_csr_length_first_order_last_and_bounds_fail_closed(offsets: object) -> None:
    with pytest.raises(ValueError, match="segment_offsets|CSR|u32"):
        segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(1, 1, (1.0,), offsets)
        )


def test_nonfinite_inputs_and_any_overflow_result_are_rejected() -> None:
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="non-finite"):
            _run((value,), (0, 1))
    with pytest.raises(ValueError, match="non-finite result"):
        _run((1.7976931348623157e308, 1.7976931348623157e308), (0, 2))


def test_entire_input_is_validated_before_any_fold_can_overflow() -> None:
    with pytest.raises(ValueError, match="non-finite input"):
        _run((1.7976931348623157e308, 1.7976931348623157e308, math.nan), (0, 2, 3))


def test_exact_record_types_frozen_slots_and_no_output_alias() -> None:
    record = SegmentedReduceOracleInput(1, 1, (2.0,), (0, 1))
    evidence = segmented_reduce_binary64_oracle(record)
    assert not hasattr(record, "__dict__")
    assert not hasattr(evidence, "__dict__")
    assert evidence.segment_sums is not record.contributions
    with pytest.raises(FrozenInstanceError):
        record.value_count = 2  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        evidence.segment_sums = ()  # type: ignore[misc]

    class InputSubclass(SegmentedReduceOracleInput):
        pass

    with pytest.raises(TypeError, match="exact SegmentedReduceOracleInput"):
        segmented_reduce_binary64_oracle(InputSubclass(0, 0, (), (0,)))


@pytest.mark.parametrize("hostile", (object(), None, (0, 0, (), (0,))))
def test_strict_input_record_interface_rejects_other_objects_without_observation(hostile: object) -> None:
    with pytest.raises(TypeError, match="exact SegmentedReduceOracleInput"):
        segmented_reduce_binary64_oracle(hostile)


def test_throwing_object_is_rejected_without_attribute_or_equality_observation() -> None:
    class Throwing:
        def __getattribute__(self, _name: str) -> object:
            raise RuntimeError("boom")

        def __eq__(self, _other: object) -> bool:
            raise RuntimeError("boom")

    with pytest.raises(TypeError, match="exact SegmentedReduceOracleInput"):
        segmented_reduce_binary64_oracle(Throwing())
