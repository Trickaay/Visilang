from __future__ import annotations

import math
import struct

import pytest

from relativity_kernel_dsl.reduce_oracle import (
    UNORDERED_ADD_REPRODUCIBLE,
    reduce_unordered_oracle,
)


def _f32_bits(value: float) -> int:
    """Independent test-side observation of one IEEE-754 binary32 value."""

    return struct.unpack(">I", struct.pack(">f", value))[0]


def test_oracle_explicitly_disclaims_unordered_add_reproducibility():
    assert UNORDERED_ADD_REPRODUCIBLE is False


def test_count_is_an_exact_int_and_bounded_by_the_input():
    class IntSubclass(int):
        pass

    for count in (True, False, 1.0, IntSubclass(1), "1", None):
        with pytest.raises(TypeError):
            reduce_unordered_oracle("add", "f32", [1.0], count)

    with pytest.raises(ValueError, match="count"):
        reduce_unordered_oracle("add", "f32", [1.0], -1)
    with pytest.raises(ValueError, match="count"):
        reduce_unordered_oracle("add", "f32", [1.0], 2)


def test_operator_type_and_value_shapes_fail_closed():
    for operator in ("sum", "MIN", "", 1, None):
        with pytest.raises((TypeError, ValueError)):
            reduce_unordered_oracle(operator, "f32", [1.0], 1)
    for type_name in ("float", "vec1", "vec5", "", 1, None):
        with pytest.raises((TypeError, ValueError)):
            reduce_unordered_oracle("add", type_name, [1.0], 1)
    for values in (None, 1.0, "1.0", b"1234", (value for value in (1.0,))):
        with pytest.raises(TypeError):
            reduce_unordered_oracle("add", "f32", values, 0)

    invalid = (
        ("f32", [(1.0,)]),
        ("f32", [[1.0, 2.0]]),
        ("vec2", [1.0]),
        ("vec2", [(1.0,)]),
        ("vec2", [(1.0, 2.0, 3.0)]),
        ("vec3", [(1.0, 2.0)]),
        ("vec4", [(1.0, 2.0, 3.0)]),
        ("vec2", ["12"]),
    )
    for type_name, values in invalid:
        with pytest.raises((TypeError, ValueError)):
            reduce_unordered_oracle("add", type_name, values, 1)


@pytest.mark.parametrize("bad", [True, False, "1", None, object(), 1 + 2j])
def test_bool_and_non_numeric_scalar_or_lane_values_are_rejected(bad):
    with pytest.raises(TypeError):
        reduce_unordered_oracle("add", "f32", [bad], 1)
    with pytest.raises(TypeError):
        reduce_unordered_oracle("add", "vec2", [(1.0, bad)], 1)


def test_empty_range_returns_each_natural_binary32_identity():
    assert _f32_bits(reduce_unordered_oracle("min", "f32", [], 0)) == 0x7F800000
    assert _f32_bits(reduce_unordered_oracle("max", "f32", [], 0)) == 0xFF800000
    assert _f32_bits(reduce_unordered_oracle("add", "f32", [], 0)) == 0x00000000
    assert tuple(_f32_bits(x) for x in reduce_unordered_oracle("min", "vec3", [], 0)) == (
        0x7F800000,
        0x7F800000,
        0x7F800000,
    )
    assert tuple(_f32_bits(x) for x in reduce_unordered_oracle("max", "vec2", [], 0)) == (
        0xFF800000,
        0xFF800000,
    )
    assert tuple(_f32_bits(x) for x in reduce_unordered_oracle("add", "vec4", [], 0)) == (
        0x00000000,
        0x00000000,
        0x00000000,
        0x00000000,
    )


def test_finite_values_beyond_1e30_are_reduced_as_binary32():
    minimum = reduce_unordered_oracle("min", "f32", [2.0e30, 1.0e30], 2)
    maximum = reduce_unordered_oracle("max", "f32", [-3.0e30, -2.0e30], 2)
    assert math.isfinite(minimum) and _f32_bits(minimum) == 0x7149F2CA
    assert math.isfinite(maximum) and _f32_bits(maximum) == 0xF1C9F2CA


def test_infinities_are_valid_contributions():
    assert _f32_bits(reduce_unordered_oracle("min", "f32", [math.inf, -math.inf], 2)) == 0xFF800000
    assert _f32_bits(reduce_unordered_oracle("max", "f32", [-math.inf, math.inf], 2)) == 0x7F800000
    assert _f32_bits(reduce_unordered_oracle("add", "f32", [math.inf], 1)) == 0x7F800000


def test_input_nans_are_skipped_per_lane_and_all_nan_lanes_keep_identity():
    nan = float("nan")
    result = reduce_unordered_oracle(
        "min", "vec3", [(nan, 5.0, nan), (nan, 2.0, nan)], 2
    )
    assert tuple(_f32_bits(x) for x in result) == (0x7F800000, 0x40000000, 0x7F800000)

    assert _f32_bits(reduce_unordered_oracle("max", "f32", [nan, nan], 2)) == 0xFF800000
    assert _f32_bits(reduce_unordered_oracle("add", "f32", [nan, 2.0], 2)) == 0x40000000


def test_min_and_max_choose_the_required_signed_zero():
    for values in ([0.0, -0.0], [-0.0, 0.0]):
        assert _f32_bits(reduce_unordered_oracle("min", "f32", values, 2)) == 0x80000000
        assert _f32_bits(reduce_unordered_oracle("max", "f32", values, 2)) == 0x00000000


def test_add_exact_cases_and_rounding_after_every_source_order_contribution():
    exact = reduce_unordered_oracle("add", "f32", [1.25, 2.5, -0.75], 3)
    assert _f32_bits(exact) == 0x40400000

    # binary32: (2**24 + 1) rounds back to 2**24 before the final subtraction.
    rounded_each_step = reduce_unordered_oracle(
        "add", "f32", [16_777_216.0, 1.0, -16_777_216.0], 3
    )
    assert _f32_bits(rounded_each_step) == 0x00000000

    vector = reduce_unordered_oracle(
        "add", "vec2", [(1.25, 16_777_216.0), (2.5, 1.0), (-0.75, -16_777_216.0)], 3
    )
    assert tuple(_f32_bits(x) for x in vector) == (0x40400000, 0x00000000)


def test_add_opposite_infinities_canonicalizes_arithmetic_nan_bits():
    scalar = reduce_unordered_oracle("add", "f32", [math.inf, -math.inf], 2)
    vector = reduce_unordered_oracle(
        "add", "vec2", [(math.inf, -math.inf), (-math.inf, math.inf)], 2
    )
    assert _f32_bits(scalar) == 0x7FC00000
    assert tuple(_f32_bits(x) for x in vector) == (0x7FC00000, 0x7FC00000)


def test_source_order_oracle_is_deterministic_but_not_an_unordered_gpu_promise():
    multiset_a = [16_777_216.0, 1.0, -16_777_216.0]
    multiset_b = [16_777_216.0, -16_777_216.0, 1.0]
    first = reduce_unordered_oracle("add", "f32", multiset_a, 3)
    second = reduce_unordered_oracle("add", "f32", multiset_b, 3)

    assert sorted(multiset_a) == sorted(multiset_b)
    assert _f32_bits(first) == 0x00000000
    assert _f32_bits(second) == 0x3F800000
    assert _f32_bits(first) != _f32_bits(second)
    assert UNORDERED_ADD_REPRODUCIBLE is False
