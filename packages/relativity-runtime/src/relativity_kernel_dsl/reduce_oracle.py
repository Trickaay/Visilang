"""Deterministic binary32 CPU oracle for logical Reduce-v1 semantics."""
from __future__ import annotations

import math
import struct


UNORDERED_ADD_REPRODUCIBLE = False

_WIDTHS = {"f32": 1, "vec2": 2, "vec3": 3, "vec4": 4}
_OPERATORS = {"min", "max", "add"}
_CANONICAL_NAN_BITS = 0x7FC00000


def _from_bits(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def _f32(value: int | float) -> float:
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("value cannot be represented as binary32") from exc
    try:
        return struct.unpack(">f", struct.pack(">f", number))[0]
    except OverflowError:
        return math.copysign(math.inf, number)


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise TypeError("reduction values must be numeric scalars, excluding bool")
    return _f32(value)


def _validated_rows(type_name: str, values: object) -> tuple[tuple[float, ...], ...]:
    if type(values) not in (list, tuple):
        raise TypeError("values must be a list or tuple")

    width = _WIDTHS[type_name]
    rows: list[tuple[float, ...]] = []
    for value in values:
        if width == 1:
            if type(value) in (list, tuple):
                raise TypeError("f32 contributions must be scalar")
            rows.append((_number(value),))
            continue
        if type(value) not in (list, tuple):
            raise TypeError(f"{type_name} contributions must be lane sequences")
        if len(value) != width:
            raise ValueError(f"{type_name} contributions require exactly {width} lanes")
        rows.append(tuple(_number(lane) for lane in value))
    return tuple(rows)


def _combine(operator: str, accumulator: float, contribution: float) -> float:
    if math.isnan(contribution):
        return accumulator
    if operator == "add":
        result = _f32(accumulator + contribution)
        return _from_bits(_CANONICAL_NAN_BITS) if math.isnan(result) else result

    both_zero = accumulator == 0.0 and contribution == 0.0
    contribution_negative = math.copysign(1.0, contribution) < 0.0
    accumulator_negative = math.copysign(1.0, accumulator) < 0.0
    if operator == "min":
        if contribution < accumulator or (both_zero and contribution_negative and not accumulator_negative):
            return contribution
        return accumulator
    if contribution > accumulator or (both_zero and not contribution_negative and accumulator_negative):
        return contribution
    return accumulator


def reduce_unordered_oracle(
    operator: str, type_name: str, values: object, count: int
) -> float | tuple[float, ...]:
    """Reduce the first ``count`` contributions in deterministic source order.

    This is an oracle for the logical lane semantics, not a promise that an
    unordered GPU add reduction will reproduce this source-order result.
    """

    if type(operator) is not str:
        raise TypeError("operator must be an exact string")
    if operator not in _OPERATORS:
        raise ValueError("unsupported reduction operator")
    if type(type_name) is not str:
        raise TypeError("type_name must be an exact string")
    if type_name not in _WIDTHS:
        raise ValueError("unsupported reduction type")
    if type(count) is not int:
        raise TypeError("count must be an exact int")
    if count < 0:
        raise ValueError("count must be non-negative")

    rows = _validated_rows(type_name, values)
    if count > len(rows):
        raise ValueError("count exceeds input length")

    identity = {"min": math.inf, "max": -math.inf, "add": 0.0}[operator]
    result = [identity] * _WIDTHS[type_name]
    for row in rows[:count]:
        for lane, contribution in enumerate(row):
            result[lane] = _combine(operator, result[lane], contribution)

    if type_name == "f32":
        return result[0]
    return tuple(result)
