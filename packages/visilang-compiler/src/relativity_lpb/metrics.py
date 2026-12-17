"""Correctness metrics for LPB-1 solver comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class AccelerationError:
    rms_relative: float
    max_relative: float


_LOG_FLOAT64_MAX = float(np.log(np.finfo(np.float64).max))
_LOG_FLOAT64_MIN = float(np.log(np.nextafter(np.float64(0.0), np.float64(1.0))))


def _log_l2_norm(values: np.ndarray) -> float:
    absolute = np.abs(np.asarray(values, dtype=np.float64)).reshape(-1)
    scale = float(np.max(absolute))
    if scale == 0.0:
        return -np.inf
    scaled = absolute / scale
    return float(np.log(scale) + 0.5 * np.log(np.sum(scaled * scaled)))


def _exp_log_ratio(log_numerator: float, log_denominator: float) -> float:
    if log_numerator == -np.inf:
        return 0.0
    log_ratio = log_numerator - log_denominator
    if log_ratio > _LOG_FLOAT64_MAX:
        raise ValueError("relative acceleration error is not representable in float64")
    if log_ratio < _LOG_FLOAT64_MIN:
        return 0.0
    return float(np.exp(log_ratio))


def acceleration_error(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    scale_floor: float = 1.0e-12,
) -> AccelerationError:
    """Return roadmap global-RMS and maximum relative acceleration error."""
    reference_array = np.asarray(reference, dtype=np.float64)
    candidate_array = np.asarray(candidate, dtype=np.float64)
    floor = float(scale_floor)
    if (
        reference_array.ndim != 2
        or reference_array.shape[1:] != (3,)
        or reference_array.shape[0] == 0
        or candidate_array.shape != reference_array.shape
    ):
        raise ValueError("accelerations must have matching nonempty shape (N, 3)")
    if not np.isfinite(reference_array).all() or not np.isfinite(candidate_array).all():
        raise ValueError("accelerations must contain finite values")
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("scale_floor must be finite and positive")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = candidate_array - reference_array
    if not np.isfinite(difference).all():
        raise ValueError("acceleration difference is not representable in float64")

    log_difference = _log_l2_norm(difference)
    log_reference = _log_l2_norm(reference_array)
    log_floor = float(np.log(floor))
    rms = _exp_log_ratio(log_difference, max(log_reference, log_floor))

    relative = np.empty(reference_array.shape[0], dtype=np.float64)
    for index, (difference_row, reference_row) in enumerate(
        zip(difference, reference_array, strict=True)
    ):
        log_difference_row = _log_l2_norm(difference_row)
        log_reference_row = _log_l2_norm(reference_row)
        log_denominator = float(np.logaddexp(log_reference_row, log_floor))
        relative[index] = _exp_log_ratio(log_difference_row, log_denominator)

    return AccelerationError(
        rms_relative=rms,
        max_relative=float(np.max(relative)),
    )
