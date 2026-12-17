"""Private real-FMM P2M/M2M extraction tracer for ADR-0017 Slice 4.

This module independently materializes scalar binary64 contribution streams and
CSR offsets, then invokes the private SegmentedReduce oracle one coefficient lane
at a time.  It is contract evidence only: not a production FMM migration, full
solve, backend execution, runtime path, or performance implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
import math
import struct

import numpy as np

from relativity_lpb import NBodyState
from relativity_lpb.fmm import FMMCell, FMMTree, build_fmm_tree

from .fmm_compact_v1 import FMMTreeIntegrity, seal_fmm_tree_integrity
from .segmented_reduce_oracle import (
    SegmentedReduceOracleEvidence,
    SegmentedReduceOracleInput,
    segmented_reduce_binary64_oracle,
)


DEFAULT_MAX_PARTICLES = 256
DEFAULT_MAX_CELLS = 4_096
DEFAULT_MAX_COEFFICIENTS = 20
DEFAULT_MAX_SCALAR_CONTRIBUTIONS = 4_000_000

MultiIndex = tuple[int, int, int]
CellKey = tuple[int, int]
SourceId = int | CellKey


class FMMSegmentedReduceContractError(RuntimeError):
    """The private FMM/SegmentedReduce extraction contract failed closed."""


@dataclass(frozen=True, slots=True)
class FMMScalarReductionLaneEvidence:
    """One independently reduced scalar coefficient stream."""

    coefficient_index: int
    coefficient: MultiIndex
    contribution_count: int
    segment_offsets: tuple[int, ...]
    contributions_le: bytes
    segment_sums_le: bytes


@dataclass(frozen=True, slots=True)
class FMMReductionStageEvidence:
    """Frozen CSR evidence for one P2M stage or one M2M parent level."""

    stage: str
    level: int
    output_keys: tuple[CellKey, ...]
    source_order: tuple[SourceId, ...]
    source_count: int
    segment_count: int
    scalar_contribution_count: int
    segment_offsets: tuple[int, ...]
    lanes: tuple[FMMScalarReductionLaneEvidence, ...]
    output_shape: tuple[int, int]
    output_le: bytes


@dataclass(frozen=True, slots=True)
class FMMSegmentedReduceTrace:
    """Frozen extraction evidence for real leaf P2M and child-parent M2M."""

    order: int
    coefficient_abi: tuple[MultiIndex, ...]
    particle_count: int
    cell_count: int
    p2m: FMMReductionStageEvidence
    m2m_levels: tuple[FMMReductionStageEvidence, ...]
    p2m_contribution_count: int
    m2m_contribution_count: int
    p2m_segment_count: int
    m2m_segment_count: int
    p2m_stage_output_le: bytes
    m2m_stage_output_le: bytes
    production_fmm_migration: bool
    full_solve: bool
    backend_execution: bool
    performance_claim: None



def _positive_bound(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact positive int")
    if value <= 0:
        raise ValueError(f"{name} must be an exact positive int")
    return value



def _canonical_indices(order: object) -> tuple[MultiIndex, ...]:
    if type(order) is not int or order not in (1, 2, 3):
        raise ValueError("order must be an exact int in {1, 2, 3}")
    return tuple(
        (a, b, degree - a - b)
        for degree in range(order + 1)
        for a in range(degree + 1)
        for b in range(degree - a + 1)
    )



def _validate_abi(value: object, expected: tuple[MultiIndex, ...]) -> tuple[MultiIndex, ...]:
    if type(value) is not tuple:
        raise TypeError("coefficient_abi must be the exact canonical tuple")
    for coefficient in value:
        if (
            type(coefficient) is not tuple
            or len(coefficient) != 3
            or any(type(component) is not int or component < 0 for component in coefficient)
        ):
            raise TypeError("coefficient_abi must contain exact nonnegative integer triples")
    if value != expected:
        raise FMMSegmentedReduceContractError(
            "coefficient_abi must equal the canonical total-degree index order"
        )
    return value



def _validate_integrity(tree: object, integrity: object) -> FMMTree:
    if type(tree) is not FMMTree:
        raise TypeError("tree must be an exact immutable FMMTree")
    if type(integrity) is not FMMTreeIntegrity:
        raise TypeError("tree_integrity must be an exact immutable FMMTreeIntegrity")
    try:
        observed = seal_fmm_tree_integrity(tree)
    except Exception as exc:
        raise FMMSegmentedReduceContractError("FMMTree integrity validation failed") from exc
    if observed != integrity:
        raise FMMSegmentedReduceContractError("FMMTree integrity mismatch")
    return tree



def _validate_reconstruction(tree: FMMTree) -> None:
    """Reject self-consistent but noncanonical topology after integrity succeeds."""
    try:
        state = NBodyState(
            tree.positions,
            np.zeros_like(tree.positions),
            tree.masses,
            tree.fixed,
        )
        canonical = build_fmm_tree(
            state,
            bucket_capacity=tree.bucket_capacity,
            max_depth=tree.max_depth,
        )[0]
        if seal_fmm_tree_integrity(canonical) != seal_fmm_tree_integrity(tree):
            raise FMMSegmentedReduceContractError(
                "FMMTree disagrees with canonical reconstruction"
            )
        by_key = {cell.key: cell for cell in tree.cells}
        if len(by_key) != len(tree.cells):
            raise FMMSegmentedReduceContractError(
                "FMMTree disagrees with canonical reconstruction"
            )
        if any(by_key.get(leaf.key) is not leaf for leaf in tree.leaves):
            raise FMMSegmentedReduceContractError(
                "FMMTree leaves disagree with canonical reconstruction identities"
            )
    except FMMSegmentedReduceContractError:
        raise
    except Exception as exc:
        raise FMMSegmentedReduceContractError(
            "FMMTree canonical reconstruction failed"
        ) from exc



def _leq(left: MultiIndex, right: MultiIndex) -> bool:
    return all(a <= b for a, b in zip(left, right, strict=True))



def _subtract(left: MultiIndex, right: MultiIndex) -> MultiIndex:
    return tuple(a - b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]



def _multi_comb(top: MultiIndex, bottom: MultiIndex) -> int:
    result = 1
    for a, b in zip(top, bottom, strict=True):
        result *= comb(a, b)
    return result



def _power(vector: np.ndarray, alpha: MultiIndex) -> float:
    return float(
        vector[0] ** alpha[0]
        * vector[1] ** alpha[1]
        * vector[2] ** alpha[2]
    )



def _pack_f64(values: tuple[float, ...]) -> bytes:
    return b"".join(struct.pack("<d", value) for value in values)



def _unpack_f64(values: bytes) -> tuple[float, ...]:
    return tuple(item[0] for item in struct.iter_unpack("<d", values))



def _oracle(
    contributions: tuple[float, ...], offsets: tuple[int, ...], label: str
) -> SegmentedReduceOracleEvidence:
    try:
        evidence = segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(
                value_count=len(contributions),
                segment_count=len(offsets) - 1,
                contributions=contributions,
                segment_offsets=offsets,
            )
        )
    except Exception as exc:
        raise FMMSegmentedReduceContractError(
            f"{label} SegmentedReduce oracle rejected contribution evidence"
        ) from exc
    expected_count = len(offsets) - 1
    if (
        type(evidence) is not SegmentedReduceOracleEvidence
        or type(evidence.segment_sums) is not tuple
        or len(evidence.segment_sums) != expected_count
        or any(type(value) is not float for value in evidence.segment_sums)
        or type(evidence.segment_sums_le) is not bytes
        or len(evidence.segment_sums_le) != expected_count * 8
        or evidence.segment_sums_le != _pack_f64(evidence.segment_sums)
    ):
        raise FMMSegmentedReduceContractError(
            f"{label} oracle output count or shape is malformed"
        )
    return evidence



def _csr_offsets(groups: tuple[tuple[SourceId, ...], ...]) -> tuple[int, ...]:
    offsets = [0]
    for group in groups:
        offsets.append(offsets[-1] + len(group))
    return tuple(offsets)



def _stage_output(lane_sums: tuple[tuple[float, ...], ...], segment_count: int) -> bytes:
    if not lane_sums:
        return b""
    return _pack_f64(
        tuple(
            lane_sums[lane][segment]
            for segment in range(segment_count)
            for lane in range(len(lane_sums))
        )
    )



def _make_stage(
    *,
    stage: str,
    level: int,
    output_keys: tuple[CellKey, ...],
    groups: tuple[tuple[SourceId, ...], ...],
    indices: tuple[MultiIndex, ...],
    lane_contributions: tuple[tuple[float, ...], ...],
    lane_sums: tuple[tuple[float, ...], ...],
) -> FMMReductionStageEvidence:
    offsets = _csr_offsets(groups)
    source_order = tuple(source for group in groups for source in group)
    source_count = len(source_order)
    segment_count = len(groups)
    if len(output_keys) != segment_count:
        raise FMMSegmentedReduceContractError("stage output count or shape is malformed")
    if len(lane_contributions) != len(indices) or len(lane_sums) != len(indices):
        raise FMMSegmentedReduceContractError("stage coefficient lane count or shape is malformed")
    lanes = tuple(
        FMMScalarReductionLaneEvidence(
            coefficient_index=index,
            coefficient=coefficient,
            contribution_count=source_count,
            segment_offsets=offsets,
            contributions_le=_pack_f64(lane_contributions[index]),
            segment_sums_le=_pack_f64(lane_sums[index]),
        )
        for index, coefficient in enumerate(indices)
    )
    if any(
        len(contributions) != source_count or len(sums) != segment_count
        for contributions, sums in zip(lane_contributions, lane_sums, strict=True)
    ):
        raise FMMSegmentedReduceContractError("stage contribution/output count or shape is malformed")
    return FMMReductionStageEvidence(
        stage=stage,
        level=level,
        output_keys=output_keys,
        source_order=source_order,
        source_count=source_count,
        segment_count=segment_count,
        scalar_contribution_count=source_count * len(indices),
        segment_offsets=offsets,
        lanes=lanes,
        output_shape=(segment_count, len(indices)),
        output_le=_stage_output(lane_sums, segment_count),
    )



def _p2m_stage(
    tree: FMMTree, indices: tuple[MultiIndex, ...]
) -> tuple[FMMReductionStageEvidence, dict[CellKey, tuple[float, ...]]]:
    groups: tuple[tuple[SourceId, ...], ...] = tuple(leaf.particles for leaf in tree.leaves)
    offsets = _csr_offsets(groups)
    lane_contributions: list[tuple[float, ...]] = []
    lane_sums: list[tuple[float, ...]] = []
    try:
        with np.errstate(all="raise"):
            for alpha in indices:
                contributions = tuple(
                    float(
                        tree.masses[particle]
                        * _power(leaf.center - tree.positions[particle], alpha)
                    )
                    for leaf in tree.leaves
                    for particle in leaf.particles
                )
                if any(not math.isfinite(value) for value in contributions):
                    raise FMMSegmentedReduceContractError(
                        "P2M materialized a non-finite scalar contribution"
                    )
                evidence = _oracle(contributions, offsets, "P2M")
                lane_contributions.append(contributions)
                lane_sums.append(evidence.segment_sums)
    except FMMSegmentedReduceContractError:
        raise
    except (FloatingPointError, OverflowError, ValueError) as exc:
        raise FMMSegmentedReduceContractError(
            "P2M materialized a non-finite scalar contribution"
        ) from exc
    stage = _make_stage(
        stage="P2M",
        level=tree.depth,
        output_keys=tuple(leaf.key for leaf in tree.leaves),
        groups=groups,
        indices=indices,
        lane_contributions=tuple(lane_contributions),
        lane_sums=tuple(lane_sums),
    )
    moments = {
        leaf.key: tuple(lane_sums[lane][leaf_index] for lane in range(len(indices)))
        for leaf_index, leaf in enumerate(tree.leaves)
    }
    return stage, moments



def _translated_child_lane(
    child_moments: tuple[float, ...],
    translation: np.ndarray,
    alpha: MultiIndex,
    indices: tuple[MultiIndex, ...],
    location: dict[MultiIndex, int],
) -> float:
    try:
        with np.errstate(all="raise"):
            terms = tuple(
                float(
                    _multi_comb(alpha, beta)
                    * _power(translation, _subtract(alpha, beta))
                    * child_moments[location[beta]]
                )
                for beta in indices
                if _leq(beta, alpha)
            )
    except (FloatingPointError, OverflowError, ValueError) as exc:
        raise FMMSegmentedReduceContractError(
            "M2M materialized a non-finite scalar contribution"
        ) from exc
    if any(not math.isfinite(value) for value in terms):
        raise FMMSegmentedReduceContractError(
            "M2M materialized a non-finite scalar contribution"
        )
    return _oracle(terms, (0, len(terms)), "M2M translation").segment_sums[0]



def _m2m_stages(
    tree: FMMTree,
    indices: tuple[MultiIndex, ...],
    moments: dict[CellKey, tuple[float, ...]],
) -> tuple[FMMReductionStageEvidence, ...]:
    by_key = {cell.key: cell for cell in tree.cells}
    location = {alpha: index for index, alpha in enumerate(indices)}
    stages: list[FMMReductionStageEvidence] = []
    for level in range(tree.depth - 1, -1, -1):
        parents = tuple(cell for cell in tree.cells if cell.level == level)
        groups: tuple[tuple[SourceId, ...], ...] = tuple(parent.children for parent in parents)
        offsets = _csr_offsets(groups)
        lane_contributions: list[tuple[float, ...]] = []
        lane_sums: list[tuple[float, ...]] = []
        for alpha in indices:
            contributions_list: list[float] = []
            for parent in parents:
                for child_key in parent.children:
                    child = by_key.get(child_key)
                    if child is None or child.parent != parent.key or child_key not in moments:
                        raise FMMSegmentedReduceContractError(
                            "M2M parentage disagrees with canonical reconstruction"
                        )
                    translation = parent.center - child.center
                    contributions_list.append(
                        _translated_child_lane(
                            moments[child_key], translation, alpha, indices, location
                        )
                    )
            contributions = tuple(contributions_list)
            if any(not math.isfinite(value) for value in contributions):
                raise FMMSegmentedReduceContractError(
                    "M2M materialized a non-finite scalar contribution"
                )
            evidence = _oracle(contributions, offsets, f"M2M level {level}")
            lane_contributions.append(contributions)
            lane_sums.append(evidence.segment_sums)
        stage = _make_stage(
            stage="M2M",
            level=level,
            output_keys=tuple(parent.key for parent in parents),
            groups=groups,
            indices=indices,
            lane_contributions=tuple(lane_contributions),
            lane_sums=tuple(lane_sums),
        )
        for parent_index, parent in enumerate(parents):
            moments[parent.key] = tuple(
                lane_sums[lane][parent_index] for lane in range(len(indices))
            )
        stages.append(stage)
    return tuple(stages)



def _estimate_scalar_work(tree: FMMTree, indices: tuple[MultiIndex, ...]) -> int:
    coefficient_count = len(indices)
    edge_count = sum(len(cell.children) for cell in tree.cells if cell.level < tree.depth)
    translation_terms_per_edge = sum(
        sum(1 for beta in indices if _leq(beta, alpha)) for alpha in indices
    )
    return (
        len(tree.positions) * coefficient_count
        + edge_count * coefficient_count
        + edge_count * translation_terms_per_edge
    )



def trace_fmm_p2m_m2m_segmented_reduce(
    tree: object,
    *,
    tree_integrity: object,
    order: object,
    coefficient_abi: object,
    max_particles: int = DEFAULT_MAX_PARTICLES,
    max_cells: int = DEFAULT_MAX_CELLS,
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
    max_scalar_contributions: int = DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
) -> FMMSegmentedReduceTrace:
    """Extract independent scalar CSR evidence from an exact real ``FMMTree``.

    The separately supplied unkeyed integrity seal is checked before canonical
    reconstruction.  Candidate P2M/M2M values are never generated with the LPB
    aggregate helpers.  Consumers may compare the returned byte strings with a
    separately obtained trusted reference only after this call returns.
    """
    exact_tree = _validate_integrity(tree, tree_integrity)
    indices = _canonical_indices(order)
    abi = _validate_abi(coefficient_abi, indices)
    particle_bound = _positive_bound("max_particles", max_particles)
    cell_bound = _positive_bound("max_cells", max_cells)
    coefficient_bound = _positive_bound("max_coefficients", max_coefficients)
    contribution_bound = _positive_bound(
        "max_scalar_contributions", max_scalar_contributions
    )

    if len(exact_tree.positions) > particle_bound:
        raise FMMSegmentedReduceContractError("particle resource bound exceeded")
    if len(exact_tree.cells) > cell_bound:
        raise FMMSegmentedReduceContractError("cell resource bound exceeded")
    if len(indices) > coefficient_bound:
        raise FMMSegmentedReduceContractError("coefficient resource bound exceeded")
    estimated_work = _estimate_scalar_work(exact_tree, indices)
    if estimated_work > contribution_bound:
        raise FMMSegmentedReduceContractError(
            "scalar contribution resource bound exceeded"
        )

    _validate_reconstruction(exact_tree)
    p2m, moments = _p2m_stage(exact_tree, indices)
    m2m_levels = _m2m_stages(exact_tree, indices, moments)

    if exact_tree.depth == 0:
        m2m_stage_output_le = p2m.output_le
    else:
        m2m_stage_output_le = _pack_f64(
            tuple(
                coefficient
                for cell in exact_tree.cells
                if cell.level < exact_tree.depth
                for coefficient in moments[cell.key]
            )
        )
    m2m_contribution_count = sum(
        stage.scalar_contribution_count for stage in m2m_levels
    )
    m2m_segment_count = sum(stage.segment_count for stage in m2m_levels)
    return FMMSegmentedReduceTrace(
        order=order,
        coefficient_abi=abi,
        particle_count=len(exact_tree.positions),
        cell_count=len(exact_tree.cells),
        p2m=p2m,
        m2m_levels=m2m_levels,
        p2m_contribution_count=p2m.scalar_contribution_count,
        m2m_contribution_count=m2m_contribution_count,
        p2m_segment_count=p2m.segment_count,
        m2m_segment_count=m2m_segment_count,
        p2m_stage_output_le=p2m.output_le,
        m2m_stage_output_le=m2m_stage_output_le,
        production_fmm_migration=False,
        full_solve=False,
        backend_execution=False,
        performance_claim=None,
    )


__all__ = (
    "DEFAULT_MAX_CELLS",
    "DEFAULT_MAX_COEFFICIENTS",
    "DEFAULT_MAX_PARTICLES",
    "DEFAULT_MAX_SCALAR_CONTRIBUTIONS",
    "FMMReductionStageEvidence",
    "FMMScalarReductionLaneEvidence",
    "FMMSegmentedReduceContractError",
    "FMMSegmentedReduceTrace",
    "trace_fmm_p2m_m2m_segmented_reduce",
)
