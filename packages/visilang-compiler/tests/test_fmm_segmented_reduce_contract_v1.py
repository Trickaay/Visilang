"""Contract Slice 4: real FMM P2M/M2M SegmentedReduce extraction tracer."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import struct

import numpy as np
import pytest

import relativity_kernel_dsl.fmm_segmented_reduce_contract_v1 as tracer_module
from relativity_kernel_dsl.fmm_compact_v1 import seal_fmm_tree_integrity
from relativity_kernel_dsl.fmm_segmented_reduce_contract_v1 import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_COEFFICIENTS,
    DEFAULT_MAX_PARTICLES,
    DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
    FMMReductionStageEvidence,
    FMMScalarReductionLaneEvidence,
    FMMSegmentedReduceContractError,
    FMMSegmentedReduceTrace,
    trace_fmm_p2m_m2m_segmented_reduce,
)
from relativity_kernel_dsl.segmented_reduce_oracle import SegmentedReduceOracleEvidence
from relativity_lpb import NBodyState, SolverParams, make_fixture
import relativity_lpb.fmm as fmm
from relativity_lpb.fmm import FMMTree, build_fmm_tree, fmm_accelerations, multi_indices


def _tree(
    positions: object,
    masses: object | None = None,
    *,
    bucket_capacity: int = 1,
    max_depth: int = 3,
) -> FMMTree:
    points = np.asarray(positions, dtype=np.float64)
    count = len(points)
    mass_array = np.ones(count, dtype=np.float64) if masses is None else np.asarray(masses, dtype=np.float64)
    state = NBodyState(points, np.zeros_like(points), mass_array)
    return build_fmm_tree(state, bucket_capacity=bucket_capacity, max_depth=max_depth)[0]


def _trace(tree: FMMTree, order: int = 2, **kwargs: object) -> FMMSegmentedReduceTrace:
    return trace_fmm_p2m_m2m_segmented_reduce(
        tree,
        tree_integrity=seal_fmm_tree_integrity(tree),
        order=order,
        coefficient_abi=multi_indices(order),
        **kwargs,
    )


def _reference_stage_bytes(tree: FMMTree, order: int) -> tuple[bytes, bytes]:
    result, _ = fmm_accelerations(tree, SolverParams(softening=0.125), order=order)
    return (
        np.asarray(result.stage_arrays["P2M"], dtype="<f8").tobytes(order="C"),
        np.asarray(result.stage_arrays["M2M"], dtype="<f8").tobytes(order="C"),
    )


def _unpack(values: bytes) -> tuple[float, ...]:
    return tuple(item[0] for item in struct.iter_unpack("<d", values))


def _assert_stage_shape(stage: FMMReductionStageEvidence, coefficient_count: int) -> None:
    assert stage.segment_count == len(stage.output_keys)
    assert len(stage.segment_offsets) == stage.segment_count + 1
    assert stage.segment_offsets[0] == 0
    assert stage.segment_offsets[-1] == stage.source_count
    assert len(stage.source_order) == stage.source_count
    assert stage.scalar_contribution_count == stage.source_count * coefficient_count
    assert stage.output_shape == (stage.segment_count, coefficient_count)
    assert len(stage.output_le) == stage.segment_count * coefficient_count * 8
    assert len(stage.lanes) == coefficient_count
    for index, lane in enumerate(stage.lanes):
        assert type(lane) is FMMScalarReductionLaneEvidence
        assert lane.coefficient_index == index
        assert lane.contribution_count == stage.source_count
        assert lane.segment_offsets == stage.segment_offsets
        assert len(lane.contributions_le) == stage.source_count * 8
        assert len(lane.segment_sums_le) == stage.segment_count * 8


def test_real_leaf_p2m_and_levelwise_child_parent_m2m_streams_are_exact_and_frozen() -> None:
    tree = _tree(
        [[-1, -1, -1], [1, 1, 1], [-0.35, -0.3, -0.25], [0.3, 0.35, 0.25], [0.31, 0.32, 0.28]],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        bucket_capacity=1,
        max_depth=3,
    )
    trace = _trace(tree, 2)
    coefficient_count = len(multi_indices(2))

    assert type(trace) is FMMSegmentedReduceTrace
    assert trace.order == 2 and trace.coefficient_abi == multi_indices(2)
    assert trace.p2m.stage == "P2M" and trace.p2m.level == tree.depth
    assert trace.p2m.output_keys == tuple(leaf.key for leaf in tree.leaves)
    assert trace.p2m.source_order == tuple(particle for leaf in tree.leaves for particle in leaf.particles)
    assert trace.p2m.segment_offsets == tuple(
        np.cumsum((0, *(len(leaf.particles) for leaf in tree.leaves))).tolist()
    )
    _assert_stage_shape(trace.p2m, coefficient_count)

    expected_levels = tuple(range(tree.depth - 1, -1, -1))
    assert tuple(stage.level for stage in trace.m2m_levels) == expected_levels
    cells = {cell.key: cell for cell in tree.cells}
    for stage in trace.m2m_levels:
        parents = tuple(cell for cell in tree.cells if cell.level == stage.level)
        assert stage.stage == "M2M"
        assert stage.output_keys == tuple(parent.key for parent in parents)
        assert stage.source_order == tuple(child for parent in parents for child in parent.children)
        assert all(cells[child].parent == parent.key for parent in parents for child in parent.children)
        _assert_stage_shape(stage, coefficient_count)

    assert trace.p2m_contribution_count == trace.p2m.scalar_contribution_count
    assert trace.m2m_contribution_count == sum(stage.scalar_contribution_count for stage in trace.m2m_levels)
    assert trace.p2m_segment_count == len(tree.leaves)
    assert trace.m2m_segment_count == sum(stage.segment_count for stage in trace.m2m_levels)
    assert trace.production_fmm_migration is False
    assert trace.full_solve is False
    assert trace.backend_execution is False
    assert trace.performance_claim is None
    assert not hasattr(trace, "__dict__") and not hasattr(trace.p2m, "__dict__")
    with pytest.raises(FrozenInstanceError):
        trace.order = 3  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        trace.p2m.output_le = b""  # type: ignore[misc]


def test_independent_materialization_has_exact_reference_stage_byte_parity_deterministic_and_random() -> None:
    rng = np.random.default_rng(0x5E6D_4F4D)
    trees = [
        _tree([[-1, -1, -1], [1, 1, 1]], [2.0, 3.0], max_depth=2),
        _tree(np.zeros((4, 3)), [1.0, 2.0, 4.0, 8.0], bucket_capacity=8, max_depth=2),
        *(build_fmm_tree(make_fixture(kind, 18, seed).state, bucket_capacity=3, max_depth=3)[0]
          for kind, seed in (("uniform", 4), ("clustered", 8), ("disk", 12))),
        *(_tree(rng.uniform(-1.0, 1.0, (count, 3)), rng.uniform(0.0, 3.0, count),
                bucket_capacity=capacity, max_depth=3)
          for count, capacity in ((1, 1), (3, 1), (9, 2), (17, 3))),
    ]
    for tree in trees:
        for order in (1, 2, 3):
            trace = _trace(tree, order)
            reference_p2m, reference_m2m = _reference_stage_bytes(tree, order)
            assert trace.p2m_stage_output_le == reference_p2m
            assert trace.m2m_stage_output_le == reference_m2m
            assert trace.p2m.output_le == reference_p2m


def test_depth_zero_has_no_child_parent_segments_and_preserves_reference_empty_handling() -> None:
    tree = _tree([[0, 0, 0], [0, 0, 0]], [2.0, 3.0], bucket_capacity=8, max_depth=0)
    reference_p2m, reference_m2m = _reference_stage_bytes(tree, 3)
    trace = _trace(tree, 3)
    assert tree.depth == 0
    assert trace.m2m_levels == ()
    assert trace.m2m_contribution_count == 0
    assert trace.m2m_segment_count == 0
    assert trace.p2m_stage_output_le == reference_p2m
    assert trace.m2m_stage_output_le == reference_m2m == reference_p2m


def test_poisoned_production_aggregate_helpers_cannot_generate_candidate_results(monkeypatch) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1], [-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]],
                 [1.0, 2.0, 3.0, 4.0], max_depth=3)
    independently_materialized = _trace(tree, 2)
    expected = _reference_stage_bytes(tree, 2)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("production aggregate helper generated tracer candidate evidence")

    monkeypatch.setattr(fmm, "p2m_coefficients", forbidden)
    monkeypatch.setattr(fmm, "translate_m2m", forbidden)
    monkeypatch.setattr(fmm, "fmm_accelerations", forbidden)
    trace = _trace(tree, 2)
    assert (trace.p2m_stage_output_le, trace.m2m_stage_output_le) == expected
    assert trace == independently_materialized


def test_valid_particle_record_reorder_changes_source_stream_and_binary64_result() -> None:
    positions = np.zeros((3, 3), dtype=np.float64)
    first = _tree(positions, [1.0e16, 1.0, 1.0], bucket_capacity=8, max_depth=0)
    reordered = _tree(positions, [1.0, 1.0, 1.0e16], bucket_capacity=8, max_depth=0)
    first_trace = _trace(first, 1)
    reordered_trace = _trace(reordered, 1)
    first_mass_lane = first_trace.p2m.lanes[0]
    reordered_mass_lane = reordered_trace.p2m.lanes[0]
    assert first_mass_lane.contributions_le != reordered_mass_lane.contributions_le
    assert first_mass_lane.segment_sums_le != reordered_mass_lane.segment_sums_le
    assert _unpack(first_mass_lane.segment_sums_le) == (1.0e16,)
    assert _unpack(reordered_mass_lane.segment_sums_le) == (1.0000000000000002e16,)


def test_particle_and_child_source_order_are_sensitive_and_canonical_reorders_fail_closed() -> None:
    tree = _tree(
        [[-1, -1, -1], [1, 1, 1], [-0.2, -0.2, -0.2], [-0.21, -0.21, -0.21], [0.2, 0.2, 0.2]],
        [1.0e16, 1.0, 1.0, 2.0, 3.0], bucket_capacity=2, max_depth=3,
    )
    base = _trace(tree, 2)
    leaves = list(tree.leaves)
    leaf_index = next(index for index, leaf in enumerate(leaves) if len(leaf.particles) > 1)
    reordered_leaf = replace(leaves[leaf_index], particles=tuple(reversed(leaves[leaf_index].particles)))
    cells = tuple(reordered_leaf if cell.key == reordered_leaf.key else cell for cell in tree.cells)
    leaves[leaf_index] = reordered_leaf
    particle_reordered = replace(tree, cells=cells, leaves=tuple(leaves))
    with pytest.raises(FMMSegmentedReduceContractError, match="canonical reconstruction"):
        _trace(particle_reordered, 2)

    parent_index = next(index for index, cell in enumerate(tree.cells) if len(cell.children) > 1)
    parent = tree.cells[parent_index]
    reordered_parent = replace(parent, children=tuple(reversed(parent.children)))
    cells = tuple(reordered_parent if cell.key == reordered_parent.key else cell for cell in tree.cells)
    child_reordered = replace(tree, cells=cells)
    with pytest.raises(FMMSegmentedReduceContractError, match="canonical reconstruction"):
        _trace(child_reordered, 2)
    assert base.p2m.source_order == tuple(particle for leaf in tree.leaves for particle in leaf.particles)


def test_wrong_coefficient_abi_or_index_permutation_is_rejected_before_materialization(monkeypatch) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1]], max_depth=2)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("bad coefficient ABI reached oracle")

    monkeypatch.setattr(tracer_module, "segmented_reduce_binary64_oracle", forbidden)
    for abi in (tuple(reversed(multi_indices(2))), multi_indices(2)[:-1], list(multi_indices(2)), ((0, 0, 0),) * len(multi_indices(2))):
        with pytest.raises((TypeError, FMMSegmentedReduceContractError), match="coefficient_abi"):
            trace_fmm_p2m_m2m_segmented_reduce(
                tree, tree_integrity=seal_fmm_tree_integrity(tree), order=2, coefficient_abi=abi,
            )


@pytest.mark.parametrize("attack", ("parent", "children", "cells", "leaves", "mass", "position"))
def test_malformed_parentage_or_tree_mutation_fails_integrity_or_reconstruction(attack: str) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1], [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25]], max_depth=3)
    if attack in {"parent", "children"}:
        cells = list(tree.cells)
        index = next(i for i, cell in enumerate(cells) if cell.level > 0)
        if attack == "parent":
            cells[index] = replace(cells[index], parent=None)
        else:
            cells[0] = replace(cells[0], children=())
        bad = replace(tree, cells=tuple(cells))
    elif attack == "cells":
        bad = replace(tree, cells=tree.cells[:-1])
    elif attack == "leaves":
        bad = replace(tree, leaves=tuple(reversed(tree.leaves)))
    else:
        field = {"mass": "masses", "position": "positions"}[attack]
        values = np.array(getattr(tree, field), copy=True)
        values.flat[0] += 0.25
        hard = np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)
        bad = replace(tree, **{field: hard})
    with pytest.raises(FMMSegmentedReduceContractError, match="integrity"):
        trace_fmm_p2m_m2m_segmented_reduce(
            bad, tree_integrity=seal_fmm_tree_integrity(tree), order=2,
            coefficient_abi=multi_indices(2),
        )


def test_self_sealed_malformed_parentage_is_still_rejected_by_canonical_reconstruction() -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1], [-0.2, -0.2, -0.2]], max_depth=3)
    cells = list(tree.cells)
    index = next(i for i, cell in enumerate(cells) if cell.level > 0)
    cells[index] = replace(cells[index], parent=None)
    bad = replace(tree, cells=tuple(cells))
    with pytest.raises(FMMSegmentedReduceContractError, match="canonical reconstruction"):
        trace_fmm_p2m_m2m_segmented_reduce(
            bad, tree_integrity=seal_fmm_tree_integrity(bad), order=2,
            coefficient_abi=multi_indices(2),
        )


def test_nonfinite_materialized_p2m_contribution_fails_closed() -> None:
    tree = _tree([[-2, 0, 0], [2, 0, 0]], [1.7976931348623157e308, 1.0], max_depth=0, bucket_capacity=8)
    with pytest.raises(FMMSegmentedReduceContractError, match="non-finite.*contribution"):
        _trace(tree, 3)


@pytest.mark.parametrize(
    ("name", "override"),
    (
        ("max_particles", 1),
        ("max_cells", 1),
        ("max_coefficients", 3),
        ("max_scalar_contributions", 1),
    ),
)
def test_explicit_resource_bounds_fail_before_oracle(monkeypatch, name: str, override: int) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1], [-0.2, -0.2, -0.2]], max_depth=3)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("resource bound failure reached oracle")

    monkeypatch.setattr(tracer_module, "segmented_reduce_binary64_oracle", forbidden)
    with pytest.raises(FMMSegmentedReduceContractError, match="resource bound"):
        _trace(tree, 2, **{name: override})
    assert DEFAULT_MAX_PARTICLES >= 3
    assert DEFAULT_MAX_CELLS >= len(tree.cells)
    assert DEFAULT_MAX_COEFFICIENTS >= len(multi_indices(3))
    assert DEFAULT_MAX_SCALAR_CONTRIBUTIONS > 1


@pytest.mark.parametrize("name", ("max_particles", "max_cells", "max_coefficients", "max_scalar_contributions"))
@pytest.mark.parametrize("bad", (True, 0, -1, 1.5, None))
def test_resource_bounds_require_exact_positive_ints(name: str, bad: object) -> None:
    tree = _tree([[0, 0, 0]], max_depth=0)
    with pytest.raises((TypeError, ValueError), match=name):
        _trace(tree, 1, **{name: bad})


def test_malformed_oracle_output_count_or_shape_is_rejected(monkeypatch) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1]], max_depth=2)

    def malformed(inputs: object) -> SegmentedReduceOracleEvidence:
        return SegmentedReduceOracleEvidence((), b"")

    monkeypatch.setattr(tracer_module, "segmented_reduce_binary64_oracle", malformed)
    with pytest.raises(FMMSegmentedReduceContractError, match="oracle output count|shape"):
        _trace(tree, 2)


def test_exact_input_integrity_and_record_types_are_mandatory() -> None:
    tree = _tree([[0, 0, 0]], max_depth=0)
    with pytest.raises(TypeError, match="exact immutable FMMTree"):
        trace_fmm_p2m_m2m_segmented_reduce(
            object(), tree_integrity=seal_fmm_tree_integrity(tree), order=1,
            coefficient_abi=multi_indices(1),
        )
    with pytest.raises(TypeError, match="tree_integrity"):
        trace_fmm_p2m_m2m_segmented_reduce(
            tree, tree_integrity=object(), order=1, coefficient_abi=multi_indices(1),
        )
    with pytest.raises((TypeError, ValueError), match="order"):
        trace_fmm_p2m_m2m_segmented_reduce(
            tree, tree_integrity=seal_fmm_tree_integrity(tree), order=True,
            coefficient_abi=multi_indices(1),
        )
