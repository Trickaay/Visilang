"""Slice 7 strict-TDD contract for the private real-FMM Compact tracer."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

import relativity_kernel_dsl.fmm_compact_v1 as fmm_compact

from relativity_kernel_dsl.fmm_compact_v1 import (
    DEFAULT_MAX_CANDIDATES,
    FMMCompactTrace,
    FMMLeafOccupancy,
    FMMTracerError,
    RecordingFMMCompactAdapter,
    trace_fmm_leaf_occupancy,
)
from relativity_lpb import NBodyState, make_fixture
from relativity_lpb.fmm import FMMTree, build_fmm_tree


def _state(positions: object) -> NBodyState:
    points = np.asarray(positions, dtype=np.float64)
    return NBodyState(points, np.zeros_like(points), np.ones(len(points)))


def _tree(positions: object, *, bucket_capacity: int = 1, max_depth: int = 4) -> FMMTree:
    return build_fmm_tree(
        _state(positions), bucket_capacity=bucket_capacity, max_depth=max_depth,
    )[0]


def _trace(
    tree: FMMTree, tmp_path, *, trusted_tree: FMMTree | None = None, **kwargs,
) -> FMMCompactTrace:
    original = tree if trusted_tree is None else trusted_tree
    return trace_fmm_leaf_occupancy(
        tree,
        tree_integrity=fmm_compact.seal_fmm_tree_integrity(original),
        workdir=tmp_path / "compact",
        **kwargs,
    )


def _hard_array(values: object, dtype: object = np.float64) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)


def _structural_tree() -> FMMTree:
    return _tree([
        [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0],
        [-0.35, -0.30, -0.25], [0.30, 0.35, 0.25],
        [-0.32, -0.28, -0.20], [0.28, 0.31, 0.22],
    ], bucket_capacity=1, max_depth=3)


def _forbid_compile_and_allocation(monkeypatch) -> None:
    import relativity_kernel_dsl.fmm_compact_v1 as module

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid tree reached compilation or allocation")

    monkeypatch.setattr(module, "compile_compact_v1", forbidden)
    monkeypatch.setattr(module, "_allocate_words", forbidden)


@pytest.mark.parametrize("field", ("masses", "fixed"))
def test_separately_sealed_original_rejects_hard_immutable_scientific_byte_substitution_prework(
    tmp_path, monkeypatch, field: str,
) -> None:
    tree = _structural_tree()
    integrity = fmm_compact.seal_fmm_tree_integrity(tree)
    replacement = np.array(getattr(tree, field), copy=True)
    if field == "masses":
        replacement[0] += 0.5
    else:
        replacement[0] = not replacement[0]
    bad = replace(tree, **{field: _hard_array(replacement, replacement.dtype)})
    _forbid_compile_and_allocation(monkeypatch)
    with pytest.raises(FMMTracerError, match="integrity"):
        trace_fmm_leaf_occupancy(
            bad, tree_integrity=integrity, workdir=tmp_path / "never",
        )


def test_missing_wrong_or_mutable_tree_integrity_record_fails_before_compact_work(
    tmp_path, monkeypatch,
) -> None:
    tree = _structural_tree()
    integrity = fmm_compact.seal_fmm_tree_integrity(tree)
    assert type(integrity) is fmm_compact.FMMTreeIntegrity
    assert not hasattr(integrity, "__dict__")
    assert integrity.provenance_authenticated is False
    assert integrity.cryptographically_authenticated is False
    assert integrity.positions_dtype == tree.positions.dtype.str
    assert integrity.positions_shape == tree.positions.shape
    assert integrity.masses_dtype == tree.masses.dtype.str
    assert integrity.masses_shape == tree.masses.shape
    assert integrity.fixed_dtype == tree.fixed.dtype.str
    assert integrity.fixed_shape == tree.fixed.shape
    for digest in (
        integrity.positions_sha256, integrity.masses_sha256,
        integrity.fixed_sha256, integrity.structural_sha256,
    ):
        assert len(digest) == 64 and digest == digest.lower()
    with pytest.raises(FrozenInstanceError):
        integrity.structural_sha256 = "0" * 64
    wrong = replace(integrity, masses_sha256="0" * 64)
    mutable = SimpleNamespace(**asdict(integrity))
    _forbid_compile_and_allocation(monkeypatch)
    for kwargs in (
        {}, {"tree_integrity": object()}, {"tree_integrity": wrong},
        {"tree_integrity": mutable},
    ):
        with pytest.raises((TypeError, FMMTracerError), match="tree_integrity|integrity"):
            trace_fmm_leaf_occupancy(tree, workdir=tmp_path / "never", **kwargs)


def test_real_tree_dense_compact_then_completed_gather_is_exact_frozen_and_ordered(tmp_path) -> None:
    tree = _tree([
        [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0],
        [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25],
        [0.27, 0.26, 0.28],
    ], bucket_capacity=1, max_depth=3)

    trace = _trace(tree, tmp_path)
    expected = tuple(FMMLeafOccupancy(cell.morton, len(cell.particles)) for cell in tree.leaves)
    assert type(trace) is FMMCompactTrace
    assert trace.level == tree.depth
    assert trace.candidate_count == 8 ** tree.depth
    assert trace.result_count == len(tree.leaves)
    assert trace.records == expected
    assert tuple(record.morton for record in trace.records) == tuple(cell.morton for cell in tree.leaves)
    assert all(record.occupancy > 0 for record in trace.records)
    assert sum(record.occupancy for record in trace.records) == len(tree.positions)
    assert trace.events == ("dispatch-start", "dispatch-complete", "read-count", "gather-complete")
    assert trace.performance_claim is None
    assert trace.production_fmm_migration is False
    assert not hasattr(trace, "__dict__") and not hasattr(trace.records[0], "__dict__")
    with pytest.raises(FrozenInstanceError):
        trace.result_count = 0
    with pytest.raises(FrozenInstanceError):
        trace.records[0].occupancy = 0


def test_deterministic_fixtures_and_randomized_small_real_fmm_trees(tmp_path) -> None:
    trees = [
        build_fmm_tree(make_fixture(kind, 24, seed).state, bucket_capacity=3, max_depth=3)[0]
        for kind, seed in (("uniform", 4), ("clustered", 8), ("disk", 12))
    ]
    rng = np.random.default_rng(20260827)
    trees.extend(
        _tree(rng.uniform(-1.0, 1.0, (count, 3)), bucket_capacity=capacity, max_depth=3)
        for count, capacity in ((1, 1), (2, 1), (7, 2), (19, 3), (31, 4))
    )

    for index, tree in enumerate(trees):
        first = _trace(tree, tmp_path / f"case-{index}-a")
        second = _trace(tree, tmp_path / f"case-{index}-b")
        expected_ids = tuple(cell.morton for cell in tree.leaves)
        expected_occupancy = tuple(len(cell.particles) for cell in tree.leaves)
        assert first == second
        assert tuple(record.morton for record in first.records) == expected_ids
        assert tuple(record.occupancy for record in first.records) == expected_occupancy
        assert first.result_count == len(tree.leaves)
        assert sum(record.occupancy for record in first.records) == len(tree.positions)


def test_wrong_or_mutable_tree_and_resource_explosion_fail_before_compile_or_allocation(
    tmp_path, monkeypatch,
) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1]], max_depth=2)
    with pytest.raises(TypeError, match="exact immutable FMMTree"):
        _trace(object(), tmp_path, trusted_tree=tree)
    mutable = replace(tree, positions=np.array(tree.positions, copy=True))
    assert mutable.positions.flags.writeable
    with pytest.raises(FMMTracerError, match="integrity"):
        _trace(mutable, tmp_path, trusted_tree=tree)

    import relativity_kernel_dsl.fmm_compact_v1 as module

    def forbidden(*args, **kwargs):
        raise AssertionError("resource explosion reached compilation or allocation")

    monkeypatch.setattr(module, "compile_compact_v1", forbidden)
    monkeypatch.setattr(module, "_allocate_words", forbidden)
    exploded = replace(tree, depth=10)
    with pytest.raises(FMMTracerError, match="candidate limit"):
        trace_fmm_leaf_occupancy(
            exploded, tree_integrity=fmm_compact.seal_fmm_tree_integrity(exploded),
            workdir=tmp_path / "never", max_candidates=64,
        )
    with pytest.raises((TypeError, ValueError), match="max_candidates"):
        trace_fmm_leaf_occupancy(
            tree, tree_integrity=fmm_compact.seal_fmm_tree_integrity(tree),
            workdir=tmp_path / "never", max_candidates=True,
        )
    assert DEFAULT_MAX_CANDIDATES >= 8 ** 3


@pytest.mark.parametrize("mutation", ("duplicate", "out-of-range", "unsorted", "empty"))
def test_duplicate_out_of_range_unsorted_or_empty_leaves_fail_closed(tmp_path, mutation: str) -> None:
    tree = _tree([
        [-1, -1, -1], [1, 1, 1], [-0.2, -0.2, -0.2], [0.2, 0.2, 0.2],
    ], max_depth=3)
    leaves = list(tree.leaves)
    if mutation == "duplicate":
        leaves.insert(1, leaves[0])
    elif mutation == "out-of-range":
        leaves[0] = replace(leaves[0], morton=8 ** tree.depth)
    elif mutation == "unsorted":
        leaves[0], leaves[-1] = leaves[-1], leaves[0]
    else:
        leaves[0] = replace(leaves[0], particles=())
    bad = replace(tree, leaves=tuple(leaves))
    with pytest.raises(FMMTracerError, match="integrity"):
        _trace(bad, tmp_path, trusted_tree=tree)


@pytest.mark.parametrize("mutation", ("duplicate-particle", "missing-particle"))
def test_leaf_particle_membership_must_partition_actual_particles_exactly_once(
    tmp_path, mutation: str,
) -> None:
    tree = _tree([
        [-1, -1, -1], [-1, -1, -1], [1, 1, 1],
        [-0.2, -0.2, -0.2], [0.2, 0.2, 0.2],
    ], max_depth=3)
    leaves = list(tree.leaves)
    if mutation == "duplicate-particle":
        donor = leaves[0].particles[0]
        leaves[-1] = replace(leaves[-1], particles=(*leaves[-1].particles, donor))
    else:
        source = next(index for index, leaf in enumerate(leaves) if len(leaf.particles) > 1)
        leaves[source] = replace(leaves[source], particles=leaves[source].particles[1:])
    with pytest.raises(FMMTracerError, match="integrity"):
        _trace(replace(tree, leaves=tuple(leaves)), tmp_path, trusted_tree=tree)


@pytest.mark.parametrize(
    "attack",
    ("empty-cells", "reversed-permutation", "zero-inverse", "swapped-leaf-memberships"),
)
def test_reviewer_accepted_cross_representation_attacks_fail_before_compact(
    tmp_path, monkeypatch, attack: str,
) -> None:
    tree = _structural_tree()
    if attack == "empty-cells":
        bad = replace(tree, cells=())
    elif attack == "reversed-permutation":
        bad = replace(tree, permutation=tuple(reversed(tree.permutation)))
    elif attack == "zero-inverse":
        bad = replace(tree, inverse_permutation=(0,) * len(tree.inverse_permutation))
    else:
        leaves = list(tree.leaves)
        leaves[0] = replace(leaves[0], particles=tree.leaves[-1].particles)
        leaves[-1] = replace(leaves[-1], particles=tree.leaves[0].particles)
        bad = replace(tree, leaves=tuple(leaves))
    _forbid_compile_and_allocation(monkeypatch)
    with pytest.raises(FMMTracerError, match="integrity"):
        _trace(bad, tmp_path, trusted_tree=tree)


@pytest.mark.parametrize(
    "attack",
    (
        "parent", "children", "coordinates", "center", "root-center", "root-width", "depth",
        "positions-dtype", "masses-shape", "fixed-dtype", "positions-bytes", "soft-readonly",
    ),
)
def test_topology_geometry_and_hard_array_perturbations_fail_before_compact(
    tmp_path, monkeypatch, attack: str,
) -> None:
    tree = _structural_tree()
    if attack in {"parent", "children", "coordinates", "center"}:
        cells = list(tree.cells)
        index = next(i for i, cell in enumerate(cells) if cell.level > 0)
        cell = cells[index]
        if attack == "parent":
            cells[index] = replace(cell, parent=None)
        elif attack == "children":
            root = cells[0]
            cells[0] = replace(root, children=())
        elif attack == "coordinates":
            cells[index] = replace(cell, coordinates=(99, *cell.coordinates[1:]))
        else:
            cells[index] = replace(cell, center=_hard_array(cell.center + 0.125))
        bad = replace(tree, cells=tuple(cells))
    elif attack == "root-center":
        bad = replace(tree, root_center=(tree.root_center[0] + 0.125, *tree.root_center[1:]))
    elif attack == "root-width":
        bad = replace(tree, root_half_width=tree.root_half_width + 0.125)
    elif attack == "depth":
        bad = replace(
            tree, depth=tree.depth + 1,
            leaves=tuple(replace(leaf, level=tree.depth + 1) for leaf in tree.leaves),
        )
    elif attack == "positions-dtype":
        bad = replace(tree, positions=_hard_array(tree.positions, np.float32))
    elif attack == "masses-shape":
        bad = replace(tree, masses=_hard_array(tree.masses.reshape((-1, 1))))
    elif attack == "fixed-dtype":
        bad = replace(tree, fixed=_hard_array(tree.fixed, np.uint8))
    elif attack == "positions-bytes":
        positions = np.array(tree.positions, copy=True)
        positions[0, 0] += 0.125
        bad = replace(tree, positions=_hard_array(positions))
    else:
        positions = np.array(tree.positions, copy=True)
        positions.flags.writeable = False
        assert positions.flags.owndata and not positions.flags.writeable
        bad = replace(tree, positions=positions)
    _forbid_compile_and_allocation(monkeypatch)
    with pytest.raises(FMMTracerError, match="integrity"):
        _trace(bad, tmp_path, trusted_tree=tree)


@pytest.mark.parametrize("attack", ("scientific-array-alias", "cell-center-alias"))
def test_hard_immutable_arrays_must_not_alias(tmp_path, monkeypatch, attack: str) -> None:
    tree = _tree(np.ones((4, 3)), bucket_capacity=8, max_depth=2)
    if attack == "scientific-array-alias":
        backing = np.ones(12, dtype=np.float64).tobytes()
        shared = np.frombuffer(backing, dtype=np.float64)
        positions = shared.reshape((4, 3))
        masses = shared[:4]
        assert np.shares_memory(positions, masses)
        bad = replace(tree, positions=positions, masses=masses)
    else:
        cells = list(tree.cells)
        cells[0] = replace(cells[0], center=tree.positions[0])
        assert np.shares_memory(cells[0].center, tree.positions)
        bad = replace(tree, cells=tuple(cells), leaves=(cells[0],))
    _forbid_compile_and_allocation(monkeypatch)
    with pytest.raises(FMMTracerError, match="integrity|alias"):
        _trace(bad, tmp_path, trusted_tree=tree)


class CountMismatchAdapter(RecordingFMMCompactAdapter):
    def read_u32(self, buffer) -> int:
        return super().read_u32(buffer) + 1


class MalformedGatherAdapter(RecordingFMMCompactAdapter):
    def gather_u32(self, buffer, count: int):
        super().gather_u32(buffer, count)
        return (True,) * count


def test_count_mismatch_and_malformed_compact_output_fail_closed(tmp_path) -> None:
    tree = _tree([[-1, -1, -1], [1, 1, 1], [0.1, 0.1, 0.1]], max_depth=3)
    with pytest.raises(FMMTracerError, match="count mismatch"):
        _trace(tree, tmp_path / "count", adapter=CountMismatchAdapter())
    with pytest.raises(FMMTracerError, match="malformed compact output"):
        _trace(tree, tmp_path / "output", adapter=MalformedGatherAdapter())


def test_gather_is_a_separate_completed_operation_and_cannot_precede_count_completion() -> None:
    adapter = RecordingFMMCompactAdapter()
    with pytest.raises(FMMTracerError, match="count completion"):
        adapter.gather_u32(object(), 1)
    assert adapter.events == ()
