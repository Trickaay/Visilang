"""Vertical scientific tests for LPB1-FMM-REFERENCE-001."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from relativity_lpb import NBodyState, SolverParams, acceleration_error, exact_accelerations, make_fixture
from relativity_lpb.fmm import (
    _stable_evidence_hash,
    build_fmm_tree, fmm_accelerations, kernel_jet, multi_indices,
    p2m_coefficients, translate_m2m, translate_m2l, translate_l2l,
    evaluate_l2p,
    validate_fmm_result,
)


def _state(positions, masses=None):
    p = np.asarray(positions, dtype=np.float64)
    n = len(p)
    return NBodyState(p, np.zeros_like(p), np.ones(n) if masses is None else masses)


def _hard_readonly(a: np.ndarray) -> None:
    assert not a.flags.writeable
    with pytest.raises(ValueError):
        a.flags.writeable = True


def test_build_selects_fixed_depth_and_stable_morton_permutation():
    state = _state([
        [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0],
        [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25],
    ])
    tree, telemetry = build_fmm_tree(state, bucket_capacity=1, max_depth=4)
    assert tree.depth == 2
    assert tree.root_center == (0.0, 0.0, 0.0)
    assert tree.root_half_width == 1.0
    assert tree.permutation == (0, 2, 3, 1)
    assert telemetry.selected_depth == 2
    assert telemetry.level_cell_counts == (1, 2, 4)
    assert tuple(cell.key for cell in tree.cells) == tuple(sorted(cell.key for cell in tree.cells))
    assert all(cell.particles == tuple(sorted(cell.particles, key=tree.permutation.index)) for cell in tree.leaves)
    _hard_readonly(tree.positions)
    _hard_readonly(tree.masses)
    for cell in tree.cells:
        _hard_readonly(cell.center)


def test_build_boundary_ties_nextafter_and_permutation_replay_are_stable():
    low = np.nextafter(0.0, -np.inf)
    high = np.nextafter(0.0, np.inf)
    positions = np.array([[-1, 0, 0], [1, 0, 0], [low, 0, 0], [0, 0, 0], [high, 0, 0]], dtype=np.float64)
    tree, _ = build_fmm_tree(_state(positions), bucket_capacity=1, max_depth=2)
    leaves = {i: c.coordinates for c in tree.leaves for i in c.particles}
    assert leaves[2][0] < leaves[3][0] == leaves[4][0]
    order = np.array([4, 1, 3, 0, 2])
    permuted, _ = build_fmm_tree(_state(positions[order]), bucket_capacity=1, max_depth=2)
    mapped = tuple(int(order[i]) for i in permuted.permutation)
    assert mapped == tree.permutation


def test_build_terminates_duplicates_at_max_depth_and_rejects_bad_or_unrepresentable_input():
    duplicated = _state(np.zeros((9, 3)))
    tree, telemetry = build_fmm_tree(duplicated, bucket_capacity=2, max_depth=3)
    assert tree.depth == telemetry.maximum_depth == 3
    assert len(tree.leaves) == 1 and tree.leaves[0].particles == tuple(range(9))
    assert telemetry.bucket_overflow_leaves == 1
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError):
            build_fmm_tree(duplicated, bucket_capacity=bad)
    with pytest.raises(ValueError, match="representable"):
        build_fmm_tree(_state([[-1e308, 0, 0], [1e308, 0, 0]]))


def test_ledger_partitions_every_ordered_pair_exactly_once_with_classical_lists():
    rng = np.random.default_rng(7)
    tree, _ = build_fmm_tree(_state(rng.uniform(-1, 1, (40, 3))), bucket_capacity=2, max_depth=4)
    result, telemetry = fmm_accelerations(tree, SolverParams(G=0.75, softening=0.1), order=2)
    pairs = [entry.particle_pair for entry in result.ledger]
    expected = {(i, j) for i in range(40) for j in range(40) if i != j}
    assert len(pairs) == len(set(pairs)) == len(expected)
    assert set(pairs) == expected
    assert {entry.owner for entry in result.ledger} == {"P2P", "M2L"}
    cells = {cell.key: cell for cell in tree.cells}
    for entry in result.ledger:
        i, j = entry.particle_pair
        assert i != j
        if entry.owner == "M2L":
            target, source = (cells[key] for key in entry.cell_pair)
            assert i in target.particles and j in source.particles
            assert i not in source.particles
            assert max(abs(a-b) for a, b in zip(target.coordinates, source.coordinates)) > 1
    assert telemetry.m2l_interactions > 0
    assert telemetry.p2p_interactions > 0


def test_cartesian_stage_formulas_and_all_six_stages_are_observable():
    state = _state([[-.9,-.8,-.7],[-.6,-.5,-.4],[.4,.5,.6],[.8,.9,.7]], [1.,2.,3.,4.])
    tree, _ = build_fmm_tree(state, bucket_capacity=1, max_depth=3)
    indices = multi_indices(2)
    leaf = tree.leaves[0]
    moments = p2m_coefficients(tree, leaf, 2)
    direct = np.array([sum(tree.masses[j] * np.prod((leaf.center-tree.positions[j]) ** a) for j in leaf.particles) for a in indices])
    np.testing.assert_allclose(moments, direct, rtol=0, atol=2e-15)

    child = tree.leaves[0]
    parent = {c.key:c for c in tree.cells}[child.parent]
    lifted = translate_m2m(moments, child.center, parent.center, 2)
    direct_parent = np.array([sum(tree.masses[j] * np.prod((parent.center-tree.positions[j]) ** a) for j in child.particles) for a in indices])
    np.testing.assert_allclose(lifted, direct_parent, atol=3e-15)

    jet = kernel_jet(np.array([2.,-1.,.5]), .35, 2)
    s = 2**2 + 1 + .5**2 + .35**2
    np.testing.assert_allclose(jet[(0,0,0)], s**-.5)
    np.testing.assert_allclose(jet[(1,0,0)], -2*s**-1.5)
    assert max(map(sum, jet)) == 4

    point_mass = np.zeros(len(indices)); point_mass[0] = 2
    local = translate_m2l(point_mass, np.array([2.,0,0]), np.zeros(3), .35, 2)
    m2l_jet = kernel_jet(np.array([2.,0,0]), .35, 2)
    for gamma, observed in zip(indices, local):
        np.testing.assert_allclose(observed, 2*(-1)**sum(gamma)*m2l_jet[gamma])
    parent_local = np.arange(1, len(indices)+1, dtype=float) / 7
    child_center = np.array([.25,-.25,.25])
    shifted = translate_l2l(parent_local, np.zeros(3), child_center, 2)
    point = np.array([.31,-.17,.2])
    lhs = sum(v*np.prod(point**a) for v,a in zip(parent_local,indices))
    rhs = sum(v*np.prod((point-child_center)**a) for v,a in zip(shifted,indices))
    np.testing.assert_allclose(rhs,lhs,atol=3e-15)
    evaluated = evaluate_l2p(shifted, child_center, point[None,:], 2, .75)
    h=1e-6
    def potential(q): return sum(v*np.prod((q-child_center)**a) for v,a in zip(shifted,indices))
    finite_difference=np.array([(potential(point+np.eye(3)[k]*h)-potential(point-np.eye(3)[k]*h))/(2*h) for k in range(3)])*.75
    np.testing.assert_allclose(evaluated[0],finite_difference,rtol=2e-9,atol=2e-9)

    result, telemetry = fmm_accelerations(tree, SolverParams(G=.75,softening=.35), order=2)
    np.testing.assert_allclose(result.acceleration, result.near + result.far)
    assert set(telemetry.stage_counts) == {"P2M","M2M","M2L","L2L","L2P","P2P"}
    assert all(telemetry.stage_counts[name] > 0 for name in telemetry.stage_counts)
    assert all(np.linalg.norm(result.stage_arrays[name]) > 0 for name in result.stage_arrays)


def test_exact_degeneracy_matches_oracle_and_singularity_mass_roles():
    state = NBodyState(np.array([[0.,0,0],[0.,0,0],[1.,0,0]]), np.zeros((3,3)), np.array([0.,2.,3.]), np.array([True,False,False]))
    params = SolverParams(G=.5, softening=.2)
    tree, _ = build_fmm_tree(state, bucket_capacity=1, max_depth=3)
    result, telemetry = fmm_accelerations(tree, params, order=3, exact=True)
    np.testing.assert_array_equal(result.acceleration, exact_accelerations(state, params))
    assert telemetry.mode == "exact_oracle" and telemetry.m2l_interactions == 0
    assert np.linalg.norm(result.acceleration[0]) > 0
    with pytest.raises(ValueError, match="singular"):
        fmm_accelerations(tree, SolverParams(G=1,softening=0), order=1, exact=True)


def test_all_five_fixture_order_points_record_canonical_metrics_and_worst_target():
    points = []
    params = SolverParams(G=1.0, softening=.05)
    for kind in ("uniform", "clustered", "disk", "collision", "concentrated"):
        for seed in (0, 1):
            state = make_fixture(kind, 64, seed).state
            tree, _ = build_fmm_tree(state, bucket_capacity=4, max_depth=4)
            reference = exact_accelerations(state, params)
            errors = []
            for order in (1, 2, 3):
                result, telemetry = fmm_accelerations(tree, params, order=order)
                metric = acceleration_error(reference, result.acceleration)
                relative = np.linalg.norm(result.acceleration-reference, axis=1) / (np.linalg.norm(reference, axis=1)+1e-12)
                point = (kind, seed, order, metric.rms_relative, metric.max_relative, int(np.argmax(relative)))
                points.append(point); errors.append(metric.rms_relative)
                assert telemetry.mode == "fmm" and validate_fmm_result(tree, result, telemetry)
            assert errors[2] < errors[1] < errors[0]
    assert len(points) == 5 * 2 * 3
    assert all(np.isfinite(point[3:5]).all() and 0 <= point[5] < 64 for point in points)


def test_translation_rotation_scaling_permutation_replay_and_hard_immutability():
    state = make_fixture("uniform", 32, 19).state
    params = SolverParams(G=.7, softening=.08)
    base_tree, _ = build_fmm_tree(state, bucket_capacity=2, max_depth=4)
    base, base_telemetry = fmm_accelerations(base_tree, params, order=3)
    replay, replay_telemetry = fmm_accelerations(base_tree, params, order=3)
    assert replay.stable_hash == base.stable_hash == replay_telemetry.stable_hash == base_telemetry.stable_hash
    np.testing.assert_array_equal(replay.acceleration, base.acceleration)

    rotation = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    cases = [
        (state.positions + np.array([8.,-4.,2.]), params.softening, np.eye(3), 1.),
        (state.positions @ rotation.T, params.softening, rotation, 1.),
        (state.positions * 2., params.softening * 2., np.eye(3), 2.),
    ]
    for positions, epsilon, matrix, scale in cases:
        transformed = NBodyState(positions, state.velocities @ matrix.T * scale, state.masses, state.fixed)
        tree, _ = build_fmm_tree(transformed, bucket_capacity=2, max_depth=4)
        observed, _ = fmm_accelerations(tree, SolverParams(G=params.G, softening=epsilon), order=3)
        np.testing.assert_allclose(observed.acceleration, (base.acceleration @ matrix.T)/scale**2, rtol=2e-11, atol=3e-12)

    permutation = np.random.default_rng(4).permutation(32)
    permuted_state = NBodyState(state.positions[permutation], state.velocities[permutation], state.masses[permutation], state.fixed[permutation])
    permuted_tree, _ = build_fmm_tree(permuted_state, bucket_capacity=2, max_depth=4)
    permuted, _ = fmm_accelerations(permuted_tree, params, order=3)
    restored = np.empty_like(permuted.acceleration); restored[permutation] = permuted.acceleration
    np.testing.assert_allclose(restored, base.acceleration, rtol=2e-13, atol=2e-13)
    for array in (base_tree.positions, base_tree.masses, base.acceleration, base.near, base.far, *base.stage_arrays.values(), *base.moments.values(), *base.locals.values()):
        _hard_readonly(array)


def test_root_cube_rejects_finite_extreme_translation_when_bounds_collapse():
    lower = 1.0e308
    upper = np.nextafter(lower, np.inf)
    state = _state([[lower, 0.0, 0.0], [upper, 0.0, 0.0]])
    with pytest.raises(ValueError, match="representable"):
        build_fmm_tree(state, bucket_capacity=1, max_depth=4)



def test_validator_binds_inputs_geometry_abi_counts_and_recomputed_science():
    state = make_fixture("uniform", 24, 91).state
    params = SolverParams(G=0.7, softening=0.08)
    tree, _ = build_fmm_tree(state, bucket_capacity=2, max_depth=4)
    result, telemetry = fmm_accelerations(tree, params, order=2)
    assert validate_fmm_result(tree, result, telemetry)

    assert not validate_fmm_result(tree, result, replace(
        telemetry,
        stage_counts=MappingProxyType({name: 999 for name in telemetry.stage_counts}),
    ))
    assert not validate_fmm_result(tree, replace(
        result,
        coefficient_abi=tuple(reversed(result.coefficient_abi)),
    ), telemetry)
    assert not validate_fmm_result(replace(
        tree,
        fixed=np.array(tree.fixed, copy=True),
    ), result, telemetry)
    shifted_root = tuple(value + 0.25 for value in tree.root_center)
    assert not validate_fmm_result(replace(tree, root_center=shifted_root), result, telemetry)

    def hard_zero(values):
        array = np.zeros_like(values)
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)

    zero_stages = MappingProxyType({name: hard_zero(values) for name, values in result.stage_arrays.items()})
    zero_moments = MappingProxyType({key: hard_zero(values) for key, values in result.moments.items()})
    zero_locals = MappingProxyType({key: hard_zero(values) for key, values in result.locals.items()})
    zero_acceleration = hard_zero(result.acceleration)
    zero_near = hard_zero(result.near)
    zero_far = hard_zero(result.far)
    forged_hash = _stable_evidence_hash(
        tree,
        result.order,
        False,
        params,
        result.interactions,
        result.ledger,
        zero_stages,
        zero_moments,
        zero_locals,
        zero_acceleration,
        zero_near,
        zero_far,
        telemetry.stage_counts,
    )
    forged = replace(
        result,
        acceleration=zero_acceleration,
        near=zero_near,
        far=zero_far,
        moments=zero_moments,
        locals=zero_locals,
        stage_arrays=zero_stages,
        stable_hash=forged_hash,
    )
    forged_telemetry = replace(telemetry, stable_hash=forged_hash)
    assert not validate_fmm_result(tree, forged, forged_telemetry)


def test_n256_bound_dynamic_range_rejection_and_corrupted_evidence_detection():
    state = make_fixture("uniform", 256, 3).state
    tree, _ = build_fmm_tree(state, bucket_capacity=8, max_depth=4)
    result, telemetry = fmm_accelerations(tree, SolverParams(softening=.1), order=1, exact=True)
    assert result.acceleration.shape == (256,3) and validate_fmm_result(tree,result,telemetry)

    old = np.seterr(all="raise")
    try:
        with pytest.raises(ValueError, match="representable"):
            kernel_jet(np.full(3, 1e308), .1, 3)
        massive = _state([[0,0,0],[0,0,0]], [1e308,1e308])
        massive_tree, _ = build_fmm_tree(massive, bucket_capacity=2, max_depth=1)
        with pytest.raises(ValueError, match="representable"):
            fmm_accelerations(massive_tree, SolverParams(softening=1), order=3)
    finally:
        np.seterr(**old)

    changed_acceleration = np.array(result.acceleration, copy=True); changed_acceleration[0,0] += 1
    corrupted = replace(result, acceleration=np.frombuffer(changed_acceleration.tobytes(),dtype=np.float64).reshape(changed_acceleration.shape))
    assert not validate_fmm_result(tree, corrupted, telemetry)
    changed_stages = dict(result.stage_arrays); changed_stages["P2P"] = np.zeros_like(changed_stages["P2P"])
    assert not validate_fmm_result(tree, replace(result,stage_arrays=MappingProxyType(changed_stages)),telemetry)
    changed_moments = dict(result.moments)
    first_key = next(iter(changed_moments))
    altered = np.array(changed_moments[first_key], copy=True); altered[0] += 1
    changed_moments[first_key] = np.frombuffer(altered.tobytes(),dtype=np.float64)
    assert not validate_fmm_result(tree, replace(result,moments=MappingProxyType(changed_moments)),telemetry)
    bad_leaf = replace(tree.leaves[0], particles=())
    bad_cells = tuple(bad_leaf if cell.key == bad_leaf.key else cell for cell in tree.cells)
    bad_tree = replace(tree, cells=bad_cells, leaves=(bad_leaf, *tree.leaves[1:]))
    assert not validate_fmm_result(bad_tree,result,telemetry)
