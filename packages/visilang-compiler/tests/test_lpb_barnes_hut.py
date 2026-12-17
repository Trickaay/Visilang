import dataclasses
import warnings

import numpy as np
import pytest

from relativity_lpb import (
    BarnesHutBuildTelemetry,
    BarnesHutSolveTelemetry,
    NBodyState,
    SolverParams,
    acceleration_error,
    barnes_hut_accelerations,
    build_barnes_hut_tree,
    exact_accelerations,
    make_fixture,
    octant_index,
)


def _state(positions, masses, *, fixed=None):
    count = len(masses)
    return NBodyState(positions, np.zeros((count, 3)), masses, fixed=fixed)


def test_single_and_two_body_tree_mass_com_and_leaf_identity():
    single = _state([[2.0, -1.0, 4.0]], [3.0])
    single_tree, _ = build_barnes_hut_tree(single, bucket_capacity=1, max_depth=8)
    assert single_tree.root.total_mass == 3.0
    np.testing.assert_array_equal(single_tree.root.center_of_mass, single.positions[0])
    assert single_tree.root.particle_indices == (0,)

    pair = _state([[-1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], [2.0, 2.0])
    pair_tree, _ = build_barnes_hut_tree(pair, bucket_capacity=2, max_depth=8)
    assert pair_tree.root.total_mass == 4.0
    np.testing.assert_array_equal(pair_tree.root.center_of_mass, [1.0, 0.0, 0.0])
    assert pair_tree.root.particle_indices == (0, 1)


def test_unequal_mass_com_and_subdivision_preserve_original_particles():
    state = _state(
        [[-2.0, -2.0, -2.0], [0.25, 0.5, 0.75], [2.0, 2.0, 2.0]],
        [1.0, 3.0, 6.0],
    )
    original_positions = state.positions.copy()
    original_masses = state.masses.copy()

    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=8)

    assert tree.root.total_mass == 10.0
    np.testing.assert_allclose(
        tree.root.center_of_mass,
        np.average(original_positions, axis=0, weights=original_masses),
    )
    leaves = [
        node
        for node in _walk(tree.root)
        if node.is_leaf
    ]
    identities = sorted(index for leaf in leaves for index in leaf.particle_indices)
    assert identities == [0, 1, 2]
    np.testing.assert_array_equal(tree.positions, original_positions)
    np.testing.assert_array_equal(tree.masses, original_masses)
    assert not tree.positions.flags.writeable
    assert not tree.masses.flags.writeable
    np.testing.assert_array_equal(state.positions, original_positions)


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(child for child in node.children if child is not None)


def test_octant_abi_and_bounded_pathological_concentration():
    center = np.zeros(3)
    for expected in range(8):
        position = np.array(
            [1.0 if expected & (1 << axis) else -1.0 for axis in range(3)]
        )
        assert octant_index(position, center) == expected

    duplicates = _state(np.zeros((17, 3)), np.ones(17))
    duplicate_tree, duplicate_telemetry = build_barnes_hut_tree(
        duplicates, bucket_capacity=2, max_depth=5
    )
    assert duplicate_telemetry.maximum_depth <= 5
    assert duplicate_tree.root.particle_indices == tuple(range(17))

    positions = np.zeros((17, 3))
    positions[:, 0] = np.linspace(0.9, 1.0, 17)
    concentrated = _state(positions, np.ones(17))
    tree, telemetry = build_barnes_hut_tree(
        concentrated, bucket_capacity=1, max_depth=3
    )
    assert telemetry.maximum_depth == 3
    assert sorted(index for leaf in _walk(tree.root) if leaf.is_leaf for index in leaf.particle_indices) == list(range(17))


@pytest.mark.parametrize("particle_count", [1, 2, 7])
def test_theta_zero_matches_exact_for_small_and_odd_counts(particle_count):
    rng = np.random.default_rng(41 + particle_count)
    state = _state(
        rng.normal(size=(particle_count, 3)),
        rng.lognormal(size=particle_count),
        fixed=np.arange(particle_count) % 2 == 0,
    )
    params = SolverParams(G=1.75, softening=0.13)
    tree, _ = build_barnes_hut_tree(state, bucket_capacity=2, max_depth=12)

    actual, _ = barnes_hut_accelerations(tree, params, theta=0.0)

    np.testing.assert_allclose(
        actual,
        exact_accelerations(state, params),
        rtol=1.0e-14,
        atol=1.0e-14,
    )


@pytest.mark.parametrize("separation", [1.0e-4, 0.2, 20.0])
def test_plummer_unequal_mass_acceleration_across_epsilon_scales(separation):
    state = _state([[0.0, 0.0, 0.0], [separation, 0.0, 0.0]], [2.0, 5.0])
    params = SolverParams(G=3.0, softening=0.2)
    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=8)

    actual, telemetry = barnes_hut_accelerations(tree, params, theta=10.0)

    denominator = (separation**2 + params.softening**2) ** 1.5
    np.testing.assert_allclose(
        actual,
        [[params.G * 5.0 * separation / denominator, 0.0, 0.0],
         [-params.G * 2.0 * separation / denominator, 0.0, 0.0]],
        rtol=1.0e-14,
    )
    assert telemetry.accepted_aggregates == 0


def test_duplicate_positions_are_softened_or_delegate_singularity_to_contract():
    state = _state([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [2.0, 3.0])
    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=4)

    softened, _ = barnes_hut_accelerations(
        tree, SolverParams(softening=0.1), theta=1.0
    )
    np.testing.assert_array_equal(softened, np.zeros((2, 3)))

    with pytest.raises(ValueError, match="unsoftened coincident"):
        barnes_hut_accelerations(tree, SolverParams(softening=0.0), theta=1.0)


@pytest.mark.parametrize(
    "kind", ["uniform", "clustered", "disk", "collision", "concentrated"]
)
def test_nonzero_theta_reports_finite_error_on_all_named_fixtures(kind):
    fixture = make_fixture(kind, particle_count=33, seed=712)
    params = SolverParams(G=0.8, softening=0.03)
    tree, _ = build_barnes_hut_tree(
        fixture.state, bucket_capacity=2, max_depth=20
    )

    candidate, telemetry = barnes_hut_accelerations(tree, params, theta=0.7)
    error = acceleration_error(exact_accelerations(fixture.state, params), candidate)

    assert np.isfinite(candidate).all()
    assert np.isfinite(error.rms_relative)
    assert np.isfinite(error.max_relative)
    assert telemetry.accepted_aggregates > 0


def test_translation_scaling_and_zero_mass_tracers_preserve_semantics():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.25, -0.5], [-2.0, 0.5, 1.0], [0.5, 2.0, 0.0]]
    )
    masses = np.array([9.0, 0.0, 0.0, 0.0])
    state = _state(positions, masses, fixed=[True, False, False, False])
    translated = _state(
        positions + np.array([17.0, -23.0, 5.0]), masses, fixed=state.fixed
    )
    params = SolverParams(G=1.2, softening=0.05)

    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=12)
    shifted_tree, _ = build_barnes_hut_tree(
        translated, bucket_capacity=1, max_depth=12
    )
    scale = 7.0
    scaled_state = _state(positions * scale, masses, fixed=state.fixed)
    scaled_tree, _ = build_barnes_hut_tree(
        scaled_state, bucket_capacity=1, max_depth=12
    )
    actual, _ = barnes_hut_accelerations(tree, params, theta=0.6)
    shifted, _ = barnes_hut_accelerations(shifted_tree, params, theta=0.6)
    scaled, _ = barnes_hut_accelerations(
        scaled_tree,
        SolverParams(G=params.G, softening=params.softening * scale),
        theta=0.6,
    )

    np.testing.assert_allclose(actual, exact_accelerations(state, params), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(shifted, actual, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(scaled, actual / scale**2, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(actual[0], np.zeros(3))
    assert np.linalg.norm(actual[1:], axis=1).min() > 0.0


def test_build_and_solve_telemetry_have_deterministic_separate_schemas():
    state = _state([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]], [1.0, 2.0, 3.0])
    tree, build = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=6)
    _, solve = barnes_hut_accelerations(tree, SolverParams(softening=0.1), theta=0.5)

    assert isinstance(build, BarnesHutBuildTelemetry)
    assert isinstance(solve, BarnesHutSolveTelemetry)
    assert [field.name for field in dataclasses.fields(build)] == [
        "particle_count", "node_count", "leaf_count", "maximum_depth",
        "bucket_capacity", "max_depth", "build_seconds",
    ]
    assert [field.name for field in dataclasses.fields(solve)] == [
        "particle_count", "visited_nodes", "accepted_aggregates",
        "direct_interactions", "theta", "solve_seconds",
    ]
    assert build.particle_count == solve.particle_count == 3
    assert build.build_seconds >= 0.0
    assert solve.solve_seconds >= 0.0
    assert not hasattr(build, "solve_seconds")
    assert not hasattr(solve, "build_seconds")


def test_large_theta_never_accepts_target_containing_nodes():
    state = _state(
        [[-1.0, -1.0, -1.0], [-0.9, -0.9, -0.9], [1.0, 1.0, 1.0]],
        [0.0, 1.0e12, 2.0],
    )
    params = SolverParams(G=0.5, softening=0.01)
    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=12)

    actual, _ = barnes_hut_accelerations(tree, params, theta=1.0e9)

    # The zero-mass target must feel the huge nearby source, not an aggregate
    # that includes itself; all three bodies occupy leaves after opening its path.
    np.testing.assert_allclose(actual, exact_accelerations(state, params), rtol=1e-14, atol=1e-8)
    assert np.linalg.norm(actual[0]) > 1.0e12


def test_public_tree_arrays_cannot_be_made_writeable():
    state = _state([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [1.0, 2.0])
    tree, _ = build_barnes_hut_tree(state, bucket_capacity=1, max_depth=4)

    arrays = [
        tree.positions,
        tree.masses,
        tree.root.center,
        tree.root.center_of_mass,
    ]
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flags.writeable = True


def test_unrepresentable_finite_tree_inputs_are_rejected_without_warnings():
    extreme_geometry = _state(
        [[-1.0e308, 0.0, 0.0], [1.0e308, 0.0, 0.0]],
        [1.0, 1.0],
    )
    extreme_mass = _state(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [1.0e308, 1.0e308],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="representable"):
            build_barnes_hut_tree(extreme_geometry, bucket_capacity=1, max_depth=4)
        with pytest.raises(ValueError, match="representable"):
            build_barnes_hut_tree(extreme_mass, bucket_capacity=1, max_depth=4)
