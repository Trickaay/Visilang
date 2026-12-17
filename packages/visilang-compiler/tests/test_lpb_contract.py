import numpy as np
import pytest

from relativity_lpb import (
    AccelerationError,
    Fixture,
    NBodyState,
    SolverParams,
    acceleration_error,
    exact_accelerations,
    make_fixture,
    velocity_verlet_step,
)


def test_state_copies_compatible_arrays_as_float64():
    positions = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    velocities = np.zeros((2, 3), dtype=np.float32)
    masses = np.array([2, 3], dtype=np.int32)

    state = NBodyState(positions, velocities, masses)
    positions[0, 0] = 99

    assert state.positions.dtype == np.float64
    assert state.velocities.dtype == np.float64
    assert state.masses.dtype == np.float64
    assert state.fixed.dtype == np.bool_
    assert state.positions[0, 0] == 1.0
    assert not state.fixed.any()


@pytest.mark.parametrize(
    "positions, velocities, masses, fixed",
    [
        (np.zeros((2, 2)), np.zeros((2, 3)), np.ones(2), None),
        (np.zeros((2, 3)), np.zeros((1, 3)), np.ones(2), None),
        (np.zeros((2, 3)), np.zeros((2, 3)), np.ones(1), None),
        (np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), np.zeros(1, dtype=bool)),
    ],
)
def test_state_rejects_incompatible_shapes(positions, velocities, masses, fixed):
    with pytest.raises(ValueError, match="shape"):
        NBodyState(positions, velocities, masses, fixed)


def test_state_rejects_nonfinite_values_and_negative_masses():
    with pytest.raises(ValueError, match="finite"):
        NBodyState([[np.nan, 0, 0]], [[0, 0, 0]], [1])
    with pytest.raises(ValueError, match="nonnegative"):
        NBodyState([[0, 0, 0]], [[0, 0, 0]], [-1])


def test_state_rejects_empty_or_scalar_particle_arrays():
    with pytest.raises(ValueError, match="particle"):
        NBodyState(np.empty((0, 3)), np.empty((0, 3)), np.empty(0))
    with pytest.raises(ValueError, match="shape"):
        NBodyState([[0, 0, 0]], [[0, 0, 0]], 1.0)


@pytest.mark.parametrize("fixed", [["false"], [1], [0.0], np.array([1], dtype=np.int8)])
def test_state_rejects_non_boolean_fixed_flags(fixed):
    with pytest.raises(ValueError, match="boolean"):
        NBodyState([[0, 0, 0]], [[0, 0, 0]], [1.0], fixed=fixed)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"G": 0.0},
        {"G": np.inf},
        {"softening": -0.1},
        {"softening": np.nan},
    ],
)
def test_solver_params_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SolverParams(**kwargs)


def test_exact_accelerations_match_analytic_two_body_solution():
    state = NBodyState(
        positions=[[-1, 0, 0], [1, 0, 0]],
        velocities=np.zeros((2, 3)),
        masses=[2, 3],
    )

    accelerations = exact_accelerations(state, SolverParams(G=2.0))

    np.testing.assert_allclose(accelerations, [[1.5, 0, 0], [-1.0, 0, 0]])
    np.testing.assert_allclose((state.masses[:, None] * accelerations).sum(axis=0), 0.0)


def test_exact_accelerations_are_translation_invariant_with_softening():
    state = NBodyState(
        positions=[[0, 0, 0], [1, 2, 3], [-2, 1, 0]],
        velocities=np.zeros((3, 3)),
        masses=[1, 2, 4],
    )
    translated = NBodyState(
        positions=state.positions + np.array([100.0, -50.0, 7.0]),
        velocities=state.velocities,
        masses=state.masses,
    )
    params = SolverParams(G=0.75, softening=0.2)

    np.testing.assert_allclose(
        exact_accelerations(state, params),
        exact_accelerations(translated, params),
        rtol=1e-14,
        atol=1e-14,
    )


def test_exact_accelerations_reject_unsoftened_coincident_particles():
    state = NBodyState(
        positions=[[0, 0, 0], [0, 0, 0]],
        velocities=np.zeros((2, 3)),
        masses=[1, 1],
    )
    with pytest.raises(ValueError, match="coincident"):
        exact_accelerations(state, SolverParams(softening=0.0))

    softened = exact_accelerations(state, SolverParams(softening=0.1))
    np.testing.assert_array_equal(softened, np.zeros((2, 3)))


def test_velocity_verlet_advances_free_particle_without_mutating_input():
    state = NBodyState([[0, 0, 0]], [[1, -2, 0.5]], [1])

    advanced = velocity_verlet_step(state, SolverParams(), dt=0.25)

    np.testing.assert_allclose(advanced.positions, [[0.25, -0.5, 0.125]])
    np.testing.assert_allclose(advanced.velocities, state.velocities)
    np.testing.assert_allclose(state.positions, [[0, 0, 0]])


def test_velocity_verlet_keeps_fixed_body_invariant_but_gravitating():
    state = NBodyState(
        positions=[[0, 0, 0], [2, 0, 0]],
        velocities=[[7, 0, 0], [0, 0, 0]],
        masses=[10, 1],
        fixed=[True, False],
    )

    advanced = velocity_verlet_step(state, SolverParams(G=1.0), dt=0.1)

    np.testing.assert_allclose(advanced.positions[0], state.positions[0])
    np.testing.assert_allclose(advanced.velocities[0], state.velocities[0])
    assert advanced.positions[1, 0] < state.positions[1, 0]
    assert advanced.velocities[1, 0] < 0.0


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_velocity_verlet_rejects_invalid_timestep(dt):
    state = NBodyState([[0, 0, 0]], [[0, 0, 0]], [1])
    with pytest.raises(ValueError, match="dt"):
        velocity_verlet_step(state, SolverParams(), dt=dt)


@pytest.mark.parametrize(
    "kind",
    ["uniform", "clustered", "disk", "collision", "concentrated"],
)
def test_named_fixtures_are_seeded_and_shape_stable(kind):
    first = make_fixture(kind, particle_count=12, seed=1234)
    second = make_fixture(kind, particle_count=12, seed=1234)

    assert isinstance(first, Fixture)
    assert first.name == kind
    assert first.seed == 1234
    assert first.state.positions.shape == (12, 3)
    np.testing.assert_array_equal(first.state.positions, second.state.positions)
    np.testing.assert_array_equal(first.state.velocities, second.state.velocities)
    np.testing.assert_array_equal(first.state.masses, second.state.masses)


def test_fixture_factory_rejects_unknown_kind_and_nonpositive_count():
    with pytest.raises(ValueError, match="kind"):
        make_fixture("unknown", particle_count=4, seed=1)
    for invalid_count in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="particle_count"):
            make_fixture("uniform", particle_count=invalid_count, seed=1)



def test_acceleration_error_is_zero_for_identical_zero_vectors():
    values = np.zeros((3, 3))

    error = acceleration_error(values, values)

    assert isinstance(error, AccelerationError)
    assert error.rms_relative == 0.0
    assert error.max_relative == 0.0


def test_acceleration_error_uses_roadmap_global_rms_and_additive_max_floor():
    reference = np.array([[1.0, 0, 0], [100.0, 0, 0]])
    candidate = np.array([[2.0, 0, 0], [100.0, 0, 0]])

    error = acceleration_error(reference, candidate, scale_floor=1.0e-12)

    assert error.rms_relative == pytest.approx(1.0 / np.sqrt(10001.0))
    assert error.max_relative == pytest.approx(1.0 / (1.0 + 1.0e-12))


def test_acceleration_error_max_uses_reference_norm_plus_floor():
    reference = np.array([[1.0e-12, 0, 0]])
    candidate = np.array([[2.0e-12, 0, 0]])

    error = acceleration_error(reference, candidate, scale_floor=1.0e-12)

    assert error.rms_relative == pytest.approx(1.0)
    assert error.max_relative == pytest.approx(0.5)


def test_acceleration_error_rejects_unrepresentable_finite_ratio():
    reference = np.zeros((1, 3))
    candidate = np.array([[1.0e308, 0.0, 0.0]])

    with pytest.raises(ValueError, match="representable"):
        acceleration_error(reference, candidate, scale_floor=1.0e-12)


def test_acceleration_error_preserves_representable_ratio_when_global_norms_overflow():
    reference = np.full((4, 3), [1.0e308, 0.0, 0.0])

    zero_candidate = np.zeros((4, 3))
    zero_error = acceleration_error(reference, zero_candidate, scale_floor=1.0e-12)
    assert zero_error.rms_relative == pytest.approx(1.0)
    assert zero_error.max_relative == pytest.approx(1.0)

    half_candidate = reference * 0.5
    half_error = acceleration_error(reference, half_candidate, scale_floor=1.0e-12)
    assert half_error.rms_relative == pytest.approx(0.5)
    assert half_error.max_relative == pytest.approx(0.5)


@pytest.mark.parametrize(
    "reference, candidate, floor",
    [
        (np.zeros((2, 2)), np.zeros((2, 2)), 1.0e-12),
        (np.zeros((2, 3)), np.zeros((3, 3)), 1.0e-12),
        (np.full((2, 3), np.nan), np.zeros((2, 3)), 1.0e-12),
        (np.zeros((2, 3)), np.zeros((2, 3)), 0.0),
    ],
)
def test_acceleration_error_rejects_invalid_inputs(reference, candidate, floor):
    with pytest.raises(ValueError):
        acceleration_error(reference, candidate, scale_floor=floor)
