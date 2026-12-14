"""Core state and parameter contracts for LPB-1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class NBodyState:
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray
    fixed: np.ndarray

    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        fixed: np.ndarray | None = None,
    ) -> None:
        positions_array = np.array(positions, dtype=np.float64, copy=True)
        velocities_array = np.array(velocities, dtype=np.float64, copy=True)
        masses_array = np.array(masses, dtype=np.float64, copy=True)
        if masses_array.ndim != 1:
            raise ValueError("masses must have shape (N,)")
        particle_count = masses_array.shape[0]
        if particle_count == 0:
            raise ValueError("state must contain at least one particle")
        if fixed is None:
            fixed_array = np.zeros(particle_count, dtype=np.bool_)
        else:
            fixed_input = np.asarray(fixed)
            if fixed_input.dtype != np.dtype(np.bool_):
                raise ValueError("fixed flags must be boolean values")
            fixed_array = np.array(fixed_input, dtype=np.bool_, copy=True)
        if positions_array.shape != (particle_count, 3):
            raise ValueError("positions must have shape (N, 3)")
        if velocities_array.shape != (particle_count, 3):
            raise ValueError("velocities must have shape (N, 3)")
        if masses_array.shape != (particle_count,):
            raise ValueError("masses must have shape (N,)")
        if fixed_array.shape != (particle_count,):
            raise ValueError("fixed must have shape (N,)")
        if not all(
            np.isfinite(array).all()
            for array in (positions_array, velocities_array, masses_array)
        ):
            raise ValueError("state arrays must contain finite values")
        if np.any(masses_array < 0.0):
            raise ValueError("masses must be nonnegative")
        object.__setattr__(self, "positions", positions_array)
        object.__setattr__(self, "velocities", velocities_array)
        object.__setattr__(self, "masses", masses_array)
        object.__setattr__(self, "fixed", fixed_array)


@dataclass(frozen=True, slots=True)
class SolverParams:
    G: float = 1.0
    softening: float = 0.0

    def __post_init__(self) -> None:
        gravitational_constant = float(self.G)
        softening = float(self.softening)
        if not np.isfinite(gravitational_constant) or gravitational_constant <= 0.0:
            raise ValueError("G must be finite and positive")
        if not np.isfinite(softening) or softening < 0.0:
            raise ValueError("softening must be finite and nonnegative")
        object.__setattr__(self, "G", gravitational_constant)
        object.__setattr__(self, "softening", softening)


def exact_accelerations(state: NBodyState, params: SolverParams) -> np.ndarray:
    """Return deterministic float64 Plummer-softened accelerations."""
    displacements = state.positions[np.newaxis, :, :] - state.positions[:, np.newaxis, :]
    distance_squared = np.einsum("ijk,ijk->ij", displacements, displacements)
    np.fill_diagonal(distance_squared, np.inf)
    zero_distance = distance_squared == 0.0
    if params.softening == 0.0:
        positive_source = state.masses[np.newaxis, :] > 0.0
        if np.any(zero_distance & positive_source):
            raise ValueError("unsoftened coincident particles are singular")
        distance_squared[zero_distance] = np.inf
    inverse_distance_cubed = (distance_squared + params.softening**2) ** -1.5
    weighted = displacements * state.masses[np.newaxis, :, np.newaxis]
    return params.G * np.sum(weighted * inverse_distance_cubed[:, :, np.newaxis], axis=1)


def velocity_verlet_step(
    state: NBodyState,
    params: SolverParams,
    dt: float,
) -> NBodyState:
    """Advance one immutable velocity-Verlet step."""
    timestep = float(dt)
    if not np.isfinite(timestep) or timestep <= 0.0:
        raise ValueError("dt must be finite and positive")

    movable = ~state.fixed
    acceleration_before = exact_accelerations(state, params)
    positions = state.positions.copy()
    positions[movable] += (
        state.velocities[movable] * timestep
        + 0.5 * acceleration_before[movable] * timestep**2
    )
    provisional = NBodyState(positions, state.velocities, state.masses, state.fixed)
    acceleration_after = exact_accelerations(provisional, params)
    velocities = state.velocities.copy()
    velocities[movable] += (
        0.5
        * (acceleration_before[movable] + acceleration_after[movable])
        * timestep
    )
    return NBodyState(positions, velocities, state.masses, state.fixed)
