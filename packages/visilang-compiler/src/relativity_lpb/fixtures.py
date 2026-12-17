"""Deterministic particle distributions for LPB-1."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .core import NBodyState


@dataclass(frozen=True, slots=True)
class Fixture:
    name: str
    seed: int
    state: NBodyState


def make_fixture(kind: str, particle_count: int, seed: int) -> Fixture:
    """Construct a deterministic named LPB particle distribution."""
    supported = {"uniform", "clustered", "disk", "collision", "concentrated"}
    if kind not in supported:
        raise ValueError(f"unknown fixture kind: {kind}")
    if (
        isinstance(particle_count, bool)
        or not isinstance(particle_count, Integral)
        or particle_count <= 0
    ):
        raise ValueError("particle_count must be a positive integer")

    count = int(particle_count)
    rng = np.random.default_rng(seed)
    velocities = np.zeros((count, 3), dtype=np.float64)

    if kind == "uniform":
        positions = rng.uniform(-1.0, 1.0, size=(count, 3))
    elif kind == "clustered":
        centers = np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
        )
        positions = centers[np.arange(count) % len(centers)] + rng.normal(
            0.0, 0.12, size=(count, 3)
        )
    elif kind == "disk":
        radius = np.sqrt(rng.uniform(0.0, 1.0, size=count))
        angle = rng.uniform(0.0, 2.0 * np.pi, size=count)
        positions = np.column_stack(
            (radius * np.cos(angle), radius * np.sin(angle), rng.normal(0.0, 0.02, count))
        )
        velocities[:, 0] = -np.sin(angle) * np.sqrt(radius)
        velocities[:, 1] = np.cos(angle) * np.sqrt(radius)
    elif kind == "collision":
        left_count = count // 2
        positions = rng.normal(0.0, 0.15, size=(count, 3))
        positions[:left_count, 0] -= 1.0
        positions[left_count:, 0] += 1.0
        velocities[:left_count, 0] = 0.25
        velocities[left_count:, 0] = -0.25
    else:
        positions = rng.normal(0.0, 1.0e-3, size=(count, 3))

    masses = rng.lognormal(mean=0.0, sigma=0.25, size=count)
    state = NBodyState(positions, velocities, masses)
    return Fixture(name=kind, seed=int(seed), state=state)
