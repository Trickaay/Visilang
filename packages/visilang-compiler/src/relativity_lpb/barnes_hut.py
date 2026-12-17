"""Deterministic bounded CPU Barnes--Hut reference for LPB-1."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np

from .core import NBodyState, SolverParams


@dataclass(frozen=True, slots=True)
class BarnesHutNode:
    """One node of a cube octree; particles are identified by input index."""

    center: np.ndarray
    half_size: float
    total_mass: float
    center_of_mass: np.ndarray
    particle_indices: tuple[int, ...]
    member_indices: tuple[int, ...]
    children: tuple["BarnesHutNode | None", ...]
    depth: int

    @property
    def is_leaf(self) -> bool:
        return not any(child is not None for child in self.children)


@dataclass(frozen=True, slots=True)
class BarnesHutBuildTelemetry:
    particle_count: int
    node_count: int
    leaf_count: int
    maximum_depth: int
    bucket_capacity: int
    max_depth: int
    build_seconds: float


@dataclass(frozen=True, slots=True)
class BarnesHutSolveTelemetry:
    particle_count: int
    visited_nodes: int
    accepted_aggregates: int
    direct_interactions: int
    theta: float
    solve_seconds: float


@dataclass(frozen=True, slots=True)
class BarnesHutTree:
    root: BarnesHutNode
    positions: np.ndarray
    masses: np.ndarray
    bucket_capacity: int
    max_depth: int


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _immutable_array(values: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    return np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(contiguous.shape)


def octant_index(position: np.ndarray, center: np.ndarray) -> int:
    """Return the stable x/y/z-bit child index used by the octree ABI."""
    offset = np.asarray(position) >= np.asarray(center)
    return int(offset[0]) | (int(offset[1]) << 1) | (int(offset[2]) << 2)


def build_barnes_hut_tree(
    state: NBodyState,
    *,
    bucket_capacity: int = 8,
    max_depth: int = 32,
) -> tuple[BarnesHutTree, BarnesHutBuildTelemetry]:
    """Build a bounded octree and return build-only telemetry."""
    capacity = _positive_integer(bucket_capacity, "bucket_capacity")
    depth_limit = _positive_integer(max_depth, "max_depth")
    started = perf_counter()
    positions = _immutable_array(state.positions)
    masses = _immutable_array(state.masses)
    lower = np.min(positions, axis=0)
    upper = np.max(positions, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        extent = upper - lower
    if not np.isfinite(extent).all():
        raise ValueError("tree geometry is not representable in float64")
    center = lower + 0.5 * extent
    half_size = 0.5 * float(np.max(extent))

    def make_node(indices: tuple[int, ...], node_center: np.ndarray, half: float, depth: int) -> BarnesHutNode:
        node_masses = masses[list(indices)]
        with np.errstate(over="ignore", invalid="ignore"):
            total_mass = float(np.sum(node_masses))
        if not np.isfinite(total_mass):
            raise ValueError("tree mass aggregate is not representable in float64")
        if total_mass > 0.0:
            with np.errstate(over="ignore", invalid="ignore"):
                weighted_positions = positions[list(indices)] * (
                    node_masses / total_mass
                )[:, None]
                com = np.sum(weighted_positions, axis=0)
            if not np.isfinite(com).all():
                raise ValueError("tree center of mass is not representable in float64")
        else:
            com = np.array(node_center, copy=True)

        child_nodes: list[BarnesHutNode | None] = [None] * 8
        leaf = len(indices) <= capacity or depth >= depth_limit or half == 0.0
        if not leaf:
            groups: list[list[int]] = [[] for _ in range(8)]
            for index in indices:
                child_index = octant_index(positions[index], node_center)
                groups[child_index].append(index)
            child_half = half * 0.5
            for child_index, group in enumerate(groups):
                if group:
                    signs = np.array(
                        [1.0 if child_index & (1 << axis) else -1.0 for axis in range(3)]
                    )
                    child_center = node_center + signs * child_half
                    if not np.isfinite(child_center).all():
                        raise ValueError("tree geometry is not representable in float64")
                    child_nodes[child_index] = make_node(
                        tuple(group), child_center, child_half, depth + 1
                    )
        return BarnesHutNode(
            center=_immutable_array(node_center),
            half_size=half,
            total_mass=total_mass,
            center_of_mass=_immutable_array(com),
            particle_indices=indices if leaf else (),
            member_indices=indices,
            children=tuple(child_nodes),
            depth=depth,
        )

    root = make_node(tuple(range(len(masses))), center, half_size, 0)
    stack = [root]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(child for child in node.children if child is not None)
    elapsed = perf_counter() - started
    tree = BarnesHutTree(root, positions, masses, capacity, depth_limit)
    telemetry = BarnesHutBuildTelemetry(
        particle_count=len(masses),
        node_count=len(nodes),
        leaf_count=sum(node.is_leaf for node in nodes),
        maximum_depth=max(node.depth for node in nodes),
        bucket_capacity=capacity,
        max_depth=depth_limit,
        build_seconds=elapsed,
    )
    return tree, telemetry


def barnes_hut_accelerations(
    tree: BarnesHutTree,
    params: SolverParams,
    *,
    theta: float,
) -> tuple[np.ndarray, BarnesHutSolveTelemetry]:
    """Evaluate Plummer accelerations from an already-built tree."""
    opening_angle = float(theta)
    if not np.isfinite(opening_angle) or opening_angle < 0.0:
        raise ValueError("theta must be finite and nonnegative")

    started = perf_counter()
    accelerations = np.zeros_like(tree.positions)
    visited_nodes = 0
    accepted_aggregates = 0
    direct_interactions = 0
    epsilon_squared = params.softening**2

    for target_index, target_position in enumerate(tree.positions):
        stack = [tree.root]
        while stack:
            node = stack.pop()
            visited_nodes += 1
            displacement = node.center_of_mass - target_position
            with np.errstate(over="ignore", invalid="ignore"):
                distance_squared = float(np.dot(displacement, displacement))
            contains_target = target_index in node.member_indices
            can_aggregate = (
                not node.is_leaf
                and not contains_target
                and node.total_mass > 0.0
                and distance_squared > 0.0
                and (2.0 * node.half_size) / np.sqrt(distance_squared) < opening_angle
            )
            if can_aggregate:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    inverse_distance_cubed = (distance_squared + epsilon_squared) ** -1.5
                    contribution = (
                        params.G
                        * node.total_mass
                        * displacement
                        * inverse_distance_cubed
                    )
                if not np.isfinite(contribution).all():
                    raise ValueError("Barnes-Hut acceleration is not representable in float64")
                accelerations[target_index] += contribution
                accepted_aggregates += 1
                continue

            if node.is_leaf:
                for source_index in node.particle_indices:
                    if source_index == target_index:
                        continue
                    source_mass = tree.masses[source_index]
                    if source_mass == 0.0:
                        continue
                    direct_interactions += 1
                    pair_displacement = tree.positions[source_index] - target_position
                    with np.errstate(over="ignore", invalid="ignore"):
                        pair_distance_squared = float(
                            np.dot(pair_displacement, pair_displacement)
                        )
                    if pair_distance_squared == 0.0 and params.softening == 0.0:
                        raise ValueError("unsoftened coincident particles are singular")
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        inverse_distance_cubed = (
                            pair_distance_squared + epsilon_squared
                        ) ** -1.5
                        contribution = (
                            params.G
                            * source_mass
                            * pair_displacement
                            * inverse_distance_cubed
                        )
                    if not np.isfinite(contribution).all():
                        raise ValueError(
                            "Barnes-Hut acceleration is not representable in float64"
                        )
                    accelerations[target_index] += contribution
            else:
                for child in reversed(node.children):
                    if child is not None:
                        stack.append(child)

    accelerations.flags.writeable = False
    telemetry = BarnesHutSolveTelemetry(
        particle_count=len(tree.masses),
        visited_nodes=visited_nodes,
        accepted_aggregates=accepted_aggregates,
        direct_interactions=direct_interactions,
        theta=opening_angle,
        solve_seconds=perf_counter() - started,
    )
    return accelerations, telemetry
