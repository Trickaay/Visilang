"""Deterministic float64 fixed-depth sparse-uniform CPU FMM reference.

This module is a correctness reference, not a performance implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import comb
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, TypeAlias

import numpy as np

from .core import NBodyState, SolverParams

CellKey: TypeAlias = tuple[int, int]
MultiIndex: TypeAlias = tuple[int, int, int]


def _hard_array(values: object, dtype: np.dtype = np.dtype(np.float64)) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=contiguous.dtype).reshape(contiguous.shape)


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _positive_integer(value: int, name: str) -> int:
    result = _nonnegative_integer(value, name)
    if result == 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _morton(coordinates: tuple[int, int, int], depth: int) -> int:
    result = 0
    x, y, z = coordinates
    for bit in range(depth):
        result |= ((x >> bit) & 1) << (3 * bit)
        result |= ((y >> bit) & 1) << (3 * bit + 1)
        result |= ((z >> bit) & 1) << (3 * bit + 2)
    return result


def _coordinates(position: np.ndarray, root_center: np.ndarray, width: float, depth: int) -> tuple[int, int, int]:
    if depth == 0 or width == 0.0:
        return (0, 0, 0)
    coordinate = [0, 0, 0]
    centers = np.array(root_center, copy=True)
    half = 0.5 * width
    for _ in range(depth):
        quarter = 0.5 * half
        for axis in range(3):
            coordinate[axis] <<= 1
            if position[axis] >= centers[axis]:
                coordinate[axis] |= 1
                centers[axis] += quarter
            else:
                centers[axis] -= quarter
        half = quarter
    if not np.isfinite(centers).all():
        raise ValueError("tree geometry is not representable in float64")
    return tuple(coordinate)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class FMMCell:
    level: int
    morton: int
    coordinates: tuple[int, int, int]
    center: np.ndarray
    half_width: float
    particles: tuple[int, ...]
    parent: CellKey | None
    children: tuple[CellKey, ...]

    @property
    def key(self) -> CellKey:
        return (self.level, self.morton)


@dataclass(frozen=True, slots=True)
class FMMTree:
    positions: np.ndarray
    masses: np.ndarray
    fixed: np.ndarray
    root_center: tuple[float, float, float]
    root_half_width: float
    depth: int
    bucket_capacity: int
    max_depth: int
    permutation: tuple[int, ...]
    inverse_permutation: tuple[int, ...]
    cells: tuple[FMMCell, ...]
    leaves: tuple[FMMCell, ...]


@dataclass(frozen=True, slots=True)
class FMMBuildTelemetry:
    particle_count: int
    selected_depth: int
    maximum_depth: int
    bucket_capacity: int
    max_depth: int
    cell_count: int
    leaf_count: int
    level_cell_counts: tuple[int, ...]
    bucket_overflow_leaves: int


def build_fmm_tree(
    state: NBodyState,
    *,
    bucket_capacity: int = 8,
    max_depth: int = 8,
) -> tuple[FMMTree, FMMBuildTelemetry]:
    """Build an immutable sparse occupied hierarchy at one selected leaf depth."""
    capacity = _positive_integer(bucket_capacity, "bucket_capacity")
    depth_limit = _nonnegative_integer(max_depth, "max_depth")
    positions = _hard_array(state.positions)
    masses = _hard_array(state.masses)
    fixed = _hard_array(state.fixed, np.dtype(np.bool_))
    lower = np.min(positions, axis=0)
    upper = np.max(positions, axis=0)
    with np.errstate(all="ignore"):
        extent = upper - lower
        center_array = lower + 0.5 * extent
        nonzero_extent = extent > 0.0
        midpoint_collapsed = nonzero_extent & (
            (center_array <= lower) | (center_array >= upper)
        )
        half_width = float(
            np.max(np.maximum(center_array - lower, upper - center_array))
        )
        width = 2.0 * half_width
        cube_lower = center_array - half_width
        cube_upper = center_array + half_width
        if np.any(positions < cube_lower) or np.any(positions > cube_upper):
            half_width = float(np.nextafter(half_width, np.inf))
            width = 2.0 * half_width
            cube_lower = center_array - half_width
            cube_upper = center_array + half_width
    if (
        not np.isfinite(extent).all()
        or not np.isfinite(center_array).all()
        or bool(np.any(midpoint_collapsed))
        or not np.isfinite(width)
        or not np.isfinite(half_width)
        or not np.isfinite(cube_lower).all()
        or not np.isfinite(cube_upper).all()
        or np.any(positions < cube_lower)
        or np.any(positions > cube_upper)
    ):
        raise ValueError("tree geometry is not representable in float64")

    selected = depth_limit
    selected_coordinates: list[tuple[int, int, int]] = []
    for depth in range(depth_limit + 1):
        coordinates = [_coordinates(point, center_array, width, depth) for point in positions]
        occupancies: dict[tuple[int, int, int], int] = {}
        for coordinate in coordinates:
            occupancies[coordinate] = occupancies.get(coordinate, 0) + 1
        if max(occupancies.values()) <= capacity or depth == depth_limit:
            selected = depth
            selected_coordinates = coordinates
            break

    leaf_mortons = [_morton(coordinate, selected) for coordinate in selected_coordinates]
    permutation = tuple(sorted(range(len(positions)), key=lambda i: (
        leaf_mortons[i], float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2]), i
    )))
    inverse = [0] * len(permutation)
    for rank, particle in enumerate(permutation):
        inverse[particle] = rank

    occupied: list[dict[int, list[int]]] = [dict() for _ in range(selected + 1)]
    coordinates_by_key: dict[CellKey, tuple[int, int, int]] = {}
    for particle in permutation:
        leaf_coordinate = selected_coordinates[particle]
        for level in range(selected + 1):
            shift = selected - level
            coordinate = tuple(v >> shift for v in leaf_coordinate)
            morton = _morton(coordinate, level)
            occupied[level].setdefault(morton, []).append(particle)
            coordinates_by_key[(level, morton)] = coordinate  # type: ignore[assignment]

    cells: list[FMMCell] = []
    for level, level_cells in enumerate(occupied):
        cell_width = width / (1 << level) if width else 0.0
        cell_half = 0.5 * cell_width
        for morton in sorted(level_cells):
            coordinate = coordinates_by_key[(level, morton)]
            with np.errstate(all="ignore"):
                cell_center = cube_lower + (np.asarray(coordinate, dtype=np.float64) + 0.5) * cell_width
            if width == 0.0:
                cell_center = center_array.copy()
            if not np.isfinite(cell_center).all():
                raise ValueError("tree geometry is not representable in float64")
            parent = None if level == 0 else (level - 1, _morton(tuple(v >> 1 for v in coordinate), level - 1))
            child_keys: list[CellKey] = []
            if level < selected:
                for child_morton in sorted(occupied[level + 1]):
                    child_coord = coordinates_by_key[(level + 1, child_morton)]
                    if tuple(v >> 1 for v in child_coord) == coordinate:
                        child_keys.append((level + 1, child_morton))
            cells.append(FMMCell(level, morton, coordinate, _hard_array(cell_center), cell_half,
                                 tuple(level_cells[morton]), parent, tuple(child_keys)))
    leaves = tuple(cell for cell in cells if cell.level == selected)
    level_counts = tuple(len(level) for level in occupied)
    overflow = sum(len(cell.particles) > capacity for cell in leaves)
    tree = FMMTree(positions, masses, fixed, tuple(float(v) for v in center_array), half_width,
                   selected, capacity, depth_limit, permutation, tuple(inverse), tuple(cells), leaves)
    telemetry = FMMBuildTelemetry(len(positions), selected, selected, capacity, depth_limit,
                                  len(cells), len(leaves), level_counts, overflow)
    return tree, telemetry


def _indices_through(limit: int) -> tuple[MultiIndex, ...]:
    return tuple((a, b, degree - a - b) for degree in range(limit + 1)
                 for a in range(degree + 1) for b in range(degree - a + 1))


def multi_indices(order: int) -> tuple[MultiIndex, ...]:
    """Return the canonical total-degree Cartesian coefficient ABI."""
    if isinstance(order, bool) or order not in (1, 2, 3):
        raise ValueError("FMM order must be one of 1, 2, 3")
    return _indices_through(int(order))


def _power(vector: np.ndarray, alpha: MultiIndex) -> float:
    return float(vector[0] ** alpha[0] * vector[1] ** alpha[1] * vector[2] ** alpha[2])


def _leq(left: MultiIndex, right: MultiIndex) -> bool:
    return all(a <= b for a, b in zip(left, right, strict=True))


def _add(left: MultiIndex, right: MultiIndex) -> MultiIndex:
    return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def _sub(left: MultiIndex, right: MultiIndex) -> MultiIndex:
    return tuple(a - b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def _multi_comb(top: MultiIndex, bottom: MultiIndex) -> int:
    result = 1
    for a, b in zip(top, bottom, strict=True):
        result *= comb(a, b)
    return result


def _poly_mul(left: Mapping[MultiIndex, float], right: Mapping[MultiIndex, float], limit: int) -> dict[MultiIndex, float]:
    result: dict[MultiIndex, float] = {}
    for alpha, avalue in left.items():
        for beta, bvalue in right.items():
            gamma = _add(alpha, beta)
            if sum(gamma) <= limit:
                result[gamma] = result.get(gamma, 0.0) + avalue * bvalue
    return result


def kernel_jet(displacement: np.ndarray, softening: float, order: int) -> Mapping[MultiIndex, float]:
    """Normalized Taylor jet of ``(||d||²+eps²)^-1/2`` through degree ``2p``."""
    multi_indices(order)
    d = np.asarray(displacement, dtype=np.float64)
    epsilon = float(softening)
    if d.shape != (3,) or not np.isfinite(d).all() or not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("kernel arguments must be finite with nonnegative softening")
    limit = 2 * order
    try:
        with np.errstate(all="raise"):
            base = float(np.dot(d, d) + epsilon ** 2)
            if base <= 0.0 or not np.isfinite(base):
                raise ValueError("kernel jet is singular or not representable in float64")
            delta: dict[MultiIndex, float] = {}
            for axis in range(3):
                linear = [0, 0, 0]; linear[axis] = 1
                quadratic = [0, 0, 0]; quadratic[axis] = 2
                delta[tuple(linear)] = 2.0 * d[axis] / base  # type: ignore[index]
                delta[tuple(quadratic)] = 1.0 / base  # type: ignore[index]
            expansion: dict[MultiIndex, float] = {(0, 0, 0): 1.0}
            power: dict[MultiIndex, float] = {(0, 0, 0): 1.0}
            coefficient = 1.0
            for n in range(1, limit + 1):
                power = _poly_mul(power, delta, limit)
                coefficient *= (-0.5 - (n - 1)) / n
                for alpha, value in power.items():
                    expansion[alpha] = expansion.get(alpha, 0.0) + coefficient * value
            scale = base ** -0.5
            result = {alpha: float(scale * expansion.get(alpha, 0.0)) for alpha in _indices_through(limit)}
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("kernel jet is not representable in float64") from error
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("kernel jet is not representable in float64")
    return MappingProxyType(result)


def p2m_coefficients(tree: FMMTree, cell: FMMCell, order: int) -> np.ndarray:
    """Signed moments ``M_a=sum_j m_j(c-x_j)^a``."""
    indices = multi_indices(order)
    result = np.zeros(len(indices), dtype=np.float64)
    try:
        with np.errstate(all="raise"):
            for particle in cell.particles:
                offset = cell.center - tree.positions[particle]
                for index, alpha in enumerate(indices):
                    result[index] += tree.masses[particle] * _power(offset, alpha)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("P2M coefficients are not representable in float64") from error
    if not np.isfinite(result).all():
        raise ValueError("P2M coefficients are not representable in float64")
    return _hard_array(result)


def translate_m2m(child_moments: np.ndarray, child_center: np.ndarray, parent_center: np.ndarray, order: int) -> np.ndarray:
    indices = multi_indices(order)
    location = {alpha: i for i, alpha in enumerate(indices)}
    result = np.zeros(len(indices), dtype=np.float64)
    translation = np.asarray(parent_center) - np.asarray(child_center)
    try:
        with np.errstate(all="raise"):
            for out_index, alpha in enumerate(indices):
                for beta in indices:
                    if _leq(beta, alpha):
                        result[out_index] += (_multi_comb(alpha, beta) *
                                              _power(translation, _sub(alpha, beta)) *
                                              child_moments[location[beta]])
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("M2M coefficients are not representable in float64") from error
    if not np.isfinite(result).all():
        raise ValueError("M2M coefficients are not representable in float64")
    return _hard_array(result)


def translate_m2l(source_moments: np.ndarray, source_center: np.ndarray, target_center: np.ndarray,
                  softening: float, order: int) -> np.ndarray:
    """Return scalar locals with the signed normalized-jet M2L convention."""
    indices = multi_indices(order)
    jet = kernel_jet(np.asarray(source_center) - np.asarray(target_center), softening, order)
    result = np.zeros(len(indices), dtype=np.float64)
    try:
        with np.errstate(all="raise"):
            for gamma_index, gamma in enumerate(indices):
                for beta_index, beta in enumerate(indices):
                    alpha = _add(gamma, beta)
                    result[gamma_index] += ((-1.0) ** sum(alpha) * _multi_comb(alpha, gamma) *
                                            jet[alpha] * source_moments[beta_index])
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("M2L coefficients are not representable in float64") from error
    if not np.isfinite(result).all():
        raise ValueError("M2L coefficients are not representable in float64")
    return _hard_array(result)


def translate_l2l(parent_local: np.ndarray, parent_center: np.ndarray, child_center: np.ndarray, order: int) -> np.ndarray:
    indices = multi_indices(order)
    delta = np.asarray(child_center) - np.asarray(parent_center)
    result = np.zeros(len(indices), dtype=np.float64)
    try:
        with np.errstate(all="raise"):
            for eta_index, eta in enumerate(indices):
                for gamma_index, gamma in enumerate(indices):
                    if _leq(eta, gamma):
                        result[eta_index] += (_multi_comb(gamma, eta) *
                                              _power(delta, _sub(gamma, eta)) * parent_local[gamma_index])
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("L2L coefficients are not representable in float64") from error
    if not np.isfinite(result).all():
        raise ValueError("L2L coefficients are not representable in float64")
    return _hard_array(result)


def evaluate_l2p(local: np.ndarray, center: np.ndarray, positions: np.ndarray, order: int, G: float) -> np.ndarray:
    """Differentiate a scalar local polynomial; ``G`` is applied exactly here."""
    indices = multi_indices(order)
    points = np.asarray(positions, dtype=np.float64)
    result = np.zeros_like(points)
    try:
        with np.errstate(all="raise"):
            for point_index, point in enumerate(points):
                offset = point - center
                for coefficient, alpha in zip(local, indices, strict=True):
                    for axis in range(3):
                        if alpha[axis]:
                            reduced = list(alpha); reduced[axis] -= 1
                            result[point_index, axis] += (float(G) * coefficient * alpha[axis] *
                                                         _power(offset, tuple(reduced)))
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("L2P acceleration is not representable in float64") from error
    if not np.isfinite(result).all():
        raise ValueError("L2P acceleration is not representable in float64")
    return _hard_array(result)


@dataclass(frozen=True, slots=True)
class FMMInteraction:
    target: CellKey
    source: CellKey


@dataclass(frozen=True, slots=True)
class FMMLedgerEntry:
    particle_pair: tuple[int, int]
    owner: str
    cell_pair: tuple[CellKey, CellKey]


@dataclass(frozen=True, slots=True)
class FMMSolveResult:
    order: int
    acceleration: np.ndarray
    near: np.ndarray
    far: np.ndarray
    coefficient_abi: tuple[MultiIndex, ...]
    moments: Mapping[CellKey, np.ndarray]
    locals: Mapping[CellKey, np.ndarray]
    interactions: tuple[FMMInteraction, ...]
    ledger: tuple[FMMLedgerEntry, ...]
    stage_arrays: Mapping[str, np.ndarray]
    stable_hash: str


@dataclass(frozen=True, slots=True)
class FMMSolveTelemetry:
    particle_count: int
    order: int
    mode: str
    gravitational_constant: float
    softening: float
    m2l_interactions: int
    p2p_interactions: int
    stage_counts: Mapping[str, int]
    stable_hash: str


def _adjacent(left: FMMCell, right: FMMCell) -> bool:
    return max(abs(a - b) for a, b in zip(left.coordinates, right.coordinates, strict=True)) <= 1


def _schedule(tree: FMMTree) -> tuple[tuple[FMMInteraction, ...], tuple[FMMLedgerEntry, ...]]:
    by_key = {cell.key: cell for cell in tree.cells}
    levels = {level: tuple(cell for cell in tree.cells if cell.level == level) for level in range(tree.depth + 1)}
    interactions: list[FMMInteraction] = []
    for level in range(1, tree.depth + 1):
        for target in levels[level]:
            for source in levels[level]:
                if not _adjacent(target, source):
                    assert target.parent is not None and source.parent is not None
                    if _adjacent(by_key[target.parent], by_key[source.parent]):
                        interactions.append(FMMInteraction(target.key, source.key))
    far_owner: dict[tuple[int, int], tuple[CellKey, CellKey]] = {}
    for interaction in interactions:
        target, source = by_key[interaction.target], by_key[interaction.source]
        for i in target.particles:
            for j in source.particles:
                far_owner[(i, j)] = (target.key, source.key)
    leaf_of = {particle: leaf for leaf in tree.leaves for particle in leaf.particles}
    ledger: list[FMMLedgerEntry] = []
    for i in range(len(tree.positions)):
        for j in range(len(tree.positions)):
            if i == j:
                continue
            if (i, j) in far_owner:
                ledger.append(FMMLedgerEntry((i, j), "M2L", far_owner[(i, j)]))
            else:
                if not _adjacent(leaf_of[i], leaf_of[j]):
                    raise ValueError("FMM schedule omitted a non-near ordered pair")
                ledger.append(FMMLedgerEntry((i, j), "P2P", (leaf_of[i].key, leaf_of[j].key)))
    return tuple(interactions), tuple(ledger)


def _pair_acceleration(tree: FMMTree, params: SolverParams, target: int, source: int) -> np.ndarray:
    mass = tree.masses[source]
    if mass == 0.0:
        return np.zeros(3, dtype=np.float64)
    try:
        with np.errstate(all="raise"):
            displacement = tree.positions[source] - tree.positions[target]
            radius_squared = float(np.dot(displacement, displacement))
            if radius_squared == 0.0 and params.softening == 0.0:
                raise ValueError("unsoftened coincident particles are singular")
            value = params.G * mass * displacement / (radius_squared + params.softening ** 2) ** 1.5
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("P2P acceleration is not representable in float64") from error
    if not np.isfinite(value).all():
        raise ValueError("P2P acceleration is not representable in float64")
    return value


def _exact_acceleration(tree: FMMTree, params: SolverParams) -> np.ndarray:
    displacements = tree.positions[np.newaxis, :, :] - tree.positions[:, np.newaxis, :]
    with np.errstate(over="ignore", invalid="ignore"):
        distance_squared = np.einsum("ijk,ijk->ij", displacements, displacements)
    np.fill_diagonal(distance_squared, np.inf)
    zero_distance = distance_squared == 0.0
    if params.softening == 0.0:
        if np.any(zero_distance & (tree.masses[np.newaxis, :] > 0.0)):
            raise ValueError("unsoftened coincident particles are singular")
        distance_squared[zero_distance] = np.inf
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        inverse = (distance_squared + params.softening ** 2) ** -1.5
        result = params.G * np.sum(displacements * tree.masses[np.newaxis, :, np.newaxis] * inverse[:, :, np.newaxis], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("exact acceleration is not representable in float64")
    return _hard_array(result)


def _stable_evidence_hash(
    tree: FMMTree,
    order: int,
    exact: bool,
    params: SolverParams,
    interactions: tuple[FMMInteraction, ...],
    ledger: tuple[FMMLedgerEntry, ...],
    stage_arrays: Mapping[str, np.ndarray],
    moments: Mapping[CellKey, np.ndarray],
    locals_by_cell: Mapping[CellKey, np.ndarray],
    acceleration: np.ndarray,
    near: np.ndarray,
    far: np.ndarray,
    stage_counts: Mapping[str, int],
) -> str:
    """Bind canonical inputs, geometry, coefficients, outputs, and telemetry evidence."""
    digest = hashlib.sha256()
    digest.update(
        repr(
            (
                "LPB1-FMM-REFERENCE-001",
                order,
                bool(exact),
                float(params.G),
                float(params.softening),
                tree.root_center,
                tree.root_half_width,
                tree.depth,
                tree.bucket_capacity,
                tree.max_depth,
                tree.permutation,
                tree.inverse_permutation,
                multi_indices(order),
                tuple(sorted(stage_counts.items())),
            )
        ).encode("ascii")
    )
    for name, array in (("positions", tree.positions), ("masses", tree.masses), ("fixed", tree.fixed)):
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array).tobytes(order="C"))
    for cell in tree.cells:
        digest.update(
            repr(
                (
                    cell.key,
                    cell.coordinates,
                    cell.half_width,
                    cell.particles,
                    cell.parent,
                    cell.children,
                )
            ).encode("ascii")
        )
        digest.update(np.asarray(cell.center, dtype="<f8").tobytes(order="C"))
    for interaction in interactions:
        digest.update(repr(interaction).encode("ascii"))
    for entry in ledger:
        digest.update(repr(entry).encode("ascii"))
    for key in sorted(moments):
        digest.update(repr(key).encode("ascii"))
        digest.update(np.asarray(moments[key], dtype="<f8").tobytes(order="C"))
        digest.update(np.asarray(locals_by_cell[key], dtype="<f8").tobytes(order="C"))
    for name in ("P2M", "M2M", "M2L", "L2L", "L2P", "P2P"):
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(stage_arrays[name], dtype="<f8").tobytes(order="C"))
    for name, array in (("acceleration", acceleration), ("near", near), ("far", far)):
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def fmm_accelerations(tree: FMMTree, params: SolverParams, *, order: int, exact: bool = False) -> tuple[FMMSolveResult, FMMSolveTelemetry]:
    """Solve from an immutable built tree, returning immutable evidence and solve telemetry."""
    indices = multi_indices(order)
    if not isinstance(exact, (bool, np.bool_)):
        raise ValueError("exact must be boolean")
    cells = {cell.key: cell for cell in tree.cells}
    interactions, regular_ledger = _schedule(tree)
    ledger = regular_ledger
    if exact:
        interactions = ()
        leaf_of = {particle: leaf for leaf in tree.leaves for particle in leaf.particles}
        ledger = tuple(FMMLedgerEntry((i, j), "P2P", (leaf_of[i].key, leaf_of[j].key))
                       for i in range(len(tree.positions)) for j in range(len(tree.positions)) if i != j)

    moments: dict[CellKey, np.ndarray] = {leaf.key: p2m_coefficients(tree, leaf, order) for leaf in tree.leaves}
    m2m_count = 0
    for level in range(tree.depth - 1, -1, -1):
        for parent in (cell for cell in tree.cells if cell.level == level):
            total = np.zeros(len(indices), dtype=np.float64)
            for child_key in parent.children:
                child = cells[child_key]
                total += translate_m2m(moments[child_key], child.center, parent.center, order)
                m2m_count += 1
            moments[parent.key] = _hard_array(total)

    locals_mutable = {cell.key: np.zeros(len(indices), dtype=np.float64) for cell in tree.cells}
    m2l_stage_outputs: list[np.ndarray] = []
    for interaction in interactions:
        target, source = cells[interaction.target], cells[interaction.source]
        translated = translate_m2l(moments[source.key], source.center, target.center,
                                   params.softening, order)
        locals_mutable[target.key] += translated
        m2l_stage_outputs.append(translated)
    l2l_count = 0
    l2l_stage_outputs: list[np.ndarray] = []
    for level in range(1, tree.depth + 1):
        for child in (cell for cell in tree.cells if cell.level == level):
            assert child.parent is not None
            parent = cells[child.parent]
            translated = translate_l2l(locals_mutable[parent.key], parent.center, child.center, order)
            locals_mutable[child.key] += translated
            l2l_stage_outputs.append(translated)
            l2l_count += 1
    if not all(np.isfinite(value).all() for value in locals_mutable.values()):
        raise ValueError("local coefficients are not representable in float64")
    locals_frozen = {key: _hard_array(value) for key, value in locals_mutable.items()}

    far = np.zeros_like(tree.positions)
    if not exact:
        for leaf in tree.leaves:
            far[list(leaf.particles)] = evaluate_l2p(locals_frozen[leaf.key], leaf.center,
                                                      tree.positions[list(leaf.particles)], order, params.G)
    near = np.zeros_like(tree.positions)
    if exact:
        near = np.array(_exact_acceleration(tree, params), copy=True)
    else:
        for entry in ledger:
            if entry.owner == "P2P":
                i, j = entry.particle_pair
                near[i] += _pair_acceleration(tree, params, i, j)
    acceleration = near + far
    if not np.isfinite(acceleration).all():
        raise ValueError("FMM acceleration is not representable in float64")

    stage_arrays_raw = {
        "P2M": np.concatenate([moments[leaf.key] for leaf in tree.leaves]),
        "M2M": np.concatenate([moments[cell.key] for cell in tree.cells if cell.level < tree.depth]) if tree.depth else moments[(0, 0)],
        "M2L": np.concatenate(m2l_stage_outputs) if m2l_stage_outputs else np.zeros(len(indices)),
        "L2L": np.concatenate(l2l_stage_outputs) if l2l_stage_outputs else np.zeros(len(indices)),
        "L2P": far.reshape(-1),
        "P2P": near.reshape(-1),
    }
    stage_arrays = MappingProxyType({name: _hard_array(value) for name, value in stage_arrays_raw.items()})
    stage_counts_dict = {"P2M": len(tree.leaves), "M2M": m2m_count, "M2L": len(interactions),
                         "L2L": l2l_count, "L2P": len(tree.positions),
                         "P2P": sum(entry.owner == "P2P" for entry in ledger)}
    stable_hash = _stable_evidence_hash(
        tree,
        order,
        bool(exact),
        params,
        interactions,
        ledger,
        stage_arrays,
        moments,
        locals_frozen,
        acceleration,
        near,
        far,
        stage_counts_dict,
    )
    result = FMMSolveResult(order, _hard_array(acceleration), _hard_array(near), _hard_array(far), indices,
                            MappingProxyType(dict(moments)), MappingProxyType(locals_frozen), interactions,
                            ledger, stage_arrays, stable_hash)
    telemetry = FMMSolveTelemetry(
        len(tree.positions),
        order,
        "exact_oracle" if exact else "fmm",
        float(params.G),
        float(params.softening),
        len(interactions),
        stage_counts_dict["P2P"],
        MappingProxyType(stage_counts_dict),
        stable_hash,
    )
    return result, telemetry


def _is_hard_readonly(array: np.ndarray) -> bool:
    if array.flags.writeable:
        return False
    try:
        array.flags.writeable = True
    except ValueError:
        return True
    array.flags.writeable = False
    return False


def validate_fmm_result(tree: FMMTree, result: FMMSolveResult, telemetry: FMMSolveTelemetry) -> bool:
    """Rebuild and re-solve from canonical inputs; fail closed on any evidence drift."""
    try:
        count = len(tree.positions)
        if tree.positions.shape != (count, 3) or tree.masses.shape != (count,) or tree.fixed.shape != (count,):
            return False
        if not isinstance(result.moments, MappingProxyType) or not isinstance(result.locals, MappingProxyType):
            return False
        if not isinstance(result.stage_arrays, MappingProxyType) or not isinstance(telemetry.stage_counts, MappingProxyType):
            return False
        public_arrays = (
            tree.positions,
            tree.masses,
            tree.fixed,
            *(cell.center for cell in tree.cells),
            result.acceleration,
            result.near,
            result.far,
            *result.moments.values(),
            *result.locals.values(),
            *result.stage_arrays.values(),
        )
        if any(not _is_hard_readonly(array) or not np.isfinite(array).all() for array in public_arrays):
            return False
        if result.coefficient_abi != multi_indices(result.order):
            return False
        if telemetry.mode not in ("fmm", "exact_oracle"):
            return False
        params = SolverParams(G=telemetry.gravitational_constant, softening=telemetry.softening)
        exact = telemetry.mode == "exact_oracle"

        canonical_state = NBodyState(
            tree.positions,
            np.zeros_like(tree.positions),
            tree.masses,
            tree.fixed,
        )
        rebuilt, _ = build_fmm_tree(
            canonical_state,
            bucket_capacity=tree.bucket_capacity,
            max_depth=tree.max_depth,
        )
        if (
            tree.root_center != rebuilt.root_center
            or tree.root_half_width != rebuilt.root_half_width
            or tree.depth != rebuilt.depth
            or tree.permutation != rebuilt.permutation
            or tree.inverse_permutation != rebuilt.inverse_permutation
            or len(tree.cells) != len(rebuilt.cells)
            or len(tree.leaves) != len(rebuilt.leaves)
        ):
            return False
        for observed, expected in zip(tree.cells, rebuilt.cells, strict=True):
            if (
                observed.level != expected.level
                or observed.morton != expected.morton
                or observed.coordinates != expected.coordinates
                or observed.half_width != expected.half_width
                or observed.particles != expected.particles
                or observed.parent != expected.parent
                or observed.children != expected.children
                or not np.array_equal(observed.center, expected.center)
            ):
                return False

        expected_result, expected_telemetry = fmm_accelerations(
            tree,
            params,
            order=result.order,
            exact=exact,
        )
        if (
            result.order != expected_result.order
            or result.coefficient_abi != expected_result.coefficient_abi
            or result.interactions != expected_result.interactions
            or result.ledger != expected_result.ledger
            or result.stable_hash != expected_result.stable_hash
            or not np.array_equal(result.acceleration, expected_result.acceleration)
            or not np.array_equal(result.near, expected_result.near)
            or not np.array_equal(result.far, expected_result.far)
        ):
            return False
        for observed_mapping, expected_mapping in (
            (result.moments, expected_result.moments),
            (result.locals, expected_result.locals),
            (result.stage_arrays, expected_result.stage_arrays),
        ):
            if set(observed_mapping) != set(expected_mapping):
                return False
            if any(
                not np.array_equal(observed_mapping[key], expected_mapping[key])
                for key in expected_mapping
            ):
                return False
        if (
            telemetry.particle_count != expected_telemetry.particle_count
            or telemetry.order != expected_telemetry.order
            or telemetry.mode != expected_telemetry.mode
            or telemetry.gravitational_constant != expected_telemetry.gravitational_constant
            or telemetry.softening != expected_telemetry.softening
            or telemetry.m2l_interactions != expected_telemetry.m2l_interactions
            or telemetry.p2p_interactions != expected_telemetry.p2p_interactions
            or dict(telemetry.stage_counts) != dict(expected_telemetry.stage_counts)
            or telemetry.stable_hash != expected_telemetry.stable_hash
        ):
            return False
        return True
    except (
        AssertionError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        FloatingPointError,
        OverflowError,
    ):
        return False
