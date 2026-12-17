"""LayoutIR-v1 Slice 10 real occupied fixed-depth FMM hierarchy CSR.

This private headless module reconstructs canonical little-endian hierarchy and
particle CSR bytes from an exact immutable :class:`FMMTree`.  Binary64 centers
and half widths are hierarchy-oracle artifacts only; they do not extend the
core LayoutIR TypedIR field element vocabulary.  No traversal, dynamic sparse
allocation, AMR, native execution, or performance claim is made.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
import re
import struct

import numpy as np

from relativity_lpb import NBodyState
from relativity_lpb.fmm import FMMCell, FMMTree, build_fmm_tree

from .layout_ir_v1 import LayoutIRDiagnosticV1

DEFAULT_MAX_PARTICLES = 256
DEFAULT_MAX_DEPTH = 10
DEFAULT_MAX_CELLS = 4_096
DEFAULT_MAX_COEFFICIENTS = 20
DEFAULT_MAX_SCALAR_CONTRIBUTIONS = 4_000_000
_U32_MAX = 2**32 - 1
_U64_MAX = 2**64 - 1
_I32_MAX = 2**31 - 1
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_KIND = "FMM_OCCUPIED_FIXED_DEPTH_OCTREE_CSR_V1"


@dataclass(frozen=True, slots=True)
class FMMHierarchySchemaV1:
    kind: str
    version: int
    endian: str
    cell_order: str
    particle_order: str
    cell_morton_scalar: str
    parent_scalar: str
    offset_scalar: str
    index_scalar: str
    hierarchy_oracle_scalar: str
    core_typed_ir_field_scalars: tuple[()]
    max_particles: int
    max_depth: int
    max_cells: int
    max_coefficients: int
    max_scalar_contributions: int


@dataclass(frozen=True, slots=True)
class FMMCSRArtifactV1:
    particle_count: int
    depth: int
    cell_count: int
    leaf_count: int
    level_offsets_le: bytes
    cell_morton_le: bytes
    parent_i32_le: bytes
    child_offsets_le: bytes
    children_u32_le: bytes
    cell_center_f64_le: bytes
    half_width_f64_le: bytes
    leaf_particle_offsets_le: bytes
    leaf_particles_u32_le: bytes
    physical_to_logical_particle_le: bytes
    logical_to_physical_particle_le: bytes
    source_tree_sha256: str
    layout_schema_sha256: str
    artifact_sha256: str


@dataclass(frozen=True, slots=True)
class FMMCSREvidenceV1:
    source_cell_keys: tuple[tuple[int, int], ...]
    level_cell_counts: tuple[int, ...]
    internal_occupancies: tuple[int, ...]
    coefficient_count: int
    scalar_contribution_estimate: int
    source_tree_sha256: str
    layout_schema_sha256: str
    artifact_sha256: str
    dynamic_sparse_allocation: bool
    adaptive_mesh_refinement: bool
    traversal: bool
    native_execution: bool
    performance_claim: None


@dataclass(frozen=True, slots=True)
class FMMCSRReconstructionV1:
    schema: FMMHierarchySchemaV1
    artifact: FMMCSRArtifactV1
    evidence: FMMCSREvidenceV1


class LayoutFMMCSRErrorV1(ValueError):
    """Structured fail-closed Slice-10 error; no partial result is exposed."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _fail(code: str, message: str) -> None:
    raise LayoutFMMCSRErrorV1((LayoutIRDiagnosticV1(code, message),))


def _inject(phase: str, requested: object) -> None:
    if requested is not None and type(requested) is not str:
        _fail("LAY999", "failure injection selector must be an exact string or None")
    if requested == phase:
        _fail("LAY999", f"injected atomic reconstruction failure at {phase}")


def _exact_int(name: str, value: object, *, zero: bool, ceiling: int) -> int:
    if type(value) is not int or value < (0 if zero else 1) or value > ceiling:
        qualifier = "nonnegative" if zero else "positive"
        _fail("LAY014", f"{name} must be an exact {qualifier} int not exceeding {ceiling}")
    return value


def _checked_add(left: int, right: int) -> int:
    if not 0 <= left <= _U64_MAX or not 0 <= right <= _U64_MAX or right > _U64_MAX - left:
        _fail("LAY014", "checked u64 addition overflow")
    return left + right


def _checked_mul(left: int, right: int) -> int:
    if (not 0 <= left <= _U64_MAX or not 0 <= right <= _U64_MAX or
            (left and right > _U64_MAX // left)):
        _fail("LAY014", "checked u64 multiplication overflow")
    return left * right


def _is_hard_array(array: np.ndarray) -> bool:
    if array.flags.writeable:
        return False
    try:
        array.flags.writeable = True
    except ValueError:
        return True
    array.flags.writeable = False
    return False


def _arrays_disjoint(arrays: tuple[np.ndarray, ...]) -> bool:
    try:
        ranges = sorted((int(item.__array_interface__["data"][0]),
                         int(item.__array_interface__["data"][0]) + item.nbytes)
                        for item in arrays if item.nbytes)
        return all(end <= start for (_, end), (start, _) in zip(ranges, ranges[1:]))
    except Exception:
        return False


def _same_float(left: object, right: object) -> bool:
    return (type(left) is float and type(right) is float and
            struct.pack("<d", left) == struct.pack("<d", right))


def _same_array(left: object, right: object, dtype: np.dtype, shape: tuple[int, ...]) -> bool:
    return (type(left) is np.ndarray and left.dtype == dtype and left.shape == shape and
            left.flags.c_contiguous and _is_hard_array(left) and
            np.asarray(left, dtype=dtype).tobytes(order="C") ==
            np.asarray(right, dtype=dtype).tobytes(order="C"))


def _same_cell(actual: object, expected: FMMCell) -> bool:
    return (
        type(actual) is FMMCell
        and type(actual.level) is int and actual.level == expected.level
        and type(actual.morton) is int and actual.morton == expected.morton
        and type(actual.coordinates) is tuple and actual.coordinates == expected.coordinates
        and type(actual.particles) is tuple and actual.particles == expected.particles
        and type(actual.parent) in (tuple, type(None)) and actual.parent == expected.parent
        and type(actual.children) is tuple and actual.children == expected.children
        and _same_float(actual.half_width, expected.half_width)
        and _same_array(actual.center, expected.center, np.dtype(np.float64), (3,))
    )


def _canonical_tree(tree: object) -> FMMTree:
    """Validate exact immutability and independently rebuild canonical FMMTree."""
    if type(tree) is not FMMTree:
        _fail("LAY013", "source must be an exact immutable FMMTree")
    try:
        positions_shape = getattr(tree.positions, "shape", None)
        count = positions_shape[0] if type(positions_shape) is tuple and len(positions_shape) == 2 else -1
        if count <= 0:
            _fail("LAY013", "empty FMMTree is unsupported")
        if not (
            _same_array(tree.positions, tree.positions, np.dtype(np.float64), (count, 3))
            and _same_array(tree.masses, tree.masses, np.dtype(np.float64), (count,))
            and _same_array(tree.fixed, tree.fixed, np.dtype(np.bool_), (count,))
        ):
            _fail("LAY013", "FMMTree scientific arrays are not exact hard immutable storage")
        if not _arrays_disjoint((tree.positions, tree.masses, tree.fixed,
                                 *(getattr(cell, "center", tree.positions) for cell in tree.cells))):
            _fail("LAY013", "FMMTree arrays alias")
        if (type(tree.bucket_capacity) is not int or tree.bucket_capacity <= 0 or
                type(tree.max_depth) is not int or tree.max_depth < 0 or
                type(tree.depth) is not int or tree.depth < 0 or tree.depth > tree.max_depth or
                type(tree.root_center) is not tuple or len(tree.root_center) != 3 or
                any(type(value) is not float or not math.isfinite(value) for value in tree.root_center) or
                type(tree.root_half_width) is not float or not math.isfinite(tree.root_half_width) or
                tree.root_half_width < 0.0 or type(tree.permutation) is not tuple or
                type(tree.inverse_permutation) is not tuple or type(tree.cells) is not tuple or
                type(tree.leaves) is not tuple):
            _fail("LAY013", "FMMTree scalar or structural records are malformed")
        rebuilt = build_fmm_tree(
            NBodyState(tree.positions, np.zeros_like(tree.positions), tree.masses, tree.fixed),
            bucket_capacity=tree.bucket_capacity, max_depth=tree.max_depth,
        )[0]
        if not (
            _same_array(tree.positions, rebuilt.positions, np.dtype(np.float64), (count, 3))
            and _same_array(tree.masses, rebuilt.masses, np.dtype(np.float64), (count,))
            and _same_array(tree.fixed, rebuilt.fixed, np.dtype(np.bool_), (count,))
            and tree.root_center == rebuilt.root_center
            and _same_float(tree.root_half_width, rebuilt.root_half_width)
            and tree.depth == rebuilt.depth and tree.bucket_capacity == rebuilt.bucket_capacity
            and tree.max_depth == rebuilt.max_depth and tree.permutation == rebuilt.permutation
            and tree.inverse_permutation == rebuilt.inverse_permutation
            and len(tree.cells) == len(rebuilt.cells) and len(tree.leaves) == len(rebuilt.leaves)
            and all(_same_cell(actual, expected)
                    for actual, expected in zip(tree.cells, rebuilt.cells, strict=True))
        ):
            _fail("LAY013", "FMMTree disagrees with independent canonical reconstruction")
        cell_indices = {cell.key: index for index, cell in enumerate(tree.cells)}
        if len(cell_indices) != len(tree.cells) or any(
                cell_indices.get(expected.key) is None or actual is not tree.cells[cell_indices[expected.key]]
                or not _same_cell(actual, expected)
                for actual, expected in zip(tree.leaves, rebuilt.leaves, strict=True)):
            _fail("LAY013", "FMMTree leaves are not exact canonical cell identities")
        return tree
    except LayoutFMMCSRErrorV1:
        raise
    except Exception:
        _fail("LAY013", "FMMTree canonical reconstruction failed closed")


def _schema(max_particles: int, max_depth: int, max_cells: int,
            max_coefficients: int, max_scalar_contributions: int) -> FMMHierarchySchemaV1:
    return FMMHierarchySchemaV1(
        _KIND, 1, "little", "LEVEL_ASCENDING_THEN_MORTON_ASCENDING",
        "LEAF_MORTON_X_Y_Z_ORIGINAL_ID", "u32", "i32", "u32", "u32", "f64", (),
        max_particles, max_depth, max_cells, max_coefficients, max_scalar_contributions,
    )


def _plain_schema(schema: FMMHierarchySchemaV1) -> dict[str, object]:
    return {item.name: list(value) if type(value) is tuple else value
            for item in fields(schema) for value in (getattr(schema, item.name),)}


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def _schema_hash(schema: FMMHierarchySchemaV1) -> str:
    return hashlib.sha256(_canonical_json(_plain_schema(schema))).hexdigest()


def _source_hash(tree: FMMTree) -> str:
    metadata = {
        "bucket_capacity": tree.bucket_capacity,
        "cell_observations": [{
            "children": [list(key) for key in cell.children],
            "coordinates": list(cell.coordinates),
            "half_width_f64_le": struct.pack("<d", cell.half_width).hex(),
            "key": list(cell.key),
            "parent": None if cell.parent is None else list(cell.parent),
            "particles": list(cell.particles),
        } for cell in tree.cells],
        "depth": tree.depth,
        "inverse_permutation": list(tree.inverse_permutation),
        "max_depth": tree.max_depth,
        "permutation": list(tree.permutation),
        "root_center_f64_le": b"".join(struct.pack("<d", value)
                                          for value in tree.root_center).hex(),
        "root_half_width_f64_le": struct.pack("<d", tree.root_half_width).hex(),
        "schema": "relativity.fmm-tree-canonical-observations/v1",
    }
    digest = hashlib.sha256(_canonical_json(metadata))
    for tag, payload in (
        (b"positions-f64-le\0", np.asarray(tree.positions, dtype="<f8").tobytes(order="C")),
        (b"masses-f64-le\0", np.asarray(tree.masses, dtype="<f8").tobytes(order="C")),
        (b"fixed-u8\0", np.asarray(tree.fixed, dtype=np.uint8).tobytes(order="C")),
        (b"centers-f64-le\0", b"".join(np.asarray(cell.center, dtype="<f8").tobytes(order="C")
                                        for cell in tree.cells)),
    ):
        digest.update(tag); digest.update(struct.pack("<Q", len(payload))); digest.update(payload)
    return digest.hexdigest()


def _pack_u32(values: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}I", *values) if values else b""


def _pack_i32(values: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}i", *values) if values else b""


def _pack_f64(values: tuple[float, ...]) -> bytes:
    return struct.pack(f"<{len(values)}d", *values) if values else b""


def _source_arrays(tree: FMMTree) -> tuple[dict[str, bytes], tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]:
    cells = tree.cells
    count = len(cells)
    by_key = {cell.key: index for index, cell in enumerate(cells)}
    if not cells or cells[0].key != (0, 0):
        _fail("LAY013", "hierarchy must have exactly one canonical root at cell 0")
    level_offsets = [0]
    keys: list[tuple[int, int]] = []
    parents: list[int] = []
    child_offsets = [0]
    children: list[int] = []
    previous_level = -1
    previous_morton = -1
    roots = 0
    occurrences = [0] * count
    for index, cell in enumerate(cells):
        if cell.level != previous_level:
            if cell.level != previous_level + 1:
                _fail("LAY013", "cell levels must be contiguous and ascending")
            if previous_level >= 0:
                level_offsets.append(index)
            previous_level = cell.level
            previous_morton = -1
        if cell.level > tree.depth or not 0 <= cell.morton <= min(_U32_MAX, (1 << (3 * cell.level)) - 1):
            _fail("LAY013", "Morton key exceeds the checked u32/level width")
        if cell.morton <= previous_morton:
            _fail("LAY013", "Morton keys must be strictly increasing within each level")
        previous_morton = cell.morton
        keys.append(cell.key)
        if cell.parent is None:
            roots += 1
            parents.append(-1)
            if index != 0:
                _fail("LAY013", "only cell 0 may be root")
        else:
            parent_index = by_key.get(cell.parent, -1)
            if parent_index < 0 or cells[parent_index].level != cell.level - 1:
                _fail("LAY013", "parent must be in the immediately preceding level")
            parents.append(parent_index)
        if cell.level < tree.depth:
            if not 1 <= len(cell.children) <= 8:
                _fail("LAY013", "every internal occupied cell must have 1-8 children")
        elif cell.children or not cell.particles:
            _fail("LAY013", "selected-depth leaves must have positive occupancy and no children")
        for child_key in cell.children:
            child_index = by_key.get(child_key, -1)
            if child_index < 0 or cells[child_index].level != cell.level + 1:
                _fail("LAY013", "child must be in the immediately following level")
            children.append(child_index); occurrences[child_index] += 1
        child_offsets.append(len(children))
    level_offsets.append(count)
    if roots != 1 or any(value != 1 for value in occurrences[1:]) or occurrences[0] != 0:
        _fail("LAY013", "child CSR must own every nonroot exactly once")
    if len(children) != count - 1:
        _fail("LAY013", "occupied hierarchy must have exactly C-1 edges")
    if tuple(level_offsets) != tuple(sum(cell.level < level for cell in cells)
                                     for level in range(tree.depth + 2)):
        _fail("LAY013", "level offsets disagree with canonical cell order")

    # Internal occupancy is deliberately derived bottom-up from selected-depth
    # leaf occupancy and child CSR; no internal cell.particles value is used.
    derived_occupancy = [0] * count
    for index in range(count - 1, -1, -1):
        cell = cells[index]
        if cell.level == tree.depth:
            derived_occupancy[index] = len(cell.particles)
        else:
            derived_occupancy[index] = sum(
                derived_occupancy[child] for child in
                children[child_offsets[index]:child_offsets[index + 1]])
        if derived_occupancy[index] <= 0:
            _fail("LAY013", "every occupied cell must have positive derived occupancy")
    internal_occupancies = tuple(
        derived_occupancy[index] for index, cell in enumerate(cells)
        if cell.level < tree.depth)

    leaves = tuple(cell for cell in cells if cell.level == tree.depth)
    if tree.leaves != leaves:
        _fail("LAY013", "selected-depth leaves are stale or reordered")
    leaf_offsets = [0]
    leaf_particles: list[int] = []
    leaf_morton = {particle: leaf.morton for leaf in leaves for particle in leaf.particles}
    expected_permutation = tuple(sorted(range(len(tree.positions)), key=lambda particle: (
        leaf_morton[particle], float(tree.positions[particle, 0]), float(tree.positions[particle, 1]),
        float(tree.positions[particle, 2]), particle)))
    for leaf in leaves:
        leaf_particles.extend(leaf.particles); leaf_offsets.append(len(leaf_particles))
    if (tuple(leaf_particles) != expected_permutation or tree.permutation != expected_permutation or
            len(leaf_particles) != len(tree.positions) or
            tuple(sorted(leaf_particles)) != tuple(range(len(tree.positions)))):
        _fail("LAY013", "leaf particle CSR is not the canonical stable partition")
    inverse = [0] * len(leaf_particles)
    for physical, logical in enumerate(leaf_particles):
        inverse[logical] = physical
    if tree.inverse_permutation != tuple(inverse) or any(
            leaf_particles[inverse[logical]] != logical for logical in range(len(inverse))):
        _fail("LAY013", "particle permutations are not exact mutual inverses")
    arrays = {
        "level_offsets_le": _pack_u32(tuple(level_offsets)),
        "cell_morton_le": _pack_u32(tuple(cell.morton for cell in cells)),
        "parent_i32_le": _pack_i32(tuple(parents)),
        "child_offsets_le": _pack_u32(tuple(child_offsets)),
        "children_u32_le": _pack_u32(tuple(children)),
        "cell_center_f64_le": _pack_f64(tuple(float(value) for cell in cells for value in cell.center)),
        "half_width_f64_le": _pack_f64(tuple(cell.half_width for cell in cells)),
        "leaf_particle_offsets_le": _pack_u32(tuple(leaf_offsets)),
        "leaf_particles_u32_le": _pack_u32(tuple(leaf_particles)),
        "physical_to_logical_particle_le": _pack_u32(tuple(leaf_particles)),
        "logical_to_physical_particle_le": _pack_u32(tuple(inverse)),
    }
    level_counts = tuple(level_offsets[level + 1] - level_offsets[level]
                         for level in range(tree.depth + 1))
    return arrays, level_counts, tuple(internal_occupancies), tuple(keys)


def _artifact_hash(metadata: tuple[int, int, int, int], source_hash: str,
                   schema_hash: str, arrays: dict[str, bytes]) -> str:
    digest = hashlib.sha256(_canonical_json({
        "cell_count": metadata[2], "depth": metadata[1], "leaf_count": metadata[3],
        "layout_schema_sha256": schema_hash, "particle_count": metadata[0],
        "schema": "relativity.layout-fmm-csr-artifact/v1", "source_tree_sha256": source_hash,
    }))
    for name in (
        "level_offsets_le", "cell_morton_le", "parent_i32_le", "child_offsets_le",
        "children_u32_le", "cell_center_f64_le", "half_width_f64_le",
        "leaf_particle_offsets_le", "leaf_particles_u32_le",
        "physical_to_logical_particle_le", "logical_to_physical_particle_le",
    ):
        payload = arrays[name]
        digest.update(name.encode("ascii") + b"\0")
        digest.update(struct.pack("<Q", len(payload))); digest.update(payload)
    return digest.hexdigest()


def _build_candidate_artifact(tree: FMMTree, schema: FMMHierarchySchemaV1
                              ) -> tuple[FMMCSRArtifactV1, tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]:
    arrays, level_counts, occupancies, keys = _source_arrays(tree)
    source_hash = _source_hash(tree)
    schema_hash = _schema_hash(schema)
    metadata = (len(tree.positions), tree.depth, len(tree.cells), len(tree.leaves))
    artifact_hash = _artifact_hash(metadata, source_hash, schema_hash, arrays)
    return FMMCSRArtifactV1(
        *metadata, *(arrays[name] for name in (
            "level_offsets_le", "cell_morton_le", "parent_i32_le", "child_offsets_le",
            "children_u32_le", "cell_center_f64_le", "half_width_f64_le",
            "leaf_particle_offsets_le", "leaf_particles_u32_le",
            "physical_to_logical_particle_le", "logical_to_physical_particle_le")),
        source_hash, schema_hash, artifact_hash,
    ), level_counts, occupancies, keys


def _resource_check(tree: FMMTree, schema: FMMHierarchySchemaV1,
                    coefficient_count: int) -> int:
    n, depth, cells = len(tree.positions), tree.depth, len(tree.cells)
    if not 1 <= n <= schema.max_particles:
        _fail("LAY014", "particle resource bound exceeded")
    if not 0 <= depth <= schema.max_depth:
        _fail("LAY014", "depth resource bound exceeded")
    if not 1 <= cells <= schema.max_cells or cells > _I32_MAX:
        _fail("LAY014", "cell resource bound exceeded")
    if not 1 <= coefficient_count <= schema.max_coefficients:
        _fail("LAY014", "coefficient metadata resource bound exceeded")
    # Exact bounded metadata for the next upward slice: one leaf-particle lane and
    # one child-parent lane per coefficient. No arithmetic is performed here.
    estimate = _checked_add(_checked_mul(n, coefficient_count),
                            _checked_mul(cells - 1, coefficient_count))
    if estimate > schema.max_scalar_contributions:
        _fail("LAY014", "scalar contribution resource bound exceeded")
    return estimate


def reconstruct_fmm_csr_v1(
    tree: object,
    *,
    coefficient_count: object,
    max_particles: object = DEFAULT_MAX_PARTICLES,
    max_depth: object = DEFAULT_MAX_DEPTH,
    max_cells: object = DEFAULT_MAX_CELLS,
    max_coefficients: object = DEFAULT_MAX_COEFFICIENTS,
    max_scalar_contributions: object = DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
    inject_failure_at: object = None,
) -> FMMCSRReconstructionV1:
    """Atomically reconstruct exact hierarchy CSR evidence from one real tree."""
    particles_bound = _exact_int("max_particles", max_particles, zero=False,
                                 ceiling=DEFAULT_MAX_PARTICLES)
    depth_bound = _exact_int("max_depth", max_depth, zero=True, ceiling=DEFAULT_MAX_DEPTH)
    cells_bound = _exact_int("max_cells", max_cells, zero=False, ceiling=DEFAULT_MAX_CELLS)
    coefficients_bound = _exact_int("max_coefficients", max_coefficients, zero=False,
                                    ceiling=DEFAULT_MAX_COEFFICIENTS)
    contributions_bound = _exact_int(
        "max_scalar_contributions", max_scalar_contributions, zero=False,
        ceiling=DEFAULT_MAX_SCALAR_CONTRIBUTIONS)
    coefficient = _exact_int("coefficient_count", coefficient_count, zero=False,
                             ceiling=DEFAULT_MAX_COEFFICIENTS)
    schema = _schema(particles_bound, depth_bound, cells_bound,
                     coefficients_bound, contributions_bound)
    _inject("after_schema", inject_failure_at)
    exact_tree = _canonical_tree(tree)
    _inject("after_source", inject_failure_at)
    estimate = _resource_check(exact_tree, schema, coefficient)
    artifact, level_counts, occupancies, keys = _build_candidate_artifact(exact_tree, schema)
    _inject("after_arrays", inject_failure_at)
    _inject("after_hash", inject_failure_at)
    evidence = FMMCSREvidenceV1(
        keys, level_counts, occupancies, coefficient, estimate,
        artifact.source_tree_sha256, artifact.layout_schema_sha256, artifact.artifact_sha256,
        False, False, False, False, None,
    )
    _inject("before_result", inject_failure_at)
    return FMMCSRReconstructionV1(schema, artifact, evidence)


def _exact_schema(value: object) -> FMMHierarchySchemaV1:
    if type(value) is not FMMHierarchySchemaV1:
        _fail("LAY015", "candidate schema must be exact FMMHierarchySchemaV1")
    integer_fields = (
        value.version, value.max_particles, value.max_depth, value.max_cells,
        value.max_coefficients, value.max_scalar_contributions,
    )
    if any(type(item) is not int for item in integer_fields):
        _fail("LAY015", "candidate hierarchy schema integer fields must be exact")
    if (not 1 <= value.max_particles <= DEFAULT_MAX_PARTICLES or
            not 0 <= value.max_depth <= DEFAULT_MAX_DEPTH or
            not 1 <= value.max_cells <= DEFAULT_MAX_CELLS or
            not 1 <= value.max_coefficients <= DEFAULT_MAX_COEFFICIENTS or
            not 1 <= value.max_scalar_contributions <= DEFAULT_MAX_SCALAR_CONTRIBUTIONS):
        _fail("LAY015", "candidate hierarchy schema bounds are malformed")
    expected = _schema(value.max_particles, value.max_depth, value.max_cells,
                       value.max_coefficients, value.max_scalar_contributions)
    if value != expected:
        _fail("LAY015", "candidate hierarchy schema is malformed")
    return value


def _exact_candidate_records(artifact: FMMCSRArtifactV1, evidence: FMMCSREvidenceV1) -> None:
    if any(type(getattr(artifact, name)) is not int for name in (
            "particle_count", "depth", "cell_count", "leaf_count")):
        _fail("LAY015", "candidate artifact dimensions must be exact ints")
    if any(type(getattr(artifact, name)) is not bytes for name in (
            "level_offsets_le", "cell_morton_le", "parent_i32_le", "child_offsets_le",
            "children_u32_le", "cell_center_f64_le", "half_width_f64_le",
            "leaf_particle_offsets_le", "leaf_particles_u32_le",
            "physical_to_logical_particle_le", "logical_to_physical_particle_le")):
        _fail("LAY015", "candidate artifact arrays must be exact bytes")
    if any(type(getattr(artifact, name)) is not str for name in (
            "source_tree_sha256", "layout_schema_sha256", "artifact_sha256")):
        _fail("LAY015", "candidate artifact hashes must be exact strings")
    if (type(evidence.source_cell_keys) is not tuple or
            any(type(key) is not tuple or len(key) != 2 or
                any(type(value) is not int for value in key)
                for key in evidence.source_cell_keys) or
            type(evidence.level_cell_counts) is not tuple or
            type(evidence.internal_occupancies) is not tuple or
            any(type(value) is not int for value in
                evidence.level_cell_counts + evidence.internal_occupancies) or
            type(evidence.coefficient_count) is not int or
            type(evidence.scalar_contribution_estimate) is not int or
            any(type(getattr(evidence, name)) is not str for name in (
                "source_tree_sha256", "layout_schema_sha256", "artifact_sha256")) or
            any(type(getattr(evidence, name)) is not bool for name in (
                "dynamic_sparse_allocation", "adaptive_mesh_refinement", "traversal",
                "native_execution")) or evidence.performance_claim is not None):
        _fail("LAY015", "candidate evidence fields must have exact frozen shapes")


def _independent_expected(tree: FMMTree, schema: FMMHierarchySchemaV1
                         ) -> tuple[dict[str, bytes], tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...], str, str, str]:
    """Validator-owned reconstruction; never calls the candidate builder."""
    arrays, counts, occupancies, keys = _source_arrays(tree)
    source_hash = _source_hash(tree)
    schema_hash = _schema_hash(schema)
    metadata = (len(tree.positions), tree.depth, len(tree.cells), len(tree.leaves))
    artifact_hash = _artifact_hash(metadata, source_hash, schema_hash, arrays)
    return arrays, counts, occupancies, keys, source_hash, schema_hash, artifact_hash


def validate_fmm_csr_v1(tree: object, candidate: object) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Independently rebuild from ``tree`` and reject any candidate-array drift."""
    try:
        exact_tree = _canonical_tree(tree)
        if type(candidate) is not FMMCSRReconstructionV1:
            _fail("LAY015", "candidate must be exact FMMCSRReconstructionV1")
        schema = _exact_schema(candidate.schema)
        if type(candidate.artifact) is not FMMCSRArtifactV1 or type(candidate.evidence) is not FMMCSREvidenceV1:
            _fail("LAY015", "candidate artifact and evidence records must be exact")
        _exact_candidate_records(candidate.artifact, candidate.evidence)
        coefficient = candidate.evidence.coefficient_count
        if type(coefficient) is not int:
            _fail("LAY015", "candidate coefficient metadata is malformed")
        estimate = _resource_check(exact_tree, schema, coefficient)
        arrays, counts, occupancies, keys, source_hash, schema_hash, artifact_hash = (
            _independent_expected(exact_tree, schema))
        artifact = candidate.artifact
        expected_metadata = (len(exact_tree.positions), exact_tree.depth,
                             len(exact_tree.cells), len(exact_tree.leaves))
        if tuple(getattr(artifact, name) for name in (
                "particle_count", "depth", "cell_count", "leaf_count")) != expected_metadata:
            _fail("LAY015", "candidate hierarchy dimensions are stale")
        array_names = (
            "level_offsets_le", "cell_morton_le", "parent_i32_le", "child_offsets_le",
            "children_u32_le", "cell_center_f64_le", "half_width_f64_le",
            "leaf_particle_offsets_le", "leaf_particles_u32_le",
            "physical_to_logical_particle_le", "logical_to_physical_particle_le",
        )
        if any(type(getattr(artifact, name)) is not bytes or
               getattr(artifact, name) != arrays[name] for name in array_names):
            _fail("LAY015", "candidate CSR bytes disagree with independent reconstruction")
        if (artifact.source_tree_sha256 != source_hash or
                artifact.layout_schema_sha256 != schema_hash or
                artifact.artifact_sha256 != artifact_hash or
                any(type(value) is not str or not _SHA256.fullmatch(value) for value in (
                    artifact.source_tree_sha256, artifact.layout_schema_sha256,
                    artifact.artifact_sha256))):
            _fail("LAY015", "candidate hashes are stale or malformed")
        expected_evidence = FMMCSREvidenceV1(
            keys, counts, occupancies, coefficient, estimate, source_hash, schema_hash,
            artifact_hash, False, False, False, False, None)
        if candidate.evidence != expected_evidence:
            _fail("LAY015", "candidate evidence disagrees with independent reconstruction")
        return ()
    except LayoutFMMCSRErrorV1 as exc:
        return exc.diagnostics
    except Exception:
        return (LayoutIRDiagnosticV1("LAY015", "independent CSR validation failed closed"),)


__all__ = (
    "DEFAULT_MAX_CELLS", "DEFAULT_MAX_COEFFICIENTS", "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_PARTICLES", "DEFAULT_MAX_SCALAR_CONTRIBUTIONS",
    "FMMCSRArtifactV1", "FMMCSREvidenceV1", "FMMCSRReconstructionV1",
    "FMMHierarchySchemaV1", "LayoutFMMCSRErrorV1", "reconstruct_fmm_csr_v1",
    "validate_fmm_csr_v1",
)
