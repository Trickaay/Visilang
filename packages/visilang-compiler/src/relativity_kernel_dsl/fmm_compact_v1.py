"""Private headless tracer from an immutable FMMTree through Compact-v1.

This is evidence plumbing only.  It is not production FMM migration, residency,
indirect dispatch, asynchronous execution, a native backend, or a performance
implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
import struct
from typing import Iterable

import numpy as np

from relativity_lpb import NBodyState
from relativity_lpb.fmm import FMMCell, FMMTree, build_fmm_tree

from .compact_runtime import CompactBuffer, execute_compact_v1
from .compact_v1 import compile_compact_v1, seal_compact_v1_artifact


DEFAULT_MAX_CANDIDATES = 262_144

_CANONICAL_SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""


class FMMTracerError(RuntimeError):
    """The private FMM/Compact evidence contract failed closed."""


_TREE_INTEGRITY_SCHEMA = "relativity.fmm-tree-integrity/v1"


@dataclass(frozen=True, slots=True)
class FMMTreeIntegrity:
    """Unkeyed substitution-integrity seal for a separately trusted FMM tree.

    This record detects substitution relative to the tree that a trusted caller
    sealed.  It is neither historical provenance nor cryptographic
    authentication; both claim fields are therefore exactly false.
    """

    schema: str
    positions_sha256: str
    positions_dtype: str
    positions_shape: tuple[int, ...]
    masses_sha256: str
    masses_dtype: str
    masses_shape: tuple[int, ...]
    fixed_sha256: str
    fixed_dtype: str
    fixed_shape: tuple[int, ...]
    structural_sha256: str
    provenance_authenticated: bool
    cryptographically_authenticated: bool

    def __post_init__(self) -> None:
        if type(self) is not FMMTreeIntegrity:
            raise TypeError("FMMTreeIntegrity subclasses are unsupported")
        if self.schema != _TREE_INTEGRITY_SCHEMA:
            raise TypeError("tree integrity schema is not exact")
        digests = (
            self.positions_sha256, self.masses_sha256, self.fixed_sha256,
            self.structural_sha256,
        )
        if any(
            type(value) is not str or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in digests
        ):
            raise TypeError("tree integrity digests must be lowercase SHA-256")
        if any(type(value) is not str or not value for value in (
            self.positions_dtype, self.masses_dtype, self.fixed_dtype,
        )):
            raise TypeError("tree integrity dtypes must be exact nonempty strings")
        if any(
            type(shape) is not tuple
            or any(type(dimension) is not int or dimension < 0 for dimension in shape)
            for shape in (self.positions_shape, self.masses_shape, self.fixed_shape)
        ):
            raise TypeError("tree integrity shapes must be exact nonnegative tuples")
        if (
            self.provenance_authenticated is not False
            or self.cryptographically_authenticated is not False
        ):
            raise TypeError("unkeyed tree integrity cannot claim provenance or authentication")


@dataclass(frozen=True, slots=True)
class FMMLeafOccupancy:
    morton: int
    occupancy: int

    def __post_init__(self) -> None:
        if type(self) is not FMMLeafOccupancy:
            raise TypeError("FMMLeafOccupancy subclasses are unsupported")
        if type(self.morton) is not int or self.morton < 0:
            raise TypeError("morton must be an exact nonnegative int")
        if type(self.occupancy) is not int or self.occupancy <= 0:
            raise TypeError("occupancy must be an exact positive int")


@dataclass(frozen=True, slots=True)
class FMMCompactTrace:
    level: int
    candidate_count: int
    result_count: int
    records: tuple[FMMLeafOccupancy, ...]
    events: tuple[str, ...]
    production_fmm_migration: bool
    performance_claim: None

    def __post_init__(self) -> None:
        if type(self) is not FMMCompactTrace:
            raise TypeError("FMMCompactTrace subclasses are unsupported")
        if type(self.level) is not int or self.level < 0:
            raise TypeError("level must be an exact nonnegative int")
        if type(self.candidate_count) is not int or self.candidate_count != 8 ** self.level:
            raise TypeError("candidate_count must be the exact dense Morton range size")
        if type(self.result_count) is not int or self.result_count != len(self.records):
            raise TypeError("result_count must exactly match records")
        if type(self.records) is not tuple or any(type(row) is not FMMLeafOccupancy for row in self.records):
            raise TypeError("records must be an exact tuple of FMMLeafOccupancy")
        if type(self.events) is not tuple or self.events != (
            "dispatch-start", "dispatch-complete", "read-count", "gather-complete",
        ):
            raise TypeError("events must prove completed dispatch, count, then gather")
        if self.production_fmm_migration is not False or self.performance_claim is not None:
            raise TypeError("the private tracer cannot claim production migration or performance")


class _WordBuffer:
    __slots__ = ("data",)

    def __init__(self, values: Iterable[int]) -> None:
        words = tuple(values)
        self.data = bytearray(struct.pack(f"<{len(words)}I", *words)) if words else bytearray()


class RecordingFMMCompactAdapter:
    """Synchronous independent CPU Compact adapter with explicit gather ordering."""

    def __init__(self) -> None:
        self._events: list[str] = []
        self._dispatch_completed = False
        self._count_completed = False

    @property
    def events(self) -> tuple[str, ...]:
        return tuple(self._events)

    def dispatch(self, storage_buffers, uniform_bytes: bytes, groups) -> None:
        if self._dispatch_completed or self._count_completed or self._events:
            raise FMMTracerError("adapter instances are single-use")
        ordered = tuple(storage_buffers)
        if len(ordered) != 4 or bytes(uniform_bytes).__len__() != 4 or tuple(groups) != (1, 1, 1):
            raise FMMTracerError("malformed Compact dispatch plan")
        selector, output, candidates, result_count = ordered
        count = struct.unpack("<I", bytes(uniform_bytes))[0]
        self._events.append("dispatch-start")
        emitted = 0
        for index in range(count):
            selected = struct.unpack_from("<I", selector.data, index * 4)[0]
            if selected != 0:
                candidate = struct.unpack_from("<I", candidates.data, index * 4)[0]
                struct.pack_into("<I", output.data, emitted * 4, candidate)
                emitted += 1
        struct.pack_into("<I", result_count.data, 0, emitted)
        self._dispatch_completed = True
        self._events.append("dispatch-complete")

    def read_u32(self, buffer) -> int:
        if not self._dispatch_completed or self._count_completed:
            raise FMMTracerError("count read requires exactly one completed dispatch")
        value = struct.unpack_from("<I", buffer.data, 0)[0]
        self._count_completed = True
        self._events.append("read-count")
        return value

    def gather_u32(self, buffer, count: int) -> tuple[int, ...]:
        if not self._count_completed:
            raise FMMTracerError("gather requires count completion")
        if type(count) is not int or count < 0:
            raise FMMTracerError("gather count must be an exact nonnegative int")
        try:
            values = struct.unpack_from(f"<{count}I", buffer.data) if count else ()
        except Exception as exc:
            raise FMMTracerError("malformed compact output buffer") from exc
        self._events.append("gather-complete")
        return tuple(values)


def _candidate_count(depth: object, max_candidates: object) -> int:
    if type(max_candidates) is not int or max_candidates <= 0:
        raise ValueError("max_candidates must be an exact positive int")
    if max_candidates > 0xFFFFFFFF:
        raise ValueError("max_candidates must fit the Compact-v1 u32 count")
    if type(depth) is not int or depth < 0:
        raise FMMTracerError("tree depth must be an exact nonnegative int")
    largest_depth = 0
    capacity = 1
    while capacity <= max_candidates // 8:
        capacity *= 8
        largest_depth += 1
    if depth > largest_depth:
        raise FMMTracerError("tree depth exceeds the explicit dense Morton candidate limit")
    count = 8 ** depth
    if count > max_candidates:
        raise FMMTracerError("dense Morton candidate limit exceeded")
    return count


def _is_hard_array(array: object) -> bool:
    """Recognize the bytes-owned immutable array representation used by LPB FMM."""
    if type(array) is not np.ndarray or array.flags.writeable or array.flags.owndata:
        return False
    owner = array
    seen: set[int] = set()
    while type(owner) is np.ndarray:
        if id(owner) in seen or owner.flags.writeable or owner.flags.owndata:
            return False
        seen.add(id(owner))
        base = owner.base
        if type(base) is bytes:
            return True
        if type(base) is not np.ndarray:
            return False
        owner = base
    return False


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _integrity_array_record(array: object, label: str) -> tuple[str, str, tuple[int, ...]]:
    if type(array) is not np.ndarray or not array.flags.c_contiguous or not _is_hard_array(array):
        raise FMMTracerError(f"FMMTree integrity {label} array is not exact hard immutable storage")
    return _sha256(array.tobytes(order="C")), array.dtype.str, tuple(array.shape)


def _exact_int_tuple(value: object, label: str) -> list[int]:
    if type(value) is not tuple or any(type(item) is not int for item in value):
        raise FMMTracerError(f"FMMTree integrity {label} is malformed")
    return list(value)


def _cell_integrity_record(cell: object) -> list[object]:
    if type(cell) is not FMMCell:
        raise FMMTracerError("FMMTree integrity cell record is malformed")
    coordinates = _exact_int_tuple(cell.coordinates, "cell coordinates")
    particles = _exact_int_tuple(cell.particles, "cell particles")
    if type(cell.children) is not tuple:
        raise FMMTracerError("FMMTree integrity cell children are malformed")
    children: list[list[int]] = []
    for child in cell.children:
        children.append(_exact_int_tuple(child, "cell child key"))
    if cell.parent is None:
        parent = None
    else:
        parent = _exact_int_tuple(cell.parent, "cell parent key")
    if (
        type(cell.level) is not int or type(cell.morton) is not int
        or type(cell.half_width) is not float
    ):
        raise FMMTracerError("FMMTree integrity cell scalar fields are malformed")
    center_sha, center_dtype, center_shape = _integrity_array_record(cell.center, "cell center")
    return [
        cell.level, cell.morton, coordinates,
        [center_sha, center_dtype, list(center_shape)],
        cell.half_width.hex(), particles, parent, children,
    ]


def _structural_integrity_sha256(tree: FMMTree) -> str:
    if (
        type(tree.root_center) is not tuple or len(tree.root_center) != 3
        or any(type(value) is not float for value in tree.root_center)
        or type(tree.root_half_width) is not float
        or type(tree.depth) is not int
        or type(tree.bucket_capacity) is not int
        or type(tree.max_depth) is not int
        or type(tree.cells) is not tuple
        or type(tree.leaves) is not tuple
    ):
        raise FMMTracerError("FMMTree integrity structural fields are malformed")
    record = [
        _TREE_INTEGRITY_SCHEMA,
        [value.hex() for value in tree.root_center],
        tree.root_half_width.hex(), tree.depth, tree.bucket_capacity, tree.max_depth,
        _exact_int_tuple(tree.permutation, "permutation"),
        _exact_int_tuple(tree.inverse_permutation, "inverse permutation"),
        [_cell_integrity_record(cell) for cell in tree.cells],
        [_cell_integrity_record(leaf) for leaf in tree.leaves],
    ]
    try:
        canonical = json.dumps(
            record, ensure_ascii=True, allow_nan=False, separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise FMMTracerError("FMMTree integrity structural serialization failed") from exc
    return _sha256(canonical)


def seal_fmm_tree_integrity(tree: object) -> FMMTreeIntegrity:
    """Seal a trusted original tree for later unkeyed substitution detection."""
    if type(tree) is not FMMTree:
        raise TypeError("tree must be an exact immutable FMMTree")
    positions = _integrity_array_record(tree.positions, "positions")
    masses = _integrity_array_record(tree.masses, "masses")
    fixed = _integrity_array_record(tree.fixed, "fixed")
    return FMMTreeIntegrity(
        schema=_TREE_INTEGRITY_SCHEMA,
        positions_sha256=positions[0], positions_dtype=positions[1], positions_shape=positions[2],
        masses_sha256=masses[0], masses_dtype=masses[1], masses_shape=masses[2],
        fixed_sha256=fixed[0], fixed_dtype=fixed[1], fixed_shape=fixed[2],
        structural_sha256=_structural_integrity_sha256(tree),
        provenance_authenticated=False,
        cryptographically_authenticated=False,
    )


def _validate_tree_integrity(tree: object, tree_integrity: object) -> None:
    if type(tree_integrity) is not FMMTreeIntegrity:
        raise TypeError("tree_integrity must be an exact immutable FMMTreeIntegrity")
    if type(tree) is not FMMTree:
        raise TypeError("tree must be an exact immutable FMMTree")
    try:
        observed = seal_fmm_tree_integrity(tree)
    except (TypeError, FMMTracerError) as exc:
        raise FMMTracerError("FMMTree integrity validation failed") from exc
    if observed != tree_integrity:
        raise FMMTracerError("FMMTree integrity mismatch")


def _array_matches(actual: object, expected: np.ndarray) -> bool:
    return (
        _is_hard_array(actual)
        and actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and actual.strides == expected.strides
        and actual.flags.c_contiguous
        and actual.tobytes(order="C") == expected.tobytes(order="C")
    )


def _float_matches(actual: object, expected: float) -> bool:
    return type(actual) is float and struct.pack("<d", actual) == struct.pack("<d", expected)


def _cell_matches(actual: object, expected: FMMCell) -> bool:
    if type(actual) is not FMMCell:
        return False
    if (
        type(actual.level) is not int
        or type(actual.morton) is not int
        or type(actual.coordinates) is not tuple
        or len(actual.coordinates) != 3
        or any(type(value) is not int for value in actual.coordinates)
        or type(actual.half_width) is not float
        or type(actual.particles) is not tuple
        or any(type(value) is not int for value in actual.particles)
        or type(actual.children) is not tuple
        or any(
            type(key) is not tuple or len(key) != 2
            or any(type(value) is not int for value in key)
            for key in actual.children
        )
        or (
            actual.parent is not None
            and (
                type(actual.parent) is not tuple or len(actual.parent) != 2
                or any(type(value) is not int for value in actual.parent)
            )
        )
    ):
        return False
    return (
        actual.level == expected.level
        and actual.morton == expected.morton
        and actual.coordinates == expected.coordinates
        and _array_matches(actual.center, expected.center)
        and _float_matches(actual.half_width, expected.half_width)
        and actual.particles == expected.particles
        and actual.parent == expected.parent
        and actual.children == expected.children
    )


def _arrays_do_not_alias(arrays: tuple[np.ndarray, ...]) -> bool:
    try:
        ranges = sorted(
            (int(array.__array_interface__["data"][0]),
             int(array.__array_interface__["data"][0]) + array.nbytes)
            for array in arrays
        )
        return all(left_end <= right_start
                   for (_, left_end), (right_start, _) in zip(ranges, ranges[1:]))
    except Exception:
        return False


def _validate_tree(tree: object, max_candidates: object) -> tuple[FMMTree, int, tuple[int, ...]]:
    if type(tree) is not FMMTree:
        raise TypeError("tree must be an exact immutable FMMTree")
    candidate_count = _candidate_count(tree.depth, max_candidates)
    if (
        type(tree.bucket_capacity) is not int or tree.bucket_capacity <= 0
        or type(tree.max_depth) is not int or tree.max_depth < 0
        or type(tree.root_center) is not tuple or len(tree.root_center) != 3
        or any(type(value) is not float for value in tree.root_center)
        or type(tree.root_half_width) is not float
        or type(tree.permutation) is not tuple
        or type(tree.inverse_permutation) is not tuple
        or type(tree.cells) is not tuple
        or type(tree.leaves) is not tuple
    ):
        raise FMMTracerError("FMMTree scalar and structural records are malformed")

    positions_shape = getattr(tree.positions, "shape", None)
    particle_count = positions_shape[0] if type(positions_shape) is tuple and len(positions_shape) == 2 else -1
    scientific_contract = (
        (tree.positions, np.dtype(np.float64), (particle_count, 3)),
        (tree.masses, np.dtype(np.float64), (particle_count,)),
        (tree.fixed, np.dtype(np.bool_), (particle_count,)),
    )
    if particle_count <= 0 or any(
        type(array) is not np.ndarray
        or array.dtype != dtype
        or array.shape != shape
        or not array.flags.c_contiguous
        or not _is_hard_array(array)
        for array, dtype, shape in scientific_contract
    ):
        raise FMMTracerError(
            "FMMTree scientific arrays violate the exact hard-immutable array contract"
        )
    scientific_arrays = (tree.positions, tree.masses, tree.fixed)
    if not _arrays_do_not_alias(scientific_arrays):
        raise FMMTracerError("FMMTree scientific arrays must not alias")

    memberships: list[int] = []
    previous = -1
    if not tree.leaves:
        raise FMMTracerError("FMMTree leaves must have positive occupancy")
    for leaf in tree.leaves:
        if type(leaf) is not FMMCell:
            raise FMMTracerError("FMMTree leaves must contain exact FMMCell records")
        if type(leaf.level) is not int or leaf.level != tree.depth:
            raise FMMTracerError("FMMTree leaf level must equal tree depth")
        if type(leaf.morton) is not int or not 0 <= leaf.morton < candidate_count:
            raise FMMTracerError("FMMTree leaf Morton ID is out of range")
        if leaf.morton == previous:
            raise FMMTracerError("FMMTree has a duplicate leaf Morton ID")
        if leaf.morton < previous:
            raise FMMTracerError("FMMTree leaves must be strictly Morton sorted")
        if type(leaf.particles) is not tuple or not leaf.particles:
            raise FMMTracerError("FMMTree leaf occupancy must be positive")
        memberships.extend(leaf.particles)
        previous = leaf.morton
    if (
        any(type(particle) is not int or not 0 <= particle < particle_count
            for particle in memberships)
        or len(memberships) != particle_count
        or sorted(memberships) != list(range(particle_count))
    ):
        raise FMMTracerError(
            "FMMTree leaf particle membership must partition every particle exactly once"
        )

    try:
        state = NBodyState(
            tree.positions, np.zeros_like(tree.positions), tree.masses, tree.fixed,
        )
        canonical = build_fmm_tree(
            state, bucket_capacity=tree.bucket_capacity, max_depth=tree.max_depth,
        )[0]
    except Exception as exc:
        raise FMMTracerError("FMMTree canonical reconstruction failed") from exc

    if not all(
        _array_matches(actual, expected)
        for actual, expected in zip(scientific_arrays, (
            canonical.positions, canonical.masses, canonical.fixed,
        ), strict=True)
    ):
        raise FMMTracerError("FMMTree scientific arrays disagree with canonical reconstruction")
    if (
        any(not _float_matches(actual, expected)
            for actual, expected in zip(tree.root_center, canonical.root_center, strict=True))
        or not _float_matches(tree.root_half_width, canonical.root_half_width)
        or tree.depth != canonical.depth
        or tree.bucket_capacity != canonical.bucket_capacity
        or tree.max_depth != canonical.max_depth
    ):
        raise FMMTracerError("FMMTree root geometry, depth, or build parameters disagree")

    expected_indices = tuple(range(particle_count))
    if (
        any(type(value) is not int for value in tree.permutation)
        or any(type(value) is not int for value in tree.inverse_permutation)
        or tuple(sorted(tree.permutation)) != expected_indices
        or tuple(sorted(tree.inverse_permutation)) != expected_indices
        or any(tree.inverse_permutation[particle] != rank
               for rank, particle in enumerate(tree.permutation))
        or tree.permutation != canonical.permutation
        or tree.inverse_permutation != canonical.inverse_permutation
    ):
        raise FMMTracerError("FMMTree permutation and inverse must be the exact canonical bijection")

    if len(tree.cells) != len(canonical.cells) or len(tree.leaves) != len(canonical.leaves):
        raise FMMTracerError("FMMTree cells and leaves disagree with canonical reconstruction")
    if any(not _cell_matches(actual, expected)
           for actual, expected in zip(tree.cells, canonical.cells, strict=True)):
        raise FMMTracerError("FMMTree cell topology or geometry disagrees with canonical reconstruction")

    cell_index = {cell.key: index for index, cell in enumerate(tree.cells)}
    for actual, expected in zip(tree.leaves, canonical.leaves, strict=True):
        index = cell_index.get(expected.key)
        if (
            index is None
            or actual is not tree.cells[index]
            or not _cell_matches(actual, expected)
        ):
            raise FMMTracerError("FMMTree leaves must be the exact ordered canonical cell identities")

    all_arrays = (*scientific_arrays, *(cell.center for cell in tree.cells))
    if not _arrays_do_not_alias(all_arrays):
        raise FMMTracerError("FMMTree hard arrays must not alias")
    memberships = tuple(particle for leaf in tree.leaves for particle in leaf.particles)
    if len(memberships) != particle_count or tuple(sorted(memberships)) != expected_indices:
        raise FMMTracerError("FMMTree leaf particle membership must partition every particle exactly once")
    return tree, candidate_count, tuple(cell.morton for cell in tree.leaves)


def _allocate_words(values: Iterable[int]) -> _WordBuffer:
    return _WordBuffer(values)


def trace_fmm_leaf_occupancy(
    tree: object,
    *,
    tree_integrity: object,
    workdir: str | Path,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    adapter: RecordingFMMCompactAdapter | None = None,
) -> FMMCompactTrace:
    """Compact dense Morton occupancy and gather exact occupied FMM leaves.

    The mandatory separately supplied unkeyed integrity seal is checked before
    canonical reconstruction, compilation, or any candidate/occupancy allocation.
    It detects substitution only; it does not authenticate provenance.
    """
    _validate_tree_integrity(tree, tree_integrity)
    exact_tree, candidate_count, expected_ids = _validate_tree(tree, max_candidates)

    occupancies = [0] * candidate_count
    for leaf in exact_tree.leaves:
        occupancies[leaf.morton] = len(leaf.particles)
    if any(value <= 0 for value in (occupancies[morton] for morton in expected_ids)):
        raise FMMTracerError("leaf occupancy must be positive")

    artifact = compile_compact_v1(
        _CANONICAL_SOURCE,
        source_id="compact/fmm-leaf-active-cells-v1.rfrk",
        workdir=Path(workdir),
    )
    integrity = seal_compact_v1_artifact(artifact)
    candidate_handle = _allocate_words(range(candidate_count))
    selector_handle = _allocate_words(occupancies)
    output_handle = _allocate_words([0] * candidate_count)
    count_handle = _allocate_words([0])
    buffers = (
        CompactBuffer(candidate_handle, candidate_count * 4, "fmm-candidates"),
        CompactBuffer(selector_handle, candidate_count * 4, "fmm-occupancy"),
        CompactBuffer(output_handle, candidate_count * 4, "fmm-active-ids"),
        CompactBuffer(count_handle, 4, "fmm-active-count"),
    )
    recording = RecordingFMMCompactAdapter() if adapter is None else adapter
    execution = execute_compact_v1(
        artifact, candidate_count, *buffers, recording, integrity=integrity,
    )
    if execution.result_count != len(exact_tree.leaves):
        raise FMMTracerError("Compact result count mismatch")

    gather = getattr(recording, "gather_u32", None)
    if not callable(gather):
        raise FMMTracerError("adapter must provide a completed separate gather_u32")
    observed = gather(output_handle, execution.result_count)
    if (type(observed) is not tuple or len(observed) != execution.result_count
            or any(type(value) is not int or not 0 <= value < candidate_count for value in observed)):
        raise FMMTracerError("malformed compact output")
    if observed != expected_ids:
        raise FMMTracerError("malformed compact output: leaf IDs disagree with FMMTree")

    records = tuple(FMMLeafOccupancy(morton, occupancies[morton]) for morton in observed)
    if (len({record.morton for record in records}) != len(exact_tree.leaves)
            or any(record.occupancy <= 0 for record in records)
            or sum(record.occupancy for record in records) != len(exact_tree.positions)):
        raise FMMTracerError("gathered leaf occupancy evidence is inconsistent")
    events = getattr(recording, "events", None)
    if type(events) is not tuple:
        raise FMMTracerError("recording adapter events are malformed")
    return FMMCompactTrace(
        level=exact_tree.depth,
        candidate_count=candidate_count,
        result_count=execution.result_count,
        records=records,
        events=events,
        production_fmm_migration=False,
        performance_claim=None,
    )


__all__ = (
    "DEFAULT_MAX_CANDIDATES", "FMMCompactTrace", "FMMLeafOccupancy", "FMMTracerError",
    "FMMTreeIntegrity", "RecordingFMMCompactAdapter", "seal_fmm_tree_integrity",
    "trace_fmm_leaf_occupancy",
)
