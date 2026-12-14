"""LayoutIR-v1 Slice 11 CSR-only binary64 FMM upward evidence.

The candidate consumes a validated Slice-10 artifact and, after validation, uses
only its little-endian CSR/geometry bytes plus immutable scientific arrays.
Independent direct and legacy FMM comparisons are separate seams.  This is a
headless upward-pass contract, not a full solve, evaluation, native, or
performance implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from math import comb
import re
import struct

import numpy as np

from relativity_lpb.fmm import FMMTree, multi_indices
from .fmm_compact_v1 import seal_fmm_tree_integrity
from .fmm_segmented_reduce_contract_v1 import trace_fmm_p2m_m2m_segmented_reduce
from .layout_fmm_csr_v1 import (
    DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
    FMMCSRReconstructionV1,
    validate_fmm_csr_v1,
)
from .layout_ir_v1 import LayoutIRDiagnosticV1
from .segmented_reduce_oracle import (
    SegmentedReduceOracleEvidence,
    SegmentedReduceOracleInput,
    segmented_reduce_binary64_oracle,
)

MultiIndex = tuple[int, int, int]
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True, slots=True)
class FMMUpwardInputV1:
    hierarchy_artifact_sha256: str
    source_tree_sha256: str
    positions_sha256: str
    masses_sha256: str
    order: int
    coefficient_abi: tuple[MultiIndex, ...]
    coefficient_count: int
    scalar_contribution_count: int


@dataclass(frozen=True, slots=True)
class FMMUpwardLevelV1:
    stage: str
    level: int
    segment_offsets_le: bytes
    source_indices_le: bytes
    contributions_le: bytes
    output_shape: tuple[int, int]
    output_le: bytes
    oracle_output_le: bytes
    input_sha256: str
    output_sha256: str
    oracle_sha256: str
    max_abs_error: float
    max_rel_error: float
    monopole_input_f64_le: bytes
    monopole_output_f64_le: bytes
    monopole_conserved: bool


@dataclass(frozen=True, slots=True)
class FMMUpwardEvidenceV1:
    hierarchy_artifact_sha256: str
    source_tree_sha256: str
    config_sha256: str
    stage_input_sha256: tuple[str, ...]
    stage_output_sha256: tuple[str, ...]
    stage_oracle_sha256: tuple[str, ...]
    max_abs_error: float
    max_rel_error: float
    root_monopole_f64_le: bytes
    mass_conserved_at_every_level: bool
    oracle_compared: bool
    segmented_reduce_contract_compared: bool
    current_fmm_compared: bool
    result_sha256: str
    full_fmm_solve: bool
    evaluation: bool
    native_execution: bool
    performance_claim: None


@dataclass(frozen=True, slots=True)
class FMMUpwardResultV1:
    inputs: FMMUpwardInputV1
    p2m: FMMUpwardLevelV1
    m2m_levels: tuple[FMMUpwardLevelV1, ...]
    root_output_le: bytes
    evidence: FMMUpwardEvidenceV1


class LayoutFMMUpwardErrorV1(ValueError):
    """Atomic Slice-11 failure with one closed diagnostic tuple."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _fail(code: str, message: str) -> None:
    raise LayoutFMMUpwardErrorV1((LayoutIRDiagnosticV1(code, message),))


def _inject(phase: str, requested: object) -> None:
    if requested is not None and type(requested) is not str:
        _fail("LAY999", "failure injection selector must be an exact string or None")
    if requested == phase:
        _fail("LAY999", f"injected atomic upward failure at {phase}")


def _u32(data: bytes) -> tuple[int, ...]:
    return tuple(value[0] for value in struct.iter_unpack("<I", data))


def _i32(data: bytes) -> tuple[int, ...]:
    return tuple(value[0] for value in struct.iter_unpack("<i", data))


def _f64(data: bytes) -> tuple[float, ...]:
    return tuple(value[0] for value in struct.iter_unpack("<d", data))


def _pack_u32(values: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}I", *values) if values else b""


def _pack_f64(values: tuple[float, ...]) -> bytes:
    return struct.pack(f"<{len(values)}d", *values) if values else b""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n"


def _hard_f64(name: str, value: object, shape: tuple[int, ...]) -> np.ndarray:
    if type(value) is not np.ndarray or value.dtype != np.dtype(np.float64) or value.shape != shape or not value.flags.c_contiguous:
        _fail("LAY013", f"{name} must be exact contiguous binary64 scientific input")
    if value.flags.writeable:
        _fail("LAY013", f"{name} must be hard immutable")
    try:
        value.flags.writeable = True
    except ValueError:
        pass
    else:
        value.flags.writeable = False
        _fail("LAY013", f"{name} must be hard immutable")
    if not np.isfinite(value).all():
        _fail("LAY015", f"{name} contains NaN or Inf")
    return value


def _canonical_abi(order: object, abi: object) -> tuple[MultiIndex, ...]:
    if type(order) is not int or order not in (1, 2, 3):
        _fail("LAY014", "order must be an exact int in {1,2,3}")
    expected = multi_indices(order)
    if type(abi) is not tuple or abi != expected or any(
        type(a) is not tuple or len(a) != 3 or any(type(v) is not int for v in a) for a in abi
    ):
        _fail("LAY015", "coefficient ABI/order disagrees with frozen FMM contract")
    if len(expected) != comb(order + 3, 3):
        _fail("LAY014", "exact total-degree coefficient count disagrees")
    return expected


def _leq(left: MultiIndex, right: MultiIndex) -> bool:
    return all(a <= b for a, b in zip(left, right, strict=True))


def _power(x: tuple[float, float, float], alpha: MultiIndex) -> float:
    return float(x[0] ** alpha[0] * x[1] ** alpha[1] * x[2] ** alpha[2])


def _translated(child: tuple[float, ...], delta: tuple[float, float, float], alpha: MultiIndex,
                abi: tuple[MultiIndex, ...], location: dict[MultiIndex, int]) -> float:
    total = 0.0
    for beta in abi:
        if _leq(beta, alpha):
            gamma = tuple(a - b for a, b in zip(alpha, beta, strict=True))
            factor = comb(alpha[0], beta[0]) * comb(alpha[1], beta[1]) * comb(alpha[2], beta[2])
            total += float(factor * _power(delta, gamma) * child[location[beta]])
    if not math.isfinite(total):
        _fail("LAY015", "M2M materialized NaN or Inf")
    return total


def _reduce(values: tuple[float, ...], offsets: tuple[int, ...]) -> tuple[float, ...]:
    try:
        evidence = segmented_reduce_binary64_oracle(SegmentedReduceOracleInput(
            len(values), len(offsets) - 1, values, offsets))
    except Exception as exc:
        raise LayoutFMMUpwardErrorV1((LayoutIRDiagnosticV1("LAY015", "segmented reducer failed closed"),)) from exc
    if (type(evidence) is not SegmentedReduceOracleEvidence or
            type(evidence.segment_sums) is not tuple or len(evidence.segment_sums) != len(offsets) - 1 or
            type(evidence.segment_sums_le) is not bytes or
            evidence.segment_sums_le != _pack_f64(evidence.segment_sums) or
            any(type(v) is not float or not math.isfinite(v) for v in evidence.segment_sums)):
        _fail("LAY015", "segmented reducer returned malformed binary64 evidence")
    return evidence.segment_sums


def _errors(actual: bytes, expected: bytes) -> tuple[float, float]:
    if len(actual) != len(expected) or len(actual) % 8:
        return math.inf, math.inf
    av, ev = _f64(actual), _f64(expected)
    maximum_abs = 0.0
    maximum_rel = 0.0
    for a, e in zip(av, ev, strict=True):
        d = abs(a - e)
        maximum_abs = max(maximum_abs, d)
        maximum_rel = max(maximum_rel, d / max(abs(e), np.finfo(np.float64).tiny))
    return maximum_abs, maximum_rel


def _stage(stage: str, level: int, offsets: tuple[int, ...], sources: tuple[int, ...],
           lanes: tuple[tuple[float, ...], ...], sums: tuple[tuple[float, ...], ...],
           oracle: bytes, monopole_input: float) -> FMMUpwardLevelV1:
    segments, coefficient_count = len(offsets) - 1, len(lanes)
    output = _pack_f64(tuple(sums[lane][segment] for segment in range(segments)
                             for lane in range(coefficient_count)))
    contributions = _pack_f64(tuple(v for lane in lanes for v in lane))
    input_bytes = _pack_u32(offsets) + _pack_u32(sources) + contributions
    maximum_abs, maximum_rel = _errors(output, oracle)
    monopole_output = sum(sums[0], 0.0) if sums else 0.0
    conserved = struct.pack("<d", monopole_input) == struct.pack("<d", monopole_output)
    return FMMUpwardLevelV1(
        stage, level, _pack_u32(offsets), _pack_u32(sources), contributions,
        (segments, coefficient_count), output, oracle, _sha(input_bytes), _sha(output),
        _sha(oracle), maximum_abs, maximum_rel, struct.pack("<d", monopole_input),
        struct.pack("<d", monopole_output), conserved,
    )


def _estimate(n: int, edges: int, abi: tuple[MultiIndex, ...]) -> int:
    translation_terms = sum(sum(_leq(beta, alpha) for beta in abi) for alpha in abi)
    return n * len(abi) + edges * len(abi) + edges * translation_terms


def _independent_upward_oracle(tree: FMMTree, order: int) -> tuple[bytes, tuple[bytes, ...]]:
    """Direct deterministic oracle; tree traversal is confined to this baseline."""
    abi = multi_indices(order)
    location = {a: i for i, a in enumerate(abi)}

    def oracle_power(vector: tuple[float, float, float], alpha: MultiIndex) -> float:
        value = 1.0
        for axis in range(3):
            value *= vector[axis] ** alpha[axis]
        return float(value)

    def oracle_translate(child: tuple[float, ...], delta: tuple[float, float, float],
                         alpha: MultiIndex) -> float:
        total = 0.0
        for beta in abi:
            if beta[0] <= alpha[0] and beta[1] <= alpha[1] and beta[2] <= alpha[2]:
                gamma = (alpha[0] - beta[0], alpha[1] - beta[1], alpha[2] - beta[2])
                factor = comb(alpha[0], beta[0]) * comb(alpha[1], beta[1]) * comb(alpha[2], beta[2])
                total += float(factor * oracle_power(delta, gamma) * child[location[beta]])
        if not math.isfinite(total):
            _fail("LAY015", "independent M2M oracle materialized NaN or Inf")
        return total

    moments: dict[tuple[int, int], tuple[float, ...]] = {}
    leaf_rows: list[tuple[float, ...]] = []
    for leaf in tree.leaves:
        row = []
        for alpha in abi:
            total = 0.0
            for particle in leaf.particles:
                d = tuple(float(leaf.center[i] - tree.positions[particle, i]) for i in range(3))
                total += float(tree.masses[particle] * oracle_power(d, alpha))
            row.append(total)
        moments[leaf.key] = tuple(row)
        leaf_rows.append(tuple(row))
    p2m = _pack_f64(tuple(v for row in leaf_rows for v in row))
    levels: list[bytes] = []
    by_key = {cell.key: cell for cell in tree.cells}
    for level in range(tree.depth - 1, -1, -1):
        rows: list[tuple[float, ...]] = []
        for parent in (cell for cell in tree.cells if cell.level == level):
            row = []
            for alpha in abi:
                total = 0.0
                for child_key in parent.children:
                    child = by_key[child_key]
                    delta = tuple(float(parent.center[i] - child.center[i]) for i in range(3))
                    total += oracle_translate(moments[child_key], delta, alpha)
                row.append(total)
            moments[parent.key] = tuple(row); rows.append(tuple(row))
        levels.append(_pack_f64(tuple(v for row in rows for v in row)))
    return p2m, tuple(levels)


def _candidate(tree: FMMTree, hierarchy: FMMCSRReconstructionV1, masses: np.ndarray,
               abi: tuple[MultiIndex, ...], oracle: tuple[bytes, tuple[bytes, ...]] | None
               ) -> tuple[FMMUpwardLevelV1, tuple[FMMUpwardLevelV1, ...]]:
    a = hierarchy.artifact
    level_offsets = _u32(a.level_offsets_le)
    child_offsets = _u32(a.child_offsets_le)
    children = _u32(a.children_u32_le)
    leaf_offsets = _u32(a.leaf_particle_offsets_le)
    physical_to_logical = _u32(a.physical_to_logical_particle_le)
    centers_flat = _f64(a.cell_center_f64_le)
    centers = tuple(tuple(centers_flat[3*i:3*i+3]) for i in range(a.cell_count))
    leaf_start = level_offsets[a.depth]
    location = {alpha: index for index, alpha in enumerate(abi)}
    moments: list[tuple[float, ...] | None] = [None] * a.cell_count

    p2m_lanes: list[tuple[float, ...]] = []
    p2m_sums: list[tuple[float, ...]] = []
    for alpha in abi:
        lane = tuple(float(masses[logical] * _power(tuple(
            centers[leaf_start + leaf][axis] - float(tree.positions[logical, axis]) for axis in range(3)), alpha))
            for leaf in range(a.leaf_count)
            for logical in physical_to_logical[leaf_offsets[leaf]:leaf_offsets[leaf + 1]])
        if any(not math.isfinite(v) for v in lane): _fail("LAY015", "P2M materialized NaN or Inf")
        p2m_lanes.append(lane); p2m_sums.append(_reduce(lane, leaf_offsets))
    p2m_oracle = oracle[0] if oracle is not None else _pack_f64(tuple(
        p2m_sums[l][s] for s in range(a.leaf_count) for l in range(len(abi))))
    p2m = _stage("P2M", a.depth, leaf_offsets, physical_to_logical,
                 tuple(p2m_lanes), tuple(p2m_sums), p2m_oracle, sum((float(v) for v in masses), 0.0))
    for leaf in range(a.leaf_count):
        moments[leaf_start + leaf] = tuple(p2m_sums[l][leaf] for l in range(len(abi)))

    stages: list[FMMUpwardLevelV1] = []
    for ordinal, level in enumerate(range(a.depth - 1, -1, -1)):
        start, stop = level_offsets[level], level_offsets[level + 1]
        offsets = [0]
        sources: list[int] = []
        for parent in range(start, stop):
            group = children[child_offsets[parent]:child_offsets[parent + 1]]
            sources.extend(group); offsets.append(len(sources))
        lanes: list[tuple[float, ...]] = []
        sums: list[tuple[float, ...]] = []
        for alpha in abi:
            values = []
            for child in sources:
                parent = _i32(a.parent_i32_le)[child]
                child_moments = moments[child]
                if child_moments is None or not start <= parent < stop:
                    _fail("LAY013", "M2M CSR parent/child level range is malformed")
                delta = tuple(centers[parent][i] - centers[child][i] for i in range(3))
                values.append(_translated(child_moments, delta, alpha, abi, location))
            lane = tuple(values); lanes.append(lane); sums.append(_reduce(lane, tuple(offsets)))
        expected = oracle[1][ordinal] if oracle is not None else _pack_f64(tuple(
            sums[l][s] for s in range(stop-start) for l in range(len(abi))))
        monopole_input = sum(float(moments[child][0]) for child in sources if moments[child] is not None)
        stage = _stage("M2M", level, tuple(offsets), tuple(sources), tuple(lanes), tuple(sums), expected, monopole_input)
        stages.append(stage)
        for local, parent in enumerate(range(start, stop)):
            moments[parent] = tuple(sums[l][local] for l in range(len(abi)))
    return p2m, tuple(stages)


def _config_hash(inputs: FMMUpwardInputV1) -> str:
    return _sha(_json({"artifact": inputs.hierarchy_artifact_sha256, "source": inputs.source_tree_sha256,
                       "positions": inputs.positions_sha256, "masses": inputs.masses_sha256,
                       "order": inputs.order, "abi": [list(v) for v in inputs.coefficient_abi],
                       "count": inputs.coefficient_count, "work": inputs.scalar_contribution_count}))


def _result_hash(inputs: FMMUpwardInputV1, stages: tuple[FMMUpwardLevelV1, ...], root: bytes) -> str:
    digest = hashlib.sha256(_json({"config": _config_hash(inputs), "stages": len(stages)}))
    for stage in stages:
        for payload in (stage.segment_offsets_le, stage.source_indices_le, stage.contributions_le,
                        stage.output_le, stage.oracle_output_le):
            digest.update(struct.pack("<Q", len(payload))); digest.update(payload)
    digest.update(root)
    return digest.hexdigest()


def _current_upward_outputs(tree: FMMTree, order: int) -> tuple[bytes, tuple[bytes, ...]]:
    """Obtain only current P2M/M2M helper outputs; never run solve/evaluation."""
    from relativity_lpb import fmm as current
    moments = {leaf.key: current.p2m_coefficients(tree, leaf, order) for leaf in tree.leaves}
    p2m = b"".join(np.asarray(moments[leaf.key], dtype="<f8").tobytes() for leaf in tree.leaves)
    observed: list[bytes] = []
    by_key = {cell.key: cell for cell in tree.cells}
    for level in range(tree.depth - 1, -1, -1):
        rows = []
        for parent in (cell for cell in tree.cells if cell.level == level):
            total = np.zeros(len(multi_indices(order)), dtype=np.float64)
            for child_key in parent.children:
                child = by_key[child_key]
                total += current.translate_m2m(moments[child_key], child.center, parent.center, order)
            moments[parent.key] = total
            rows.append(total)
        observed.append(b"".join(np.asarray(row, dtype="<f8").tobytes() for row in rows))
    return p2m, tuple(observed)


def execute_fmm_upward_v1(tree: object, hierarchy: object, *, masses: object, order: object,
                           coefficient_abi: object,
                           max_scalar_contributions: object = DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
                           compare_independently: object = True,
                           inject_failure_at: object = None) -> FMMUpwardResultV1:
    """Atomically execute the bounded CSR upward candidate and comparisons."""
    if type(tree) is not FMMTree or type(hierarchy) is not FMMCSRReconstructionV1:
        _fail("LAY013", "exact tree and validated hierarchy reconstruction are required")
    diagnostics = validate_fmm_csr_v1(tree, hierarchy)
    if diagnostics: _fail("LAY013", "hierarchy/source validation failed")
    abi = _canonical_abi(order, coefficient_abi)
    if hierarchy.evidence.coefficient_count != len(abi):
        _fail("LAY014", "hierarchy exact coefficient count disagrees with order")
    if type(max_scalar_contributions) is not int or not 1 <= max_scalar_contributions <= DEFAULT_MAX_SCALAR_CONTRIBUTIONS:
        _fail("LAY014", "scalar contribution cap must be exact positive int <= 4000000")
    if type(compare_independently) is not bool:
        _fail("LAY015", "comparison selector must be exact bool")
    exact_masses = _hard_f64("masses", masses, (hierarchy.artifact.particle_count,))
    _hard_f64("positions", tree.positions, (hierarchy.artifact.particle_count, 3))
    if exact_masses.tobytes() != tree.masses.tobytes():
        _fail("LAY013", "masses disagree with original immutable tree")
    work = _estimate(hierarchy.artifact.particle_count, hierarchy.artifact.cell_count - 1, abi)
    if work > max_scalar_contributions:
        _fail("LAY014", "scalar contribution resource bound exceeded before allocation")
    inputs = FMMUpwardInputV1(
        hierarchy.artifact.artifact_sha256, hierarchy.artifact.source_tree_sha256,
        _sha(tree.positions.astype("<f8", copy=False).tobytes()), _sha(exact_masses.astype("<f8", copy=False).tobytes()),
        order, abi, len(abi), work)
    _inject("after_inputs", inject_failure_at)
    oracle = _independent_upward_oracle(tree, order) if compare_independently else None
    if oracle is not None and (
        type(oracle) is not tuple or len(oracle) != 2 or type(oracle[0]) is not bytes
        or type(oracle[1]) is not tuple or len(oracle[1]) != hierarchy.artifact.depth
        or any(type(payload) is not bytes for payload in oracle[1])
    ):
        _fail("LAY015", "independent upward oracle returned malformed stage evidence")
    p2m, levels = _candidate(tree, hierarchy, exact_masses, abi, oracle)
    if p2m.output_le != p2m.oracle_output_le:
        _fail("LAY015", "P2M candidate/oracle binary64 mismatch")
    _inject("after_p2m", inject_failure_at)
    if any(level.output_le != level.oracle_output_le for level in levels):
        _fail("LAY015", "M2M candidate/oracle binary64 mismatch")
    if not p2m.monopole_conserved or any(not level.monopole_conserved for level in levels):
        _fail("LAY015", "monopole conservation failed")
    _inject("after_m2m", inject_failure_at)
    # Existing independently verified FMM segmented-reduce contract comparison.
    segmented_compared = False
    if compare_independently:
        try:
            trace = trace_fmm_p2m_m2m_segmented_reduce(
                tree, tree_integrity=seal_fmm_tree_integrity(tree), order=order,
                coefficient_abi=abi, max_scalar_contributions=max_scalar_contributions)
        except Exception as exc:
            raise LayoutFMMUpwardErrorV1((LayoutIRDiagnosticV1("LAY015", "segmented-reduce FMM comparison failed"),)) from exc
        # Contract's aggregate is cell-level ascending; candidate levels are descending.
        by_level = {level.level: level.output_le for level in levels}
        expected_m2m = b"".join(by_level[level] for level in range(tree.depth)) if tree.depth else p2m.output_le
        if trace.p2m_stage_output_le != p2m.output_le or trace.m2m_stage_output_le != expected_m2m:
            _fail("LAY015", "existing segmented-reduce FMM contract parity failed")
        segmented_compared = True
    current_compared = False
    if compare_independently:
        try:
            current_p2m, current_levels = _current_upward_outputs(tree, order)
        except Exception as exc:
            raise LayoutFMMUpwardErrorV1((LayoutIRDiagnosticV1("LAY015", "current FMM upward comparison failed"),)) from exc
        if current_p2m != p2m.output_le or current_levels != tuple(level.output_le for level in levels):
            _fail("LAY015", "current FMM upward helper parity failed")
        current_compared = True
    _inject("after_comparison", inject_failure_at)
    stages = (p2m, *levels)
    root = levels[-1].output_le if levels else p2m.output_le
    maximum_abs = max(stage.max_abs_error for stage in stages)
    maximum_rel = max(stage.max_rel_error for stage in stages)
    result_hash = _result_hash(inputs, stages, root)
    evidence = FMMUpwardEvidenceV1(
        inputs.hierarchy_artifact_sha256, inputs.source_tree_sha256, _config_hash(inputs),
        tuple(stage.input_sha256 for stage in stages), tuple(stage.output_sha256 for stage in stages),
        tuple(stage.oracle_sha256 for stage in stages), maximum_abs, maximum_rel,
        root[:8], all(stage.monopole_conserved for stage in stages), compare_independently,
        segmented_compared, current_compared, result_hash, False, False, False, None)
    _inject("before_result", inject_failure_at)
    return FMMUpwardResultV1(inputs, p2m, levels, root, evidence)


def compare_fmm_upward_v1(tree: object, hierarchy: object, masses: object,
                           candidate: object) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Compare with current P2M/M2M helpers without executing a full FMM solve."""
    try:
        if type(tree) is not FMMTree or type(candidate) is not FMMUpwardResultV1:
            _fail("LAY015", "exact current-FMM comparison inputs required")
        order = candidate.inputs.order
        p2m, observed = _current_upward_outputs(tree, order)
        if p2m != candidate.p2m.output_le:
            _fail("LAY015", "current FMM P2M parity failed")
        if observed != tuple(level.output_le for level in candidate.m2m_levels):
            _fail("LAY015", "current FMM M2M parity failed")
        return ()
    except LayoutFMMUpwardErrorV1 as exc:
        return exc.diagnostics
    except Exception:
        return (LayoutIRDiagnosticV1("LAY015", "current FMM comparison failed closed"),)


def validate_fmm_upward_v1(tree: object, hierarchy: object, masses: object,
                            candidate: object) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Rebuild independently and reject stale/forged candidate evidence."""
    try:
        if type(candidate) is not FMMUpwardResultV1:
            _fail("LAY015", "candidate must be exact FMMUpwardResultV1")
        expected = execute_fmm_upward_v1(
            tree, hierarchy, masses=masses, order=candidate.inputs.order,
            coefficient_abi=candidate.inputs.coefficient_abi)
        if candidate != expected:
            _fail("LAY015", "upward candidate disagrees with independent reconstruction")
        # Exact nested shape checks defeat bool/int dataclass equality attacks.
        for stage in (candidate.p2m, *candidate.m2m_levels):
            if (type(stage) is not FMMUpwardLevelV1 or type(stage.level) is not int or
                    any(type(getattr(stage, n)) is not bytes for n in (
                        "segment_offsets_le", "source_indices_le", "contributions_le", "output_le",
                        "oracle_output_le", "monopole_input_f64_le", "monopole_output_f64_le")) or
                    any(type(getattr(stage, n)) is not str or not _SHA256.fullmatch(getattr(stage, n)) for n in (
                        "input_sha256", "output_sha256", "oracle_sha256")) or
                    type(stage.monopole_conserved) is not bool):
                _fail("LAY015", "upward stage exact shape is malformed")
        if any(type(getattr(candidate.evidence, n)) is not bool for n in (
            "mass_conserved_at_every_level", "oracle_compared", "segmented_reduce_contract_compared",
            "current_fmm_compared", "full_fmm_solve", "evaluation", "native_execution")):
            _fail("LAY015", "upward evidence exact claims are malformed")
        return ()
    except LayoutFMMUpwardErrorV1 as exc:
        return exc.diagnostics
    except Exception:
        return (LayoutIRDiagnosticV1("LAY015", "independent upward validation failed closed"),)


__all__ = (
    "FMMUpwardEvidenceV1", "FMMUpwardInputV1", "FMMUpwardLevelV1", "FMMUpwardResultV1",
    "LayoutFMMUpwardErrorV1", "compare_fmm_upward_v1", "execute_fmm_upward_v1",
    "validate_fmm_upward_v1",
)
