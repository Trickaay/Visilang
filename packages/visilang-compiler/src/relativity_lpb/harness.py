"""Auditable CPU evidence harness for LPB1-HARNESS-001.

Timing values are observations only.  Accuracy, hashing, and conservation metrics
are deliberately computed after timed force regions.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .barnes_hut import barnes_hut_accelerations, build_barnes_hut_tree
from .core import NBodyState, SolverParams, exact_accelerations
from .fixtures import make_fixture
from .fmm import build_fmm_tree, fmm_accelerations
from .metrics import acceleration_error

SCHEMA_VERSION = "lpb1.harness/2.0.0"
TASK_ID = "LPB1-HARNESS-001"
EQUATION = "a_i=G*sum(j!=i,m_j*(x_j-x_i)/(||x_j-x_i||^2+epsilon^2)^(3/2))"
_CASE_PARAMETER_FIELDS = frozenset(
    {"exact_mode", "theta", "order", "bucket_capacity", "max_depth"}
)
_STATUSES = frozenset({"success", "rejected", "failed"})
_MEASUREMENT_STATUSES = frozenset({"measured", "explicit_zero", "not_applicable", "not_measured"})
_UNSUPPORTED = (
    "peak_memory", "bytes_transferred", "synchronization_time", "cpu_utilization",
    "effective_memory_bandwidth", "energy_per_step", "crossover_N", "asymptotic_complexity",
    "GPU", "Apple_Metal", "MLX", "TreePM_periodic_accuracy",
)


def _finite_number(value: object, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result) or (nonnegative and result < 0.0):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
    return result


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True, slots=True)
class HarnessCase:
    fixture: str
    seed: int
    particle_count: int
    dtype: str
    gravitational_constant: float
    softening: float
    boundary: str
    fixed_semantics: str
    equation: str
    solver: str
    mode: str
    solver_parameters: Mapping[str, Any]
    warmup_count: int
    repeat_count: int
    scale_floor: float
    fixture_version: str
    schema_version: str = SCHEMA_VERSION
    task_id: str = TASK_ID

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION or self.task_id != TASK_ID:
            raise ValueError("case schema/task version mismatch")
        if self.equation != EQUATION:
            raise ValueError("equation does not match frozen LPB-1 equation")
        if self.fixture not in {"uniform", "clustered", "disk", "collision", "concentrated"}:
            raise ValueError("unsupported fixture")
        if self.dtype != "float64" or self.boundary != "isolated":
            raise ValueError("initial cohort requires float64 isolated boundary")
        if self.fixed_semantics != "fixed_positions_and_velocities_sources_still_gravitate":
            raise ValueError("fixed semantics mismatch")
        if self.solver not in {"exact", "barnes_hut", "fmm", "treepm"}:
            raise ValueError("unsupported solver")
        if self.solver == "treepm" and self.mode != "deferred_periodic_boundary":
            raise ValueError("TreePM must be deferred_periodic_boundary, never measured")
        if self.solver != "treepm" and self.mode not in {"exact_oracle", "hierarchical"}:
            raise ValueError("invalid solver mode")
        if set(self.solver_parameters) != _CASE_PARAMETER_FIELDS:
            raise ValueError("literal solver parameter fields are required exactly")
        values = dict(self.solver_parameters)
        if self.solver == "exact":
            expected = {"exact_mode": "vectorized_all_pairs", "theta": None, "order": None,
                        "bucket_capacity": None, "max_depth": None}
            if values != expected:
                raise ValueError("exact literal solver parameters mismatch")
        elif self.solver == "barnes_hut":
            if values["exact_mode"] is not None or values["order"] is not None:
                raise ValueError("Barnes-Hut literal solver parameters mismatch")
            _finite_number(values["theta"], "theta", nonnegative=True)
            _integer(values["bucket_capacity"], "bucket_capacity", minimum=1)
            _integer(values["max_depth"], "max_depth", minimum=1)
        elif self.solver == "fmm":
            if values["exact_mode"] is not False or values["theta"] is not None:
                raise ValueError("FMM literal solver parameters mismatch")
            if values["order"] not in (1, 2, 3):
                raise ValueError("FMM order must be one of 1, 2, 3")
            _integer(values["bucket_capacity"], "bucket_capacity", minimum=1)
            _integer(values["max_depth"], "max_depth", minimum=0)
        object.__setattr__(self, "solver_parameters", MappingProxyType(values))
        object.__setattr__(self, "seed", _integer(self.seed, "seed"))
        object.__setattr__(self, "particle_count", _integer(self.particle_count, "particle_count", minimum=1))
        object.__setattr__(self, "warmup_count", _integer(self.warmup_count, "warmup_count"))
        object.__setattr__(self, "repeat_count", _integer(self.repeat_count, "repeat_count", minimum=1))
        object.__setattr__(self, "gravitational_constant", _finite_number(self.gravitational_constant, "G"))
        if self.gravitational_constant <= 0.0:
            raise ValueError("G must be positive")
        object.__setattr__(self, "softening", _finite_number(self.softening, "softening", nonnegative=True))
        floor = _finite_number(self.scale_floor, "scale_floor")
        if floor <= 0.0:
            raise ValueError("scale_floor must be positive")
        object.__setattr__(self, "scale_floor", floor)


@dataclass(frozen=True, slots=True)
class EnvironmentRecord:
    os: str
    os_release: str
    python: str
    numpy: str
    cpu_identifier: str
    process_architecture: str
    backend: str
    cohort: str
    schema_version: str = "lpb1.environment/1.0.0"

    @classmethod
    def capture(cls) -> "EnvironmentRecord":
        return cls(platform.system(), platform.release(), platform.python_version(), np.__version__,
                   platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
                   platform.architecture()[0], "cpu", "cpu_windows" if platform.system() == "Windows" else "cpu_non_windows")


@dataclass(frozen=True, slots=True)
class TimingSummary:
    measurement_status: str
    warmup_seconds: tuple[float, ...] | None
    raw_seconds: tuple[float, ...] | None
    median_seconds: float | None
    mad_seconds: float | None
    iqr_seconds: float | None
    sample_count: int
    schema_version: str = "lpb1.timing/2.0.0"

    @classmethod
    def from_samples(cls, warmups: Sequence[float], repeats: Sequence[float]) -> "TimingSummary":
        warm = tuple(_finite_number(v, "timing sample", nonnegative=True) for v in warmups)
        raw = tuple(_finite_number(v, "timing sample", nonnegative=True) for v in repeats)
        if not raw:
            raise ValueError("at least one measured timing sample is required")
        center = float(median(raw))
        mad = float(median(tuple(abs(v - center) for v in raw)))
        q25, q75 = np.percentile(np.asarray(raw, dtype=np.float64), [25.0, 75.0])
        return cls("measured", warm, raw, center, mad, float(q75 - q25), len(raw))

    @classmethod
    def without_samples(cls, measurement_status: str) -> "TimingSummary":
        if measurement_status not in _MEASUREMENT_STATUSES - {"measured"}:
            raise ValueError("invalid unmeasured timing status")
        explicit = measurement_status == "explicit_zero"
        return cls(measurement_status, None, None, 0.0 if explicit else None,
                   0.0 if explicit else None, 0.0 if explicit else None, 0)


@dataclass(frozen=True, slots=True)
class IntegrationObservation:
    integrator: str
    dt: float
    steps: int
    force_seconds: float
    integration_update_seconds: float
    total_seconds: float
    initial_energy: float
    final_energy: float
    signed_relative_energy_drift: float
    absolute_relative_energy_drift: float
    relative_momentum_drift: float
    energy_drift_label: str
    momentum_drift_label: str
    schema_version: str = "lpb1.integration/2.0.0"


@dataclass(frozen=True, slots=True)
class HarnessResult:
    """Immutable wrapper for one validated result document."""

    document: Mapping[str, Any]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        canonical = _canonical(self.document)
        validate_document(canonical)
        object.__setattr__(self, "document", _freeze(canonical))

    def thaw(self) -> dict[str, Any]:
        """Return an explicit mutable serialization copy of this result."""
        return thaw_document(self.document)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def thaw_document(value: Any) -> Any:
    """Recursively thaw immutable harness values solely for serialization."""
    if isinstance(value, Mapping):
        return {str(key): thaw_document(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw_document(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [thaw_document(item) for item in sorted(value, key=repr)]
    return value


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return {field.name: _canonical(getattr(value, field.name)) for field in fields(value)}
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def case_hash(case: HarnessCase) -> str:
    return hashlib.sha256(_json_bytes(case)).hexdigest()


def _array_hash(label: str, arrays: Sequence[np.ndarray], metadata: Any) -> str:
    digest = hashlib.sha256(label.encode("ascii") + b"\0" + _json_bytes(metadata))
    for array in arrays:
        canonical = np.ascontiguousarray(array)
        digest.update(str(canonical.dtype).encode("ascii") + b"\0")
        digest.update(_json_bytes(canonical.shape))
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def evidence_hash(row: Mapping[str, Any]) -> str:
    payload = dict(row)
    payload.pop("evidence_hash", None)
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def make_case(*, fixture: str, seed: int, particle_count: int, solver: str,
              solver_parameters: Mapping[str, Any], warmup_count: int, repeat_count: int,
              gravitational_constant: float = 1.0, softening: float = 0.05) -> HarnessCase:
    mode = {"exact": "exact_oracle", "barnes_hut": "hierarchical", "fmm": "hierarchical",
            "treepm": "deferred_periodic_boundary"}[solver]
    return HarnessCase(fixture, seed, particle_count, "float64", gravitational_constant,
                       softening, "isolated",
                       "fixed_positions_and_velocities_sources_still_gravitate", EQUATION,
                       solver, mode, solver_parameters, warmup_count, repeat_count, 1e-12,
                       "lpb1-fixtures-v1")


def canonical_accuracy(reference: np.ndarray, candidate: np.ndarray, *, scale_floor: float) -> dict[str, Any]:
    metric = acceleration_error(reference, candidate, scale_floor=scale_floor)
    difference = np.asarray(candidate) - np.asarray(reference)
    relative = np.empty(len(reference), dtype=np.float64)
    for index in range(len(reference)):
        difference_norm = float(np.hypot.reduce(np.abs(difference[index])))
        reference_norm = float(np.hypot.reduce(np.abs(reference[index])))
        relative[index] = difference_norm / (reference_norm + scale_floor)
    if not np.isfinite(relative).all():
        raise ValueError("worst-target relative error must be finite")
    return {"rms_relative": metric.rms_relative, "max_relative": metric.max_relative,
            "worst_target": int(np.argmax(relative))}


def _status_summary(measurement_status: str) -> TimingSummary:
    return TimingSummary.without_samples(measurement_status)


def _summary_dict(summary: TimingSummary) -> dict[str, Any]:
    return _canonical(summary)


def _base_row(case: HarnessCase, state: NBodyState) -> dict[str, Any]:
    fixture_hash = _array_hash("LPB1-fixture-v1", (state.positions, state.velocities, state.masses, state.fixed),
                               (case.fixture, case.seed, case.particle_count, case.fixture_version))
    body_hash = _array_hash("LPB1-body-order-v1", (state.positions, state.velocities, state.masses, state.fixed),
                            tuple(range(case.particle_count)))
    return {
        "schema_version": SCHEMA_VERSION, "task_id": TASK_ID, "case_hash": case_hash(case),
        "solver": case.solver, "mode": case.mode, "fixture": case.fixture,
        "fixture_version": case.fixture_version, "seed": case.seed, "particle_count": case.particle_count,
        "dtype": case.dtype, "fixture_hash": fixture_hash, "body_order_hash": body_hash,
        "equation": case.equation, "gravitational_constant": case.gravitational_constant,
        "softening": case.softening, "boundary": case.boundary,
        "fixed_semantics": case.fixed_semantics, "solver_parameters": dict(case.solver_parameters),
        "warmup_count": case.warmup_count, "repeat_count": case.repeat_count,
        "scale_floor": case.scale_floor,
        "timing_scope": "single_force_build_force_enclosing_total_accuracy_outside_timing",
        "timing": None, "accuracy": None, "telemetry": {},
        "status": "failed", "error_text": "", "environment": _canonical(EnvironmentRecord.capture()),
        "confounders": ["Python interpreter overhead", "wall-clock jitter", "small bounded smoke matrix",
                        "CPU cohort only", "solver implementations are correctness references"],
        "unsupported_metrics": list(_UNSUPPORTED), "integration_observation": None,
    }


def _one_force(case: HarnessCase, state: NBodyState, params: SolverParams) -> tuple[np.ndarray, float, float, Mapping[str, Any]]:
    started_total = perf_counter()
    p = case.solver_parameters
    if case.solver == "exact":
        build_seconds = 0.0
        started_force = perf_counter()
        acceleration = exact_accelerations(state, params)
        force_seconds = perf_counter() - started_force
        telemetry: dict[str, Any] = {"direct_interactions": case.particle_count * (case.particle_count - 1),
                                     "build_region_is_explicit_zero": True}
    elif case.solver == "barnes_hut":
        started_build = perf_counter()
        tree, build = build_barnes_hut_tree(state, bucket_capacity=p["bucket_capacity"], max_depth=p["max_depth"])
        build_seconds = perf_counter() - started_build
        started_force = perf_counter()
        acceleration, solve = barnes_hut_accelerations(tree, params, theta=p["theta"])
        force_seconds = perf_counter() - started_force
        telemetry = {"node_count": build.node_count, "leaf_count": build.leaf_count,
                     "maximum_depth": build.maximum_depth, "visited_nodes": solve.visited_nodes,
                     "accepted_aggregates": solve.accepted_aggregates,
                     "direct_interactions": solve.direct_interactions}
    elif case.solver == "fmm":
        started_build = perf_counter()
        tree, build = build_fmm_tree(state, bucket_capacity=p["bucket_capacity"], max_depth=p["max_depth"])
        build_seconds = perf_counter() - started_build
        started_force = perf_counter()
        result, solve = fmm_accelerations(tree, params, order=p["order"], exact=False)
        force_seconds = perf_counter() - started_force
        acceleration = result.acceleration
        telemetry = {"selected_depth": build.selected_depth, "cell_count": build.cell_count,
                     "leaf_count": build.leaf_count, "level_cell_counts": list(build.level_cell_counts),
                     "m2l_interactions": solve.m2l_interactions, "p2p_interactions": solve.p2p_interactions,
                     "stage_counts": dict(solve.stage_counts), "solver_evidence_hash": solve.stable_hash}
    else:
        raise ValueError("TreePM is deferred_periodic_boundary and cannot execute")
    total_seconds = perf_counter() - started_total
    if total_seconds < build_seconds + force_seconds:
        raise ValueError(
            "timing-region inconsistency: measured enclosing total "
            f"{total_seconds!r} < build+force {build_seconds + force_seconds!r}"
        )
    return acceleration, build_seconds, force_seconds, {**telemetry, "_total_seconds": total_seconds}


def _recompute_scientific_result(case: HarnessCase, state: NBodyState) -> tuple[np.ndarray, dict[str, Any]]:
    """Re-run one deterministic solver evaluation outside every timed region."""
    params = SolverParams(G=case.gravitational_constant, softening=case.softening)
    p = case.solver_parameters
    if case.solver == "exact":
        acceleration = exact_accelerations(state, params)
        telemetry = {
            "direct_interactions": case.particle_count * (case.particle_count - 1),
            "build_region_is_explicit_zero": True,
        }
    elif case.solver == "barnes_hut":
        tree, build = build_barnes_hut_tree(
            state, bucket_capacity=p["bucket_capacity"], max_depth=p["max_depth"]
        )
        acceleration, solve = barnes_hut_accelerations(tree, params, theta=p["theta"])
        telemetry = {
            "node_count": build.node_count,
            "leaf_count": build.leaf_count,
            "maximum_depth": build.maximum_depth,
            "visited_nodes": solve.visited_nodes,
            "accepted_aggregates": solve.accepted_aggregates,
            "direct_interactions": solve.direct_interactions,
        }
    elif case.solver == "fmm":
        tree, build = build_fmm_tree(
            state, bucket_capacity=p["bucket_capacity"], max_depth=p["max_depth"]
        )
        result, solve = fmm_accelerations(tree, params, order=p["order"], exact=False)
        acceleration = result.acceleration
        telemetry = {
            "selected_depth": build.selected_depth,
            "cell_count": build.cell_count,
            "leaf_count": build.leaf_count,
            "level_cell_counts": list(build.level_cell_counts),
            "m2l_interactions": solve.m2l_interactions,
            "p2p_interactions": solve.p2p_interactions,
            "stage_counts": dict(solve.stage_counts),
            "solver_evidence_hash": solve.stable_hash,
        }
    else:
        raise ValueError("TreePM has no isolated scientific result")
    return acceleration, _canonical(telemetry)


def _reject_hierarchical_fallback(case: HarnessCase, telemetry: Mapping[str, Any]) -> None:
    all_pairs = case.particle_count * (case.particle_count - 1)
    if case.solver == "barnes_hut" and (
        telemetry.get("accepted_aggregates", 0) <= 0
        or telemetry.get("direct_interactions") == all_pairs
    ):
        raise ValueError("hierarchical all-pairs fallback: Barnes-Hut has no substantive far work")
    if case.solver == "fmm" and (
        telemetry.get("m2l_interactions", 0) <= 0
        or telemetry.get("p2p_interactions") == all_pairs
    ):
        raise ValueError("hierarchical all-pairs fallback: FMM has no substantive far work")


def run_case(case: HarnessCase) -> dict[str, Any]:
    fixture = make_fixture(case.fixture, case.particle_count, case.seed)
    row = _base_row(case, fixture.state)
    if case.solver == "treepm":
        return treepm_deferred_row(case)
    params = SolverParams(G=case.gravitational_constant, softening=case.softening)
    warm_build: list[float] = []
    warm_force: list[float] = []
    warm_total: list[float] = []
    raw_build: list[float] = []
    raw_force: list[float] = []
    raw_total: list[float] = []
    latest: np.ndarray | None = None
    telemetry: Mapping[str, Any] = {}
    try:
        for index in range(case.warmup_count + case.repeat_count):
            latest, build, force, observed = _one_force(case, fixture.state, params)
            total = float(observed["_total_seconds"])
            telemetry = {key: value for key, value in observed.items() if key != "_total_seconds"}
            targets = (warm_build, warm_force, warm_total) if index < case.warmup_count else (raw_build, raw_force, raw_total)
            targets[0].append(build); targets[1].append(force); targets[2].append(total)
        assert latest is not None
        _reject_hierarchical_fallback(case, telemetry)
        # Persist science from a fresh deterministic evaluation outside every timed region.
        scientific_candidate, scientific_telemetry = _recompute_scientific_result(case, fixture.state)
        _reject_hierarchical_fallback(case, scientific_telemetry)
        timing = {
            "build": _summary_dict(
                _status_summary("explicit_zero") if case.solver == "exact"
                else TimingSummary.from_samples(warm_build, raw_build)
            ),
            "force": _summary_dict(TimingSummary.from_samples(warm_force, raw_force)),
            "integration": _summary_dict(_status_summary("not_applicable")),
            "total": _summary_dict(TimingSummary.from_samples(warm_total, raw_total)),
        }
        # Oracle and accuracy are outside every timed region.
        reference = exact_accelerations(fixture.state, params)
        accuracy = canonical_accuracy(reference, scientific_candidate, scale_floor=case.scale_floor)
        row.update(status="success", error_text="", timing=timing, accuracy=accuracy,
                   telemetry=_canonical(scientific_telemetry))
    except Exception as error:  # evidence contract intentionally preserves all failures
        row.update(status="failed", error_text=f"{type(error).__name__}: {error}",
                   timing={name: _summary_dict(_status_summary("not_measured"))
                           for name in ("build", "force", "integration", "total")},
                   accuracy=None, telemetry=_canonical(telemetry))
    row["evidence_hash"] = evidence_hash(row)
    validate_document(row)
    return _freeze(row)


def treepm_deferred_row(template: HarnessCase) -> dict[str, Any]:
    params = {"exact_mode": None, "theta": None, "order": None, "bucket_capacity": None, "max_depth": None}
    case = HarnessCase(template.fixture, template.seed, template.particle_count, template.dtype,
                       template.gravitational_constant, template.softening, template.boundary,
                       template.fixed_semantics, template.equation, "treepm", "deferred_periodic_boundary",
                       params, template.warmup_count, template.repeat_count, template.scale_floor,
                       template.fixture_version)
    state = make_fixture(case.fixture, case.particle_count, case.seed).state
    row = _base_row(case, state)
    row.update(status="rejected", error_text="deferred_periodic_boundary: periodic contract and oracle required by ADR-0004",
               timing={name: _summary_dict(_status_summary("not_applicable"))
                       for name in ("build", "force", "integration", "total")},
               telemetry={"deferred_reason": "periodic_boundary_contract_not_accepted"})
    row["evidence_hash"] = evidence_hash(row)
    validate_document(row)
    return _freeze(row)


_REQUIRED_ROW_FIELDS = frozenset({
    "schema_version", "task_id", "case_hash", "solver", "mode", "fixture", "fixture_version",
    "seed", "particle_count", "dtype", "fixture_hash", "body_order_hash", "equation",
    "gravitational_constant", "softening", "boundary", "fixed_semantics", "solver_parameters",
    "warmup_count", "repeat_count", "scale_floor", "timing_scope", "timing", "accuracy", "telemetry", "status",
    "error_text", "environment", "confounders", "unsupported_metrics", "integration_observation",
    "evidence_hash",
})
_TIMING_FIELDS = frozenset({"measurement_status", "warmup_seconds", "raw_seconds", "median_seconds", "mad_seconds", "iqr_seconds", "sample_count", "schema_version"})
_ENVIRONMENT_FIELDS = frozenset({"os", "os_release", "python", "numpy", "cpu_identifier",
                                 "process_architecture", "backend", "cohort", "schema_version"})
_INTEGRATION_FIELDS = frozenset(field.name for field in fields(IntegrationObservation))


def _all_finite(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(v) for v in value)
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return True


def validate_document(row: Mapping[str, Any]) -> None:
    if set(row) != _REQUIRED_ROW_FIELDS:
        raise ValueError("row fields do not exactly match immutable schema")
    if row["schema_version"] != SCHEMA_VERSION or row["task_id"] != TASK_ID:
        raise ValueError("schema/task mismatch")
    if row["status"] not in _STATUSES or row["equation"] != EQUATION:
        raise ValueError("status or equation mismatch")
    if row["timing_scope"] != "single_force_build_force_enclosing_total_accuracy_outside_timing":
        raise ValueError("timing scope mismatch")
    if not _all_finite(row):
        raise ValueError("document contains nonfinite values")
    if set(row["solver_parameters"]) != _CASE_PARAMETER_FIELDS:
        raise ValueError("literal solver parameter fields are required exactly")
    if set(row["environment"]) != _ENVIRONMENT_FIELDS or row["environment"]["schema_version"] != "lpb1.environment/1.0.0":
        raise ValueError("environment fields/version mismatch")
    expected_cohort = "cpu_windows" if row["environment"]["os"] == "Windows" else "cpu_non_windows"
    if row["environment"]["backend"] != "cpu" or row["environment"]["cohort"] != expected_cohort:
        raise ValueError("environment backend/cohort mismatch")
    if tuple(row["unsupported_metrics"]) != _UNSUPPORTED:
        raise ValueError("unsupported metrics mismatch")
    case = HarnessCase(
        row["fixture"], row["seed"], row["particle_count"], row["dtype"],
        row["gravitational_constant"], row["softening"], row["boundary"],
        row["fixed_semantics"], row["equation"], row["solver"], row["mode"],
        row["solver_parameters"], row["warmup_count"], row["repeat_count"],
        row["scale_floor"], row["fixture_version"],
    )
    if case_hash(case) != row["case_hash"]:
        raise ValueError("case hash mismatch")
    state = make_fixture(case.fixture, case.particle_count, case.seed).state
    expected_fixture_hash = _array_hash(
        "LPB1-fixture-v1", (state.positions, state.velocities, state.masses, state.fixed),
        (case.fixture, case.seed, case.particle_count, case.fixture_version),
    )
    expected_body_hash = _array_hash(
        "LPB1-body-order-v1", (state.positions, state.velocities, state.masses, state.fixed),
        tuple(range(case.particle_count)),
    )
    if row["fixture_hash"] != expected_fixture_hash:
        raise ValueError("fixture hash mismatch")
    if row["body_order_hash"] != expected_body_hash:
        raise ValueError("body-order hash mismatch")
    if row["solver"] == "treepm" and (row["mode"] != "deferred_periodic_boundary" or row["status"] == "success"):
        raise ValueError("TreePM cannot be represented as a measured solver")
    if set(row["timing"]) != {"build", "force", "integration", "total"}:
        raise ValueError("timing region fields mismatch")
    expected_statuses = (
        ({"build": "explicit_zero" if row["solver"] == "exact" else "measured",
          "force": "measured", "integration": "not_applicable", "total": "measured"})
        if row["status"] == "success" else
        ({name: "not_applicable" for name in row["timing"]}
         if row["status"] == "rejected" else
         {name: "not_measured" for name in row["timing"]})
    )
    for name, summary in row["timing"].items():
        if set(summary) != _TIMING_FIELDS:
            raise ValueError("timing summary fields mismatch")
        if summary["schema_version"] != "lpb1.timing/2.0.0":
            raise ValueError("timing summary version mismatch")
        if summary["measurement_status"] != expected_statuses[name]:
            raise ValueError("timing measurement status is not applicable to row status/region")
        if summary["measurement_status"] == "measured":
            if len(summary["warmup_seconds"]) != row["warmup_count"] or len(summary["raw_seconds"]) != row["repeat_count"]:
                raise ValueError("timing sample counts mismatch")
            expected = TimingSummary.from_samples(summary["warmup_seconds"], summary["raw_seconds"])
        else:
            expected = TimingSummary.without_samples(summary["measurement_status"])
        if _canonical(expected) != _canonical(summary):
            raise ValueError("timing summary statistics mismatch")
    if row["status"] == "success":
        build_raw = row["timing"]["build"]["raw_seconds"] or [0.0] * row["repeat_count"]
        build_warm = row["timing"]["build"]["warmup_seconds"] or [0.0] * row["warmup_count"]
        for build, force, total in zip(
            build_raw, row["timing"]["force"]["raw_seconds"],
            row["timing"]["total"]["raw_seconds"], strict=True,
        ):
            if total < build + force:
                raise ValueError("timing-region overlap or total undercount")
        for build, force, total in zip(
            build_warm, row["timing"]["force"]["warmup_seconds"],
            row["timing"]["total"]["warmup_seconds"], strict=True,
        ):
            if total < build + force:
                raise ValueError("timing-region overlap or total undercount")
    if row["status"] == "success":
        if row["accuracy"] is None or set(row["accuracy"]) != {"rms_relative", "max_relative", "worst_target"}:
            raise ValueError("successful row requires canonical accuracy")
        if row["error_text"] != "":
            raise ValueError("successful row requires empty error text")
        candidate, expected_telemetry = _recompute_scientific_result(case, state)
        reference = exact_accelerations(
            state, SolverParams(G=case.gravitational_constant, softening=case.softening)
        )
        expected_accuracy = canonical_accuracy(reference, candidate, scale_floor=case.scale_floor)
        if _canonical(row["accuracy"]) != _canonical(expected_accuracy):
            raise ValueError("accuracy does not match deterministic recomputation")
        if _canonical(row["telemetry"]) != _canonical(expected_telemetry):
            raise ValueError("telemetry does not match deterministic recomputation")
        _reject_hierarchical_fallback(case, expected_telemetry)
    else:
        if row["accuracy"] is not None:
            raise ValueError("failed/rejected row accuracy must be None")
        if not row["error_text"]:
            raise ValueError("rejected/failed row requires exact error text")
        if row["status"] == "rejected" and row["solver"] != "treepm":
            raise ValueError("only deferred TreePM may be rejected in this schema")
        if row["status"] == "rejected" and _canonical(row["telemetry"]) != {
            "deferred_reason": "periodic_boundary_contract_not_accepted"
        }:
            raise ValueError("rejected telemetry mismatch")
        if row["status"] == "failed" and row["telemetry"]:
            _, expected_failed_telemetry = _recompute_scientific_result(case, state)
            if _canonical(row["telemetry"]) != _canonical(expected_failed_telemetry):
                raise ValueError("failed telemetry does not match deterministic recomputation")
    observation = row["integration_observation"]
    if observation is not None:
        if row["status"] != "success" or set(observation) != _INTEGRATION_FIELDS:
            raise ValueError("integration observation is not applicable or has wrong fields")
        if (observation["schema_version"] != "lpb1.integration/2.0.0"
                or observation["integrator"] != "velocity_verlet"
                or observation["energy_drift_label"] != "signed_relative_total_energy_drift"
                or observation["momentum_drift_label"] != "relative_total_momentum_norm_drift"):
            raise ValueError("integration observation schema/labels mismatch")
        force_seconds = _finite_number(observation["force_seconds"], "integration force timing", nonnegative=True)
        update_seconds = _finite_number(observation["integration_update_seconds"], "integration update timing", nonnegative=True)
        total_seconds = _finite_number(observation["total_seconds"], "integration total timing", nonnegative=True)
        if total_seconds < force_seconds + update_seconds:
            raise ValueError("integration timing-region overlap or total undercount")
        expected_observation = _canonical(run_integration_observation(
            case, dt=observation["dt"], steps=observation["steps"]
        ))
        timing_names = {"force_seconds", "integration_update_seconds", "total_seconds"}
        if any(observation[name] != expected_observation[name]
               for name in _INTEGRATION_FIELDS - timing_names):
            raise ValueError("integration observation does not match deterministic recomputation")
    for name in ("case_hash", "fixture_hash", "body_order_hash", "evidence_hash"):
        if not isinstance(row[name], str) or len(row[name]) != 64:
            raise ValueError(f"invalid {name}")
    if evidence_hash(row) != row["evidence_hash"]:
        raise ValueError("evidence hash mismatch")


def matrix_plan_hash(expected_case_hashes: Iterable[str]) -> str:
    identities = sorted(expected_case_hashes)
    if not identities or len(identities) != len(set(identities)):
        raise ValueError("matrix plan requires a nonempty unique expected-case hash set")
    if any(not isinstance(identity, str) or len(identity) != 64 for identity in identities):
        raise ValueError("matrix plan contains an invalid case hash")
    return hashlib.sha256(_json_bytes({
        "domain": "LPB1-explicit-matrix-plan-v1",
        "schema_version": SCHEMA_VERSION,
        "expected_case_hashes": identities,
    })).hexdigest()


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]], *,
                expected_case_hashes: Iterable[str],
                expected_matrix_plan_hash: str) -> dict[str, Any]:
    records = sorted((_canonical(row) for row in rows), key=lambda row: row["case_hash"])
    for row in records:
        validate_document(row)
    identities = [row["case_hash"] for row in records]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate case rows")
    expected = sorted(expected_case_hashes)
    observed_plan_hash = matrix_plan_hash(expected)
    if observed_plan_hash != expected_matrix_plan_hash:
        raise ValueError("matrix plan hash mismatch")
    if identities != expected:
        raise ValueError("matrix plan omitted or added case rows")
    manifest = {"format": "lpb1.harness.jsonl", "schema_version": SCHEMA_VERSION,
                "declared_row_count": len(records), "expected_case_hashes": expected,
                "matrix_plan_hash": expected_matrix_plan_hash,
                "rows_hash": hashlib.sha256(b"\n".join(_json_bytes(row) for row in records)).hexdigest()}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
        for row in records:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    return manifest


def read_jsonl(path: str | Path, *, expected_case_hashes: Iterable[str] | None = None,
               expected_matrix_plan_hash: str | None = None) -> dict[str, Any]:
    def reject_duplicate_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    with Path(path).open("r", encoding="utf-8") as stream:
        documents = [json.loads(line, object_pairs_hook=reject_duplicate_fields)
                     for line in stream if line.strip()]
    manifest_fields = {"format", "schema_version", "declared_row_count", "expected_case_hashes",
                       "matrix_plan_hash", "rows_hash"}
    if not documents or set(documents[0]) != manifest_fields:
        raise ValueError("missing or invalid JSONL manifest fields")
    manifest, rows = documents[0], documents[1:]
    if manifest["format"] != "lpb1.harness.jsonl" or manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("JSONL schema mismatch")
    if manifest["declared_row_count"] != len(rows):
        raise ValueError("declared and parsed row count mismatch")
    if len({row.get("case_hash") for row in rows}) != len(rows):
        raise ValueError("duplicate case rows")
    for row in rows:
        validate_document(row)
    identities = [row["case_hash"] for row in rows]
    if identities != sorted(identities):
        raise ValueError("rows are not in canonical case-hash order")
    if identities != manifest["expected_case_hashes"]:
        raise ValueError("matrix plan omitted or added case rows")
    if matrix_plan_hash(manifest["expected_case_hashes"]) != manifest["matrix_plan_hash"]:
        raise ValueError("matrix plan hash mismatch")
    if expected_case_hashes is not None and sorted(expected_case_hashes) != manifest["expected_case_hashes"]:
        raise ValueError("artifact does not match independently trusted expected-case set")
    if expected_matrix_plan_hash is not None and expected_matrix_plan_hash != manifest["matrix_plan_hash"]:
        raise ValueError("matrix plan hash mismatch against independently trusted digest")
    observed_hash = hashlib.sha256(b"\n".join(_json_bytes(row) for row in rows)).hexdigest()
    if observed_hash != manifest["rows_hash"]:
        raise ValueError("rows hash mismatch")
    return _freeze({**manifest, "parsed_row_count": len(rows),
                    "rows": tuple(_freeze(row) for row in rows)})


def _comparison_cohort_identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
    scientific_fields = (
        "schema_version", "task_id", "equation", "fixture", "fixture_version",
        "fixture_hash", "body_order_hash", "seed", "particle_count", "dtype",
        "gravitational_constant", "softening", "boundary", "fixed_semantics", "scale_floor",
        "warmup_count", "repeat_count", "timing_scope",
    )
    timing_schema = tuple(row["timing"][name]["schema_version"]
                          for name in ("build", "force", "integration", "total"))
    shared_scope = tuple(row["timing"][name]["measurement_status"]
                         for name in ("force", "integration", "total"))
    environment = (row["environment"]["backend"], row["environment"]["cohort"])
    return tuple(row[field] for field in scientific_fields) + timing_schema + shared_scope + environment


def eligible_matched_accuracy(left: Mapping[str, Any], right: Mapping[str, Any], *,
                              rms_target: float | None, max_target: float | None) -> bool:
    if rms_target is None or max_target is None:
        raise ValueError("both RMS and max accuracy targets are required")
    rms = _finite_number(rms_target, "rms_target", nonnegative=True)
    maximum = _finite_number(max_target, "max_target", nonnegative=True)
    validate_document(left)
    validate_document(right)
    if left.get("status") != "success" or right.get("status") != "success":
        return False
    if _comparison_cohort_identity(left) != _comparison_cohort_identity(right):
        return False
    return all(row.get("accuracy") is not None and row["accuracy"]["rms_relative"] <= rms
               and row["accuracy"]["max_relative"] <= maximum for row in (left, right))


def pareto_front(rows: Sequence[Mapping[str, Any]], *, rms_target: float | None,
                 max_target: float | None) -> list[Mapping[str, Any]]:
    if rms_target is None or max_target is None:
        raise ValueError("both RMS and max accuracy targets are required")
    rms = _finite_number(rms_target, "rms_target", nonnegative=True)
    maximum = _finite_number(max_target, "max_target", nonnegative=True)
    for row in rows:
        validate_document(row)
    eligible_status = [row for row in rows if row["status"] == "success"]
    identities = {_comparison_cohort_identity(row) for row in eligible_status}
    if len(identities) > 1:
        raise ValueError("Pareto rows require complete scientific/timing cohort identity")
    eligible = [row for row in eligible_status if row.get("accuracy") is not None
                and row["accuracy"]["rms_relative"] <= rms
                and row["accuracy"]["max_relative"] <= maximum]
    front: list[Mapping[str, Any]] = []
    for row in eligible:
        point = (row["accuracy"]["rms_relative"], row["accuracy"]["max_relative"],
                 row["timing"]["total"]["median_seconds"])
        dominated = False
        for other in eligible:
            if other is row:
                continue
            candidate = (other["accuracy"]["rms_relative"], other["accuracy"]["max_relative"],
                         other["timing"]["total"]["median_seconds"])
            if all(a <= b for a, b in zip(candidate, point, strict=True)) and any(a < b for a, b in zip(candidate, point, strict=True)):
                dominated = True; break
        if not dominated:
            front.append(row)
    return front


def _total_energy(state: NBodyState, params: SolverParams) -> float:
    kinetic = 0.5 * float(np.sum(state.masses[:, None] * state.velocities ** 2))
    potential = 0.0
    for i in range(len(state.masses)):
        for j in range(i + 1, len(state.masses)):
            radius = float(np.sqrt(np.dot(state.positions[j] - state.positions[i], state.positions[j] - state.positions[i]) + params.softening ** 2))
            potential -= params.G * state.masses[i] * state.masses[j] / radius
    return kinetic + potential


def _solver_acceleration(case: HarnessCase, state: NBodyState, params: SolverParams) -> np.ndarray:
    acceleration, _, _, _ = _one_force(case, state, params)
    return acceleration


def run_integration_observation(case: HarnessCase, *, dt: float, steps: int) -> IntegrationObservation:
    timestep = _finite_number(dt, "dt")
    if timestep <= 0.0:
        raise ValueError("dt must be positive")
    count = _integer(steps, "steps", minimum=1)
    if case.solver == "treepm":
        raise ValueError("TreePM integration is deferred_periodic_boundary")
    state = make_fixture(case.fixture, case.particle_count, case.seed).state
    params = SolverParams(case.gravitational_constant, case.softening)
    initial_energy = _total_energy(state, params)
    initial_momentum = np.sum(state.masses[:, None] * state.velocities, axis=0)
    started = perf_counter()
    force_seconds = 0.0
    integration_update_seconds = 0.0
    current = state
    for _ in range(count):
        force_started = perf_counter()
        before = _solver_acceleration(case, current, params)
        force_seconds += perf_counter() - force_started
        update_started = perf_counter()
        movable = ~current.fixed
        positions = current.positions.copy()
        positions[movable] += current.velocities[movable] * timestep + 0.5 * before[movable] * timestep ** 2
        provisional = NBodyState(positions, current.velocities, current.masses, current.fixed)
        integration_update_seconds += perf_counter() - update_started
        force_started = perf_counter()
        after = _solver_acceleration(case, provisional, params)
        force_seconds += perf_counter() - force_started
        update_started = perf_counter()
        velocities = current.velocities.copy()
        velocities[movable] += 0.5 * (before[movable] + after[movable]) * timestep
        current = NBodyState(positions, velocities, current.masses, current.fixed)
        integration_update_seconds += perf_counter() - update_started
    total_seconds = perf_counter() - started
    if total_seconds < force_seconds + integration_update_seconds:
        raise ValueError("integration timing-region inconsistency")
    final_energy = _total_energy(current, params)
    final_momentum = np.sum(current.masses[:, None] * current.velocities, axis=0)
    energy_denominator = max(abs(initial_energy), case.scale_floor)
    momentum_drift = float(np.linalg.norm(final_momentum - initial_momentum) /
                           (np.linalg.norm(initial_momentum) + case.scale_floor))
    signed_energy = (final_energy - initial_energy) / energy_denominator
    return IntegrationObservation("velocity_verlet", timestep, count, force_seconds,
                                  integration_update_seconds, total_seconds, initial_energy,
                                  final_energy, signed_energy, abs(signed_energy), momentum_drift,
                                  "signed_relative_total_energy_drift",
                                  "relative_total_momentum_norm_drift")


def run_smoke_matrix(path: str | Path, *, fixtures: Sequence[str] = ("uniform",),
                     seeds: Sequence[int] = (0,), particle_counts: Sequence[int] = (16,),
                     warmup_count: int = 1, repeat_count: int = 3) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    exact_parameters = {"exact_mode": "vectorized_all_pairs", "theta": None, "order": None,
                        "bucket_capacity": None, "max_depth": None}
    for fixture in fixtures:
        for seed in seeds:
            for particle_count in particle_counts:
                exact_case = make_case(fixture=fixture, seed=seed, particle_count=particle_count,
                                       solver="exact", solver_parameters=exact_parameters,
                                       warmup_count=warmup_count, repeat_count=repeat_count)
                rows.append(run_case(exact_case))
                for theta in (0.5, 0.8):
                    rows.append(run_case(make_case(fixture=fixture, seed=seed, particle_count=particle_count,
                        solver="barnes_hut", solver_parameters={"exact_mode": None, "theta": theta, "order": None,
                        "bucket_capacity": 2, "max_depth": 8}, warmup_count=warmup_count, repeat_count=repeat_count)))
                rows.append(run_case(make_case(fixture=fixture, seed=seed, particle_count=particle_count,
                    solver="fmm", solver_parameters={"exact_mode": False, "theta": None, "order": 1,
                    "bucket_capacity": 2, "max_depth": 3}, warmup_count=warmup_count, repeat_count=repeat_count)))
                rows.append(treepm_deferred_row(exact_case))
    expected_case_hashes = frozenset(row["case_hash"] for row in rows)
    expected_plan_hash = matrix_plan_hash(expected_case_hashes)
    manifest = write_jsonl(path, rows, expected_case_hashes=expected_case_hashes,
                           expected_matrix_plan_hash=expected_plan_hash)
    loaded = read_jsonl(path, expected_case_hashes=expected_case_hashes,
                        expected_matrix_plan_hash=expected_plan_hash)
    counts = {status: sum(row["status"] == status for row in rows) for status in ("success", "rejected", "failed")}
    return {**manifest, "parsed_row_count": loaded["parsed_row_count"], "status_counts": counts,
            "conclusion": "implementation_smoke_only_no_performance_conclusion",
            "unsupported_metrics": list(_UNSUPPORTED)}
