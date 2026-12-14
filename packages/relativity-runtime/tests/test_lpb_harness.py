"""Auditable contract tests for LPB1-HARNESS-001."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import numpy as np
import pytest

from relativity_lpb.harness import (
    EQUATION,
    SCHEMA_VERSION,
    EnvironmentRecord,
    HarnessCase,
    HarnessResult,
    IntegrationObservation,
    TimingSummary,
    canonical_accuracy,
    case_hash,
    eligible_matched_accuracy,
    evidence_hash,
    make_case,
    matrix_plan_hash,
    pareto_front,
    read_jsonl,
    run_case,
    run_integration_observation,
    run_smoke_matrix,
    treepm_deferred_row,
    thaw_document,
    validate_document,
    write_jsonl,
)


def _case(**changes):
    values = dict(
        fixture="uniform", seed=0, particle_count=16, dtype="float64",
        gravitational_constant=1.0, softening=0.05, boundary="isolated",
        fixed_semantics="fixed_positions_and_velocities_sources_still_gravitate",
        equation=EQUATION, solver="exact", mode="exact_oracle",
        solver_parameters={"exact_mode": "vectorized_all_pairs", "theta": None,
                           "order": None, "bucket_capacity": None, "max_depth": None},
        warmup_count=1, repeat_count=3, scale_floor=1e-12,
        fixture_version="lpb1-fixtures-v1",
    )
    values.update(changes)
    return HarnessCase(**values)


def test_immutable_case_requires_literal_complete_solver_parameters():
    case = _case()
    assert case.schema_version == SCHEMA_VERSION
    assert case.solver_parameters["exact_mode"] == "vectorized_all_pairs"
    with pytest.raises(TypeError):
        case.solver_parameters["exact_mode"] = "changed"
    with pytest.raises(FrozenInstanceError):
        case.seed = 2
    with pytest.raises(ValueError, match="literal solver parameter fields"):
        _case(solver_parameters={"exact_mode": "vectorized_all_pairs"})


def test_harness_result_recursively_freezes_every_nested_row_value():
    row = run_case(_case())
    with pytest.raises(TypeError):
        row["accuracy"]["rms_relative"] = 9.0
    result = HarnessResult(row)
    with pytest.raises(TypeError):
        result.document["accuracy"]["rms_relative"] = 9.0
    with pytest.raises(TypeError):
        result.document["timing"]["force"]["raw_seconds"][0] = 9.0
    with pytest.raises(TypeError):
        result.document["telemetry"]["direct_interactions"] = -1
    with pytest.raises((TypeError, AttributeError)):
        result.document["unsupported_metrics"].append("forged")
    assert isinstance(result.document["unsupported_metrics"], tuple)
    thawed = result.thaw()
    thawed["accuracy"]["rms_relative"] = 9.0
    assert result.document["accuracy"]["rms_relative"] == 0.0


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row["accuracy"].update(rms_relative=1.0), "accuracy"),
        (lambda row: row["telemetry"].update(direct_interactions=-1), "telemetry"),
        (lambda row: row.update(error_text="hidden success error"), "error"),
        (lambda row: row["environment"].update(backend="gpu"), "environment"),
        (lambda row: row.update(unsupported_metrics=["peak_memory"]), "unsupported"),
    ],
)
def test_validator_recomputes_science_and_rejects_rehashed_success_forgeries(mutate, message):
    row = thaw_document(run_case(_case()))
    mutate(row)
    row["evidence_hash"] = evidence_hash(row)
    with pytest.raises(ValueError, match=message):
        validate_document(row)


def test_validator_enforces_failed_status_accuracy_and_timing_schema():
    row = thaw_document(run_case(_case()))
    row.update(status="failed", error_text="forged failure")
    for part in row["timing"].values():
        part.update(measurement_status="not_measured", warmup_seconds=None, raw_seconds=None,
                    median_seconds=None, mad_seconds=None, iqr_seconds=None, sample_count=0)
    row["evidence_hash"] = evidence_hash(row)
    with pytest.raises(ValueError, match="accuracy"):
        validate_document(row)


def test_validator_rejects_rehashed_rejection_and_failed_telemetry_forgeries():
    rejected = thaw_document(treepm_deferred_row(_case()))
    rejected["telemetry"] = {"deferred_reason": "forged"}
    rejected["evidence_hash"] = evidence_hash(rejected)
    with pytest.raises(ValueError, match="rejected telemetry"):
        validate_document(rejected)

    failed = thaw_document(run_case(_case(solver="barnes_hut", mode="hierarchical",
        solver_parameters={"exact_mode": None, "theta": 0.8, "order": None,
                           "bucket_capacity": 4, "max_depth": 8})))
    assert failed["status"] == "failed"
    failed["telemetry"]["accepted_aggregates"] = -1
    failed["evidence_hash"] = evidence_hash(failed)
    with pytest.raises(ValueError, match="failed telemetry"):
        validate_document(failed)


def test_case_rejects_changed_equation_defaults_nonfinite_and_treepm_measurement():
    with pytest.raises(ValueError, match="equation"):
        _case(equation="different")
    with pytest.raises(ValueError, match="finite"):
        _case(softening=np.nan)
    with pytest.raises(ValueError, match="TreePM"):
        _case(solver="treepm", mode="measured")
    deferred = treepm_deferred_row(_case())
    assert deferred["status"] == "rejected"
    assert deferred["mode"] == "deferred_periodic_boundary"
    assert deferred["timing"]["build"]["raw_seconds"] is None
    assert deferred["timing"]["build"]["measurement_status"] == "not_applicable"


def test_timing_summary_retains_raw_warmups_repeats_and_robust_statistics():
    summary = TimingSummary.from_samples((9.0,), (1.0, 2.0, 100.0))
    assert summary.warmup_seconds == (9.0,)
    assert summary.raw_seconds == (1.0, 2.0, 100.0)
    assert summary.median_seconds == 2.0
    assert summary.mad_seconds == 1.0
    assert summary.iqr_seconds == pytest.approx(49.5)
    with pytest.raises(ValueError, match="finite"):
        TimingSummary.from_samples((), (1.0, np.inf))


def test_timing_measurement_statuses_distinguish_measured_zero_and_unmeasured_regions():
    exact = run_case(_case())
    assert exact["timing"]["build"]["measurement_status"] == "explicit_zero"
    assert exact["timing"]["build"]["raw_seconds"] is None
    assert exact["timing"]["build"]["sample_count"] == 0
    assert exact["timing"]["force"]["measurement_status"] == "measured"
    assert exact["timing"]["integration"]["measurement_status"] == "not_applicable"
    assert exact["timing"]["integration"]["raw_seconds"] is None

    rejected = treepm_deferred_row(_case())
    assert {part["measurement_status"] for part in rejected["timing"].values()} == {"not_applicable"}
    assert all(part["sample_count"] == 0 and part["raw_seconds"] is None
               for part in rejected["timing"].values())


def test_inconsistent_measured_enclosing_total_is_preserved_as_failed_row(monkeypatch):
    import relativity_lpb.harness as harness
    clock = iter((0.0, 0.1, 1.1, 0.5))
    monkeypatch.setattr(harness, "perf_counter", lambda: next(clock))
    row = run_case(_case(warmup_count=0, repeat_count=1))
    assert row["status"] == "failed"
    assert "timing-region" in row["error_text"]
    assert row["timing"]["total"]["measurement_status"] == "not_measured"
    assert row["timing"]["total"]["raw_seconds"] is None


def test_canonical_accuracy_reports_worst_target_outside_timing_data():
    reference = np.array([[1.0, 0, 0], [0, 2.0, 0]])
    candidate = np.array([[1.0, 0, 0], [0, 4.0, 0]])
    metric = canonical_accuracy(reference, candidate, scale_floor=1e-12)
    assert metric == {"rms_relative": pytest.approx(2 / np.sqrt(5)),
                      "max_relative": pytest.approx(2 / (2 + 1e-12)),
                      "worst_target": 1}


def test_exact_bh_fmm_adapters_preserve_regions_telemetry_hashes_and_statuses():
    cases = [
        _case(),
        _case(solver="barnes_hut", mode="hierarchical",
              solver_parameters={"exact_mode": None, "theta": 0.5, "order": None,
                                 "bucket_capacity": 2, "max_depth": 8}),
        _case(solver="fmm", mode="hierarchical",
              solver_parameters={"exact_mode": False, "theta": None, "order": 1,
                                 "bucket_capacity": 2, "max_depth": 3}),
    ]
    rows = [run_case(case) for case in cases]
    assert [row["status"] for row in rows] == ["success"] * 3
    assert [row["solver"] for row in rows] == ["exact", "barnes_hut", "fmm"]
    for row in rows:
        assert set(row["timing"]) == {"build", "force", "integration", "total"}
        assert len(row["timing"]["force"]["raw_seconds"]) == 3
        assert len(row["timing"]["force"]["warmup_seconds"]) == 1
        assert row["accuracy"]["worst_target"] in range(16)
        assert len(row["body_order_hash"]) == len(row["fixture_hash"]) == 64
        assert evidence_hash(row) == row["evidence_hash"]
    assert rows[0]["timing"]["build"]["median_seconds"] == 0.0
    assert rows[1]["telemetry"]["node_count"] > 0
    assert rows[2]["telemetry"]["stage_counts"]["P2M"] > 0


@pytest.mark.parametrize(
    "case",
    [
        _case(solver="barnes_hut", mode="hierarchical",
              solver_parameters={"exact_mode": None, "theta": 0.8, "order": None,
                                 "bucket_capacity": 4, "max_depth": 8}),
        _case(solver="fmm", mode="hierarchical",
              solver_parameters={"exact_mode": False, "theta": None, "order": 1,
                                 "bucket_capacity": 4, "max_depth": 3}),
    ],
)
def test_hierarchical_all_direct_fallback_is_preserved_as_failed(case):
    row = run_case(case)
    assert row["status"] == "failed"
    assert row["accuracy"] is None
    assert "all-pairs fallback" in row["error_text"]
    direct_name = "direct_interactions" if case.solver == "barnes_hut" else "p2p_interactions"
    assert row["telemetry"][direct_name] == case.particle_count * (case.particle_count - 1)


def test_run_case_preserves_failed_row_with_exact_error_text(monkeypatch):
    import relativity_lpb.harness as harness
    def fail(*args, **kwargs):
        raise ValueError("deliberate failure")
    monkeypatch.setattr(harness, "exact_accelerations", fail)
    row = run_case(_case())
    assert row["status"] == "failed"
    assert row["error_text"] == "ValueError: deliberate failure"
    assert row["accuracy"] is None
    assert evidence_hash(row) == row["evidence_hash"]


def test_jsonl_roundtrip_validates_exact_counts_duplicates_hashes_and_omissions(tmp_path):
    rows = [run_case(_case()), treepm_deferred_row(_case())]
    expected = frozenset(row["case_hash"] for row in rows)
    plan_hash = matrix_plan_hash(expected)
    target = tmp_path / "evidence.jsonl"
    manifest = write_jsonl(target, rows, expected_case_hashes=expected,
                           expected_matrix_plan_hash=plan_hash)
    assert manifest["declared_row_count"] == 2
    loaded = read_jsonl(target, expected_case_hashes=expected,
                        expected_matrix_plan_hash=plan_hash)
    assert loaded["declared_row_count"] == loaded["parsed_row_count"] == 2
    assert {row["status"] for row in loaded["rows"]} == {"success", "rejected"}

    lines = target.read_text(encoding="utf-8").splitlines()
    target.write_text("\n".join([lines[0], lines[1], lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="count|duplicate|plan"):
        read_jsonl(target)

    write_jsonl(target, rows, expected_case_hashes=expected,
                expected_matrix_plan_hash=plan_hash)
    data = target.read_text(encoding="utf-8").replace(rows[0]["evidence_hash"], "0" * 64)
    target.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        read_jsonl(target)

    write_jsonl(target, rows, expected_case_hashes=expected,
                expected_matrix_plan_hash=plan_hash)
    lines = target.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1][:-1] + ',"status":"success"}'
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        read_jsonl(target)


def test_jsonl_is_canonically_sorted_and_bound_to_explicit_matrix_plan(tmp_path):
    rows = [run_case(_case()), treepm_deferred_row(_case())]
    expected = frozenset(row["case_hash"] for row in rows)
    plan_hash = matrix_plan_hash(expected)
    forward = tmp_path / "forward.jsonl"
    reverse = tmp_path / "reverse.jsonl"
    write_jsonl(forward, rows, expected_case_hashes=expected,
                expected_matrix_plan_hash=plan_hash)
    write_jsonl(reverse, reversed(rows), expected_case_hashes=expected,
                expected_matrix_plan_hash=plan_hash)
    assert forward.read_bytes() == reverse.read_bytes()

    with pytest.raises(ValueError, match="matrix plan.*omitted|omitted.*matrix plan"):
        write_jsonl(tmp_path / "omitted.jsonl", rows[:1], expected_case_hashes=expected,
                    expected_matrix_plan_hash=plan_hash)
    with pytest.raises(ValueError, match="matrix plan hash"):
        read_jsonl(forward, expected_case_hashes=expected,
                   expected_matrix_plan_hash="0" * 64)


def test_schema_rejects_missing_duplicate_nonfinite_and_overlapping_regions():
    row = run_case(_case())
    missing = dict(row); missing.pop("environment")
    with pytest.raises(ValueError, match="fields"):
        validate_document(missing)
    nonfinite = thaw_document(row); nonfinite["accuracy"]["rms_relative"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_document(nonfinite)
    overlap = thaw_document(row); overlap["timing"]["total"]["raw_seconds"][0] = 0.0
    total = overlap["timing"]["total"]
    rebuilt = TimingSummary.from_samples(total["warmup_seconds"], total["raw_seconds"])
    total.update({field: getattr(rebuilt, field) for field in (
        "measurement_status", "median_seconds", "mad_seconds", "iqr_seconds", "sample_count",
    )})
    with pytest.raises(ValueError, match="timing-region"):
        validate_document(overlap)
    missing_parameter = thaw_document(row); missing_parameter["solver_parameters"].pop("theta")
    missing_parameter["evidence_hash"] = evidence_hash(missing_parameter)
    with pytest.raises(ValueError, match="solver parameter fields"):
        validate_document(missing_parameter)
    corrupted_fixture = thaw_document(row); corrupted_fixture["fixture_hash"] = "f" * 64
    corrupted_fixture["evidence_hash"] = evidence_hash(corrupted_fixture)
    with pytest.raises(ValueError, match="fixture hash"):
        validate_document(corrupted_fixture)


def test_matched_accuracy_requires_identity_equation_and_both_targets_then_pareto_is_honest():
    exact = run_case(_case())
    bh = run_case(_case(solver="barnes_hut", mode="hierarchical",
        solver_parameters={"exact_mode": None, "theta": 0.5, "order": None,
                           "bucket_capacity": 2, "max_depth": 8}))
    assert eligible_matched_accuracy(exact, bh,
        rms_target=max(exact["accuracy"]["rms_relative"], bh["accuracy"]["rms_relative"]),
        max_target=max(exact["accuracy"]["max_relative"], bh["accuracy"]["max_relative"]))
    with pytest.raises(ValueError, match="both"):
        eligible_matched_accuracy(exact, bh, rms_target=1.0, max_target=None)
    changed = thaw_document(bh); changed["equation"] = "wrong"
    changed["evidence_hash"] = evidence_hash(changed)
    with pytest.raises(ValueError, match="equation"):
        eligible_matched_accuracy(exact, changed, rms_target=1.0, max_target=1.0)
    with pytest.raises(ValueError, match="equation"):
        pareto_front([bh, changed], rms_target=1.0, max_target=1.0)
    failed = thaw_document(bh)
    failed.update(status="failed", error_text="preserved failure", accuracy=None, telemetry={})
    for part in failed["timing"].values():
        part.update(measurement_status="not_measured", warmup_seconds=None, raw_seconds=None,
                    median_seconds=None, mad_seconds=None, iqr_seconds=None, sample_count=0)
    failed["evidence_hash"] = evidence_hash(failed)
    validate_document(failed)
    assert pareto_front([bh, failed], rms_target=1.0, max_target=1.0) == [bh]


@pytest.mark.parametrize(
    "different_case",
    [
        _case(gravitational_constant=2.0),
        _case(softening=0.1),
        _case(scale_floor=1e-9),
    ],
)
def test_matched_accuracy_requires_complete_scientific_cohort_identity(different_case):
    exact = run_case(_case())
    other = run_case(different_case)
    assert not eligible_matched_accuracy(exact, other, rms_target=1.0, max_target=1.0)
    with pytest.raises(ValueError, match="cohort identity"):
        pareto_front([exact, other], rms_target=1.0, max_target=1.0)


def test_matched_accuracy_requires_environment_and_timing_scope_identity():
    exact = thaw_document(run_case(_case()))
    other = thaw_document(run_case(_case()))
    other["environment"].update(os="Linux", cohort="cpu_non_windows")
    other["evidence_hash"] = evidence_hash(other)
    validate_document(other)
    assert not eligible_matched_accuracy(exact, other, rms_target=0.0, max_target=0.0)

    other = thaw_document(exact)
    other.update(warmup_count=2)
    other["timing"]["force"]["warmup_seconds"].append(
        other["timing"]["force"]["warmup_seconds"][-1]
    )
    other["timing"]["total"]["warmup_seconds"].append(
        other["timing"]["total"]["warmup_seconds"][-1]
    )
    for name in ("force", "total"):
        samples = other["timing"][name]
        rebuilt = TimingSummary.from_samples(samples["warmup_seconds"], samples["raw_seconds"])
        samples.update({field: getattr(rebuilt, field) for field in (
            "measurement_status", "median_seconds", "mad_seconds", "iqr_seconds", "sample_count",
        )})
    rebuilt_case = replace(_case(), warmup_count=2)
    other["case_hash"] = case_hash(rebuilt_case)
    other["evidence_hash"] = evidence_hash(other)
    validate_document(other)
    assert not eligible_matched_accuracy(exact, other, rms_target=0.0, max_target=0.0)


def test_velocity_verlet_observation_separately_instruments_two_forces_and_updates():
    observation = run_integration_observation(_case(), dt=1e-4, steps=2)
    assert isinstance(observation, IntegrationObservation)
    assert observation.integrator == "velocity_verlet"
    assert observation.steps == 2
    assert observation.energy_drift_label == "signed_relative_total_energy_drift"
    assert observation.momentum_drift_label == "relative_total_momentum_norm_drift"
    assert observation.force_seconds >= 0.0
    assert observation.integration_update_seconds >= 0.0
    assert observation.total_seconds >= observation.force_seconds + observation.integration_update_seconds
    assert not hasattr(observation, "integration_seconds")


def test_validator_strictly_recomputes_attached_integration_observation():
    from dataclasses import asdict
    row = thaw_document(run_case(_case()))
    row["integration_observation"] = asdict(
        run_integration_observation(_case(), dt=1e-4, steps=2)
    )
    row["evidence_hash"] = evidence_hash(row)
    validate_document(row)

    forged = thaw_document(row)
    forged["integration_observation"]["final_energy"] += 1.0
    forged["evidence_hash"] = evidence_hash(forged)
    with pytest.raises(ValueError, match="integration observation"):
        validate_document(forged)

    conflated = thaw_document(row)
    conflated["integration_observation"]["total_seconds"] = 0.0
    conflated["evidence_hash"] = evidence_hash(conflated)
    with pytest.raises(ValueError, match="integration.*timing"):
        validate_document(conflated)


def test_small_smoke_matrix_has_exact_rows_and_no_false_conclusion(tmp_path):
    target = tmp_path / "smoke.jsonl"
    report = run_smoke_matrix(target, fixtures=("uniform",), seeds=(0,),
                              particle_counts=(16,), warmup_count=1, repeat_count=3)
    # exact + 2 BH theta points + 1 bounded FMM point + deferred TreePM
    assert report["declared_row_count"] == report["parsed_row_count"] == 5
    assert report["status_counts"] == {"success": 4, "rejected": 1, "failed": 0}
    assert report["conclusion"] == "implementation_smoke_only_no_performance_conclusion"
    assert report["unsupported_metrics"]
    loaded = read_jsonl(target)
    assert len(loaded["rows"]) == 5
    for row in loaded["rows"]:
        if row["solver"] == "barnes_hut":
            assert row["telemetry"]["accepted_aggregates"] > 0
            assert row["telemetry"]["direct_interactions"] < 16 * 15
        if row["solver"] == "fmm":
            assert row["telemetry"]["m2l_interactions"] > 0
            assert row["telemetry"]["p2p_interactions"] < 16 * 15
