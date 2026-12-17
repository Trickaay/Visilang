"""Synchronization Contract Slice 5: bounded checking and POR calibration."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace

import pytest

from relativity_kernel_dsl.synchronization_abstract_machine_v1 import WeakeningModeV1
from relativity_kernel_dsl.synchronization_model_check_v1 import (
    AdversarialScheduleEvidenceV1,
    BoundedCheckEvidenceV1,
    CheckStatusV1,
    ModelActionV1,
    ModelCheckErrorV1,
    PORCalibrationEvidenceV1,
    ReducedProtocolConfigV1,
    TerminalOutcomeV1,
    calibrate_por_v1,
    canonical_reduced_configs_v1,
    explore_full_v1,
    explore_por_v1,
    replay_counterexample_v1,
    run_adversarial_slice4_v1,
    validate_adversarial_evidence_v1,
    validate_bounded_check_evidence_v1,
    validate_por_calibration_v1,
)

ERROR = "invalid Synchronization-v1 model-check candidate"
MODES = tuple(WeakeningModeV1)


def _config(*, lanes=2, stripes=1, items=2, keys=(0, 1), mode=None, cap=200_000):
    return ReducedProtocolConfigV1(
        lanes=lanes,
        bins=lanes * stripes,
        stripes=stripes,
        items=items,
        keys=keys,
        weakening=mode,
        state_cap=cap,
    )


def _walk(value):
    if type(value) is tuple:
        for item in value:
            yield from _walk(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk(getattr(value, field.name))


def test_full_checker_is_deterministic_unpruned_and_canonical_state_hashed():
    config = _config()
    first = explore_full_v1(config)
    second = explore_full_v1(config)
    assert type(first) is BoundedCheckEvidenceV1 and first == second
    assert first.status is CheckStatusV1.COMPLETE
    assert first.strategy == "full_unpruned"
    assert first.states_reached > 1 and first.transitions_explored >= first.states_reached - 1
    assert first.transitions_pruned == 0
    assert first.state_hash == second.state_hash and len(first.state_hash) == 64
    assert first.outcomes == (TerminalOutcomeV1.CORRECT,)
    assert first.counterexample is None
    assert first.claim == "enumerated_reduced_models_only"
    validate_bounded_check_evidence_v1(first)


def test_all_canonical_reduced_models_are_complete_correct_and_por_calibrated():
    configs = canonical_reduced_configs_v1()
    assert configs and {(config.lanes, config.stripes) for config in configs} == {
        (lanes, stripes) for lanes in (2, 3, 4) for stripes in (1, 2)
    }
    assert all(config.weakening is None for config in configs)
    frozen_counts_and_hashes = {
        (2, 1): (20, 28, "45202e7b19204bc8cebc45324112357e2e39905c128d496ea74f930c13dbd281"),
        (2, 2): (39, 60, "55becdcbcd837044034de4b1a0a17f7146b6ddd53adf0b6d100432304df657bc"),
        (3, 1): (60, 120, "1fe7df75771c4c1b62e6a4915c914fd83a7bb117315837d352e7efa112775167"),
        (3, 2): (153, 342, "a3762561bf90e06652e692f857c10605055ae4141e0a9fd57e03ac66498c0892"),
        (4, 1): (176, 464, "8435a7a168eb1f59e76545af44683540a4a2da51aa7efb8ba5aedd8aba4a9218"),
        (4, 2): (591, 1752, "538b31cf329d75149bbfef59b5a4fcfe6c0b1a64764d1458e5f5c21782e1b2d0"),
    }
    for config in configs:
        full = explore_full_v1(config)
        calibration = calibrate_por_v1(config)
        assert (full.states_reached, full.transitions_explored, full.state_hash) == frozen_counts_and_hashes[(config.lanes, config.stripes)]
        assert full.status is CheckStatusV1.COMPLETE
        assert full.outcomes == (TerminalOutcomeV1.CORRECT,)
        assert calibration.status is CheckStatusV1.COMPLETE
        assert calibration.outcome_classes_equal is True
        assert calibration.counterexample_presence_equal is True
        assert calibration.calibrated is True
        assert calibration.full.state_hash == full.state_hash
        validate_por_calibration_v1(calibration)


@pytest.mark.parametrize("mode", MODES)
def test_each_weakening_is_exhaustively_refuted_with_minimal_replayable_witness(mode):
    config = _config(keys=(0, 0), mode=mode)
    full = explore_full_v1(config)
    assert full.status is CheckStatusV1.COMPLETE
    assert full.counterexample is not None
    assert TerminalOutcomeV1.CORRECT not in full.outcomes or len(full.outcomes) > 1
    witness = full.counterexample
    assert witness.weakening is mode
    assert witness.schedule == tuple(sorted(witness.schedule, key=lambda action: action.sequence))
    assert tuple(action.sequence for action in witness.schedule) == tuple(range(len(witness.schedule)))
    assert replay_counterexample_v1(config, witness) == witness.outcome
    if mode is WeakeningModeV1.FENCE_ONLY:
        assert any(action.operation == "fence_b0" for action in witness.schedule)
        assert any(action.operation == "fence_b1" for action in witness.schedule)
    if mode is WeakeningModeV1.OVERLAPPING_ACCESS:
        assert witness.outcome is TerminalOutcomeV1.RACE
        assert witness.schedule[-1].operation == "atomic_add"
    # Breadth-first exploration makes the first bad witness shortest; deleting its
    # final action cannot reproduce the same bad terminal classification.
    assert replay_counterexample_v1(config, replace(witness, schedule=witness.schedule[:-1]), require_terminal=False) != witness.outcome
    calibration = calibrate_por_v1(config)
    assert calibration.calibrated is True
    assert calibration.counterexample_presence_equal is True


def test_por_never_prunes_dependent_same_bin_atomic_actions():
    config = _config(items=2, keys=(0, 0))
    por = explore_por_v1(config)
    assert por.status is CheckStatusV1.COMPLETE
    assert por.dependent_pairs_seen > 0
    assert por.dependent_pairs_pruned == 0
    assert por.outcomes == (TerminalOutcomeV1.CORRECT,)


def test_por_unsound_policy_mutation_is_caught_by_full_calibration():
    config = _config(keys=(0, 0), mode=WeakeningModeV1.NON_ATOMIC_RMW)
    calibration = calibrate_por_v1(config, policy="unsound_first_enabled")
    assert type(calibration) is PORCalibrationEvidenceV1
    assert calibration.status is CheckStatusV1.INCOMPLETE
    assert calibration.calibrated is False
    assert not (calibration.outcome_classes_equal and calibration.counterexample_presence_equal)
    with pytest.raises(ModelCheckErrorV1, match=ERROR):
        validate_por_calibration_v1(calibration)


def test_cap_exceed_is_incomplete_and_can_never_validate_as_pass():
    evidence = explore_full_v1(_config(cap=1))
    assert evidence.status is CheckStatusV1.INCOMPLETE
    assert evidence.cap_exceeded is True
    assert evidence.outcomes == ()
    with pytest.raises(ModelCheckErrorV1, match=ERROR):
        validate_bounded_check_evidence_v1(evidence)


def test_records_are_exact_frozen_slotted_tuple_only_and_validators_reject_attacks():
    evidence = explore_full_v1(_config())
    calibration = calibrate_por_v1(_config())
    records = tuple(_walk((evidence, calibration)))
    assert records and all(not hasattr(record, "__dict__") for record in records)
    assert all(
        type(getattr(record, field.name)) not in {list, dict, set}
        for record in records for field in fields(record)
    )
    with pytest.raises(FrozenInstanceError):
        evidence.states_reached = 0

    attacks = (
        object(),
        replace(evidence, states_reached=True),
        replace(evidence, outcomes=list(evidence.outcomes)),
        replace(evidence, state_hash="0" * 64),
        replace(evidence, cap_exceeded=True),
    )
    for attack in attacks:
        with pytest.raises(ModelCheckErrorV1, match=ERROR):
            validate_bounded_check_evidence_v1(attack)

    cyclic = replace(evidence, counterexample=None)
    object.__setattr__(cyclic, "counterexample", cyclic)
    with pytest.raises(ModelCheckErrorV1, match=ERROR):
        validate_bounded_check_evidence_v1(cyclic)


@pytest.mark.parametrize(
    "change",
    (
        {"lanes": True}, {"lanes": 1}, {"lanes": 5}, {"bins": True},
        {"bins": 3}, {"stripes": 0}, {"items": -1}, {"items": 3},
        {"keys": [0, 1]}, {"keys": (0, True)}, {"keys": (0, 2)},
        {"weakening": "missing_b0"}, {"state_cap": True}, {"state_cap": 0},
    ),
)
def test_config_exact_type_bool_mutable_and_range_attacks_fail_closed(change):
    values = dict(lanes=2, bins=2, stripes=1, items=2, keys=(0, 1), weakening=None, state_cap=100)
    values.update(change)
    with pytest.raises(ModelCheckErrorV1, match=ERROR):
        explore_full_v1(ReducedProtocolConfigV1(**values))


def test_adversarial_full_size_slice4_runs_are_deterministic_and_explicitly_non_exhaustive():
    first = run_adversarial_slice4_v1(schedule_count=8)
    second = run_adversarial_slice4_v1(schedule_count=8)
    assert type(first) is AdversarialScheduleEvidenceV1 and first == second
    assert first.lanes == 64 and first.items == 256 and first.schedule_count == 8
    assert first.all_correct is True
    assert first.exhaustive is False
    assert first.claim == "adversarial_non_exhaustive_slice4_only"
    assert len(first.schedule_hashes) == 8 and len(set(first.schedule_hashes)) == 8
    validate_adversarial_evidence_v1(first)


def test_evidence_scope_denies_compiler_driver_hardware_and_full_size_exhaustive_proof():
    evidence = explore_full_v1(_config())
    assert evidence.claim == "enumerated_reduced_models_only"
    for forbidden in ("compiler", "driver", "hardware", "full_size_exhaustive", "oracle"):
        assert not hasattr(evidence, forbidden)
