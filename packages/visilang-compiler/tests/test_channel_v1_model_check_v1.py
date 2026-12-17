"""ChannelV1 recording contract Slice 13: bounded differential model evidence."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import inspect
import json
import os
import subprocess
import sys

import pytest

from relativity_kernel_dsl.channel_v1_model_check_v1 import (
    MODEL_CHECK_MUTANTS_V1,
    ModelCheckEvidenceV1,
    ModelCheckStatusV1,
    MutantWitnessV1,
    run_channel_v1_model_check_v1,
)


REQUIRED_MUTANTS = (
    "lowest_free_not_cyclic",
    "publish_callback_order",
    "publish_at_submit",
    "failure_clears_current",
    "stale_success_publishes",
    "failure_counted_drop",
    "abort_counted_drop",
    "backpressure_counted_drop",
    "missing_drop",
    "duplicate_drop",
    "missing_skip",
    "duplicate_skip",
    "second_hold",
    "free_held_superseded",
    "held_current_release_free",
    "accept_copied_id",
    "accept_stale_id",
    "conflate_slot_epoch_generation",
    "counter_wrap",
    "unknown_mutation_clean",
    "mixed_empty",
    "stage_as_completion",
    "close_held",
    "close_inflight",
)


def test_reference_is_clean_room_and_evidence_records_are_exact_immutable():
    import relativity_kernel_dsl.channel_v1_model_check_v1 as module

    source = inspect.getsource(module)
    reference_source = source.split("# CANDIDATE ADAPTER", 1)[0]
    assert "channel_v1" not in reference_source
    assert "resource_model" not in reference_source
    assert MODEL_CHECK_MUTANTS_V1 == REQUIRED_MUTANTS
    assert tuple(field.name for field in fields(MutantWitnessV1)) == (
        "mutant", "trace", "command_index", "difference", "witness_sha256",
    )
    assert tuple(field.name for field in fields(ModelCheckEvidenceV1)) == (
        "status", "bfs_depth", "directed_depth", "command_cap", "state_cap",
        "states_explored", "transitions_checked", "actual_machine_commands", "directed_trace_count",
        "directed_steps_checked", "candidate_sha256", "reference_sha256",
        "evidence_sha256", "mutant_witnesses", "incomplete_reason",
    )
    evidence = run_channel_v1_model_check_v1()
    assert evidence.status is ModelCheckStatusV1.COMPLETE
    assert evidence.bfs_depth == 6 and evidence.directed_depth == 24
    assert evidence.command_cap > evidence.transitions_checked
    assert evidence.actual_machine_commands > evidence.transitions_checked
    assert evidence.command_cap > evidence.actual_machine_commands
    assert evidence.state_cap > evidence.states_explored
    assert evidence.incomplete_reason is None
    assert not hasattr(evidence, "__dict__")
    with pytest.raises(FrozenInstanceError):
        evidence.status = ModelCheckStatusV1.INCOMPLETE  # type: ignore[misc]


def test_bounded_differential_matches_every_projection_and_kills_each_mutant_once():
    evidence = run_channel_v1_model_check_v1()
    assert evidence.states_explored > 100
    assert evidence.transitions_checked > evidence.states_explored
    assert evidence.directed_trace_count >= 5
    assert evidence.directed_steps_checked >= 40
    assert tuple(witness.mutant for witness in evidence.mutant_witnesses) == REQUIRED_MUTANTS
    assert len({witness.witness_sha256 for witness in evidence.mutant_witnesses}) == len(REQUIRED_MUTANTS)
    for witness in evidence.mutant_witnesses:
        assert witness.trace
        assert 0 <= witness.command_index < len(witness.trace) <= 24
        assert witness.difference
        assert len(witness.witness_sha256) == 64
    assert all(len(value) == 64 for value in (
        evidence.candidate_sha256, evidence.reference_sha256, evidence.evidence_sha256,
    ))


def test_candidate_adapter_drives_real_machine_and_never_calls_reference(monkeypatch):
    import relativity_kernel_dsl.channel_v1_model_check_v1 as module
    from relativity_kernel_dsl.channel_v1_recording_v1 import ChannelRecordingMachineV1

    touched = False
    def sentinel(_self):
        nonlocal touched
        touched = True
        raise AssertionError("REAL_MACHINE_TOUCHED")

    monkeypatch.setattr(ChannelRecordingMachineV1, "producer_reserve", sentinel)
    with pytest.raises(AssertionError, match="REAL_MACHINE_TOUCHED"):
        run_channel_v1_model_check_v1(bfs_depth=2)
    assert touched
    adapter_source = inspect.getsource(module._CandidateHarness.step)
    assert "_reference_step" not in adapter_source


def test_mutants_are_executable_candidate_faults_not_projection_edits():
    import relativity_kernel_dsl.channel_v1_model_check_v1 as module

    assert not hasattr(module, "_mutate_projection")
    assert set(module._EXECUTABLE_FAULTS) == set(REQUIRED_MUTANTS)
    evidence = run_channel_v1_model_check_v1(bfs_depth=2)
    assert tuple(w.mutant for w in evidence.mutant_witnesses) == REQUIRED_MUTANTS


def test_each_fault_replays_real_candidate_and_diverges_from_independent_reference(monkeypatch):
    import relativity_kernel_dsl.channel_v1_model_check_v1 as module
    from relativity_kernel_dsl.channel_v1_recording_v1 import ChannelRecordingMachineV1

    original = ChannelRecordingMachineV1.producer_reserve
    calls = 0
    def counted(self):
        nonlocal calls
        calls += 1
        return original(self)
    monkeypatch.setattr(ChannelRecordingMachineV1, "producer_reserve", counted)

    for mutant in REQUIRED_MUTANTS:
        before = calls
        trace = module._mutant_trace(mutant)
        state = module._initial(mutant == "mixed_empty", near_u64=mutant == "counter_wrap")
        harness = module._EXECUTABLE_FAULTS[mutant]()
        for command in trace:
            next_state, result = module._reference_step(state, command)
            expected = module._projection(next_state, result)
            observed = harness.step(command)
            if observed != expected:
                break
            state = replace(next_state, fact_suffix=())
        else:
            pytest.fail(f"executable fault survived: {mutant}")
        assert calls > before and harness.actual_steps > 0


def test_real_candidate_covers_runtime_work_and_zero_noop_without_runtime_identity():
    import relativity_kernel_dsl.channel_v1_model_check_v1 as module

    nonzero = module._CandidateHarness(False)
    for command in ("reserve", "submit", "reserve", "submit", "success_1",
                    "success_0", "acquire", "reserve", "submit",
                    "failed_poison_2", "release"):
        nonzero.step(command)
    assert nonzero.actual_steps == 11
    assert nonzero.arena.runtime_operation_count_for_testing() > 0

    zero = module._CandidateHarness(True)
    for command in ("reserve", "submit", "acquire", "release"):
        zero.step(command)
    assert zero.actual_steps == 4
    assert zero.arena.runtime_operation_count_for_testing() == 0


def test_caps_fail_closed_as_incomplete_not_pass():
    command_limited = run_channel_v1_model_check_v1(command_cap=1)
    state_limited = run_channel_v1_model_check_v1(state_cap=1)
    for evidence, reason in (
        (command_limited, "COMMAND_CAP_EXHAUSTED"),
        (state_limited, "STATE_CAP_EXHAUSTED"),
    ):
        assert evidence.status is ModelCheckStatusV1.INCOMPLETE
        assert evidence.incomplete_reason == reason
        assert evidence.mutant_witnesses == ()


def test_fresh_process_and_hash_seed_are_deterministic():
    script = """
import json
import os
import sys
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from relativity_kernel_dsl.channel_v1_model_check_v1 import run_channel_v1_model_check_v1
v = run_channel_v1_model_check_v1()
print(json.dumps({
    'counts': [v.states_explored, v.transitions_checked, v.actual_machine_commands,
               v.directed_steps_checked],
    'hashes': [v.candidate_sha256, v.reference_sha256, v.evidence_sha256],
    'witnesses': [w.witness_sha256 for w in v.mutant_witnesses],
}, sort_keys=True, separators=(',', ':')))
"""
    outputs = []
    for seed in ("1", "77"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        outputs.append(subprocess.check_output(
            [sys.executable, "-c", script], cwd=os.getcwd(), env=env, text=True,
        ).strip())
    assert outputs[0] == outputs[1]
    payload = json.loads(outputs[0])
    assert hashlib.sha256(outputs[0].encode()).hexdigest()
    assert payload["counts"][0] > 100
