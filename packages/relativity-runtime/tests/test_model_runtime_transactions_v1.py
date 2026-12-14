from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_load_v1 import ModelLoadErrorV1
from relativity_kernel_dsl.model_runtime_session_v1 import SessionErrorV1, SessionStateV1
from relativity_kernel_dsl.model_runtime_transactions_v1 import (
    CancellationObservationV1,
    CommandAttemptFactV1,
    CommandControlV1,
    CommandFailedCleanV1,
    CommandNameV1,
    CommandPoisonedV1,
    CommandResolutionFactV1,
    CommandStageV1,
    CommandSuccessV1,
    CommandCancelledV1,
    ProviderOutcomeV1,
    SessionTransactionTelemetryV1,
)
from tests.test_model_runtime_session_decode_v1 import fixture


def control(command: CommandNameV1, stage: CommandStageV1, *,
            cancellation: CancellationObservationV1 = CancellationObservationV1.NONE,
            provider_outcome: ProviderOutcomeV1 = ProviderOutcomeV1.SUCCESS,
            partial_layers: int = 0) -> CommandControlV1:
    return CommandControlV1(command, stage, cancellation, provider_outcome, partial_layers)


def code(call) -> str:
    with pytest.raises((SessionErrorV1, ModelLoadErrorV1)) as caught:
        call()
    return caught.value.diagnostics[0].code


def open_success(runtime, model, plan):
    result = runtime.open_session(model, plan, control=control(
        CommandNameV1.OPEN, CommandStageV1.OPEN_COMMIT))
    assert type(result) is CommandSuccessV1
    return result.capability_after


def prefill_success(runtime, session, tokens=(256, 1)):
    result = runtime.prefill_session(session, tokens, expected_revision=session.revision,
                                     control=control(CommandNameV1.PREFILL,
                                                     CommandStageV1.PREFILL_COMMIT))
    assert type(result) is CommandSuccessV1
    return result


def test_slice7_control_and_result_records_are_exact_closed_immutable_types():
    expected_cancellation = ("NONE", "BEFORE_PROVIDER", "BEFORE_COMMIT", "AFTER_COMMIT")
    expected_provider = ("SUCCESS", "FAILED_CLEAN", "FAILED_MUTATION_POSSIBLE", "UNEXPECTED")
    assert tuple(item.value for item in CancellationObservationV1) == expected_cancellation
    assert tuple(item.value for item in ProviderOutcomeV1) == expected_provider
    assert tuple(item.value for item in CommandNameV1) == ("OPEN", "PREFILL", "DECODE", "CLOSE")
    assert tuple(item.value for item in CommandStageV1) == (
        "OPEN_VALIDATION", "OPEN_PROVIDER", "OPEN_STAGING", "OPEN_EVIDENCE", "OPEN_COMMIT",
        "PREFILL_VALIDATION", "PREFILL_PROVIDER", "PREFILL_STAGING", "PREFILL_EVIDENCE", "PREFILL_COMMIT",
        "DECODE_VALIDATION", "DECODE_PROVIDER", "DECODE_STAGING", "DECODE_EVIDENCE", "DECODE_COMMIT",
        "CLOSE_PROVIDER",
    )
    item = control(CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER)
    for record in (CommandControlV1, CommandAttemptFactV1, CommandResolutionFactV1,
                   CommandSuccessV1, CommandCancelledV1, CommandFailedCleanV1,
                   CommandPoisonedV1, SessionTransactionTelemetryV1):
        assert record.__dataclass_params__.frozen and "__dict__" not in record.__slots__
    with pytest.raises(FrozenInstanceError):
        item.partial_layers = 1
    with pytest.raises(TypeError):
        CommandControlV1("PREFILL", CommandStageV1.PREFILL_PROVIDER,
                         CancellationObservationV1.NONE, ProviderOutcomeV1.SUCCESS, 0)
    with pytest.raises(ValueError, match="MR010"):
        CommandControlV1(CommandNameV1.PREFILL, CommandStageV1.OPEN_PROVIDER,
                         CancellationObservationV1.NONE, ProviderOutcomeV1.SUCCESS, 0)


@pytest.mark.parametrize(("stage", "observation", "provider_seen"), (
    (CommandStageV1.PREFILL_VALIDATION, CancellationObservationV1.BEFORE_PROVIDER, False),
    (CommandStageV1.PREFILL_PROVIDER, CancellationObservationV1.BEFORE_PROVIDER, False),
    (CommandStageV1.PREFILL_STAGING, CancellationObservationV1.BEFORE_COMMIT, True),
    (CommandStageV1.PREFILL_EVIDENCE, CancellationObservationV1.BEFORE_COMMIT, True),
    (CommandStageV1.PREFILL_COMMIT, CancellationObservationV1.BEFORE_COMMIT, True),
))
def test_slice7_prefill_cancel_before_commit_is_exact_unchanged_and_never_success(stage, observation, provider_seen):
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    before = runtime.inspect_evidence(fresh)
    result = runtime.prefill_session(
        fresh, (256, 7), expected_revision=0,
        control=control(CommandNameV1.PREFILL, stage, cancellation=observation),
    )
    assert type(result) is CommandCancelledV1 and result.outcome == "CANCELLED"
    assert result.capability_after is fresh and runtime.inspect_session(fresh) is fresh
    assert runtime.inspect_evidence(fresh).snapshot == before.snapshot
    assert result.next_logits is None and result.success is False
    assert ("prefill" in provider.observations) is provider_seen
    assert tuple(type(fact) for fact in runtime.transaction_ledger[-2:]) == (
        CommandAttemptFactV1, CommandResolutionFactV1)
    assert runtime.transaction_ledger[-1].outcome == "CANCELLED"


@pytest.mark.parametrize("stage", (
    CommandStageV1.OPEN_VALIDATION, CommandStageV1.OPEN_PROVIDER,
    CommandStageV1.OPEN_STAGING, CommandStageV1.OPEN_EVIDENCE,
    CommandStageV1.OPEN_COMMIT,
))
def test_slice7_open_failed_clean_or_unexpected_before_provider_never_publishes(stage):
    runtime, provider, _, model, plan = fixture()
    outcome = ProviderOutcomeV1.FAILED_CLEAN if stage is CommandStageV1.OPEN_PROVIDER else ProviderOutcomeV1.UNEXPECTED
    result = runtime.open_session(model, plan, control=control(CommandNameV1.OPEN, stage,
                                                               provider_outcome=outcome))
    if stage is CommandStageV1.OPEN_PROVIDER:
        assert type(result) is CommandFailedCleanV1
    elif stage is CommandStageV1.OPEN_VALIDATION:
        assert type(result) is CommandFailedCleanV1
    else:
        assert type(result) is CommandPoisonedV1
        assert result.capability_after is None  # no public session existed to poison
    assert runtime.next_session_id == 1 and runtime.loaded_sessions == ()
    assert not any(type(fact) is CommandResolutionFactV1 and fact.outcome == "SUCCESS"
                   for fact in runtime.transaction_ledger)


@pytest.mark.parametrize("operation", (CommandNameV1.PREFILL, CommandNameV1.DECODE))
@pytest.mark.parametrize("outcome", (
    ProviderOutcomeV1.FAILED_CLEAN,
    ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE,
    ProviderOutcomeV1.UNEXPECTED,
))
def test_slice7_provider_outcomes_are_clean_or_poison_exactly(operation, outcome):
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    current = fresh
    if operation is CommandNameV1.DECODE:
        current = prefill_success(runtime, fresh).capability_after
    before = runtime.inspect_evidence(current)
    stage = (CommandStageV1.PREFILL_PROVIDER if operation is CommandNameV1.PREFILL
             else CommandStageV1.DECODE_PROVIDER)
    call = (lambda: runtime.prefill_session(current, (2,), expected_revision=current.revision,
                                             control=control(operation, stage, provider_outcome=outcome)))
    if operation is CommandNameV1.DECODE:
        call = lambda: runtime.decode_one(current, (2,), expected_revision=current.revision,
                                          control=control(operation, stage, provider_outcome=outcome))
    result = call()
    if outcome is ProviderOutcomeV1.FAILED_CLEAN:
        assert type(result) is CommandFailedCleanV1
        assert result.capability_after is current
        assert runtime.inspect_evidence(current).snapshot == before.snapshot
    else:
        assert type(result) is CommandPoisonedV1
        poisoned = result.capability_after
        assert poisoned.revision == current.revision + 1
        assert poisoned.state is SessionStateV1.POISONED
        assert code(lambda: runtime.inspect_session(poisoned)) == "MR010"
        evidence = runtime.inspect_evidence(poisoned)
        assert evidence.authoritative_state is False
        assert all(item.initialized_intervals == () for item in evidence.snapshot.kv_buffers)
        assert evidence.snapshot.next_logits == b""
        assert code(lambda: runtime.prefill_session(poisoned, (1,), expected_revision=poisoned.revision)) == "MR010"
        assert code(lambda: runtime.decode_one(poisoned, (1,), expected_revision=poisoned.revision)) == "MR010"
        assert code(lambda: runtime.inspect_evidence(current)) == "MR010"
    resolution = runtime.transaction_ledger[-1]
    assert type(resolution) is CommandResolutionFactV1
    assert resolution.provider_outcome is outcome
    assert resolution.diagnostic_code == ("MR011" if outcome is not ProviderOutcomeV1.FAILED_CLEAN
                                          else "MR011")


def test_slice7_partial_multilayer_provider_staging_poison_never_publishes_half_kv():
    runtime, _, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    before = runtime.inspect_evidence(fresh).snapshot
    result = runtime.prefill_session(
        fresh, (256, 9), expected_revision=0,
        control=control(CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
                        provider_outcome=ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE,
                        partial_layers=1),
    )
    assert type(result) is CommandPoisonedV1
    evidence = runtime.inspect_evidence(result.capability_after)
    assert tuple(item.data for item in evidence.quarantined_snapshot.kv_buffers) == tuple(
        item.data for item in before.kv_buffers)
    assert all(item.data == bytes(256) and item.initialized_intervals == ()
               for item in evidence.snapshot.kv_buffers)
    assert result.next_logits is None


@pytest.mark.parametrize(("stage", "observation", "provider_seen"), (
    (CommandStageV1.DECODE_VALIDATION, CancellationObservationV1.BEFORE_PROVIDER, False),
    (CommandStageV1.DECODE_PROVIDER, CancellationObservationV1.BEFORE_PROVIDER, False),
    (CommandStageV1.DECODE_STAGING, CancellationObservationV1.BEFORE_COMMIT, True),
    (CommandStageV1.DECODE_EVIDENCE, CancellationObservationV1.BEFORE_COMMIT, True),
    (CommandStageV1.DECODE_COMMIT, CancellationObservationV1.BEFORE_COMMIT, True),
))
def test_slice7_decode_cancellation_at_every_stage_never_partially_commits(stage, observation, provider_seen):
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    active = prefill_success(runtime, fresh).capability_after
    before = runtime.inspect_evidence(active).snapshot
    result = runtime.decode_one(
        active, (9,), expected_revision=active.revision,
        control=control(CommandNameV1.DECODE, stage, cancellation=observation),
    )
    assert type(result) is CommandCancelledV1
    assert result.capability_after is active
    assert runtime.inspect_evidence(active).snapshot == before
    assert (provider.observations[-1] == "decode_one") is provider_seen


@pytest.mark.parametrize("stage", (
    CommandStageV1.DECODE_VALIDATION, CommandStageV1.DECODE_PROVIDER,
    CommandStageV1.DECODE_STAGING, CommandStageV1.DECODE_EVIDENCE,
    CommandStageV1.DECODE_COMMIT,
))
@pytest.mark.parametrize("outcome", (
    ProviderOutcomeV1.FAILED_CLEAN,
    ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE,
    ProviderOutcomeV1.UNEXPECTED,
))
def test_slice7_decode_provider_outcome_matrix_is_fail_closed_at_every_stage(stage, outcome):
    runtime, _, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    active = prefill_success(runtime, fresh).capability_after
    before = runtime.inspect_evidence(active).snapshot
    result = runtime.decode_one(
        active, (9,), expected_revision=active.revision,
        control=control(CommandNameV1.DECODE, stage, provider_outcome=outcome),
    )
    provider_observed = stage is not CommandStageV1.DECODE_VALIDATION
    poison_expected = provider_observed and outcome in (
        ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE, ProviderOutcomeV1.UNEXPECTED)
    if poison_expected:
        assert type(result) is CommandPoisonedV1
        assert result.capability_after.state is SessionStateV1.POISONED
    else:
        assert type(result) is CommandFailedCleanV1
        assert result.capability_after is active
        assert runtime.inspect_evidence(active).snapshot == before
    assert runtime.transaction_ledger[-1].provider_observed is provider_observed


def test_slice7_close_cancellation_before_provider_and_after_commit_rule():
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    cancelled = runtime.close_session(fresh, control=control(
        CommandNameV1.CLOSE, CommandStageV1.CLOSE_PROVIDER,
        cancellation=CancellationObservationV1.BEFORE_PROVIDER))
    assert type(cancelled) is CommandCancelledV1
    assert provider.session_close_count == 0 and runtime.inspect_session(fresh) is fresh
    committed = runtime.close_session(fresh, control=control(
        CommandNameV1.CLOSE, CommandStageV1.CLOSE_PROVIDER,
        cancellation=CancellationObservationV1.AFTER_COMMIT))
    assert type(committed) is CommandSuccessV1
    assert committed.capability_after.state is SessionStateV1.CLOSED
    assert provider.session_close_count == 1


def test_slice7_after_commit_cancellation_returns_committed_success_and_new_capability():
    runtime, _, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    result = runtime.prefill_session(
        fresh, (256, 3), expected_revision=0,
        control=control(CommandNameV1.PREFILL, CommandStageV1.PREFILL_COMMIT,
                        cancellation=CancellationObservationV1.AFTER_COMMIT),
    )
    assert type(result) is CommandSuccessV1 and result.outcome == "SUCCESS"
    assert result.capability_after.revision == 1
    assert runtime.inspect_session(result.capability_after) is result.capability_after
    assert runtime.transaction_ledger[-1].outcome == "SUCCESS"


def test_slice7_close_is_provider_once_atomic_idempotent_and_release_interlocked():
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    assert code(lambda: runtime.release_model(model)) == "MR010"
    closed = runtime.close_session(fresh)
    assert type(closed) is CommandSuccessV1
    tombstone = closed.capability_after
    assert tombstone.state is SessionStateV1.CLOSED and tombstone.revision == 1
    assert provider.session_close_count == 1 and runtime.loaded_sessions == ()
    assert runtime.close_session(fresh) is closed
    assert runtime.close_session(tombstone) is closed
    assert provider.session_close_count == 1
    assert code(lambda: runtime.close_session(replace(fresh))) == "MR010"
    assert code(lambda: runtime.close_session(replace(tombstone))) == "MR010"
    released = runtime.release_model(model)
    assert released.status.value == "RELEASED"


@pytest.mark.parametrize("outcome", (ProviderOutcomeV1.FAILED_CLEAN,
                                     ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE))
def test_slice7_close_failure_clean_preserves_or_possible_mutation_poisons_then_close_succeeds(outcome):
    runtime, provider, _, model, plan = fixture()
    fresh = open_success(runtime, model, plan)
    failed = runtime.close_session(fresh, control=control(
        CommandNameV1.CLOSE, CommandStageV1.CLOSE_PROVIDER, provider_outcome=outcome))
    if outcome is ProviderOutcomeV1.FAILED_CLEAN:
        assert type(failed) is CommandFailedCleanV1
        current = fresh
        assert runtime.inspect_session(fresh) is fresh
    else:
        assert type(failed) is CommandPoisonedV1
        current = failed.capability_after
        assert current.state is SessionStateV1.POISONED
    assert provider.session_close_count == 1
    closed = runtime.close_session(current)
    assert type(closed) is CommandSuccessV1 and closed.capability_after.state is SessionStateV1.CLOSED
    assert provider.session_close_count == 2


def test_slice7_poison_allows_only_evidence_and_close_and_ids_are_never_reused():
    runtime, _, _, model, plan = fixture()
    one = open_success(runtime, model, plan)
    poison = runtime.prefill_session(one, (1,), expected_revision=0, control=control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
        provider_outcome=ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE)).capability_after
    assert runtime.inspect_evidence(poison).authoritative_state is False
    runtime.close_session(poison)
    two = open_success(runtime, model, plan)
    assert (one.session_id, two.session_id) == (1, 2)


def test_slice7_reentrant_busy_exact_mutable_custom_and_telemetry_nonclaims():
    runtime, provider, _, model, plan = fixture()
    provider.reentrant_call = lambda: runtime.open_session(model, plan)
    opened = open_success(runtime, model, plan)
    assert provider.reentrant_error_code == "MR010"
    for bad in ({}, [], object(), replace(control(CommandNameV1.PREFILL,
                                                  CommandStageV1.PREFILL_PROVIDER))):
        if type(bad) is CommandControlV1:
            continue
        assert code(lambda bad=bad: runtime.prefill_session(opened, (1,), expected_revision=0,
                                                            control=bad)) == "MR010"
    runtime.prefill_session(opened, (1,), expected_revision=0, control=control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
        cancellation=CancellationObservationV1.BEFORE_PROVIDER))
    runtime.prefill_session(opened, (1,), expected_revision=0, control=control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
        provider_outcome=ProviderOutcomeV1.FAILED_CLEAN))
    active = prefill_success(runtime, opened).capability_after
    runtime.close_session(active)
    telemetry = runtime.transaction_telemetry()
    assert type(telemetry) is SessionTransactionTelemetryV1
    assert (telemetry.successes, telemetry.cancelled, telemetry.failed_clean,
            telemetry.poisoned, telemetry.closed) == (3, 1, 1, 0, 1)
    assert telemetry.thread_safe is telemetry.rollback_proven is telemetry.native_execution is False


def test_slice7_fresh_process_is_deterministic_and_module_private():
    root = Path(__file__).resolve().parents[1]
    script = """
from tests.test_model_runtime_transactions_v1 import fixture, open_success, prefill_success
r,p,_,m,plan=fixture(epoch=71)
s=open_success(r,m,plan)
a=prefill_success(r,s).capability_after
c=r.close_session(a)
print([(f.command.value,f.outcome) for f in r.transaction_ledger if hasattr(f,'outcome')], c.capability_after)
"""
    outputs = []
    for seed in ("1", "999"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                      check=True, capture_output=True, text=True).stdout)
    assert outputs[0] == outputs[1]
    init = (root / "src/relativity_kernel_dsl/__init__.py").read_text("utf-8")
    assert "model_runtime_transactions_v1" not in init
