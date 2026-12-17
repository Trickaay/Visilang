from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_load_v1 import ModelLoadErrorV1
from relativity_kernel_dsl.model_runtime_multisession_v1 import (
    ModelSharingSnapshotV1,
    SessionIsolationRowV1,
    inspect_model_sharing_v1,
    validate_model_sharing_v1,
)
from relativity_kernel_dsl.model_runtime_session_v1 import SessionErrorV1, SessionStateV1
from relativity_kernel_dsl.model_runtime_transactions_v1 import (
    CancellationObservationV1, CommandControlV1, CommandNameV1, CommandStageV1,
    ProviderOutcomeV1,
)
from tests.test_model_runtime_session_decode_v1 import fixture


def code(call) -> str:
    with pytest.raises((SessionErrorV1, ModelLoadErrorV1)) as caught:
        call()
    return caught.value.diagnostics[0].code


def open_many(runtime, model, plan, count):
    return tuple(runtime.open_session(model, plan) for _ in range(count))


@pytest.mark.parametrize("count", range(2, 9))
def test_slice8_every_supported_multisession_cardinality_is_exact(count):
    runtime, _, _, model, plan = fixture(epoch=80)
    sessions = open_many(runtime, model, plan, count)
    snapshot = runtime.inspect_model_sharing(model)
    assert snapshot.active_session_count == count
    assert tuple(row.session_id for row in snapshot.session_rows) == tuple(range(1, count + 1))
    assert len(snapshot.alias_matrix) == count * (count - 1) // 2
    for session in sessions:
        runtime.close_session(session)


def test_slice8_snapshot_exact_immutable_logical_sharing_and_owned_empty_sessions():
    runtime, provider, package, model, plan = fixture(epoch=81)
    sessions = open_many(runtime, model, plan, 8)
    snapshot = runtime.inspect_model_sharing(model)
    assert type(snapshot) is ModelSharingSnapshotV1
    assert snapshot is not runtime.inspect_model_sharing(model)
    assert validate_model_sharing_v1(runtime, model, snapshot) == snapshot
    assert snapshot.runtime_epoch == 81 and snapshot.model_id == model.model_id
    assert snapshot.model_generation == model.generation
    assert snapshot.base_semantic_identity == model.base_weight_semantic_identity
    assert snapshot.loaded_logical_weight_object_identity == model.logical_base_weight_object_identity
    assert snapshot.provider_loaded_capability_identity == provider.visible_plans[0].base_weight_semantic_identity + ":recording-load-1"
    assert snapshot.runtime_model_record_count == snapshot.runtime_package_record_count == 1
    assert snapshot.package_payload_sha256 == package.package_sha256
    assert tuple(row.session_id for row in snapshot.session_rows) == tuple(range(1, 9))
    assert tuple(row.session_generation for row in snapshot.session_rows) == tuple(range(1, 9))
    assert all(type(row) is SessionIsolationRowV1 for row in snapshot.session_rows)
    assert len({row.provider_session_identity for row in snapshot.session_rows}) == 8
    assert len({row.context_object_identity for row in snapshot.session_rows}) == 8
    assert len({row.logits_object_identity for row in snapshot.session_rows}) == 8
    assert len({identity for row in snapshot.session_rows for identity in row.kv_object_identities}) == 32
    assert all(len(row.kv_object_identities) == len(row.kv_owner_identities) == 4 for row in snapshot.session_rows)
    for row in snapshot.session_rows:
        assert row.base_semantic_identity == model.base_weight_semantic_identity
        assert row.loaded_logical_weight_object_identity == model.logical_base_weight_object_identity
        assert row.provider_loaded_capability_identity == snapshot.provider_loaded_capability_identity
        assert row.adapter_capability == row.memory_capability == "NONE"
        assert row.adapter_allocation_identity is row.adapter_handle is None and row.adapter_bytes == 0
        assert row.memory_allocation_identity is row.memory_handle is None and row.memory_bytes == 0
    assert all(entry.mutable_aliases == () for entry in snapshot.alias_matrix)
    assert snapshot.logical_read_only_weight_sharing is True
    assert snapshot.physical_single_copy is snapshot.uma is snapshot.zero_copy is False
    assert snapshot.memory_savings is snapshot.concurrent_os_thread_safe is False
    assert provider.observations.count("open_session") == 8
    for record in (ModelSharingSnapshotV1, SessionIsolationRowV1):
        assert record.__dataclass_params__.frozen and "__dict__" not in record.__slots__
    with pytest.raises(FrozenInstanceError):
        snapshot.memory_savings = True


def test_slice8_interleaved_equal_and_different_prompts_are_isolated_and_recompute_exact():
    runtime, _, _, model, plan = fixture(epoch=82)
    a, b, c = open_many(runtime, model, plan, 3)
    pa = runtime.prefill_session(a, (256, 2), expected_revision=0)
    pb = runtime.prefill_session(b, (256, 2), expected_revision=0)
    pc = runtime.prefill_session(c, (256, 3), expected_revision=0)
    assert type(pa.next_logits) is type(pb.next_logits) is type(pc.next_logits) is bytes
    assert pa.snapshot.next_logits == pb.snapshot.next_logits
    assert tuple(x.data for x in pa.snapshot.kv_buffers) == tuple(x.data for x in pb.snapshot.kv_buffers)
    sharing = runtime.inspect_model_sharing(model)
    ra, rb, rc = sharing.session_rows
    assert ra.context_sha256 == rb.context_sha256 != rc.context_sha256
    assert ra.kv_full_sha256s == rb.kv_full_sha256s != rc.kv_full_sha256s
    assert ra.context_object_identity != rb.context_object_identity
    assert ra.kv_object_identities != rb.kv_object_identities
    assert ra.logits_object_identity != rb.logits_object_identity
    a = pa.capability_after; b = pb.capability_after; c = pc.capability_after
    a = runtime.decode_one(a, (7,), expected_revision=a.revision).capability_after
    b = runtime.decode_one(b, (7,), expected_revision=b.revision).capability_after
    b = runtime.decode_one(b, (9,), expected_revision=b.revision).capability_after
    a = runtime.decode_one(a, (9,), expected_revision=a.revision).capability_after
    c = runtime.decode_one(c, (7,), expected_revision=c.revision).capability_after
    sa, sb, sc = (runtime.snapshot_session(x) for x in (a, b, c))
    assert sa.token_ids == sb.token_ids and sa.next_logits == sb.next_logits
    assert tuple(x.data for x in sa.kv_buffers) == tuple(x.data for x in sb.kv_buffers)
    assert sc.token_ids != sa.token_ids and sc.context_sha256 != sa.context_sha256
    assert all(fact.parity_passed for fact in runtime.session_ledger if fact.command in ("PREFILL", "DECODE_ONE"))
    validate_model_sharing_v1(runtime, model, runtime.inspect_model_sharing(model))


def test_slice8_one_session_command_failure_poison_close_never_changes_peer():
    runtime, provider, _, model, plan = fixture(epoch=83)
    a, b, c = open_many(runtime, model, plan, 3)
    before_b = runtime.snapshot_session(b)
    cap_b = b
    failed = runtime.prefill_session(
        a, (256, 4), expected_revision=0,
        control=CommandControlV1(CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
                                 CancellationObservationV1.NONE,
                                 ProviderOutcomeV1.FAILED_CLEAN, 0))
    assert failed.capability_after is a and runtime.snapshot_session(b) == before_b
    runtime.close_session(c)
    assert runtime.inspect_session(a) is a and runtime.snapshot_session(b) == before_b
    a = runtime.prefill_session(a, (256, 4), expected_revision=0).capability_after
    assert runtime.snapshot_session(b) == before_b and runtime.inspect_session(b) is cap_b
    cancelled = runtime.prefill_session(
        b, (1,), expected_revision=0,
        control=CommandControlV1(CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
                                 CancellationObservationV1.BEFORE_PROVIDER,
                                 ProviderOutcomeV1.SUCCESS, 0))
    assert cancelled.capability_after is b and runtime.snapshot_session(b) == before_b
    poison = runtime.decode_one(
        a, (8,), expected_revision=a.revision,
        control=CommandControlV1(CommandNameV1.DECODE, CommandStageV1.DECODE_PROVIDER,
                                 CancellationObservationV1.NONE,
                                 ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE, 1))
    assert poison.capability_after.state is SessionStateV1.POISONED
    assert runtime.snapshot_session(b) == before_b and runtime.inspect_session(b) is b
    runtime.close_session(poison.capability_after)
    b = runtime.prefill_session(b, (256, 4), expected_revision=0).capability_after
    b = runtime.decode_one(b, (8,), expected_revision=b.revision).capability_after
    assert b.state is SessionStateV1.ACTIVE
    assert provider.session_close_count == 2
    runtime.close_session(b)
    assert provider.session_close_count == 3
    assert runtime.release_model(model).status.value == "RELEASED"


def test_slice8_live_budget_preprovider_closed_not_counted_and_ids_never_reused():
    runtime, provider, _, model, plan = fixture(epoch=84)
    sessions = open_many(runtime, model, plan, 8)
    before = provider.observations
    assert code(lambda: runtime.open_session(model, plan)) == "MR007"
    assert provider.observations == before
    runtime.close_session(sessions[3])
    ninth = runtime.open_session(model, plan)
    assert ninth.session_id == ninth.generation == 9
    assert code(lambda: runtime.release_model(model)) == "MR010"
    for item in sessions[:3] + sessions[4:]:
        runtime.close_session(item)
    assert code(lambda: runtime.release_model(model)) == "MR010"
    runtime.close_session(ninth)
    assert runtime.release_model(model).status.value == "RELEASED"


@pytest.mark.parametrize("attack", (
    "copied_model_cap", "forged_shared_identity", "duplicate_session_id", "duplicate_provider_id",
    "copied_provider_cap", "alias_context", "alias_kv", "alias_logits", "alias_provider_cap",
    "wrong_owner", "ledger_cross_attribution", "ledger_physical_claim", "active_count",
    "physical_claim",
))
def test_slice8_validator_recomputes_internals_and_rejects_multisession_attacks(attack):
    runtime, _, _, model, plan = fixture(epoch=85)
    a, b = open_many(runtime, model, plan, 2)
    baseline = runtime.inspect_model_sharing(model)
    if attack == "copied_model_cap":
        assert code(lambda: validate_model_sharing_v1(runtime, replace(model), baseline)) == "MR010"; return
    left, right = runtime._sessions[a.session_id], runtime._sessions[b.session_id]
    expected = "MR012" if attack == "physical_claim" else "MR010"
    if attack == "forged_shared_identity": left.capability = replace(left.capability, logical_base_weight_object_identity="forged")
    elif attack == "duplicate_session_id": right.capability = replace(right.capability, session_id=a.session_id)
    elif attack == "duplicate_provider_id": right.provider_capability = replace(right.provider_capability, serial=left.provider_capability.serial, provider_session_token=left.provider_capability.provider_session_token)
    elif attack == "copied_provider_cap": right.provider_capability = replace(right.provider_capability)
    elif attack == "alias_context": right.tokens = left.tokens
    elif attack == "alias_kv": right.kv_buffers = (left.kv_buffers[0],) + right.kv_buffers[1:]
    elif attack == "alias_logits": right.next_logits = left.next_logits
    elif attack == "alias_provider_cap": right.provider_capability = left.provider_capability
    elif attack == "wrong_owner": right.kv_owner_identities = left.kv_owner_identities
    elif attack == "ledger_cross_attribution": runtime._session_ledger = runtime._session_ledger[:-1] + (replace(runtime._session_ledger[-1], session_id=a.session_id),)
    elif attack == "ledger_physical_claim": runtime._session_ledger = runtime._session_ledger[:-1] + (replace(runtime._session_ledger[-1], physical_single_copy=True),); expected = "MR012"
    elif attack == "active_count": runtime._active_session_counts[model.model_id] = 1
    elif attack == "physical_claim": right.provider_capability = replace(right.provider_capability, physical_single_copy=True)
    assert code(lambda: inspect_model_sharing_v1(runtime, model)) == expected


def test_slice8_external_snapshot_forgery_cross_session_command_and_false_claims_close():
    runtime, _, _, model, plan = fixture(epoch=86)
    a, b = open_many(runtime, model, plan, 2)
    snapshot = runtime.inspect_model_sharing(model)
    forged_row = replace(snapshot.session_rows[1], context_owner_identity=snapshot.session_rows[0].context_owner_identity)
    forged = replace(snapshot, session_rows=(snapshot.session_rows[0], forged_row))
    assert code(lambda: validate_model_sharing_v1(runtime, model, forged)) == "MR010"
    assert code(lambda: runtime.prefill_session(a, (1,), expected_revision=b.revision + 1)) == "MR010"
    cross = replace(a, session_id=b.session_id)
    assert code(lambda: runtime.prefill_session(cross, (1,), expected_revision=0)) == "MR010"
    assert code(lambda: validate_model_sharing_v1(runtime, model, replace(snapshot, physical_single_copy=True))) == "MR012"
    assert code(lambda: validate_model_sharing_v1(runtime, model, replace(snapshot, memory_savings=True))) == "MR012"


def test_slice8_fresh_process_determinism_private_module_and_serial_nonclaim():
    root = Path(__file__).resolve().parents[1]
    script = """
from tests.test_model_runtime_session_decode_v1 import fixture
r,p,_,m,plan=fixture(epoch=87)
a,b=(r.open_session(m,plan) for _ in range(2))
a=r.prefill_session(a,(256,2),expected_revision=0).capability_after
b=r.prefill_session(b,(256,2),expected_revision=0).capability_after
print(r.inspect_model_sharing(m))
"""
    outputs = []
    for seed in ("1", "999"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                      check=True, capture_output=True, text=True).stdout)
    assert outputs[0] == outputs[1]
    assert "concurrent_os_thread_safe=False" in outputs[0]
    assert "model_runtime_multisession_v1" not in (root / "src/relativity_kernel_dsl/__init__.py").read_text("utf-8")
