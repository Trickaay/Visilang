from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_load_v1 import (
    U64_MAX_V1, ModelLoadErrorV1, ModelLoadRequestV1, ModelRuntimeV1,
    build_stdlib_provider_catalog_v1,
)
from relativity_kernel_dsl.model_runtime_package_v1 import (
    build_tiny_model_package_trust_v1, generate_tiny_model_package_v1,
    parse_model_package_v1,
)
from relativity_kernel_dsl.model_runtime_provider_recording_v1 import RecordingModelProviderV1
from relativity_kernel_dsl.model_runtime_registry_v1 import (
    build_model_registry_v1, model_registry_sha256_v1,
)
from relativity_kernel_dsl.model_runtime_session_v1 import (
    SessionCapabilityV1, SessionCommandResultV1, SessionErrorV1,
    SessionKVBufferSnapshotV1, SessionOpenPlanV1, SessionSnapshotV1,
    SessionStateV1,
)


def fixture(*, epoch: int = 29):
    registry = build_model_registry_v1()
    trust = build_tiny_model_package_trust_v1(registry)
    package = parse_model_package_v1(generate_tiny_model_package_v1(registry), trust, registry)
    provider = RecordingModelProviderV1()
    catalog = build_stdlib_provider_catalog_v1()
    runtime = ModelRuntimeV1(registry, catalog, provider, runtime_epoch=epoch)
    tiny = registry.entries[0]
    request = ModelLoadRequestV1(
        tiny.family_id, tiny.profile_id, tiny.revision, model_registry_sha256_v1(registry),
        package, trust, epoch, catalog.entries[0].provider_id,
        catalog.entries[0].build_sha256, tiny.capabilities,
    )
    model = runtime.load_model(request)
    plan = SessionOpenPlanV1(8, 1, (), (), model.generation)
    return runtime, provider, package, model, plan


def error_code(call) -> str:
    with pytest.raises((SessionErrorV1, ModelLoadErrorV1)) as caught:
        call()
    assert caught.value.diagnostics
    return caught.value.diagnostics[0].code


def floats(blob: bytes):
    return tuple(x for (x,) in struct.iter_unpack("<f", blob))


def assert_fixed_snapshot(snapshot: SessionSnapshotV1, length: int):
    assert type(snapshot) is SessionSnapshotV1
    assert snapshot.capacity == 8 and snapshot.batch_size == 1
    assert snapshot.valid_length == length and len(snapshot.token_ids) == length
    assert snapshot.context_sha256 == hashlib.sha256(
        b"".join(struct.pack("<H", token) for token in snapshot.token_ids)
    ).hexdigest()
    assert len(snapshot.kv_buffers) == 4
    identities = set()
    for index, item in enumerate(snapshot.kv_buffers):
        assert type(item) is SessionKVBufferSnapshotV1
        assert (item.layer_index, item.kind) == (index // 2, "K" if index % 2 == 0 else "V")
        assert item.shape == (2, 8, 4) and len(item.data) == 256
        assert item.initialized_intervals == (((0, length),) if length else ())
        assert item.full_sha256 == hashlib.sha256(item.data).hexdigest()
        prefix = b"".join(item.data[((head * 8 + pos) * 4) * 4:
                                    ((head * 8 + pos + 1) * 4) * 4]
                           for head in range(2) for pos in range(length))
        assert item.initialized_prefix_sha256 == hashlib.sha256(prefix).hexdigest()
        for head in range(2):
            tail = item.data[((head * 8 + length) * 4) * 4:((head + 1) * 8 * 4) * 4]
            assert tail == bytes(len(tail))
        identities.add(item.owned_buffer_identity)
    assert len(identities) == 4
    assert snapshot.physical_single_copy is snapshot.uma is snapshot.zero_copy is False


def test_slice6_open_session_exact_identity_fixed_owned_zero_capacity_and_release_guard():
    runtime, provider, _, model, plan = fixture()
    before_ledger = runtime.session_ledger
    session = runtime.open_session(model, plan)
    assert type(session) is SessionCapabilityV1
    assert (session.session_id, session.generation, session.revision) == (1, 1, 0)
    assert session.state is SessionStateV1.FRESH
    assert session.model_id == model.model_id and session.model_generation == model.generation
    assert session.base_weight_semantic_identity == model.base_weight_semantic_identity
    assert runtime.inspect_session(session) is session
    assert provider.observations == ("load", "open_session")
    assert len(runtime.session_ledger) == len(before_ledger) + 1
    assert_fixed_snapshot(runtime.snapshot_session(session), 0)
    assert error_code(lambda: runtime.release_model(model)) == "MR010"
    assert provider.observations == ("load", "open_session")


@pytest.mark.parametrize("tokens", ((256,), (0, 257), (256, 17, 3, 255, 1, 0, 257)))
def test_slice6_prefill_commits_once_atomically_into_fixed_capacity(tokens):
    runtime, provider, package, model, plan = fixture()
    fresh = runtime.open_session(model, plan)
    result = runtime.prefill_session(fresh, tokens, expected_revision=0)
    assert type(result) is SessionCommandResultV1
    active = result.capability_after
    assert result.capability_before is fresh and type(active) is SessionCapabilityV1
    assert active.revision == 1 and active.state is SessionStateV1.ACTIVE
    assert error_code(lambda: runtime.inspect_session(fresh)) == "MR010"
    snapshot = result.snapshot
    assert snapshot is runtime.snapshot_session(active)
    assert snapshot.next_logits == result.next_logits and len(result.next_logits) == 258 * 4
    assert snapshot.logits_sha256 == hashlib.sha256(result.next_logits).hexdigest()
    assert_fixed_snapshot(snapshot, len(tokens))
    assert result.fact.command == "PREFILL" and result.fact.revision_before == 0
    assert result.fact.revision_after == 1 and result.fact.token_position == len(tokens) - 1
    assert result.fact.provider_operation == "prefill" and result.fact.parity_passed
    assert result.fact.max_abs_error <= 1e-5 and result.fact.max_relative_error <= 1e-4
    assert provider.observations == ("load", "open_session", "prefill")
    assert error_code(lambda: runtime.prefill_session(active, (1,), expected_revision=1)) == "MR010"


def test_slice6_cached_decode_one_reaches_capacity_with_full_reference_parity_without_prefill_delegation(monkeypatch):
    runtime, provider, _, model, plan = fixture()
    current = runtime.prefill_session(runtime.open_session(model, plan), (256, 9), expected_revision=0).capability_after
    import relativity_kernel_dsl.model_runtime_prefill_v1 as full_candidate
    monkeypatch.setattr(full_candidate, "compute_prefill_v1", lambda *a, **k: (_ for _ in ()).throw(AssertionError("delegated full prefill")))
    sizes = []
    for token in (7, 1, 0, 255, 3, 257):
        result = runtime.decode_one(current, (token,), expected_revision=current.revision)
        assert result.capability_before is current
        current = result.capability_after
        assert result.fact.command == "DECODE_ONE" and result.fact.parity_passed
        assert result.fact.token_position == result.snapshot.valid_length - 1
        assert len(result.next_logits) == 258 * 4
        assert_fixed_snapshot(result.snapshot, result.snapshot.valid_length)
        sizes.append(tuple(len(item.data) for item in result.snapshot.kv_buffers))
    assert current.revision == 7 and runtime.snapshot_session(current).valid_length == 8
    assert all(size == (256, 256, 256, 256) for size in sizes)
    before = (runtime.snapshot_session(current), runtime.session_ledger, provider.observations)
    assert error_code(lambda: runtime.decode_one(current, (1,), expected_revision=7)) == "MR007"
    assert (runtime.snapshot_session(current), runtime.session_ledger, provider.observations) == before


def test_slice6_invalid_preflight_is_side_effect_free_for_open_prefill_and_decode():
    runtime, provider, _, model, plan = fixture()
    bad_plans = (
        replace(plan, context_capacity=7), replace(plan, batch_size=2),
        replace(plan, adapter_view=("x",)), replace(plan, memory_view=("x",)),
        replace(plan, expected_model_generation=model.generation + 1), object(),
    )
    for bad in bad_plans:
        before = (runtime.session_ledger, provider.observations, runtime.next_session_id)
        assert error_code(lambda bad=bad: runtime.open_session(model, bad)) in ("MR007", "MR010")
        assert (runtime.session_ledger, provider.observations, runtime.next_session_id) == before
    fresh = runtime.open_session(model, plan)
    for bad in ((), tuple(range(9)), (-1,), (258,), (True,), [1], None):
        before = (runtime.snapshot_session(fresh), runtime.session_ledger, provider.observations)
        assert error_code(lambda bad=bad: runtime.prefill_session(fresh, bad, expected_revision=0)) in ("MR007", "MR010")
        assert (runtime.snapshot_session(fresh), runtime.session_ledger, provider.observations) == before
    assert error_code(lambda: runtime.decode_one(fresh, (1,), expected_revision=0)) == "MR010"
    active = runtime.prefill_session(fresh, (1,), expected_revision=0).capability_after
    for bad in ((), (1, 2), (-1,), (258,), (True,), [1]):
        before = (runtime.snapshot_session(active), runtime.session_ledger, provider.observations)
        assert error_code(lambda bad=bad: runtime.decode_one(active, bad, expected_revision=1)) in ("MR007", "MR010")
        assert (runtime.snapshot_session(active), runtime.session_ledger, provider.observations) == before


def test_slice6_stale_copy_foreign_wrong_model_revision_state_and_aba_close_mr010():
    runtime, _, _, model, plan = fixture()
    first = runtime.open_session(model, plan)
    copied = replace(first)
    assert copied == first and copied is not first
    assert error_code(lambda: runtime.prefill_session(copied, (1,), expected_revision=0)) == "MR010"
    other_runtime, _, _, other_model, other_plan = fixture(epoch=30)
    foreign = other_runtime.open_session(other_model, other_plan)
    assert error_code(lambda: runtime.prefill_session(foreign, (1,), expected_revision=0)) == "MR010"
    active = runtime.prefill_session(first, (1,), expected_revision=0).capability_after
    assert error_code(lambda: runtime.decode_one(active, (2,), expected_revision=0)) == "MR010"
    assert error_code(lambda: runtime.decode_one(replace(active, model_id=999), (2,), expected_revision=1)) == "MR010"
    newer = runtime.decode_one(active, (2,), expected_revision=1).capability_after
    assert error_code(lambda: runtime.decode_one(active, (3,), expected_revision=1)) == "MR010"
    assert (newer.session_id, newer.generation) == (1, 1)


def test_slice6_max_eight_live_sessions_and_u64_sequence_exhaustion_preflight():
    runtime, provider, _, model, plan = fixture()
    sessions = [runtime.open_session(model, plan) for _ in range(8)]
    assert [item.session_id for item in sessions] == list(range(1, 9))
    owned = [buffer.owned_buffer_identity for session in sessions
             for buffer in runtime.snapshot_session(session).kv_buffers]
    assert len(owned) == len(set(owned)) == 32
    before = (runtime.session_ledger, provider.observations, runtime.next_session_id)
    assert error_code(lambda: runtime.open_session(model, plan)) == "MR007"
    assert (runtime.session_ledger, provider.observations, runtime.next_session_id) == before
    runtime2, provider2, _, model2, plan2 = fixture(epoch=31)
    runtime2._next_session_id = U64_MAX_V1 + 1
    assert error_code(lambda: runtime2.open_session(model2, plan2)) == "MR010"
    assert provider2.observations == ("load",) and runtime2.session_ledger == ()


def test_slice6_detects_cache_layout_tail_and_cache_ignored_attacks_before_commit():
    attacks = ("kv_swap", "off_by_one", "head_transpose", "cache_ignored")
    for attack in attacks:
        runtime, provider, _, model, plan = fixture()
        active = runtime.prefill_session(runtime.open_session(model, plan), (256, 3), expected_revision=0).capability_after
        provider.decode_attack = attack
        before = (runtime.snapshot_session(active), runtime.session_ledger)
        assert error_code(lambda: runtime.decode_one(active, (4,), expected_revision=1)) == "MR011"
        assert (runtime.snapshot_session(active), runtime.session_ledger) == before
    runtime, provider, _, model, plan = fixture()
    active = runtime.prefill_session(runtime.open_session(model, plan), (1,), expected_revision=0).capability_after
    state = runtime._sessions[active.session_id]
    state.kv_buffers[0][((0 * 8 + 7) * 4) * 4] = 1
    before = (runtime.session_ledger, provider.observations)
    assert error_code(lambda: runtime.decode_one(active, (2,), expected_revision=1)) == "MR011"
    assert (runtime.session_ledger, provider.observations) == before


def test_slice6_records_are_deeply_immutable_private_deterministic_and_claim_only_structure():
    runtime, _, _, model, plan = fixture()
    opened = runtime.open_session(model, plan)
    result = runtime.prefill_session(opened, (256, 0, 257), expected_revision=0)
    for record in (SessionOpenPlanV1, SessionCapabilityV1, SessionSnapshotV1,
                   SessionKVBufferSnapshotV1, SessionCommandResultV1, type(result.fact)):
        assert record.__dataclass_params__.frozen and "__dict__" not in record.__slots__
    with pytest.raises(FrozenInstanceError):
        result.snapshot.valid_length = 0
    assert result.fact.physical_single_copy is result.fact.uma is result.fact.zero_copy is False
    assert not hasattr(result, "selected_token") and not hasattr(result, "appended_token")
    root = Path(__file__).resolve().parents[1]
    init = (root / "src/relativity_kernel_dsl/__init__.py").read_text("utf-8")
    assert "model_runtime_session_v1" not in init and "model_runtime_decode_v1" not in init
    script = """
from tests.test_model_runtime_session_decode_v1 import fixture
r,p,_,m,plan=fixture(epoch=44)
s=r.open_session(m,plan)
x=r.prefill_session(s,(256,2),expected_revision=0)
y=r.decode_one(x.capability_after,(7,),expected_revision=1)
print(y.snapshot.context_sha256, *(b.full_sha256 for b in y.snapshot.kv_buffers), y.snapshot.logits_sha256)
"""
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                      check=True, capture_output=True, text=True).stdout)
    assert outputs[0] == outputs[1]
