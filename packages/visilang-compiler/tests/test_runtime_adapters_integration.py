"""Public adapter checks against independently stated exact results."""
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sqlite3
import subprocess
import sys
import threading

import pytest

from relativity_kernel_dsl.structured_runtime import Edge, Program, SourceBinding, StructuredPlan, evaluate
from relativity_kernel_dsl.feature_vector_transport import (
    RuntimeSender, RuntimeReceiver, TransportError, policy_for,
)

requires_feature_vector = pytest.mark.skipif(importlib.util.find_spec("cryptography") is None,
                                   reason="optional [feature_vector] dependency is not installed")


def inputs(value=1000000, count=256):
    plan = StructuredPlan(Program(7, tuple(Edge(i, 1, True, 1, value) for i in range(count))))
    bindings = (SourceBinding(1, "source-A", "revision-3", "a" * 64, True, value),)
    return plan, bindings


def endpoints(tmp_path, key=None):
    settings = dict(key=key or os.urandom(32), key_id="fixture-key", sender="island-A",
                    recipient="island-B", context="fixture-context")
    return (RuntimeSender(tmp_path / "sender.sqlite", create=True, **settings),
            RuntimeReceiver(tmp_path / "receiver.sqlite", create=True, **settings), settings)


def policy(plan, bindings, **kwargs):
    return policy_for(plan, feature_vector_id="graph-1", revision=3, context="fixture-context", bindings=bindings, **kwargs)


@requires_feature_vector
def test_full_float64_profile_survives_and_detaches(tmp_path):
    plan, bindings = inputs()
    sender, receiver, _ = endpoints(tmp_path)
    selected = policy(plan, bindings)
    sealed = sender.seal(plan, policy=selected)
    recovered = receiver.open(sealed.token, policy=selected)
    assert recovered.exact_result.total == 256000000
    assert recovered.exact_result.count == 256
    assert (recovered.exact_result.numerator, recovered.exact_result.denominator) == (256000000, 256)
    from relativity_kernel_dsl._experimental_v1.feature_vector_features import make_payload, validate_payload
    expected = make_payload(recovered.feature_vector)
    assert recovered.features == expected["features"]
    assert validate_payload({"feature_vector": recovered.feature_vector, "features": recovered.features}) == expected
    from relativity_kernel_dsl.sdk import CPUArray
    rounded = recovered.features
    for channel in ("value_spectrum", "count_spectrum"):
        for i, pair in enumerate(rounded[channel]):
            rounded[channel][i] = list(CPUArray.from_values(pair, dtype="f32").values())
    with pytest.raises(ValueError, match="features do not match"):
        validate_payload({"feature_vector": recovered.feature_vector, "features": rounded})
    assert recovered.features == expected["features"]
    detached = recovered.feature_vector
    detached["program"]["edges"].clear()
    assert len(recovered.feature_vector["program"]["edges"]) == 256
    assert recovered.receipt.source_authority == "receiver_host_policy"
    assert sealed.receipt.source_authority == "sender_host_policy"


@requires_feature_vector
def test_reopen_replay_and_live_endpoint_serialization_refusal(tmp_path):
    plan, bindings = inputs(8, 1)
    sender, receiver, config = endpoints(tmp_path)
    host_policy = policy(plan, bindings)
    sealed = sender.seal(plan, policy=host_policy)
    first = receiver.open(sealed.token, policy=host_policy)
    reopened = RuntimeReceiver(tmp_path / "receiver.sqlite", **config)
    with pytest.raises(TransportError) as caught:
        reopened.open(sealed.token, policy=host_policy)
    assert caught.value.code == "REPLAY"
    assert caught.value.automatic_retry is False
    with pytest.raises(TypeError, match="must not be serialized"):
        pickle.dumps(sender)
    with pytest.raises(TypeError, match="must not be serialized"):
        pickle.dumps(receiver)
    receipt = json.loads(first.receipt.to_json())
    assert "key" not in receipt and "state_path" not in receipt


@requires_feature_vector
def test_source_registry_is_host_owned_not_sender_attested(tmp_path):
    plan, sender_bindings = inputs(7, 1)
    receiver_bindings = (SourceBinding(1, "receiver-local-A", "revision-9", "b" * 64, True, 7),)
    sender, receiver, _ = endpoints(tmp_path)
    token = sender.seal(plan, policy=policy(plan, sender_bindings))
    result = receiver.open(token.token, policy=policy(plan, receiver_bindings))
    assert result.receipt.source_authority == "receiver_host_policy"
    assert result.receipt.source_bindings_sha256 != token.receipt.source_bindings_sha256
    assert result.exact_result.total == 7


def test_exact_runtime_is_not_limited_to_feature_vector_profile(tmp_path):
    maximum = 2**63 - 1
    plan, bindings = inputs(maximum, 2)
    exact = evaluate(plan, backend="exact-reference", bindings=bindings)
    assert exact.total == 2 * maximum
    with pytest.raises(TransportError):
        policy(plan, bindings)
    assert list(tmp_path.iterdir()) == []


def test_imports_and_declarations_do_not_import_optional_runtimes():
    code = '''
import sys
from relativity_kernel_dsl import structured_runtime, feature_vector_transport
assert all(x not in sys.modules for x in ('cryptography','numpy','dspy','pygame','sdl3'))
'''
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    result = subprocess.run([sys.executable, "-B", "-c", code], env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@requires_feature_vector
def test_sender_failure_consumes_sequence_but_never_retries(tmp_path):
    plan, bindings = inputs(7, 1)
    sender, _, _ = endpoints(tmp_path)
    host_policy = policy(plan, bindings)
    real = sender._endpoint._aead
    class FailEncryption:
        def encrypt(self, *args):
            raise RuntimeError("injected crash after reservation")
    sender._endpoint._aead = FailEncryption()
    with pytest.raises(TransportError) as caught:
        sender.seal(plan, policy=host_policy)
    assert caught.value.mutation_possible and not caught.value.automatic_retry
    sender._endpoint._aead = real
    next_token = sender.seal(plan, policy=host_policy)
    assert next_token.receipt.sequence == 1


@requires_feature_vector
def test_failed_return_after_admission_is_uncertain_not_retryable(tmp_path):
    plan, bindings = inputs(7, 1)
    sender, receiver, _ = endpoints(tmp_path)
    host_policy = policy(plan, bindings)
    token = sender.seal(plan, policy=host_policy).token
    original = receiver._endpoint.open
    def crash_after_commit(data):
        original(data)
        raise RuntimeError("injected crash after replay commit")
    receiver._endpoint.open = crash_after_commit
    with pytest.raises(TransportError) as caught:
        receiver.open(token, policy=host_policy)
    assert caught.value.code == "ADMISSION_UNCERTAIN"
    assert caught.value.mutation_possible and not caught.value.automatic_retry
    receiver._endpoint.open = original
    with pytest.raises(TransportError, match="REPLAY"):
        receiver.open(token, policy=host_policy)
