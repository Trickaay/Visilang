"""Independent contract checks for the optional transport adapter.

Only synthetic in-memory keys and temporary state are used. No network, original
experiment state or real source documents are accessed.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from relativity_kernel_dsl.structured_runtime import Edge, Program, StructuredPlan, SourceBinding
from relativity_kernel_dsl.feature_vector_transport import (
    FeatureVectorPolicy, RuntimeSender, RuntimeReceiver, TransportError, policy_for,
)

try:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
except ImportError:
    ChaCha20Poly1305 = None


class ImportBoundary(unittest.TestCase):
    def test_optional_transport_import_does_not_load_crypto(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys;sys.path.insert(0," + repr(str(root / "src")) + ");"
            "import relativity_kernel_dsl.structured_runtime;"
            "import relativity_kernel_dsl.feature_vector_transport;"
            "assert not any(n == 'cryptography' or n.startswith('cryptography.') for n in sys.modules);"
            "assert not any(n in sys.modules for n in ('dspy','pygame','sdl3','numpy','mlx'))"
        )
        subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)


@unittest.skipIf(ChaCha20Poly1305 is None, "optional cryptography dependency unavailable")
class TransportBoundary(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="relativity-transport-independent-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.key = ChaCha20Poly1305.generate_key()
        self.plan = StructuredPlan(Program(7, (Edge(1, 1, True, 1, 8), Edge(2, 2, True, 0, 99))))
        self.bindings = (
            SourceBinding(1, "source-one", "rev-1", hashlib.sha256(b"source-one:8").hexdigest(), True, 8),
            SourceBinding(2, "source-two", "rev-2", hashlib.sha256(b"source-two:99").hexdigest(), True, 99),
        )
        self.policy = policy_for(self.plan, feature_vector_id="memory-1", revision=1,
                                 context="local-test", bindings=self.bindings)
        self.config = dict(key=self.key, key_id="synthetic-key", sender="alice", recipient="bob", context="local-test")
        self.sender_path = self.root / "sender.sqlite"
        self.receiver_path = self.root / "receiver.sqlite"
        self.sender = RuntimeSender(self.sender_path, **self.config, create=True)
        self.receiver = RuntimeReceiver(self.receiver_path, **self.config, create=True)

    @staticmethod
    def state(path):
        with sqlite3.connect(path) as connection:
            return tuple(connection.iterdump())

    def test_roundtrip_exact_result_detachment_and_secret_free_receipts(self):
        sealed = self.sender.seal(self.plan, policy=self.policy)
        recovered = self.receiver.open(sealed.token, policy=self.policy)
        self.assertEqual(recovered.feature_vector["program"], json.loads(self.plan.to_json()))
        self.assertEqual((recovered.exact_result.total, recovered.exact_result.count), (8, 1))
        self.assertEqual(recovered.receipt.status, "admitted")
        self.assertEqual(recovered.receipt.mutation, "replay_admission_committed")
        self.assertEqual(recovered.receipt.source_authority, "receiver_host_policy")
        self.assertEqual(sealed.receipt.source_authority, "sender_host_policy")
        self.assertEqual(sealed.receipt.mutation, "sequence_reserved")
        self.assertEqual(recovered.receipt.token_sha256, hashlib.sha256(sealed.token).hexdigest())
        altered = recovered.feature_vector
        altered["program"]["edges"][0]["value"] = -500
        self.assertEqual(recovered.feature_vector["program"]["edges"][0]["value"], 8)
        features = recovered.features
        features["value_spectrum"][0][0] = 999
        self.assertNotEqual(recovered.features["value_spectrum"][0][0], 999)
        for receipt in (sealed.receipt, recovered.receipt):
            serialized = receipt.to_json()
            self.assertNotIn(self.key.hex(), serialized)
            self.assertNotIn(base64.b64encode(self.key).decode(), serialized)
            self.assertNotIn(str(self.root), serialized)

    def test_policy_and_byte_budget_rejections_leave_slot_reusable(self):
        sealed = self.sender.seal(self.plan, policy=self.policy)
        before = self.state(self.receiver_path)
        invalid = (
            replace(self.policy, feature_vector_id="other-memory"),
            replace(self.policy, revision=2),
            replace(self.policy, context="wrong-context"),
            replace(self.policy, program_sha256="0" * 64),
            replace(self.policy, max_program_bytes=1),
            replace(self.policy, bindings=(replace(self.bindings[0], value=9), self.bindings[1])),
            replace(self.policy, bindings=(replace(self.bindings[0], eligible=False), self.bindings[1])),
        )
        for policy in invalid:
            with self.subTest(policy=policy), self.assertRaises(TransportError) as caught:
                self.receiver.open(sealed.token, policy=policy)
            self.assertFalse(caught.exception.mutation_possible)
            self.assertFalse(caught.exception.automatic_retry)
            self.assertEqual(self.state(self.receiver_path), before)
        self.assertEqual(self.receiver.open(sealed.token, policy=self.policy).exact_result.total, 8)

    def test_ciphertext_and_authenticated_feature_mismatch_do_not_admit(self):
        from relativity_kernel_dsl._experimental_v1 import feature_vector_token as vendor
        sealed = self.sender.seal(self.plan, policy=self.policy)
        wire = json.loads(sealed.token)
        header = wire["header"]
        ciphertext = base64.b64decode(wire["ciphertext"])
        tampered = dict(wire, ciphertext=base64.b64encode(bytes([ciphertext[0] ^ 1]) + ciphertext[1:]).decode())
        clear = ChaCha20Poly1305(self.key).decrypt(
            header["sequence"].to_bytes(12, "big"), ciphertext, vendor.DOMAIN + vendor.canonical(header))
        payload = json.loads(clear)
        payload["features"]["value_spectrum"][0][0] += 1
        # Deliberate buggy authorized-sender fixture under the test's own key.
        changed = ChaCha20Poly1305(self.key).encrypt(
            header["sequence"].to_bytes(12, "big"), vendor.canonical(payload), vendor.DOMAIN + vendor.canonical(header))
        bad_features = dict(wire, ciphertext=base64.b64encode(changed).decode())
        before = self.state(self.receiver_path)
        for malformed in (b"{}", vendor.canonical(tampered), vendor.canonical(bad_features)):
            with self.subTest(malformed=malformed[:16]), self.assertRaises(TransportError) as caught:
                self.receiver.open(malformed, policy=self.policy)
            self.assertFalse(caught.exception.mutation_possible)
            self.assertEqual(self.state(self.receiver_path), before)
        self.assertEqual(self.receiver.open(sealed.token, policy=self.policy).exact_result.total, 8)

    def test_duplicate_race_has_one_admission_and_survives_reopen(self):
        sealed = self.sender.seal(self.plan, policy=self.policy)
        def attempt(_):
            receiver = RuntimeReceiver(self.receiver_path, **self.config)
            try:
                return receiver.open(sealed.token, policy=self.policy).receipt.status
            except TransportError:
                return "rejected"
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(attempt, range(8)))
        self.assertEqual(results.count("admitted"), 1)
        self.assertEqual(results.count("rejected"), 7)
        with self.assertRaises(TransportError):
            RuntimeReceiver(self.receiver_path, **self.config).open(sealed.token, policy=self.policy)

    def test_preboundary_cancellation_preserves_sender_and_receiver_state(self):
        event = threading.Event()
        event.set()
        before = self.state(self.sender_path)
        with self.assertRaises(TransportError) as caught:
            self.sender.seal(self.plan, policy=self.policy, cancellation=event)
        self.assertEqual(caught.exception.code, "CANCELLED")
        self.assertFalse(caught.exception.mutation_possible)
        self.assertEqual(self.state(self.sender_path), before)
        sealed = self.sender.seal(self.plan, policy=self.policy)
        self.assertEqual(sealed.receipt.sequence, 0)
        before = self.state(self.receiver_path)
        with self.assertRaises(TransportError) as caught:
            self.receiver.open(sealed.token, policy=self.policy, cancellation=event)
        self.assertEqual(caught.exception.code, "CANCELLED")
        self.assertFalse(caught.exception.mutation_possible)
        self.assertEqual(self.state(self.receiver_path), before)
        self.assertEqual(self.receiver.open(sealed.token, policy=self.policy).receipt.status, "admitted")

    def test_cancellation_after_boundary_returns_committed_receipt(self):
        from relativity_kernel_dsl._experimental_v1 import feature_vector_token as vendor
        sealed = self.sender.seal(self.plan, policy=self.policy)
        event = threading.Event()
        original = vendor.Receiver.open
        def enter_then_cancel(receiver, token):
            event.set()
            return original(receiver, token)
        with patch.object(vendor.Receiver, "open", enter_then_cancel):
            result = self.receiver.open(sealed.token, policy=self.policy, cancellation=event)
        self.assertTrue(event.is_set())
        self.assertEqual(result.receipt.status, "admitted")
        self.assertEqual(result.receipt.mutation, "replay_admission_committed")
        with self.assertRaises(TransportError):
            self.receiver.open(sealed.token, policy=self.policy)

    def test_exception_after_sender_reservation_is_uncertain_and_not_retried(self):
        from relativity_kernel_dsl._experimental_v1 import feature_vector_token as vendor
        original = vendor.Sender.seal
        invocations = []
        def reserve_then_fail(sender, feature_vector):
            invocations.append(1)
            original(sender, feature_vector)
            raise RuntimeError("simulated interrupted return after durable reservation")
        with patch.object(vendor.Sender, "seal", reserve_then_fail):
            with self.assertRaises(TransportError) as caught:
                self.sender.seal(self.plan, policy=self.policy)
        self.assertTrue(caught.exception.mutation_possible)
        self.assertFalse(caught.exception.automatic_retry)
        self.assertEqual(len(invocations), 1)
        sealed = RuntimeSender(self.sender_path, **self.config).seal(self.plan, policy=self.policy)
        self.assertEqual(sealed.receipt.sequence, 1)

    def test_receipt_failure_after_sealing_reports_reserved_sequence(self):
        # UUID creation is a real post-seal return-construction boundary. A
        # failure there must not look like a clean, safely retryable rejection.
        with patch("relativity_kernel_dsl.feature_vector_transport.uuid.uuid4",
                   side_effect=OSError("synthetic entropy failure")):
            with self.assertRaises(TransportError) as caught:
                self.sender.seal(self.plan, policy=self.policy)
        self.assertTrue(caught.exception.mutation_possible)
        self.assertFalse(caught.exception.automatic_retry)
        self.assertEqual(caught.exception.phase, "seal")
        sealed = RuntimeSender(self.sender_path, **self.config).seal(self.plan, policy=self.policy)
        self.assertEqual(sealed.receipt.sequence, 1)

    def test_receiver_local_source_map_is_labelled_not_sender_attested(self):
        sealed = self.sender.seal(self.plan, policy=self.policy)
        local_bindings = tuple(replace(binding, source_id="receiver-" + binding.source_id,
                                       sha256=hashlib.sha256(("receiver-" + binding.source_id).encode()).hexdigest())
                               for binding in self.bindings)
        local_policy = replace(self.policy, bindings=local_bindings)
        recovered = self.receiver.open(sealed.token, policy=local_policy)
        self.assertEqual(recovered.receipt.source_authority, "receiver_host_policy")
        self.assertNotEqual(recovered.receipt.source_bindings_sha256, sealed.receipt.source_bindings_sha256)
        self.assertEqual(recovered.receipt.program_sha256, sealed.receipt.program_sha256)

    def test_float64_feature_profile_survives_maximum_signal(self):
        from relativity_kernel_dsl._experimental_v1.feature_vector_features import validate_payload
        plan = StructuredPlan(Program(7, tuple(Edge(i, 1, True, 1, 1000000) for i in range(256))))
        binding = SourceBinding(1, "large-source", "rev-1", hashlib.sha256(b"1000000").hexdigest(), True, 1000000)
        policy = policy_for(plan, feature_vector_id="large-memory", revision=1, context="local-test", bindings=(binding,))
        recovered = self.receiver.open(self.sender.seal(plan, policy=policy).token, policy=policy)
        self.assertEqual((recovered.exact_result.total, recovered.exact_result.count), (256000000, 256))
        checked = validate_payload({"feature_vector": recovered.feature_vector, "features": recovered.features})
        self.assertEqual(checked["features"], recovered.features)


if __name__ == "__main__":
    unittest.main()
