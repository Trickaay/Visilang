"""Optional local feature_vector transport with exact receiver-host policy admission.

Wire format, cryptography, float64 features and replay storage retain the pinned
feature_vector.v1 experiment. The adapter authenticates and validates a bounded token,
checks caller-owned policy, then calls the unchanged receiver for atomic replay
admission. This deliberately decrypts twice rather than changing its transaction.
There is no async wrapper, retry, network, key provisioning or application action.
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
from importlib.resources import files
import json
import re
import sys
import uuid

from . import structured_runtime as structured
from ._experimental_v1 import feature_vector_features as features


class TransportError(ValueError):
    """Phase-aware failure. Uncertain state effects must never be auto-retried."""
    automatic_retry = False

    def __init__(self, code, message, *, phase="preflight", mutation_possible=False):
        self.code = code
        self.phase = phase
        self.mutation_possible = mutation_possible
        super().__init__(f"{code}: {message}")


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise TransportError("SCHEMA", "invalid profile JSON") from exc


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _identifier(value, name):
    if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value) is None:
        raise TransportError("SCHEMA", f"{name} must be a 1..64 character ASCII identifier")


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise TransportError("SCHEMA", "expected a lowercase SHA-256 digest")


def _cancel(event):
    if event is not None and event.is_set():
        raise TransportError("CANCELLED", "cancelled before stateful operation entry")


def _bindings_hash(bindings):
    return _hash(_json([asdict(x) for x in sorted(bindings, key=lambda x: x.source)]).encode("utf-8"))


def _vendor():
    # No optional dependency import, key access or state creation at module load.
    try:
        version = importlib.metadata.version("cryptography")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError("Install relativity-kernel-dsl[feature_vector] for local transport") from exc
    if version != "50.0.2":
        raise ImportError(f"FeatureVector adapter requires cryptography==50.0.2; found {version}")
    if (sys.float_info.radix, sys.float_info.mant_dig, sys.float_info.max_exp) != (2, 53, 1024):
        raise TransportError("UNSUPPORTED_PRECISION", "harmonic profile requires Python binary64 floats")
    root = files("relativity_kernel_dsl._experimental_v1")
    manifest = json.loads(root.joinpath("provenance.json").read_text(encoding="utf-8"))
    for name in ("tva_visilang.py", "feature_vector_features.py", "feature_vector_token.py"):
        if _hash(root.joinpath(name).read_bytes()) != manifest["files"][name]["packaged_sha256"]:
            raise TransportError("SOURCE_DRIFT", "experimental implementation does not match its source pins")
    from ._experimental_v1 import feature_vector_token
    return feature_vector_token


@dataclass(frozen=True)
class FeatureVectorPolicy:
    """Caller-owned policy, never inferred from a token or loaded as authority.

    External source identities/revisions are receiver-local provenance. The v1
    wire binds the feature_vector identity/revision/context/program, not this source map.
    """
    feature_vector_id: str
    revision: int
    context: str
    program_sha256: str
    bindings: tuple[structured.SourceBinding, ...]
    max_program_bytes: int = 65536

    def __post_init__(self):
        _identifier(self.feature_vector_id, "feature_vector_id")
        _identifier(self.context, "context")
        if type(self.revision) is not int or not 0 <= self.revision <= 2**31 - 1:
            raise TransportError("SCHEMA", "revision must be an integer in 0..2^31-1")
        _digest(self.program_sha256)
        if type(self.bindings) is not tuple or any(type(x) is not structured.SourceBinding for x in self.bindings):
            raise TransportError("SCHEMA", "bindings must be a tuple of caller-owned SourceBinding records")
        if type(self.max_program_bytes) is not int or not 1 <= self.max_program_bytes <= 131072:
            raise TransportError("SCHEMA", "program byte cap must be in 1..131072")


def _check_policy(policy):
    if type(policy) is not FeatureVectorPolicy:
        raise TransportError("SCHEMA", "expected caller-owned FeatureVectorPolicy")
    policy.__post_init__()


def _snapshot_policy(policy):
    """Own the host declaration for this call; it is not loaded from the token."""
    _check_policy(policy)
    try:
        bindings = tuple(structured.SourceBinding(**asdict(x)) for x in policy.bindings)
    except (ValueError, TypeError) as exc:
        raise TransportError("POLICY_MISMATCH", "invalid caller source binding") from exc
    return FeatureVectorPolicy(policy.feature_vector_id, policy.revision, policy.context,
                        policy.program_sha256, bindings, policy.max_program_bytes)


def policy_for(plan, *, feature_vector_id, revision, context, bindings, max_program_bytes=65536):
    """Bind an explicit host plan and source mapping; does not create state."""
    structured.evaluate(plan, backend="exact-reference", bindings=bindings)
    policy = FeatureVectorPolicy(feature_vector_id, revision, context,
                          _hash(plan.to_json().encode("utf-8")), bindings, max_program_bytes)
    _prepare(plan, policy)
    return policy


def _prepare(plan, policy):
    _check_policy(policy)
    if type(plan) is not structured.StructuredPlan:
        raise TransportError("SCHEMA", "expected an exact StructuredPlan")
    program_json = plan.to_json()
    if _hash(program_json.encode("utf-8")) != policy.program_sha256:
        raise TransportError("POLICY_MISMATCH", "program differs from the host-admitted program")
    if len(program_json.encode("utf-8")) > policy.max_program_bytes:
        raise TransportError("PROGRAM_BUDGET", "canonical structured program exceeds host byte cap")
    try:
        exact = structured.evaluate(plan, backend="exact-reference", bindings=policy.bindings)
        payload = features.make_payload({"schema": "feature_vector.v1", "feature_vector_id": policy.feature_vector_id,
            "revision": policy.revision, "context": policy.context, "program": json.loads(program_json)})
    except (TypeError, ValueError, OverflowError) as exc:
        raise TransportError("POLICY_MISMATCH", "program, source bindings or feature_vector profile is invalid") from exc
    # Preserve Python binary64 coefficients; no CPUArray/NumPy/f32 conversion.
    return payload, exact


@dataclass(frozen=True)
class TransportReceipt:
    operation_id: str
    status: str
    sequence: int
    token_sha256: str
    feature_vector_sha256: str
    program_sha256: str
    features_sha256: str
    source_bindings_sha256: str
    context: str
    source_authority: str
    mutation: str
    schema: str = "relativity.feature_vector-transport-receipt/v1"
    application_effects: str = "none"
    native_execution_verified: bool = False

    def __post_init__(self):
        if (self.schema != "relativity.feature_vector-transport-receipt/v1" or self.application_effects != "none"
                or self.native_execution_verified is not False):
            raise TransportError("SCHEMA", "invalid receipt claims")
        _identifier(self.operation_id, "operation_id")
        _identifier(self.context, "context")
        expected = {"sealed": ("sender_host_policy", "sequence_reserved"),
                    "admitted": ("receiver_host_policy", "replay_admission_committed")}
        if self.status not in expected or (self.source_authority, self.mutation) != expected[self.status]:
            raise TransportError("SCHEMA", "inconsistent transport receipt")
        if type(self.sequence) is not int or not 0 <= self.sequence <= 2**63 - 2:
            raise TransportError("SCHEMA", "invalid sequence receipt")
        for key in ("token_sha256", "feature_vector_sha256", "program_sha256", "features_sha256", "source_bindings_sha256"):
            _digest(getattr(self, key))

    def to_json(self):
        return _json(asdict(self))


@dataclass(frozen=True)
class SealedFeatureVector:
    token: bytes
    receipt: TransportReceipt


@dataclass(frozen=True)
class RecoveredFeatureVector:
    _feature_vector_json: str
    _features_json: str
    exact_result: structured.StructuredResult
    receipt: TransportReceipt

    @property
    def feature_vector(self):
        return json.loads(self._feature_vector_json)

    @property
    def features(self):
        return json.loads(self._features_json)


def _receipt(status, token, sequence, payload, policy):
    return TransportReceipt(str(uuid.uuid4()), status, sequence, _hash(token),
        _hash(_json(payload["feature_vector"]).encode("utf-8")), policy.program_sha256,
        _hash(_json(payload["features"]).encode("utf-8")), _bindings_hash(policy.bindings), policy.context,
        "sender_host_policy" if status == "sealed" else "receiver_host_policy",
        "sequence_reserved" if status == "sealed" else "replay_admission_committed")


def _translate(vendor, exc, *, phase):
    if isinstance(exc, vendor.ReplayError):
        return TransportError("REPLAY", "sequence was already admitted", phase=phase)
    if isinstance(exc, vendor.AuthenticationError):
        return TransportError("AUTHENTICATION", "token does not authenticate for the configured endpoint", phase=phase)
    if isinstance(exc, vendor.FormatError):
        return TransportError("FORMAT", "token or payload violates the bounded profile", phase=phase)
    return TransportError("STATE_ERROR", "local state operation failed; do not automatically retry",
                          phase=phase, mutation_possible=True)


class _Endpoint:
    _kind = None

    def __init__(self, state_path, *, key, key_id, sender, recipient, context, create=False):
        v = _vendor()
        self._vendor = v
        try:
            self._endpoint = getattr(v, self._kind)(state_path, key, key_id, sender, recipient, context, create=create)
        except v.TokenError as exc:
            raise _translate(v, exc, phase="provision_or_reopen") from None

    def __getstate__(self):
        raise TypeError("Live transport endpoints must not be serialized; reopen with caller-owned key and state")

    def __reduce_ex__(self, protocol):
        return self.__getstate__()


class RuntimeSender(_Endpoint):
    """Caller-owned directional sender. No key generation or automatic retries."""
    _kind = "Sender"

    def seal(self, plan, *, policy, cancellation=None):
        _cancel(cancellation)
        policy = _snapshot_policy(policy)
        payload, _ = _prepare(plan, policy)
        if policy.context != self._endpoint.config["context"]:
            raise TransportError("POLICY_MISMATCH", "policy context differs from endpoint")
        _cancel(cancellation)
        # This is the cancellation cutoff. Reservation can precede a later error.
        try:
            token = self._endpoint.seal(payload["feature_vector"])
        except self._vendor.TokenError as exc:
            raise _translate(self._vendor, exc, phase="seal") from None
        except Exception:
            raise TransportError("SEAL_FAILED", "seal failed after entering stateful operation",
                                 phase="seal", mutation_possible=True) from None
        try:
            sequence = self._vendor.parse_json(token, self._vendor.MAX_TOKEN_BYTES)["header"]["sequence"]
            return SealedFeatureVector(token, _receipt("sealed", token, sequence, payload, policy))
        except Exception:
            raise TransportError("SEAL_UNCERTAIN", "sequence reserved but return construction failed",
                                 phase="seal", mutation_possible=True) from None


class RuntimeReceiver(_Endpoint):
    """Preflight host policy before atomic replay admission of the same bytes.

    Cancellation is honored until entry to the original Receiver.open. Once that
    operation begins, late cancellation cannot roll back admission. Successful
    completion returns a committed receipt, even if an event was set meanwhile.
    """
    _kind = "Receiver"

    def _authenticate(self, token):
        v, receiver = self._vendor, self._endpoint
        envelope = v.parse_json(token, v.MAX_TOKEN_BYTES)
        if type(envelope) is not dict or set(envelope) != {"header", "ciphertext"}:
            raise v.FormatError("invalid envelope shape")
        header = envelope["header"]
        if type(header) is not dict or set(header) != v.HEADER_FIELDS:
            raise v.FormatError("invalid header shape")
        if header["schema"] != v.SCHEMA or header["suite"] != v.SUITE:
            raise v.FormatError("unsupported envelope profile")
        for name, expected in receiver.config.items():
            v._identifier(header[name])
            if header[name] != expected:
                raise v.AuthenticationError("pinned endpoint configuration mismatch")
        seq = header["sequence"]
        if type(seq) is not int or not 0 <= seq <= v.MAX_SEQUENCE:
            raise v.FormatError("invalid sequence")
        encoded = envelope["ciphertext"]
        if type(encoded) is not str:
            raise v.FormatError("expected base64 ciphertext")
        try:
            ciphertext = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise v.FormatError("malformed base64") from exc
        if base64.b64encode(ciphertext).decode("ascii") != encoded or not 16 <= len(ciphertext) <= v.MAX_PAYLOAD_BYTES + 16:
            raise v.FormatError("invalid ciphertext size or encoding")
        try:
            plaintext = receiver._aead.decrypt(seq.to_bytes(12, "big"), ciphertext, v.DOMAIN + v.canonical(header))
        except v.InvalidTag as exc:
            raise v.AuthenticationError("authentication failed") from exc
        try:
            payload = features.validate_payload(v.parse_json(plaintext, v.MAX_PAYLOAD_BYTES))
        except (TypeError, ValueError, OverflowError) as exc:
            raise v.FormatError("authenticated payload violates profile") from exc
        if payload["feature_vector"]["context"] != receiver.config["context"]:
            raise v.AuthenticationError("authenticated payload context mismatch")
        return payload, seq

    def open(self, token, *, policy, cancellation=None):
        _cancel(cancellation)
        policy = _snapshot_policy(policy)
        if type(token) is not bytes:
            raise TransportError("FORMAT", "expected immutable token bytes")
        try:
            payload, sequence = self._authenticate(token)
        except self._vendor.TokenError as exc:
            raise _translate(self._vendor, exc, phase="preflight") from None
        feature_vector = payload["feature_vector"]
        if (feature_vector["feature_vector_id"], feature_vector["revision"], feature_vector["context"]) != (policy.feature_vector_id, policy.revision, policy.context):
            raise TransportError("POLICY_MISMATCH", "feature_vector identity, revision or context not admitted by host")
        try:
            plan = structured.StructuredPlan.from_json(_json(feature_vector["program"]))
            expected, exact = _prepare(plan, policy)
        except TransportError:
            raise
        except (ValueError, TypeError, OverflowError) as exc:
            raise TransportError("POLICY_MISMATCH", "structured program is not admitted by host") from exc
        if expected != payload:
            raise TransportError("FORMAT", "authenticated feature recomputation differs")
        # Prepare every returned value before crossing the admission boundary.
        result = RecoveredFeatureVector(_json(feature_vector), _json(payload["features"]), exact,
                                 _receipt("admitted", token, sequence, payload, policy))
        _cancel(cancellation)
        try:
            admitted = self._endpoint.open(token)
        except self._vendor.TokenError as exc:
            raise _translate(self._vendor, exc, phase="admission") from None
        except Exception:
            raise TransportError("ADMISSION_UNCERTAIN", "admission outcome is uncertain; no automatic retry",
                                 phase="admission", mutation_possible=True) from None
        if admitted != feature_vector:
            raise TransportError("ADMISSION_UNCERTAIN", "committed payload differed from preflight",
                                 phase="admission", mutation_possible=True)
        return result


__all__ = ("FeatureVectorPolicy", "policy_for", "RuntimeSender", "RuntimeReceiver",
           "SealedFeatureVector", "RecoveredFeatureVector", "TransportReceipt", "TransportError")
