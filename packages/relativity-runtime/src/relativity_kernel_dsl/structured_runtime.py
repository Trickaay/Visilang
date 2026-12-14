"""Exact integer TVA runtime adapter with caller-owned source bindings.

This is the tva.message-int.v1 application contract, not the numerical .rfrk
grammar or an agent text language. Values remain exact Python integers; their
sum is not narrowed to signed64, i32 or f32. Normalization is returned as an
unreduced exact numerator/denominator pair, never floating-point division.

Bindings are host-supplied assertions. Their IDs, revisions and byte hashes are
recorded for custody; this module does not authenticate a source or grant it
authority. Untrusted plans contain only the program and cannot carry bindings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
from importlib import resources
import json
import re

from ._experimental_v1 import tva_visilang as _codec


# Identity aliases preserve the original public dataclass and codec semantics.
Edge = _codec.Edge
Program = _codec.Program
PROGRAM_SCHEMA = _codec.PROGRAM_SCHEMA
TOKEN_SCHEMA = _codec.TOKEN_SCHEMA
MAX_JSON_BYTES = _codec.MAX_JSON_BYTES
MAX_BINDINGS = _codec.MAX_EDGES
MAX_BINDING_TEXT_BYTES = 4096
_HEX = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str


class StructuredRuntimeError(ValueError):
    """Stable diagnostic for adapter, binding or serialization rejection."""

    def __init__(self, code, message):
        self.diagnostic = Diagnostic(code, message)
        super().__init__(f"{code}: {message}")


def _require(condition, code, message):
    if not condition:
        raise StructuredRuntimeError(code, message)


def _integer(value, name, low, high):
    _require(type(value) is int and low <= value <= high, "INVALID_INTEGER",
             f"{name} must be an exact integer in [{low}, {high}]")


def _text(value, name):
    _require(type(value) is str and bool(value), "INVALID_BINDING", f"{name} must be nonempty text")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError as exc:
        raise StructuredRuntimeError("INVALID_BINDING", f"{name} must be valid UTF-8 text") from exc
    _require(size <= MAX_BINDING_TEXT_BYTES, "BINDING_BUDGET", f"{name} exceeds text byte cap")


def _hash(value, name):
    _require(type(value) is str and _HEX.fullmatch(value) is not None, "INVALID_HASH",
             f"{name} must be a lowercase 64-character SHA-256 hex digest")


def _fields(value, expected, name):
    _require(type(value) is dict and set(value) == set(expected), "INVALID_SCHEMA",
             f"{name} has missing or extra fields")


def _json(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    _require(len(text.encode("utf-8")) <= MAX_JSON_BYTES, "JSON_BUDGET", "JSON exceeds profile byte cap")
    return text


def _load(data, *, integer_digits=20):
    _require(type(data) in (str, bytes), "INVALID_JSON", "JSON must be str or bytes")
    _require(len(data) <= MAX_JSON_BYTES, "JSON_BUDGET", "JSON exceeds profile byte cap")

    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result, "INVALID_JSON", "duplicate JSON key")
            result[key] = value
        return result

    def integer(text):
        _require(len(text) <= integer_digits, "INVALID_INTEGER", "JSON integer exceeds profile digits")
        return int(text)

    def no_float(_):
        raise StructuredRuntimeError("INVALID_INTEGER", "floating-point JSON numbers are forbidden")

    try:
        text = data.decode("utf-8") if type(data) is bytes else data
        _require(len(text.encode("utf-8")) <= MAX_JSON_BYTES, "JSON_BUDGET", "JSON exceeds profile byte cap")
        return json.loads(text, object_pairs_hook=unique, parse_int=integer,
                          parse_float=no_float, parse_constant=no_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise StructuredRuntimeError("INVALID_JSON", "malformed strict UTF-8 JSON") from exc


def _validate_program(program):
    try:
        _codec.validate(program)
    except _codec.ValidationError as exc:
        raise StructuredRuntimeError("INVALID_PROGRAM", str(exc)) from exc


@dataclass(frozen=True)
class StructuredPlan:
    """A serializable program declaration; construction/load never evaluates it."""

    program: Program

    def __post_init__(self):
        _validate_program(self.program)

    def to_dict(self):
        _validate_program(self.program)
        return _codec.canonical_program(self.program)

    def to_json(self):
        return _json(self.to_dict())

    @classmethod
    def from_json(cls, data):
        value = _load(data)
        _fields(value, ("schema", "destination", "edges"), "program")
        _require(type(value["schema"]) is str and value["schema"] == PROGRAM_SCHEMA,
                 "INVALID_SCHEMA", "expected tva.message-int.v1")
        _require(type(value["edges"]) is list, "INVALID_PROGRAM", "edges must be a JSON array")
        _require(len(value["edges"]) <= _codec.MAX_EDGES, "INVALID_PROGRAM", "too many edges")
        try:
            edges = []
            for item in value["edges"]:
                _fields(item, ("id", "source", "eligible", "polarity", "value"), "edge")
                edges.append(Edge(**item))
            return cls(Program(value["destination"], tuple(edges)))
        except _codec.ValidationError as exc:
            raise StructuredRuntimeError("INVALID_PROGRAM", str(exc)) from exc

    def to_tokens(self):
        _validate_program(self.program)
        try:
            result = _codec.dumps(self.program)
        except _codec.ValidationError as exc:
            raise StructuredRuntimeError("INVALID_TOKENS", str(exc)) from exc
        _require(len(result.encode("utf-8")) <= MAX_JSON_BYTES, "JSON_BUDGET", "token JSON exceeds byte cap")
        return result

    @classmethod
    def from_tokens(cls, data):
        # The original strict codec rejects duplicate keys, float JSON numbers,
        # glyph aliases, Unicode variants and unknown schemas without repair.
        _require(type(data) in (str, bytes), "INVALID_JSON", "tokens must be str or bytes")
        _require(len(data) <= MAX_JSON_BYTES, "JSON_BUDGET", "token JSON exceeds byte cap")
        try:
            program = _codec.loads(data)
            if type(data) is str:
                _require(len(data.encode("utf-8")) <= MAX_JSON_BYTES, "JSON_BUDGET", "token JSON exceeds byte cap")
            return cls(program)
        except _codec.ValidationError as exc:
            raise StructuredRuntimeError("INVALID_TOKENS", str(exc)) from exc


@dataclass(frozen=True)
class SourceBinding:
    """Caller-owned scalar/provenance binding, never authority loaded from a plan.

    Eligibility may be reduced per edge but cannot be increased by a program.
    Hash/revision fields are declared provenance, not independently verified facts.
    Text identifiers are preserved exactly; no Unicode normalization is applied.
    """

    source: int
    source_id: str
    revision: str
    sha256: str
    eligible: bool
    value: int

    def __post_init__(self):
        _validate_binding(self)


def _validate_binding(binding):
    _require(type(binding) is SourceBinding, "INVALID_BINDING", "expected exact SourceBinding")
    _integer(binding.source, "source", 0, _codec.MAX_IDENTIFIER)
    _integer(binding.value, "value", _codec.MIN_VALUE, _codec.MAX_VALUE)
    _text(binding.source_id, "source_id")
    _text(binding.revision, "revision")
    _hash(binding.sha256, "sha256")
    _require(type(binding.eligible) is bool, "INVALID_BINDING", "eligible must be bool")


def _bound_sources(program, bindings):
    _require(type(bindings) is tuple, "INVALID_BINDING", "bindings must be an immutable tuple")
    _require(len(bindings) <= MAX_BINDINGS, "BINDING_BUDGET", "too many source bindings")
    by_source, identities = {}, set()
    for binding in bindings:
        _validate_binding(binding)
        _require(binding.source not in by_source and binding.source_id not in identities,
                 "DUPLICATE_BINDING", "source integers and host source IDs must be unique")
        # Retain an owned immutable snapshot. A caller bypassing dataclass
        # protections later cannot change the value associated with this receipt.
        by_source[binding.source] = SourceBinding(**asdict(binding))
        identities.add(binding.source_id)
    expected = {edge.source for edge in program.edges}
    _require(set(by_source) == expected, "SOURCE_SET_MISMATCH", "bindings must exactly cover referenced sources")
    for edge in program.edges:
        host = by_source[edge.source]
        _require(edge.value == host.value, "SOURCE_VALUE_MISMATCH", "program scalar disagrees with host binding")
        _require(not edge.eligible or host.eligible, "INELIGIBLE_SOURCE", "program cannot increase host eligibility")
    return by_source


def _bindings_digest(by_source):
    # Hash a canonical sorted list incrementally, with a total byte budget. The
    # host may reorder its tuple without changing binding identity; program edge
    # order and multiplicity remain captured by the two separate program hashes.
    digest = hashlib.sha256()
    digest.update(b"[")
    size = 2
    for index, source in enumerate(sorted(by_source)):
        item = _json(asdict(by_source[source])).encode("utf-8")
        size += len(item) + (1 if index else 0)
        _require(size <= MAX_JSON_BYTES, "BINDING_BUDGET", "binding manifest exceeds byte cap")
        if index:
            digest.update(b",")
        digest.update(item)
    digest.update(b"]")
    return digest.hexdigest()


@dataclass(frozen=True)
class StructuredReceipt:
    program_sha256: str
    token_sha256: str
    bindings_sha256: str
    codec_sha256: str
    proof_sha256: str
    provenance_sha256: str
    backend: str = "exact-reference"
    proof_check_status: str = "NOT_RUN_THIS_CALL"
    provenance_claim: str = "CALLER_SUPPLIED_NOT_ATTESTED"
    schema: str = "relativity.structured-receipt/v1"

    def __post_init__(self):
        for name in ("program_sha256", "token_sha256", "bindings_sha256", "codec_sha256", "proof_sha256", "provenance_sha256"):
            _hash(getattr(self, name), name)
        _require(all(type(getattr(self, name)) is str for name in
                     ("backend", "proof_check_status", "provenance_claim", "schema"))
                 and self.backend == "exact-reference" and self.proof_check_status == "NOT_RUN_THIS_CALL"
                 and self.provenance_claim == "CALLER_SUPPLIED_NOT_ATTESTED"
                 and self.schema == "relativity.structured-receipt/v1", "INVALID_RECEIPT", "unsupported receipt claim")


@dataclass(frozen=True)
class StructuredResult:
    total: int
    count: int
    numerator: int
    denominator: int
    valid: bool
    receipt: StructuredReceipt
    schema: str = "relativity.structured-result/v1"

    def __post_init__(self):
        _require(type(self.schema) is str and self.schema == "relativity.structured-result/v1",
                 "INVALID_SCHEMA", "unknown result schema")
        _integer(self.count, "count", 0, _codec.MAX_EDGES)
        maximum = self.count * (2**63)
        _integer(self.total, "total", -maximum, maximum)
        _require(type(self.numerator) is int and self.numerator == self.total,
                 "INVALID_RESULT", "numerator must equal the exact total")
        _require(type(self.denominator) is int and self.denominator == max(self.count, 1),
                 "INVALID_RESULT", "denominator must equal max(count, 1)")
        _require(type(self.valid) is bool and self.valid == (self.count > 0),
                 "INVALID_RESULT", "valid must distinguish empty/unknown from counted zero")
        _require(type(self.receipt) is StructuredReceipt, "INVALID_RECEIPT", "expected exact StructuredReceipt")
        self.receipt.__post_init__()

    def to_dict(self):
        self.__post_init__()
        return asdict(self)

    def to_json(self):
        return _json(self.to_dict())

    @classmethod
    def from_json(cls, data):
        """Decode a consistent receipt; loading does not authenticate its origin."""
        value = _load(data, integer_digits=32)
        _fields(value, (f.name for f in fields(cls)), "result")
        _fields(value["receipt"], (f.name for f in fields(StructuredReceipt)), "receipt")
        return cls(**{**value, "receipt": StructuredReceipt(**value["receipt"])})


def _implementation_hashes():
    """Verify packaged identities, without importing or executing a Lean toolchain."""
    package = resources.files(__package__ + "._experimental_v1")
    try:
        manifest_bytes = package.joinpath("provenance.json").read_bytes()
        manifest = _load(manifest_bytes)
        _require(manifest.get("schema") == "relativity.experimental-source-provenance/v1",
                 "PROVENANCE_MISMATCH", "unknown source provenance schema")
        codec_hash = hashlib.sha256(package.joinpath("tva_visilang.py").read_bytes()).hexdigest()
        proof_hash = hashlib.sha256(package.joinpath("TVA.lean").read_bytes()).hexdigest()
        codec_pin = manifest["files"]["tva_visilang.py"]
        _require(codec_hash == codec_pin["packaged_sha256"] == codec_pin["original_sha256"],
                 "PROVENANCE_MISMATCH", "packaged codec differs from pinned original")
        _require(proof_hash == manifest["proof"]["sha256"],
                 "PROVENANCE_MISMATCH", "packaged proof source differs from pinned original")
        return codec_hash, proof_hash, hashlib.sha256(manifest_bytes).hexdigest()
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise StructuredRuntimeError("PROVENANCE_MISMATCH", "packaged codec/proof provenance unavailable") from exc


def _cancel(cancellation):
    if cancellation is not None:
        _require(callable(getattr(cancellation, "is_set", None)), "INVALID_CANCELLATION", "cancellation must expose is_set()")
        state = cancellation.is_set()
        _require(type(state) is bool, "INVALID_CANCELLATION", "is_set() must return bool")
        _require(not state, "CANCELLED", "structured evaluation cancelled")


def evaluate(plan: StructuredPlan, *, backend: str, bindings: tuple[SourceBinding, ...], cancellation=None) -> StructuredResult:
    """Validate host bindings and evaluate exact TVA sum/count semantics.

    This synchronous adapter checks cancellation before and after evaluation;
    it does not interrupt an executing Python loop or impose an OS resource cap.
    No mutable resource, caller binding, plan, model or provider is modified.
    Proof/source hashes identify packaged evidence; no formal check runs here.
    """
    _require(type(backend) is str and backend == "exact-reference", "UNSUPPORTED_BACKEND",
             "structured runtime requires explicit 'exact-reference'; no f32/i32/native fallback")
    _cancel(cancellation)
    _require(type(plan) is StructuredPlan, "INVALID_PLAN", "expected exact StructuredPlan")
    _validate_program(plan.program)
    canonical = plan.to_json().encode("utf-8")
    snapshot = StructuredPlan.from_json(canonical)
    by_source = _bound_sources(snapshot.program, bindings)
    tokens = snapshot.to_tokens().encode("utf-8")
    binding_hash = _bindings_digest(by_source)
    codec_hash, proof_hash, provenance_hash = _implementation_hashes()
    _cancel(cancellation)
    total, count = _codec.aggregate(snapshot.program)
    _cancel(cancellation)
    receipt = StructuredReceipt(hashlib.sha256(canonical).hexdigest(), hashlib.sha256(tokens).hexdigest(),
                                binding_hash, codec_hash, proof_hash, provenance_hash)
    return StructuredResult(total, count, total, max(count, 1), count > 0, receipt)


__all__ = ("Edge", "Program", "SourceBinding", "StructuredPlan", "StructuredReceipt",
           "StructuredResult", "StructuredRuntimeError", "Diagnostic", "evaluate",
           "PROGRAM_SCHEMA", "TOKEN_SCHEMA")
