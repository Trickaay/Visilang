"""Independent exact arithmetic, host binding and serialization acceptance cases."""
from dataclasses import replace
import hashlib
import json
import threading

import pytest

from relativity_kernel_dsl import structured_runtime as s


def binding(source=1, value=7, *, eligible=True, source_id=None):
    return s.SourceBinding(source, source_id or f"source-{source}", "r1", "a" * 64, eligible, value)


def plan(*edges):
    return s.StructuredPlan(s.Program(9, tuple(edges)))


def test_original_types_are_aliases_and_plan_retains_exact_program():
    from relativity_kernel_dsl._experimental_v1 import tva_visilang as original
    assert s.Edge is original.Edge and s.Program is original.Program
    p = plan(s.Edge(1, 1, True, 1, 7))
    assert p.program == original.Program(9, (original.Edge(1, 1, True, 1, 7),))
    assert p.to_tokens() == original.dumps(p.program)
    assert json.loads(p.to_json()) == original.canonical_program(p.program)


def test_exact_total_can_exceed_signed64_and_never_becomes_float():
    value = 2**63 - 1
    p = plan(s.Edge(1, 1, True, 1, value), s.Edge(2, 1, True, 1, value))
    result = s.evaluate(p, backend="exact-reference", bindings=(binding(value=value),))
    assert result.total == 18446744073709551614
    assert result.count == 2
    assert result.numerator == result.total and result.denominator == 2 and result.valid is True
    assert type(result.numerator) is int
    assert s.StructuredResult.from_json(result.to_json()) == result


def test_signed_minimum_negation_remains_exact():
    p = plan(s.Edge(1, 1, True, -1, -(2**63)))
    result = s.evaluate(p, backend="exact-reference", bindings=(binding(value=-(2**63)),))
    assert (result.total, result.count) == (2**63, 1)


def test_valid_zero_is_distinct_from_unknown_and_empty():
    zero = s.evaluate(plan(s.Edge(1, 1, True, 1, 0)), backend="exact-reference", bindings=(binding(value=0),))
    unknown = s.evaluate(plan(s.Edge(1, 1, True, 0, 0)), backend="exact-reference", bindings=(binding(value=0),))
    empty = s.evaluate(plan(), backend="exact-reference", bindings=())
    assert (zero.total, zero.count, zero.numerator, zero.denominator, zero.valid) == (0, 1, 0, 1, True)
    assert (unknown.total, unknown.count, unknown.numerator, unknown.denominator, unknown.valid) == (0, 0, 0, 1, False)
    assert (empty.total, empty.count, empty.valid) == (0, 0, False)


def test_ineligible_unknown_and_multiplicity_preserved():
    p = plan(s.Edge(1, 1, True, 1, 7), s.Edge(2, 1, True, -1, 7),
             s.Edge(3, 1, False, 1, 7), s.Edge(4, 1, True, 0, 7), s.Edge(5, 1, True, 1, 7))
    result = s.evaluate(p, backend="exact-reference", bindings=(binding(),))
    assert (result.total, result.count, result.numerator, result.denominator) == (7, 3, 7, 3)


@pytest.mark.parametrize("backend", ["reference", "native", "cpu-f32", "i32", "float64"])
def test_backend_has_no_numerical_fallback(backend):
    with pytest.raises(s.StructuredRuntimeError, match="UNSUPPORTED_BACKEND"):
        s.evaluate(plan(), backend=backend, bindings=())


def test_backend_required_explicitly():
    with pytest.raises(TypeError):
        s.evaluate(plan(), bindings=())


def test_program_cannot_mint_value_or_host_eligibility():
    p = plan(s.Edge(1, 1, True, 1, 7))
    with pytest.raises(s.StructuredRuntimeError, match="SOURCE_VALUE_MISMATCH"):
        s.evaluate(p, backend="exact-reference", bindings=(binding(value=8),))
    with pytest.raises(s.StructuredRuntimeError, match="INELIGIBLE_SOURCE"):
        s.evaluate(p, backend="exact-reference", bindings=(binding(eligible=False),))
    # Choosing not to use an eligible host value is allowed.
    result = s.evaluate(plan(s.Edge(1, 1, False, 1, 7)), backend="exact-reference", bindings=(binding(),))
    assert result.valid is False


@pytest.mark.parametrize("bindings", [(), (binding(), binding()), (binding(2),),
                                      (binding(), binding(2)), [binding()]])
def test_source_binding_set_is_exact_and_unique(bindings):
    with pytest.raises(s.StructuredRuntimeError):
        s.evaluate(plan(s.Edge(1, 1, True, 1, 7)), backend="exact-reference", bindings=bindings)


def test_aliasing_host_source_ids_cannot_create_new_sources():
    p = plan(s.Edge(1, 1, True, 1, 7), s.Edge(2, 2, True, 1, 7))
    with pytest.raises(s.StructuredRuntimeError, match="DUPLICATE_BINDING"):
        s.evaluate(p, backend="exact-reference", bindings=(binding(), binding(2, source_id="source-1")))


@pytest.mark.parametrize("changes", [
    {"source": True}, {"value": True}, {"value": 2**63}, {"value": -(2**63)-1},
    {"value": 1.0}, {"eligible": 1}, {"source_id": ""}, {"revision": ""},
    {"source_id": "bad\ud800"}, {"sha256": "xyz"}, {"sha256": "A" * 64},
])
def test_invalid_host_bindings_fail_with_diagnostic(changes):
    with pytest.raises(s.StructuredRuntimeError):
        replace(binding(), **changes)


def test_load_round_trip_and_detached_plan_data():
    p = plan(s.Edge(1, 1, True, -1, 7), s.Edge(2, 1, False, 0, 7))
    assert s.StructuredPlan.from_json(p.to_json()) == p
    assert s.StructuredPlan.from_json(p.to_json().encode()) == p
    assert s.StructuredPlan.from_tokens(p.to_tokens().encode()) == p
    assert s.StructuredPlan.from_tokens(p.to_tokens()).to_tokens() == p.to_tokens()
    document = p.to_dict()
    document["edges"][0]["value"] = 99
    assert p.program.edges[0].value == 7
    assert "bindings" not in p.to_json()


@pytest.mark.parametrize("mutate", [
    lambda x: x.replace('"destination":9', '"destination":9,"destination":9'),
    lambda x: x.replace('"value":7', '"value":7.0'),
    lambda x: x.replace('"value":7', '"value":NaN'),
    lambda x: x.replace('"value":7', '"value":true'),
    lambda x: x.replace('"value":7', '"value":999999999999999999999999999999'),
    lambda x: x.replace('"schema":"tva.message-int.v1"', '"schema":"relativity.agent-program/v1"'),
    lambda x: x[:-1] + ',"bindings":[]}',
])
def test_strict_canonical_plan_json(mutate):
    with pytest.raises(s.StructuredRuntimeError):
        s.StructuredPlan.from_json(mutate(plan(s.Edge(1, 1, True, 1, 7)).to_json()))


def test_exact_unicode_tokens_no_alias_or_normalization():
    text = plan(s.Edge(1, 1, True, 1, 7)).to_tokens()
    for fake in (text.replace("✓", "✔"), text.replace("⊕", "+"), text.replace("✓", "✓️")):
        with pytest.raises(s.StructuredRuntimeError):
            s.StructuredPlan.from_tokens(fake)
    with pytest.raises(s.StructuredRuntimeError):
        s.StructuredPlan.from_tokens(text.replace('"value":7', '"value":7,"value":7'))


def test_revalidate_bypassed_frozen_objects():
    host = binding()
    object.__setattr__(host, "eligible", "yes")
    with pytest.raises(s.StructuredRuntimeError):
        s.evaluate(plan(s.Edge(1, 1, True, 1, 7)), backend="exact-reference", bindings=(host,))
    p = plan(s.Edge(1, 1, True, 1, 7))
    object.__setattr__(p.program.edges[0], "value", True)
    with pytest.raises(s.StructuredRuntimeError):
        p.to_json()


def test_receipts_are_deterministic_and_capture_program_tokens_bindings():
    p = plan(s.Edge(1, 1, True, 1, 7), s.Edge(2, 2, True, 1, 8))
    hosts = (binding(), binding(2, 8))
    result = s.evaluate(p, backend="exact-reference", bindings=hosts)
    again = s.evaluate(p, backend="exact-reference", bindings=hosts[::-1])
    assert again == result
    assert result.receipt.program_sha256 == hashlib.sha256(p.to_json().encode()).hexdigest()
    assert result.receipt.token_sha256 == hashlib.sha256(p.to_tokens().encode()).hexdigest()
    assert result.receipt.program_sha256 != result.receipt.token_sha256
    assert result.receipt.proof_check_status == "NOT_RUN_THIS_CALL"
    assert result.receipt.provenance_claim == "CALLER_SUPPLIED_NOT_ATTESTED"
    revised = s.evaluate(p, backend="exact-reference", bindings=(replace(hosts[0], revision="r2"), hosts[1]))
    assert revised.receipt.bindings_sha256 != result.receipt.bindings_sha256


def test_result_loader_rejects_inconsistent_claims():
    result = s.evaluate(plan(s.Edge(1, 1, True, 1, 7)), backend="exact-reference", bindings=(binding(),))
    for field, value in (("total", 8), ("valid", False), ("count", 0), ("denominator", 0), ("schema", "other")):
        document = result.to_dict()
        document[field] = value
        with pytest.raises(s.StructuredRuntimeError):
            s.StructuredResult.from_json(json.dumps(document))
    document = result.to_dict()
    document["receipt"]["proof_check_status"] = "VERIFIED_NOW"
    with pytest.raises(s.StructuredRuntimeError):
        s.StructuredResult.from_json(json.dumps(document))


def test_cancellation_preflight_and_after_execution(monkeypatch):
    p = plan(s.Edge(1, 1, True, 1, 7))
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(s.StructuredRuntimeError, match="CANCELLED"):
        s.evaluate(p, backend="exact-reference", bindings=(binding(),), cancellation=cancelled)
    cancelled.clear()
    original = s._codec.aggregate
    def interrupted(program):
        result = original(program)
        cancelled.set()
        return result
    monkeypatch.setattr(s._codec, "aggregate", interrupted)
    with pytest.raises(s.StructuredRuntimeError, match="CANCELLED"):
        s.evaluate(p, backend="exact-reference", bindings=(binding(),), cancellation=cancelled)
    assert p.program.edges[0].value == 7


def test_caps_fail_before_binding_iteration_and_json_parse(monkeypatch):
    monkeypatch.setattr(s, "MAX_BINDINGS", 1)
    with pytest.raises(s.StructuredRuntimeError, match="BINDING_BUDGET"):
        s.evaluate(plan(), backend="exact-reference", bindings=(binding(), binding(2)))
    monkeypatch.setattr(s, "MAX_JSON_BYTES", 10)
    with pytest.raises(s.StructuredRuntimeError, match="JSON_BUDGET"):
        s.StructuredPlan.from_json(' {"destination":9,"edges":[],"schema":"tva.message-int.v1"}')


def test_host_unicode_identity_is_preserved_without_normalization():
    composed = binding(source_id="café")
    decomposed = binding(2, source_id="cafe\u0301")
    p = plan(s.Edge(1, 1, True, 1, 7), s.Edge(2, 2, True, 1, 7))
    result = s.evaluate(p, backend="exact-reference", bindings=(composed, decomposed))
    assert result.total == 14 and result.count == 2
    assert composed.source_id != decomposed.source_id


def test_canonical_digest_changes_with_edge_order_without_changing_exact_result():
    first = s.Edge(1, 1, True, 1, 7)
    second = s.Edge(2, 2, True, -1, 8)
    hosts = (binding(), binding(2, 8))
    a = s.evaluate(plan(first, second), backend="exact-reference", bindings=hosts)
    b = s.evaluate(plan(second, first), backend="exact-reference", bindings=hosts)
    assert (a.total, a.count) == (b.total, b.count) == (-1, 2)
    assert a.receipt.program_sha256 != b.receipt.program_sha256
    assert a.receipt.token_sha256 != b.receipt.token_sha256
    assert a.receipt.bindings_sha256 == b.receipt.bindings_sha256


def test_canonical_and_token_json_never_execute_code_strings(tmp_path):
    marker = tmp_path / "not-created"
    payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    document = plan().to_dict()
    document["destination"] = payload
    with pytest.raises(s.StructuredRuntimeError):
        s.StructuredPlan.from_json(json.dumps(document))
    document["schema"] = s.TOKEN_SCHEMA
    with pytest.raises(s.StructuredRuntimeError):
        s.StructuredPlan.from_tokens(json.dumps(document))
    assert not marker.exists()


def test_provenance_drift_rejected_before_aggregate(monkeypatch):
    from importlib import resources
    real = resources.files(s.__package__ + "._experimental_v1")
    class BadFile:
        def read_bytes(self):
            return b"changed proof source"
    class TamperedPackage:
        def joinpath(self, name):
            return BadFile() if name == "TVA.lean" else real.joinpath(name)
    monkeypatch.setattr(s.resources, "files", lambda _: TamperedPackage())
    def must_not_run(_):
        raise AssertionError("aggregate ran before provenance validation")
    monkeypatch.setattr(s._codec, "aggregate", must_not_run)
    with pytest.raises(s.StructuredRuntimeError, match="PROVENANCE_MISMATCH"):
        s.evaluate(plan(), backend="exact-reference", bindings=())


def test_receipt_and_evaluation_use_same_owned_snapshot():
    p = plan(s.Edge(1, 1, True, 1, 7))
    original_json = p.to_json()
    host = binding()
    class CallerEvent:
        calls = 0
        def is_set(self):
            self.calls += 1
            if self.calls == 2:
                # An in-process caller can bypass frozen dataclasses; the adapter
                # must not evaluate different bytes from the receipt it creates.
                object.__setattr__(p.program.edges[0], "value", 99)
                object.__setattr__(host, "value", 99)
            return False
    result = s.evaluate(p, backend="exact-reference", bindings=(host,), cancellation=CallerEvent())
    assert result.total == 7
    assert result.receipt.program_sha256 == hashlib.sha256(original_json.encode()).hexdigest()
