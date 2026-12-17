"""A small, versioned, read-only typed-check example for the visual-language atlas.

This is the typed-layer companion to the execution-graph dependency example (shipped
in 9959d3d). Where that example showed what the *graph* resolver can derive, this one
shows what the *language contract* adds -- the checks the graph probe deliberately
could not make (PIPELINE_REVIEW_08, "Later typed check" / "Typed follow-up"):

  * a failed check supplies no compiled candidate (INVALID_CANDIDATE, null hashes);
  * a swapped pair of same-typed member targets stays detectable (MISMATCH),
    *but only against a separately pinned intent* -- withhold the pin and the same
    swap is undetected (UNCONFIRMED).

It uses the existing inert `layout32-v1` pipeline (`compile_source_v1` /
`check_intent_v1`) with two `i32` members named `N` and `a`, two checked additions of
1, a total budget of 14, and AOS snapshots (15,2), (16,2), (16,3). No new grammar,
evaluator, public API or type system is introduced.

Honesty of scope (retained from the graph example's "unavailable typed facts"):
  * Nothing here executes -- execution NOT_RUN, source authority NOT_GRANTED, formal
    proof NOT_PROVED throughout; the test fails if any executor is called.
  * A MISMATCH is a *valid* compilation that differs from the frozen requirement, not
    an invalid candidate.
  * Member names identify *targets*. Detecting the N/a swap needs the pinned intent
    and gives no general static guarantee about the origin of two integer values.
  * INVALID_CANDIDATE is a *compile-time* rejection; keep it separate from the
    *execution-time* law NO_PARTIAL_RESULT_ON_FAILURE, which is not exercised here.

The versioned fixture lives at tests/fixtures/typed-check-example-v1.json, a separate
file and version from the dependency example, outside the hash-bound reviewed-evidence
packet.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl import (
    field_execution_v1 as E,
    operation_contract_v1 as C,
    pipeline_contract_v1 as P,
    visilang_pipeline_frontend_v1 as F,
    visilang_pipeline_intent_v1 as I,
)
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogEntryV1,
    CapabilityCatalogV1,
    HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1,
    make_record_v1,
    pack_records_v1,
    parse_record_v1,
)

EXAMPLE_SCHEMA = "relativity.pipeline-typed-check-example/v1"
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/typed-check-example-v1.json"

# Two i32 members N and a, and the three AOS snapshots the review probed at 6caadd8.
# The pipeline adds 1 to N (15 -> 16) then 1 to a (2 -> 3): (15,2) -> (16,2) -> (16,3).
_PAIRS = ((15, 2), (16, 2), (16, 3))


def _hosts() -> dict:
    schema = parse_record_v1("record Pair:\n    N: i32\n    a: i32\n")
    states = tuple(
        E.prepare_records_v1(pack_records_v1(schema, (make_record_v1(schema, {"N": n, "a": a}),), "AOS"))
        for n, a in _PAIRS
    )
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(
        C.CAPABILITY_IDENTITY, HEADLESS_EXECUTABLE, None,
        hashlib.sha256(b"typed-check fixture only").hexdigest()),))
    bindings = F.make_bindings_v1(
        "typed-check", "r1", schemas=(("Pair", schema),),
        snapshots=tuple((f"state_{{{i}}}", p) for i, p in enumerate(states)))
    return dict(
        bindings=bindings, catalog=catalog,
        expected_bindings_sha256=F.bindings_sha256_v1(bindings),
        expected_catalog_sha256=hashlib.sha256(C.catalog_bytes_v1(catalog)).hexdigest())


def _baseline_source() -> dict:
    return {
        "schema": "visilang.pipeline-source.v1", "pipeline_id": "typed-check/pair",
        "profile": "layout32-v1", "bindings": {"id": "typed-check", "revision": "r1"},
        "record": "Pair", "snapshots": ["state₀", "state₁", "state₂"],
        "max_steps": 14,
        "stages": [
            {"id": "add_N", "operation": "CHECKED_ADD_CONSTANT_V1", "member": "N",
             "dtype": "i32", "operand": 1, "max_steps": 7},
            {"id": "add_a", "operation": "CHECKED_ADD_CONSTANT_V1", "member": "a",
             "dtype": "i32", "operand": 1, "max_steps": 7},
        ],
    }


def _swapped_source() -> dict:
    doc = _baseline_source()
    doc["stages"][0]["member"], doc["stages"][1]["member"] = "a", "N"
    return doc


def _rejected_source() -> dict:
    doc = _baseline_source()
    doc["stages"][1]["max_steps"] = 6  # below 7 x 1 invocation -> BUDGET_DENIED -> STAGE_REJECTED
    return doc


def _observe(candidate: dict, *, intent, digest, pins, provide_digest: bool) -> dict:
    kwargs = dict(intent=intent, **pins)
    if provide_digest:
        kwargs["expected_intent_sha256"] = digest
    report = json.loads(I.check_intent_v1(canonical_json_v1(candidate), **kwargs).document)
    return {
        "status": report["status"],
        "confirmation": report["confirmation"],
        "execution": report["execution"],
        "source_authority": report["source_authority"],
        "formal_proof": report["formal_proof"],
        "comparison": report["comparison"],
        "member_differences": [
            {"path": d["path"], "expected": d["expected"], "actual": d["actual"]}
            for d in report["differences"] if d["path"].endswith("/member")
        ],
        "candidate_pipeline_sha256": report["candidate_pipeline_sha256"],
        "candidate_compile_receipt_sha256": report["candidate_compile_receipt_sha256"],
        "diagnostics": [{"code": x["code"], "path": x["path"]} for x in report["diagnostics"]],
    }


_CASES = (
    ("baseline", "stage 0 targets N, stage 1 targets a (equals the retained intent)",
     _baseline_source, True),
    ("swapped_targets", "swap only the two member targets; both remain i32",
     _swapped_source, True),
    ("swapped_targets_unpinned", "the same swapped candidate, with the intent digest withheld",
     _swapped_source, False),
    ("rejected_stage", "baseline, but stage 1 budget reduced from 7 to 6 steps",
     _rejected_source, True),
)


def build_typed_check_document() -> dict:
    pins = _hosts()
    intent_source = canonical_json_v1(_baseline_source())
    intent = I.draft_intent_v1(intent_source, **pins)
    digest = I.intent_sha256_v1(intent)
    cases = [
        {"name": name, "change": change, "intent_digest_provided": provide,
         "candidate_source": builder(),
         "observed": _observe(builder(), intent=intent, digest=digest, pins=pins, provide_digest=provide)}
        for name, change, builder, provide in _CASES
    ]
    return {
        "schema": EXAMPLE_SCHEMA,
        "title": "Typed check: a swapped same-typed target is caught only against a pinned intent",
        "availability": {
            "supplied_by_pipeline_contract": [
                "candidate_compiles_to_a_pipeline",
                "comparison_against_a_separately_pinned_intent",
                "member_target_identity_by_name",
                "statuses_match_mismatch_unconfirmed_invalid_candidate",
            ],
            "not_supplied_here": [
                "mathematical_certification",
                "execution",
                "execution_law_no_partial_result_on_failure",
                "origin_of_two_integer_values",
            ],
            "note": (
                "A MISMATCH is a valid compilation that differs from the frozen "
                "requirement, not an invalid candidate. Member names identify targets; "
                "detecting the N/a swap needs the pinned intent and gives no static "
                "guarantee about the origin of two integer values (withhold the pin and "
                "the same swap is UNCONFIRMED). INVALID_CANDIDATE is a compile-time "
                "rejection with null candidate hashes, kept separate from the "
                "execution-time law NO_PARTIAL_RESULT_ON_FAILURE. Nothing here executes: "
                "execution NOT_RUN, source authority NOT_GRANTED, formal proof NOT_PROVED."
            ),
        },
        "intent": {"source": json.loads(intent_source), "intent_sha256": digest},
        "cases": cases,
    }


def canonical_document_bytes() -> bytes:
    text = json.dumps(
        build_typed_check_document(),
        ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True,
    ) + "\n"
    return text.encode("ascii")


# ---- offline reproduction ----------------------------------------------------

def test_fixture_reproduces_byte_for_byte_offline() -> None:
    assert FIXTURE_PATH.is_file(), f"missing versioned fixture at {FIXTURE_PATH}"
    assert FIXTURE_PATH.read_bytes() == canonical_document_bytes()


def test_document_is_versioned_and_preserves_the_inert_distinctions() -> None:
    document = build_typed_check_document()
    assert document["schema"] == EXAMPLE_SCHEMA
    availability = document["availability"]
    assert set(availability["supplied_by_pipeline_contract"]).isdisjoint(
        availability["not_supplied_here"])
    for absent in ("mathematical_certification", "execution",
                   "execution_law_no_partial_result_on_failure", "origin_of_two_integer_values"):
        assert absent in availability["not_supplied_here"]
    assert [case["name"] for case in document["cases"]] == [
        "baseline", "swapped_targets", "swapped_targets_unpinned", "rejected_stage"]
    # The intent (requirement) is held apart from every candidate.
    assert "intent" in document and "intent_sha256" in document["intent"]


# ---- the review's four-case table, asserted against the live frontend --------

def _drive():
    pins = _hosts()
    intent = I.draft_intent_v1(canonical_json_v1(_baseline_source()), **pins)
    digest = I.intent_sha256_v1(intent)
    return pins, intent, digest


def test_baseline_matches_the_retained_intent_without_executing() -> None:
    pins, intent, digest = _drive()
    observed = _observe(_baseline_source(), intent=intent, digest=digest, pins=pins, provide_digest=True)
    assert observed["status"] == "MATCH"
    assert observed["member_differences"] == []
    assert (observed["execution"], observed["source_authority"], observed["formal_proof"]) == (
        "NOT_RUN", "NOT_GRANTED", "NOT_PROVED")


def test_swapped_same_typed_targets_are_a_mismatch_at_both_member_paths() -> None:
    pins, intent, digest = _drive()
    observed = _observe(_swapped_source(), intent=intent, digest=digest, pins=pins, provide_digest=True)
    assert observed["status"] == "MISMATCH"
    assert observed["member_differences"] == [
        {"path": "/stages/0/member", "expected": "N", "actual": "a"},
        {"path": "/stages/1/member", "expected": "a", "actual": "N"},
    ]
    # The swap changed only the target names; both stages remain i32 in the candidate.
    assert [stage["dtype"] for stage in _swapped_source()["stages"]] == ["i32", "i32"]
    assert observed["comparison"]["pipeline_equal"] is False


def test_same_swap_is_unconfirmed_without_the_pinned_intent_digest() -> None:
    pins, intent, digest = _drive()
    observed = _observe(_swapped_source(), intent=intent, digest=digest, pins=pins, provide_digest=False)
    assert observed["status"] == "UNCONFIRMED"
    assert observed["confirmation"] == "UNCONFIRMED"
    assert observed["member_differences"] == []  # no comparison happens, so the swap is undetected


def test_rejected_stage_is_invalid_candidate_with_null_candidate_hashes() -> None:
    pins, intent, digest = _drive()
    observed = _observe(_rejected_source(), intent=intent, digest=digest, pins=pins, provide_digest=True)
    assert observed["status"] == "INVALID_CANDIDATE"
    assert observed["candidate_pipeline_sha256"] is None
    assert observed["candidate_compile_receipt_sha256"] is None
    assert observed["diagnostics"] == [{"code": "STAGE_REJECTED", "path": "/stages/1"}]


def test_no_executor_is_ever_called(monkeypatch) -> None:
    for module, name in ((E, "execute_prepared_v1"), (C, "execute_contract_v1"), (P, "execute_pipeline_v1")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("an executor must never be called"))
    document = build_typed_check_document()
    assert all(case["observed"]["execution"] == "NOT_RUN" for case in document["cases"])
