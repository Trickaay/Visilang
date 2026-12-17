"""A small, versioned rc1 "first-release language check" example for the atlas.

The third atlas example (after the exec-graph dependency example 9959d3d and the
pipeline typed-check example 00da016). PIPELINE_REVIEW_08's "first-release language
check" keeps two things distinct: the atlas checks *slot roles*; a mathematical
*evaluator validates the witness*. Both are exercised here on individual requests
only -- no downstream scheduling or suppression is claimed.

IMPORTANT -- independent reference, NOT the sealed rc1 evaluator. The real VisiLang
rc1 `evaluate()` is sealed and absent from this checkout. The verifier below is a
small, self-contained, inert reference implementing only textbook multiplicative-order
number theory (unit test gcd(a,N)=1, a^r == 1 mod N, minimality). It does not bind to,
import, or reproduce any sealed rc1 code; it reproduces standard math that the sealed
evaluator happens to grade. The verdict vocabulary mirrors the documented codes
(CertifiedOrder[ZModUnits] / BAD_ORDER_WITNESS / NONMINIMAL_ORDER / NONUNIT) so the
atlas example reads against the same names.

Witness semantics (CertifiedOrder[ZModUnits]) for a claimed order r of base a mod N:
  * gcd(a, N) != 1                         -> NONUNIT          (a is not a unit)
  * a^r != 1 (mod N)                       -> BAD_ORDER_WITNESS (r is not a period)
  * a^r == 1 but some 0 < s < r has a^s==1 -> NONMINIMAL_ORDER  (r is a period, not THE order)
  * a^r == 1 and minimal                   -> CERTIFIED_ORDER   (carries a certificate)
Only CERTIFIED_ORDER carries a certificate; no failure supplies one.

For N = 15, a = 2 the order is 4 (2^4 = 16 == 1 mod 15), so r=4 certifies, r=3 is a
bad witness (2^3 = 8), and r=8 is a non-minimal period (2^8 == 1 but 4 already did).

Everything here is inert and deterministic: no execution, no hardware, no sealed-rc1
binding. The versioned fixture lives at tests/fixtures/rc1-language-check-example-v1.json,
a separate file and version from the earlier examples, outside the reviewed-evidence
packet.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

EXAMPLE_SCHEMA = "relativity.rc1-language-check-example/v1"
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/rc1-language-check-example-v1.json"

ORDER_WITNESS_CODES = ("CERTIFIED_ORDER", "BAD_ORDER_WITNESS", "NONMINIMAL_ORDER", "NONUNIT")

# The atlas's ordered positional slot roles for an order request.
SLOT_ROLES = ("N", "a", "r")


# ---- the inert reference evaluator (independent of sealed rc1) ----------------

def verify_order_witness(modulus: int, base: int, witness: int) -> dict:
    """Grade a claimed multiplicative order r = `witness` of `base` modulo `modulus`.

    Deterministic, inert, and total over the admitted integer domain. Returns a
    verdict and a certificate that is present only on CERTIFIED_ORDER.
    """
    if not all(type(x) is int for x in (modulus, base, witness)):
        raise TypeError("modulus, base and witness must be exact ints")
    if modulus < 2 or not (0 <= base < modulus) or witness < 1:
        raise ValueError("require modulus >= 2, 0 <= base < modulus, witness >= 1")
    if math.gcd(base, modulus) != 1:
        return {"verdict": "NONUNIT", "certificate": None}
    if pow(base, witness, modulus) != 1:
        return {"verdict": "BAD_ORDER_WITNESS", "certificate": None}
    # a^witness == 1: witness is a period. It is THE order iff no smaller positive
    # power is 1. Checking every 0 < s < witness is exact for the bounded domain.
    minimal = all(pow(base, s, modulus) != 1 for s in range(1, witness))
    if not minimal:
        return {"verdict": "NONMINIMAL_ORDER", "certificate": None}
    return {"verdict": "CERTIFIED_ORDER",
            "certificate": {"domain": "ZModUnits", "modulus": modulus, "base": base, "order": witness}}


# ---- the atlas slot-role decoder ---------------------------------------------

def decode_ordered_slots(slots: list) -> dict:
    """Decode positional slots. Each slot carries its own name; position fixes the
    role. A name that disagrees with its position is the wrong order and is rejected
    -- a complete N/a slot swap (keeping names) fails here even though both are ints.
    """
    if len(slots) != len(SLOT_ROLES):
        return {"ok": False, "reason": "ARITY"}
    for index, slot in enumerate(slots):
        if slot["name"] != SLOT_ROLES[index]:
            return {"ok": False, "reason": "WRONG_ORDER"}
    return {"ok": True, "triple": {role: slots[index]["value"] for index, role in enumerate(SLOT_ROLES)}}


def decode_named_object(obj: dict) -> dict:
    """Decode a named-argument object. Role is the key, so key order is irrelevant;
    reordering keys preserves the decoded triple."""
    if set(obj) != set(SLOT_ROLES):
        return {"ok": False, "reason": "KEYS"}
    return {"ok": True, "triple": {role: obj[role] for role in SLOT_ROLES}}


# ---- the four independent readers + slot cases -------------------------------

# Readers 0-2 are the review's exact N=15, a=2 cases; reader 3 is the unit
# precondition. Each reader checks its own supplied triple independently.
_READER_TRIPLES = (
    (15, 2, 4),  # CERTIFIED_ORDER
    (15, 2, 3),  # BAD_ORDER_WITNESS
    (15, 2, 8),  # NONMINIMAL_ORDER
    (15, 3, 1),  # NONUNIT (gcd(3,15) = 3)
)


def _slot(name, value):
    return {"name": name, "value": value}


def build_rc1_document() -> dict:
    readers = [
        {"reader_id": f"reader_{i}", "triple": {"N": n, "a": a, "r": r},
         "observed": verify_order_witness(n, a, r)}
        for i, (n, a, r) in enumerate(_READER_TRIPLES)
    ]
    correct = [_slot("N", 15), _slot("a", 2), _slot("r", 4)]
    swapped = [_slot("a", 2), _slot("N", 15), _slot("r", 4)]  # N and a slots swapped, names kept
    named = {"N": 15, "a": 2, "r": 4}
    named_reordered = {"r": 4, "a": 2, "N": 15}
    slot_cases = [
        {"name": "ordered_slots_correct", "form": "ordered_slots", "slots": correct,
         "observed": decode_ordered_slots(correct)},
        {"name": "ordered_slots_N_a_swapped", "form": "ordered_slots", "slots": swapped,
         "observed": decode_ordered_slots(swapped)},
        {"name": "named_object", "form": "named_object", "object": named,
         "observed": decode_named_object(named)},
        {"name": "named_object_keys_reordered", "form": "named_object", "object": named_reordered,
         "observed": decode_named_object(named_reordered)},
    ]
    return {
        "schema": EXAMPLE_SCHEMA,
        "title": "rc1 language check: certified order witness and ordered slot roles",
        "availability": {
            "supplied_by_reference": [
                "deterministic_order_witness_verdict",
                "certificate_only_on_success",
                "positional_slot_role_decode",
                "named_argument_key_order_invariance",
                "independent_per_reader_check",
            ],
            "not_supplied_here": [
                "sealed_rc1_evaluator_binding",
                "downstream_scheduling_or_suppression",
                "connected_editor_forwarding_or_stale_certificate_reuse",
                "execution_or_hardware",
            ],
            "note": (
                "This verifier is an INDEPENDENT inert reference (textbook "
                "multiplicative-order math), not the sealed rc1 evaluate(); it binds "
                "to no sealed rc1 code. The atlas checks slot roles; the evaluator "
                "validates the witness -- kept distinct. Only CERTIFIED_ORDER carries "
                "a certificate; no failure supplies one. A positional N/a slot swap is "
                "rejected (WRONG_ORDER) even though both values are integers, while a "
                "named-argument object is key-order invariant. Each reader checks its "
                "own triple independently; never forwarding a failed check or reusing a "
                "stale certificate is a future connected-editor property and is NOT "
                "established here (individual requests only). Nothing executes."
            ),
        },
        "order_witness_codes": list(ORDER_WITNESS_CODES),
        "slot_roles": list(SLOT_ROLES),
        "readers": readers,
        "slot_cases": slot_cases,
    }


def canonical_document_bytes() -> bytes:
    text = json.dumps(
        build_rc1_document(),
        ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True,
    ) + "\n"
    return text.encode("ascii")


# ---- offline reproduction ----------------------------------------------------

def test_fixture_reproduces_byte_for_byte_offline() -> None:
    assert FIXTURE_PATH.is_file(), f"missing versioned fixture at {FIXTURE_PATH}"
    assert FIXTURE_PATH.read_bytes() == canonical_document_bytes()


def test_document_is_versioned_and_marks_what_it_does_not_establish() -> None:
    document = build_rc1_document()
    assert document["schema"] == EXAMPLE_SCHEMA
    availability = document["availability"]
    assert set(availability["supplied_by_reference"]).isdisjoint(availability["not_supplied_here"])
    for absent in ("sealed_rc1_evaluator_binding", "downstream_scheduling_or_suppression",
                   "connected_editor_forwarding_or_stale_certificate_reuse", "execution_or_hardware"):
        assert absent in availability["not_supplied_here"]


# ---- the review's named witness verdicts (independent expectations) ----------

def test_order_four_is_certified_with_a_zmod_certificate() -> None:
    result = verify_order_witness(15, 2, 4)
    assert result["verdict"] == "CERTIFIED_ORDER"
    assert result["certificate"] == {"domain": "ZModUnits", "modulus": 15, "base": 2, "order": 4}


def test_witness_three_is_a_bad_order_witness_with_no_certificate() -> None:
    result = verify_order_witness(15, 2, 3)
    assert result["verdict"] == "BAD_ORDER_WITNESS" and result["certificate"] is None


def test_witness_eight_is_nonminimal_with_no_certificate() -> None:
    result = verify_order_witness(15, 2, 8)
    assert result["verdict"] == "NONMINIMAL_ORDER" and result["certificate"] is None


def test_non_unit_base_is_rejected_with_no_certificate() -> None:
    result = verify_order_witness(15, 3, 1)  # gcd(3, 15) = 3
    assert result["verdict"] == "NONUNIT" and result["certificate"] is None


def test_no_failure_verdict_ever_carries_a_certificate() -> None:
    for modulus, base, witness in ((15, 2, 3), (15, 2, 8), (15, 3, 1), (21, 2, 3)):
        assert verify_order_witness(modulus, base, witness)["certificate"] is None


# ---- the atlas slot-role check ------------------------------------------------

def test_ordered_slots_decode_by_position_when_names_agree() -> None:
    slots = [_slot("N", 15), _slot("a", 2), _slot("r", 4)]
    assert decode_ordered_slots(slots) == {"ok": True, "triple": {"N": 15, "a": 2, "r": 4}}


def test_swapping_the_N_and_a_slots_is_rejected_as_wrong_order() -> None:
    # Both values are integers; the swap is caught by the positional role, not type.
    swapped = [_slot("a", 2), _slot("N", 15), _slot("r", 4)]
    assert decode_ordered_slots(swapped) == {"ok": False, "reason": "WRONG_ORDER"}


def test_named_argument_object_is_key_order_invariant() -> None:
    forward = decode_named_object({"N": 15, "a": 2, "r": 4})
    reordered = decode_named_object({"r": 4, "a": 2, "N": 15})
    assert forward == reordered == {"ok": True, "triple": {"N": 15, "a": 2, "r": 4}}


# ---- four independent readers -------------------------------------------------

def test_four_readers_each_check_their_own_triple_independently() -> None:
    document = build_rc1_document()
    verdicts = [reader["observed"]["verdict"] for reader in document["readers"]]
    assert verdicts == ["CERTIFIED_ORDER", "BAD_ORDER_WITNESS", "NONMINIMAL_ORDER", "NONUNIT"]
    # Independence: each reader's verdict is exactly verify_order_witness of its own
    # triple, unaffected by the others.
    for reader in document["readers"]:
        triple = reader["triple"]
        assert reader["observed"] == verify_order_witness(triple["N"], triple["a"], triple["r"])
    # Exactly the certified reader carries a certificate.
    assert [r["observed"]["certificate"] is not None for r in document["readers"]] == [True, False, False, False]
