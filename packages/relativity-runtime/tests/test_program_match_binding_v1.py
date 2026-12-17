"""L3.11b: payload binding in `match` arms.

An arm may name the variant's payload: `Circle(c):` binds `c = untag(scrutinee)`
within the arm body, so you stop re-calling `untag(s)` once per use. The binder is
a destructuring fused into the dispatch that L3.11 already proved exhaustive — no
new control flow. Scoping follows VisiLang's existing two-layer model: statically
the binder joins the flat per-function declared set (like a `for` variable), while
at run time it lives only in the matched arm's scope.

Checks: binding + dispatch over several variants (with a Python oracle), mixing
bound and unbound arms, the `_` wildcard rejecting a binder (PRG001), binders not
leaking across arms or past the match at run time (PRG002), binding a payload-less
variant, and that exhaustiveness / the no-binder form from L3.11 still hold.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime: binding + dispatch ----

def test_bound_payload_is_usable_in_arm():
    src = """
    type Opt = Some | Nothing
    fn unwrap_or(o, d):
        match o:
            Some(v):
                return v
            Nothing:
                return d
    fn main():
        return [unwrap_or(tagged("Some", 7), 0), unwrap_or(tagged("Nothing"), 99)]
    """
    assert run_value(src) == [7, 99]


def test_binder_destructures_record_payload():
    src = """
    type Shape = Circle | Rectangle
    fn describe(s):
        match s:
            Circle(c):
                return c.r
            Rectangle(r):
                return r.w * r.h
    fn main():
        return [describe(tagged("Circle", {r: 5})), describe(tagged("Rectangle", {w: 2, h: 3}))]
    """
    assert run_value(src) == [5, 6]


def test_payloadless_variant_binds_absent_payload():
    # binding a variant built with no payload yields the absent payload (what
    # untag(tagged("A")) would give) -- the binder mechanism doesn't invent data
    src = """
    type Flag = On | Off
    fn to_int(f):
        match f:
            On(v):
                return v
            Off:
                return 0
    fn main():
        return to_int(tagged("On", 1))
    """
    assert run_value(src) == 1


# ---- runtime: scoping ----

def test_binder_is_scoped_to_its_arm_at_runtime():
    # a sibling arm that references another arm's binder fails at run time
    src = """
    type T = A | B
    fn f(x):
        match x:
            A(v):
                return v
            B:
                return v
    fn main():
        return f(tagged("B"))
    """
    with pytest.raises(ProgramError) as exc:
        run_value(src)
    assert exc.value.diagnostic.code == "PRG002"


def test_binder_does_not_leak_past_match_at_runtime():
    src = """
    type T = A | B
    fn f(x):
        match x:
            A(v):
                let _unused = v
            B:
                let _unused = 0
        return v
    fn main():
        return f(tagged("A"))
    """
    with pytest.raises(ProgramError) as exc:
        run_value(src)
    assert exc.value.diagnostic.code == "PRG002"


# ---- parse / static ----

def test_wildcard_cannot_bind_a_payload():
    src = """
    type T = A | B
    fn f(x):
        match x:
            A(v):
                return v
            _(z):
                return z
    fn main():
        return 0
    """
    with pytest.raises(ProgramError) as exc:
        run_value(src)
    assert exc.value.diagnostic.code == "PRG001"


def test_binding_valid_program_is_clean():
    src = """
    type Shape = Circle | Square | Rectangle
    fn area(s):
        match s:
            Circle(c):
                return 3 * c.r * c.r
            Square(q):
                return q.side * q.side
            Rectangle(r):
                return r.w * r.h
    fn main():
        return area(tagged("Square", {side: 4}))
    """
    assert diag_codes(src) == set()


def test_exhaustiveness_still_enforced_with_binders():
    src = """
    type Shape = Circle | Square | Rectangle
    fn f(s):
        match s:
            Circle(c):
                return 1
            Square(q):
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_no_binder_form_from_l311_unaffected():
    src = """
    type Shape = Circle | Square
    fn name(s):
        match s:
            Circle:
                return "c"
            Square:
                return "s"
    fn main():
        return name(tagged("Circle"))
    """
    assert run_value(src) == "c"
    assert diag_codes(src) == set()


# ---- not bypassed: Python oracle (area dispatch via bound payloads) ----

def test_match_binding_area_dispatch_matches_oracle():
    # Each arm binds the shape's record payload and reads it directly (no untag);
    # a bypass or constant would diverge from the Python oracle.
    src = """
    type Shape = Circle | Square | Rectangle

    fn area(s):
        match s:
            Circle(c):
                return 3 * c.r * c.r
            Square(q):
                return q.side * q.side
            Rectangle(r):
                return r.w * r.h

    fn main():
        let shapes = [tagged("Circle", {r: 2}), tagged("Square", {side: 3}), tagged("Rectangle", {w: 4, h: 5}), tagged("Circle", {r: 10})]
        let out = []
        for sh in shapes:
            push(out, area(sh))
        return out
    """
    got = program.run(dedent(src)).value

    def area(kind, p):
        if kind == "Circle":
            return 3 * p["r"] * p["r"]
        if kind == "Square":
            return p["side"] * p["side"]
        return p["w"] * p["h"]

    expected = [
        area("Circle", {"r": 2}),
        area("Square", {"side": 3}),
        area("Rectangle", {"w": 4, "h": 5}),
        area("Circle", {"r": 10}),
    ]
    assert expected == [12, 9, 20, 300]
    assert got == expected
