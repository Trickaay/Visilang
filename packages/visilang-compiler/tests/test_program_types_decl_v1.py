"""L3.11: static `type` declarations + `match` with exhaustiveness.

`type Name = A | B | C` declares a tagged-union / sum type. `match` dispatches a
tagged value on its tag, one block arm per variant, with an optional `_` default.
Because the arms are syntactic and name a declared type's variants, exhaustiveness
is a sound set comparison: a match with no `_` must cover every variant of the
(single) type its arms name. `type` declarations are erased at run time; `match`
dispatches on the value's actual tag (a tag no arm handles, with no `_`, is
PRG019).

Checks: parsing + runtime dispatch (all variants, wildcard, payload via untag,
nested), runtime errors (PRG019, match on a non-tagged value PRG003), static
exhaustiveness and the `_` opt-out, arm-tag validation (unknown variant, mixed
types, duplicate arm), declaration validation (duplicate type/variant, cross-type
variant), absence of false positives, and a Python-oracle shape-area dispatch.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


# a shape sum type + a total dispatcher used by several tests
_SHAPE = """
type Shape = Circle | Square | Rectangle

fn name_of(s):
    match s:
        Circle:
            return "circle"
        Square:
            return "square"
        Rectangle:
            return "rectangle"
"""


def _run(body):
    return program.run(_SHAPE + "\n" + dedent(body)).value


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime: dispatch ----

def test_dispatch_each_variant():
    assert _run('fn main():\n    return name_of(tagged("Circle"))\n') == "circle"
    assert _run('fn main():\n    return name_of(tagged("Square"))\n') == "square"
    assert _run('fn main():\n    return name_of(tagged("Rectangle"))\n') == "rectangle"


def test_wildcard_arm():
    src = """
    type Shape = Circle | Square | Rectangle
    fn only_circle(s):
        match s:
            Circle:
                return 1
            _:
                return 0
    fn main():
        return [only_circle(tagged("Circle")), only_circle(tagged("Square"))]
    """
    assert run_value(src) == [1, 0]


def test_payload_via_untag():
    src = """
    type Box = Full | Empty
    fn contents(b):
        match b:
            Full:
                return untag(b)
            Empty:
                return 0
    fn main():
        return [contents(tagged("Full", 42)), contents(tagged("Empty"))]
    """
    assert run_value(src) == [42, 0]


def test_match_is_erased_at_runtime_type_decls_have_no_effect():
    # a program with a type decl but tags that aren't matched still runs fine
    assert run_value('type T = A | B\nfn main():\n    return tag_of(tagged("A"))\n') == "A"


# ---- runtime: errors ----

def test_unhandled_tag_is_prg019():
    src = """
    type T = A | B
    fn pick(x):
        match x:
            A:
                return 1
            _:
                return 2
    fn main():
        return pick(tagged("A"))
    """
    # sanity: the above is fine; now a no-default match that misses at runtime
    bad = """
    type T = A | B
    fn pick(x):
        match x:
            A:
                return 1
            B:
                return 2
    fn main():
        return pick(tagged("C"))
    """
    assert run_value(src) == 1
    with pytest.raises(ProgramError) as exc:
        run_value(bad)
    assert exc.value.diagnostic.code == "PRG019"


def test_match_on_nontagged_is_prg003():
    with pytest.raises(ProgramError) as exc:
        _run("fn main():\n    return name_of(5)\n")
    assert exc.value.diagnostic.code == "PRG003"


# ---- static: exhaustiveness ----

def test_exhaustive_match_is_clean():
    assert diag_codes(_SHAPE + '\nfn main():\n    return name_of(tagged("Circle"))\n') == set()


def test_non_exhaustive_match_is_prg015():
    src = """
    type Shape = Circle | Square | Rectangle
    fn f(s):
        match s:
            Circle:
                return 1
            Square:
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_wildcard_opts_out_of_exhaustiveness():
    src = """
    type Shape = Circle | Square | Rectangle
    fn f(s):
        match s:
            Circle:
                return 1
            _:
                return 0
    fn main():
        return 0
    """
    assert diag_codes(src) == set()


# ---- static: arm-tag validation ----

def test_unknown_variant_arm_is_prg015():
    src = """
    type Shape = Circle | Square
    fn f(s):
        match s:
            Circle:
                return 1
            Trapezoid:
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_arms_mixing_types_is_prg015():
    src = """
    type A = X | Y
    type B = P | Q
    fn f(s):
        match s:
            X:
                return 1
            P:
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_duplicate_arm_is_prg015():
    src = """
    type Shape = Circle | Square
    fn f(s):
        match s:
            Circle:
                return 1
            Circle:
                return 2
            Square:
                return 3
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_match_on_known_nontagged_is_prg015():
    src = """
    type Shape = Circle | Square
    fn f():
        let n = 5
        match n:
            Circle:
                return 1
            Square:
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


# ---- static: declaration validation ----

def test_duplicate_variant_in_decl_is_prg006():
    assert "PRG006" in diag_codes("type T = A | B | A\nfn main():\n    return 0\n")


def test_duplicate_type_name_is_prg006():
    assert "PRG006" in diag_codes("type T = A\ntype T = B\nfn main():\n    return 0\n")


def test_variant_in_two_types_is_prg015():
    assert "PRG015" in diag_codes("type A = X | Y\ntype B = Y | Z\nfn main():\n    return 0\n")


# ---- static: no false positives ----

def test_valid_program_with_types_and_match_is_clean():
    src = """
    type Light = Red | Amber | Green
    fn go(l):
        match l:
            Red:
                return false
            Amber:
                return false
            Green:
                return true
    fn main():
        return go(tagged("Green"))
    """
    assert diag_codes(src) == set()


# ---- not bypassed: Python oracle (shape areas dispatched via match) ----

def test_match_area_dispatch_matches_oracle():
    # Each shape is a tagged value carrying a record payload; match dispatches to
    # the per-variant area formula. A bypass or constant would diverge from the
    # Python oracle computing the same formulas.
    src = """
    type Shape = Circle | Square | Rectangle

    fn area(s):
        match s:
            Circle:
                let c = untag(s)
                return 3 * c.r * c.r
            Square:
                let q = untag(s)
                return q.side * q.side
            Rectangle:
                let r = untag(s)
                return r.w * r.h

    fn main():
        let shapes = [tagged("Circle", {r: 2}), tagged("Square", {side: 3}), tagged("Rectangle", {w: 4, h: 5})]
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

    expected = [area("Circle", {"r": 2}), area("Square", {"side": 3}), area("Rectangle", {"w": 4, "h": 5})]
    assert expected == [12, 9, 20]
    assert got == expected
