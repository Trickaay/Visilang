"""L3.13: optional parameter and return type annotations.

`fn area(w: int, h: int) -> int:` annotates parameters (`name: Type`) and the
return (`-> Type`). A type name is a builtin (int, float, bool, str, list, map,
record) or a declared sum type (which resolves to the tagged category). Both are
optional and per-parameter; an unannotated parameter stays unknown.

Annotations are the inverse of the inferencer's usual "unknown": the author
supplies a known type, so the checker can eagerly flag (a) body misuse of a typed
parameter, (b) a return whose type contradicts the declaration, and (c) a call
argument whose known type contradicts the parameter -- and a declared return type
propagates to callers even where body inference gives up. Soundness is one-sided:
every check fires only when the *other* side is also statically known, so no valid
program is rejected (unknown arguments, int->float widening, and annotations that
may name an imported type are all accepted / deferred). Annotations are erased at
run time.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime: annotations are erased ----

def test_annotations_do_not_change_execution():
    src = """
    fn add(a: int, b: int) -> int:
        return a + b
    fn main():
        return add(2, 3)
    """
    assert run_value(src) == 5


def test_sum_type_annotation_runs():
    src = """
    type Shape = Circle | Square
    fn area(s: Shape) -> int:
        match s:
            Circle(c):
                return c.r
            Square(q):
                return q.side
    fn main():
        return [area(tagged("Circle", {r: 2})), area(tagged("Square", {side: 5}))]
    """
    assert run_value(src) == [2, 5]


# ---- eager checks the annotation enables ----

def test_body_misuse_of_typed_param_flagged():
    assert "PRG015" in diag_codes("fn f(n: int):\n    return n + \"x\"\nfn main():\n    return 0\n")


def test_return_type_mismatch_flagged():
    assert "PRG015" in diag_codes("fn f() -> int:\n    return \"hello\"\nfn main():\n    return 0\n")


def test_call_argument_mismatch_flagged():
    assert "PRG015" in diag_codes("fn f(n: int):\n    return n\nfn main():\n    return f(\"nope\")\n")


def test_sum_type_param_misuse_flagged():
    src = """
    type Shape = Circle | Square
    fn f(s: Shape):
        return s + 1
    fn main():
        return 0
    """
    assert "PRG015" in diag_codes(src)


def test_unknown_annotation_type_flagged():
    assert "PRG015" in diag_codes("fn f(x: Widget):\n    return x\nfn main():\n    return 0\n")


def test_float_where_int_declared_flagged():
    assert "PRG015" in diag_codes("fn f() -> int:\n    return 3.5\nfn main():\n    return 0\n")


# ---- declared return propagates across a call boundary ----

def test_declared_return_propagates_to_caller():
    # map_get's result is untracked (unknown); the `-> int` annotation pins it, so
    # the outer call to f(int) type-checks cleanly through the boundary.
    src = """
    fn lookup(m, k) -> int:
        return map_get(m, k)
    fn f(n: int):
        return n
    fn main():
        let m = map_new()
        return f(lookup(m, "k"))
    """
    assert diag_codes(src) == set()


def test_declared_return_mismatch_at_caller_flagged():
    # g is pinned to its declared `-> str`; passing its result to an int param
    # is a definite mismatch the caller sees even though g's body is a bare param.
    src = """
    fn g(x) -> str:
        return x
    fn f(n: int):
        return n
    fn main():
        return f(g(1))
    """
    assert "PRG015" in diag_codes(src)


# ---- soundness: no false positives ----

def test_valid_annotated_program_is_clean():
    src = """
    fn area(w: int, h: int) -> int:
        return w * h
    fn main():
        return area(3, 4)
    """
    assert diag_codes(src) == set()


def test_unknown_argument_type_not_flagged():
    # y's type is unknown (id returns its bare param), so passing it to an int
    # param must not be flagged.
    src = """
    fn id(x):
        return x
    fn f(n: int):
        return n
    fn main():
        let y = id(5)
        return f(y)
    """
    assert diag_codes(src) == set()


def test_int_accepted_where_float_declared():
    assert diag_codes("fn f() -> float:\n    return 3\nfn main():\n    return 0\n") == set()


def test_unannotated_params_still_unknown():
    # a function with no annotations behaves exactly as before: no eager checks.
    src = """
    fn f(x):
        return x + 1
    fn main():
        return f("ok")
    """
    assert diag_codes(src) == set()


# ---- cross-module: an imported sum type is a valid annotation ----

def test_imported_type_annotation_resolves_at_build():
    shapes = "export type Shape = Circle | Square\n"
    main = """
    from shapes import Shape
    fn area(s: Shape) -> int:
        match s:
            Circle(c):
                return c.r
            Square(q):
                return q.side
    fn main():
        return area(tagged("Circle", {r: 7}))
    """
    # isolated check defers the unknown annotation (Shape may be imported)
    assert diag_codes(main) == set()
    # whole-program build resolves Shape and stays clean
    _entry, registry = program_modules.link_all(dedent(main), modules={"shapes": shapes})
    for _name, mod in registry.items():
        assert [d.code for d in program.check_program(mod.program, mod.imported_types)] == []
    assert program.run(dedent(main), modules={"shapes": shapes}).value == 7


# ---- not bypassed: Python oracle (fully-annotated arithmetic) ----

def test_annotated_arithmetic_matches_oracle():
    src = """
    fn poly(x: int, a: int, b: int, c: int) -> int:
        return a * x * x + b * x + c
    fn main():
        let out = []
        for x in range(5):
            push(out, poly(x, 2, 3, 1))
        return out
    """
    got = program.run(dedent(src)).value

    def poly(x, a, b, c):
        return a * x * x + b * x + c

    expected = [poly(x, 2, 3, 1) for x in range(5)]
    assert expected == [1, 6, 15, 28, 45]
    assert got == expected
    # and it type-checks clean
    assert diag_codes(src) == set()
