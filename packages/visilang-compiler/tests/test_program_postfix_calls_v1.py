"""L3.6: postfix calls -- calling the result of an expression, e.g. fs[0](3).

Closes the L3.4 limitation that only a name-bound function value was callable.
A trailing (args) on any postfix node (index, field, call, parenthesised expr)
is an A.CallExpr whose callee must evaluate to a function value. A bare
name(args) is unchanged (still an A.Call). Checks parsing/runtime semantics and
the sound static type pass (PRG015 when the callee has a known non-function type).
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime semantics ----

def test_call_on_list_index():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn dbl(x):
            return x * 2
        fn main():
            let fs = [inc, dbl]
            return fs[0](10) + fs[1](10)
    """) == 11 + 20


def test_call_on_map_get_result():
    assert run_value("""
        fn dbl(x):
            return x * 2
        fn main():
            let m = map_new()
            map_set(m, "f", dbl)
            return map_get(m, "f")(21)
    """) == 42


def test_curried_call_on_call_result():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn dbl(x):
            return x * 2
        fn picker(which):
            if which == 1:
                return inc
            return dbl
        fn main():
            return picker(1)(100) + picker(2)(100)
    """) == 101 + 200


def test_call_on_record_field():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn main():
            let r = {op: inc}
            return r.op(41)
    """) == 42


def test_call_on_parenthesised_expression():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn make():
            return inc
        fn main():
            return (make())(41)
    """) == 42


def test_bare_name_call_still_works_unchanged():
    # regression: a name call is still an A.Call, not an A.CallExpr
    assert run_value("""
        fn sq(x):
            return x * x
        fn main():
            return sq(7)
    """) == 49


# ---- runtime error cases ----

def test_calling_a_non_function_expression_is_prg007():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let xs = [1, 2]\n    return xs[0](3)\n")
    assert exc.value.diagnostic.code == "PRG007"


def test_postfix_call_wrong_arity_is_prg005():
    # fs[0] is a one-parameter function; calling it with two args is an arity error
    with pytest.raises(ProgramError) as exc:
        run_value("""
            fn inc(x):
                return x + 1
            fn main():
                let fs = [inc]
                return fs[0](1, 2)
        """)
    assert exc.value.diagnostic.code == "PRG005"


# ---- static checks ----

def test_calling_a_known_non_function_is_prg015():
    assert "PRG015" in diag_codes("fn main():\n    return (5)(3)\n")
    # upper(...) returns str, so calling its result is a definite error
    assert "PRG015" in diag_codes('fn main():\n    return upper("a")(3)\n')


def test_list_element_call_not_falsely_flagged():
    # list element types are not tracked, so the callee type is unknown -> no
    # false positive; the real error (if any) surfaces at run time
    assert diag_codes("fn main():\n    return [1, 2][0](3)\n") == set()


def test_valid_postfix_calls_have_no_diagnostics():
    assert diag_codes("""
        fn inc(x):
            return x + 1
        fn picker(w):
            return inc
        fn main():
            let fs = [inc]
            return fs[0](1) + picker(1)(2)
    """) == set()


# ---- not bypassed: a dispatch table matches a Python oracle ----

def test_dispatch_table_not_bypassed_matches_python_oracle():
    add1 = lambda x: x + 1
    times2 = lambda x: x * 2
    table = {"a": add1, "b": times2}
    keys = ["a", "b", "a"]
    expected = 0
    for k in keys:
        expected = expected + table[k](10)        # 11 + 20 + 11 = 42
    got = run_value("""
        fn add1(x):
            return x + 1
        fn times2(x):
            return x * 2
        fn main():
            let ops = map_new()
            map_set(ops, "a", add1)
            map_set(ops, "b", times2)
            let keys = ["a", "b", "a"]
            let total = 0
            for k in keys:
                total = total + map_get(ops, k)(10)
            return total
    """)
    assert got == expected
