"""L3.4: first-class function values.

A function can be referenced by name as a value, bound to a variable, passed as
an argument, stored in a list/map, returned, and called indirectly (`f(x)`).
Higher-order functions are written in VisiLang itself; `apply(f, args)` gives
dynamic-arity application. Checks runtime semantics, the shared static arity/name
check, and the sound static type pass (PRG015 for calling a known non-function).
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def run_stdout(src):
    return program.run(dedent(src)).stdout_text


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime semantics ----

def test_reference_by_name_then_indirect_call():
    assert run_value("""
        fn dbl(x):
            return x * 2
        fn main():
            let f = dbl
            return f(21)
    """) == 42


def test_function_as_parameter_higher_order():
    # apply_all is a higher-order function written in VisiLang, not a builtin
    assert run_value("""
        fn inc(x):
            return x + 1
        fn apply_all(f, xs):
            let out = []
            for x in xs:
                push(out, f(x))
            return out
        fn main():
            return apply_all(inc, [1, 2, 3])
    """) == [2, 3, 4]


def test_two_function_parameters_compose():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn dbl(x):
            return x * 2
        fn compose2(f, g, x):
            return f(g(x))
        fn main():
            return compose2(inc, dbl, 10)
    """) == 21


def test_function_stored_in_list_and_map():
    assert run_value("""
        fn inc(x):
            return x + 1
        fn dbl(x):
            return x * 2
        fn main():
            let fs = [inc, dbl]
            let g = fs[1]
            let m = map_new()
            map_set(m, "inc", inc)
            let h = map_get(m, "inc")
            return g(10) + h(10)
    """) == 20 + 11


def test_function_returned_then_called():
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
            let f = picker(1)
            let g = picker(2)
            return f(10) + g(10)
    """) == 11 + 20


def test_apply_builtin_dynamic_arity():
    assert run_value("""
        fn add3(a, b, c):
            return a + b + c
        fn main():
            return apply(add3, [10, 20, 30])
    """) == 60


def test_function_renders_as_value():
    assert run_stdout("""
        fn square(x):
            return x * x
        fn main():
            print(str(square))
    """) == "<function square>\n"


def test_imported_function_is_first_class():
    # a function imported from another module can also be used as a value
    assert program.run(
        dedent("""
            from util import twice
            fn main():
                let f = twice
                return f(21)
        """),
        modules={"util": "export fn twice(x):\n    return x + x\n"},
    ).value == 42


# ---- runtime error cases ----

def test_calling_a_non_function_variable_is_prg007():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let x = 5\n    return x(3)\n")
    assert exc.value.diagnostic.code == "PRG007"


def test_apply_non_function_is_prg007():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    return apply(5, [1])\n')
    assert exc.value.diagnostic.code == "PRG007"


def test_apply_non_list_args_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value("""
            fn inc(x):
                return x + 1
            fn main():
                return apply(inc, 7)
        """)
    assert exc.value.diagnostic.code == "PRG003"


def test_indirect_call_wrong_arity_is_prg005_at_runtime():
    # the applied function checks its own arity when invoked
    with pytest.raises(ProgramError) as exc:
        run_value("""
            fn two(a, b):
                return a + b
            fn call_it(f):
                return f(1)
            fn main():
                return call_it(two)
        """)
    assert exc.value.diagnostic.code == "PRG005"


# ---- static checks ----

def test_function_reference_is_not_an_unknown_name():
    assert diag_codes("""
        fn dbl(x):
            return x * 2
        fn main():
            let f = dbl
            return f(3)
    """) == set()


def test_truly_unknown_name_still_flagged():
    assert "PRG002" in diag_codes("fn main():\n    let f = nope\n    return 0\n")


def test_indirect_call_not_flagged_as_unknown_or_arity():
    # f is a parameter (function value); its arity is unknown statically, so
    # neither PRG002 (unknown function) nor PRG005 (arity) should fire.
    codes = diag_codes("""
        fn run_twice(f, x):
            return f(f(x))
        fn main():
            return 0
    """)
    assert "PRG002" not in codes
    assert "PRG005" not in codes


def test_calling_a_known_non_function_is_prg015_statically():
    assert "PRG015" in diag_codes("fn main():\n    let x = 5\n    return x(3)\n")
    assert "PRG015" in diag_codes('fn main():\n    let s = "hi"\n    return s(3)\n')


def test_apply_arity_and_arg_type_static():
    assert "PRG005" in diag_codes('fn main():\n    return apply(main)\n')          # wrong arg count
    # apply's second argument must be a list
    assert "PRG015" in diag_codes("""
        fn inc(x):
            return x + 1
        fn main():
            return apply(inc, 7)
    """)


def test_valid_higher_order_program_has_no_diagnostics():
    assert diag_codes("""
        fn add(a, b):
            return a + b
        fn fold(f, xs, init):
            let acc = init
            for x in xs:
                acc = f(acc, x)
            return acc
        fn main():
            return fold(add, [1, 2, 3, 4], 0)
    """) == set()


# ---- not bypassed: VisiLang matches a Python oracle ----

def test_fold_not_bypassed_matches_python_oracle():
    data = [1, 2, 3, 4, 5]
    add = lambda a, b: a + b
    mul = lambda a, b: a * b
    expected_sum = 0
    for v in data:
        expected_sum = add(expected_sum, v)        # 15
    expected_prod = 1
    for v in data:
        expected_prod = mul(expected_prod, v)       # 120
    program_src = """
        fn add(a, b):
            return a + b
        fn mul(a, b):
            return a * b
        fn fold(f, xs, init):
            let acc = init
            for x in xs:
                acc = f(acc, x)
            return acc
        fn main():
            let s = fold(add, [1, 2, 3, 4, 5], 0)
            let p = fold(mul, [1, 2, 3, 4, 5], 1)
            return [s, p]
    """
    assert run_value(program_src) == [expected_sum, expected_prod]
