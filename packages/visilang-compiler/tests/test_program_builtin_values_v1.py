"""L3.8: builtins as first-class function values (`let f = len`).

A bare builtin name used as an expression evaluates to a ``BuiltinValue`` -- a
callable value that can be bound, passed, stored, returned and called the same
ways a user ``FuncValue`` can (directly `f(x)`, via postfix `fs[0](x)`, and via
`apply(f, args)`). Dispatch for both callable kinds goes through one
``call_value`` path; a builtin value's arity/type checks are exactly the direct
builtin's (PRG005 arity, PRG003 bad operand).

This closes the L3.4 limitation that only module functions could be referenced
as values. ``contains`` of this feature: the builtin's *contents* (its result)
stay unknown to the static pass, so a bound builtin is typed ``unknown`` just
like a ``FuncValue`` -- no new static machinery, no false positives.

Checks runtime semantics across all call forms, shadowing, runtime errors, the
static pass (no false positive on a valid bound builtin, concrete non-function
still PRG015, genuinely unknown name still PRG002) and -- via a Python oracle --
that a runtime-selected builtin really runs through the interpreter.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run(src):
    return program.run(dedent(src))


def run_value(src):
    return run(src).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime: bind and call a builtin value ----

def test_bind_and_call_len():
    assert run_value("fn main():\n    let f = len\n    return f([1, 2, 3])\n") == 3


def test_bind_and_call_several_builtins():
    assert run_value('fn main():\n    let u = upper\n    return u("abc")\n') == "ABC"
    assert run_value('fn main():\n    let c = int\n    return c("42")\n') == 42
    assert run_value('fn main():\n    let s = str\n    return s(7)\n') == "7"


def test_builtin_value_renders_distinctly():
    assert run_value("fn main():\n    let f = len\n    return str(f)\n") == "<builtin len>"


def test_variadic_builtin_as_value():
    r = run('fn main():\n    let p = print\n    p("hello", "world")\n    return 0\n')
    assert r.stdout == ("hello world",)
    assert r.value == 0


# ---- runtime: builtin value flows through higher-order code ----

def test_builtin_passed_to_visilang_higher_order_fn():
    src = """
    fn map1(f, xs):
        let out = []
        for x in xs:
            push(out, f(x))
        return out

    fn main():
        return map1(len, ["a", "bb", "ccc"])
    """
    assert run_value(src) == [1, 2, 3]


def test_builtin_value_via_apply():
    assert run_value("fn main():\n    return apply(len, [[1, 2, 3, 4]])\n") == 4
    assert run_value('fn main():\n    return apply(upper, ["xy"])\n') == "XY"


def test_builtin_value_stored_in_list_and_postfix_called():
    assert run_value('fn main():\n    let fs = [len]\n    return fs[0]("abcd")\n') == 4


def test_builtin_value_returned_from_fn():
    src = """
    fn picker():
        return lower

    fn main():
        return picker()("ABC")
    """
    assert run_value(src) == "abc"


# ---- runtime: shadowing and errors ----

def test_local_variable_shadows_builtin_name():
    # a bound variable wins over the builtin of the same name (lexical scope)
    assert run_value("fn main():\n    let len = 5\n    return len\n") == 5


def test_wrong_arity_on_builtin_value_is_prg005():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let f = len\n    return f(1, 2)\n")
    assert exc.value.diagnostic.code == "PRG005"


def test_builtin_value_operand_check_still_fires_prg003():
    # len() of an int is a type error whether called directly or via a value
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let f = len\n    return f(5)\n")
    assert exc.value.diagnostic.code == "PRG003"


def test_calling_a_noncallable_bound_value_is_prg007():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let x = 5\n    return x(3)\n")
    assert exc.value.diagnostic.code == "PRG007"


# ---- static pass ----

def test_static_no_false_positive_on_bound_builtin():
    assert diag_codes(
        """
        fn main():
            let f = len
            let g = upper
            return f([1, 2, 3])
        """
    ) == set()


def test_static_bare_builtin_name_is_not_unknown():
    # referencing a builtin as a value must not be reported as an unknown name
    assert "PRG002" not in diag_codes("fn main():\n    let f = len\n    return 0\n")


def test_static_concrete_nonfunction_call_still_prg015():
    assert "PRG015" in diag_codes("fn main():\n    let x = 5\n    return x(3)\n")


def test_static_unknown_name_still_prg002():
    assert "PRG002" in diag_codes("fn main():\n    return nope\n")


# ---- not bypassed: Python oracle over a runtime-selected builtin ----

def _apply_op(name, s):
    """Reference for the three builtins the VisiLang program dispatches on."""
    if name == "len":
        return len(s)
    if name == "upper":
        return s.upper()
    if name == "lower":
        return s.lower()
    raise AssertionError(name)


def test_runtime_selected_builtin_matches_oracle():
    # A list of builtin values is indexed by a loop variable, so the function
    # that runs is chosen at run time. A constant-fold bypass or a hard-coded
    # answer would diverge from the oracle. `len` returns an int while
    # `upper`/`lower` return strings, so the result is a genuinely heterogeneous
    # list produced by three different builtins over one input.
    src = """
    fn run_ops(ops, s):
        let out = []
        for op in ops:
            push(out, op(s))
        return out

    fn main():
        let ops = [len, upper, lower]
        return run_ops(ops, "AbCd")
    """
    got = run_value(src)
    expected = [_apply_op(n, "AbCd") for n in ("len", "upper", "lower")]
    assert expected == [4, "ABCD", "abcd"]
    assert got == expected
