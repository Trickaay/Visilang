"""L4.2: bundled standard library -- `math` numeric helpers.

Like `std`, `math` is written in VisiLang (see program_stdlib.STDLIB) and reached
through the linker's stdlib fallback: `from math import sqrt`. Everything is
expressible with the language's own arithmetic -- comparisons (abs/sign/min/max/
clamp), the truncating int() (floor/ceil), loops (pow, the list aggregates), and
Newton's method (sqrt, a float approximation). The interpreter gains nothing.

Checks: each function against a Python oracle, floor/ceil on negatives (the
tricky truncation case), sqrt accuracy and its non-negative precondition (PRG016),
empty/edge inputs, delivery without configuration, and a clean build of the module.
"""
import math as pymath
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src, **kw):
    return program.run(dedent(src), **kw).value


def call1(fn, arg_src):
    return run_value(f"from math import {fn}\nfn main():\n    return {fn}({arg_src})\n")


# ---- comparisons ----

def test_abs():
    assert call1("abs", "0 - 7") == 7
    assert call1("abs", "5") == 5
    assert call1("abs", "0") == 0


def test_sign():
    assert call1("sign", "9") == 1
    assert call1("sign", "0") == 0
    assert call1("sign", "0 - 4") == -1


def test_max_min():
    assert call1("max", "3, 8") == 8
    assert call1("max", "8, 3") == 8
    assert call1("min", "3, 8") == 3
    assert call1("min", "8, 3") == 3


def test_clamp():
    assert call1("clamp", "12, 0, 10") == 10   # above
    assert call1("clamp", "0 - 4, 0, 10") == 0  # below
    assert call1("clamp", "5, 0, 10") == 5      # inside


# ---- floor / ceil (the truncation-direction cases) ----

def test_floor():
    assert call1("floor", "2.7") == 2
    assert call1("floor", "0 - 2.3") == -3     # negative rounds further down
    assert call1("floor", "5") == 5            # already integral
    assert call1("floor", "0 - 5.0") == -5


def test_ceil():
    assert call1("ceil", "2.3") == 3
    assert call1("ceil", "0 - 2.7") == -2      # negative rounds toward zero
    assert call1("ceil", "5") == 5


def test_floor_ceil_match_python_oracle():
    for v in ("2.7", "0 - 2.3", "0.0", "3.0", "0 - 0.5", "99.999"):
        py = float(v.replace("0 - ", "-"))
        assert call1("floor", v) == pymath.floor(py)
        assert call1("ceil", v) == pymath.ceil(py)


# ---- pow ----

def test_pow():
    assert call1("pow", "2, 10") == 1024
    assert call1("pow", "5, 0") == 1
    assert call1("pow", "3, 3") == 27
    assert call1("pow", "10, 1") == 10
    assert call1("pow", "0 - 2, 3") == -8     # negative base, odd exponent
    assert call1("pow", "0 - 2, 4") == 16     # negative base, even exponent


def test_pow_negative_exponent_asserts():
    # must NOT silently return the empty product 1 (range(neg) is empty)
    with pytest.raises(ProgramError) as exc:
        call1("pow", "2, 0 - 3")
    assert exc.value.diagnostic.code == "PRG016"


def test_pow_fractional_exponent_rejected():
    with pytest.raises(ProgramError) as exc:
        call1("pow", "2, 0.5")
    assert exc.value.diagnostic.code == "PRG003"     # range() rejects a float


def test_pow_negative_sign_checked_before_fractional():
    # a negative fractional exponent fails the sign assertion first (PRG016)
    with pytest.raises(ProgramError) as exc:
        call1("pow", "2, 0 - 0.5")
    assert exc.value.diagnostic.code == "PRG016"


# ---- list aggregates ----

def test_sum_product():
    assert call1("sum", "[1, 2, 3, 4]") == 10
    assert call1("sum", "[]") == 0
    assert call1("product", "[1, 2, 3, 4]") == 24
    assert call1("product", "[]") == 1


def test_max_of_min_of():
    assert call1("max_of", "[3, 1, 4, 1, 5, 9, 2]") == 9
    assert call1("min_of", "[3, 1, 4, 1, 5, 9, 2]") == 1
    assert call1("max_of", "[7]") == 7


def test_min_of_on_empty_list_is_index_error():
    with pytest.raises(ProgramError) as exc:
        call1("min_of", "[]")
    assert exc.value.diagnostic.code == "PRG011"


# ---- sqrt (Newton's method) ----

def test_sqrt_exact_cases():
    assert call1("sqrt", "0") == 0.0
    assert call1("sqrt", "4") == 2.0
    assert call1("sqrt", "100") == 10.0


def test_sqrt_matches_python_within_tolerance():
    for v in ("2", "3", "0.25", "10", "1000000", "0.0001"):
        got = call1("sqrt", v)
        assert abs(got - pymath.sqrt(float(v))) < 1e-9


def test_sqrt_converges_at_extreme_magnitudes():
    # the fixed-iteration seed used to diverge badly here (e.g. 1e24 -> ~4.66e14);
    # the monotone-convergence loop reaches the true root across the float range.
    for v in ("1e-24", "1e-12", "1e12", "1e24", "1e300", "1e-300"):
        got = call1("sqrt", v)
        expected = pymath.sqrt(float(v))
        assert abs(got - expected) <= 1e-9 * expected


def test_sqrt_of_negative_asserts():
    with pytest.raises(ProgramError) as exc:
        call1("sqrt", "0 - 1")
    assert exc.value.diagnostic.code == "PRG016"


# ---- delivery / soundness ----

def test_math_resolves_without_configuration():
    assert run_value("from math import abs\nfn main():\n    return abs(0 - 3)\n") == 3


def test_math_module_builds_clean():
    src = dedent("""
        from math import sqrt, floor, sum
        fn main():
            return floor(sqrt(sum([3, 4, 9])))
    """)
    _entry, registry = program_modules.link_all(src)
    assert "math" in registry
    for _name, mod in registry.items():
        assert [d.code for d in program.check_program(mod.program, mod.imported_types)] == []


# ---- not bypassed: Python oracle over a composed computation ----

def test_math_pipeline_matches_oracle():
    # hypotenuse-style: floor(sqrt(sum of squares)) over a list
    src = """
    from math import sqrt, floor, sum, pow
    fn sq(x):
        return pow(x, 2)
    fn main():
        let xs = [3, 4, 12]
        let squares = []
        for x in xs:
            push(squares, sq(x))
        return floor(sqrt(sum(squares)))
    """
    got = program.run(dedent(src)).value
    expected = pymath.floor(pymath.sqrt(sum(x * x for x in [3, 4, 12])))
    assert expected == 13
    assert got == expected
