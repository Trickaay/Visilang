"""L3.2: string-operation builtins upper/lower/substr/index_of/replace/contains.

Checks runtime semantics and bounds, the sound static type pass (return types +
argument types) and the shared static arity check.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(expr_body):
    return program.run(dedent(expr_body)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


def run_expr(expr):
    # evaluate a single expression by returning it from main
    return program.run(f"fn main():\n    return {expr}\n").value


# ---- runtime semantics ----

def test_upper_and_lower():
    assert run_expr('upper("aBc")') == "ABC"
    assert run_expr('lower("aBc")') == "abc"


def test_contains():
    assert run_expr('contains("hello world", "o w")') is True
    assert run_expr('contains("hello", "z")') is False


def test_index_of_found_and_absent():
    assert run_expr('index_of("banana", "na")') == 2
    assert run_expr('index_of("banana", "z")') == -1


def test_replace_all_occurrences():
    assert run_expr('replace("a.b.c", ".", "-")') == "a-b-c"


def test_substr_basic_and_clamped():
    assert run_expr('substr("abcdef", 1, 3)') == "bcd"
    assert run_expr('substr("abc", 1, 99)') == "bc"       # length clamps at end
    assert run_expr('substr("abc", 3, 2)') == ""          # start == len -> empty
    assert run_expr('substr("abc", 0, 0)') == ""


# ---- runtime error cases (checked operations) ----

def test_substr_start_out_of_range_is_prg011():
    with pytest.raises(ProgramError) as exc:
        run_expr('substr("abc", 4, 1)')
    assert exc.value.diagnostic.code == "PRG011"


def test_substr_negative_length_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr('substr("abc", 0, 0 - 1)')
    assert exc.value.diagnostic.code == "PRG003"


def test_replace_empty_pattern_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr('replace("abc", "", "x")')
    assert exc.value.diagnostic.code == "PRG003"


def test_upper_non_string_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr("upper(5)")
    assert exc.value.diagnostic.code == "PRG003"


# ---- static checks (type pass + arity) ----

def test_check_flags_non_string_arg_statically():
    assert "PRG015" in diag_codes('fn main():\n    return upper(5)\n')
    assert "PRG015" in diag_codes('fn main():\n    return contains("a", 3)\n')
    assert "PRG015" in diag_codes('fn main():\n    return substr("a", "b", 1)\n')


def test_check_infers_return_types_so_misuse_is_flagged():
    # index_of -> int, so "x" + index_of(...) is a definite + mismatch
    assert "PRG015" in diag_codes('fn main():\n    return "x" + index_of("ab", "a")\n')
    # contains -> bool, so contains(...) + 1 is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    return contains("ab", "a") + 1\n')


def test_check_flags_wrong_arity():
    assert "PRG005" in diag_codes('fn main():\n    return upper("a", "b")\n')
    assert "PRG005" in diag_codes('fn main():\n    return substr("a", 1)\n')


def test_valid_string_pipeline_has_no_diagnostics():
    assert diag_codes("""
        fn main():
            let s = lower(trim("  Hello World  "))
            if contains(s, "world"):
                return upper(replace(s, "world", "visilang"))
            return substr(s, 0, 5)
    """) == set()


# ---- not bypassed: VisiLang matches a Python oracle ----

def test_string_ops_not_bypassed_matches_python_oracle():
    raw = "  The Quick Brown Fox  "            # no quotes/backslashes -> safe as a literal
    s = raw.strip().lower()
    expected = s.replace("quick", "slow").upper() if ("brown" in s) else s[0:3]
    got = run_value("""
        fn main():
            let s = lower(trim("  The Quick Brown Fox  "))
            if contains(s, "brown"):
                return upper(replace(s, "quick", "slow"))
            return substr(s, 0, 3)
    """)
    assert got == expected
