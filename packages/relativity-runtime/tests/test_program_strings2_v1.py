"""L3.7: string-prefix/suffix helpers and list membership.

Adds the builtins ``starts_with(s, prefix)``, ``ends_with(s, suffix)`` (both
string -> bool) and ``includes(xs, x)`` (list membership -> bool).

``includes`` uses VisiLang value equality (bool/bool, str/str, num/num) but is
*total*: a category mismatch between an element and the sought value is "not
equal" rather than a type error, so a heterogeneous list never crashes the scan.
Crucially bool stays distinct from int (True != 1), while int and float compare
as numbers (1 == 1.0).

Checks runtime semantics, runtime type errors, the sound static type pass
(return types + argument types), the shared static arity check, absence of false
positives, and -- via a Python oracle -- that a VisiLang program really computes
membership through the interpreter rather than a bypassed constant.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_expr(expr):
    return program.run(f"fn main():\n    return {expr}\n").value


def run_src(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime semantics: string prefix / suffix ----

def test_starts_with():
    assert run_expr('starts_with("hello", "he")') is True
    assert run_expr('starts_with("hello", "lo")') is False
    assert run_expr('starts_with("hello", "")') is True      # empty prefix
    assert run_expr('starts_with("", "x")') is False
    assert run_expr('starts_with("ab", "abc")') is False     # prefix longer


def test_ends_with():
    assert run_expr('ends_with("hello", "lo")') is True
    assert run_expr('ends_with("hello", "he")') is False
    assert run_expr('ends_with("hello", "")') is True        # empty suffix
    assert run_expr('ends_with("ab", "zab")') is False       # suffix longer


# ---- runtime semantics: list membership ----

def test_includes_primitives():
    assert run_expr('includes([1, 2, 3], 2)') is True
    assert run_expr('includes([1, 2, 3], 9)') is False
    assert run_expr('includes(["a", "b"], "b")') is True
    assert run_expr('includes(["a", "b"], "c")') is False
    assert run_expr('includes([], 1)') is False              # empty list


def test_includes_bool_distinct_from_int():
    # VisiLang keeps bool and int distinct; Python's True == 1 must NOT leak in.
    assert run_expr('includes([1, 2, 3], true)') is False
    assert run_expr('includes([true, false], 1)') is False
    assert run_expr('includes([true, false], true)') is True


def test_includes_int_float_compare_as_numbers():
    assert run_expr('includes([1, 2, 3], 2.0)') is True
    assert run_expr('includes([1.0, 2.0], 2)') is True
    assert run_expr('includes([1.5, 2.5], 2)') is False


def test_includes_heterogeneous_list_does_not_crash():
    # a category mismatch is "not equal", never a type error mid-scan
    assert run_expr('includes([1, "a", true], "a")') is True
    assert run_expr('includes([1, "a", true], 7)') is False


# ---- runtime error cases (checked operations) ----

def test_starts_with_nonstring_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr('starts_with(5, "x")')
    assert exc.value.diagnostic.code == "PRG003"


def test_ends_with_nonstring_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr('ends_with("x", 5)')
    assert exc.value.diagnostic.code == "PRG003"


def test_includes_nonlist_first_arg_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_expr('includes("notalist", 1)')
    assert exc.value.diagnostic.code == "PRG003"


def test_wrong_arity_is_prg005():
    for expr in ('starts_with("a")', 'ends_with("a", "b", "c")', 'includes([1])'):
        with pytest.raises(ProgramError) as exc:
            run_expr(expr)
        assert exc.value.diagnostic.code == "PRG005"


# ---- static type pass: return types ----

def test_static_return_types_are_bool():
    # a bool-only operator rejects a non-bool operand, so the inferred BOOL
    # return of each helper is observable statically (no runtime needed).
    for expr in ('starts_with("a", "b")', 'ends_with("a", "b")', 'includes([1], 1)'):
        assert diag_codes(f"fn main():\n    return {expr} and true\n") == set()


# ---- static type pass: argument types (PRG015, known-wrong only) ----

def test_static_starts_with_bad_arg_is_prg015():
    assert "PRG015" in diag_codes('fn main():\n    let x = starts_with(5, "y")\n    return x\n')


def test_static_includes_string_first_arg_is_prg015():
    assert "PRG015" in diag_codes('fn main():\n    let x = includes("s", 1)\n    return x\n')


# ---- soundness: no false positives ----

def test_static_no_false_positive_on_valid_programs():
    assert diag_codes(
        """
        fn main():
            let names = ["alice", "bob"]
            let hit = includes(names, "bob")
            let pre = starts_with("alice", "al")
            let suf = ends_with("bob", "ob")
            return hit
        """
    ) == set()


def test_static_includes_unknown_arg_not_flagged():
    # second arg is typed unknown, so searching for a value of any type, even one
    # the list could never contain, must not be a static error.
    assert diag_codes(
        """
        fn main():
            let xs = [1, 2, 3]
            return includes(xs, "x")
        """
    ) == set()


# ---- not bypassed: Python oracle over the interpreter ----

def _unique_ref(values):
    """Reference dedup using VisiLang value-equality: bool != int, 1 == 1.0."""
    out = []
    for v in values:
        seen = False
        for u in out:
            same_cat = (
                (isinstance(u, bool) and isinstance(v, bool))
                or (isinstance(u, str) and isinstance(v, str))
                or (not isinstance(u, bool) and not isinstance(v, bool)
                    and isinstance(u, (int, float)) and isinstance(v, (int, float)))
            )
            if same_cat and u == v:
                seen = True
                break
        if not seen:
            out.append(v)
    return out


def test_includes_drives_real_dedup_matching_oracle():
    # A VisiLang `unique` built on `includes`: an element is appended only when
    # it is not already in the accumulator. The input mixes ints, floats, a
    # duplicate, and the bool/int trap (true vs 1, 1.0 vs 1) so a bypass or a
    # Python-`in` shortcut would diverge from the oracle.
    src = """
    fn unique(xs):
        let out = []
        for x in xs:
            if includes(out, x) == false:
                push(out, x)
        return out

    fn main():
        return unique([1, 2, 2, 1.0, true, 1, false, true, 3])
    """
    got = run_src(src)
    expected = _unique_ref([1, 2, 2, 1.0, True, 1, False, True, 3])
    # oracle: 1, 2, true, false, 3  (1.0 and the second 1 fold into the first 1;
    # true/false stay distinct from the ints)
    assert expected == [1, 2, True, False, 3]
    assert got == expected


def test_starts_with_drives_real_prefix_filter_matching_oracle():
    # Filter words by a prefix using starts_with; compare to str.startswith.
    src = """
    fn with_prefix(words, p):
        let out = []
        for w in words:
            if starts_with(w, p):
                push(out, w)
        return out

    fn main():
        return with_prefix(["apple", "apricot", "banana", "avocado"], "ap")
    """
    got = run_src(src)
    words = ["apple", "apricot", "banana", "avocado"]
    expected = [w for w in words if w.startswith("ap")]
    assert expected == ["apple", "apricot"]
    assert got == expected
