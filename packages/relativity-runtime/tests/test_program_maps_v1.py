"""L3.3: dynamic map/dict value type and its builtins.

A map is a mutable key->value table (keys: int | str) with its own runtime type,
distinct from a record (fixed-shape, immutable, identifier fields). Builtins:
map_new / map_set / map_get / map_has / map_del / map_keys, plus len(map).
Checks runtime semantics, the sound static type pass and the shared arity check.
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

def test_set_get_and_overwrite():
    assert run_value("""
        fn main():
            let m = map_new()
            map_set(m, "a", 1)
            map_set(m, "a", 9)
            return map_get(m, "a")
    """) == 9


def test_get_with_default_on_missing_key():
    assert run_value("""
        fn main():
            let m = map_new()
            return map_get(m, "missing", -1)
    """) == -1


def test_has_and_len():
    assert run_value("""
        fn main():
            let m = map_new()
            map_set(m, "x", 1)
            map_set(m, "y", 2)
            if map_has(m, "x") and not map_has(m, "z"):
                return len(m)
            return 0 - 1
    """) == 2


def test_del_reports_presence_and_shrinks():
    # map_del returns whether the key was present; a second delete is False.
    assert run_value("""
        fn main():
            let m = map_new()
            map_set(m, "k", 1)
            let first = map_del(m, "k")
            let second = map_del(m, "k")
            if first and not second and len(m) == 0:
                return 1
            return 0
    """) == 1


def test_int_keys_are_distinct_from_string_keys():
    assert run_value("""
        fn main():
            let m = map_new()
            map_set(m, 1, "int-one")
            map_set(m, "1", "str-one")
            if map_get(m, 1) == "int-one" and map_get(m, "1") == "str-one":
                return len(m)
            return 0 - 1
    """) == 2


def test_keys_preserve_insertion_order():
    assert run_value("""
        fn main():
            let m = map_new()
            map_set(m, "c", 1)
            map_set(m, "a", 1)
            map_set(m, "b", 1)
            return join(map_keys(m), ",")
    """) == "c,a,b"


def test_map_renders_distinctly_from_record():
    # map keys render as values (quoted strings); record fields render bare.
    assert run_stdout("""
        fn main():
            let m = map_new()
            map_set(m, "a", 1)
            print(str(m))
            print(str({a: 1}))
    """) == '{"a": 1}\n{a: 1}\n'


# ---- runtime error cases (checked operations) ----

def test_strict_get_on_missing_key_is_prg018():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    let m = map_new()\n    return map_get(m, "nope")\n')
    assert exc.value.diagnostic.code == "PRG018"


def test_bad_key_type_at_runtime_is_prg003():
    # key type is a list, not knowable statically here (built at run time)
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    let m = map_new()\n    map_set(m, [1], 2)\n    return 0\n')
    assert exc.value.diagnostic.code == "PRG003"


def test_non_map_first_arg_at_runtime_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    let x = [1]\n    return map_get(x, "k")\n')
    assert exc.value.diagnostic.code == "PRG003"


# ---- static checks (type pass + arity) ----

def test_check_flags_non_int_or_str_key_statically():
    assert "PRG015" in diag_codes('fn main():\n    let m = map_new()\n    map_set(m, 3.5, 1)\n    return 0\n')


def test_check_flags_non_map_first_arg_statically():
    assert "PRG015" in diag_codes('fn main():\n    return map_get("s", "k")\n')
    assert "PRG015" in diag_codes('fn main():\n    return map_keys(5)\n')


def test_check_infers_return_types_so_misuse_is_flagged():
    # map_new -> map, so a map in arithmetic is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    return map_new() + 1\n')
    # map_has -> bool, so map_has(...) + 1 is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    let m = map_new()\n    return map_has(m, "k") + 1\n')
    # map_keys -> list, so map_keys(m) + 1 is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    let m = map_new()\n    return map_keys(m) + 1\n')


def test_len_accepts_map_but_not_int():
    assert diag_codes('fn main():\n    let m = map_new()\n    return len(m)\n') == set()
    assert "PRG015" in diag_codes('fn main():\n    return len(5)\n')


def test_check_flags_wrong_arity():
    assert "PRG005" in diag_codes('fn main():\n    let m = map_new()\n    return map_has(m)\n')
    assert "PRG005" in diag_codes('fn main():\n    return map_new(1)\n')


def test_map_get_variadic_arity_is_accepted():
    # 2 and 3 args are both legal for map_get; neither is an arity error
    assert "PRG005" not in diag_codes('fn main():\n    let m = map_new()\n    return map_get(m, "k")\n')
    assert "PRG005" not in diag_codes('fn main():\n    let m = map_new()\n    return map_get(m, "k", 0)\n')


def test_valid_word_count_program_has_no_diagnostics():
    assert diag_codes("""
        fn main():
            let words = split("a b a c", " ")
            let counts = map_new()
            for w in words:
                map_set(counts, w, map_get(counts, w, 0) + 1)
            return map_get(counts, "a")
    """) == set()


# ---- not bypassed: VisiLang matches a Python oracle ----

def test_word_count_not_bypassed_matches_python_oracle():
    sentence = "a b a c b a"                       # no quotes/backslashes -> safe literal
    oracle = {}
    for w in sentence.split(" "):
        oracle[w] = oracle.get(w, 0) + 1
    expected_a = oracle["a"]                        # 3
    expected_keys = ",".join(oracle.keys())         # insertion order: "a,b,c"
    got = run_value("""
        fn main():
            let words = split("a b a c b a", " ")
            let counts = map_new()
            for w in words:
                map_set(counts, w, map_get(counts, w, 0) + 1)
            return map_get(counts, "a")
    """)
    keys = run_value("""
        fn main():
            let words = split("a b a c b a", " ")
            let counts = map_new()
            for w in words:
                map_set(counts, w, map_get(counts, w, 0) + 1)
            return join(map_keys(counts), ",")
    """)
    assert got == expected_a
    assert keys == expected_keys
