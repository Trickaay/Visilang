"""L3.10: m[k] map-index sugar.

Indexing a map with `m[k]` is sugar for a *strict* `map_get(m, k)` -- a missing
key is PRG018, a non-int/str key is PRG003. This is a pure semantic extension of
the existing index syntax (the grammar has parsed `m[k]` as A.Index since L1.2);
there is no lexer/parser/AST change. List/string indexing is unchanged (int
index, bounds-checked PRG011).

The static pass is extended to stay sound now that maps are indexable: the
acceptable index type depends on the base (int for list/str, int-or-str for a
map, their union for an unknown base), so a string index on an unknown base -- a
possible map lookup -- is never falsely flagged.

Checks runtime semantics for both key types, equivalence to map_get, runtime
errors, unchanged list/string indexing, the static pass (including the unknown-
base soundness cases) and -- via a Python oracle -- real lookups through the
interpreter.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


# a builder for a 2-entry map with both a string key and an int key
_BUILD = """
fn mk():
    let m = map_new()
    map_set(m, "a", 1)
    map_set(m, 7, "seven")
    return m
"""


def _run(body):
    return program.run(_BUILD + "\n" + dedent(body)).value


def _codes(body):
    return {d.code for d in program.check(_BUILD + "\n" + dedent(body))}


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# ---- runtime: map indexing ----

def test_index_string_key():
    assert _run("fn main():\n    return mk()[\"a\"]\n") == 1


def test_index_int_key():
    assert _run("fn main():\n    return mk()[7]\n") == "seven"


def test_index_matches_strict_map_get():
    # m[k] is exactly map_get(m, k) (the strict, no-default form)
    assert _run(
        """
        fn main():
            let m = mk()
            return [m["a"] == map_get(m, "a"), m[7] == map_get(m, 7)]
        """
    ) == [True, True]


def test_index_key_computed_at_runtime():
    assert _run(
        """
        fn main():
            let m = mk()
            let k = "a"
            return m[k]
        """
    ) == 1


def test_index_nested_value_then_index_again():
    assert run_value(
        """
        fn main():
            let m = map_new()
            map_set(m, "xs", [10, 20, 30])
            return m["xs"][1]
        """
    ) == 20


# ---- runtime: errors ----

def test_missing_key_is_prg018():
    with pytest.raises(ProgramError) as exc:
        _run("fn main():\n    return mk()[\"z\"]\n")
    assert exc.value.diagnostic.code == "PRG018"


def test_non_key_index_is_prg003():
    with pytest.raises(ProgramError) as exc:
        _run("fn main():\n    return mk()[1.5]\n")
    assert exc.value.diagnostic.code == "PRG003"


# ---- runtime: list / string indexing unchanged ----

def test_list_and_string_indexing_unchanged():
    assert run_value("fn main():\n    return [10, 20, 30][1]\n") == 20
    assert run_value('fn main():\n    return "abc"[0]\n') == "a"


def test_list_out_of_range_still_prg011():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    return [1, 2][5]\n")
    assert exc.value.diagnostic.code == "PRG011"


def test_list_string_key_still_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    return [1, 2]["x"]\n')
    assert exc.value.diagnostic.code == "PRG003"


# ---- static pass: no false positive on valid map indexing ----

def test_static_map_string_index_ok():
    assert _codes("fn main():\n    let m = mk()\n    return m[\"a\"]\n") == set()


def test_static_map_int_index_ok():
    assert _codes("fn main():\n    let m = mk()\n    return m[7]\n") == set()


# ---- static pass: known-wrong cases still flagged ----

def test_static_list_string_index_is_prg015():
    assert "PRG015" in diag_codes('fn main():\n    let xs = [1, 2, 3]\n    return xs["k"]\n')


def test_static_map_float_key_is_prg015():
    assert "PRG015" in _codes("fn main():\n    let m = mk()\n    return m[1.5]\n")


def test_static_nonindexable_base_is_prg015():
    assert "PRG015" in diag_codes("fn main():\n    let n = 5\n    return n[0]\n")


# ---- static pass: unknown-base soundness ----

def test_static_unknown_base_string_index_not_flagged():
    # x's type is unknown (a param), so x["k"] might be a valid map lookup and
    # must not be flagged -- this is the soundness case maps introduced.
    assert diag_codes('fn f(x):\n    return x["k"]\nfn main():\n    return 0\n') == set()


def test_static_unknown_base_float_index_is_flagged():
    # a float index is invalid for every indexable base, so it is flagged even
    # when the base type is unknown.
    assert "PRG015" in diag_codes("fn f(x):\n    return x[1.5]\nfn main():\n    return 0\n")


# ---- not bypassed: Python oracle ----

def test_lookups_match_oracle():
    # Build a word->count map, then look up a sequence of keys via m[k]. A
    # bypass or constant would diverge from the Python dict oracle.
    src = """
    fn counts():
        let m = map_new()
        map_set(m, "red", 2)
        map_set(m, "green", 5)
        map_set(m, "blue", 3)
        return m

    fn lookup(m, queries):
        let out = []
        for q in queries:
            push(out, m[q])
        return out

    fn main():
        return lookup(counts(), ["blue", "red", "green", "blue"])
    """
    got = program.run(dedent(src)).value
    table = {"red": 2, "green": 5, "blue": 3}
    expected = [table[q] for q in ["blue", "red", "green", "blue"]]
    assert got == expected == [3, 2, 5, 3]
