"""L4.6: bundled standard library -- `dict` map (dictionary) helpers.

A fifth bundled module, written in VisiLang on the map builtins (map_new,
map_set, map_get, map_has, map_keys, map_items); the interpreter gains nothing.
Records are immutable with static field access, so the reusable table helpers
live on maps.

- from_pairs(pairs): build a map from a list of {key, value} records (the inverse
  of map_items).
- merge(a, b): a's entries overlaid by b's (b wins on conflict).
- invert(m): swap keys and values (values must be valid keys -- int or str).
- count_values(xs): map element -> occurrence count.
- group_by(xs, key): map key(x) -> list of elements, in input order.

Maps compare through their underlying ordered dict (VLMap.data); insertion order
is preserved, so the expected dicts below are order-independent for equality but
the helpers' ordering is deterministic.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError

IMPORTS = "from dict import from_pairs, merge, invert, count_values, group_by\n"


def _body(body):
    # Dedent, then indent every non-empty line by four spaces so the statements
    # sit inside `fn main():` regardless of how the literal was indented.
    lines = dedent(body).strip("\n").split("\n")
    return "\n".join(("    " + ln) if ln.strip() else ln for ln in lines) + "\n"


def run_map(body, extra=""):
    # The program returns a map; compare via its underlying dict.
    return program.run(IMPORTS + extra + "fn main():\n" + _body(body)).value.data


def run_err(body, extra=""):
    with pytest.raises(ProgramError) as exc:
        program.run(IMPORTS + extra + "fn main():\n" + _body(body))
    return exc.value.diagnostic.code


# ---- count_values ----

def test_count_values_strings():
    assert run_map('    return count_values(["a", "b", "a", "c", "a", "b"])') == {"a": 3, "b": 2, "c": 1}


def test_count_values_numbers_and_empty():
    assert run_map("    return count_values([1, 1, 2, 3, 3, 3])") == {1: 2, 2: 1, 3: 3}
    assert run_map("    return count_values([])") == {}


def test_count_values_rejects_non_key_elements():
    assert run_err("    return count_values([true, false])") == "PRG003"


# ---- from_pairs (inverse of map_items) ----

def test_from_pairs_round_trips_map_items():
    assert run_map(
        """
        let m = map_new()
        map_set(m, "x", 1)
        map_set(m, "y", 2)
        return from_pairs(map_items(m))
        """
    ) == {"x": 1, "y": 2}


def test_from_pairs_empty():
    assert run_map("    return from_pairs([])") == {}


# ---- merge ----

def test_merge_b_wins_on_conflict():
    assert run_map(
        """
        let a = map_new()
        map_set(a, "x", 1)
        map_set(a, "y", 2)
        let b = map_new()
        map_set(b, "y", 99)
        map_set(b, "z", 3)
        return merge(a, b)
        """
    ) == {"x": 1, "y": 99, "z": 3}


def test_merge_with_empty():
    assert run_map(
        """
        let a = map_new()
        map_set(a, "x", 1)
        return merge(a, map_new())
        """
    ) == {"x": 1}


# ---- invert ----

def test_invert_swaps_keys_and_values():
    assert run_map(
        """
        let m = map_new()
        map_set(m, "a", 1)
        map_set(m, "b", 2)
        return invert(m)
        """
    ) == {1: "a", 2: "b"}


def test_invert_rejects_non_key_values():
    # A value that cannot be a key (bool) surfaces as PRG003 from map_set.
    assert run_err(
        """
        let m = map_new()
        map_set(m, "a", true)
        return invert(m)
        """
    ) == "PRG003"


# ---- group_by ----

def test_group_by_parity():
    got = run_map("    return group_by([1, 2, 3, 4, 5, 6], parity)",
                  extra="fn parity(n):\n    return n % 2\n")
    assert got == {1: [1, 3, 5], 0: [2, 4, 6]}


def test_group_by_first_letter_preserves_order():
    got = run_map('    return group_by(["ant", "bee", "cat", "box", "arc"], first)',
                  extra="fn first(s):\n    return substr(s, 0, 1)\n")
    assert got == {"a": ["ant", "arc"], "b": ["bee", "box"], "c": ["cat"]}


def test_group_by_empty():
    got = run_map("    return group_by([], parity)",
                  extra="fn parity(n):\n    return n % 2\n")
    assert got == {}


# ---- not bypassed: a grouping+counting pipeline in VisiLang vs oracle ----

def test_group_then_count_is_not_bypassed():
    # Group words by length, then report how many words each length has, all in
    # VisiLang, and compare to a Python oracle.
    src = IMPORTS + dedent(
        """
        fn wlen(s):
            return len(s)

        fn main():
            let words = ["a", "bb", "cc", "ddd", "ee", "f"]
            let groups = group_by(words, wlen)
            let out = map_new()
            for k in map_keys(groups):
                map_set(out, k, len(map_get(groups, k)))
            return out
        """
    )
    got = program.run(src).value.data
    words = ["a", "bb", "cc", "ddd", "ee", "f"]
    expected = {}
    for w in words:
        expected[len(w)] = expected.get(len(w), 0) + 1
    assert got == expected


# ---- delivery and static soundness ----

def test_delivered_without_configuration():
    assert run_map('    return count_values(["x"])') == {"x": 1}


def test_dict_module_type_checks_clean():
    entry, registry = program_modules.link_all(
        IMPORTS + "fn main():\n    return merge(count_values([1, 1]), invert(count_values([2])))\n"
    )
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])
