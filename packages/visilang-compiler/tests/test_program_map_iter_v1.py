"""L3.9: map value-iteration helpers map_values / map_items.

``map_values(m)`` → list of the map's values in insertion order (mirrors the
existing ``map_keys``). ``map_items(m)`` → list of ``{key, value}`` *records*,
one per entry, in insertion order -- records (not positional pairs) because the
language has no tuple type and ``.key``/``.value`` reads clearly. Both are pure
value + builtin additions (no grammar change).

Checks runtime semantics and insertion order, empty maps, runtime type errors,
the static pass (both → list, non-map arg flagged, no false positive) and -- via
a Python oracle -- that summing values / rebuilding items runs through the
interpreter rather than a bypassed constant.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def diag_codes(src):
    return {d.code for d in program.check(dedent(src))}


# a shared builder: a 3-entry map with a deliberate non-sorted insertion order
_BUILD = """
fn mk():
    let m = map_new()
    map_set(m, "b", 2)
    map_set(m, "a", 1)
    map_set(m, "c", 3)
    return m
"""


def _run(body):
    # dedent the body on its own: _BUILD sits at column 0, so dedenting the
    # concatenation would strip nothing from an indented triple-quoted body.
    return program.run(_BUILD + "\n" + dedent(body)).value


def _codes(body):
    return {d.code for d in program.check(_BUILD + "\n" + dedent(body))}


# ---- runtime semantics ----

def test_map_values_insertion_order():
    assert _run("fn main():\n    return map_values(mk())\n") == [2, 1, 3]


def test_map_items_are_key_value_records_in_order():
    assert _run(
        """
        fn main():
            let out = []
            for it in map_items(mk()):
                push(out, it.key)
            return out
        """
    ) == ["b", "a", "c"]
    assert _run(
        """
        fn main():
            let out = []
            for it in map_items(mk()):
                push(out, it.value)
            return out
        """
    ) == [2, 1, 3]


def test_map_items_renders_as_records():
    assert _run("fn main():\n    return str(map_items(mk()))\n") == \
        "[{key: b, value: 2}, {key: a, value: 1}, {key: c, value: 3}]"


def test_empty_map():
    assert run_value("fn main():\n    return map_values(map_new())\n") == []
    assert run_value("fn main():\n    return map_items(map_new())\n") == []


def test_values_track_mutation():
    # map_values reflects the live map, not a stale snapshot
    assert _run(
        """
        fn main():
            let m = mk()
            map_set(m, "d", 4)
            map_del(m, "a")
            return map_values(m)
        """
    ) == [2, 3, 4]


# ---- runtime error cases ----

def test_map_values_nonmap_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    return map_values(5)\n")
    assert exc.value.diagnostic.code == "PRG003"


def test_map_items_nonmap_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    return map_items("x")\n')
    assert exc.value.diagnostic.code == "PRG003"


def test_wrong_arity_is_prg005():
    for expr in ("map_values()", "map_items(map_new(), 1)"):
        with pytest.raises(ProgramError) as exc:
            run_value(f"fn main():\n    return {expr}\n")
        assert exc.value.diagnostic.code == "PRG005"


# ---- static type pass ----

def test_static_results_are_lists_no_false_positive():
    assert _codes(
        """
        fn main():
            let vs = map_values(mk())
            let its = map_items(mk())
            return len(vs) + len(its)
        """
    ) == set()


def test_static_nonmap_arg_is_prg015():
    assert "PRG015" in diag_codes('fn main():\n    return map_values("x")\n')
    assert "PRG015" in diag_codes("fn main():\n    return map_items(5)\n")


# ---- not bypassed: Python oracle ----

def test_sum_of_values_matches_oracle():
    # Sum every value via map_values; a hard-coded answer would diverge from the
    # oracle computed over the same inserted entries.
    got = _run(
        """
        fn total(m):
            let s = 0
            for v in map_values(m):
                s = s + v
            return s

        fn main():
            return total(mk())
        """
    )
    entries = {"b": 2, "a": 1, "c": 3}       # same keys/values mk() inserts
    assert got == sum(entries.values()) == 6


def test_items_rebuild_matches_oracle():
    # Rebuild "key=value" strings from map_items, preserving insertion order.
    got = _run(
        """
        fn pairs(m):
            let out = []
            for it in map_items(m):
                push(out, it.key + "=" + str(it.value))
            return out

        fn main():
            return pairs(mk())
        """
    )
    inserted = [("b", 2), ("a", 1), ("c", 3)]   # mk()'s insertion order
    expected = [f"{k}={v}" for k, v in inserted]
    assert got == expected == ["b=2", "a=1", "c=3"]
