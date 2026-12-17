"""L4.4: bundled standard library -- more `std` list operations.

Extends the `std` module (which already has map/filter/reduce, L4.1) with
reverse, concat, slice, and the comparator-driven sort/sort_by. All written in
VisiLang and reached through the linker's stdlib fallback: `from std import sort`.

- reverse / concat are straightforward rebuilds.
- slice(xs, start, end) is end-exclusive and *clamps* to [0, len]; it does NOT do
  Python-style negative-index wraparound (a negative end simply yields empty).
- sort_by(xs, less) is a stable functional insertion sort driven by a comparator
  *function value*; sort(xs) is sort_by with a private ascending comparator.

Checks: each against a Python oracle (with slice's clamp-not-wraparound
semantics), sort stability, a comparator passed as a value, edge/empty inputs,
delivery without configuration, and a clean static build.
"""
import itertools
import json
import random
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules

IMPORTS = "from std import reverse, concat, slice, sort, sort_by\n"


def run_value(src, **kw):
    return program.run(dedent(src), **kw).value


def call(expr, extra=""):
    return run_value(IMPORTS + extra + f"fn main():\n    return {expr}\n")


# ---- reverse ----

def test_reverse_matches_oracle():
    random.seed(1)
    for _ in range(100):
        xs = [random.randint(0, 9) for _ in range(random.randint(0, 7))]
        assert call(f"reverse({xs})") == xs[::-1]


def test_reverse_empty():
    assert call("reverse([])") == []


# ---- concat ----

def test_concat_matches_oracle():
    random.seed(2)
    for _ in range(100):
        xs = [random.randint(0, 9) for _ in range(random.randint(0, 6))]
        ys = [random.randint(0, 9) for _ in range(random.randint(0, 6))]
        assert call(f"concat({xs}, {ys})") == xs + ys


def test_concat_with_empties():
    assert call("concat([], [1, 2])") == [1, 2]
    assert call("concat([1, 2], [])") == [1, 2]
    assert call("concat([], [])") == []


# ---- slice (end-exclusive, clamped, no negative wraparound) ----

def oracle_slice(xs, start, end):
    lo = max(start, 0)
    hi = min(end, len(xs))
    return [xs[i] for i in range(lo, hi)]      # range() is empty when hi <= lo


def test_slice_matches_clamping_oracle():
    random.seed(3)
    for _ in range(200):
        xs = [random.randint(0, 9) for _ in range(random.randint(0, 6))]
        s = random.randint(-2, 7)
        e = random.randint(-2, 9)
        assert call(f"slice({xs}, {s}, {e})") == oracle_slice(xs, s, e)


def test_slice_interior():
    assert call("slice([10, 20, 30, 40, 50], 1, 4)") == [20, 30, 40]


def test_slice_clamps_rather_than_wraps_or_errors():
    xs = "[1, 2, 3]"
    assert call(f"slice({xs}, 0 - 5, 2)") == [1, 2]      # start clamps to 0
    assert call(f"slice({xs}, 1, 99)") == [2, 3]          # end clamps to len
    assert call(f"slice({xs}, 0 - 5, 0 - 1)") == []       # negative end -> empty, no wraparound
    assert call(f"slice({xs}, 2, 1)") == []               # start >= end -> empty


# ---- sort (ascending default comparator) ----

def test_sort_ascending_numbers():
    random.seed(4)
    for _ in range(100):
        xs = [random.randint(0, 9) for _ in range(random.randint(0, 8))]
        assert call(f"sort({xs})") == sorted(xs)


def test_sort_strings_lexicographic():
    assert call('sort(["pear", "apple", "fig", "apple"])') == ["apple", "apple", "fig", "pear"]


def test_sort_empty_and_singleton():
    assert call("sort([])") == []
    assert call("sort([42])") == [42]


# ---- sort_by (comparator function value) ----

def test_sort_by_descending_comparator():
    got = call("sort_by([3, 1, 2, 1, 4], gt)", extra="fn gt(a, b):\n    return a > b\n")
    assert got == [4, 3, 2, 1, 1]


def test_sort_by_is_stable_on_equal_keys():
    # Sort [value, tag] pairs by the first field only; equal firsts keep input order.
    pairs = [[2, "a"], [1, "b"], [2, "c"], [1, "d"], [2, "e"]]
    got = call(f"sort_by({json.dumps(pairs)}, by_first)",
               extra="fn by_first(a, b):\n    return a[0] < b[0]\n")
    assert got == [[1, "b"], [1, "d"], [2, "a"], [2, "c"], [2, "e"]]


# ---- not bypassed: a VisiLang sort with a real comparator vs oracle ----

def test_sort_by_key_pipeline_is_not_bypassed():
    # Sort records by a computed key (absolute distance from a target) in VisiLang,
    # entirely through the std module, and compare to a Python oracle.
    src = IMPORTS + dedent(
        """
        fn dist(r):
            let d = r - 5
            if d < 0:
                return 0 - d
            return d

        fn closer(a, b):
            return dist(a) < dist(b)

        fn main():
            return sort_by([9, 1, 5, 7, 3, 6], closer)
        """
    )
    got = program.run(src).value
    data = [9, 1, 5, 7, 3, 6]
    assert got == sorted(data, key=lambda r: abs(r - 5))   # Python sort is stable too


# ---- delivery and static soundness ----

def test_delivered_without_configuration():
    assert call("reverse([1, 2, 3])") == [3, 2, 1]


def test_list2_module_type_checks_clean():
    entry, registry = program_modules.link_all(
        IMPORTS + "fn main():\n    return sort(concat([3, 1], [2]))\n"
    )
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])
