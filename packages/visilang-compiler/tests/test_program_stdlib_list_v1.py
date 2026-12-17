"""L4.1: bundled standard library -- list higher-order functions.

The standard library is written in VisiLang (see program_stdlib.STDLIB) and offered
to the module linker as a fallback, so `from std import map, filter, reduce` works
with no configuration. `map`/`filter`/`reduce` each take a function *value* and
apply it per element -- the payoff of first-class functions + module exports.

Checks: each function's runtime behaviour (with a Python oracle), composition,
delivery (no modules= needed; user modules coexist and a user `std` shadows the
bundle), and that both the whole-program build and the bundled module itself
type-check clean.
"""
from textwrap import dedent

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_stdlib import STDLIB


def run_value(src, **kw):
    return program.run(dedent(src), **kw).value


# ---- each function ----

def test_map_applies_to_every_element():
    src = """
    from std import map
    fn dbl(x):
        return x * 2
    fn main():
        return map([1, 2, 3, 4], dbl)
    """
    assert run_value(src) == [2, 4, 6, 8]


def test_filter_keeps_matching_elements():
    src = """
    from std import filter
    fn is_even(x):
        return x % 2 == 0
    fn main():
        return filter([1, 2, 3, 4, 5, 6], is_even)
    """
    assert run_value(src) == [2, 4, 6]


def test_reduce_left_folds():
    src = """
    from std import reduce
    fn add(a, b):
        return a + b
    fn main():
        return reduce([1, 2, 3, 4, 5], add, 0)
    """
    assert run_value(src) == 15


def test_map_on_empty_list_is_empty():
    src = """
    from std import map
    fn dbl(x):
        return x * 2
    fn main():
        return map([], dbl)
    """
    assert run_value(src) == []


def test_reduce_init_is_the_seed():
    src = """
    from std import reduce
    fn add(a, b):
        return a + b
    fn main():
        return reduce([], add, 42)
    """
    assert run_value(src) == 42


# ---- composition ----

def test_map_filter_reduce_compose():
    # double every number, keep those > 4, sum them
    src = """
    from std import map, filter, reduce
    fn dbl(x):
        return x * 2
    fn big(x):
        return x > 4
    fn add(a, b):
        return a + b
    fn main():
        return reduce(filter(map([1, 2, 3, 4], dbl), big), add, 0)
    """
    assert run_value(src) == 6 + 8


# ---- delivery ----

def test_stdlib_resolves_without_configuration():
    # no modules= / module_root= passed, yet `from std import ...` resolves
    src = """
    from std import map
    fn neg(x):
        return 0 - x
    fn main():
        return map([1, 2, 3], neg)
    """
    assert run_value(src) == [-1, -2, -3]


def test_user_module_coexists_with_stdlib():
    src = """
    from std import map
    from myutil import triple
    fn main():
        return map([1, 2, 3], triple)
    """
    assert run_value(src, modules={"myutil": "export fn triple(x):\n    return x * 3\n"}) == [3, 6, 9]


def test_user_std_module_shadows_the_bundle():
    shadow = "export fn map(xs, f):\n    return \"shadowed\"\n"
    src = "from std import map\nfn main():\n    return map([1], map)\n"
    assert run_value(src, modules={"std": shadow}) == "shadowed"


# ---- the bundled module type-checks clean ----

def test_std_module_and_program_build_clean():
    src = dedent("""
        from std import map, filter, reduce
        fn dbl(x):
            return x * 2
        fn big(x):
            return x > 4
        fn add(a, b):
            return a + b
        fn main():
            return reduce(filter(map([1, 2, 3, 4], dbl), big), add, 0)
    """)
    _entry, registry = program_modules.link_all(src)
    assert "std" in registry
    for _name, mod in registry.items():
        assert [d.code for d in program.check_program(mod.program, mod.imported_types)] == []


# ---- not bypassed: Python oracle over all three ----

def test_stdlib_pipeline_matches_oracle():
    src = """
    from std import map, filter, reduce
    fn sq(x):
        return x * x
    fn odd(x):
        return x % 2 == 1
    fn add(a, b):
        return a + b
    fn main():
        return reduce(filter(map(range(8), sq), odd), add, 0)
    """
    got = program.run(dedent(src)).value

    squared = [x * x for x in range(8)]
    odds = [x for x in squared if x % 2 == 1]
    expected = 0
    for x in odds:
        expected = expected + x
    assert expected == 1 + 9 + 25 + 49
    assert got == expected
