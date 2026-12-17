"""L4.8: bundled standard library -- the `option` module (the Option type).

A sixth bundled module and the stdlib's first use of the language's own type
system: `export type Option = Some | None` plus combinators built on tagged
values (L3.5) and exhaustive `match` (L3.11). Because the type is exported
(L3.12), a caller that imports it matches exhaustively too -- and a missing arm
is rejected at `build`.

Checks: the constructors/predicates, unwrap_or, option_map, and_then (monadic
bind with short-circuit), keep_if; a not-bypassed chaining pipeline; a clean
build of the module; cross-module exhaustive matching; and proof that a
non-exhaustive match on the imported type is PRG015.
"""
from relativity_kernel_dsl import program, program_modules

IMPORTS = ("from option import some, none, is_some, is_none, "
           "unwrap_or, option_map, and_then, keep_if\n")


def run(body, extra=""):
    # `body` is already indented four spaces; `extra` holds top-level helper fns.
    return program.run(IMPORTS + extra + "fn main():\n" + body).value


DBL = "fn dbl(x):\n    return x * 2\n"
EVEN = "fn even(x):\n    return x % 2 == 0\n"
# recip returns an Option: None on divide-by-zero, else Some(100 / x).
RECIP = "fn recip(x):\n    if x == 0:\n        return none()\n    return some(100 / x)\n"


# ---- constructors / predicates ----

def test_predicates():
    assert run("    return [is_some(some(1)), is_none(some(1)), is_some(none()), is_none(none())]") \
        == [True, False, False, True]


# ---- unwrap_or ----

def test_unwrap_or():
    assert run("    return unwrap_or(some(5), 0)") == 5
    assert run("    return unwrap_or(none(), 42)") == 42


# ---- option_map ----

def test_option_map_some_and_none():
    assert run("    return unwrap_or(option_map(some(10), dbl), 0 - 1)", extra=DBL) == 20
    assert run("    return is_none(option_map(none(), dbl))", extra=DBL) is True


# ---- and_then (monadic bind) ----

def test_and_then_chains_and_short_circuits():
    # some(4) -> recip -> some(25.0)
    assert run("    return unwrap_or(and_then(some(4), recip), 0 - 1)", extra=RECIP) == 25.0
    # some(0) -> recip -> none()  (the function itself returns None)
    assert run("    return is_none(and_then(some(0), recip))", extra=RECIP) is True
    # none() short-circuits without calling recip
    assert run("    return is_none(and_then(none(), recip))", extra=RECIP) is True


# ---- keep_if ----

def test_keep_if():
    assert run("    return is_some(keep_if(some(6), even))", extra=EVEN) is True   # passes
    assert run("    return is_none(keep_if(some(5), even))", extra=EVEN) is True   # fails pred
    assert run("    return is_none(keep_if(none(), even))", extra=EVEN) is True    # already None


# ---- not bypassed: a safe lookup-and-transform chain in VisiLang ----

def test_option_pipeline_is_not_bypassed():
    # safe_div builds an Option; a chain of and_then/option_map/keep_if computes
    # a value only when every step succeeds, and the result matches the oracle.
    src = IMPORTS + (
        "fn safe_div(x):\n"
        "    if x == 0:\n"
        "        return none()\n"
        "    return some(60 / x)\n"
        "fn add_one(v):\n"
        "    return v + 1.0\n"
        "fn big(v):\n"
        "    return v > 5.0\n"
        "fn eval(x):\n"
        "    return unwrap_or(keep_if(option_map(and_then(some(x), safe_div), add_one), big), 0 - 1.0)\n"
        "fn main():\n"
        "    let out = []\n"
        "    for x in [0, 1, 6, 10, 60]:\n"
        "        push(out, eval(x))\n"
        "    return out\n"
    )
    got = program.run(src).value

    def oracle(x):
        if x == 0:
            return -1.0           # safe_div -> None -> unwrap_or default
        v = 60 / x + 1.0          # and_then safe_div, option_map add_one
        return v if v > 5.0 else -1.0   # keep_if big, unwrap_or default
    assert got == [oracle(x) for x in [0, 1, 6, 10, 60]]


# ---- static soundness / cross-module type ----

def test_option_module_builds_clean():
    entry, registry = program_modules.link_all(IMPORTS + "fn main():\n    return unwrap_or(some(1), 0)\n")
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])


def test_imported_option_type_matches_exhaustively():
    src = (
        "from option import Option, some, none\n"
        "fn describe(o):\n"
        "    match o:\n"
        "        Some(v):\n"
        "            return v\n"
        "        None:\n"
        "            return 0 - 1\n"
        "fn main():\n"
        "    return describe(some(7))\n"
    )
    entry, registry = program_modules.link_all(src)
    for name, mod in registry.items():
        assert not program.check_program(mod.program, mod.imported_types)
    assert program.run(src).value == 7


def test_non_exhaustive_match_on_imported_option_is_rejected():
    # Missing the None arm (and no `_`) must be PRG015 at build.
    src = (
        "from option import Option, some\n"
        "fn f(o):\n"
        "    match o:\n"
        "        Some(v):\n"
        "            return v\n"
        "fn main():\n"
        "    return f(some(1))\n"
    )
    entry, registry = program_modules.link_all(src)
    codes = set()
    for name, mod in registry.items():
        codes.update(d.code for d in program.check_program(mod.program, mod.imported_types))
    assert "PRG015" in codes
