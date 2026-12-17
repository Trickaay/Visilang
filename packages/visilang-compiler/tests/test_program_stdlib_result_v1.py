"""L4.9: bundled standard library -- the `result` module (the Result type).

A seventh bundled module and Option's sibling: `export type Result = Ok | Err`,
where the failure case carries a reason (its payload) so it can explain itself.
Same tagged-value (L3.5) + exhaustive-match (L3.11) machinery; the exported type
(L3.12) makes a caller's match exhaustive too.

Checks: constructors/predicates, unwrap_or / unwrap_err_or, result_map (maps the
success, passes the error), map_err (maps the error, passes the success),
and_then (monadic bind carrying the first Err's reason through); a not-bypassed
fallible pipeline vs a Python oracle; clean module and cross-module builds; and
proof that a non-exhaustive match on the imported type is PRG015.
"""
from relativity_kernel_dsl import program, program_modules

IMPORTS = ("from result import ok, err, is_ok, is_err, unwrap_or, unwrap_err_or, "
           "result_map, map_err, and_then\n")


def run(body, extra=""):
    # `body` is already indented four spaces; `extra` holds top-level helper fns.
    return program.run(IMPORTS + extra + "fn main():\n" + body).value


DBL = "fn dbl(x):\n    return x * 2\n"
WRAP = 'fn wrap(e):\n    return "error: " + e\n'
# safe_div returns a Result: Err(reason) on divide-by-zero, else Ok(100 / x).
SAFE_DIV = 'fn safe_div(x):\n    if x == 0:\n        return err("divide by zero")\n    return ok(100 / x)\n'


# ---- constructors / predicates ----

def test_predicates():
    assert run('    return [is_ok(ok(1)), is_err(ok(1)), is_ok(err("e")), is_err(err("e"))]') \
        == [True, False, False, True]


# ---- unwrap_or / unwrap_err_or ----

def test_unwrap_or_and_unwrap_err_or():
    assert run('    return unwrap_or(ok(5), 0)') == 5
    assert run('    return unwrap_or(err("bad"), 0)') == 0
    assert run('    return unwrap_err_or(ok(5), "none")') == "none"
    assert run('    return unwrap_err_or(err("bad"), "none")') == "bad"


# ---- result_map: transforms Ok, passes Err ----

def test_result_map():
    assert run('    return unwrap_or(result_map(ok(10), dbl), 0)', extra=DBL) == 20
    # an error flows through result_map untouched -- the reason is preserved
    assert run('    return unwrap_err_or(result_map(err("boom"), dbl), "?")', extra=DBL) == "boom"


# ---- map_err: transforms Err, passes Ok ----

def test_map_err():
    assert run('    return unwrap_err_or(map_err(err("io"), wrap), "?")', extra=WRAP) == "error: io"
    assert run('    return unwrap_or(map_err(ok(7), wrap), 0)', extra=WRAP) == 7


# ---- and_then: bind, carrying the first Err's reason through ----

def test_and_then_chains_and_short_circuits():
    # ok(4) -> safe_div -> ok(25.0)
    assert run('    return unwrap_or(and_then(ok(4), safe_div), 0 - 1)', extra=SAFE_DIV) == 25.0
    # ok(0) -> safe_div -> err("divide by zero"); the reason survives
    assert run('    return unwrap_err_or(and_then(ok(0), safe_div), "?")', extra=SAFE_DIV) == "divide by zero"
    # an existing Err short-circuits without calling safe_div, keeping its reason
    assert run('    return unwrap_err_or(and_then(err("earlier"), safe_div), "?")', extra=SAFE_DIV) == "earlier"


# ---- not bypassed: a fallible pipeline in VisiLang ----

def test_result_pipeline_is_not_bypassed():
    # For each input: safe_div (Err on 0), then double the success, then require
    # it be > 5 (Err("too small") otherwise). Collect "ok <v>" or the error text.
    src = IMPORTS + (
        'fn safe_div(x):\n'
        '    if x == 0:\n'
        '        return err("divide by zero")\n'
        '    return ok(60 / x)\n'
        'fn dbl(v):\n'
        '    return v * 2.0\n'
        'fn require_big(v):\n'
        '    if v > 5.0:\n'
        '        return ok(v)\n'
        '    return err("too small")\n'
        'fn describe(x):\n'
        '    let r = and_then(result_map(and_then(ok(x), safe_div), dbl), require_big)\n'
        '    if is_ok(r):\n'
        '        return "ok " + str(unwrap_or(r, 0.0))\n'
        '    return unwrap_err_or(r, "?")\n'
        'fn main():\n'
        '    let out = []\n'
        '    for x in [0, 1, 20, 60]:\n'
        '        push(out, describe(x))\n'
        '    return out\n'
    )
    got = program.run(src).value

    def oracle(x):
        if x == 0:
            return "divide by zero"
        v = (60 / x) * 2.0
        return "ok " + _vlstr(v) if v > 5.0 else "too small"
    assert got == [oracle(x) for x in [0, 1, 20, 60]]


def _vlstr(v):
    # VisiLang str() on a float keeps the ".0" (str(3.0) == "3.0"), matching
    # Python's repr for the finite values produced here (120.0, 6.0).
    return repr(v)


# ---- static soundness / cross-module type ----

def test_result_module_builds_clean():
    entry, registry = program_modules.link_all(IMPORTS + "fn main():\n    return unwrap_or(ok(1), 0)\n")
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])


def test_imported_result_type_matches_exhaustively():
    src = (
        "from result import Result, ok, err\n"
        "fn describe(r):\n"
        "    match r:\n"
        "        Ok(v):\n"
        "            return v\n"
        "        Err(e):\n"
        "            return 0 - 1\n"
        "fn main():\n"
        "    return [describe(ok(7)), describe(err(\"x\"))]\n"
    )
    entry, registry = program_modules.link_all(src)
    for name, mod in registry.items():
        assert not program.check_program(mod.program, mod.imported_types)
    assert program.run(src).value == [7, -1]


def test_non_exhaustive_match_on_imported_result_is_rejected():
    src = (
        "from result import Result, ok\n"
        "fn f(r):\n"
        "    match r:\n"
        "        Ok(v):\n"
        "            return v\n"
        "fn main():\n"
        "    return f(ok(1))\n"
    )
    entry, registry = program_modules.link_all(src)
    codes = set()
    for name, mod in registry.items():
        codes.update(d.code for d in program.check_program(mod.program, mod.imported_types))
    assert "PRG015" in codes
