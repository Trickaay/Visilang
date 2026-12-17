"""L4.10: the `calculator` demo app -- a Result pipeline end to end.

apps/calculator/calculator.vl tokenizes a space-separated arithmetic expression
and evaluates it with the usual precedence, with every fallible step returning a
Result so the first failure's reason propagates to the output:

    calc(input) = and_then(tokenize(input), evaluate)

Checks: main()'s output against a Python oracle; calc() exercised on an
independent set of inputs (not bypassed) covering every success and error path;
a clean static build of the entry plus the imported stdlib modules; and an
end-to-end run through `visilang run`.
"""
from pathlib import Path

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl import visilang_tool

APP = Path(__file__).resolve().parent.parent / "apps" / "calculator" / "calculator.vl"
SOURCE = APP.read_text(encoding="utf-8")

DIGITS = "0123456789"


# ---- Python oracle: the same language the app's error strings are written in ----

def _parse_int(p):
    neg = p[:1] == "-"
    body = p[1:] if neg else p
    if body == "" or any(c not in DIGITS for c in body):
        return ("err", "bad number: " + p)
    v = int(body)
    return ("num", -v if neg else v)


def _pycalc(s):
    pieces = [p for p in s.strip().split(" ") if p]
    toks = []
    for p in pieces:
        if p in ("+", "-", "*", "/"):
            toks.append(("op", p))
        else:
            r = _parse_int(p)
            if r[0] == "err":
                return r
            toks.append(r)
    if not toks:
        return ("err", "empty expression")
    if len(toks) % 2 == 0:
        return ("err", "expected num op num ... (an odd token count)")
    for i, t in enumerate(toks):
        if i % 2 == 0 and t[0] != "num":
            return ("err", "expected a number at position " + str(i))
        if i % 2 == 1 and t[0] != "op":
            return ("err", "expected an operator at position " + str(i))
    nums = [t[1] for i, t in enumerate(toks) if i % 2 == 0]
    ops = [t[1] for i, t in enumerate(toks) if i % 2 == 1]
    # pass 1: * and /
    out_nums, out_ops, acc = [], [], nums[0]
    for j, o in enumerate(ops):
        rhs = nums[j + 1]
        if o == "*":
            acc = acc * rhs
        elif o == "/":
            if rhs == 0:
                return ("err", "divide by zero")
            acc = acc / rhs
        else:
            out_nums.append(acc)
            out_ops.append(o)
            acc = rhs
    out_nums.append(acc)
    # pass 2: + and -
    acc = out_nums[0]
    for j, o in enumerate(out_ops):
        acc = acc + out_nums[j + 1] if o == "+" else acc - out_nums[j + 1]
    return ("ok", acc)


def _vlstr(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _render(s):
    kind, val = _pycalc(s)
    return "%s = %s" % (s, _vlstr(val)) if kind == "ok" else "%s -> error: %s" % (s, val)


SAMPLE = ["3 + 4 * 2", "10 - 2 - 3", "100 / 5 / 2", "2 * 2 * 2 + 1",
          "-6 + 10", "7 / 0", "3 + ", "3 x 4", ""]


def test_main_output_matches_oracle():
    assert program.run(SOURCE).value == [_render(s) for s in SAMPLE]


def test_calc_on_independent_inputs_is_not_bypassed():
    # A different input set, covering each path: precedence, chained + and -,
    # float division, a negative literal, a zero product, divide-by-zero, a
    # number expected, an operator expected, a bad token.
    fresh = ["8 * 3 - 4", "2 + 2 + 2 + 2", "9 / 3 + 1", "5 - 10", "1 * 0",
             "40 / 0", "+ 3 4", "3 4 +", "3 ! 5", "-12 / 4"]
    vl_list = "[" + ", ".join('"%s"' % s for s in fresh) + "]"
    src = SOURCE + (
        "\nfn probe():\n"
        "    let out = []\n"
        f"    for s in {vl_list}:\n"
        "        push(out, show(s))\n"
        "    return out\n"
    )
    got = program.run(src, entry="probe").value
    assert got == [_render(s) for s in fresh]


def test_build_is_clean():
    entry, registry = program_modules.link_all(SOURCE)
    assert {"__main__", "result", "text"} <= set(registry)
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])


def test_cli_run_prints_results(capsys):
    code = visilang_tool.main(["run", str(APP)])
    out = capsys.readouterr().out
    assert code == 0
    # Every row is non-blank (the empty-expression case prints
    # " -> error: empty expression"); drop only a trailing blank line.
    printed = out.splitlines()
    while printed and printed[-1] == "":
        printed.pop()
    assert printed == [_render(s) for s in SAMPLE]
