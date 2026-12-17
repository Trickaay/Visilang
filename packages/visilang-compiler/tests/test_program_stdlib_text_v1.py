"""L4.5: bundled standard library -- `text` string formatting.

A fourth bundled module (beside std, math, dra), written in VisiLang on top of the
string builtins (split, str, len, concatenation): the interpreter gains nothing.

- repeat(s, n): s repeated n times (n >= 0, PRG016 otherwise).
- pad_left / pad_right(s, width, fill): pad with a single fill character up to
  width; never truncates; a non-single-character fill is PRG016.
- format(template, values): fill `{}` placeholders left to right with str() of
  each value. Splitting on "{}" gives one more part than there are placeholders,
  so a value-count mismatch (either direction) is PRG016.

Checks: each against a Python oracle (with VisiLang's str() rendering), the
arity/domain rejections, edge cases (empty, no placeholders, placeholders at the
ends), a not-bypassed formatting pipeline, delivery without configuration, and a
clean static build.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError

IMPORTS = "from text import repeat, pad_left, pad_right, format\n"


def run_value(src, **kw):
    return program.run(dedent(src), **kw).value


def call(expr):
    return run_value(IMPORTS + f"fn main():\n    return {expr}\n")


def call_err(expr):
    with pytest.raises(ProgramError) as exc:
        call(expr)
    return exc.value.diagnostic.code


# ---- repeat ----

def test_repeat_matches_oracle():
    for s, n in [("ab", 3), ("x", 0), ("", 5), ("-", 10), ("hi ", 2)]:
        assert call(f'repeat("{s}", {n})') == s * n


def test_repeat_rejects_negative_count():
    assert call_err("repeat(\"a\", 0 - 1)") == "PRG016"


# ---- pad_left / pad_right ----

def test_pad_left_matches_oracle():
    assert call('pad_left("7", 3, "0")') == "007"
    assert call('pad_left("42", 5, "0")') == "00042"
    assert call('pad_left("x", 1, " ")') == "x"       # already at width


def test_pad_right_matches_oracle():
    assert call('pad_right("7", 3, "0")') == "700"
    assert call('pad_right("42", 5, ".")') == "42..."


def test_pad_never_truncates():
    assert call('pad_left("toolong", 3, " ")') == "toolong"
    assert call('pad_right("toolong", 3, " ")') == "toolong"


def test_pad_rejects_non_single_fill():
    assert call_err('pad_left("x", 4, "ab")') == "PRG016"
    assert call_err('pad_right("x", 4, "")') == "PRG016"


# ---- format ----

def test_format_basic_cases():
    assert call('format("a{}b{}c", [1, 2])') == "a1b2c"
    assert call('format("{} + {} = {}", [2, 3, 5])') == "2 + 3 = 5"
    assert call('format("{} loves {}", ["Ann", "figs"])') == "Ann loves figs"


def test_format_no_placeholders_and_empty():
    assert call('format("no slots", [])') == "no slots"
    assert call('format("", [])') == ""


def test_format_placeholders_at_the_ends():
    assert call('format("{}x", ["hi"])') == "hix"
    assert call('format("x{}", ["hi"])') == "xhi"
    assert call('format("{}{}", [1, 2])') == "12"


def test_format_uses_visilang_str_rendering():
    # str(true) is "true" (lowercase) and str(3.5) is "3.5" in VisiLang.
    assert call('format("flag={}", [true])') == "flag=true"
    assert call('format("val={}", [3.5])') == "val=3.5"


def test_format_rejects_count_mismatch_both_directions():
    assert call_err('format("a{}b{}c", [1])') == "PRG016"        # too few values
    assert call_err('format("a{}b", [1, 2])') == "PRG016"        # too many values


# ---- not bypassed: a formatting pipeline in VisiLang vs oracle ----

def test_format_table_row_is_not_bypassed():
    # Build right-aligned "name: value" rows for several records, in VisiLang.
    src = IMPORTS + dedent(
        """
        fn row(name, value):
            return format("{} | {}", [pad_right(name, 6, " "), pad_left(str(value), 4, "0")])

        fn main():
            let out = []
            push(out, row("alpha", 7))
            push(out, row("b", 420))
            push(out, row("gamma3", 5))
            return out
        """
    )
    got = program.run(src).value
    expected = [
        "alpha  | 0007",
        "b      | 0420",
        "gamma3 | 0005",
    ]
    assert got == expected


# ---- delivery and static soundness ----

def test_delivered_without_configuration():
    assert call('repeat("=", 5)') == "====="


def test_text_module_type_checks_clean():
    entry, registry = program_modules.link_all(
        IMPORTS + 'fn main():\n    return format("{}-{}", [repeat("a", 2), pad_left("1", 3, "0")])\n'
    )
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])
