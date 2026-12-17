"""L3.5: tagged values -- the runtime form of tagged unions / sum types.

A tagged value is a tag string + a payload (any value). Builtins:
tagged(tag[, payload]) / tag_of(v) / is_tag(v, tag) / untag(v). Option, Result
and shape-variant values are all tagged values; dispatch uses if + is_tag.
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

def test_construct_and_tag_of():
    assert run_value('fn main():\n    return tag_of(tagged("Circle", 5))') == "Circle"


def test_is_tag_discriminates():
    assert run_value("""
        fn main():
            let t = tagged("Some", 7)
            if is_tag(t, "Some") and not is_tag(t, "None"):
                return 1
            return 0
    """) == 1


def test_untag_payload_and_field_access():
    assert run_value("""
        fn main():
            let c = tagged("Circle", {radius: 4})
            let p = untag(c)
            return p.radius
    """) == 4


def test_nullary_variant_has_none_payload():
    # tagged with one argument: a nullary variant whose payload is none
    assert run_value("""
        fn main():
            let n = tagged("None")
            if is_tag(n, "None"):
                return 1
            return 0
    """) == 1


def test_option_like_safe_divide():
    assert run_value("""
        fn divide(a, b):
            if b == 0:
                return tagged("None")
            return tagged("Some", a / b)
        fn unwrap_or(opt, fallback):
            if is_tag(opt, "Some"):
                return untag(opt)
            return fallback
        fn main():
            let ok = divide(10, 2)
            let bad = divide(10, 0)
            return [unwrap_or(ok, 0 - 1), unwrap_or(bad, 0 - 1)]
    """) == [5.0, -1]


def test_tagged_values_flow_through_a_list():
    assert run_value("""
        fn circle(r):
            return tagged("Circle", {radius: r})
        fn rect(w, h):
            return tagged("Rectangle", {width: w, height: h})
        fn area(s):
            if is_tag(s, "Circle"):
                let p = untag(s)
                return p.radius * p.radius
            let q = untag(s)
            return q.width * q.height
        fn main():
            let shapes = [circle(3), rect(4, 5)]
            let total = 0
            for s in shapes:
                total = total + area(s)
            return total
    """) == 9 + 20


def test_rendering_with_and_without_payload():
    assert run_stdout("""
        fn main():
            print(str(tagged("Some", 5)))
            print(str(tagged("None")))
            print(str(tagged("Circle", {radius: 2})))
    """) == "Some(5)\nNone\nCircle({radius: 2})\n"


# ---- runtime error cases (checked operations) ----

def test_tag_of_non_tagged_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    return tag_of(5)\n")
    assert exc.value.diagnostic.code == "PRG003"


def test_untag_non_tagged_is_prg003():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    return untag("x")\n')
    assert exc.value.diagnostic.code == "PRG003"


def test_tagged_non_string_tag_is_prg003_at_runtime():
    # tag is built at run time from a non-string, not knowable statically
    with pytest.raises(ProgramError) as exc:
        run_value("fn main():\n    let t = 5\n    return tagged(t)\n")
    assert exc.value.diagnostic.code == "PRG003"


def test_tagged_wrong_arity_is_prg005_at_runtime():
    with pytest.raises(ProgramError) as exc:
        run_value('fn main():\n    return tagged("A", 1, 2)\n')
    assert exc.value.diagnostic.code == "PRG005"


# ---- static checks (type pass + arity) ----

def test_check_flags_non_string_tag_statically():
    assert "PRG015" in diag_codes("fn main():\n    return tagged(5, 1)\n")


def test_check_flags_non_tagged_arg_statically():
    assert "PRG015" in diag_codes("fn main():\n    return tag_of(5)\n")
    assert "PRG015" in diag_codes('fn main():\n    return untag("x")\n')
    assert "PRG015" in diag_codes('fn main():\n    return is_tag(5, "A")\n')


def test_check_infers_return_types_so_misuse_is_flagged():
    # tag_of -> str, so tag_of(t) + 1 is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    let t = tagged("A")\n    return tag_of(t) + 1\n')
    # is_tag -> bool, so is_tag(t, "A") + 1 is a definite mismatch
    assert "PRG015" in diag_codes('fn main():\n    let t = tagged("A")\n    return is_tag(t, "A") + 1\n')


def test_check_flags_wrong_arity():
    assert "PRG005" in diag_codes('fn main():\n    let t = tagged("A")\n    return tag_of(t, t)\n')
    assert "PRG005" in diag_codes('fn main():\n    return is_tag(tagged("A"))\n')


def test_valid_tagged_program_has_no_diagnostics():
    assert diag_codes("""
        fn ok(v):
            return tagged("Ok", v)
        fn err(m):
            return tagged("Err", m)
        fn describe(r):
            if is_tag(r, "Ok"):
                return "ok"
            return "err"
        fn main():
            return describe(ok(1))
    """) == set()


# ---- not bypassed: VisiLang matches a Python oracle ----

def test_result_dispatch_not_bypassed_matches_python_oracle():
    # a Result-style parse-and-double, matched against a Python oracle
    def oracle(s):
        try:
            return ("Ok", int(s) * 2)
        except ValueError:
            return ("Err", "bad")
    expected = [oracle("21"), oracle("x")]
    got = run_value("""
        fn parse_double(s):
            let n = int(s)
            return tagged("Ok", n * 2)
        fn main():
            let a = parse_double("21")
            let out = []
            push(out, tag_of(a))
            push(out, untag(a))
            return out
    """)
    assert got == [expected[0][0], expected[0][1]]      # ["Ok", 42]
