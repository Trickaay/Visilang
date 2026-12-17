"""L2 static type pass (PRG015). Two obligations:
  * it flags definite type errors (true positives), and
  * it NEVER flags a valid program (no false positives) - verified against the
    known-good summariser sources and a range of valid snippets.
"""
import os
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl import program_cli as cli
from relativity_kernel_dsl.program_errors import ProgramError


def type_errors(src):
    return [d for d in program.check(dedent(src)) if d.code == "PRG015"]


# ---- true positives: definite, statically-known type errors ----

@pytest.mark.parametrize("src", [
    'fn main():\n    return 1 + "x"\n',                              # num + str
    'fn main():\n    if 5:\n        return 1\n    return 0\n',       # non-bool if cond
    'fn main():\n    while 1:\n        return 1\n    return 0\n',    # non-bool while cond
    'fn main():\n    return len(3)\n',                              # len of int
    'fn main():\n    return "a" < 1\n',                             # str < int
    'fn main():\n    return -true\n',                               # unary minus on bool
    'fn main():\n    return not 3\n',                               # not on int
    'fn main():\n    return 1 % "x"\n',                             # modulo str
    'fn main():\n    for v in 5:\n        return v\n    return 0\n',  # iterate non-list
    'fn main():\n    let r = { a: 1 }\n    return r + 1\n',         # record + int
])
def test_flags_definite_type_errors(src):
    errs = type_errors(src)
    assert len(errs) >= 1
    assert errs[0].line is not None


def test_cross_function_return_type_is_used():
    # g provably returns str, so g() + 1 is a definite error.
    assert type_errors("""
        fn g():
            return "s"
        fn main():
            return g() + 1
    """)


# ---- no false positives: valid programs must never be flagged ----

@pytest.mark.parametrize("src", [
    # untyped params -> unknown -> no flag
    "fn add(a, b):\n    return a + b\nfn main():\n    return add(1, 2)\n",
    # a function that provably returns int: g() + 1 is fine
    "fn g():\n    return 5\nfn main():\n    return g() + 1\n",
    # list accumulation (element type unknown)
    "fn main():\n    let xs = [1, 2, 3]\n    let t = 0\n    for v in xs:\n        t = t + v\n    return t\n",
    # string building
    'fn main():\n    let s = "a"\n    return s + "b"\n',
    # record field read (field type unknown -> no flag)
    "fn main():\n    let r = { a: 1, b: 2 }\n    return r.a\n",
    # mixed-return function stays unknown; f(true) + 1 must NOT be flagged
    "fn f(c):\n    if c:\n        return 1\n    return \"s\"\nfn main():\n    return f(true) + 1\n",
    # reassignment that changes type in a branch -> unknown afterwards, no flag
    "fn main():\n    let x = 1\n    if true:\n        x = \"s\"\n    return x\n",
])
def test_no_false_positive_on_valid_programs(src):
    assert type_errors(src) == []


def test_no_false_positive_on_summariser_sources():
    for name in ("summarise.vl", "textstats.vl"):
        with open(os.path.join(cli._APP_DIR, name), encoding="utf-8") as handle:
            src = handle.read()
        assert [d for d in program.check(src) if d.code == "PRG015"] == []


# ---- the static pass is additive: it does not change execution ----

def test_static_type_error_also_fails_at_runtime_with_runtime_code():
    src = 'fn main():\n    return 1 + "x"\n'
    assert type_errors(src)                      # PRG015 statically
    with pytest.raises(ProgramError) as exc:
        program.run(src)
    assert exc.value.diagnostic.code == "PRG003"  # PRG003 at run time (unchanged)


# ---- L2.4: structural record types (sound because records are immutable) ----

@pytest.mark.parametrize("src", [
    # access a field the record literal does not have -> static detection
    "fn main():\n    let p = { x: 1, y: 2 }\n    return p.z\n",
    # field type propagates: p.x is int, int + str is a definite error
    'fn main():\n    let p = { x: 1 }\n    return p.x + "s"\n',
    # a function that provably returns {a:int}: mk().b is an unknown field
    "fn mk():\n    return { a: 1 }\nfn main():\n    return mk().b\n",
    # ... and mk().a is int, so + str is a definite error
    'fn mk():\n    return { a: 1 }\nfn main():\n    return mk().a + "s"\n',
    # nested records: p.inner.a is int
    'fn main():\n    let p = { inner: { a: 1 } }\n    return p.inner.a + "s"\n',
])
def test_flags_record_field_type_errors(src):
    assert type_errors(src)


@pytest.mark.parametrize("src", [
    # all accessed fields exist and types line up
    "fn main():\n    let p = { x: 1, y: 2 }\n    return p.x + p.y\n",
    # a record reaching a function via a param is generic (fields unknown) -> no flag
    "fn f(r):\n    return r.anything\nfn main():\n    return f({ x: 1 })\n",
    # cross-function: mk returns {a:int}, mk().a + 1 is fine
    "fn mk():\n    return { a: 1 }\nfn main():\n    return mk().a + 1\n",
    # reassigned to a different shape in a branch -> field set unknown after merge, no flag
    "fn main():\n    let p = { x: 1 }\n    if true:\n        p = { y: 2 }\n    return p.x\n",
])
def test_no_false_positive_on_valid_record_programs(src):
    assert type_errors(src) == []
