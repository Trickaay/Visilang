"""L1.2 tests: lists, records, indexing, field access and for-in iteration.

As in L1.1, every test executes real VisiLang source, and
`test_collection_aggregation_is_not_bypassed` compares the VisiLang result to an
independent Python oracle so a bypass fails the test.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run(src, **kw):
    return program.run(dedent(src), **kw)


def test_list_literal_index_and_len():
    r = run("""
        fn main():
            let xs = [10, 20, 30]
            return xs[0] + xs[2] + len(xs)
    """)
    assert r.value == 10 + 30 + 3


def test_for_in_accumulates_in_order():
    r = run("""
        fn main():
            let xs = [1, 2, 3, 4]
            let total = 0
            for v in xs:
                total = total + v
            return total
    """)
    assert r.value == 10


def test_range_builtin_with_for_in():
    r = run("""
        fn main():
            let s = 0
            for i in range(5):
                s = s + i
            return s
    """)
    assert r.value == 10  # 0+1+2+3+4


def test_push_grows_a_list():
    r = run("""
        fn main():
            let acc = []
            let i = 0
            while i < 3:
                push(acc, i * i)
                i = i + 1
            return acc[0] + acc[1] + acc[2] + len(acc)
    """)
    assert r.value == 0 + 1 + 4 + 3


def test_record_literal_and_field_access():
    r = run("""
        fn main():
            let p = { x: 3, y: 4 }
            return p.x * p.x + p.y * p.y
    """)
    assert r.value == 25


def test_list_of_records_aggregation():
    r = run("""
        fn main():
            let rows = [ {k: "a", n: 2}, {k: "b", n: 5}, {k: "c", n: 8} ]
            let total = 0
            for r in rows:
                total = total + r.n
            return total
    """)
    assert r.value == 15


def test_print_of_list_and_record():
    r = run("""
        fn main():
            print([1, 2, 3])
            print({ a: 1, b: "two" })
            return 0
    """)
    assert r.stdout == ("[1, 2, 3]", "{a: 1, b: two}")


def test_string_indexing_returns_char():
    r = run("""
        fn main():
            let s = "abc"
            return s[1]
    """)
    assert r.value == "b"


@pytest.mark.parametrize("src, code", [
    ("fn main():\n    let xs = [1, 2]\n    return xs[5]\n", "PRG011"),          # index out of range
    ("fn main():\n    let p = { x: 1 }\n    return p.y\n", "PRG012"),           # unknown field
    ("fn main():\n    for v in 5:\n        return v\n    return 0\n", "PRG003"),  # for over non-list
    ('fn main():\n    let xs = [1]\n    return xs["a"]\n', "PRG003"),           # non-int index
    ("fn main():\n    let r = { a: 1, a: 2 }\n    return r.a\n", "PRG006"),     # duplicate field
    ("fn main():\n    push(3, 1)\n    return 0\n", "PRG003"),                   # push non-list
])
def test_collection_errors(src, code):
    with pytest.raises(ProgramError) as exc:
        program.run(src)
    assert exc.value.diagnostic.code == code
    assert exc.value.diagnostic.line is not None


def test_check_sees_for_var_and_flags_unknown_inside_list():
    # for-var 'v' must be visible in the body (no false PRG002);
    # 'ghost' inside the list literal must be reported without executing.
    diags = program.check(dedent("""
        fn main():
            let acc = 0
            for v in [ghost, 1]:
                acc = acc + v
            return acc
    """))
    codes = [d.code for d in diags]
    assert codes == ["PRG002"]
    assert "ghost" in diags[0].message


@pytest.mark.parametrize("n", [0, 1, 4, 9, 25])
def test_collection_aggregation_is_not_bypassed(n):
    src = """
        fn total_doubles(n):
            let xs = range(n)
            let s = 0
            for v in xs:
                s = s + v * 2
            return s

        fn main():
            return 0
    """
    r = program.run(dedent(src), entry="total_doubles", argv=[n])
    assert r.value == sum(v * 2 for v in range(n))
