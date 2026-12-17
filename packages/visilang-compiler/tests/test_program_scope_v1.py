"""Scope-semantics tests for the 'program' profile.

These pin block scoping: `let` inside a loop body is a fresh binding each
iteration (the defect that function-level scope had), each if/else branch is its
own frame, inner frames shadow outer ones, and a genuine double-`let` in one
frame is still an error.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run(src, **kw):
    return program.run(dedent(src), **kw)


def test_let_inside_while_is_fresh_each_iteration():
    r = run("""
        fn main():
            let total = 0
            let i = 0
            while i < 3:
                let step = i * 10
                total = total + step
                i = i + 1
            return total
    """)
    assert r.value == 30  # 0 + 10 + 20


def test_let_inside_for_is_fresh_each_iteration():
    r = run("""
        fn main():
            let acc = 0
            for v in [1, 2, 3]:
                let doubled = v * 2
                acc = acc + doubled
            return acc
    """)
    assert r.value == 12


def test_inner_block_shadows_outer():
    r = run("""
        fn main():
            let x = 1
            if true:
                let x = 99
                return x
            return x
    """)
    assert r.value == 99


def test_assign_reaches_outer_frame():
    r = run("""
        fn main():
            let x = 1
            if true:
                x = 5
            return x
    """)
    assert r.value == 5


def test_block_local_not_visible_after_block():
    # `y` is declared only inside the if-branch frame; reading it afterwards is
    # an unknown name at run time — this is what proves block scoping.
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    if true:\n        let y = 5\n    return y\n")
    assert exc.value.diagnostic.code == "PRG002"


def test_double_let_in_same_frame_still_errors():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    let x = 1\n    let x = 2\n    return x\n")
    assert exc.value.diagnostic.code == "PRG006"
