"""L3.1: break / continue in while and for loops.

Covers runtime semantics (innermost-loop break, continue skips the rest of the
iteration), the static PRG017 "outside a loop" check, and the runtime guard that
catches a stray loop signal even without a prior check().
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run_value(src):
    return program.run(dedent(src)).value


def prg017(src):
    return [d for d in program.check(dedent(src)) if d.code == "PRG017"]


# ---- runtime semantics ----

def test_break_exits_while():
    assert run_value("""
        fn main():
            let total = 0
            let i = 0
            while i < 10:
                i = i + 1
                if i == 4:
                    break
                total = total + i
            return total
    """) == 6  # 1 + 2 + 3, then break at i == 4


def test_continue_skips_rest_of_iteration():
    assert run_value("""
        fn main():
            let total = 0
            for n in range(6):
                if n % 2 == 0:
                    continue
                total = total + n
            return total
    """) == 9  # 1 + 3 + 5


def test_break_in_for():
    assert run_value("""
        fn main():
            let seen = 0
            for n in range(100):
                if n == 5:
                    break
                seen = seen + 1
            return seen
    """) == 5


def test_break_affects_only_innermost_loop():
    assert run_value("""
        fn main():
            let hits = 0
            for a in range(3):
                for b in range(3):
                    if b == 1:
                        break
                    hits = hits + 1
            return hits
    """) == 3  # inner breaks at b == 1 -> one hit (b == 0) per 3 outer iterations


def test_continue_then_break_in_same_loop():
    # skip evens; stop once total exceeds 5
    assert run_value("""
        fn main():
            let total = 0
            for n in range(100):
                if n % 2 == 0:
                    continue
                if total > 5:
                    break
                total = total + n
            return total
    """) == 9  # 1 + 3 + 5 = 9; next odd is 7 but total(9) > 5 -> break


def test_loops_not_bypassed_matches_python_oracle():
    # Independent Python oracle: first run of accumulating odd squares until > 50.
    expected = 0
    for n in range(100):
        if n % 2 == 0:
            continue
        if expected > 50:
            break
        expected = expected + n * n
    got = run_value("""
        fn main():
            let acc = 0
            for n in range(100):
                if n % 2 == 0:
                    continue
                if acc > 50:
                    break
                acc = acc + n * n
            return acc
    """)
    assert got == expected


# ---- static check: break/continue must be inside a loop ----

def test_break_outside_loop_is_prg017():
    assert prg017("fn main():\n    break\n    return 0\n")


def test_continue_outside_loop_is_prg017():
    assert prg017("fn main():\n    continue\n    return 0\n")


def test_break_in_if_outside_loop_is_prg017():
    assert prg017("""
        fn main():
            if true:
                break
            return 0
    """)


def test_break_in_if_inside_loop_is_allowed():
    assert prg017("""
        fn main():
            while true:
                if true:
                    break
            return 0
    """) == []


# ---- runtime guard (no prior check) ----

def test_runtime_rejects_break_outside_loop():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    break\n    return 0\n")
    assert exc.value.diagnostic.code == "PRG017"
