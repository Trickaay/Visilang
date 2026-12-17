"""L1.1 acceptance tests for the VisiLang general-purpose 'program' profile.

Every test executes real VisiLang *source* through the interpreter — not a Python
reimplementation of the task — so a test fails if the language program's own
computation is bypassed (see `test_computation_is_not_bypassed`).
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run(src, **kw):
    return program.run(dedent(src), **kw)


# ---- happy paths: real programs produce real results ----

def test_arithmetic_and_return_value():
    r = run("""
        fn main():
            let a = 6
            let b = 7
            return a * b + 0
    """)
    assert r.value == 42


def test_while_loop_control_ordering_and_sum():
    r = run("""
        fn main():
            let total = 0
            let i = 0
            while i < 5:
                total = total + i
                i = i + 1
            return total
    """)
    assert r.value == 10  # 0+1+2+3+4


def test_function_calls_and_if_else():
    r = run("""
        fn classify(n):
            if n < 0:
                return "neg"
            else:
                if n == 0:
                    return "zero"
                else:
                    return "pos"

        fn main():
            return classify(0) + "," + classify(5) + "," + classify(0 - 3)
    """)
    assert r.value == "zero,pos,neg"


def test_print_output_is_captured_in_order():
    r = run("""
        fn main():
            let i = 0
            while i < 3:
                print(i)
                i = i + 1
            print("done")
            return 0
    """)
    assert r.stdout == ("0", "1", "2", "done")
    assert r.stdout_text == "0\n1\n2\ndone\n"


def test_builtins_str_int_len():
    r = run("""
        fn main():
            let s = "hello"
            return len(s) + int("37") + len(str(123))
    """)
    assert r.value == 5 + 37 + 3


def test_float_division_is_true_division():
    r = run("""
        fn main():
            return 7 / 2
    """)
    assert r.value == 3.5


def test_bool_logic_short_circuits():
    # right side would be a type error if evaluated; 'or' must short-circuit.
    r = run("""
        fn main():
            if true or (1 + "x" == 0):
                return "ok"
            return "no"
    """)
    assert r.value == "ok"


# ---- entry / argv ----

def test_entry_and_argv_binding():
    r = run("""
        fn greet(name):
            return "hi " + name

        fn main():
            return 0
    """, entry="greet", argv=["sam"])
    assert r.value == "hi sam"


# ---- deliberate, structured failures ----

@pytest.mark.parametrize("src, code", [
    ("fn main(:\n    return 1\n", "PRG001"),                    # syntax
    ("fn main():\n    print(x)\n    return 0\n", "PRG002"),     # unknown name
    ('fn main():\n    return 1 + "a"\n', "PRG003"),             # type error
    ("fn main():\n    return 1 / 0\n", "PRG004"),               # divide by zero
    ("fn main():\n    return 1 % 0\n", "PRG004"),               # modulo by zero
    ("fn f(a, b):\n    return a\nfn main():\n    return f(1)\n", "PRG005"),  # arity
    ("fn main():\n    let x = 1\n    let x = 2\n    return x\n", "PRG006"),  # redeclare
    ('fn main():\n    return int("nope")\n', "PRG009"),         # bad conversion
])
def test_structured_errors(src, code):
    with pytest.raises(ProgramError) as exc:
        program.run(src)
    assert exc.value.diagnostic.code == code
    assert exc.value.diagnostic.line is not None or code == "PRG008"


def test_missing_entry_is_reported():
    with pytest.raises(ProgramError) as exc:
        program.run("fn other():\n    return 1\n", entry="main")
    assert exc.value.diagnostic.code == "PRG008"


def test_cannot_assign_undeclared_name():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    x = 5\n    return x\n")
    assert exc.value.diagnostic.code == "PRG002"


# ---- static check (no execution) ----

def test_check_accepts_valid_program():
    assert program.check(dedent("""
        fn add(a, b):
            return a + b
        fn main():
            return add(1, 2)
    """)) == ()


def test_check_flags_unknown_function_and_arity_without_running():
    diags = program.check(dedent("""
        fn add(a, b):
            return a + b

        fn main():
            let x = nope()
            return add(1)
    """))
    codes = sorted(d.code for d in diags)
    assert "PRG002" in codes   # unknown function 'nope' — proves no execution happened
    assert "PRG005" in codes   # add expects 2 args, got 1
    assert any(d.code == "PRG002" and "nope" in d.message for d in diags)
    assert any(d.code == "PRG005" and "add" in d.message for d in diags)


# ---- the computation is genuinely executed by VisiLang, not Python ----

@pytest.mark.parametrize("n", [0, 1, 5, 10, 37, 50])
def test_computation_is_not_bypassed(n):
    # VisiLang computes sum of i*i for i in [0, n). An independent Python oracle
    # computes the same. These agree ONLY if the interpreter actually ran the
    # VisiLang loop/arithmetic — the result is not hardcoded anywhere.
    src = """
        fn sq_sum(n):
            let acc = 0
            let i = 0
            while i < n:
                acc = acc + i * i
                i = i + 1
            return acc

        fn main():
            return 0
    """
    r = program.run(dedent(src), entry="sq_sum", argv=[n])
    oracle = sum(i * i for i in range(n))
    assert r.value == oracle
