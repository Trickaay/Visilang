"""L2.5: the assert() builtin (PRG016) and the `visilang build` / `visilang test`
subcommands it enables. `build` is whole-program (link + static-check every
module) and is strictly stronger than single-file `check` - proven by catching a
type error that lives only inside an imported module.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, visilang_tool
from relativity_kernel_dsl.program_errors import ProgramError


def write(tmp_path, name, src):
    text = dedent(src).strip("\n") + "\n"
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---- assert() builtin (runtime, PRG016) ----

def test_assert_true_is_a_noop():
    assert program.run('fn main():\n    assert(1 == 1)\n    return 0\n').value == 0


def test_assert_false_raises_prg016_default_message():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    assert(1 == 2)\n    return 0\n")
    assert exc.value.diagnostic.code == "PRG016"
    assert exc.value.diagnostic.message == "assertion failed"


def test_assert_false_uses_custom_message():
    with pytest.raises(ProgramError) as exc:
        program.run('fn main():\n    assert(false, "nope")\n    return 0\n')
    assert exc.value.diagnostic.code == "PRG016"
    assert exc.value.diagnostic.message == "nope"


def test_assert_non_bool_condition_is_type_error():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    assert(1)\n    return 0\n")
    assert exc.value.diagnostic.code == "PRG003"


def test_assert_wrong_arity_is_arity_error():
    with pytest.raises(ProgramError) as exc:
        program.run("fn main():\n    assert()\n    return 0\n")
    assert exc.value.diagnostic.code == "PRG005"


def test_check_statically_flags_non_bool_assert_condition():
    diags = [d for d in program.check("fn main():\n    assert(1)\n    return 0\n")
             if d.code == "PRG015"]
    assert diags


# ---- visilang test ----

def test_cli_test_all_pass(tmp_path, capsys):
    path = write(tmp_path, "t.vl", """
        fn test_add():
            assert(1 + 1 == 2)
            return 0
        fn test_concat():
            assert("a" + "b" == "ab")
            return 0
    """)
    rc = visilang_tool.main(["test", path])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS test_add" in out and "PASS test_concat" in out
    assert "2 passed, 0 failed" in out


def test_cli_test_reports_failure_with_message(tmp_path, capsys):
    path = write(tmp_path, "t.vl", """
        fn test_ok():
            assert(true)
            return 0
        fn test_bad():
            assert(1 == 2, "math broke")
            return 0
    """)
    rc = visilang_tool.main(["test", path])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL test_bad" in out and "PRG016" in out and "math broke" in out
    assert "1 passed, 1 failed" in out


def test_cli_test_no_tests_exits_two(tmp_path, capsys):
    path = write(tmp_path, "t.vl", "fn main():\n    return 0\n")
    rc = visilang_tool.main(["test", path])
    assert rc == 2
    assert "no zero-argument test_" in capsys.readouterr().err


def test_cli_test_parse_error_exits_two(tmp_path, capsys):
    path = write(tmp_path, "t.vl", "fn broken(:\n    return 0\n")
    rc = visilang_tool.main(["test", path])
    assert rc == 2


# ---- visilang build ----

def test_cli_build_clean_single_file(tmp_path, capsys):
    path = write(tmp_path, "m.vl", "fn main():\n    return 1 + 2\n")
    rc = visilang_tool.main(["build", path])
    out = capsys.readouterr().out
    assert rc == 0
    assert "built" in out and "1 module(s)" in out and "entry main" in out


def test_cli_build_flags_in_file_type_error(tmp_path, capsys):
    path = write(tmp_path, "m.vl", 'fn main():\n    return 1 + "x"\n')
    rc = visilang_tool.main(["build", path])
    assert rc == 2
    assert "PRG015" in capsys.readouterr().err


def test_cli_build_links_imported_module(tmp_path, capsys):
    write(tmp_path, "mathutils.vl", "export fn square(n):\n    return n * n\n")
    path = write(tmp_path, "main.vl",
                 "from mathutils import square\nfn main():\n    return square(7)\n")
    rc = visilang_tool.main(["build", path])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2 module(s)" in out


def test_cli_build_catches_error_inside_imported_module(tmp_path, capsys):
    # The defining strength of build over check: an error that lives only inside
    # an imported module is still caught.
    write(tmp_path, "bad.vl", 'export fn boom():\n    return 1 + "x"\n')
    path = write(tmp_path, "main.vl",
                 "from bad import boom\nfn main():\n    return boom()\n")
    rc = visilang_tool.main(["build", path])
    err = capsys.readouterr().err
    assert rc == 2
    assert "module 'bad'" in err and "PRG015" in err


def test_cli_build_broken_import_exits_two(tmp_path, capsys):
    path = write(tmp_path, "main.vl", "from nope import x\nfn main():\n    return 0\n")
    rc = visilang_tool.main(["build", path])
    assert rc == 2
    assert "PRG014" in capsys.readouterr().err
