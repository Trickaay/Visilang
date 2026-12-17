"""L2 tests for the `visilang` developer CLI (run / check / new / version).

Each subcommand is driven through `visilang_tool.main([...])` and asserted on its
return code (0 ok / 2 error) and its stdout/stderr via capsys.
"""
from relativity_kernel_dsl import visilang_tool as tool


# ---- version / usage ----

def test_version(capsys):
    assert tool.main(["version"]) == 0
    assert "program-profile-v1" in capsys.readouterr().out


def test_no_args_shows_usage_and_exits_two(capsys):
    assert tool.main([]) == 2
    assert "usage: visilang" in capsys.readouterr().err


def test_unknown_command_exits_two(capsys):
    assert tool.main(["frobnicate"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_help_exits_zero(capsys):
    assert tool.main(["--help"]) == 0
    out = capsys.readouterr().out
    # all implemented subcommands are advertised (build/test added in L2.5)
    for cmd in ("new", "check", "build", "test", "run", "version"):
        assert cmd in out


# ---- new ----

def test_new_scaffolds_and_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert tool.main(["new", "hello"]) == 0
    assert "created hello.vl" in capsys.readouterr().out
    assert (tmp_path / "hello.vl").exists()
    # the scaffold is a runnable program
    assert tool.main(["run", "hello.vl"]) == 0
    assert "hello from VisiLang" in capsys.readouterr().out


def test_new_refuses_overwrite(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert tool.main(["new", "dup"]) == 0
    capsys.readouterr()
    assert tool.main(["new", "dup"]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err


# ---- check ----

def test_check_clean_file(tmp_path, capsys):
    f = tmp_path / "ok.vl"
    f.write_text("fn main():\n    return 1 + 2\n", encoding="utf-8")
    assert tool.main(["check", str(f)]) == 0
    assert "ok: no issues" in capsys.readouterr().out


def test_check_reports_unknown_name(tmp_path, capsys):
    f = tmp_path / "bad.vl"
    f.write_text("fn main():\n    return nope\n", encoding="utf-8")
    assert tool.main(["check", str(f)]) == 2
    err = capsys.readouterr().err
    assert "PRG002" in err and "nope" in err


# ---- run ----

def test_run_prints_output(tmp_path, capsys):
    f = tmp_path / "p.vl"
    f.write_text('fn main():\n    print("ran")\n    return 0\n', encoding="utf-8")
    assert tool.main(["run", str(f)]) == 0
    assert capsys.readouterr().out == "ran\n"


def test_run_passes_args_to_main(tmp_path, capsys):
    f = tmp_path / "echo.vl"
    f.write_text("fn main(msg):\n    print(msg)\n    return 0\n", encoding="utf-8")
    assert tool.main(["run", str(f), "hiya"]) == 0
    assert capsys.readouterr().out == "hiya\n"


def test_run_resolves_sibling_module(tmp_path, capsys):
    (tmp_path / "greet.vl").write_text(
        'export fn greeting():\n    return "hi"\n', encoding="utf-8")
    app = tmp_path / "app.vl"
    app.write_text(
        "from greet import greeting\nfn main():\n    print(greeting())\n    return 0\n",
        encoding="utf-8")
    assert tool.main(["run", str(app)]) == 0
    assert capsys.readouterr().out == "hi\n"


def test_run_missing_file_exits_two(tmp_path, capsys):
    assert tool.main(["run", str(tmp_path / "ghost.vl")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_run_runtime_error_exits_two(tmp_path, capsys):
    f = tmp_path / "boom.vl"
    f.write_text("fn main():\n    return 1 / 0\n", encoding="utf-8")
    assert tool.main(["run", str(f)]) == 2
    assert "PRG004" in capsys.readouterr().err
