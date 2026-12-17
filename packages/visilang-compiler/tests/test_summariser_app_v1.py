"""L1.5 acceptance tests: the VisiLang file-summariser app + its CLI.

The summary is computed by VisiLang source (summarise.vl + textstats.vl) executed
through the interpreter; every stat is compared to an independent Python oracle
over several unseen inputs, so the tests fail if the language program's own
computation were bypassed. The CLI tests exercise the 0/2 exit discipline.
"""
import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl import program_cli as cli


def _entry_source():
    with open(cli._ENTRY_FILE, encoding="utf-8") as handle:
        return handle.read()


def _run_compute(path):
    return program.run(_entry_source(), entry="compute", argv=[str(path)],
                       module_root=cli._APP_DIR).value


def _oracle(text):
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    return {
        "lines": len(lines),
        "non_empty": sum(1 for ln in lines if ln.strip()),
        "words": sum(1 for ln in lines for t in ln.split(" ") if t.strip()),
        "chars": sum(len(ln) for ln in lines),
        "longest": max((len(ln) for ln in lines), default=0),
    }


UNSEEN = [
    "",
    "single line\n",
    "a\nb\nc\n",
    "  \n\nword  two\n",                               # blank + double-space lines
    "one two three\nfour\n\nsix seven eight nine\n",
    "no trailing newline",
    "trailing spaces   \n   leading\n",
    "mixed\r\nline\r\nendings\r\n",                     # CRLF normalized by reader
]


@pytest.mark.parametrize("text", UNSEEN)
def test_summary_matches_oracle(tmp_path, text):
    f = tmp_path / "doc.txt"
    f.write_bytes(text.encode("utf-8"))  # bytes: no OS newline translation
    assert _run_compute(f) == _oracle(text)


@pytest.mark.parametrize("seed", range(5))
def test_summary_not_bypassed_on_generated_input(tmp_path, seed):
    # Deterministic pseudo-random document; values can't be hardcoded.
    import random
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "", "epsilon"]
    lines = [" ".join(rng.choice(words) for _ in range(rng.randint(0, 6)))
             for _ in range(rng.randint(0, 20))]
    text = "\n".join(lines) + ("\n" if lines else "")
    f = tmp_path / "gen.txt"
    f.write_bytes(text.encode("utf-8"))
    assert _run_compute(f) == _oracle(text)


def test_cli_prints_summary_and_exits_zero(tmp_path, capsys):
    f = tmp_path / "doc.txt"
    f.write_bytes(b"hello world\nfoo\n")
    rc = cli.main([str(f)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "lines: 2" in out
    assert "words: 3" in out
    assert "longest_line: 11" in out  # 'hello world'


def test_cli_usage_error_exits_two(capsys):
    rc = cli.main([])
    assert rc == 2
    assert "usage" in capsys.readouterr().err


def test_cli_missing_file_exits_two(tmp_path, capsys):
    rc = cli.main([str(tmp_path / "nope.txt")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "PRG013" in err
