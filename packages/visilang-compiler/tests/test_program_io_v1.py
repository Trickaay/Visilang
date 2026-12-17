"""L1.3 tests: cross-platform checked file reading and text builtins.

Paths are passed through `argv` as real Python strings (never through the lexer,
which would interpret backslash escapes in a Windows path). `read_root` is
exercised both to confine reads and to confirm an outside path is refused.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError


def run(src, **kw):
    return program.run(dedent(src), **kw)


def test_read_file_returns_contents(tmp_path):
    f = tmp_path / "hello.txt"
    f.write_text("line one\nline two\n", encoding="utf-8")
    r = run("fn read(path):\n    return read_file(path)\n",
            entry="read", argv=[str(f)], read_root=str(tmp_path))
    assert r.value == "line one\nline two\n"


def test_read_lines_splits_without_terminators(tmp_path):
    f = tmp_path / "lines.txt"
    f.write_text("a\nbb\nccc\n", encoding="utf-8")  # trailing newline -> no empty last element
    r = run("""
        fn count_chars(path):
            let lines = read_lines(path)
            let total = 0
            for ln in lines:
                total = total + len(ln)
            return total
    """, entry="count_chars", argv=[str(f)], read_root=str(tmp_path))
    assert r.value == 1 + 2 + 3


def test_split_join_trim():
    r = run("""
        fn main():
            let parts = split("a,b,c", ",")
            let joined = join(parts, "-")
            return joined + "|" + trim("  spaced  ")
    """)
    assert r.value == "a-b-c|spaced"


def test_csv_like_column_sum(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,count\nalpha,2\nbeta,5\ngamma,8\n", encoding="utf-8")
    r = run("""
        fn total(path):
            let lines = read_lines(path)
            let sum = 0
            let first = true
            for ln in lines:
                if first:
                    first = false
                else:
                    let parts = split(ln, ",")
                    sum = sum + int(parts[1])
            return sum
    """, entry="total", argv=[str(f)], read_root=str(tmp_path))
    assert r.value == 15


def test_read_root_blocks_outside_path(tmp_path):
    inside = tmp_path / "inside"
    inside.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    # read_root is the 'inside' dir; 'outside' resolves above it -> refused.
    with pytest.raises(ProgramError) as exc:
        program.run("fn read(path):\n    return read_file(path)\n",
                    entry="read", argv=[str(outside)], read_root=str(inside))
    assert exc.value.diagnostic.code == "PRG013"
    assert "read root" in exc.value.diagnostic.message


@pytest.mark.parametrize("make, code", [
    (lambda d: str(d / "missing.txt"), "PRG013"),      # not found
    (lambda d: str(d), "PRG013"),                        # a directory, not a file
])
def test_file_io_errors(tmp_path, make, code):
    with pytest.raises(ProgramError) as exc:
        program.run("fn read(path):\n    return read_file(path)\n",
                    entry="read", argv=[make(tmp_path)])
    assert exc.value.diagnostic.code == code


def test_non_utf8_file_is_rejected(tmp_path):
    f = tmp_path / "bin.dat"
    f.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ProgramError) as exc:
        program.run("fn read(path):\n    return read_file(path)\n",
                    entry="read", argv=[str(f)])
    assert exc.value.diagnostic.code == "PRG013"


@pytest.mark.parametrize("src, code", [
    ('fn main():\n    return split("x", "")\n', "PRG003"),          # empty separator
    ('fn main():\n    return join([1, 2], ",")\n', "PRG003"),       # non-string items
    ('fn main():\n    return trim(5)\n', "PRG003"),                 # trim non-string
])
def test_text_builtin_type_errors(src, code):
    with pytest.raises(ProgramError) as exc:
        program.run(src)
    assert exc.value.diagnostic.code == code


@pytest.mark.parametrize("nums", [[], [0], [3, 9, 27], [1, 2, 3, 4, 5, 100]])
def test_file_sum_is_not_bypassed(tmp_path, nums):
    f = tmp_path / "nums.txt"
    # include blank/whitespace lines so trim + skip-empty is exercised
    f.write_text("\n".join(str(n) for n in nums) + "\n\n   \n", encoding="utf-8")
    src = """
        fn sum_file(path):
            let lines = read_lines(path)
            let total = 0
            for ln in lines:
                let t = trim(ln)
                if len(t) > 0:
                    total = total + int(t)
            return total

        fn main():
            return 0
    """
    r = program.run(dedent(src), entry="sum_file", argv=[str(f)], read_root=str(tmp_path))
    assert r.value == sum(nums)
