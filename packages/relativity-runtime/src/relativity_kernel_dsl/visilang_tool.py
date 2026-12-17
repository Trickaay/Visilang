"""`visilang` developer CLI for the general-purpose 'program' profile (L2).

A single front-end command dispatching to subcommands, each backed by real L1
functionality and following the workbench `0`/`2` exit discipline (0 = ok,
2 = any usage or VisiLang error):

    visilang new <name>          scaffold a starter <name>.vl program
    visilang check <file>        static-check a .vl program (no execution)
    visilang build <file>        whole-program check: link + static-check every module
    visilang test <file>         run test_* functions (via assert) and report pass/fail
    visilang run <file> [args]   run a .vl program's main(args) and print output
    visilang version             print the language/profile version

`build` is whole-program validation, not native codegen: the program profile runs
on a tree-walking interpreter, so `build` links the entry with its transitively
imported modules and statically checks each one (a superset of single-file `check`).
`test` discovers zero-parameter `test_*` functions and runs each; a test fails when
an `assert(...)` raises (PRG016) or any other error occurs. `test` exits 0 (all
passed) / 1 (some failed) / 2 (could not load or no tests); the others keep the
`0`/`2` discipline.

This is a NEW front-end; the inherited `visilang_cli.py` (the offline workbench:
inspect/resolve/compile/evaluate/replay for `.rfrk`/registries) is unchanged and
remains available via its own entry point.

Run from the dev tree with:

    PYTHONPATH=src python -m relativity_kernel_dsl.visilang_tool <command> ...

Proposed `[project.scripts]` registration (left to the owner; NOT added here so
the inherited pyproject.toml stays byte-exact):

    visilang = "relativity_kernel_dsl.visilang_tool:main"
"""
from __future__ import annotations

import os
import sys

from . import program
from . import program_modules
from .program_errors import ProgramError
from .program_parser import parse

try:
    from importlib.metadata import version as _pkg_version
    _PKG = _pkg_version("relativity-kernel-dsl")
except Exception:  # pragma: no cover - metadata may be absent in a bare tree
    _PKG = "unknown"
_VERSION = f"visilang program-profile-v1 (relativity-kernel-dsl {_PKG})"

_STARTER = (
    "fn main():\n"
    "    print(\"hello from VisiLang\")\n"
    "    return 0\n"
)

_USAGE = (
    "usage: visilang <command> [args]\n"
    "commands:\n"
    "  new <name>          scaffold a starter <name>.vl program\n"
    "  check <file>        static-check a .vl program (no execution)\n"
    "  build <file>        whole-program check: link + static-check every module\n"
    "  test <file>         run test_* functions and report pass/fail\n"
    "  run <file> [args]   run a .vl program's main(args) and print output\n"
    "  version             print the language/profile version\n"
)


def _usage(stream=None) -> None:
    (stream or sys.stdout).write(_USAGE)


def _read_source(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        sys.stderr.write(f"visilang: cannot read {path!r}: {exc.strerror or exc}\n")
        return None


def _print_diag(d) -> None:
    loc = f" (line {d.line})" if d.line is not None else ""
    sys.stderr.write(f"  [{d.code}]{loc} {d.message}\n")


def _cmd_new(rest) -> int:
    if len(rest) != 1:
        sys.stderr.write("usage: visilang new <name>\n")
        return 2
    name = rest[0]
    target = name if name.endswith(".vl") else name + ".vl"
    if os.path.exists(target):
        sys.stderr.write(f"visilang: refusing to overwrite existing {target!r}\n")
        return 2
    try:
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(_STARTER)
    except OSError as exc:
        sys.stderr.write(f"visilang: cannot create {target!r}: {exc.strerror or exc}\n")
        return 2
    sys.stdout.write(f"created {target}\n")
    return 0


def _cmd_check(rest) -> int:
    if len(rest) != 1:
        sys.stderr.write("usage: visilang check <file>\n")
        return 2
    source = _read_source(rest[0])
    if source is None:
        return 2
    diags = program.check(source)
    if not diags:
        sys.stdout.write("ok: no issues found\n")
        return 0
    sys.stderr.write(f"{len(diags)} issue(s) in {rest[0]}:\n")
    for d in diags:
        _print_diag(d)
    return 2


def _cmd_build(rest) -> int:
    if len(rest) != 1:
        sys.stderr.write("usage: visilang build <file>\n")
        return 2
    path = rest[0]
    source = _read_source(path)
    if source is None:
        return 2
    module_root = os.path.dirname(os.path.abspath(path)) or os.getcwd()
    try:
        _entry, registry = program_modules.link_all(source, module_root=module_root)
    except ProgramError as exc:
        sys.stderr.write(f"error building {path}:\n")
        _print_diag(exc.diagnostic)
        return 2
    issues = 0
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        if diags:
            where = path if name == program_modules.ENTRY_NAME else f"module '{name}'"
            sys.stderr.write(f"{len(diags)} issue(s) in {where}:\n")
            for d in diags:
                _print_diag(d)
            issues += len(diags)
    if issues:
        return 2
    entry_mod = registry[program_modules.ENTRY_NAME]
    entry_note = "entry main" if "main" in entry_mod.funcs else "no 'main' entry (library)"
    sys.stdout.write(f"built {path}: {len(registry)} module(s), {entry_note}, no issues\n")
    return 0


def _cmd_test(rest) -> int:
    if len(rest) != 1:
        sys.stderr.write("usage: visilang test <file>\n")
        return 2
    path = rest[0]
    source = _read_source(path)
    if source is None:
        return 2
    try:
        prog = parse(source)
    except ProgramError as exc:
        sys.stderr.write(f"error in {path}:\n")
        _print_diag(exc.diagnostic)
        return 2
    tests = [f.name for f in prog.funcs if f.name.startswith("test_") and not f.params]
    if not tests:
        sys.stderr.write(f"visilang: no zero-argument test_* functions found in {path}\n")
        return 2
    module_root = os.path.dirname(os.path.abspath(path)) or os.getcwd()
    passed = failed = 0
    for name in tests:
        try:
            program.run(source, entry=name, argv=[], module_root=module_root)
        except ProgramError as exc:
            d = exc.diagnostic
            loc = f" (line {d.line})" if d.line is not None else ""
            sys.stdout.write(f"FAIL {name}: [{d.code}]{loc} {d.message}\n")
            failed += 1
        else:
            sys.stdout.write(f"PASS {name}\n")
            passed += 1
    sys.stdout.write(f"{passed} passed, {failed} failed ({len(tests)} test(s))\n")
    return 0 if failed == 0 else 1


def _cmd_run(rest) -> int:
    if not rest:
        sys.stderr.write("usage: visilang run <file> [args]\n")
        return 2
    path, args = rest[0], rest[1:]
    source = _read_source(path)
    if source is None:
        return 2
    module_root = os.path.dirname(os.path.abspath(path)) or os.getcwd()
    try:
        result = program.run(source, entry="main", argv=list(args), module_root=module_root)
    except ProgramError as exc:
        sys.stderr.write(f"error in {path}:\n")
        _print_diag(exc.diagnostic)
        return 2
    for line in result.stdout:
        sys.stdout.write(line + "\n")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        _usage(sys.stderr)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-h", "--help", "help"):
        _usage()
        return 0
    if cmd in ("version", "--version"):
        sys.stdout.write(_VERSION + "\n")
        return 0
    if cmd == "new":
        return _cmd_new(rest)
    if cmd == "check":
        return _cmd_check(rest)
    if cmd == "build":
        return _cmd_build(rest)
    if cmd == "test":
        return _cmd_test(rest)
    if cmd == "run":
        return _cmd_run(rest)
    sys.stderr.write(f"visilang: unknown command '{cmd}'\n")
    _usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
