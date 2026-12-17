"""CLI entry for the VisiLang file-summariser example app (L1.5).

Runs the bundled VisiLang application in `apps/summariser/` over a file given on
the command line, prints the summary it produces, and follows the workbench
`0`/`2` exit discipline (0 = ok, 2 = any VisiLang/usage error). This is the
initial general-purpose CLI surface; it executes real VisiLang source via the
tree-walking interpreter rather than reimplementing the summary in Python.

Run it from the dev tree with:

    PYTHONPATH=src python -m relativity_kernel_dsl.program_cli <file>

Proposed `[project.scripts]` registration (left to the owner; NOT added here so
the inherited pyproject.toml stays byte-exact):

    visilang-summarise = "relativity_kernel_dsl.program_cli:main"

Packaging note: the `.vl` app sources must be included as package data for an
installed wheel to find them; in the source tree they resolve relative to this
module.
"""
from __future__ import annotations

import os
import sys

from . import program
from .program_errors import ProgramError

_APP_DIR = os.path.join(os.path.dirname(__file__), "apps", "summariser")
_ENTRY_FILE = os.path.join(_APP_DIR, "summarise.vl")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        sys.stderr.write("usage: visilang-summarise <file>\n")
        return 2
    path = argv[0]
    try:
        with open(_ENTRY_FILE, encoding="utf-8") as handle:
            entry_source = handle.read()
        result = program.run(entry_source, entry="main", argv=[path],
                              module_root=_APP_DIR)
    except ProgramError as exc:
        d = exc.diagnostic
        loc = f" (line {d.line})" if d.line is not None else ""
        sys.stderr.write(f"error [{d.code}]{loc}: {d.message}\n")
        return 2
    for line in result.stdout:
        sys.stdout.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
