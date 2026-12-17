"""Public facade for the VisiLang general-purpose 'program' profile (L1).

    from relativity_kernel_dsl import program
    result = program.run("fn main():\n    print(\"hi\")\n")
    result.stdout       # ('hi',)
    program.check(src)  # () or a tuple of ProgramDiagnostic

See `docs/L0_LANGUAGE_CORE.md` for scope and the L1 roadmap.
"""
from __future__ import annotations

from .program_errors import ProgramDiagnostic, ProgramError
from .program_interp import RunResult, check, check_program, run

__all__ = ("run", "check", "check_program", "RunResult", "ProgramError", "ProgramDiagnostic")
