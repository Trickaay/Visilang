"""Structured diagnostics for the VisiLang general-purpose 'program' profile (L1).

Mirrors the structured-diagnostic discipline used elsewhere in this package
(code + message + optional source line), so the program profile fails with the
same deliberate, inspectable errors the rest of VisiLang uses rather than raw
Python exceptions. Diagnostic codes:

  PRG001  syntax / parse error
  PRG002  unknown name (variable or function)
  PRG003  type error (operation on incompatible value types)
  PRG004  division or modulo by zero
  PRG005  wrong number of arguments
  PRG006  redeclared name in the same scope
  PRG007  not callable / misuse of a builtin
  PRG008  missing entry function
  PRG009  value conversion failure
  PRG010  loop step / size budget exceeded
  PRG011  index out of range
  PRG012  record has no such field
  PRG013  file I/O error (not found / not a file / too large / decode / outside root)
  PRG014  module/import error (module not found / name not exported / name conflict)
  PRG015  static type error (operands statically known and incompatible)
  PRG016  assertion failed (assert() condition was false)
  PRG017  'break' or 'continue' used outside a loop
  PRG018  map has no such key (strict map_get on a missing key)
  PRG019  no matching match-arm for a tagged value's tag (and no '_' default)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProgramDiagnostic:
    code: str
    message: str
    line: int | None = None

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "line": self.line}

    def render(self) -> str:
        where = f"line {self.line}: " if self.line is not None else ""
        return f"{self.code}: {where}{self.message}"


class ProgramError(ValueError):
    """A VisiLang program failed deliberately with a structured diagnostic."""

    def __init__(self, diagnostic: ProgramDiagnostic):
        if type(diagnostic) is not ProgramDiagnostic:
            raise TypeError("ProgramError requires an exact ProgramDiagnostic")
        self.diagnostic = diagnostic
        super().__init__(diagnostic.render())


def fail(code: str, message: str, line: int | None = None):
    raise ProgramError(ProgramDiagnostic(code, message, line))


__all__ = ("ProgramDiagnostic", "ProgramError", "fail")
