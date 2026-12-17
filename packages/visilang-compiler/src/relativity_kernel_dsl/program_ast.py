"""AST for the VisiLang general-purpose 'program' profile (L1).

A small, source-located program/control representation introduced because the
existing `.rfrk` kernel AST (`ast_nodes.py`) targets GPU numerical kernels only
(no strings, no while, no general calls) and lowers exclusively to GLSL — see
`docs/L0_LANGUAGE_CORE.md`. Every node carries a source line for diagnostics.
This representation is executed by `program_interp.py` (tree-walking CPU
reference). It does not replace or fork the kernel compiler.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---- expressions ----

@dataclass
class Lit:
    value: object          # int | float | str | bool
    line: int


@dataclass
class Name:
    ident: str
    line: int


@dataclass
class BinOp:
    op: str                # + - * / %  == != < <= > >=  and or
    left: object
    right: object
    line: int


@dataclass
class UnaryOp:
    op: str                # - not
    operand: object
    line: int


@dataclass
class Call:
    func: str              # a NAME call: builtin, module function, or a variable holding a function value
    args: list
    line: int


@dataclass
class CallExpr:
    callee: object         # an EXPRESSION call: the callee evaluates to a function value, e.g. fs[0](3)
    args: list
    line: int


@dataclass
class ListLit:
    elements: list
    line: int


@dataclass
class RecordLit:
    fields: list          # list[tuple[str, expr]], source order
    line: int


@dataclass
class Index:
    base: object
    index: object
    line: int


@dataclass
class Field:
    base: object
    name: str
    line: int


# ---- statements ----

@dataclass
class Let:
    name: str
    value: object
    line: int


@dataclass
class Assign:
    name: str
    value: object
    line: int


@dataclass
class If:
    cond: object
    then_body: list
    else_body: list        # possibly empty
    line: int


@dataclass
class While:
    cond: object
    body: list
    line: int


@dataclass
class ForIn:
    var: str
    iterable: object
    body: list
    line: int


@dataclass
class Break:
    line: int


@dataclass
class Continue:
    line: int


@dataclass
class MatchArm:
    tag: str               # a declared variant name (the wildcard '_' is held in Match.default)
    body: list             # block of statements
    line: int
    binder: str = None     # optional payload binder: `Circle(r):` binds r = untag(scrutinee)
                           # in the arm body scope; None when the arm is written `Circle:`


@dataclass
class Match:
    scrutinee: object      # expression; must evaluate to a tagged value at run time
    arms: list             # list[MatchArm], source order
    default: list          # the '_' arm's block, or None
    line: int


@dataclass
class Return:
    value: object          # expression or None
    line: int


@dataclass
class ExprStmt:
    value: object
    line: int


# ---- top level ----

@dataclass
class TypeDecl:
    name: str              # the sum-type name, e.g. Shape
    variants: list         # list[str] of variant tag names, source order
    line: int
    exported: bool = False  # `export type` -- importable by another module


@dataclass
class Import:
    module: str            # module name (a bare identifier)
    names: list            # list[str] of exported names to bind locally
    line: int


@dataclass
class Func:
    name: str
    params: list           # list[str]
    body: list
    line: int
    exported: bool = False
    # Resolution namespace (name -> Func) of the module this function is defined
    # in; set during linking (program_modules.link). Left None for an unlinked
    # single-module parse until run()/link() populates it.
    home: object = None
    # Optional type annotations (L3.13). `param_types` maps a parameter name to
    # its declared type name; `return_type` is the `-> T` type name or None.
    # Erased at run time (the interpreter reads only `params`); the static type
    # pass uses them to seed known parameter types and check returns/call sites.
    param_types: object = None   # dict[str, str] or None
    return_type: object = None   # str or None


@dataclass
class Program:
    funcs: list                              # list[Func]
    imports: list = field(default_factory=list)  # list[Import]
    types: list = field(default_factory=list)    # list[TypeDecl]


__all__ = (
    "Lit", "Name", "BinOp", "UnaryOp", "Call", "CallExpr", "ListLit", "RecordLit", "Index", "Field",
    "Let", "Assign", "If", "While", "ForIn", "Break", "Continue", "MatchArm", "Match", "Return", "ExprStmt",
    "Import", "TypeDecl", "Func", "Program",
)
