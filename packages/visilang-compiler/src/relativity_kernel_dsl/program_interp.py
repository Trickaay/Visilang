"""Tree-walking CPU reference interpreter for the VisiLang 'program' profile (L1).

This is the audited gap identified in `docs/L0_LANGUAGE_CORE.md`: the kernel DSL
compiles only to GPU shaders, so ordinary host programs need a CPU execution
path. L1.1 is dynamically typed with *checked* operations — every operation
validates operand types and raises a structured `ProgramError` rather than
producing an undefined result. Evaluation order is deterministic and loops carry
a step budget so a program cannot hang the host.

Values: Python `int`, `float`, `bool`, `str`, `list`, record (`dict`), map
(`VLMap`), and `None`. `bool` is treated as a distinct type from `int`
(arithmetic on booleans is a type error). A record is a fixed-shape, immutable
collection with identifier field names; a map is a dynamic, mutable key->value
table with `int`/`str` keys, so the two are distinct runtime types. A function
value (`FuncValue`) is a first-class reference to a module function: it can be
bound, passed, stored, returned, and called indirectly. A tagged value
(`Tagged`) is a tag string plus a payload -- the runtime form of a tagged union
(sum type): Option, Result and shape-variant values are all tagged values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import program_ast as A
from . import program_io
from . import program_modules
from . import program_types
from .program_errors import ProgramDiagnostic, ProgramError, fail
from .program_parser import parse

_LOOP_STEP_BUDGET = 5_000_000
_BUILTIN_ARITY = {"print": None, "str": 1, "int": 1, "float": 1, "len": 1,
                  "range": 1, "push": 2, "assert": None,
                  "read_file": 1, "read_lines": 1, "split": 2, "join": 2, "trim": 1,
                  "upper": 1, "lower": 1, "substr": 3, "index_of": 2,
                  "replace": 3, "contains": 2,
                  "starts_with": 2, "ends_with": 2, "includes": 2,
                  "map_new": 0, "map_set": 3, "map_get": None, "map_has": 2,
                  "map_del": 2, "map_keys": 1, "map_values": 1, "map_items": 1,
                  "apply": 2,
                  "tagged": None, "tag_of": 1, "is_tag": 2, "untag": 1}  # None = variadic


class _ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


class _BreakSignal(Exception):
    def __init__(self, line):
        self.line = line


class _ContinueSignal(Exception):
    def __init__(self, line):
        self.line = line


@dataclass
class RunResult:
    value: object
    stdout: tuple = ()

    @property
    def stdout_text(self) -> str:
        return "".join(line + "\n" for line in self.stdout)


class VLMap:
    """A dynamic, mutable key->value table -- the 'map' value type.

    Distinct from a record: a record is a `dict` (fixed identifier fields,
    immutable), whereas a map carries runtime data under its own class so the
    two never alias as the same Python type. Keys are restricted to `int` and
    `str` (validated by the builtins); insertion order is preserved, which the
    language guarantees because it runs on Python >= 3.12."""
    __slots__ = ("data",)

    def __init__(self):
        self.data: dict = {}


class FuncValue:
    """A first-class function value: a reference to a module function that can be
    bound to a variable, passed as an argument, stored in a list/map/record,
    returned, and called indirectly. Program-profile functions are top-level and
    have no free local variables, so a function value carries no captured
    environment -- the wrapped `A.Func` already holds its module namespace
    (`home`), set at link time, for resolving its own internal calls."""
    __slots__ = ("func",)

    def __init__(self, func):
        self.func = func


class BuiltinValue:
    """A first-class *builtin* function value: a reference to a builtin by name
    (`let f = len`). Builtins have no `A.Func` body/params -- they are dispatched
    through `builtin()` -- so they cannot reuse `FuncValue`; this wraps the name
    and is called through the same `call_value` path as a `FuncValue`. The arity
    check lives in `builtin()`, so calling one with the wrong count is PRG005 just
    as a direct builtin call is."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class Tagged:
    """A tagged value: a tag string plus a payload (any value). The runtime form
    of a tagged union / sum type -- `Some(5)`, `None`, `Ok(v)`, `Err(msg)`,
    `Circle({radius: r})` are all tagged values. The tag discriminates variants
    (inspect with `tag_of`/`is_tag`); the payload holds a variant's data (extract
    with `untag`). A distinct runtime type so the tag is never confused with
    ordinary data and sum types have a first-class, checkable identity."""
    __slots__ = ("tag", "payload")

    def __init__(self, tag, payload):
        self.tag = tag
        self.payload = payload


def _is_int(x): return type(x) is int
def _is_float(x): return type(x) is float
def _is_num(x): return type(x) in (int, float)
def _is_str(x): return type(x) is str
def _is_bool(x): return type(x) is bool
def _is_list(x): return type(x) is list
def _is_record(x): return type(x) is dict
def _is_map(x): return type(x) is VLMap
def _is_key(x): return type(x) is int or type(x) is str   # valid map key types
def _is_func(x): return type(x) is FuncValue
def _is_builtin_value(x): return type(x) is BuiltinValue
def _is_callable(x): return type(x) is FuncValue or type(x) is BuiltinValue
def _is_tagged(x): return type(x) is Tagged


def _vl_value_eq(a, b) -> bool:
    """Value equality with VisiLang `==` category rules, but *total*: operands of
    different categories are simply unequal rather than a type error. Only
    primitives can be equal -- bool/bool, str/str, or num/num (int and float
    compare as numbers). bool stays distinct from int, so True is never equal to
    1. Used for list membership (`includes`), where a heterogeneous list must not
    crash the scan when an element's category differs from the sought value."""
    if _is_bool(a) and _is_bool(b):
        return a == b
    if _is_str(a) and _is_str(b):
        return a == b
    if _is_num(a) and _is_num(b):
        return a == b
    return False


def _vl_str(v) -> str:
    if type(v) is bool:
        return "true" if v else "false"
    if v is None:
        return "none"
    if type(v) is str:
        return v
    if type(v) is list:
        return "[" + ", ".join(_vl_str(e) for e in v) + "]"
    if type(v) is dict:
        return "{" + ", ".join(f"{k}: {_vl_str(val)}" for k, val in v.items()) + "}"
    if type(v) is VLMap:
        # Map keys render as values (quoted strings / bare ints) so a map is
        # visually distinct from a record, whose fields are bare identifiers.
        def _k(key):
            return f'"{key}"' if type(key) is str else str(key)
        return "{" + ", ".join(f"{_k(k)}: {_vl_str(val)}" for k, val in v.data.items()) + "}"
    if type(v) is FuncValue:
        return f"<function {v.func.name}>"
    if type(v) is BuiltinValue:
        return f"<builtin {v.name}>"
    if type(v) is Tagged:
        # Render like a variant constructor: `None` (no payload) or `Some(5)`.
        return v.tag if v.payload is None else f"{v.tag}({_vl_str(v.payload)})"
    return str(v)  # int / float


def _type_name(v) -> str:
    if type(v) is VLMap:
        return "map"
    if type(v) is FuncValue or type(v) is BuiltinValue:
        return "function"
    if type(v) is Tagged:
        return "tagged"
    return {bool: "bool", int: "int", float: "float", str: "str",
            list: "list", dict: "record", type(None): "none"}.get(type(v), type(v).__name__)


class _Scope:
    """A lexical scope frame. Blocks (function body, each if/else branch, and
    each loop-body iteration) get their own child frame; lookup walks outward.
    This makes `let` inside a loop a fresh binding per iteration rather than a
    redeclaration error, while still catching a genuine double-`let` in one
    frame."""
    __slots__ = ("vars", "parent", "home")

    def __init__(self, parent=None):
        self.vars: dict = {}
        self.parent = parent
        # Module function namespace for resolving calls; inherited from the
        # parent frame, set explicitly on a function's top frame in call().
        self.home = parent.home if parent is not None else None

    def _frame(self, name):
        s = self
        while s is not None:
            if name in s.vars:
                return s
            s = s.parent
        return None

    def has(self, name) -> bool:
        return self._frame(name) is not None

    def get(self, name):
        return self._frame(name).vars[name]  # callers check has() first

    def declare(self, name, value):
        self.vars[name] = value

    def assign(self, name, value):
        self._frame(name).vars[name] = value  # callers check has() first


class _Interp:
    def __init__(self, *, read_root=None, max_bytes=program_io.DEFAULT_MAX_READ_BYTES):
        self.out: list[str] = []
        self.steps = 0
        self.read_root = read_root
        self.max_bytes = max_bytes

    def call(self, func: A.Func, args: list):
        if len(args) != len(func.params):
            fail("PRG005", f"function '{func.name}' expects {len(func.params)} "
                 f"argument(s), got {len(args)}", func.line)
        scope = _Scope()
        scope.home = func.home    # resolve this function's calls in its own module
        for param, arg in zip(func.params, args):
            scope.declare(param, arg)
        try:
            self.exec_block(func.body, scope)
        except _ReturnSignal as r:
            return r.value
        except (_BreakSignal, _ContinueSignal) as sig:
            # Defensive: the static checker (PRG017) rejects this, but run() does
            # not require a prior check(), so guard against a stray loop signal.
            fail("PRG017", "'break'/'continue' outside a loop", sig.line)
        return None

    def call_value(self, callee, args, line):
        """Call any callable value: a user function (FuncValue) or a builtin
        referenced as a value (BuiltinValue). Both forms do their own arity
        check (call() / builtin()), so calling with the wrong count is PRG005.
        A non-callable value is PRG007."""
        if _is_func(callee):
            return self.call(callee.func, args)
        if _is_builtin_value(callee):
            return self.builtin(callee.name, args, line)
        fail("PRG007", f"cannot call a {_type_name(callee)} value (not a function)", line)

    def exec_block(self, stmts, scope):
        for s in stmts:
            self.exec_stmt(s, scope)

    def exec_stmt(self, s, scope):
        k = type(s)
        if k is A.Let:
            if s.name in scope.vars:
                fail("PRG006", f"name '{s.name}' is already declared", s.line)
            scope.declare(s.name, self.eval(s.value, scope))
        elif k is A.Assign:
            if not scope.has(s.name):
                fail("PRG002", f"cannot assign to undeclared name '{s.name}'", s.line)
            scope.assign(s.name, self.eval(s.value, scope))
        elif k is A.If:
            if self.eval_bool(s.cond, scope):
                self.exec_block(s.then_body, _Scope(scope))
            elif s.else_body:
                self.exec_block(s.else_body, _Scope(scope))
        elif k is A.While:
            while self.eval_bool(s.cond, scope):
                self.steps += 1
                if self.steps > _LOOP_STEP_BUDGET:
                    fail("PRG010", "loop step budget exceeded", s.line)
                try:
                    self.exec_block(s.body, _Scope(scope))
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
        elif k is A.ForIn:
            seq = self.eval(s.iterable, scope)
            if not _is_list(seq):
                fail("PRG003", f"'for' can only iterate a list, got {_type_name(seq)}", s.line)
            for item in seq:
                self.steps += 1
                if self.steps > _LOOP_STEP_BUDGET:
                    fail("PRG010", "loop step budget exceeded", s.line)
                child = _Scope(scope)
                child.declare(s.var, item)
                try:
                    self.exec_block(s.body, child)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
        elif k is A.Match:
            v = self.eval(s.scrutinee, scope)
            if not _is_tagged(v):
                fail("PRG003", f"match requires a tagged value, got {_type_name(v)}", s.line)
            for arm in s.arms:
                if arm.tag == v.tag:
                    arm_scope = _Scope(scope)
                    if arm.binder is not None:
                        arm_scope.declare(arm.binder, v.payload)
                    self.exec_block(arm.body, arm_scope)
                    return
            if s.default is not None:
                self.exec_block(s.default, _Scope(scope))
                return
            fail("PRG019", f"no match arm for tag {v.tag!r}", s.line)
        elif k is A.Break:
            raise _BreakSignal(s.line)
        elif k is A.Continue:
            raise _ContinueSignal(s.line)
        elif k is A.Return:
            raise _ReturnSignal(self.eval(s.value, scope) if s.value is not None else None)
        elif k is A.ExprStmt:
            self.eval(s.value, scope)
        else:  # pragma: no cover - defensive
            fail("PRG001", f"unknown statement node {k.__name__}", getattr(s, "line", None))

    def eval_bool(self, expr, scope):
        v = self.eval(expr, scope)
        if not _is_bool(v):
            fail("PRG003", f"condition must be bool, got {_type_name(v)}", getattr(expr, "line", None))
        return v

    def eval(self, e, scope):
        k = type(e)
        if k is A.Lit:
            return e.value
        if k is A.Name:
            if scope.has(e.ident):
                return scope.get(e.ident)
            ns = scope.home or {}
            if e.ident in ns:
                return FuncValue(ns[e.ident])   # a module function used as a value
            if e.ident in _BUILTIN_ARITY:
                return BuiltinValue(e.ident)    # a builtin used as a value (let f = len)
            fail("PRG002", f"unknown name '{e.ident}'", e.line)
        if k is A.UnaryOp:
            return self.eval_unary(e, scope)
        if k is A.BinOp:
            return self.eval_binop(e, scope)
        if k is A.Call:
            return self.eval_call(e, scope)
        if k is A.CallExpr:
            callee = self.eval(e.callee, scope)
            args = [self.eval(a, scope) for a in e.args]
            return self.call_value(callee, args, e.line)
        if k is A.ListLit:
            return [self.eval(el, scope) for el in e.elements]
        if k is A.RecordLit:
            rec: dict = {}
            for nm, val_expr in e.fields:
                if nm in rec:
                    fail("PRG006", f"duplicate field '{nm}' in record", e.line)
                rec[nm] = self.eval(val_expr, scope)
            return rec
        if k is A.Index:
            base = self.eval(e.base, scope)
            idx = self.eval(e.index, scope)
            if _is_list(base) or _is_str(base):
                if not _is_int(idx):
                    fail("PRG003", f"index must be int, got {_type_name(idx)}", e.line)
                if idx < 0 or idx >= len(base):
                    fail("PRG011", f"index {idx} out of range for length {len(base)}", e.line)
                return base[idx]
            if _is_map(base):
                # m[k] is sugar for a strict map_get: a missing key is PRG018
                if not _is_key(idx):
                    fail("PRG003", f"map key must be int or str, got {_type_name(idx)}", e.line)
                if idx in base.data:
                    return base.data[idx]
                fail("PRG018", f"map has no key {idx!r}", e.line)
            fail("PRG003", f"cannot index {_type_name(base)}", e.line)
        if k is A.Field:
            base = self.eval(e.base, scope)
            if not _is_record(base):
                fail("PRG003", f"cannot read field '{e.name}' of {_type_name(base)}", e.line)
            if e.name not in base:
                fail("PRG012", f"record has no field '{e.name}'", e.line)
            return base[e.name]
        fail("PRG001", f"unknown expression node {k.__name__}", getattr(e, "line", None))  # pragma: no cover

    def eval_unary(self, e, scope):
        if e.op == "not":
            v = self.eval(e.operand, scope)
            if not _is_bool(v):
                fail("PRG003", f"'not' requires bool, got {_type_name(v)}", e.line)
            return not v
        # "-"
        v = self.eval(e.operand, scope)
        if not _is_num(v):
            fail("PRG003", f"unary '-' requires a number, got {_type_name(v)}", e.line)
        return -v

    def eval_binop(self, e, scope):
        op = e.op
        if op in ("and", "or"):
            left = self.eval(e.left, scope)
            if not _is_bool(left):
                fail("PRG003", f"'{op}' requires bool operands, got {_type_name(left)}", e.line)
            if op == "and" and not left:
                return False
            if op == "or" and left:
                return True
            right = self.eval(e.right, scope)
            if not _is_bool(right):
                fail("PRG003", f"'{op}' requires bool operands, got {_type_name(right)}", e.line)
            return right

        l = self.eval(e.left, scope)
        r = self.eval(e.right, scope)

        if op == "+":
            if _is_str(l) and _is_str(r):
                return l + r
            if _is_num(l) and _is_num(r):
                return l + r
            fail("PRG003", f"'+' cannot combine {_type_name(l)} and {_type_name(r)}", e.line)
        if op in ("-", "*"):
            if _is_num(l) and _is_num(r):
                return l - r if op == "-" else l * r
            fail("PRG003", f"'{op}' requires numbers, got {_type_name(l)} and {_type_name(r)}", e.line)
        if op == "/":
            if _is_num(l) and _is_num(r):
                if r == 0:
                    fail("PRG004", "division by zero", e.line)
                return l / r
            fail("PRG003", f"'/' requires numbers, got {_type_name(l)} and {_type_name(r)}", e.line)
        if op == "%":
            if _is_int(l) and _is_int(r):
                if r == 0:
                    fail("PRG004", "modulo by zero", e.line)
                return l % r
            fail("PRG003", f"'%' requires integers, got {_type_name(l)} and {_type_name(r)}", e.line)
        if op in ("==", "!="):
            same = (_is_bool(l) and _is_bool(r)) or (_is_str(l) and _is_str(r)) or (_is_num(l) and _is_num(r))
            if not same:
                fail("PRG003", f"cannot compare {_type_name(l)} and {_type_name(r)} with '{op}'", e.line)
            return (l == r) if op == "==" else (l != r)
        if op in ("<", "<=", ">", ">="):
            if (_is_num(l) and _is_num(r)) or (_is_str(l) and _is_str(r)):
                if op == "<":
                    return l < r
                if op == "<=":
                    return l <= r
                if op == ">":
                    return l > r
                return l >= r
            fail("PRG003", f"'{op}' requires two numbers or two strings, got {_type_name(l)} and {_type_name(r)}", e.line)
        fail("PRG001", f"unknown operator '{op}'", e.line)  # pragma: no cover

    def eval_call(self, e, scope):
        args = [self.eval(a, scope) for a in e.args]
        # A bound variable takes precedence (lexical scoping): if it holds a
        # function value this is an indirect call; otherwise calling it is an
        # error. Builtins and module functions are never in variable scope, so
        # ordinary calls are unaffected.
        if scope.has(e.func):
            callee = scope.get(e.func)
            if _is_callable(callee):
                return self.call_value(callee, args, e.line)
            fail("PRG007", f"'{e.func}' is not a function, it is {_type_name(callee)}", e.line)
        ns = scope.home or {}
        if e.func in ns:
            return self.call(ns[e.func], args)
        if e.func in _BUILTIN_ARITY:
            return self.builtin(e.func, args, e.line)
        fail("PRG002", f"unknown function '{e.func}'", e.line)

    def builtin(self, name, args, line):
        arity = _BUILTIN_ARITY[name]
        if arity is not None and len(args) != arity:
            fail("PRG005", f"builtin '{name}' expects {arity} argument(s), got {len(args)}", line)
        if name == "print":
            self.out.append(" ".join(_vl_str(a) for a in args))
            return None
        if name == "push":
            xs, value = args
            if not _is_list(xs):
                fail("PRG003", f"push() requires a list as its first argument, got {_type_name(xs)}", line)
            xs.append(value)
            return None
        if name == "split":
            s, sep = args
            if not _is_str(s) or not _is_str(sep):
                fail("PRG003", f"split() requires two strings, got {_type_name(s)} and {_type_name(sep)}", line)
            if sep == "":
                fail("PRG003", "split() separator must be non-empty", line)
            return s.split(sep)
        if name == "join":
            xs, sep = args
            if not _is_list(xs) or not _is_str(sep):
                fail("PRG003", f"join() requires (list, string), got {_type_name(xs)} and {_type_name(sep)}", line)
            for item in xs:
                if not _is_str(item):
                    fail("PRG003", f"join() requires all list items to be strings, got {_type_name(item)}", line)
            return sep.join(xs)
        if name == "substr":
            s, start, length = args
            if not _is_str(s):
                fail("PRG003", f"substr() requires a string, got {_type_name(s)}", line)
            if not _is_int(start) or not _is_int(length):
                fail("PRG003", "substr() start and length must be ints", line)
            if start < 0 or start > len(s):
                fail("PRG011", f"substr() start {start} out of range for length {len(s)}", line)
            if length < 0:
                fail("PRG003", "substr() length must be non-negative", line)
            return s[start:start + length]
        if name == "index_of":
            s, sub = args
            if not _is_str(s) or not _is_str(sub):
                fail("PRG003", f"index_of() requires two strings, got {_type_name(s)} and {_type_name(sub)}", line)
            return s.find(sub)
        if name == "replace":
            s, old, new = args
            if not _is_str(s) or not _is_str(old) or not _is_str(new):
                fail("PRG003", "replace() requires three strings", line)
            if old == "":
                fail("PRG003", "replace() pattern must be non-empty", line)
            return s.replace(old, new)
        if name == "contains":
            s, sub = args
            if not _is_str(s) or not _is_str(sub):
                fail("PRG003", f"contains() requires two strings, got {_type_name(s)} and {_type_name(sub)}", line)
            return sub in s
        if name == "starts_with":
            s, prefix = args
            if not _is_str(s) or not _is_str(prefix):
                fail("PRG003", f"starts_with() requires two strings, got {_type_name(s)} and {_type_name(prefix)}", line)
            return s.startswith(prefix)
        if name == "ends_with":
            s, suffix = args
            if not _is_str(s) or not _is_str(suffix):
                fail("PRG003", f"ends_with() requires two strings, got {_type_name(s)} and {_type_name(suffix)}", line)
            return s.endswith(suffix)
        if name == "includes":
            xs, x = args
            if not _is_list(xs):
                fail("PRG003", f"includes() requires a list as its first argument, got {_type_name(xs)}", line)
            return any(_vl_value_eq(item, x) for item in xs)
        if name == "assert":
            if len(args) not in (1, 2):
                fail("PRG005", f"assert() expects 1 or 2 argument(s), got {len(args)}", line)
            cond = args[0]
            if not _is_bool(cond):
                fail("PRG003", f"assert() requires a bool condition, got {_type_name(cond)}", line)
            if len(args) == 2 and not _is_str(args[1]):
                fail("PRG003", f"assert() message must be a string, got {_type_name(args[1])}", line)
            if not cond:
                fail("PRG016", args[1] if len(args) == 2 else "assertion failed", line)
            return None
        if name == "map_new":
            return VLMap()
        if name == "map_set":
            m, key, value = args
            if not _is_map(m):
                fail("PRG003", f"map_set() requires a map as its first argument, got {_type_name(m)}", line)
            if not _is_key(key):
                fail("PRG003", f"map key must be int or str, got {_type_name(key)}", line)
            m.data[key] = value
            return None
        if name == "map_get":
            if len(args) not in (2, 3):
                fail("PRG005", f"map_get() expects 2 or 3 argument(s), got {len(args)}", line)
            m, key = args[0], args[1]
            if not _is_map(m):
                fail("PRG003", f"map_get() requires a map as its first argument, got {_type_name(m)}", line)
            if not _is_key(key):
                fail("PRG003", f"map key must be int or str, got {_type_name(key)}", line)
            if key in m.data:
                return m.data[key]
            if len(args) == 3:
                return args[2]
            fail("PRG018", f"map has no key {key!r}", line)
        if name == "map_has":
            m, key = args
            if not _is_map(m):
                fail("PRG003", f"map_has() requires a map as its first argument, got {_type_name(m)}", line)
            if not _is_key(key):
                fail("PRG003", f"map key must be int or str, got {_type_name(key)}", line)
            return key in m.data
        if name == "map_del":
            m, key = args
            if not _is_map(m):
                fail("PRG003", f"map_del() requires a map as its first argument, got {_type_name(m)}", line)
            if not _is_key(key):
                fail("PRG003", f"map key must be int or str, got {_type_name(key)}", line)
            if key in m.data:
                del m.data[key]
                return True
            return False
        if name == "map_keys":
            m = args[0]
            if not _is_map(m):
                fail("PRG003", f"map_keys() requires a map, got {_type_name(m)}", line)
            return list(m.data.keys())
        if name == "map_values":
            m = args[0]
            if not _is_map(m):
                fail("PRG003", f"map_values() requires a map, got {_type_name(m)}", line)
            return list(m.data.values())
        if name == "map_items":
            m = args[0]
            if not _is_map(m):
                fail("PRG003", f"map_items() requires a map, got {_type_name(m)}", line)
            # each item is a record {key, value} (insertion order); records give
            # readable .key/.value access -- the language has no tuple type
            return [{"key": k, "value": v} for k, v in m.data.items()]
        if name == "apply":
            f, call_args = args
            if not _is_callable(f):
                fail("PRG007", f"apply() requires a function as its first argument, got {_type_name(f)}", line)
            if not _is_list(call_args):
                fail("PRG003", f"apply() requires a list of arguments, got {_type_name(call_args)}", line)
            return self.call_value(f, list(call_args), line)
        if name == "tagged":
            if len(args) not in (1, 2):
                fail("PRG005", f"tagged() expects 1 or 2 argument(s), got {len(args)}", line)
            tag = args[0]
            if not _is_str(tag):
                fail("PRG003", f"tagged() tag must be a string, got {_type_name(tag)}", line)
            return Tagged(tag, args[1] if len(args) == 2 else None)
        if name == "tag_of":
            v = args[0]
            if not _is_tagged(v):
                fail("PRG003", f"tag_of() requires a tagged value, got {_type_name(v)}", line)
            return v.tag
        if name == "is_tag":
            v, tag = args
            if not _is_tagged(v):
                fail("PRG003", f"is_tag() requires a tagged value, got {_type_name(v)}", line)
            if not _is_str(tag):
                fail("PRG003", f"is_tag() tag must be a string, got {_type_name(tag)}", line)
            return v.tag == tag
        if name == "untag":
            v = args[0]
            if not _is_tagged(v):
                fail("PRG003", f"untag() requires a tagged value, got {_type_name(v)}", line)
            return v.payload
        (x,) = args
        if name == "str":
            return _vl_str(x)
        if name == "range":
            if not _is_int(x):
                fail("PRG003", f"range() requires an int, got {_type_name(x)}", line)
            if x > _LOOP_STEP_BUDGET:
                fail("PRG010", "range() size exceeds budget", line)
            return list(range(x)) if x > 0 else []
        if name == "len":
            if _is_str(x) or _is_list(x):
                return len(x)
            if _is_map(x):
                return len(x.data)
            fail("PRG003", f"len() requires a string, list or map, got {_type_name(x)}", line)
        if name == "trim":
            if not _is_str(x):
                fail("PRG003", f"trim() requires a string, got {_type_name(x)}", line)
            return x.strip()
        if name == "upper":
            if not _is_str(x):
                fail("PRG003", f"upper() requires a string, got {_type_name(x)}", line)
            return x.upper()
        if name == "lower":
            if not _is_str(x):
                fail("PRG003", f"lower() requires a string, got {_type_name(x)}", line)
            return x.lower()
        if name == "read_file":
            return program_io.read_text(x, line, read_root=self.read_root, max_bytes=self.max_bytes)
        if name == "read_lines":
            return program_io.read_lines(x, line, read_root=self.read_root, max_bytes=self.max_bytes)
        if name == "int":
            if _is_int(x):
                return x
            if _is_float(x):
                return int(x)
            if _is_str(x):
                try:
                    return int(x.strip())
                except ValueError:
                    fail("PRG009", f"int() cannot convert {x!r}", line)
            fail("PRG003", f"int() cannot convert {_type_name(x)}", line)
        if name == "float":
            if _is_num(x):
                return float(x)
            if _is_str(x):
                try:
                    return float(x.strip())
                except ValueError:
                    fail("PRG009", f"float() cannot convert {x!r}", line)
            fail("PRG003", f"float() cannot convert {_type_name(x)}", line)


def run(source: str, *, entry: str = "main", argv: list | None = None,
        read_root=None, max_read_bytes=program_io.DEFAULT_MAX_READ_BYTES,
        modules=None, module_root=None) -> RunResult:
    """Parse, link and execute `source`, calling `entry` (default `main`). argv,
    if given, is passed as the entry function's arguments (strings).

    `read_root`, if set, confines read_file/read_lines to that directory (paths
    are resolved and checked for containment); `max_read_bytes` caps file size.
    `modules` (name -> source) or `module_root` (a directory of `<name>.vl`
    files) supplies imported modules; omit both for single-module programs.
    """
    main_mod = program_modules.link(source, modules=modules, module_root=module_root)
    if entry not in main_mod.funcs:
        fail("PRG008", f"missing entry function '{entry}'")
    interp = _Interp(read_root=read_root, max_bytes=max_read_bytes)
    value = interp.call(main_mod.funcs[entry], list(argv or []))
    return RunResult(value=value, stdout=tuple(interp.out))


# ---- static check (no execution) ----

def _collect_decls(stmts, declared: set):
    for s in stmts:
        if type(s) is A.Let:
            declared.add(s.name)
        elif type(s) is A.If:
            _collect_decls(s.then_body, declared)
            _collect_decls(s.else_body, declared)
        elif type(s) is A.While:
            _collect_decls(s.body, declared)
        elif type(s) is A.ForIn:
            declared.add(s.var)
            _collect_decls(s.body, declared)
        elif type(s) is A.Match:
            for arm in s.arms:
                if arm.binder is not None:
                    declared.add(arm.binder)
                _collect_decls(arm.body, declared)
            if s.default is not None:
                _collect_decls(s.default, declared)


def _check_expr(e, declared, funcs, diags):
    k = type(e)
    if k is A.Name:
        # A name is valid if it is a declared variable, a (module/imported)
        # function referenced as a first-class value, OR a builtin referenced as
        # a value (`let f = len`).
        if e.ident not in declared and e.ident not in funcs and e.ident not in _BUILTIN_ARITY:
            diags.append(ProgramDiagnostic("PRG002", f"unknown name '{e.ident}'", e.line))
    elif k is A.UnaryOp:
        _check_expr(e.operand, declared, funcs, diags)
    elif k is A.BinOp:
        _check_expr(e.left, declared, funcs, diags)
        _check_expr(e.right, declared, funcs, diags)
    elif k is A.Call:
        if e.func in declared:
            pass                            # indirect call through a bound variable (function value); arity unchecked here
        elif e.func in funcs:
            target = funcs[e.func]
            if target is not None:          # None = imported name; arity not checkable here
                want = len(target.params)
                if len(e.args) != want:
                    diags.append(ProgramDiagnostic("PRG005", f"function '{e.func}' expects {want} argument(s), got {len(e.args)}", e.line))
        elif e.func in _BUILTIN_ARITY:
            arity = _BUILTIN_ARITY[e.func]
            if arity is not None and len(e.args) != arity:
                diags.append(ProgramDiagnostic("PRG005", f"builtin '{e.func}' expects {arity} argument(s), got {len(e.args)}", e.line))
        else:
            diags.append(ProgramDiagnostic("PRG002", f"unknown function '{e.func}'", e.line))
        for a in e.args:
            _check_expr(a, declared, funcs, diags)
    elif k is A.CallExpr:
        _check_expr(e.callee, declared, funcs, diags)   # callee is an expression; arity unknown here
        for a in e.args:
            _check_expr(a, declared, funcs, diags)
    elif k is A.ListLit:
        for el in e.elements:
            _check_expr(el, declared, funcs, diags)
    elif k is A.RecordLit:
        seen: set = set()
        for nm, val_expr in e.fields:
            if nm in seen:
                diags.append(ProgramDiagnostic("PRG006", f"duplicate field '{nm}' in record", e.line))
            seen.add(nm)
            _check_expr(val_expr, declared, funcs, diags)
    elif k is A.Index:
        _check_expr(e.base, declared, funcs, diags)
        _check_expr(e.index, declared, funcs, diags)
    elif k is A.Field:
        _check_expr(e.base, declared, funcs, diags)


def _check_stmts(stmts, declared, funcs, diags, in_loop=False):
    for s in stmts:
        k = type(s)
        if k is A.Let:
            _check_expr(s.value, declared, funcs, diags)
        elif k is A.Assign:
            if s.name not in declared:
                diags.append(ProgramDiagnostic("PRG002", f"cannot assign to undeclared name '{s.name}'", s.line))
            _check_expr(s.value, declared, funcs, diags)
        elif k is A.If:
            _check_expr(s.cond, declared, funcs, diags)
            _check_stmts(s.then_body, declared, funcs, diags, in_loop)
            _check_stmts(s.else_body, declared, funcs, diags, in_loop)
        elif k is A.While:
            _check_expr(s.cond, declared, funcs, diags)
            _check_stmts(s.body, declared, funcs, diags, True)
        elif k is A.ForIn:
            _check_expr(s.iterable, declared, funcs, diags)
            _check_stmts(s.body, declared, funcs, diags, True)
        elif k is A.Match:
            _check_expr(s.scrutinee, declared, funcs, diags)
            for arm in s.arms:
                _check_stmts(arm.body, declared, funcs, diags, in_loop)
            if s.default is not None:
                _check_stmts(s.default, declared, funcs, diags, in_loop)
        elif k is A.Break or k is A.Continue:
            if not in_loop:
                kw = "break" if k is A.Break else "continue"
                diags.append(ProgramDiagnostic("PRG017", f"'{kw}' used outside a loop", s.line))
        elif k is A.Return:
            if s.value is not None:
                _check_expr(s.value, declared, funcs, diags)
        elif k is A.ExprStmt:
            _check_expr(s.value, declared, funcs, diags)


def check(source: str) -> tuple:
    """Parse and statically check `source` without executing it. Returns a tuple
    of ProgramDiagnostic (empty = no static errors found). Catches syntax,
    unknown names/functions, duplicate declarations and arity mismatches, plus a
    conservative static type pass (PRG015) that flags only definite type errors
    (all operands statically known and incompatible) and never rejects a valid
    program; it is not full type inference. Single-module: imported names are
    known callables but their definitions/returns are unknown here."""
    try:
        prog = parse(source)
    except ProgramError as exc:
        return (exc.diagnostic,)
    return check_program(prog)


def check_program(prog, imported_types=None) -> tuple:
    """Statically check an already-parsed Program (see `check`). Separated so a
    whole-program builder can validate each linked module without re-parsing.

    `imported_types` (name -> TypeDecl) supplies the sum types this module imports
    from other modules, resolved by the linker. When it is None (a single module
    checked in isolation, with no linker), an imported type's variants are unknown,
    so `match` arms that might name them are not flagged -- those checks defer to
    the whole-program build, exactly as an imported function's arity does."""
    diags: list = []
    funcs: dict = {}
    for f in prog.funcs:
        if f.name in funcs:
            diags.append(ProgramDiagnostic("PRG006", f"function '{f.name}' is declared more than once", f.line))
        else:
            funcs[f.name] = f
    # Imported names are known callables but their definitions live in another
    # module; record them as None so calls don't look unknown (arity unchecked).
    for imp in prog.imports:
        for nm in imp.names:
            funcs.setdefault(nm, None)
    for f in prog.funcs:
        if len(set(f.params)) != len(f.params):
            diags.append(ProgramDiagnostic("PRG006", f"function '{f.name}' has duplicate parameter names", f.line))
        declared = set(f.params)
        _collect_decls(f.body, declared)
        _check_stmts(f.body, declared, funcs, diags)
    # Conservative static type pass (sound: flags only definite type errors).
    diags.extend(program_types.type_check(prog, funcs, imported_types))
    return tuple(diags)


__all__ = ("RunResult", "run", "check", "check_program")
