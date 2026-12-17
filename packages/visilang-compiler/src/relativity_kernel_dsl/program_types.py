"""Conservative static type pass for the 'program' profile (L2).

Sound by construction: it flags a type error (code PRG015) only when every
relevant operand type is statically *known* and definitely incompatible, and
never a "maybe". Anything it cannot infer is `unknown` (Python None) and
suppresses flagging, so the pass never rejects a valid program -- it strengthens
`check()` without false positives.

It is deliberately NOT full type inference:
  * function parameters are untyped (unknown) -- there are no annotations;
  * list elements and record fields are not tracked (indexing a list / reading a
    field yields unknown);
  * calls into imported modules are unknown.
Local function return types ARE inferred, via a small fixpoint, so a call to a
function that provably always returns one concrete type is typed as that type.
A concrete return type is assigned only when every return provably yields the
same concrete type, so a multi-type function stays unknown (no false positive).
"""
from __future__ import annotations

from . import program_ast as A
from .program_errors import ProgramDiagnostic

INT, FLOAT, BOOL, STR, LIST, RECORD, MAP, TAGGED, NONE = "int", "float", "bool", "str", "list", "record", "map", "tagged", "none"
_NUM = (INT, FLOAT)
_KEY = (INT, STR)                    # a map key is statically an int or a str

# Type-annotation surface names -> internal category. A declared sum-type name
# resolves to TAGGED (the checker does not distinguish one sum type from another
# at the category level; a match still infers the specific type from its arms).
_BUILTIN_ANNOT = {
    "int": INT, "float": FLOAT, "bool": BOOL, "str": STR,
    "list": LIST, "map": MAP, "record": RECORD,
}


def _annot_compatible(actual_cat, declared_cat) -> bool:
    """Is a value of `actual_cat` acceptable where `declared_cat` is declared?
    Equal categories match; an int is accepted where a float is declared (numeric
    widening). Everything else is a definite mismatch. Used only when both the
    actual and declared categories are known, so it never rejects a 'maybe'."""
    if actual_cat == declared_cat:
        return True
    if declared_cat == FLOAT and actual_cat == INT:
        return True
    return False

# builtin -> return type (None value = result type is genuinely unknown, e.g. a
# map value, which is not tracked -- membership still marks it as a builtin).
_BUILTIN_RET = {
    "print": NONE, "str": STR, "int": INT, "float": FLOAT, "len": INT,
    "range": LIST, "push": NONE, "split": LIST, "join": STR, "trim": STR,
    "read_file": STR, "read_lines": LIST, "assert": NONE,
    "upper": STR, "lower": STR, "substr": STR, "index_of": INT,
    "replace": STR, "contains": BOOL,
    "starts_with": BOOL, "ends_with": BOOL, "includes": BOOL,
    "map_new": MAP, "map_set": NONE, "map_get": None, "map_has": BOOL,
    "map_del": BOOL, "map_keys": LIST, "map_values": LIST, "map_items": LIST,
    "apply": None,                   # result depends on the applied function
    "tagged": TAGGED, "tag_of": STR, "is_tag": BOOL, "untag": None,  # payload untracked
}
# builtin -> per-positional-arg acceptable type tuples (None = any)
_BUILTIN_ARG = {
    "len": [(STR, LIST, MAP)], "trim": [(STR,)], "split": [(STR,), (STR,)],
    "join": [(LIST,), (STR,)], "range": [(INT,)], "push": [(LIST,), None],
    "int": [(INT, FLOAT, STR)], "float": [(INT, FLOAT, STR)], "str": [None],
    "read_file": [(STR,)], "read_lines": [(STR,)], "assert": [(BOOL,), (STR,)],
    "upper": [(STR,)], "lower": [(STR,)], "substr": [(STR,), (INT,), (INT,)],
    "index_of": [(STR,), (STR,)], "replace": [(STR,), (STR,), (STR,)],
    "contains": [(STR,), (STR,)],
    "starts_with": [(STR,), (STR,)], "ends_with": [(STR,), (STR,)],
    "includes": [(LIST,), None],
    "map_set": [(MAP,), _KEY, None], "map_get": [(MAP,), _KEY],
    "map_has": [(MAP,), _KEY], "map_del": [(MAP,), _KEY], "map_keys": [(MAP,)],
    "map_values": [(MAP,)], "map_items": [(MAP,)],
    "apply": [None, (LIST,)],
    "tagged": [(STR,), None], "tag_of": [(TAGGED,)], "is_tag": [(TAGGED,), (STR,)],
    "untag": [(TAGGED,)],
}


def _summarize(returns):
    """Collapse the inferred types of a function's `return`s into one return
    type: a concrete type only if every return agrees on it, else unknown."""
    if not returns:
        return NONE                      # no return statement -> returns none
    s = set(returns)
    return next(iter(s)) if len(s) == 1 else None


def _cat(t):
    """Category of a type: a structural record ('record', fields) collapses to
    'record'; anything else is its own category (or None for unknown). Record
    types are structural because records are immutable in this profile, so their
    field set and field types are stable once constructed."""
    return t[0] if isinstance(t, tuple) else t


def _display(t):
    return "unknown" if t is None else ("record" if isinstance(t, tuple) else t)


class _TC:
    def __init__(self, funcs, ret, variant_to_type=None, type_variants=None, opaque_imports=False):
        self.funcs = funcs               # name -> Func (local) or None (imported)
        self.ret = ret                   # name -> inferred return type or None
        self.variant_to_type = variant_to_type or {}   # variant tag -> declaring type name
        self.type_variants = type_variants or {}       # type name -> list of variant tags
        self.opaque_imports = opaque_imports            # module imports unresolved names (isolated check)
        self.diags: list = []
        self.emit = True                 # False during return-type inference
        self.declared_ret = None         # resolved `-> T` category of the function being walked

    def err(self, msg, line):
        if self.emit:
            self.diags.append(ProgramDiagnostic("PRG015", msg, line))

    def _resolve_annot(self, name, line, emit_unknown=True):
        """Resolve a type-annotation name to a category, or None when it cannot be
        resolved (so the annotated thing stays unknown and is not checked). A
        builtin type name or a declared sum type resolves; an unknown name is a
        PRG015 error unless the module has opaque imports, in which case it may be
        an imported type and is deferred to the whole-program build."""
        if name in _BUILTIN_ANNOT:
            return _BUILTIN_ANNOT[name]
        if name in self.type_variants:
            return TAGGED
        if not self.opaque_imports and emit_unknown:
            self.err(f"unknown type '{name}' in annotation", line)
        return None

    def _func_env(self, func):
        """Initial type env for a function body: each parameter starts at its
        annotated type (unknown when unannotated or unresolvable)."""
        annots = getattr(func, "param_types", None) or {}
        return {p: (self._resolve_annot(annots[p], func.line) if p in annots else None)
                for p in func.params}

    # ---- expression type inference (may emit) ----

    def infer(self, e, env):
        k = type(e)
        if k is A.Lit:
            v = e.value
            if type(v) is bool:
                return BOOL
            if type(v) is int:
                return INT
            if type(v) is float:
                return FLOAT
            if type(v) is str:
                return STR
            return None
        if k is A.Name:
            return env.get(e.ident)      # None if unknown/undeclared
        if k is A.UnaryOp:
            t = self.infer(e.operand, env)
            if e.op == "not":
                if t is not None and _cat(t) != BOOL:
                    self.err(f"'not' requires bool, got {_display(t)}", e.line)
                return BOOL
            if t is not None and _cat(t) not in _NUM:
                self.err(f"unary '-' requires a number, got {_display(t)}", e.line)
            return t if _cat(t) in _NUM else None
        if k is A.BinOp:
            return self._binop(e, env)
        if k is A.Call:
            return self._call(e, env)
        if k is A.CallExpr:
            ct = self.infer(e.callee, env)
            for a in e.args:
                self.infer(a, env)
            # Function values are typed unknown, so a callee with a known,
            # concrete type is definitely not callable. Result is unknown.
            if ct is not None:
                self.err(f"cannot call a {_display(ct)} value (not a function)", e.line)
            return None
        if k is A.ListLit:
            for el in e.elements:
                self.infer(el, env)
            return LIST                          # element type not tracked (mutable/aliasable)
        if k is A.RecordLit:
            pairs = []
            seen = set()
            for name, value_expr in e.fields:
                field_type = self.infer(value_expr, env)
                if name not in seen:             # duplicate keys reported elsewhere
                    seen.add(name)
                    pairs.append((name, field_type))
            # Structural record type: ('record', ((name, type), ...)) sorted by name.
            # Sound because records are immutable, so this shape cannot change.
            return (RECORD, tuple(sorted(pairs, key=lambda p: p[0])))
        if k is A.Index:
            bt = self.infer(e.base, env)
            it = self.infer(e.index, env)
            bc, ic = _cat(bt), _cat(it)
            # The acceptable index type depends on the base: a list/string is
            # indexed by an int; a map by a key (int or str). A missing key is a
            # run-time concern (PRG018), not a type error. When the base type is
            # unknown it could be either, so the acceptable set is their union --
            # this keeps the check sound (a string index on an unknown base may
            # be a valid map lookup and must not be flagged).
            if bc in (LIST, STR):
                if ic is not None and ic != INT:
                    self.err(f"index must be int, got {_display(it)}", e.line)
                return STR if bc == STR else None    # list element type not tracked
            if bc == MAP:
                if ic is not None and ic not in _KEY:
                    self.err(f"map key must be int or str, got {_display(it)}", e.line)
                return None                          # map value type not tracked
            if bt is not None:                       # known base, but not indexable
                self.err(f"cannot index {_display(bt)}", e.line)
                return None
            if it is not None and ic not in _KEY:    # unknown base: only an index
                self.err(f"index must be int or str, got {_display(it)}", e.line)  # invalid for every indexable type is flagged
            return None
        if k is A.Field:
            bt = self.infer(e.base, env)
            if bt is not None and _cat(bt) != RECORD:
                self.err(f"cannot read field '{e.name}' of {_display(bt)}", e.line)
                return None
            if isinstance(bt, tuple):            # structural record: field set is known
                fields = dict(bt[1])
                if e.name not in fields:
                    self.err(f"record has no field '{e.name}'", e.line)
                    return None
                return fields[e.name]            # propagate the field's type
            return None                          # generic record or unknown base
        return None

    def _binop(self, e, env):
        op = e.op
        if op in ("and", "or"):
            for side in (e.left, e.right):
                t = self.infer(side, env)
                if t is not None and _cat(t) != BOOL:
                    self.err(f"'{op}' requires bool operands, got {_display(t)}", e.line)
            return BOOL
        lt = self.infer(e.left, env)
        rt = self.infer(e.right, env)
        lc, rc = _cat(lt), _cat(rt)
        known = lt is not None and rt is not None
        if op == "+":
            if known:
                if lc == STR and rc == STR:
                    return STR
                if lc in _NUM and rc in _NUM:
                    return FLOAT if FLOAT in (lc, rc) else INT
                self.err(f"'+' cannot combine {_display(lt)} and {_display(rt)}", e.line)
            return None
        if op in ("-", "*"):
            if known:
                if lc in _NUM and rc in _NUM:
                    return FLOAT if FLOAT in (lc, rc) else INT
                self.err(f"'{op}' requires numbers, got {_display(lt)} and {_display(rt)}", e.line)
            return None
        if op == "/":
            if known:
                if lc in _NUM and rc in _NUM:
                    return FLOAT
                self.err(f"'/' requires numbers, got {_display(lt)} and {_display(rt)}", e.line)
            return FLOAT if (lc in _NUM and rc in _NUM) else None
        if op == "%":
            if known:
                if lc == INT and rc == INT:
                    return INT
                self.err(f"'%' requires integers, got {_display(lt)} and {_display(rt)}", e.line)
            return INT if (lc == INT and rc == INT) else None
        if op in ("==", "!="):
            if known:
                same = (lc == BOOL and rc == BOOL) or (lc == STR and rc == STR) or (lc in _NUM and rc in _NUM)
                if not same:
                    self.err(f"cannot compare {_display(lt)} and {_display(rt)} with '{op}'", e.line)
            return BOOL
        if op in ("<", "<=", ">", ">="):
            if known and not ((lc in _NUM and rc in _NUM) or (lc == STR and rc == STR)):
                self.err(f"'{op}' requires two numbers or two strings, got {_display(lt)} and {_display(rt)}", e.line)
            return BOOL
        return None

    def _call(self, e, env):
        argts = [self.infer(a, env) for a in e.args]
        # Indirect call through a bound variable. A variable with a known,
        # concrete type is definitely not a function (function values are typed
        # unknown), so calling it is a definite error. Variables shadow builtins
        # and module functions lexically, matching the interpreter. Result type
        # is unknown (it depends on the applied function).
        if e.func in env:
            ft = env[e.func]
            if ft is not None:
                self.err(f"'{e.func}' is not a function, it is {_display(ft)}", e.line)
            return None
        spec = _BUILTIN_ARG.get(e.func)
        if e.func in _BUILTIN_RET:
            if spec:
                for i, acceptable in enumerate(spec):
                    if acceptable is not None and i < len(argts):
                        t = argts[i]
                        if t is not None and _cat(t) not in acceptable:
                            self.err(f"{e.func}() argument {i + 1} must be "
                                     f"{' or '.join(acceptable)}, got {_display(t)}", e.line)
            return _BUILTIN_RET[e.func]
        if e.func in self.funcs and self.funcs[e.func] is not None:
            target = self.funcs[e.func]
            annots = getattr(target, "param_types", None)
            if annots:
                for i, pname in enumerate(target.params):
                    if i < len(argts) and pname in annots:
                        want = self._resolve_annot(annots[pname], e.line, emit_unknown=False)
                        at = argts[i]
                        if want is not None and at is not None and not _annot_compatible(_cat(at), want):
                            self.err(f"{e.func}() argument {i + 1} ('{pname}') must be "
                                     f"{want}, got {_display(at)}", e.line)
            return self.ret.get(e.func)
        return None                      # imported or unknown callable

    # ---- statement walk (threads env; collects return types) ----

    def walk(self, stmts, env, returns):
        for s in stmts:
            k = type(s)
            if k is A.Let:
                env[s.name] = self.infer(s.value, env)
            elif k is A.Assign:
                t = self.infer(s.value, env)
                if s.name in env:
                    env[s.name] = t
            elif k is A.If:
                ct = self.infer(s.cond, env)
                if ct is not None and _cat(ct) != BOOL:
                    self.err(f"'if' condition must be bool, got {_display(ct)}", s.line)
                then_env, else_env = dict(env), dict(env)
                self.walk(s.then_body, then_env, returns)
                self.walk(s.else_body, else_env, returns)
                self._merge(env, then_env, else_env)
            elif k is A.While:
                ct = self.infer(s.cond, env)
                if ct is not None and _cat(ct) != BOOL:
                    self.err(f"'while' condition must be bool, got {_display(ct)}", s.line)
                body_env = dict(env)
                self.walk(s.body, body_env, returns)
                self._merge(env, body_env, dict(env))   # loop may run zero times
            elif k is A.ForIn:
                it = self.infer(s.iterable, env)
                if it is not None and _cat(it) != LIST:
                    self.err(f"'for' can only iterate a list, got {_display(it)}", s.line)
                body_env = dict(env)
                body_env[s.var] = None                   # element type not tracked
                self.walk(s.body, body_env, returns)
                self._merge(env, body_env, dict(env))
            elif k is A.Match:
                st = self.infer(s.scrutinee, env)
                if st is not None and _cat(st) != TAGGED:
                    self.err(f"match requires a tagged value, got {_display(st)}", s.line)
                self._check_match_arms(s)
                # each arm (and the default) is a branch; a variable keeps its
                # type after the match only if every branch agrees (conservative).
                acc = dict(env)
                for arm in s.arms:
                    be = dict(env)
                    if arm.binder is not None:
                        be[arm.binder] = None     # payload content type not tracked (sound: unknown)
                    self.walk(arm.body, be, returns)
                    self._merge(acc, acc, be)
                if s.default is not None:
                    be = dict(env)
                    self.walk(s.default, be, returns)
                    self._merge(acc, acc, be)
                for name in list(env):
                    env[name] = acc.get(name, env[name])
            elif k is A.Return:
                rt = self.infer(s.value, env) if s.value is not None else NONE
                if self.declared_ret is not None and rt is not None \
                        and not _annot_compatible(_cat(rt), self.declared_ret):
                    self.err(f"return type is {_display(rt)}, but the function is "
                             f"declared to return {self.declared_ret}", s.line)
                returns.append(rt)
            elif k is A.ExprStmt:
                self.infer(s.value, env)

    def _check_match_arms(self, s):
        """Arm-tag validation + exhaustiveness. Arms name the variants of a sum
        type; the type is inferred from the arms themselves (no value-type
        annotation needed). Sound because the arm set is syntactic: a '_' default
        opts out of the completeness requirement.

        If the module has opaque imports (checked in isolation, so an imported
        type's variants are unknown) and any arm names a tag we cannot resolve, the
        match may be over that imported type -- its arm-tag and exhaustiveness
        checks are deferred to the whole-program build, which resolves the imports."""
        if self.opaque_imports and any(a.tag not in self.variant_to_type for a in s.arms):
            return
        seen: set = set()
        types_hit: set = set()
        for arm in s.arms:
            t = self.variant_to_type.get(arm.tag)
            if t is None:
                self.err(f"match arm '{arm.tag}' is not a declared variant of any type", arm.line)
                continue
            if arm.tag in seen:
                self.err(f"duplicate match arm '{arm.tag}'", arm.line)
            seen.add(arm.tag)
            types_hit.add(t)
        if len(types_hit) > 1:
            self.err(f"match arms mix variants of different types ({', '.join(sorted(types_hit))})", s.line)
            return
        if len(types_hit) == 1 and s.default is None:
            (t,) = tuple(types_hit)
            missing = [v for v in self.type_variants[t] if v not in seen]
            if missing:
                self.err(f"non-exhaustive match on '{t}': missing {', '.join(missing)} "
                         f"(add the missing arm(s) or a '_' default)", s.line)

    @staticmethod
    def _merge(env, a, b):
        for name in list(env):
            ta = a.get(name, env[name])
            tb = b.get(name, env[name])
            env[name] = ta if ta == tb else None

    def func_return(self, func):
        self.emit = False                # inference pass: resolve annotations silently
        env = self._func_env(func)
        returns: list = []
        self.declared_ret = self._resolve_annot(
            func.return_type, func.line, emit_unknown=False) if func.return_type else None
        self.walk(func.body, env, returns)
        self.declared_ret = None
        return _summarize(returns)

    def check_func(self, func):
        self.emit = True                 # check pass: an unresolved annotation is reported here
        env = self._func_env(func)
        self.declared_ret = self._resolve_annot(
            func.return_type, func.line) if func.return_type else None
        self.walk(func.body, env, [])
        self.declared_ret = None


def _build_type_registry(own_types, imported_types=None) -> tuple:
    """Build the sum-type registry and validate the declarations: a type is
    declared once, its variants are unique, and a variant belongs to exactly one
    type (so a match can resolve its type from the arms). Returns (diagnostics,
    variant->type, type->variant list).

    `imported_types` (name -> TypeDecl from other modules) are added to the
    registry so a match over an imported type resolves and is checked for
    exhaustiveness. Their *internal* well-formedness (duplicate variants, etc.) is
    the defining module's responsibility, so it is not re-reported here; only a
    variant that collides with an already-registered one -- the importing module's
    own ambiguity -- is flagged."""
    diags: list = []
    variant_to_type: dict = {}
    type_variants: dict = {}

    def add(td, emit):
        if td.name in type_variants:
            if emit:
                diags.append(ProgramDiagnostic("PRG006", f"type '{td.name}' is declared more than once", td.line))
            return
        variants: list = []
        for v in td.variants:
            if v in variants:
                if emit:
                    diags.append(ProgramDiagnostic("PRG006", f"type '{td.name}' has duplicate variant '{v}'", td.line))
                continue
            if v in variant_to_type:
                diags.append(ProgramDiagnostic("PRG015", f"variant '{v}' is declared in both '{variant_to_type[v]}' and '{td.name}'", td.line))
                continue
            variants.append(v)
            variant_to_type[v] = td.name
        type_variants[td.name] = variants

    for td in own_types:
        add(td, emit=True)
    if imported_types:
        for td in imported_types.values():
            add(td, emit=False)
    return diags, variant_to_type, type_variants


def type_check(program, funcs, imported_types=None) -> list:
    """Return a list of static diagnostics for `program` (mostly PRG015). `funcs`
    maps callable names to their Func (or None for imported names). `imported_types`
    (name -> TypeDecl) are the sum types this module imports, resolved by the
    linker; None means the module is checked in isolation (no linker), so imported
    type variants are unknown and match checks over them are deferred to link."""
    decl_diags, variant_to_type, type_variants = _build_type_registry(
        getattr(program, "types", []), imported_types)
    # In isolation (imported_types is None) a module that imports names cannot know
    # whether an unresolved match-arm tag is a typo or a variant of an imported
    # type, so such matches are not checked here -- the whole-program build resolves
    # the imports and checks them then. A module with no imports is unaffected.
    opaque_imports = imported_types is None and bool(getattr(program, "imports", []))
    local = {f.name: f for f in program.funcs}
    ret = {name: None for name in local}
    tc = _TC(funcs, ret, variant_to_type, type_variants, opaque_imports)

    # A declared `-> T` return type is the function's authoritative return type
    # for callers (pinned, stable); the body is still checked against it in
    # check_func. Unannotated functions keep inferred returns.
    pinned: dict = {}
    for name, func in local.items():
        if func.return_type:
            c = tc._resolve_annot(func.return_type, func.line, emit_unknown=False)
            if c is not None:
                pinned[name] = c
                ret[name] = c

    # Fixpoint over the remaining (unannotated) local return types.
    for _ in range(len(local) + 1):
        changed = False
        for name, func in local.items():
            if name in pinned:
                continue
            t = tc.func_return(func)
            if ret[name] != t:
                ret[name] = t
                changed = True
        if not changed:
            break

    tc.diags = []
    for func in program.funcs:
        tc.check_func(func)
    return decl_diags + tc.diags


__all__ = ("type_check",)
