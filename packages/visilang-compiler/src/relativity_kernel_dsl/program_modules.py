"""Module loading and linking for the VisiLang 'program' profile (L1.4).

Local-only, explicit import/export - no registry, no network:

    # mathutils.vl
    export fn square(n):
        return n * n

    # main.vl
    from mathutils import square
    fn main():
        return square(7)

Each module has its own function namespace. `export` marks a function
importable; everything else is module-private. `from M import a, b` binds the
*exported* functions `a`, `b` of module `M` into the importing module's
namespace (unqualified), so existing call machinery is reused unchanged. A
function always resolves the calls inside it against its *own* module's
namespace (its `home`), so a private helper in one module is never visible to
another even after its exported sibling is imported.

Module names are bare identifiers (the lexer guarantees this), so filesystem
resolution cannot be steered with path separators or `..` (R-1 discipline). A
module is resolved to source either from an in-memory map (`modules=`) or from
`<module_root>/<name>.vl` (`module_root=`), confined under that root.
"""
from __future__ import annotations

import os
from collections import deque

from . import program_io
from .program_errors import fail
from .program_parser import parse
from .program_stdlib import STDLIB

MODULE_EXT = ".vl"
ENTRY_NAME = "__main__"


class Module:
    __slots__ = ("name", "program", "funcs", "exports", "types", "type_exports", "imported_types")

    def __init__(self, name, program):
        self.name = name
        self.program = program
        self.funcs: dict = {}            # name -> Func (own functions + imported bindings)
        self.exports: set = set()        # exported function names
        self.types: dict = {}            # name -> TypeDecl (own type declarations)
        self.type_exports: set = set()   # exported type names
        self.imported_types: dict = {}   # name -> TypeDecl bound in from another module


def _index(mod: Module) -> None:
    """Record a module's own functions, type declarations and export sets."""
    for f in mod.program.funcs:
        if f.name in mod.funcs:
            fail("PRG006", f"function '{f.name}' is declared more than once in module '{mod.name}'", f.line)
        if len(set(f.params)) != len(f.params):
            fail("PRG006", f"function '{f.name}' has duplicate parameter names", f.line)
        mod.funcs[f.name] = f
        if f.exported:
            mod.exports.add(f.name)
    for td in getattr(mod.program, "types", []):
        if td.name in mod.types:
            fail("PRG006", f"type '{td.name}' is declared more than once in module '{mod.name}'", td.line)
        mod.types[td.name] = td
        if td.exported:
            mod.type_exports.add(td.name)


def _make_resolver(modules, module_root):
    """Build a `resolve(name, line) -> source` function. The user's own modules
    (from `modules=` or `module_root=`) are tried first; a name they do not define
    falls back to the bundled standard library (`program_stdlib.STDLIB`), so
    `from std import ...` works with no configuration while a user module named
    `std` still shadows it. A name resolved by neither is PRG014."""
    if modules is not None and module_root is not None:
        raise ValueError("pass only one of modules= or module_root=")

    if modules is not None:
        def primary(name, line):
            return modules.get(name)
    elif module_root is not None:
        root = os.path.realpath(module_root)

        def primary(name, line):
            # Separator / traversal in a module name is a hard error, not a miss.
            if os.sep in name or (os.altsep and os.altsep in name) or name in (os.curdir, os.pardir):
                fail("PRG014", f"invalid module name: '{name}'", line)
            path = os.path.join(root, name + MODULE_EXT)
            if not os.path.isfile(path):
                return None                      # a miss -> allow stdlib fallback
            try:
                return program_io.read_text(path, line, read_root=root)
            except Exception:
                fail("PRG014", f"cannot load module '{name}' from {root!r}", line)
    else:
        def primary(name, line):
            return None

    def resolve(name, line):
        source = primary(name, line)
        if source is None:
            source = STDLIB.get(name)
        if source is None:
            fail("PRG014", f"module not found: '{name}'", line)
        return source
    return resolve


def link(entry_source, *, modules=None, module_root=None, entry_name=ENTRY_NAME):
    """Parse `entry_source`, transitively load every imported module, bind
    imports and set each function's resolution namespace. Returns the entry
    `Module` (whose `.funcs` holds its own + imported functions)."""
    _main, registry = link_all(entry_source, modules=modules,
                               module_root=module_root, entry_name=entry_name)
    return registry[entry_name]


def link_all(entry_source, *, modules=None, module_root=None, entry_name=ENTRY_NAME):
    """Like `link`, but also return the full module registry (name -> Module) so a
    whole-program builder can inspect/validate every transitively-loaded module.
    Returns (entry_module, registry)."""
    resolve = _make_resolver(modules, module_root)

    registry: dict = {}
    main_mod = Module(entry_name, parse(entry_source))
    _index(main_mod)
    registry[entry_name] = main_mod

    # Load pass: breadth-first over import directives. (module, line) so a
    # resolution failure points at the import that required it. Cycles are fine
    # because a module is registered before its imports are expanded.
    pending = deque((imp.module, imp.line) for imp in main_mod.program.imports)
    while pending:
        name, line = pending.popleft()
        if name in registry:
            continue
        mod = Module(name, parse(resolve(name, line)))
        _index(mod)
        registry[name] = mod
        pending.extend((imp.module, imp.line) for imp in mod.program.imports)

    # Binding pass: every module's imports resolve against already-loaded modules.
    # An imported name is either an exported function (bound into funcs, reusing the
    # call machinery) or an exported type (bound into imported_types for the static
    # checker; types are erased at run time, so this binding is checker-only).
    for mod in registry.values():
        for imp in mod.program.imports:
            target = registry[imp.module]
            for nm in imp.names:
                if nm in target.exports:
                    bound = target.funcs[nm]
                    if nm in mod.funcs and mod.funcs[nm] is not bound:
                        fail("PRG014", f"import of '{nm}' from '{imp.module}' conflicts with "
                             f"an existing name in module '{mod.name}'", imp.line)
                    mod.funcs[nm] = bound
                elif nm in target.type_exports:
                    bound_t = target.types[nm]
                    if nm in mod.types or (nm in mod.imported_types and mod.imported_types[nm] is not bound_t):
                        fail("PRG014", f"import of type '{nm}' from '{imp.module}' conflicts with "
                             f"an existing type in module '{mod.name}'", imp.line)
                    mod.imported_types[nm] = bound_t
                else:
                    fail("PRG014", f"module '{imp.module}' does not export '{nm}'", imp.line)

    # Each function resolves its internal calls against its own module namespace.
    for mod in registry.values():
        for f in mod.program.funcs:
            f.home = mod.funcs

    return main_mod, registry


__all__ = ("Module", "link", "link_all", "MODULE_EXT", "ENTRY_NAME")
