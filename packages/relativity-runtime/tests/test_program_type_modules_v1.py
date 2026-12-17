"""L3.12: `type` import/export across modules.

`export type Shape = Circle | Square` marks a sum type importable; another module
brings it in with the existing `from M import Shape` form. Because `type`
declarations are erased at run time and `match` dispatches on the tag *string* a
value carries, cross-module types need no runtime support -- a value built in one
module matches arms in another. The whole feature is a linker + static-checker
concern.

Two checking tiers, mirroring how imported *functions* are handled:
  * whole-program build (linker resolves imports): an imported type's variants are
    known, so a `match` over it is fully checked for exhaustiveness and bad tags;
  * single-module isolation (no linker): an imported type's variants are unknown,
    so a `match` that might be over it is not flagged -- deferred to the build.

Checks: runtime cross-module dispatch (with a Python oracle), import/export
plumbing (PRG014 for a non-exported or missing type), the isolated-vs-build tier
split, cross-module variant collision (PRG015), and that a no-import module keeps
full L3.11 checking.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError


SHAPES = dedent("""
    export type Shape = Circle | Square | Rectangle

    export fn mk_circle(r):
        return tagged("Circle", {r: r})
""")


def run(entry, modules):
    return program.run(dedent(entry), modules=modules).value


def build_codes(entry, modules):
    """Whole-program build-path check: link every module, then check each with its
    resolved imported types. Returns {module_name: sorted diagnostic codes}."""
    _entry, registry = program_modules.link_all(dedent(entry), modules=modules)
    return {
        name: sorted({d.code for d in program.check_program(mod.program, mod.imported_types)})
        for name, mod in registry.items()
    }


def isolated_codes(src):
    return sorted({d.code for d in program.check(dedent(src))})


# ---- runtime: cross-module dispatch ----

def test_match_on_imported_type_runs():
    main = """
    from shapes import Shape, mk_circle
    fn area(s):
        match s:
            Circle(c):
                return 3 * c.r * c.r
            Square(q):
                return q.side * q.side
            Rectangle(r):
                return r.w * r.h
    fn main():
        return [area(mk_circle(2)), area(tagged("Square", {side: 3}))]
    """
    assert run(main, {"shapes": SHAPES}) == [12, 9]


def test_type_only_library_module_runs_and_builds():
    # a module may export only a type (no functions / no main)
    main = """
    from shapes import Shape
    fn main():
        return tag_of(tagged("Rectangle", {w: 2, h: 3}))
    """
    assert run(main, {"shapes": SHAPES}) == "Rectangle"
    assert build_codes(main, {"shapes": SHAPES})["__main__"] == []


# ---- import/export plumbing ----

def test_importing_non_exported_type_is_prg014():
    priv = "type Hidden = A | B\nexport fn noop():\n    return 0\n"
    main = "from priv import Hidden\nfn main():\n    return 0\n"
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"priv": priv})
    assert exc.value.diagnostic.code == "PRG014"


def test_importing_missing_name_is_prg014():
    main = "from shapes import Triangle\nfn main():\n    return 0\n"
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"shapes": SHAPES})
    assert exc.value.diagnostic.code == "PRG014"


def test_imported_type_name_conflicting_with_local_type_is_prg014():
    main = "from shapes import Shape\ntype Shape = P | Q\nfn main():\n    return 0\n"
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"shapes": SHAPES})
    assert exc.value.diagnostic.code == "PRG014"


# ---- checking tiers: build resolves, isolation defers ----

def test_build_checks_exhaustiveness_across_modules():
    main = """
    from shapes import Shape
    fn area(s):
        match s:
            Circle(c):
                return 1
            Square(q):
                return 2
            Rectangle(r):
                return 3
    fn main():
        return 0
    """
    assert build_codes(main, {"shapes": SHAPES})["__main__"] == []


def test_build_catches_non_exhaustive_match_on_imported_type():
    main = """
    from shapes import Shape
    fn area(s):
        match s:
            Circle(c):
                return 1
            Square(q):
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in build_codes(main, {"shapes": SHAPES})["__main__"]


def test_isolated_check_defers_match_on_imported_type():
    # the same non-exhaustive match, checked in isolation, is NOT flagged: the
    # checker cannot see Shape's variants, so it defers to the build.
    main = """
    from shapes import Shape
    fn area(s):
        match s:
            Circle(c):
                return 1
            Square(q):
                return 2
    fn main():
        return 0
    """
    assert isolated_codes(main) == []


def test_cross_module_variant_collision_is_prg015():
    main = """
    from ma import A
    from mb import B
    fn main():
        return 0
    """
    mods = {"ma": "export type A = X | Y\n", "mb": "export type B = Y | Z\n"}
    assert "PRG015" in build_codes(main, mods)["__main__"]


def test_no_import_module_keeps_full_l311_checking():
    # a module with no imports is unaffected: a bad arm tag is still flagged in
    # isolation (the opaque-import relaxation does not apply).
    src = """
    type Shape = Circle | Square
    fn f(s):
        match s:
            Circle(c):
                return 1
            Trapezoid(t):
                return 2
    fn main():
        return 0
    """
    assert "PRG015" in isolated_codes(src)


# ---- not bypassed: Python oracle (cross-module area dispatch) ----

def test_cross_module_area_dispatch_matches_oracle():
    # Shape + its constructors live in `geo`; main imports the type and dispatches
    # with a payload-binding match. A bypass would diverge from the Python oracle.
    geo = dedent("""
        export type Shape = Circle | Square | Rectangle
        export fn circle(r):
            return tagged("Circle", {r: r})
        export fn square(side):
            return tagged("Square", {side: side})
        export fn rect(w, h):
            return tagged("Rectangle", {w: w, h: h})
    """)
    main = """
    from geo import Shape, circle, square, rect
    fn area(s):
        match s:
            Circle(c):
                return 3 * c.r * c.r
            Square(q):
                return q.side * q.side
            Rectangle(r):
                return r.w * r.h
    fn main():
        let shapes = [circle(2), square(3), rect(4, 5), circle(10)]
        let out = []
        for sh in shapes:
            push(out, area(sh))
        return out
    """
    got = program.run(dedent(main), modules={"geo": geo}).value
    # cross-module check is clean too
    assert build_codes(main, {"geo": geo})["__main__"] == []

    def area(kind, p):
        if kind == "Circle":
            return 3 * p["r"] * p["r"]
        if kind == "Square":
            return p["side"] * p["side"]
        return p["w"] * p["h"]

    expected = [
        area("Circle", {"r": 2}),
        area("Square", {"side": 3}),
        area("Rectangle", {"w": 4, "h": 5}),
        area("Circle", {"r": 10}),
    ]
    assert expected == [12, 9, 20, 300]
    assert got == expected
