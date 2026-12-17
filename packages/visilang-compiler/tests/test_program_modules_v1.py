"""L1.4 tests: local-only module imports with explicit export.

Covers in-memory and filesystem resolvers, export/private visibility, name
conflicts, transitive and cyclic imports, and that a private helper stays
invisible across modules even after its exported sibling is imported.
"""
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program
from relativity_kernel_dsl.program_errors import ProgramError

MATHUTILS = dedent("""
    fn _double(n):
        return n + n

    export fn square(n):
        return n * n

    export fn quad(n):
        return _double(_double(n))
""")


def test_two_module_import_and_call():
    main = dedent("""
        from mathutils import square
        fn main():
            return square(7)
    """)
    r = program.run(main, modules={"mathutils": MATHUTILS})
    assert r.value == 49


def test_exported_fn_may_use_its_own_private_helper():
    # quad() internally calls the private _double() of its own module.
    main = dedent("""
        from mathutils import quad
        fn main():
            return quad(5)
    """)
    r = program.run(main, modules={"mathutils": MATHUTILS})
    assert r.value == 20  # _double(_double(5)) = 20


def test_private_helper_not_importable():
    main = dedent("""
        from mathutils import _double
        fn main():
            return _double(3)
    """)
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"mathutils": MATHUTILS})
    assert exc.value.diagnostic.code == "PRG014"
    assert "does not export" in exc.value.diagnostic.message


def test_private_helper_not_visible_in_importer():
    # Importing quad does NOT make _double callable in main.
    main = dedent("""
        from mathutils import quad
        fn main():
            return _double(3)
    """)
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"mathutils": MATHUTILS})
    assert exc.value.diagnostic.code == "PRG002"


def test_module_not_found():
    main = dedent("""
        from missing import thing
        fn main():
            return 0
    """)
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"mathutils": MATHUTILS})
    assert exc.value.diagnostic.code == "PRG014"


def test_import_conflicts_with_local_name():
    main = dedent("""
        from mathutils import square
        fn square(n):
            return n
        fn main():
            return square(2)
    """)
    with pytest.raises(ProgramError) as exc:
        program.run(main, modules={"mathutils": MATHUTILS})
    assert exc.value.diagnostic.code == "PRG014"
    assert "conflicts" in exc.value.diagnostic.message


def test_imports_without_resolver_is_an_error():
    main = dedent("""
        from mathutils import square
        fn main():
            return square(2)
    """)
    with pytest.raises(ProgramError) as exc:
        program.run(main)  # no modules= / module_root=
    assert exc.value.diagnostic.code == "PRG014"


def test_transitive_import_chain():
    mods = {
        "c": "export fn base():\n    return 100\n",
        "b": "from c import base\nexport fn mid():\n    return base() + 10\n",
    }
    main = dedent("""
        from b import mid
        fn main():
            return mid() + 1
    """)
    r = program.run(main, modules=mods)
    assert r.value == 111


def test_cyclic_imports_are_tolerated():
    mods = {
        "moda": dedent("""
            from modb import b_val
            export fn a_val():
                return 1
            export fn a_plus_b():
                return a_val() + b_val()
        """),
        "modb": dedent("""
            from moda import a_val
            export fn b_val():
                return 10
        """),
    }
    main = dedent("""
        from moda import a_plus_b
        fn main():
            return a_plus_b()
    """)
    r = program.run(main, modules=mods)
    assert r.value == 11


def test_filesystem_module_resolver(tmp_path):
    (tmp_path / "mathutils.vl").write_text(MATHUTILS, encoding="utf-8")
    main = dedent("""
        from mathutils import square, quad
        fn main():
            return square(3) + quad(2)
    """)
    r = program.run(main, module_root=str(tmp_path))
    assert r.value == 9 + 8  # 3*3 + _double(_double(2))


@pytest.mark.parametrize("n", [0, 2, 5, 9])
def test_cross_module_computation_is_not_bypassed(n):
    mods = {"mathutils": MATHUTILS}
    main = dedent("""
        from mathutils import square, quad
        fn combine(n):
            return square(n) + quad(n)
        fn main():
            return 0
    """)
    r = program.run(main, entry="combine", argv=[n], modules=mods)
    assert r.value == n * n + 4 * n  # square(n) + 4n
