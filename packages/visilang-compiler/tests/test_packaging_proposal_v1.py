"""L2.3: validate the owner-apply packaging proposal is correct and in sync with
the code, so it can't drift from reality. Parses the proposed TOML fragment and
checks the entry-point targets import, the package-data glob covers the real .vl
sources, and the names don't collide with the inherited relativity-* scripts.
"""
import importlib
import os
import tomllib

_HERE = os.path.dirname(__file__)
_PROPOSAL = os.path.join(_HERE, "..", "packaging", "visilang_scripts.proposed.toml")
_APPS = os.path.join(_HERE, "..", "src", "relativity_kernel_dsl", "apps", "summariser")
_PYPROJECT = os.path.join(_HERE, "..", "pyproject.toml")


def _load(path):
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def test_proposed_scripts_import_as_callables():
    scripts = _load(_PROPOSAL)["project"]["scripts"]
    assert set(scripts) == {"visilang", "visilang-summarise"}
    for target in scripts.values():
        mod_name, func_name = target.split(":")
        module = importlib.import_module(mod_name)
        assert callable(getattr(module, func_name)), f"{target} is not callable"


def test_proposed_package_data_covers_real_vl_sources():
    globs = _load(_PROPOSAL)["tool"]["setuptools"]["package-data"]["relativity_kernel_dsl"]
    assert "apps/summariser/*.vl" in globs
    assert "kernels/*.rfrk" in globs            # existing entry must be preserved
    vls = sorted(f for f in os.listdir(_APPS) if f.endswith(".vl"))
    assert vls == ["summarise.vl", "textstats.vl"]


def test_proposed_names_do_not_collide_with_inherited_scripts():
    proposed = set(_load(_PROPOSAL)["project"]["scripts"])
    inherited = set(_load(_PYPROJECT)["project"]["scripts"])
    assert proposed.isdisjoint(inherited)
    # the proposal stays out of the inherited relativity-* namespace
    assert all(not name.startswith("relativity-") for name in proposed)


def test_proposal_does_not_mutate_inherited_pyproject():
    # The inherited pyproject must NOT already contain our additions (byte-exact
    # until the owner applies the proposal).
    inherited = _load(_PYPROJECT)
    assert "visilang" not in inherited["project"]["scripts"]
    assert inherited["tool"]["setuptools"]["package-data"]["relativity_kernel_dsl"] == ["kernels/*.rfrk"]
