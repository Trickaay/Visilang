"""Tests for the additive descriptor-set layout (P2c).

The expected set numbers are written out independently here, not imported from
the module under test, so these are a genuine check of the documented
convention rather than a mirror of the implementation:

    compute:  read -> set 0, write -> set 1, uniform block -> set 2
    fragment: read -> set 2,                 uniform block -> set 3
"""

from __future__ import annotations

from pathlib import Path

import pytest

from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectBinding, DirectShader, compile_ir_kernel_direct,
)
from relativity_kernel_dsl.resource_set_layout_v1 import (
    ResourceSetLayout, ResourceSetLayoutError, plan_resource_sets,
)

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"


def _shader(name: str) -> DirectShader:
    source = (POC0 / f"{name}.rfrk").read_text(encoding="utf-8")
    ir = lower_module(parse(source), source_id=f"{name}.rfrk")
    return compile_ir_kernel_direct(ir, ir.entries[0])


def _by_name(layout: ResourceSetLayout) -> dict[str, tuple[str, int, int]]:
    """name -> (access, descriptor_set, set_binding)."""
    return {a.name: (a.access, a.descriptor_set, a.set_binding) for a in layout.resources}


def test_compute_splits_reads_writes_and_uniform() -> None:
    layout = plan_resource_sets(_shader("parallel_for"))
    assert layout.stage == "compute"
    places = _by_name(layout)
    # A read field lands in set 0, a written field in set 1.
    assert places["source_values"] == ("read", 0, 0)
    assert places["output_values"] == ("write", 1, 0)
    # The uniform block (n, scale) is set 2, flat binding after the resources.
    assert layout.uniform_set == 2
    assert layout.uniform_flat_binding == len(layout.resources)
    assert layout.sets() == {0: ("source_values",), 1: ("output_values",)}


def test_compute_groups_every_fold_as_a_write() -> None:
    layout = plan_resource_sets(_shader("folds"))
    places = _by_name(layout)
    # Both input fields are reads in set 0, with their own local slots.
    assert places["scalar_values"] == ("read", 0, 0)
    assert places["vector_values"] == ("read", 0, 1)
    # Every fold accumulator is a write in set 1, slots counting from zero.
    for slot, fold in enumerate(
            ("scalar_min", "scalar_max", "scalar_sum", "vector_min", "vector_sum")):
        assert places[fold] == ("write", 1, slot)
    assert layout.uniform_set == 2
    assert layout.sets()[0] == ("scalar_values", "vector_values")
    assert len(layout.sets()[1]) == 5


def test_fragment_reads_go_to_set2_and_uniform_to_set3() -> None:
    layout = plan_resource_sets(_shader("fragment"))
    assert layout.stage == "fragment"
    assert _by_name(layout)["colors"] == ("read", 2, 0)
    assert layout.uniform_set == 3
    assert layout.uniform_flat_binding == 1
    assert layout.sets() == {2: ("colors",)}


def test_flat_bindings_are_the_untouched_emitted_space() -> None:
    shader = _shader("folds")
    layout = plan_resource_sets(shader)
    # The descriptor-set view renumbers nothing in the flat emitted space: each
    # assignment's flat binding equals the shader's own binding, in order.
    assert tuple(a.flat_binding for a in layout.resources) == tuple(
        b.binding for b in shader.bindings)
    assert tuple(a.flat_binding for a in layout.resources) == tuple(
        range(len(shader.bindings)))


def test_planning_does_not_change_the_glsl_source() -> None:
    shader = _shader("parallel_for")
    before = shader.glsl_source
    plan_resource_sets(shader)
    assert shader.glsl_source == before


def test_no_uniform_block_yields_no_uniform_set() -> None:
    # A fragment shader with no parameters and no resources: nothing to place,
    # and no uniform block, so both uniform fields are absent.
    shader = DirectShader("bare", "fragment", "void main() {}", (), (), None, 64)
    layout = plan_resource_sets(shader)
    assert layout.resources == ()
    assert layout.uniform_set is None
    assert layout.uniform_flat_binding is None
    assert layout.sets() == {}


def test_written_fragment_resource_is_rejected() -> None:
    # A fragment shader that *writes* a resource is outside the profile (the
    # fragment set table admits reads only), so it is rejected, not guessed.
    written = DirectBinding("colors", "field", 0, "readwrite", "vec3", "Colors")
    shader = DirectShader("bad_frag", "fragment", "void main() {}", (written,), (), None, 64)
    with pytest.raises(ResourceSetLayoutError, match="does not admit"):
        plan_resource_sets(shader)


def test_planning_requires_an_exact_direct_shader() -> None:
    with pytest.raises(TypeError, match="exact DirectShader"):
        plan_resource_sets("not a shader")  # type: ignore[arg-type]


def test_layout_is_deterministic() -> None:
    shader = _shader("folds")
    first = plan_resource_sets(shader)
    second = plan_resource_sets(shader)
    assert first == second
