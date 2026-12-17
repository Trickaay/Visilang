from __future__ import annotations

from pathlib import Path

import pytest

from relativity_kernel_dsl import ast_nodes as A
from relativity_kernel_dsl._ir_lowering import IRLoweringError
from relativity_kernel_dsl._ir_model import (AccessMode, FragmentProtocol, LegacyFold, Let,
    OriginKind, ParallelFor, ResourceKind, SerialFor, SetLocal, Store)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"


def lower(name):
    path = BVH if name == "canonical_bvh.rfrk" else POC0 / name
    return lower_module(parse(path.read_text(encoding="utf-8")), source_id=name)


def walk(body):
    for op in body:
        yield op
        for name in ("body", "then_body", "else_body"):
            yield from walk(getattr(op, name, ()))


def test_slice_2_parallel_fields_effects_and_order():
    ir = lower("parallel_for.rfrk"); entry = ir.entries[0]
    assert isinstance(entry.body[0], ParallelFor)
    assert [r.display_name for r in ir.resources] == ["source_values", "output_values"]
    assert [ir.resources.index(next(r for r in ir.resources if r.id == x)) for x in entry.resource_order] == [1, 0]
    assert [x.mode for x in entry.effects] == [AccessMode.WRITE, AccessMode.READ]
    assert validate_module(ir) == ()


def test_slice_3_nested_loop_is_serial_and_scope_does_not_escape():
    ir = lower("nested_serial.rfrk"); ops = tuple(walk(ir.entries[0].body))
    assert sum(isinstance(x, ParallelFor) for x in ops) == 1
    assert sum(isinstance(x, SerialFor) for x in ops) == 1
    assert any(isinstance(x, Let) and x.symbol.display_name == "total" for x in ops)
    assert any(isinstance(x, SetLocal) and x.symbol == next(y.symbol.id for y in ops if isinstance(y, Let) and y.symbol.display_name == "total") for x in ops)


def test_slice_4_helper_calls_have_transitive_effects_and_first_reference_order():
    ir = lower("helper_binding.rfrk"); entry = ir.entries[0]
    by_id = {x.id: x.display_name for x in ir.resources}
    assert [by_id[x] for x in entry.resource_order] == ["output_data", "direct_data", "helper_data"]
    middle = next(x for x in ir.functions if x.display_name == "middle")
    assert [by_id[x] for x in middle.resource_order] == ["helper_data"]
    store = next(x for x in walk(entry.body) if isinstance(x, Store))
    assert [by_id[x.resource] for x in store.effects] == ["output_data", "direct_data", "helper_data"]


def test_slice_5_legacy_fold_metadata_and_first_recognized_quirk():
    ir = lower("folds.rfrk")
    folds = [x for x in ir.resources if x.kind is ResourceKind.LEGACY_FOLD]
    assert [(x.display_name, x.combine_operator, x.component_count) for x in folds] == [
        ("scalar_min", "min", 1), ("scalar_max", "max", 1), ("scalar_sum", "+", 1),
        ("vector_min", "min", 3), ("vector_sum", "+", 3)]
    assert sum(isinstance(x, LegacyFold) for x in walk(ir.entries[0].body)) == 5


def test_slice_6_fragment_protocol_has_no_compute_protocol():
    entry = lower("fragment.rfrk").entries[0]
    assert isinstance(entry.protocol, FragmentProtocol)
    assert entry.protocol.frag_coord.display_name == "frag_coord"
    assert entry.protocol.out_color.display_name == "out_color"
    assert not any(isinstance(x, ParallelFor) for x in walk(entry.body))


def test_slice_7_canonical_bvh_has_all_eight_entries():
    ir = lower("canonical_bvh.rfrk")
    assert [x.display_name for x in ir.entries] == ["scene_bounds", "morton_encode", "radix_sort_pass", "karras_build", "init_leaves", "bounds_build_iter", "escape_index_iter", "raytrace"]
    assert validate_module(ir) == ()


@pytest.mark.parametrize("source,match", [
    ("kernel k(n: i32):\n    for i in range(n):\n        x = nope\n", "unknown identifier"),
    ("field x: f32[]\nfield x: f32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = 0.0\n", "duplicate resource"),
    ("kernel k(n: i32):\n    fold x: f32 = 0.0\n    for i in range(n):\n        x = x - 1.0\n", "reassignment must"),
])
def test_duplicate_unknown_and_malformed_fold_fail_closed(source, match):
    with pytest.raises(IRLoweringError, match=match): lower_module(parse(source))


def test_bare_ast_origins_are_unknown_not_guessed():
    ir = lower("parallel_for.rfrk")
    assert ir.origin.kind is OriginKind.UNKNOWN
    assert all(scope.origin.kind is OriginKind.UNKNOWN for scope in ir.scopes)
