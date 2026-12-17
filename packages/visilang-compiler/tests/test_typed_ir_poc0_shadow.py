from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl.codegen_glsl import compile_kernel
from relativity_kernel_dsl.compiler import _compile_glsl_to_msl, _true_storage_buffer_order
from relativity_kernel_dsl._ir_poc0_adapter import _compare_poc0_shadow
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import compile_ir_kernel, dump_module, lower_module

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"
TYPEDIR = ROOT / "tests/golden/typedir"
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"
PROGRAMS = ("parallel_for.rfrk", "nested_serial.rfrk", "folds.rfrk", "helper_binding.rfrk", "fragment.rfrk", "canonical_bvh.rfrk")
SHADERS = ("parallel_for", "nested_serial", "folds", "helper_kernel", "fragment", "scene_bounds", "morton_encode", "radix_sort_pass", "karras_build", "init_leaves", "bounds_build_iter", "escape_index_iter", "raytrace")


def path_for(name): return BVH if name == "canonical_bvh.rfrk" else POC0 / name


@pytest.mark.parametrize("program", PROGRAMS)
def test_two_independent_dumps_match_reviewed_typedir_goldens(program):
    source = path_for(program).read_text(encoding="utf-8")
    one = dump_module(lower_module(parse(source), source_id=program))
    two = dump_module(lower_module(parse(source), source_id=program))
    assert one == two
    golden = TYPEDIR / (program.removesuffix(".rfrk") + ".json")
    assert golden.read_bytes() == one.encode("utf-8")


@pytest.mark.parametrize("program", PROGRAMS)
def test_shadow_adapter_exactly_matches_legacy_glsl_and_metadata(program):
    source = path_for(program).read_text(encoding="utf-8"); ast = parse(source); ir = lower_module(ast, source_id=program)
    assert len(_compare_poc0_shadow(ast, ir)) == len(ast.kernels)
    for entry in ast.kernels:
        legacy = compile_kernel(entry, ast); shadow = compile_ir_kernel(ir, entry.name)
        assert shadow.glsl_source == legacy.glsl_source
        assert (shadow.name, shadow.stage, shadow.dispatch_param, shadow.local_size) == (legacy.name, legacy.stage, legacy.dispatch_param, legacy.local_size)
        assert [(x.name, x.type) for x in shadow.uniform_params] == [(x.name, x.type) for x in legacy.uniform_params]
        assert [(x.name, x.kind, x.mode, x.elem_type, x.combine_op, x.identity) for x in shadow.bindings] == [(x.name, x.kind, x.mode, x.elem_type, x.combine_op, x.identity) for x in legacy.bindings]


def test_all_thirteen_shaders_headlessly_compile_and_match_msl(tmp_path):
    (tmp_path / "legacy").mkdir(); (tmp_path / "shadow").mkdir()
    seen = []
    for program in PROGRAMS:
        source = path_for(program).read_text(encoding="utf-8"); ast = parse(source); ir = lower_module(ast, source_id=program)
        for entry in ast.kernels:
            legacy = compile_kernel(entry, ast); shadow = compile_ir_kernel(ir, entry.name); seen.append(entry.name)
            legacy_msl = _compile_glsl_to_msl(legacy.glsl_source, legacy.stage, tmp_path / "legacy", entry.name)
            shadow_msl = _compile_glsl_to_msl(shadow.glsl_source, shadow.stage, tmp_path / "shadow", entry.name)
            assert shadow_msl == legacy_msl
            assert [x.name for x in _true_storage_buffer_order(shadow_msl, shadow.bindings)] == [x.name for x in _true_storage_buffer_order(legacy_msl, legacy.bindings)]
    assert tuple(seen) == SHADERS


def test_all_eight_frozen_legacy_diagnostics_and_manifest_are_untouched():
    manifest_path = POC0 / "manifest-v1.json"
    before = (manifest_path.read_bytes(), manifest_path.stat().st_mtime_ns)
    manifest = json.loads(before[0])
    assert len(manifest["diagnostics"]) == 8
    assert hashlib.sha256(before[0]).hexdigest() == "f3b2d09746bde1f6d2639c1b5b66958b06585865c9dd1fc8f4e8bcf504180f5e"
    assert (manifest_path.read_bytes(), manifest_path.stat().st_mtime_ns) == before


def test_core_import_boundary_isolated():
    for name in ("_ir_model.py", "_ir_builder.py", "_ir_validation.py", "_ir_dump.py"):
        text = (ROOT / "src/relativity_kernel_dsl" / name).read_text(encoding="utf-8")
        assert "ast_nodes" not in text and "codegen_glsl" not in text
    assert "ast_nodes" in (ROOT / "src/relativity_kernel_dsl/_ir_lowering.py").read_text(encoding="utf-8")
    adapter = (ROOT / "src/relativity_kernel_dsl/_ir_poc0_adapter.py").read_text(encoding="utf-8")
    assert "codegen_glsl" in adapter and "ast_nodes" in adapter
