from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import ast
import json
from pathlib import Path
import re

import pytest

from relativity_kernel_dsl.codegen_glsl import compile_kernel
from relativity_kernel_dsl.compiler import _compile_glsl_to_msl
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"
DIRECT = ROOT / "tests/golden/typedir-direct"
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"
PROGRAMS = ("parallel_for.rfrk", "nested_serial.rfrk", "folds.rfrk", "helper_binding.rfrk", "fragment.rfrk", "canonical_bvh.rfrk")
SHADERS = ("parallel_for", "nested_serial", "folds", "helper_kernel", "fragment", "scene_bounds", "morton_encode", "radix_sort_pass", "karras_build", "init_leaves", "bounds_build_iter", "escape_index_iter", "raytrace")


def path_for(name: str) -> Path:
    return BVH if name == "canonical_bvh.rfrk" else POC0 / name


def pair(program: str, entry_index: int = 0):
    source = path_for(program).read_text(encoding="utf-8")
    module = parse(source)
    ir = lower_module(module, source_id=program)
    legacy = compile_kernel(module.kernels[entry_index], module)
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    return ir, legacy, compile_ir_kernel_direct(ir, ir.entries[entry_index])


def metadata(shader):
    return {
        "name": shader.name,
        "stage": shader.stage,
        "dispatch_param": shader.dispatch_param,
        "local_size": shader.local_size,
        "uniform_params": [[x.name, x.type] for x in shader.uniform_params],
        "bindings": [[x.name, x.kind, x.binding, x.mode, x.elem_type, x.struct_name,
                      x.combine_op, list(x.identity) if isinstance(x.identity, tuple) else x.identity]
                     for x in shader.bindings],
    }


def assert_parity(legacy, direct):
    assert direct.glsl_source == legacy.glsl_source
    assert metadata(direct) == metadata(legacy)


def compile_source_pair(source: str, tmp_path: Path, name: str):
    """Compile one accepted source through the frozen and direct routes."""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id=f"{name}.rfrk")
    assert validate_module(ir) == ()
    legacy = compile_kernel(parsed.kernels[0], parsed)
    direct = compile_ir_kernel_direct(ir, ir.entries[0])
    legacy_dir = tmp_path / "legacy" / name
    direct_dir = tmp_path / "direct" / name
    legacy_dir.mkdir(parents=True)
    direct_dir.mkdir(parents=True)
    legacy_msl = _compile_glsl_to_msl(legacy.glsl_source, legacy.stage, legacy_dir, name)
    direct_msl = _compile_glsl_to_msl(direct.glsl_source, direct.stage, direct_dir, name)
    return ir, legacy, direct, legacy_msl, direct_msl, legacy_dir, direct_dir


# IDENTIFIERS slice 1 RED: validator-accepted GLSL keywords must be mapped.
def test_identifiers_reserved_helper_shared_compiles_headlessly(tmp_path):
    source = """\
field output_data: f32[]

func shared(value: f32) -> f32:
    return value * 2.0

kernel reserved_helper(n: i32):
    for i in range(n):
        output_data[i] = shared(f32(i))
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="reserved_helper.rfrk")
    assert validate_module(ir) == ()
    shader = compile_ir_kernel_direct(ir, ir.entries[0])
    assert "float _relativity_user_shared(" in shader.glsl_source
    assert "= _relativity_user_shared(float(i));" in shader.glsl_source
    output = tmp_path / "reserved_helper"
    output.mkdir()
    _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


# IDENTIFIERS slice 2 RED: compute artifacts must name an exact dispatch uniform.
def test_identifiers_compute_artifact_requires_nonempty_dispatch_uniform():
    from relativity_kernel_dsl._ir_codegen_glsl import DirectShader, DirectUniformParam
    uniform = DirectUniformParam("n", "i32")
    with pytest.raises(ValueError, match="compute shaders require a dispatch parameter"):
        DirectShader("main", "compute", "void main() {}", (), (uniform,), None, 64)


def test_identifiers_all_glsl_450_reserved_words_map_and_compile(tmp_path):
    from relativity_kernel_dsl._ir_codegen_glsl import (
        GLSL_450_RESERVED_WORDS, compile_ir_kernel_direct,
    )
    source = """\
field output_data: f32[]

func helper(value: f32) -> f32:
    return value

kernel reserved_attack(n: i32):
    for i in range(n):
        output_data[i] = helper(f32(i))
"""
    ir = lower_module(parse(source), source_id="reserved_attack.rfrk")
    assert len(GLSL_450_RESERVED_WORDS) == 201
    for index, word in enumerate(sorted(GLSL_450_RESERVED_WORDS)):
        attacked = replace(ir, functions=(replace(ir.functions[0], display_name=word),))
        assert validate_module(attacked) == ()
        shader = compile_ir_kernel_direct(attacked, attacked.entries[0])
        mapped = f"_relativity_user_{word}"
        assert f"float {mapped}(" in shader.glsl_source
        assert f"= {mapped}(float(i));" in shader.glsl_source
        output = tmp_path / f"reserved_{index}"
        output.mkdir()
        _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_identifiers_cross_category_prefix_builtin_and_mapped_lookalikes_compile(tmp_path):
    source = """\
field shared: f32[]
field Shared: f32[]
field _relativity_user_shared: f32[]
field gl_data: f32[]

func sin(shared: f32) -> f32:
    _relativity_inline_result_inl1 = shared
    return _relativity_inline_result_inl1

kernel main(buffer: i32, _relativity_user_uniform: f32):
    for shared in range(buffer):
        gl_value = sin(f32(shared))
        Shared[shared] = gl_value + shared[shared] + _relativity_user_shared[shared] + gl_data[shared] + _relativity_user_uniform
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="identifier_combinations.rfrk")
    assert validate_module(ir) == ()
    shader = compile_ir_kernel_direct(ir, ir.entries[0])
    assert {binding.name for binding in shader.bindings} == {
        "shared", "Shared", "_relativity_user_shared", "gl_data"}
    assert [uniform.name for uniform in shader.uniform_params] == [
        "buffer", "_relativity_user_uniform"]
    assert shader.name == "main"
    assert shader.dispatch_param == "buffer"
    assert next(binding.struct_name for binding in shader.bindings
                if binding.name == "Shared") == "_relativity_user_Shared"
    assert "float Shared[];" in shader.glsl_source
    assert "int _relativity_user_buffer;" in shader.glsl_source
    assert "float _relativity_user_x" in shader.glsl_source
    assert "float _relativity_user_sin(" in shader.glsl_source
    assert "uint _relativity_user_shared_2 = gl_GlobalInvocationID.x;" in shader.glsl_source
    assert "__" not in shader.glsl_source
    def emit(_):
        candidate = compile_ir_kernel_direct(ir, ir.entries[0])
        return candidate.glsl_source, metadata(candidate)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observations = tuple(pool.map(emit, range(32)))
    assert all(observation == observations[0] for observation in observations)
    output = tmp_path / "identifier_combinations"
    output.mkdir()
    _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_identifiers_all_glsl_450_builtin_function_names_map_and_compile(tmp_path):
    from relativity_kernel_dsl._ir_codegen_glsl import (
        GLSL_450_BUILTIN_NAMES, compile_ir_kernel_direct,
    )
    source = """\
field output_data: f32[]
func helper(value: f32) -> f32:
    return value
kernel builtin_attack(n: i32):
    for i in range(n):
        output_data[i] = helper(f32(i))
"""
    ir = lower_module(parse(source), source_id="builtin_attack.rfrk")
    assert len(GLSL_450_BUILTIN_NAMES) == 168
    for index, name in enumerate(sorted(GLSL_450_BUILTIN_NAMES)):
        attacked = replace(ir, functions=(replace(ir.functions[0], display_name=name),))
        assert validate_module(attacked) == ()
        shader = compile_ir_kernel_direct(attacked, attacked.entries[0])
        mapped = f"_relativity_user_{name}"
        assert f"float {mapped}(" in shader.glsl_source
        output = tmp_path / f"builtin_{index}"
        output.mkdir()
        _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_identifiers_external_section8_texture_sentinels_map_and_compile(tmp_path):
    """Independent sentinels prevent testing only the backend's own name set."""
    from relativity_kernel_dsl._ir_codegen_glsl import (
        GLSL_450_BUILTIN_NAMES, compile_ir_kernel_direct,
    )
    section8_sentinels = ("texture1D", "texture2D", "texture3D", "textureCube")
    assert set(section8_sentinels) <= GLSL_450_BUILTIN_NAMES
    source = """\
field output_data: f32[]
func helper(value: f32) -> f32:
    return value
kernel texture_sentinel_attack(n: i32):
    for i in range(n):
        output_data[i] = helper(f32(i))
"""
    ir = lower_module(parse(source), source_id="texture_sentinel_attack.rfrk")
    for index, name in enumerate(section8_sentinels):
        attacked = replace(ir, functions=(replace(ir.functions[0], display_name=name),))
        assert validate_module(attacked) == ()
        shader = compile_ir_kernel_direct(attacked, attacked.entries[0])
        mapped = f"_relativity_user_{name}"
        assert f"float {mapped}(" in shader.glsl_source
        output = tmp_path / f"texture_sentinel_{index}"
        output.mkdir()
        _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_identifiers_reserved_declaration_permutations_compile(tmp_path):
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    declarations = (
        "func shared(value: f32) -> f32:\n    return value",
        "func sin(value: f32) -> f32:\n    return value * 2.0",
        "func _relativity_user_shared(value: f32) -> f32:\n    return value * 3.0",
    )
    for index, order in enumerate(permutations(declarations)):
        source = "field output_data: f32[]\n\n" + "\n\n".join(order) + """\


kernel permutation_attack(n: i32):
    for i in range(n):
        output_data[i] = shared(f32(i)) + sin(f32(i)) + _relativity_user_shared(f32(i))
"""
        ir = lower_module(parse(source), source_id=f"permutation_{index}.rfrk")
        assert validate_module(ir) == ()
        shader = compile_ir_kernel_direct(ir, ir.entries[0])
        assert "_relativity_user_shared(" in shader.glsl_source
        assert "_relativity_user_sin(" in shader.glsl_source
        assert "_relativity_user_x" in shader.glsl_source
        assert "__" not in shader.glsl_source
        output = tmp_path / f"permutation_{index}"
        output.mkdir()
        _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_identifiers_unrepresentable_names_fail_before_output_with_direct_error():
    from relativity_kernel_dsl._ir_codegen_glsl import DirectGLSLError, compile_ir_kernel_direct
    source = """\
field output_data: f32[]
func helper(value: f32) -> f32:
    return value
kernel invalid_name(n: i32):
    for i in range(n):
        output_data[i] = helper(f32(i))
"""
    ir = lower_module(parse(source), source_id="invalid_name.rfrk")
    attacked = replace(ir, functions=(replace(ir.functions[0], display_name="not-ascii-\N{SNOWMAN}"),))
    assert validate_module(attacked) == ()
    with pytest.raises(DirectGLSLError, match="unrepresentable GLSL identifier"):
        compile_ir_kernel_direct(attacked, attacked.entries[0])


def test_identifiers_stage_dispatch_artifact_attack_matrix():
    from relativity_kernel_dsl._ir_codegen_glsl import DirectBinding, DirectShader, DirectUniformParam
    uniform = DirectUniformParam("n", "i32")
    binding = DirectBinding("n", "field", 0, "readonly", "f32", "N")
    compute = DirectShader("compute", "compute", "void main() {}", (binding,), (uniform,), "n", 64)
    fragment = DirectShader("fragment", "fragment", "void main() {}", (), (), None, 64)
    assert compute.dispatch_param == "n" and fragment.dispatch_param is None
    assert compute.bindings[0].name == compute.uniform_params[0].name == "n"
    for dispatch in ("", "missing"):
        with pytest.raises((TypeError, ValueError)):
            DirectShader("compute", "compute", "void main() {}", (), (uniform,), dispatch, 64)
    with pytest.raises(ValueError, match="require a dispatch"):
        DirectShader("compute", "compute", "void main() {}", (), (), None, 64)
    with pytest.raises(ValueError, match="fragment shaders cannot"):
        DirectShader("fragment", "fragment", "void main() {}", (), (uniform,), "n", 64)


# HARDEN slice 1 RED: Store must preserve frozen Assign RHS-before-index order.
def test_harden_store_materializes_rhs_before_index_with_nested_resource_helpers(tmp_path):
    source = """\
field output_data: f32[]
field observed: f32[]

func rhs_leaf(index: i32) -> f32:
    return observed[index]

func rhs_outer(index: i32) -> f32:
    return rhs_leaf(index)

func index_leaf(index: i32) -> i32:
    return i32(observed[index])

func index_outer(index: i32) -> i32:
    return index_leaf(index)

kernel store_order(n: i32):
    for i in range(n):
        output_data[index_outer(i32(i))] = rhs_outer(i32(i))
"""
    _, legacy, direct, legacy_msl, direct_msl, legacy_dir, direct_dir = compile_source_pair(
        source, tmp_path, "store_order")
    assert direct.glsl_source == legacy.glsl_source
    rhs = direct.glsl_source.index("float _relativity_inline_result_inl2")
    index = direct.glsl_source.index("int _relativity_inline_result_inl4")
    assert rhs < index
    assert (direct_dir / "store_order.spv").read_bytes() == (legacy_dir / "store_order.spv").read_bytes()
    assert direct_msl == legacy_msl


# HARDEN slice 2 RED: valid forward calls need callee-before-caller definitions.
def test_harden_forward_helper_is_emitted_callee_before_caller_and_compiles(tmp_path):
    source = """\
field output_data: f32[]

func outer(value: f32) -> f32:
    return inner(value)

func inner(value: f32) -> f32:
    return value * 2.0

kernel forward_helpers(n: i32):
    for i in range(n):
        output_data[i] = outer(f32(i))
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="forward_helpers.rfrk")
    assert validate_module(ir) == ()
    direct = compile_ir_kernel_direct(ir, ir.entries[0])
    assert direct.glsl_source.index("float inner(") < direct.glsl_source.index("float outer(")
    output = tmp_path / "forward"
    output.mkdir()
    _compile_glsl_to_msl(direct.glsl_source, direct.stage, output, direct.name)


# HARDEN slice 3 RED: nested helper returns must never escape into void main.
def test_harden_resource_helper_nested_if_return_is_structurally_inlined(tmp_path):
    source = """\
field output_data: f32[]
field observed: f32[]

func choose(index: i32) -> f32:
    if observed[index] > 0.0:
        return observed[index]
    return -1.0

kernel conditional_return(n: i32):
    for i in range(n):
        output_data[i] = choose(i32(i))
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="conditional_return.rfrk")
    assert validate_module(ir) == ()
    direct = compile_ir_kernel_direct(ir, ir.entries[0])
    assert "return observed[" not in direct.glsl_source
    assert "return (-1.0);" not in direct.glsl_source
    output = tmp_path / "conditional"
    output.mkdir()
    _compile_glsl_to_msl(direct.glsl_source, direct.stage, output, direct.name)


# HARDEN slice 4 RED: public artifacts enforce an exact recursive schema.
def test_harden_direct_artifacts_reject_bool_int_and_mutable_nested_records():
    from relativity_kernel_dsl._ir_codegen_glsl import DirectBinding, DirectShader, DirectUniformParam
    valid = DirectBinding("values", "field", 0, "readonly", "f32", "Values")
    with pytest.raises(TypeError):
        DirectBinding("values", "field", True, "readonly", "f32", "Values")
    with pytest.raises(TypeError):
        DirectBinding("values", "field", 0, "readonly", "f32", "Values", identity=True)
    with pytest.raises(TypeError):
        DirectShader("main", "compute", "void main() {}", [valid], (), "n", 64)
    with pytest.raises(TypeError):
        DirectShader("main", "compute", "void main() {}", (valid,), (), "n", True)
    with pytest.raises(TypeError):
        DirectShader("main", "compute", "void main() {}", (object(),), (), "n", 64)
    assert DirectUniformParam("n", "i32").type == "i32"


@pytest.mark.parametrize(("functions", "expression", "expected"), (
    ("""\
func outer(value: f32) -> f32:
    return inner(value)

func inner(value: f32) -> f32:
    return value
""", "outer(f32(i))", ("inner", "outer")),
    ("""\
func inner(value: f32) -> f32:
    return value

func outer(value: f32) -> f32:
    return inner(value)
""", "outer(f32(i))", ("inner", "outer")),
    ("""\
func top(value: f32) -> f32:
    return left(value) + right(value)

func left(value: f32) -> f32:
    return leaf(value)

func right(value: f32) -> f32:
    return leaf(value)

func leaf(value: f32) -> f32:
    return value
""", "top(f32(i))", ("leaf", "left", "right", "top")),
    ("""\
func outer(value: f32) -> f32:
    return middle(value)

func middle(value: f32) -> f32:
    return leaf(value)

func leaf(value: f32) -> f32:
    return value
""", "outer(f32(i))", ("leaf", "middle", "outer")),
    ("""\
func beta(value: f32) -> f32:
    return value

func alpha(value: f32) -> f32:
    return value * 2.0
""", "alpha(f32(i)) + beta(f32(i))", ("beta", "alpha")),
))
def test_harden_helper_dependency_order_matrix_is_stable_and_compiles(
        functions, expression, expected, tmp_path):
    source = f"""\
field output_data: f32[]

{functions}
kernel dependency_matrix(n: i32):
    for i in range(n):
        output_data[i] = {expression}
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="dependency_matrix.rfrk")
    assert validate_module(ir) == ()
    shader = compile_ir_kernel_direct(ir, ir.entries[0])
    positions = tuple(shader.glsl_source.index(f"float {name}(") for name in expected)
    assert positions == tuple(sorted(positions))
    output = tmp_path / "dependency"
    output.mkdir()
    _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_harden_structured_inlining_handles_loops_nested_else_repetition_and_collisions(tmp_path):
    source = """\
field output_data: f32[]
field observed: f32[]

func leaf(index: i32) -> f32:
    index_inl1 = observed[index]
    return index_inl1

func choose(index: i32) -> f32:
    result = leaf(index)
    for j in range(2):
        if observed[index + j] > result:
            return leaf(index + j)
    if result > 0.0:
        if observed[index] > 1.0:
            return result
        else:
            return leaf(index)
    else:
        return -1.0

kernel structured_inline(n: i32):
    for i in range(n):
        output_data[i] = choose(i32(i)) + choose(i32(i))
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="structured_inline.rfrk")
    assert validate_module(ir) == ()
    shader = compile_ir_kernel_direct(ir, ir.entries[0])
    assert "&& !_relativity_inline_complete" in shader.glsl_source
    assert shader.glsl_source.count("bool _relativity_inline_complete") == 2
    assert not re.search(r"\breturn\s+[^;]+;", shader.glsl_source.replace(
        "if (i >= uint(ubo.n)) return;", ""))
    declarations = re.findall(r"\b(?:bool|int|uint|float|vec[234])\s+([A-Za-z_]\w*)\s*(?:=|;)", shader.glsl_source)
    assert len(declarations) == len(set(declarations))
    output = tmp_path / "structured"
    output.mkdir()
    _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)


def test_harden_resource_helper_fallthrough_fails_closed_before_emission():
    source = """\
field output_data: f32[]
field observed: f32[]

func maybe(index: i32) -> f32:
    if observed[index] > 0.0:
        return observed[index]

kernel fallthrough(n: i32):
    for i in range(n):
        output_data[i] = maybe(i32(i))
"""
    from relativity_kernel_dsl._ir_codegen_glsl import DirectGLSLError, compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="fallthrough.rfrk")
    assert validate_module(ir) == ()
    with pytest.raises(DirectGLSLError, match="fall through without a value"):
        compile_ir_kernel_direct(ir, ir.entries[0])


def test_harden_artifact_exact_schema_attack_matrix_and_legacy_identities():
    from relativity_kernel_dsl._ir_codegen_glsl import DirectBinding, DirectShader, DirectUniformParam

    class Text(str):
        pass

    class Float(float):
        pass

    class BindingSubclass(DirectBinding):
        pass

    class UniformSubclass(DirectUniformParam):
        pass

    class ShaderSubclass(DirectShader):
        pass

    class TupleSubclass(tuple):
        pass

    field = DirectBinding("values", "field", 0, "readonly", "f32", "Values")
    folds = (
        DirectBinding("minimum", "fold", 0, "readwrite", "f32", "MinimumBits", "min", 1e30),
        DirectBinding("maximum", "fold", 0, "readwrite", "f32", "MaximumBits", "max", -1e30),
        DirectBinding("sum", "fold", 0, "readwrite", "f32", "SumBits", "+", 0.0),
        DirectBinding("vector_sum", "fold", 0, "readwrite", "vec3", "VectorSumBits", "+", (0.0, 0.0, 0.0)),
    )
    assert tuple(x.identity for x in folds) == (1e30, -1e30, 0.0, (0.0, 0.0, 0.0))
    for args in (("", "i32"), (Text("n"), "i32"), ("n", Text("i32")), ("n", "buffer")):
        with pytest.raises((TypeError, ValueError)):
            DirectUniformParam(*args)
    bad_bindings = (
        ("values", Text("field"), 0, "readonly", "f32", "Values", None, None),
        ("values", "field", -1, "readonly", "f32", "Values", None, None),
        ("values", "field", 0, "write", "f32", "Values", None, None),
        ("values", "field", 0, "readonly", "bool", "Values", None, None),
        ("values", "field", 0, "readonly", "f32", "Wrong", None, None),
        ("values", "field", 0, "readonly", "f32", "_relativity_user_ValuesWrong", None, None),
        ("minimum", "fold", 0, "readonly", "f32", "MinimumBits", "min", 1e30),
        ("minimum", "fold", 0, "readwrite", "f32", "MinimumBits", "min", 1),
        ("minimum", "fold", 0, "readwrite", "f32", "MinimumBits", "min", Float(1e30)),
        ("minimum", "fold", 0, "readwrite", "f32", "MinimumBits", "min", float("inf")),
        ("minimum", "fold", 0, "readwrite", "f32", "MinimumBits", "min", -1e30),
        ("vector_sum", "fold", 0, "readwrite", "vec3", "VectorSumBits", "+", [0.0, 0.0, 0.0]),
        ("vector_sum", "fold", 0, "readwrite", "vec3", "VectorSumBits", "+", TupleSubclass((0.0, 0.0, 0.0))),
        ("vector_sum", "fold", 0, "readwrite", "vec3", "VectorSumBits", "+", (0.0, 0.0)),
        ("vector_sum", "fold", 0, "readwrite", "vec3", "VectorSumBits", "+", (0.0, 0.0, 1.0)),
    )
    for args in bad_bindings:
        with pytest.raises((TypeError, ValueError)):
            DirectBinding(*args)
    with pytest.raises(TypeError, match="subclasses"):
        BindingSubclass("values", "field", 0, "readonly", "f32", "Values")
    with pytest.raises(TypeError, match="subclasses"):
        UniformSubclass("n", "i32")
    uniform = DirectUniformParam("n", "i32")
    bad_shaders = (
        ("", "compute", "void main() {}", (field,), (uniform,), "n", 64),
        ("main", Text("compute"), "void main() {}", (field,), (uniform,), "n", 64),
        ("main", "compute", "", (field,), (uniform,), "n", 64),
        ("main", "compute", "void main() {}", (field, field), (uniform,), "n", 64),
        ("main", "compute", "void main() {}", (field,), (uniform, uniform), "n", 64),
        ("main", "compute", "void main() {}", (field,), (uniform,), "missing", 64),
        ("main", "fragment", "void main() {}", (field,), (uniform,), "n", 64),
        ("main", "compute", "void main() {}", (field,), (uniform,), "n", 64.0),
    )
    for args in bad_shaders:
        with pytest.raises((TypeError, ValueError)):
            DirectShader(*args)
    with pytest.raises(TypeError, match="subclasses"):
        ShaderSubclass("main", "compute", "void main() {}", (field,), (uniform,), "n", 64)


def test_harden_generalized_validator_accepted_matrix_and_concurrent_determinism(tmp_path):
    source = """\
field output_data: f32[]
field floats: f32[]
field counters: i32[]
field vectors: vec4[]

func pure_shift(value: u32) -> u32:
    return (value << 1u) ^ 3u

func resource_value(index: i32) -> f32:
    vector = vectors[index].xyz
    axis = vec3(1.0, 0.0, 0.0)
    unit = normalize(vector + axis)
    return clamp(dot(unit, cross(vector, axis)) + floats[index], 0.0, 100.0)

kernel generalized_matrix(n: i32):
    for i in range(n):
        base = resource_value(atomic_add(counters[i], 1))
        signed = -i32(pure_shift(u32(i)))
        total = base + f32(signed)
        if not (total < 0.0) and total != 0.0:
            for j in range(2):
                total += sqrt(max(floats[i], 0.0))
        else:
            total = length(vectors[i].xyz)
        output_data[i] = total
"""
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    parsed = parse(source)
    ir = lower_module(parsed, source_id="generalized_matrix.rfrk")
    before = dump_module(ir)
    assert validate_module(ir) == ()
    shader = compile_ir_kernel_direct(ir, ir.entries[0])
    for spelling in ("atomicAdd(", "normalize(", "cross(", "clamp(", "sqrt(", "length(", ".xyz"):
        assert spelling in shader.glsl_source
    assert shader.glsl_source.count("atomicAdd(") == 1
    output = tmp_path / "generalized"
    output.mkdir()
    _compile_glsl_to_msl(shader.glsl_source, shader.stage, output, shader.name)

    def emit(_):
        candidate = compile_ir_kernel_direct(ir, ir.entries[0])
        return candidate.glsl_source, metadata(candidate)

    with ThreadPoolExecutor(max_workers=16) as pool:
        observations = tuple(pool.map(emit, range(64)))
    assert len(observations) == 64
    assert all(item == observations[0] for item in observations)
    assert dump_module(ir) == before


# Slice 1 RED→GREEN: complete parallel-for route plus immutable public artifact.
def test_slice_1_parallel_for_exact_glsl_metadata_and_immutable_artifact():
    ir, legacy, direct = pair("parallel_for.rfrk")
    assert validate_module(ir) == ()
    assert_parity(legacy, direct)
    assert isinstance(direct.bindings, tuple) and isinstance(direct.uniform_params, tuple)
    with pytest.raises(FrozenInstanceError):
        direct.name = "forged"
    with pytest.raises(FrozenInstanceError):
        direct.bindings[0].binding = 99


# Slice 2 RED→GREEN: serial lexical locals/control retain legacy spelling.
def test_slice_2_nested_serial_exact_glsl_and_metadata():
    _, legacy, direct = pair("nested_serial.rfrk")
    assert_parity(legacy, direct)
    assert "for (int j = 0; j < int(ubo.width); j++) {" in direct.glsl_source


# Slice 3 RED→GREEN: transitive helper resources are inlined and ordered.
def test_slice_3_helper_binding_exact_inlining_and_logical_order():
    ir, legacy, direct = pair("helper_binding.rfrk")
    before = dump_module(ir)
    assert_parity(legacy, direct)
    assert [x.name for x in direct.bindings] == ["output_data", "direct_data", "helper_data"]
    assert "float leaf(" not in direct.glsl_source and "float middle(" not in direct.glsl_source
    assert dump_module(ir) == before
    assert [x.display_name for x in ir.resources] == ["output_data", "direct_data", "helper_data"]


# Slice 4 RED→GREEN: frozen LegacyFold identities and exact atomic protocols.
def test_slice_4_folds_exact_atomics_and_identity_metadata():
    _, legacy, direct = pair("folds.rfrk")
    assert_parity(legacy, direct)
    assert [x.identity for x in direct.bindings if x.kind == "fold"] == [
        1e30, -1e30, 0.0, (1e30, 1e30, 1e30), (0.0, 0.0, 0.0)
    ]
    assert direct.glsl_source.count("atomicCompSwap(") == 4
    assert direct.glsl_source.count("atomicMin(") == 4
    assert direct.glsl_source.count("atomicMax(") == 1


# Slice 5 RED→GREEN: fragment protocol scaffolding and UBO layout.
def test_slice_5_fragment_protocol_exact_glsl_and_metadata():
    _, legacy, direct = pair("fragment.rfrk")
    assert_parity(legacy, direct)
    assert "vec2 frag_coord = gl_FragCoord.xy;" in direct.glsl_source
    assert "FragColor = vec4(out_color, 1.0);" in direct.glsl_source


# Slice 6 RED→GREEN: all eight canonical BVH entries and the full operation set.
@pytest.mark.parametrize("entry_index", range(8))
def test_slice_6_canonical_bvh_exact_glsl_metadata(entry_index):
    _, legacy, direct = pair("canonical_bvh.rfrk", entry_index)
    assert_parity(legacy, direct)


# Slice 7 RED→GREEN: validation/capability/import/no-fallback adversaries.
def test_slice_7_rejects_unsupported_capability_before_validation(monkeypatch):
    from relativity_kernel_dsl import _ir_codegen_glsl as direct_backend
    ir, _, _ = pair("parallel_for.rfrk")
    bad = replace(ir, capabilities=("poc0", "reduce_region_unordered_v1"))
    monkeypatch.setattr(direct_backend, "validate_module", lambda _: pytest.fail("validator reached for unsupported profile"))
    with pytest.raises(direct_backend.DirectGLSLError, match="unsupported TypedIR capability"):
        direct_backend.compile_ir_kernel_direct(bad, "parallel_for")


def test_slice_7_rejects_stale_forged_ir_and_stale_entry_without_fallback(monkeypatch):
    from relativity_kernel_dsl import _ir_codegen_glsl as direct_backend
    from relativity_kernel_dsl import _ir_poc0_adapter, codegen_glsl
    ir, _, _ = pair("parallel_for.rfrk")
    monkeypatch.setattr(_ir_poc0_adapter, "compile_ir_kernel", lambda *_: pytest.fail("adapter invoked"))
    monkeypatch.setattr(codegen_glsl, "compile_kernel", lambda *_: pytest.fail("legacy backend invoked"))
    stale_entry = replace(ir.entries[0])
    with pytest.raises(direct_backend.DirectGLSLError, match="stale"):
        direct_backend.compile_ir_kernel_direct(ir, stale_entry)
    forged = replace(ir, entries=(replace(ir.entries[0], resource_order=tuple(reversed(ir.entries[0].resource_order))),))
    with pytest.raises(direct_backend.DirectGLSLError, match="invalid TypedIR"):
        direct_backend.compile_ir_kernel_direct(forged, "parallel_for")
    direct_backend.compile_ir_kernel_direct(ir, "parallel_for")


def test_slice_7_direct_backend_static_import_graph_has_no_dynamic_or_legacy_route():
    path = ROOT / "src/relativity_kernel_dsl/_ir_codegen_glsl.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    relative = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level
                for alias in node.names}
    absolute = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert relative == {"_ir_model", "validate_module"}
    assert absolute == set()
    forbidden_calls = {"__import__", "eval", "exec", "compile"}
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id in forbidden_calls]
    lowered = source.lower()
    assert "importlib" not in lowered and "ast_nodes" not in lowered
    assert "codegen_glsl" not in lowered.replace("_ir_codegen_glsl", "")
    assert "compiler" not in lowered and "adapter" not in lowered


def golden_observation(program: str) -> bytes:
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    source = path_for(program).read_text(encoding="utf-8")
    ir = lower_module(parse(source), source_id=program)
    shaders = []
    for entry in ir.entries:
        shader = compile_ir_kernel_direct(ir, entry)
        shaders.append({
            "name": shader.name, "stage": shader.stage,
            "dispatch_param": shader.dispatch_param, "local_size": shader.local_size,
            "uniform_params": [{"name": x.name, "type": x.type} for x in shader.uniform_params],
            "bindings": [{
                "name": x.name, "kind": x.kind, "binding": x.binding, "mode": x.mode,
                "elem_type": x.elem_type, "struct_name": x.struct_name,
                "combine_op": x.combine_op, "identity": x.identity,
            } for x in shader.bindings],
            "glsl_source": shader.glsl_source,
        })
    return (json.dumps({"schema": "relativity.typedir-direct/v1", "source_id": program,
                        "shaders": shaders}, indent=2) + "\n").encode("utf-8")


# Slice 8 RED→GREEN: six reviewed artifacts, thirteen shaders, and headless parity.
@pytest.mark.parametrize("program", PROGRAMS)
def test_slice_8_direct_goldens_are_separate_exact_and_deterministic(program):
    first = golden_observation(program)
    second = golden_observation(program)
    assert first == second
    assert (DIRECT / (program.removesuffix(".rfrk") + ".json")).read_bytes() == first


def test_slice_8_all_thirteen_headless_spirv_msl_and_binding_order_parity(tmp_path):
    import re
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    seen = []
    for program in PROGRAMS:
        source = path_for(program).read_text(encoding="utf-8")
        parsed = parse(source); ir = lower_module(parsed, source_id=program)
        for legacy_entry, direct_entry in zip(parsed.kernels, ir.entries):
            legacy = compile_kernel(legacy_entry, parsed)
            direct = compile_ir_kernel_direct(ir, direct_entry)
            assert_parity(legacy, direct)
            legacy_dir = tmp_path / "legacy" / legacy.name
            direct_dir = tmp_path / "direct" / direct.name
            legacy_dir.mkdir(parents=True); direct_dir.mkdir(parents=True)
            legacy_msl = _compile_glsl_to_msl(legacy.glsl_source, legacy.stage, legacy_dir, legacy.name)
            direct_msl = _compile_glsl_to_msl(direct.glsl_source, direct.stage, direct_dir, direct.name)
            assert direct_msl == legacy_msl
            assert (direct_dir / f"{direct.name}.spv").read_bytes() == (legacy_dir / f"{legacy.name}.spv").read_bytes()
            slot = lambda text: sorted((int(n), struct) for struct, n in re.findall(
                r"(?:constant|device)\s+(\w+)&\s+\w+\s+\[\[buffer\((\d+)\)\]\]", text))
            assert slot(direct_msl) == slot(legacy_msl)
            seen.append(direct.name)
    assert tuple(seen) == SHADERS
