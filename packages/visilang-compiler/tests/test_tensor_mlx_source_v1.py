"""TensorIR-v1 Slice 11 deterministic MLX source and independent AST inspection."""
from __future__ import annotations

import ast
import builtins
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    DTypeV1, NoAttributesV1, ReductionAttributesV1, StaticDimensionV1,
    TensorModuleV1, TensorOpcodeV1, TensorOperationV1, TensorOriginKindV1,
    TensorOriginV1, TensorParameterV1, TensorResultV1, TensorTypeV1,
    TensorValueIdV1, dump_tensor_module_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1, dump_bound_tensor_program_v1
from relativity_kernel_dsl.tensor_router_v1 import (
    TensorCapabilityCatalogV1, TensorExecutionModeV1, TensorPlatformV1,
    TensorProfileV1, TensorRoutePhaseV1, route_tensor_program_v1,
)
from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1
from relativity_kernel_dsl.tensor_mlx_inspection_v1 import (
    TensorMLXInspectionErrorV1, inspect_tensor_mlx_source_v1,
)
from relativity_kernel_dsl.tensor_mlx_source_v1 import (
    TensorMLXSourceArtifactV1, TensorMLXSourceErrorV1,
    dump_tensor_mlx_source_artifact_v1, generate_tensor_mlx_source_v1,
    validate_tensor_mlx_source_artifact_v1,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = TensorProfileV1.F32_DENSE_RANK_0_4
ALL = tuple((opcode, PROFILE) for opcode in TensorOpcodeV1)
PHASES = tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in ALL)


def inputs():
    fixture = build_transformer_fixture_v1()
    catalog = TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", TensorPlatformV1.MACOS, True,
        fixture.module_sha256,
        hashlib.sha256(dump_bound_tensor_program_v1(fixture.bound_program)).hexdigest(),
        ALL, PHASES)
    decision = route_tensor_program_v1(
        fixture.module, fixture.bound_program, catalog, TensorExecutionModeV1.MLX_ONLY)
    return fixture, catalog, decision


def artifact():
    fixture, catalog, decision = inputs()
    return fixture, catalog, decision, generate_tensor_mlx_source_v1(
        fixture.module, fixture.bound_program, catalog, decision)


def primitive_inputs():
    vid = TensorValueIdV1
    tensor_type = lambda: TensorTypeV1(DTypeV1.F32, (StaticDimensionV1(2), StaticDimensionV1(2)))
    vector_type = lambda: TensorTypeV1(DTypeV1.F32, (StaticDimensionV1(2),))
    origin = lambda line: TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice11-hostile", line, 1)
    hostile_x = "x);__import__('os')#"
    hostile_out = "return;open('owned')#"
    parameters = (
        TensorParameterV1(vid(hostile_x), tensor_type(), origin(2), ()),
        TensorParameterV1(vid("y value"), tensor_type(), origin(3), ()),
    )
    specifications = (
        ("neg", TensorOpcodeV1.NEG, (hostile_x,), NoAttributesV1(), tensor_type()),
        ("add", TensorOpcodeV1.ADD, (hostile_x, "y value"), NoAttributesV1(), tensor_type()),
        ("sub", TensorOpcodeV1.SUB, (hostile_x, "y value"), NoAttributesV1(), tensor_type()),
        ("mul", TensorOpcodeV1.MUL, (hostile_x, "y value"), NoAttributesV1(), tensor_type()),
        ("div", TensorOpcodeV1.DIV, (hostile_x, "y value"), NoAttributesV1(), tensor_type()),
        ("exp", TensorOpcodeV1.EXP, (hostile_x,), NoAttributesV1(), tensor_type()),
        ("tanh", TensorOpcodeV1.TANH, (hostile_x,), NoAttributesV1(), tensor_type()),
        ("sqrt", TensorOpcodeV1.SQRT, (hostile_x,), NoAttributesV1(), tensor_type()),
        ("sum", TensorOpcodeV1.REDUCE_SUM, (hostile_x,), ReductionAttributesV1((1,), False), vector_type()),
        ("mean", TensorOpcodeV1.REDUCE_MEAN, (hostile_x,), ReductionAttributesV1((1,), False), vector_type()),
        (hostile_out, TensorOpcodeV1.REDUCE_MAX, (hostile_x,), ReductionAttributesV1((1,), False), vector_type()),
    )
    operations = tuple(TensorOperationV1(vid(name), opcode, tuple(vid(x) for x in operands),
                       attributes, result_type, origin(index + 4))
                       for index, (name, opcode, operands, attributes, result_type) in enumerate(specifications))
    module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice11-hostile", (),
                            parameters, (), operations,
                            tuple(TensorResultV1(vid(x[0])) for x in specifications), origin(1))
    program = bind_tensor_module_v1(module, ())
    module_sha = hashlib.sha256(dump_tensor_module_v1(module)).hexdigest()
    program_sha = hashlib.sha256(dump_bound_tensor_program_v1(program)).hexdigest()
    catalog = TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", TensorPlatformV1.MACOS, True,
        module_sha, program_sha, ALL, PHASES)
    decision = route_tensor_program_v1(module, program, catalog, TensorExecutionModeV1.MLX_ONLY)
    return module, program, catalog, decision


def test_slice11_complete_transformer_artifact_and_exact_closed_source_grammar():
    fixture, catalog, decision, result = artifact()
    assert type(result) is TensorMLXSourceArtifactV1
    assert validate_tensor_mlx_source_artifact_v1(
        fixture.module, fixture.bound_program, catalog, decision, result)
    assert result.tensor_ir_json_bytes == fixture.module_canonical_bytes
    assert result.bound_program_json_bytes == dump_bound_tensor_program_v1(fixture.bound_program)
    for data, digest in ((result.tensor_ir_json_bytes, result.tensor_ir_sha256),
                         (result.bound_program_json_bytes, result.bound_program_sha256),
                         (result.declarative_program_json_bytes, result.declarative_program_sha256),
                         (result.lowered_python_bytes, result.lowered_python_sha256)):
        assert digest == hashlib.sha256(data).hexdigest()
    source = result.lowered_python_bytes.decode("ascii")
    assert source.count("import mlx.core as mx") == 1
    tree = ast.parse(source)
    assert len(tree.body) == 2 and isinstance(tree.body[1], ast.FunctionDef)
    fn = tree.body[1]
    assert fn.name == "tensor_program"
    assert len(fn.args.args) == len(fixture.module.parameters) + len(fixture.module.constants)
    assert all(isinstance(x, ast.Assign) for x in fn.body[:-1])
    assert isinstance(fn.body[-1], ast.Return) and isinstance(fn.body[-1].value, ast.Tuple)
    assert len(fn.body[-1].value.elts) == len(fixture.module.results)
    assert "mx.swapaxes" in source and "-1, -2" in source
    assert "mx.max" in source and "mx.exp" in source and "mx.sum" in source
    assert "mx.array(" in source and "dtype=mx.float32" in source
    forbidden = ("open(", "eval(", "exec(", "__import__", "globals(", "locals(",
                 "for ", "while ", "if ", "lambda ", "**", "try:", "with ")
    assert not any(token in source for token in forbidden)
    assert b"\r" not in result.lowered_python_bytes and result.lowered_python_bytes.endswith(b"\n")


def test_slice11_primitive_fixture_closes_all_elementary_and_reduction_mappings_and_hostile_ids():
    module, program, catalog, decision = primitive_inputs()
    result = generate_tensor_mlx_source_v1(module, program, catalog, decision)
    source = result.lowered_python_bytes.decode("ascii")
    for function in ("negative", "add", "subtract", "multiply", "divide", "exp",
                     "tanh", "sqrt", "sum", "mean", "max"):
        assert f"mx.{function}(" in source
    assert "x);__import__('os')#" not in source
    assert "return;open('owned')#" not in source
    assert len(result.source_inspection.outputs) == len(module.results)
    assert validate_tensor_mlx_source_artifact_v1(module, program, catalog, decision, result)


def test_slice11_plan_contains_every_generated_intermediate_and_inspection_reconstructs_all_nodes():
    fixture, _, _, result = artifact()
    inspection = result.source_inspection
    assert inspection.complete_node_coverage and inspection.semantic_expansion_matches
    assert inspection.canonical_source_matches and inspection.node_count <= 100_000
    assert inspection.source_sha256 == result.lowered_python_sha256
    assert inspection.program_sha256 == result.declarative_program_sha256
    assert len(inspection.statements) == len(inspection.dependency_graph)
    assert tuple(x.target for x in inspection.statements) == tuple(x[0] for x in inspection.dependency_graph)
    assert len(inspection.statements) > len(fixture.module.operations)
    assert tuple(x.id.value for x in fixture.module.parameters + fixture.module.constants) == tuple(
        row.value_id for row in result.shape_proof.rows[:len(fixture.module.parameters)+len(fixture.module.constants)])
    assert len(result.tensor_abi) == len(fixture.bound_program.values)
    assert result.metadata.generated_source_emitted
    assert not any((result.metadata.generated_source_executed, result.metadata.mlx_imported,
                    result.metadata.mlx_executed, result.metadata.native_execution,
                    result.metadata.performance, result.metadata.zero_copy,
                    result.metadata.provenance_authenticated,
                    result.metadata.implementation_self_sealed))


def test_slice11_independent_inspector_rejects_import_statement_call_operand_axis_flag_dtype_return_and_spoofs():
    fixture, _, _, result = artifact()
    source = result.lowered_python_bytes
    text = source.decode("ascii")
    mutations = (
        text.replace("import mlx.core as mx", "import os as mx", 1),
        text.replace("import mlx.core as mx", "import mlx.core as mx\nimport os", 1),
        text.replace("mx.mean(", "mx.sum(", 1),
        text.replace("axis=(-1,)", "axis=(0,)", 1),
        text.replace("keepdims=True", "keepdims=False", 1),
        text.replace("dtype=mx.float32", "dtype=mx.float16", 1),
        text.replace("9.999999747378752e-06", "0.0", 1),
        text.replace("mx.subtract(", "mx.subtract(0.0, ", 1),
        text.replace("    return (", "    return (0.0, ", 1),
        text + "# trailing spoof\n",
        text + "'import mlx.core as mx'\n",
        text + "open('owned','w')\n",
        text.replace("\n    ", "\n    # comment spoof\n    ", 1),
    )
    for changed in mutations:
        assert changed != text
        with pytest.raises(TensorMLXInspectionErrorV1, match="TMLX102"):
            inspect_tensor_mlx_source_v1(changed.encode("ascii"), fixture.bound_program,
                                         result.declarative_program_json_bytes)


def test_slice11_remove_add_reorder_statement_and_source_plan_mismatch_fail_atomically():
    fixture, _, _, result = artifact()
    lines = result.lowered_python_bytes.decode("ascii").splitlines()
    assignment_indices = [i for i, line in enumerate(lines) if line.startswith("    ") and " = " in line]
    a, b = assignment_indices[:2]
    variants = []
    removed = lines[:a] + lines[a+1:]; variants.append("\n".join(removed)+"\n")
    added = lines[:a] + [lines[a]] + lines[a:]; variants.append("\n".join(added)+"\n")
    reordered = list(lines); reordered[a], reordered[b] = reordered[b], reordered[a]; variants.append("\n".join(reordered)+"\n")
    for changed in variants:
        with pytest.raises(TensorMLXInspectionErrorV1):
            inspect_tensor_mlx_source_v1(changed.encode("ascii"), fixture.bound_program,
                                         result.declarative_program_json_bytes)
    forged_plan = result.declarative_program_json_bytes.replace(b'"mx.add"', b'"mx.subtract"', 1)
    with pytest.raises(TensorMLXInspectionErrorV1):
        inspect_tensor_mlx_source_v1(result.lowered_python_bytes, fixture.bound_program, forged_plan)
    forged_shape = result.declarative_program_json_bytes.replace(b'"shape":[1,2,4]', b'"shape":[1,2,8]', 1)
    with pytest.raises(TensorMLXInspectionErrorV1):
        inspect_tensor_mlx_source_v1(result.lowered_python_bytes, fixture.bound_program, forged_shape)


def test_slice11_inspection_failure_is_atomic_tmlx102_without_partial_artifact(monkeypatch):
    import relativity_kernel_dsl.tensor_mlx_source_v1 as source_module
    fixture, catalog, decision = inputs()
    observed = []
    def fail(*_):
        observed.append("inspection")
        raise TensorMLXInspectionErrorV1("injected inspection failure")
    monkeypatch.setattr(source_module, "inspect_tensor_mlx_source_v1", fail)
    with pytest.raises(TensorMLXSourceErrorV1, match="TMLX102: injected inspection failure"):
        generate_tensor_mlx_source_v1(fixture.module, fixture.bound_program, catalog, decision)
    assert observed == ["inspection"]


def test_slice11_forged_hash_inspection_metadata_and_capability_decision_are_rejected():
    fixture, catalog, decision, result = artifact()
    attacks = (
        replace(result, lowered_python_sha256="0"*64),
        replace(result, declarative_program_sha256="0"*64),
        replace(result, source_inspection=replace(result.source_inspection, node_count=0)),
        replace(result, metadata=replace(result.metadata, mlx_imported=True)),
        replace(result, shape_proof=replace(result.shape_proof, complete=False)),
        replace(result, tensor_abi=result.tensor_abi[:-1]),
    )
    for attacked in attacks:
        assert not validate_tensor_mlx_source_artifact_v1(
            fixture.module, fixture.bound_program, catalog, decision, attacked)
    stdlib = route_tensor_program_v1(
        fixture.module, fixture.bound_program, catalog,
        TensorExecutionModeV1.STDLIB_REFERENCE_ONLY)
    with pytest.raises(TensorMLXSourceErrorV1):
        generate_tensor_mlx_source_v1(
            fixture.module, fixture.bound_program, catalog, stdlib)
    with pytest.raises(FrozenInstanceError):
        result.metadata.mlx_imported = True


def test_slice11_hostile_source_ids_never_reach_python_identifiers_or_source():
    fixture, _, _, result = artifact()
    source = result.lowered_python_bytes.decode("ascii")
    source_names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    for identifier in (x.id.value for x in fixture.module.parameters + fixture.module.constants + fixture.module.operations):
        assert identifier not in source_names
    assert all(name.startswith(("v_", "t_")) and name.isidentifier()
               for name in result.source_inspection.arguments
               for _ in (0,))
    assert all(row.target.startswith(("v_", "t_")) and row.target.isidentifier()
               for row in result.source_inspection.statements)


def test_slice11_generation_and_inspection_do_not_import_mlx_even_with_import_sentinel():
    fixture, catalog, decision = inputs()
    sys.modules.pop("mlx", None); sys.modules.pop("mlx.core", None)
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        raise AssertionError(f"import attempted during generation/inspection: {name}")
    builtins.__import__ = blocked
    try:
        result = generate_tensor_mlx_source_v1(fixture.module, fixture.bound_program, catalog, decision)
        inspected = inspect_tensor_mlx_source_v1(result.lowered_python_bytes, fixture.bound_program,
                                                  result.declarative_program_json_bytes)
    finally:
        builtins.__import__ = original
    assert inspected == result.source_inspection
    assert "mlx" not in sys.modules and "mlx.core" not in sys.modules


def test_slice11_size_node_limits_and_no_source_execution():
    fixture, _, _, result = artifact()
    with pytest.raises(TensorMLXInspectionErrorV1):
        inspect_tensor_mlx_source_v1(b"#"*(1024*1024+1), fixture.bound_program,
                                     result.declarative_program_json_bytes)
    # Inspection only parses source; a dangerous trailing call is rejected, never run.
    marker = ROOT / "slice11-must-not-exist"
    changed = result.lowered_python_bytes + f"open({str(marker)!r}, 'w').write('x')\n".encode("ascii")
    with pytest.raises(TensorMLXInspectionErrorV1):
        inspect_tensor_mlx_source_v1(changed, fixture.bound_program,
                                     result.declarative_program_json_bytes)
    assert not marker.exists()


def test_slice11_deterministic_twice_concurrent_and_fresh_process():
    fixture, catalog, decision, first = artifact()
    payload = dump_tensor_mlx_source_artifact_v1(first)
    assert dump_tensor_mlx_source_artifact_v1(generate_tensor_mlx_source_v1(
        fixture.module, fixture.bound_program, catalog, decision)) == payload
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = tuple(pool.map(lambda _: dump_tensor_mlx_source_artifact_v1(artifact()[3]), range(16)))
    assert all(row == payload for row in rows)
    script = (
        "from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1 as b;"
        "from relativity_kernel_dsl.tensor_router_v1 import *;"
        "from relativity_kernel_dsl.tensor_ir_v1 import TensorOpcodeV1;"
        "from relativity_kernel_dsl.tensor_shapes_v1 import dump_bound_tensor_program_v1 as d;"
        "from relativity_kernel_dsl.tensor_mlx_source_v1 import *;import hashlib;f=b();p=TensorProfileV1.F32_DENSE_RANK_0_4;"
        "a=tuple((o,p) for o in TensorOpcodeV1);c=TensorCapabilityCatalogV1('relativity.tensor-capability-catalog/v1',TensorPlatformV1.MACOS,True,f.module_sha256,hashlib.sha256(d(f.bound_program)).hexdigest(),a,tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in a));"
        "r=route_tensor_program_v1(f.module,f.bound_program,c,TensorExecutionModeV1.MLX_ONLY);"
        "print(hashlib.sha256(dump_tensor_mlx_source_artifact_v1(generate_tensor_mlx_source_v1(f.module,f.bound_program,c,r))).hexdigest())")
    env = dict(os.environ); env["PYTHONPATH"] = str(ROOT/"src") + os.pathsep + str(ROOT)
    observed = subprocess.check_output([sys.executable,"-c",script],cwd=ROOT,env=env,text=True).strip()
    assert observed == hashlib.sha256(payload).hexdigest()


def test_slice11_inspector_import_graph_has_no_emitter_dependency_or_mlx():
    path = ROOT / "src/relativity_kernel_dsl/tensor_mlx_inspection_v1.py"
    tree = ast.parse(path.read_text("utf-8"))
    imports = tuple(alias.name for node in ast.walk(tree) if isinstance(node,(ast.Import,ast.ImportFrom)) for alias in node.names)
    assert not any("tensor_mlx_source_v1" in name or name == "mlx" or name.startswith("mlx.") for name in imports)
