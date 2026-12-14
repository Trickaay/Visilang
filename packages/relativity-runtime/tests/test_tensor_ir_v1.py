from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    BroadcastToAttributesV1,
    DTypeV1,
    LayerNormAttributesV1,
    MatmulAttributesV1,
    NoAttributesV1,
    ReductionAttributesV1,
    SoftmaxLastAttributesV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorConstantV1,
    TensorDimensionSymbolIdV1,
    TensorDimensionSymbolV1,
    TensorModuleV1,
    TensorOpcodeV1,
    TensorOperationV1,
    TensorOriginKindV1,
    TensorOriginV1,
    TensorParameterV1,
    TensorResultV1,
    TensorTypeV1,
    TensorValueIdV1,
    dump_tensor_module_v1,
    tensor_module_sha256_v1,
    validate_tensor_module_v1,
)


def origin(line: int, column: int = 1, source_id: str = "tensor/slice1") -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, source_id, line, column)


def value_id(value: str) -> TensorValueIdV1:
    return TensorValueIdV1(value)


def scalar_type() -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, ())


def valid_module() -> TensorModuleV1:
    return TensorModuleV1(
        "relativity.tensor-ir/v1",
        "tensor/slice1",
        (TensorDimensionSymbolV1(TensorDimensionSymbolIdV1("batch"), 1, 8),),
        (TensorParameterV1(value_id("x"), scalar_type(), origin(2), (origin(1),)),),
        (),
        (TensorOperationV1(
            value_id("neg"), TensorOpcodeV1.NEG, (value_id("x"),),
            NoAttributesV1(), scalar_type(), origin(3),
        ),),
        (TensorResultV1(value_id("neg")),),
        origin(1),
    )


def codes(module: object) -> tuple[str, ...]:
    return tuple(item.code for item in validate_tensor_module_v1(module))


def test_slice1_record_inventory_is_exact_frozen_slotted_and_tuple_owned():
    inventory = {
        TensorModuleV1: ("schema", "source_id", "dimension_symbols", "parameters", "constants", "operations", "results", "origin"),
        TensorValueIdV1: ("value",),
        TensorDimensionSymbolIdV1: ("value",),
        TensorOriginV1: ("kind", "source_id", "line", "column"),
        TensorDimensionSymbolV1: ("id", "lower_bound", "upper_bound"),
        StaticDimensionV1: ("value",),
        SymbolicDimensionV1: ("symbol_id",),
        TensorTypeV1: ("dtype", "shape"),
        TensorParameterV1: ("id", "type", "origin", "provenance"),
        TensorConstantV1: ("id", "type", "data_le_hex", "data_sha256", "origin", "provenance"),
        TensorOperationV1: ("id", "opcode", "operands", "attributes", "result_type", "origin"),
        TensorResultV1: ("value_id",),
        NoAttributesV1: (),
        BroadcastToAttributesV1: ("shape",),
        MatmulAttributesV1: ("transpose_lhs", "transpose_rhs"),
        ReductionAttributesV1: ("axes", "keepdims"),
        SoftmaxLastAttributesV1: (),
        LayerNormAttributesV1: ("normalized_rank", "epsilon_le_hex"),
    }
    for record, names in inventory.items():
        assert tuple(field.name for field in fields(record)) == names
        assert record.__dataclass_params__.frozen
        assert "__dict__" not in record.__slots__

    module = valid_module()
    with pytest.raises(FrozenInstanceError):
        module.schema = "changed"
    with pytest.raises((AttributeError, TypeError)):
        module.extra = "impossible"
    assert all(type(getattr(module, name)) is tuple for name in (
        "dimension_symbols", "parameters", "constants", "operations", "results"))
    assert type(module.operations[0].operands) is tuple
    assert type(module.parameters[0].provenance) is tuple


def test_slice1_enums_are_closed_and_dialect_local():
    assert tuple(item.value for item in DTypeV1) == ("F32",)
    assert tuple(item.value for item in TensorOpcodeV1) == (
        "NEG", "ADD", "SUB", "MUL", "DIV", "EXP", "TANH", "SQRT",
        "GELU_TANH", "BROADCAST_TO", "MATMUL", "REDUCE_SUM",
        "REDUCE_MEAN", "REDUCE_MAX", "SOFTMAX_LAST", "LAYER_NORM",
    )
    from relativity_kernel_dsl import _ir_model
    assert TensorValueIdV1 is not _ir_model.NodeId
    assert TensorDimensionSymbolIdV1 is not _ir_model.NodeId


def test_slice1_valid_neg_ssa_is_canonical_and_hash_stable():
    module = valid_module()
    assert validate_tensor_module_v1(module) == ()
    dumped = dump_tensor_module_v1(module)
    assert type(dumped) is bytes
    assert dumped == (
        b'{"constants":[],"dimension_symbols":[{"id":{"kind":"TensorDimensionSymbolIdV1","value":"batch"},'
        b'"kind":"TensorDimensionSymbolV1","lower_bound":1,"upper_bound":8}],"kind":"TensorModuleV1",'
        b'"operations":[{"attributes":{"kind":"NoAttributesV1"},"id":{"kind":"TensorValueIdV1",'
        b'"value":"neg"},"kind":"TensorOperationV1","opcode":"NEG","operands":[{"kind":"TensorValueIdV1",'
        b'"value":"x"}],"origin":{"column":1,"kind":"SOURCE","line":3,"record_kind":"TensorOriginV1",'
        b'"source_id":"tensor/slice1"},"result_type":{"dtype":"F32","kind":"TensorTypeV1","shape":[]}}],'
        b'"origin":{"column":1,"kind":"SOURCE","line":1,"record_kind":"TensorOriginV1","source_id":'
        b'"tensor/slice1"},"parameters":[{"id":{"kind":"TensorValueIdV1","value":"x"},"kind":'
        b'"TensorParameterV1","origin":{"column":1,"kind":"SOURCE","line":2,"record_kind":"TensorOriginV1",'
        b'"source_id":"tensor/slice1"},"provenance":[{"column":1,"kind":"SOURCE","line":1,"record_kind":'
        b'"TensorOriginV1","source_id":"tensor/slice1"}],"type":{"dtype":"F32","kind":"TensorTypeV1",'
        b'"shape":[]}}],"results":[{"kind":"TensorResultV1","value_id":{"kind":"TensorValueIdV1",'
        b'"value":"neg"}}],"schema":"relativity.tensor-ir/v1","source_id":"tensor/slice1"}\n'
    )
    assert dumped.decode("ascii") == json.dumps(
        json.loads(dumped), ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    expected_hash = hashlib.sha256(dumped).hexdigest()
    assert tensor_module_sha256_v1(module) == expected_hash
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: dump_tensor_module_v1(module), range(64))) == {dumped}
        assert set(pool.map(lambda _: tensor_module_sha256_v1(module), range(64))) == {expected_hash}


def test_slice1_dump_is_stable_across_fresh_hash_seeds():
    repo = Path(__file__).resolve().parents[1]
    script = r'''from relativity_kernel_dsl.tensor_ir_v1 import *
def o(n): return TensorOriginV1(TensorOriginKindV1.SOURCE,"tensor/slice1",n,1)
def i(s): return TensorValueIdV1(s)
def t(): return TensorTypeV1(DTypeV1.F32,())
m=TensorModuleV1("relativity.tensor-ir/v1","tensor/slice1",(TensorDimensionSymbolV1(TensorDimensionSymbolIdV1("batch"),1,8),),(TensorParameterV1(i("x"),t(),o(2),(o(1),)),),(),(TensorOperationV1(i("neg"),TensorOpcodeV1.NEG,(i("x"),),NoAttributesV1(),t(),o(3)),),(TensorResultV1(i("neg")),),o(1))
sys.stdout.buffer.write(dump_tensor_module_v1(m))'''
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(repo / "src")
        completed = subprocess.run(
            [sys.executable, "-c", "import sys\n" + script], cwd=repo, env=env,
            check=True, capture_output=True,
        )
        outputs.append(completed.stdout)
    assert outputs == [dump_tensor_module_v1(valid_module())] * 2


@pytest.mark.parametrize("attack", (
    "wrong_root", "mutable_collection", "aliased_record", "cycle", "custom",
    "throwing", "subclass", "bool_bound", "bool_dimension", "bool_matmul_flag",
    "bad_dtype", "bad_opcode", "bad_neg_attributes", "bad_provenance_shape",
))
def test_slice1_nonexact_or_nonimmutable_record_trees_fail_closed_as_tir001(attack):
    module = valid_module()
    if attack == "wrong_root":
        bad = object()
    elif attack == "mutable_collection":
        bad = module
        object.__setattr__(bad, "operations", list(bad.operations))
    elif attack == "aliased_record":
        shared = value_id("x")
        bad = replace(module, parameters=(replace(module.parameters[0], id=shared),),
                      operations=(replace(module.operations[0], operands=(shared,)),))
    elif attack == "cycle":
        bad = module
        object.__setattr__(bad.origin, "source_id", bad)
    elif attack == "custom":
        bad = replace(module, source_id=object())
    elif attack == "throwing":
        class Throwing:
            def __getattribute__(self, name):
                raise RuntimeError("boom")
        bad = replace(module, source_id=Throwing())
    elif attack == "subclass":
        class ValueSubclass(TensorValueIdV1):
            pass
        bad = replace(module, results=(TensorResultV1(ValueSubclass("neg")),))
    elif attack == "bool_bound":
        bad = replace(module, dimension_symbols=(replace(module.dimension_symbols[0], lower_bound=True),))
    elif attack == "bool_dimension":
        bad_type = TensorTypeV1(DTypeV1.F32, (StaticDimensionV1(True),))
        bad = replace(module, parameters=(replace(module.parameters[0], type=bad_type),))
    elif attack == "bool_matmul_flag":
        bad = replace(module, operations=(replace(
            module.operations[0], opcode=TensorOpcodeV1.MATMUL,
            attributes=MatmulAttributesV1(1, False)),))
    elif attack == "bad_dtype":
        bad_type = TensorTypeV1("F32", ())
        bad = replace(module, parameters=(replace(module.parameters[0], type=bad_type),))
    elif attack == "bad_opcode":
        bad = replace(module, operations=(replace(module.operations[0], opcode="NEG"),))
    elif attack == "bad_neg_attributes":
        bad = replace(module, operations=(replace(
            module.operations[0], attributes=SoftmaxLastAttributesV1()),))
    else:
        bad = replace(module, parameters=(replace(module.parameters[0], provenance=origin(1)),))
    assert codes(bad)[0] == "TIR001"
    with pytest.raises(ValueError, match="TIR001"):
        dump_tensor_module_v1(bad)


@pytest.mark.parametrize("text", ("", "nul\x00id", "caf\u00e9", "\u03bb", "x" * 257))
def test_slice1_hostile_value_and_dimension_ids_are_tir002(text):
    module = valid_module()
    bad_value = replace(module, parameters=(replace(module.parameters[0], id=value_id(text)),))
    assert "TIR002" in codes(bad_value)
    bad_symbol = replace(module, dimension_symbols=(replace(
        module.dimension_symbols[0], id=TensorDimensionSymbolIdV1(text)),))
    assert "TIR002" in codes(bad_symbol)


@pytest.mark.parametrize("source_id", ("", "bad\x00source", "tensor/\u03bb", "x" * 257))
def test_slice1_hostile_or_nonascii_source_ids_are_tir001(source_id):
    module = replace(valid_module(), source_id=source_id)
    assert codes(module)[0] == "TIR001"


def test_slice1_symbolic_dimension_references_must_be_declared():
    module = valid_module()
    symbolic = TensorTypeV1(
        DTypeV1.F32, (SymbolicDimensionV1(TensorDimensionSymbolIdV1("missing")),))
    bad = replace(module, parameters=(replace(module.parameters[0], type=symbolic),))
    assert codes(bad) == ("TIR002",)


@pytest.mark.parametrize("attack", (
    "duplicate_symbol", "parameter_constant_duplicate", "operation_reassigns",
    "unknown_operand", "forward_operand", "self_operand", "unknown_result",
    "duplicate_result", "empty_results", "op_operand_alias", "op_result_alias",
))
def test_slice1_identity_and_structural_ssa_attacks_are_tir002(attack):
    module = valid_module()
    parameter = module.parameters[0]
    operation = module.operations[0]
    if attack == "duplicate_symbol":
        duplicate = TensorDimensionSymbolV1(TensorDimensionSymbolIdV1("batch"), 0, 1)
        bad = replace(module, dimension_symbols=module.dimension_symbols + (duplicate,))
    elif attack == "parameter_constant_duplicate":
        constant = TensorConstantV1(value_id("x"), scalar_type(), "", "", origin(2), ())
        bad = replace(module, constants=(constant,))
    elif attack == "operation_reassigns":
        bad = replace(module, operations=(replace(operation, id=value_id("x")),))
    elif attack == "unknown_operand":
        bad = replace(module, operations=(replace(operation, operands=(value_id("missing"),)),))
    elif attack == "forward_operand":
        first = TensorOperationV1(value_id("first"), TensorOpcodeV1.NEG,
                                  (value_id("later"),), NoAttributesV1(),
                                  scalar_type(), origin(3))
        later = TensorOperationV1(value_id("later"), TensorOpcodeV1.NEG,
                                  (value_id("x"),), NoAttributesV1(),
                                  scalar_type(), origin(4))
        bad = replace(module, operations=(first, later), results=(TensorResultV1(value_id("later")),))
    elif attack == "self_operand":
        bad = replace(module, operations=(replace(operation, operands=(value_id("neg"),)),))
    elif attack == "unknown_result":
        bad = replace(module, results=(TensorResultV1(value_id("missing")),))
    elif attack == "duplicate_result":
        bad = replace(module, results=module.results + (TensorResultV1(value_id("neg")),))
    elif attack == "empty_results":
        bad = replace(module, results=())
    elif attack == "op_operand_alias":
        shared = value_id("neg")
        bad = replace(module, operations=(replace(operation, id=shared, operands=(shared,)),))
    else:
        shared = value_id("neg")
        bad = replace(module, operations=(replace(operation, id=shared),),
                      results=(TensorResultV1(shared),))
    if attack in ("op_operand_alias", "op_result_alias"):
        assert codes(bad)[0] == "TIR001"
    else:
        assert "TIR002" in codes(bad)


@pytest.mark.parametrize("attack", (
    "kind_string", "wrong_source", "line_zero", "line_bool", "column_zero",
    "column_bool", "provenance_source", "module_origin_source",
))
def test_slice1_origin_and_provenance_mismatch_is_tir003(attack):
    module = valid_module()
    parameter = module.parameters[0]
    if attack == "kind_string":
        changed = TensorOriginV1("SOURCE", module.source_id, 2, 1)
        bad = replace(module, parameters=(replace(parameter, origin=changed),))
    elif attack == "wrong_source":
        bad = replace(module, parameters=(replace(parameter, origin=origin(2, source_id="other")),))
    elif attack == "line_zero":
        bad = replace(module, parameters=(replace(parameter, origin=origin(0)),))
    elif attack == "line_bool":
        bad = replace(module, parameters=(replace(parameter,
            origin=TensorOriginV1(TensorOriginKindV1.SOURCE, module.source_id, True, 1)),))
    elif attack == "column_zero":
        bad = replace(module, parameters=(replace(parameter, origin=origin(2, 0)),))
    elif attack == "column_bool":
        bad = replace(module, parameters=(replace(parameter,
            origin=TensorOriginV1(TensorOriginKindV1.SOURCE, module.source_id, 2, True)),))
    elif attack == "provenance_source":
        bad = replace(module, parameters=(replace(parameter,
            provenance=(origin(1, source_id="other"),)),))
    else:
        bad = replace(module, origin=origin(1, source_id="other"))
    assert "TIR003" in codes(bad)


def test_slice1_declaration_and_result_order_are_preserved_not_sorted():
    module = valid_module()
    second_parameter = TensorParameterV1(value_id("a"), scalar_type(), origin(2, 2), ())
    second_operation = TensorOperationV1(
        value_id("z"), TensorOpcodeV1.NEG, (value_id("neg"),), NoAttributesV1(),
        scalar_type(), origin(4),
    )
    ordered = replace(
        module,
        parameters=(module.parameters[0], second_parameter),
        operations=(module.operations[0], second_operation),
        results=(TensorResultV1(value_id("z")), TensorResultV1(value_id("neg"))),
    )
    parsed = json.loads(dump_tensor_module_v1(ordered))
    assert [item["id"]["value"] for item in parsed["parameters"]] == ["x", "a"]
    assert [item["id"]["value"] for item in parsed["operations"]] == ["neg", "z"]
    assert [item["value_id"]["value"] for item in parsed["results"]] == ["z", "neg"]


def test_slice1_source_has_no_typed_layout_numpy_mlx_imports_and_no_root_export():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "src" / "relativity_kernel_dsl" / "tensor_ir_v1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    for forbidden in ("_ir_model", "typed_ir", "layout_ir", "numpy", "mlx"):
        assert forbidden not in lowered
    package_root = (repo / "src" / "relativity_kernel_dsl" / "__init__.py").read_text(encoding="utf-8")
    assert "tensor_ir_v1" not in package_root
