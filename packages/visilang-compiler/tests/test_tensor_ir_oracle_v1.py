"""TensorIR-v1 Slice 8 independent whole-program stdlib oracle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib
import ast
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    BroadcastToAttributesV1, DTypeV1, LayerNormAttributesV1, MatmulAttributesV1,
    NoAttributesV1, ReductionAttributesV1, SoftmaxLastAttributesV1,
    StaticDimensionV1, SymbolicDimensionV1, TensorConstantV1,
    TensorDimensionSymbolIdV1, TensorDimensionSymbolV1, TensorModuleV1,
    TensorOpcodeV1, TensorOperationV1, TensorOriginKindV1, TensorOriginV1,
    TensorParameterV1, TensorResultV1, TensorTypeV1, TensorValueIdV1,
)
from relativity_kernel_dsl.tensor_ops_v1 import (
    TensorInputV1, execute_elementwise_tensor_v1, execute_matmul_tensor_v1,
    execute_normalization_tensor_v1, execute_reduction_tensor_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1
from relativity_kernel_dsl.tensor_oracle_v1 import (
    OracleTensorInputV1, TensorOracleErrorV1, TensorOracleResultV1,
    dump_tensor_oracle_result_v1, execute_tensor_oracle_v1,
    validate_tensor_oracle_result_v1,
)


def vid(name: str) -> TensorValueIdV1:
    return TensorValueIdV1(name)


def sid(name: str) -> TensorDimensionSymbolIdV1:
    return TensorDimensionSymbolIdV1(name)


def origin(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice8", line, 1)


def tt(*shape: int | str) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(
        SymbolicDimensionV1(sid(x)) if type(x) is str else StaticDimensionV1(x)
        for x in shape
    ))


def clone_type(value: TensorTypeV1) -> TensorTypeV1:
    return TensorTypeV1(value.dtype, tuple(
        StaticDimensionV1(x.value) if type(x) is StaticDimensionV1
        else SymbolicDimensionV1(sid(x.symbol_id.value)) for x in value.shape
    ))


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def fbytes(values) -> bytes:
    return b"".join(struct.pack("<f", f32(value)) for value in values)


def inp(name: str, value_type: TensorTypeV1, values) -> OracleTensorInputV1:
    data = fbytes(values)
    return OracleTensorInputV1(vid(name), clone_type(value_type), data, hashlib.sha256(data).hexdigest())


def param(name: str, value_type: TensorTypeV1, line: int) -> TensorParameterV1:
    return TensorParameterV1(vid(name), clone_type(value_type), origin(line), ())


def const(name: str, value_type: TensorTypeV1, values, line: int) -> TensorConstantV1:
    data = fbytes(values)
    return TensorConstantV1(
        vid(name), clone_type(value_type), data.hex(), hashlib.sha256(data).hexdigest(), origin(line), ())


def op(name, opcode, operands, attrs, result_type, line):
    return TensorOperationV1(
        vid(name), opcode, tuple(vid(x) for x in operands), attrs,
        clone_type(result_type), origin(line),
    )


def mixed_fixture(symbolic: bool = False):
    n = "n" if symbolic else 2
    symbols = (TensorDimensionSymbolV1(sid("n"), 0, 4),) if symbolic else ()
    x_type, w_type = tt(n, 3), tt(1, 3, 4)
    gamma_type, beta_type = tt(4), tt(4)
    bias_type = tt(1, 1, 4)
    operations = (
        op("xb", TensorOpcodeV1.BROADCAST_TO, ("x",),
           BroadcastToAttributesV1(clone_type(tt(1, n, 3)).shape), tt(1, n, 3), 7),
        op("mm", TensorOpcodeV1.MATMUL, ("xb", "w"), MatmulAttributesV1(False, False), tt(1, n, 4), 8),
        op("biasb", TensorOpcodeV1.BROADCAST_TO, ("bias",),
           BroadcastToAttributesV1(clone_type(tt(1, n, 4)).shape), tt(1, n, 4), 9),
        op("added", TensorOpcodeV1.ADD, ("mm", "biasb"), NoAttributesV1(), tt(1, n, 4), 10),
        op("norm", TensorOpcodeV1.LAYER_NORM, ("added", "gamma", "beta"),
           LayerNormAttributesV1(1, struct.pack("<f", f32(1e-5)).hex()), tt(1, n, 4), 11),
        op("gelu", TensorOpcodeV1.GELU_TANH, ("norm",), NoAttributesV1(), tt(1, n, 4), 12),
        op("prob", TensorOpcodeV1.SOFTMAX_LAST, ("gelu",), SoftmaxLastAttributesV1(), tt(1, n, 4), 13),
        op("sum", TensorOpcodeV1.REDUCE_SUM, ("prob",), ReductionAttributesV1((2,), False), tt(1, n), 14),
        op("mean", TensorOpcodeV1.REDUCE_MEAN, ("sum",), ReductionAttributesV1((0, 1), False), tt(), 15),
        op("dead", TensorOpcodeV1.NEG, ("x",), NoAttributesV1(), tt(n, 3), 16),
    )
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice8", symbols,
        (param("x", x_type, 2), param("w", w_type, 3), param("gamma", gamma_type, 4),
         param("beta", beta_type, 5)),
        (const("bias", bias_type, tuple(0.25 * (i - 1) for i in range(4)), 6),),
        operations,
        (TensorResultV1(vid("prob")), TensorResultV1(vid("sum")), TensorResultV1(vid("mean"))),
        origin(1),
    )
    bindings = ((sid("n"), 2),) if symbolic else ()
    inputs = (
        inp("x", tt(2, 3), (-1.0, 0.5, 2.0, 3.0, -2.0, 1.0)),
        inp("w", w_type, tuple((i % 7 - 3) * 0.25 for i in range(12))),
        inp("gamma", gamma_type, (1.0, 0.5, 1.5, -0.75)),
        inp("beta", beta_type, (0.0, 0.25, -0.5, 0.75)),
    )
    return module, bind_tensor_module_v1(module, bindings), inputs


def decode(data: bytes):
    return tuple(x[0] for x in struct.iter_unpack("<f", data))


def code(program, inputs, **budgets):
    with pytest.raises(TensorOracleErrorV1) as caught:
        execute_tensor_oracle_v1(program, inputs, **budgets)
    return caught.value.code


def test_slice8_mixed_whole_program_symbolic_dead_node_multi_output_and_evidence():
    module, program, inputs = mixed_fixture(symbolic=True)
    result = execute_tensor_oracle_v1(program, inputs)
    assert isinstance(result, TensorOracleResultV1)
    assert tuple(x.value_id.value for x in result.outputs) == ("prob", "sum", "mean")
    assert result.executed_operation_ids == ("xb", "mm", "biasb", "added", "norm", "gelu", "prob", "sum", "mean")
    assert result.omitted_operation_ids == ("dead",)
    assert result.executed_value_ids == ("x", "w", "gamma", "beta", "bias", "xb", "mm", "biasb", "added", "norm", "gelu", "prob", "sum", "mean")
    assert result.omitted_value_ids == ("dead",)
    assert tuple(x.value_id.value for x in result.checkpoints) == result.executed_value_ids
    assert all(x.all_finite and len(x.data_le_bytes) == math.prod(x.shape) * 4 for x in result.checkpoints)
    assert result.budget_facts.declared_value_count == len(program.values)
    assert result.budget_facts.executed_operation_count == 9
    assert result.claims.numpy_normative is False
    assert result.claims.mlx_executed is False
    assert result.claims.native_execution is False
    assert validate_tensor_oracle_result_v1(program, inputs, result) == ()
    assert dump_tensor_oracle_result_v1(result) == dump_tensor_oracle_result_v1(result)
    with pytest.raises(FrozenInstanceError):
        result.outputs[0].data_sha256 = "0" * 64
    assert module.results[0].value_id.value == "prob"


def test_slice8_candidate_inference_and_evaluators_can_be_poisoned(monkeypatch):
    _, program, inputs = mixed_fixture()
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    for name in (
        "infer_tensor_operation_type_v1", "validate_bound_tensor_ops_v1",
        "execute_elementwise_tensor_v1", "execute_matmul_tensor_v1",
        "execute_reduction_tensor_v1", "execute_normalization_tensor_v1",
    ):
        monkeypatch.setattr(candidate, name, lambda *a, _name=name, **k: (_ for _ in ()).throw(AssertionError(_name)))
    assert len(execute_tensor_oracle_v1(program, inputs).outputs) == 3


def test_slice8_every_mixed_checkpoint_matches_the_corresponding_focused_executor():
    _, program, inputs = mixed_fixture()
    oracle = execute_tensor_oracle_v1(program, inputs)
    checkpoint = {item.value_id.value: item for item in oracle.checkpoints}
    operations = {item.id.value: item for item in program.bound_module.operations}
    for operation_id in oracle.executed_operation_ids:
        operation = operations[operation_id]
        operand_types = tuple(checkpoint[item.value].tensor_type for item in operation.operands)
        parameters = tuple(param(item.value, value_type, index + 2)
                           for index, (item, value_type) in enumerate(zip(operation.operands, operand_types)))
        isolated = TensorModuleV1(
            "relativity.tensor-ir/v1", "tensor/slice8", (), parameters, (),
            (TensorOperationV1(vid("out"), operation.opcode,
                               tuple(vid(item.value) for item in operation.operands),
                               operation.attributes, clone_type(operation.result_type), origin(20)),),
            (TensorResultV1(vid("out")),), origin(1),
        )
        candidate_inputs = tuple(TensorInputV1(
            vid(item.value), clone_type(value_type), checkpoint[item.value].data_le_bytes,
            checkpoint[item.value].data_sha256,
        ) for item, value_type in zip(operation.operands, operand_types))
        isolated_program = bind_tensor_module_v1(isolated, ())
        if operation.opcode is TensorOpcodeV1.MATMUL:
            candidate = execute_matmul_tensor_v1(isolated_program, candidate_inputs).outputs[0]
        elif operation.opcode in (TensorOpcodeV1.REDUCE_SUM, TensorOpcodeV1.REDUCE_MEAN,
                                  TensorOpcodeV1.REDUCE_MAX):
            candidate = execute_reduction_tensor_v1(isolated_program, candidate_inputs).outputs[0]
        elif operation.opcode in (TensorOpcodeV1.EXP, TensorOpcodeV1.TANH,
                                  TensorOpcodeV1.SQRT, TensorOpcodeV1.GELU_TANH,
                                  TensorOpcodeV1.SOFTMAX_LAST, TensorOpcodeV1.LAYER_NORM):
            candidate = execute_normalization_tensor_v1(isolated_program, candidate_inputs).outputs[0]
        else:
            candidate = execute_elementwise_tensor_v1(isolated_program, candidate_inputs)[0]
        assert candidate.data_le_bytes == checkpoint[operation_id].data_le_bytes


def test_slice8_oracle_poison_does_not_affect_focused_candidate_executor(monkeypatch):
    import relativity_kernel_dsl.tensor_oracle_v1 as oracle
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2), 2),), (),
        (op("out", TensorOpcodeV1.NEG, ("x",), NoAttributesV1(), tt(2), 3),),
        (TensorResultV1(vid("out")),), origin(1),
    )
    program = bind_tensor_module_v1(module, ())
    data = fbytes((1.0, -2.0))
    candidate_input = TensorInputV1(vid("x"), tt(2), data, hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(oracle, "execute_tensor_oracle_v1", lambda *a, **k: (_ for _ in ()).throw(AssertionError("oracle")))
    assert decode(execute_elementwise_tensor_v1(program, (candidate_input,))[0].data_le_bytes) == (-1.0, 2.0)


def test_slice8_all_opcodes_scalar_formulas_and_focused_executor_agree():
    # The mixed graph exercises broadcast, matmul, add, layernorm, gelu, softmax,
    # sum and mean. Small separate graphs cover remaining exact elementary ops.
    elementary = (
        (TensorOpcodeV1.NEG, ("x",), (-2.0, 4.0)),
        (TensorOpcodeV1.ADD, ("x", "y"), (4.0, -2.0)),
        (TensorOpcodeV1.SUB, ("x", "y"), (0.0, -6.0)),
        (TensorOpcodeV1.MUL, ("x", "y"), (4.0, -8.0)),
        (TensorOpcodeV1.DIV, ("x", "y"), (1.0, -2.0)),
    )
    for opcode, operands, expected in elementary:
        parameters = (param("x", tt(2), 2),) + (() if len(operands) == 1 else (param("y", tt(2), 3),))
        operation = op("out", opcode, operands, NoAttributesV1(), tt(2), 4)
        module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (), parameters, (),
                                (operation,), (TensorResultV1(vid("out")),), origin(1))
        supplied = (inp("x", tt(2), (2.0, -4.0)),) + (() if len(operands) == 1 else (inp("y", tt(2), (2.0, 2.0)),))
        assert decode(execute_tensor_oracle_v1(bind_tensor_module_v1(module, ()), supplied).outputs[0].data_le_bytes) == expected

    for opcode, values, expected in (
        (TensorOpcodeV1.EXP, (0.0, 1.0), tuple(f32(math.exp(x)) for x in (0.0, 1.0))),
        (TensorOpcodeV1.TANH, (-1.0, 1.0), tuple(f32(math.tanh(x)) for x in (-1.0, 1.0))),
        (TensorOpcodeV1.SQRT, (0.0, 4.0), (0.0, 2.0)),
    ):
        module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
            (param("x", tt(2), 2),), (), (op("out", opcode, ("x",), NoAttributesV1(), tt(2), 3),),
            (TensorResultV1(vid("out")),), origin(1))
        actual = execute_tensor_oracle_v1(bind_tensor_module_v1(module, ()), (inp("x", tt(2), values),))
        assert decode(actual.outputs[0].data_le_bytes) == expected

    # REDUCE_MAX is deliberately tested with first-equal signed-zero preservation.
    module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2), 2),), (),
        (op("out", TensorOpcodeV1.REDUCE_MAX, ("x",), ReductionAttributesV1((0,), False), tt(), 3),),
        (TensorResultV1(vid("out")),), origin(1))
    answer = execute_tensor_oracle_v1(bind_tensor_module_v1(module, ()), (inp("x", tt(2), (-0.0, 0.0)),))
    assert answer.outputs[0].data_le_bytes == struct.pack("<f", -0.0)


def test_slice8_exact_inputs_constants_no_alias_and_canonical_hashes():
    _, program, inputs = mixed_fixture()
    result = execute_tensor_oracle_v1(program, inputs)
    assert result.input_canonical_bytes.endswith(b"\n")
    plain = json.loads(result.input_canonical_bytes)
    assert [x["value_id"] for x in plain["inputs"]] == ["x", "w", "gamma", "beta"]
    assert result.input_sha256 == hashlib.sha256(result.input_canonical_bytes).hexdigest()
    assert result.program_sha256 == hashlib.sha256(result.program_canonical_bytes).hexdigest()
    assert result.checkpoint_sha256 == hashlib.sha256(result.checkpoint_canonical_bytes).hexdigest()
    assert len({id(x.data_le_bytes) for x in result.checkpoints if x.data_le_bytes}) == len(
        [x for x in result.checkpoints if x.data_le_bytes])
    assert all(out.data_le_bytes is not result.checkpoints[result.executed_value_ids.index(out.value_id.value)].data_le_bytes
               for out in result.outputs if out.data_le_bytes)


def test_slice8_nonfinite_divzero_sqrtnegative_empty_invalid_and_atomic_budgets():
    def unary(opcode, shape=(1,)):
        module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
            (param("x", tt(*shape), 2),), (), (op("out", opcode, ("x",), NoAttributesV1(), tt(*shape), 3),),
            (TensorResultV1(vid("out")),), origin(1))
        return bind_tensor_module_v1(module, ())
    bad = struct.pack("<f", math.inf)
    assert code(unary(TensorOpcodeV1.NEG), (OracleTensorInputV1(vid("x"), tt(1), bad, hashlib.sha256(bad).hexdigest()),)) == "TIR012"
    assert code(unary(TensorOpcodeV1.SQRT), (inp("x", tt(1), (-1.0,)),)) == "TIR012"

    div_module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(1), 2), param("y", tt(1), 3)), (),
        (op("out", TensorOpcodeV1.DIV, ("x", "y"), NoAttributesV1(), tt(1), 4),),
        (TensorResultV1(vid("out")),), origin(1))
    assert code(bind_tensor_module_v1(div_module, ()), (inp("x", tt(1), (1.0,)), inp("y", tt(1), (-0.0,)))) == "TIR012"

    softmax = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2, 0), 2),), (),
        (op("out", TensorOpcodeV1.SOFTMAX_LAST, ("x",), SoftmaxLastAttributesV1(), tt(2, 0), 3),),
        (TensorResultV1(vid("out")),), origin(1))
    assert code(bind_tensor_module_v1(softmax, ()), (inp("x", tt(2, 0), ()),)) == "TIR012"

    _, program, inputs = mixed_fixture()
    for kwargs in (
        {"max_values": 1}, {"max_elements": 1}, {"max_operations": 1}, {"max_execution_steps": 1},
        {"max_values": True},
    ):
        assert code(program, inputs, **kwargs) == "TIR014"


def test_slice8_valid_zero_extent_programs_preserve_exact_empty_and_positive_zero_semantics():
    elementwise = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2, 0, 3), 2),), (),
        (op("out", TensorOpcodeV1.NEG, ("x",), NoAttributesV1(), tt(2, 0, 3), 3),),
        (TensorResultV1(vid("out")),), origin(1))
    empty = execute_tensor_oracle_v1(bind_tensor_module_v1(elementwise, ()),
                                     (inp("x", tt(2, 0, 3), ()),))
    assert empty.outputs[0].data_le_bytes == b""

    reduction = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2, 0), 2),), (),
        (op("out", TensorOpcodeV1.REDUCE_SUM, ("x",),
            ReductionAttributesV1((1,), False), tt(2), 3),),
        (TensorResultV1(vid("out")),), origin(1))
    zero = execute_tensor_oracle_v1(bind_tensor_module_v1(reduction, ()),
                                    (inp("x", tt(2, 0), ()),))
    assert zero.outputs[0].data_le_bytes == struct.pack("<ff", 0.0, 0.0)


def test_slice8_stale_stored_type_is_rejected_without_candidate_inference():
    _, program, inputs = mixed_fixture()
    operation = program.bound_module.operations[1]
    poisoned_module = replace(program.bound_module, operations=(program.bound_module.operations[0],
        replace(operation, result_type=tt(1, 2, 3))) + program.bound_module.operations[2:])
    poisoned = replace(program, bound_module=poisoned_module)
    assert code(poisoned, inputs) == "TIR005"


def test_slice8_determinism_concurrency_and_fresh_process():
    _, program, inputs = mixed_fixture()
    expected = dump_tensor_oracle_result_v1(execute_tensor_oracle_v1(program, inputs))
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: dump_tensor_oracle_result_v1(execute_tensor_oracle_v1(program, inputs)), range(24)))
    assert all(item == expected for item in observed)

    repo = Path(__file__).resolve().parents[1]
    script = """
import hashlib
from tests.test_tensor_ir_oracle_v1 import mixed_fixture
from relativity_kernel_dsl.tensor_oracle_v1 import execute_tensor_oracle_v1,dump_tensor_oracle_result_v1
_,p,i=mixed_fixture(True)
print(hashlib.sha256(dump_tensor_oracle_result_v1(execute_tensor_oracle_v1(p,i))).hexdigest())
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repo / "src") + os.pathsep + str(repo)
    first = subprocess.check_output([sys.executable, "-c", script], cwd=repo, env=environment, text=True).strip()
    second = subprocess.check_output([sys.executable, "-c", script], cwd=repo, env=environment, text=True).strip()
    assert first == second == hashlib.sha256(dump_tensor_oracle_result_v1(
        execute_tensor_oracle_v1(*mixed_fixture(True)[1:]))).hexdigest()


def numpy_differential_evidence():
    """Optional test-only evidence; NumPy is never a normative dependency."""
    try:
        numpy = importlib.import_module("numpy")
    except ImportError:
        return {"available": False, "version": None, "numpy": None}
    return {"available": True, "version": numpy.__version__, "numpy": numpy}


def test_slice8_optional_numpy_differential_and_malicious_numpy_cannot_affect_stdlib(monkeypatch):
    evidence = numpy_differential_evidence()
    if evidence["available"]:
        np = evidence["numpy"]
        assert type(evidence["version"]) is str and evidence["version"]
        module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
            (param("x", tt(4), 2),), (),
            (op("out", TensorOpcodeV1.TANH, ("x",), NoAttributesV1(), tt(4), 3),),
            (TensorResultV1(vid("out")),), origin(1))
        values = (-2.0, -0.0, 0.5, 3.0)
        actual = decode(execute_tensor_oracle_v1(bind_tensor_module_v1(module, ()), (inp("x", tt(4), values),)).outputs[0].data_le_bytes)
        expected = np.tanh(np.asarray(values, dtype=np.float32)).astype(np.float32)
        assert np.allclose(np.asarray(actual, dtype=np.float32), expected, rtol=2e-6, atol=2e-7)

        # Elementary float32 is exact evidence, not tolerance-based evidence.
        add_module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
            (param("x", tt(4), 2), param("y", tt(4), 3)), (),
            (op("out", TensorOpcodeV1.ADD, ("x", "y"), NoAttributesV1(), tt(4), 4),),
            (TensorResultV1(vid("out")),), origin(1))
        left, right = (1.0, -2.0, 0.25, -0.0), (2.0, 0.5, -0.25, 0.0)
        add_actual = execute_tensor_oracle_v1(
            bind_tensor_module_v1(add_module, ()),
            (inp("x", tt(4), left), inp("y", tt(4), right))).outputs[0].data_le_bytes
        add_expected = np.add(np.asarray(left, dtype=np.float32),
                              np.asarray(right, dtype=np.float32), dtype=np.float32)
        assert add_actual == add_expected.astype("<f4", copy=False).tobytes()

        # MATMUL and the normalization chain are explicitly nonnormative,
        # tolerance-based evidence because library kernels may reassociate/FMA.
        _, mixed_program, mixed_inputs = mixed_fixture()
        mixed = execute_tensor_oracle_v1(mixed_program, mixed_inputs)
        x = np.asarray(decode(mixed_inputs[0].data_le_bytes), dtype=np.float32).reshape(2, 3)
        w = np.asarray(decode(mixed_inputs[1].data_le_bytes), dtype=np.float32).reshape(1, 3, 4)
        gamma = np.asarray(decode(mixed_inputs[2].data_le_bytes), dtype=np.float32)
        beta = np.asarray(decode(mixed_inputs[3].data_le_bytes), dtype=np.float32)
        bias = np.asarray((-0.25, 0.0, 0.25, 0.5), dtype=np.float32).reshape(1, 1, 4)
        mm = np.matmul(x.reshape(1, 2, 3), w).astype(np.float32)
        added = np.add(mm, np.broadcast_to(bias, (1, 2, 4)), dtype=np.float32)
        mean = np.sum(added, axis=-1, keepdims=True, dtype=np.float32) / np.float32(4)
        differences = np.subtract(added, mean, dtype=np.float32)
        variance = np.sum(np.multiply(differences, differences, dtype=np.float32),
                          axis=-1, keepdims=True, dtype=np.float32) / np.float32(4)
        normalized = np.divide(differences, np.sqrt(
            np.add(variance, np.float32(1e-5), dtype=np.float32), dtype=np.float32),
            dtype=np.float32)
        affine = np.add(np.multiply(normalized, gamma, dtype=np.float32), beta, dtype=np.float32)
        gelu = np.multiply(np.float32(0.5) * affine,
            np.float32(1.0) + np.tanh(np.float32(math.sqrt(2.0 / math.pi)) *
            (affine + np.float32(0.044715) * affine * affine * affine)), dtype=np.float32)
        shifted = np.subtract(gelu, np.max(gelu, axis=-1, keepdims=True), dtype=np.float32)
        exponentials = np.exp(shifted, dtype=np.float32)
        probability = np.divide(exponentials,
            np.sum(exponentials, axis=-1, keepdims=True, dtype=np.float32), dtype=np.float32)
        observed_probability = np.asarray(decode(mixed.outputs[0].data_le_bytes),
                                          dtype=np.float32).reshape(1, 2, 4)
        assert np.allclose(observed_probability, probability, rtol=4e-5, atol=4e-6)

    _, program, inputs = mixed_fixture()
    baseline = dump_tensor_oracle_result_v1(execute_tensor_oracle_v1(program, inputs))
    monkeypatch.setitem(sys.modules, "numpy", object())
    assert dump_tensor_oracle_result_v1(execute_tensor_oracle_v1(program, inputs)) == baseline
    source = Path(importlib.import_module("relativity_kernel_dsl.tensor_oracle_v1").__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = tuple(
        alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    )
    assert not any(name.endswith("tensor_ops_v1") or name.lower() in ("numpy", "mlx") for name in imports)
