"""TensorIR-v1 Slice 7 transcendental and normalization semantics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    DTypeV1, LayerNormAttributesV1, NoAttributesV1, SoftmaxLastAttributesV1,
    StaticDimensionV1, SymbolicDimensionV1, TensorDimensionSymbolIdV1,
    TensorDimensionSymbolV1, TensorModuleV1, TensorOpcodeV1,
    TensorOperationV1, TensorOriginKindV1, TensorOriginV1, TensorParameterV1,
    TensorResultV1, TensorTypeV1, TensorValueIdV1,
)
from relativity_kernel_dsl.tensor_ops_v1 import (
    NormalizationCheckpointV1, NormalizationExecutionV1,
    NormalizationOperationFactsV1, TensorInputV1, TensorOpsErrorV1,
    TensorOutputV1, execute_normalization_tensor_v1,
    infer_tensor_operation_type_v1, validate_bound_tensor_ops_v1,
    validate_tensor_ops_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1

UNARY = (
    TensorOpcodeV1.EXP, TensorOpcodeV1.TANH, TensorOpcodeV1.SQRT,
    TensorOpcodeV1.GELU_TANH,
)


def vid(value: str) -> TensorValueIdV1:
    return TensorValueIdV1(value)


def sid(value: str) -> TensorDimensionSymbolIdV1:
    return TensorDimensionSymbolIdV1(value)


def origin(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice7", line, 1)


def tensor_type(*shape: int | str) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(
        SymbolicDimensionV1(sid(x)) if type(x) is str else StaticDimensionV1(x)
        for x in shape
    ))


def clone_type(value: TensorTypeV1) -> TensorTypeV1:
    return TensorTypeV1(value.dtype, tuple(
        StaticDimensionV1(x.value) if type(x) is StaticDimensionV1
        else SymbolicDimensionV1(sid(x.symbol_id.value)) for x in value.shape
    ))


def parameter(name: str, value_type: TensorTypeV1, line: int) -> TensorParameterV1:
    return TensorParameterV1(vid(name), clone_type(value_type), origin(line), ())


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", f32(value)) for value in values)


def decode(data: bytes) -> tuple[float, ...]:
    return tuple(item[0] for item in struct.iter_unpack("<f", data))


def epsilon_hex(value: float) -> str:
    return struct.pack("<f", f32(value)).hex()


def input_record(name: str, value_type: TensorTypeV1, values) -> TensorInputV1:
    data = f32_bytes(values)
    return TensorInputV1(vid(name), clone_type(value_type), data, hashlib.sha256(data).hexdigest())


def unary_module(opcode, shape, *, symbols=(), attrs=None, operands=None, result_type=None):
    value_type = tensor_type(*shape)
    operation = TensorOperationV1(
        vid("out"), opcode, (vid("x"),) if operands is None else operands,
        NoAttributesV1() if attrs is None else attrs,
        clone_type(value_type) if result_type is None else result_type, origin(3),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice7", symbols,
        (parameter("x", value_type, 2),), (), (operation,),
        (TensorResultV1(vid("out")),), origin(1),
    )


def softmax_module(shape, *, symbols=(), attrs=None, operands=None, result_type=None):
    value_type = tensor_type(*shape)
    operation = TensorOperationV1(
        vid("out"), TensorOpcodeV1.SOFTMAX_LAST,
        (vid("x"),) if operands is None else operands,
        SoftmaxLastAttributesV1() if attrs is None else attrs,
        clone_type(value_type) if result_type is None else result_type, origin(3),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice7", symbols,
        (parameter("x", value_type, 2),), (), (operation,),
        (TensorResultV1(vid("out")),), origin(1),
    )


def layer_norm_module(shape, normalized_rank, epsilon, *, gamma_shape=None,
                      beta_shape=None, attrs=None, operands=None, result_type=None,
                      symbols=()):
    x_type = tensor_type(*shape)
    trailing = shape[-normalized_rank:] if normalized_rank in (1, 2) else shape[-1:]
    gamma_type = tensor_type(*(trailing if gamma_shape is None else gamma_shape))
    beta_type = tensor_type(*(trailing if beta_shape is None else beta_shape))
    operation = TensorOperationV1(
        vid("out"), TensorOpcodeV1.LAYER_NORM,
        (vid("x"), vid("gamma"), vid("beta")) if operands is None else operands,
        LayerNormAttributesV1(normalized_rank, epsilon_hex(epsilon)) if attrs is None else attrs,
        clone_type(x_type) if result_type is None else result_type, origin(5),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice7", symbols,
        (parameter("x", x_type, 2), parameter("gamma", gamma_type, 3),
         parameter("beta", beta_type, 4)), (), (operation,),
        (TensorResultV1(vid("out")),), origin(1),
    )


def unary_oracle(opcode, values) -> bytes:
    """Independent stdlib scalar oracle with explicit frozen F32 primitives."""
    half, one = f32(0.5), f32(1.0)
    gelu_k, gelu_c = f32(math.sqrt(2.0 / math.pi)), f32(0.044715)
    output = bytearray()
    for raw in values:
        x = f32(raw)
        if opcode is TensorOpcodeV1.EXP:
            answer = f32(math.exp(x))
        elif opcode is TensorOpcodeV1.TANH:
            answer = f32(math.tanh(x))
        elif opcode is TensorOpcodeV1.SQRT:
            if x < 0.0:
                raise ValueError("negative sqrt")
            answer = f32(math.sqrt(x))
        else:
            x2 = f32(x * x)
            x3 = f32(x2 * x)
            cubic = f32(gelu_c * x3)
            inner = f32(x + cubic)
            scaled = f32(gelu_k * inner)
            activated = f32(math.tanh(scaled))
            shifted = f32(one + activated)
            half_x = f32(half * x)
            answer = f32(half_x * shifted)
        assert math.isfinite(answer)
        output.extend(struct.pack("<f", answer))
    return bytes(output)


def softmax_oracle(shape, values):
    """Independent stable row-major softmax and checkpoint byte oracle."""
    width = shape[-1]
    rows = math.prod(shape[:-1])
    maxima, shifted, exponentials, sums, output = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    row_sum_words = []
    max_error = f32(0.0)
    for row in range(rows):
        items = tuple(f32(x) for x in values[row * width:(row + 1) * width])
        best = items[0]
        for item in items[1:]:
            if item > best:
                best = item
        maxima.extend(struct.pack("<f", best))
        shifts = tuple(f32(item - best) for item in items)
        shifted.extend(f32_bytes(shifts))
        exps = tuple(f32(math.exp(item)) for item in shifts)
        exponentials.extend(f32_bytes(exps))
        total = f32(0.0)
        for item in exps:
            total = f32(total + item)
        sums.extend(struct.pack("<f", total))
        answers = tuple(f32(item / total) for item in exps)
        output.extend(f32_bytes(answers))
        observed = f32(0.0)
        for item in answers:
            observed = f32(observed + item)
        row_sum_words.append(struct.pack("<f", observed).hex())
        max_error = f32(max(max_error, f32(abs(f32(observed - f32(1.0))))))
    checkpoints = (bytes(maxima), bytes(shifted), bytes(exponentials), bytes(sums))
    return bytes(output), checkpoints, tuple(row_sum_words), struct.pack("<f", max_error).hex()


def layer_norm_oracle(shape, normalized_rank, epsilon, x_values, gamma_values, beta_values):
    """Independent ordered population-variance LayerNorm scalar oracle."""
    normalized_shape = shape[-normalized_rank:]
    count = math.prod(normalized_shape)
    rows = math.prod(shape[:-normalized_rank])
    epsilon = f32(epsilon)
    means, differences, squares, variances = bytearray(), bytearray(), bytearray(), bytearray()
    variance_eps, roots, normalized, scaled, output = (bytearray() for _ in range(5))
    for row in range(rows):
        items = tuple(f32(x) for x in x_values[row * count:(row + 1) * count])
        total = f32(0.0)
        for item in items:
            total = f32(total + item)
        mean = f32(total / f32(count))
        means.extend(struct.pack("<f", mean))
        diffs = tuple(f32(item - mean) for item in items)
        differences.extend(f32_bytes(diffs))
        sqs = tuple(f32(item * item) for item in diffs)
        squares.extend(f32_bytes(sqs))
        square_sum = f32(0.0)
        for item in sqs:
            square_sum = f32(square_sum + item)
        variance = f32(square_sum / f32(count))
        variances.extend(struct.pack("<f", variance))
        adjusted = f32(variance + epsilon)
        variance_eps.extend(struct.pack("<f", adjusted))
        root = f32(math.sqrt(adjusted))
        roots.extend(struct.pack("<f", root))
        for index, item in enumerate(diffs):
            norm = f32(item / root)
            normalized.extend(struct.pack("<f", norm))
            product = f32(norm * f32(gamma_values[index]))
            scaled.extend(struct.pack("<f", product))
            answer = f32(product + f32(beta_values[index]))
            assert math.isfinite(answer)
            output.extend(struct.pack("<f", answer))
    checkpoints = tuple(bytes(x) for x in (
        means, differences, squares, variances, variance_eps, roots, normalized, scaled))
    return bytes(output), checkpoints


def diagnostic(module) -> str | None:
    result = validate_tensor_ops_v1(module)
    return result[0].code if result else None


def execution_code(program, inputs, **kwargs) -> str:
    with pytest.raises(TensorOpsErrorV1) as caught:
        execute_normalization_tensor_v1(program, inputs, **kwargs)
    return caught.value.code


@pytest.mark.parametrize("opcode", UNARY)
@pytest.mark.parametrize("shape", ((), (5,), (2, 3), (1, 2, 3), (1, 1, 2, 3)))
def test_slice7_unary_scalar_and_ranks_one_through_four_match_independent_oracle(opcode, shape):
    count = math.prod(shape)
    values = tuple(f32((index - count / 2) / 4) for index in range(count))
    if opcode is TensorOpcodeV1.SQRT:
        values = tuple(abs(value) for value in values)
    module = unary_module(opcode, shape)
    supplied = input_record("x", tensor_type(*shape), values)
    execution = execute_normalization_tensor_v1(bind_tensor_module_v1(module, ()), (supplied,))
    assert validate_tensor_ops_v1(module) == ()
    assert execution.outputs[0].data_le_bytes == unary_oracle(opcode, values)
    assert supplied.data_le_bytes == f32_bytes(values)
    assert execution.outputs[0].data_le_bytes is not supplied.data_le_bytes
    assert all(math.isfinite(x) for x in decode(execution.outputs[0].data_le_bytes))


def test_slice7_unary_exact_arity_attributes_type_and_symbolic_shape():
    n = TensorDimensionSymbolV1(sid("n"), 0, 8)
    value_type = tensor_type(2, "n")
    for opcode in UNARY:
        assert infer_tensor_operation_type_v1(opcode, (value_type,), NoAttributesV1()) == value_type
        module = unary_module(opcode, (2, "n"), symbols=(n,))
        assert validate_tensor_ops_v1(module) == ()
        assert validate_bound_tensor_ops_v1(bind_tensor_module_v1(module, ((sid("n"), 3),))) == ()
        op = module.operations[0]
        assert diagnostic(replace(module, operations=(replace(op, operands=()),))) == "TIR008"
        assert diagnostic(replace(module, operations=(replace(op, attributes=SoftmaxLastAttributesV1()),))) == "TIR008"
        assert diagnostic(replace(module, operations=(replace(op, result_type=tensor_type("n", 2)),))) == "TIR009"


def test_slice7_sqrt_rejects_negative_before_partial_and_unary_overflow_is_tir012(monkeypatch):
    module = unary_module(TensorOpcodeV1.SQRT, (3,))
    program = bind_tensor_module_v1(module, ())
    supplied = input_record("x", tensor_type(3), (4.0, -1.0, 9.0))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poison:
        poison.setattr(candidate, "_unary_normalization_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("partial")))
        assert execution_code(program, (supplied,)) == "TIR012"
    exp_module = unary_module(TensorOpcodeV1.EXP, (1,))
    assert execution_code(bind_tensor_module_v1(exp_module, ()),
                          (input_record("x", tensor_type(1), (100.0,)),)) == "TIR012"


def test_slice7_gelu_frozen_constants_order_signs_subnormals_and_rounding_discriminator():
    values = (-10.0, -1.0, -0.0, 0.0, 1.0, 10.0, f32(1.401298464324817e-45), -4.27001953125)
    module = unary_module(TensorOpcodeV1.GELU_TANH, (len(values),))
    actual = execute_normalization_tensor_v1(
        bind_tensor_module_v1(module, ()), (input_record("x", tensor_type(len(values)), values),)
    ).outputs[0].data_le_bytes
    expected = unary_oracle(TensorOpcodeV1.GELU_TANH, values)
    assert actual == expected
    assert struct.unpack_from("<I", actual, 2 * 4)[0] == 0x80000000
    x = f32(values[-1])
    unrounded_constant = f32(0.5 * x * f32(1.0 + f32(math.tanh(
        f32(math.sqrt(2 / math.pi) * f32(x + f32(0.044715 * f32(f32(x * x) * x))))))))
    assert expected[-4:] != struct.pack("<f", unrounded_constant)


@pytest.mark.parametrize("shape", ((4,), (2, 4), (2, 2, 4), (1, 2, 2, 4)))
def test_slice7_softmax_ranks_one_through_four_stable_rows_match_oracle(shape):
    count = math.prod(shape)
    values = tuple(f32(((index * 11) % 17 - 8) * 1.25) for index in range(count))
    module = softmax_module(shape)
    supplied = input_record("x", tensor_type(*shape), values)
    execution = execute_normalization_tensor_v1(bind_tensor_module_v1(module, ()), (supplied,))
    expected, checkpoints, row_sums, max_error = softmax_oracle(shape, values)
    facts = execution.operation_facts[0]
    assert execution.outputs[0].data_le_bytes == expected
    assert facts.row_sums_le_hex == row_sums
    assert facts.max_row_sum_error_le_hex == max_error
    assert tuple(x.data_sha256 for x in facts.checkpoints) == tuple(
        hashlib.sha256(x).hexdigest() for x in checkpoints)


def test_slice7_softmax_extreme_logits_ties_signed_zero_and_subnormals_require_stable_max_shift():
    shape = (3, 4)
    values = (1000.0, 999.0, -1000.0, 998.0,
              -0.0, 0.0, -0.0, 0.0,
              1.401298464324817e-45, 0.0, -1.401298464324817e-45, 0.0)
    module = softmax_module(shape)
    execution = execute_normalization_tensor_v1(
        bind_tensor_module_v1(module, ()), (input_record("x", tensor_type(*shape), values),))
    expected, checkpoints, _, _ = softmax_oracle(shape, values)
    assert execution.outputs[0].data_le_bytes == expected
    assert execution.operation_facts[0].checkpoints[0].data_sha256 == hashlib.sha256(checkpoints[0]).hexdigest()
    assert checkpoints[0][4:8] == struct.pack("<I", 0x80000000)


def test_slice7_softmax_exact_contract_rank_and_empty_final_axis_after_binding(monkeypatch):
    with pytest.raises(TensorOpsErrorV1) as caught:
        infer_tensor_operation_type_v1(TensorOpcodeV1.SOFTMAX_LAST, (tensor_type(),), SoftmaxLastAttributesV1())
    assert caught.value.code == "TIR009"
    valid = softmax_module((2, 3))
    op = valid.operations[0]
    assert diagnostic(replace(valid, operations=(replace(op, operands=()),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, attributes=NoAttributesV1()),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, result_type=tensor_type(3, 2)),))) == "TIR009"
    n = TensorDimensionSymbolV1(sid("n"), 0, 4)
    symbolic = softmax_module((2, "n"), symbols=(n,))
    assert validate_tensor_ops_v1(symbolic) == ()
    empty = bind_tensor_module_v1(symbolic, ((sid("n"), 0),))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poison:
        poison.setattr(candidate, "_softmax_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("partial")))
        assert execution_code(empty, (input_record("x", tensor_type(2, 0), ()),)) == "TIR012"


@pytest.mark.parametrize(("shape", "normalized_rank"), (
    ((4,), 1), ((2, 4), 1), ((2, 2, 3), 2), ((1, 2, 2, 3), 2),
))
def test_slice7_layer_norm_ranks_one_through_four_normalized_rank_one_and_two_match_oracle(shape, normalized_rank):
    count = math.prod(shape[-normalized_rank:])
    x_values = tuple(f32(((i * 7) % 13 - 6) / 3) for i in range(math.prod(shape)))
    gamma = tuple(f32(0.5 + i / 7) for i in range(count))
    beta = tuple(f32((i - count / 2) / 9) for i in range(count))
    module = layer_norm_module(shape, normalized_rank, 1e-5)
    inputs = (input_record("x", tensor_type(*shape), x_values),
              input_record("gamma", tensor_type(*shape[-normalized_rank:]), gamma),
              input_record("beta", tensor_type(*shape[-normalized_rank:]), beta))
    execution = execute_normalization_tensor_v1(bind_tensor_module_v1(module, ()), inputs)
    expected, checkpoints = layer_norm_oracle(shape, normalized_rank, 1e-5, x_values, gamma, beta)
    facts = execution.operation_facts[0]
    assert execution.outputs[0].data_le_bytes == expected
    assert tuple(item.data_sha256 for item in facts.checkpoints) == tuple(
        hashlib.sha256(item).hexdigest() for item in checkpoints)
    assert all(item.data_le_bytes == f32_bytes(values) for item, values in zip(inputs, (x_values, gamma, beta)))


def test_slice7_layer_norm_constant_rows_epsilon_and_population_variance_order():
    shape = (2, 4)
    x = (3.0, 3.0, 3.0, 3.0, 16777216.0, 1.0, -16777216.0, 1.0)
    gamma, beta = (1.0, 2.0, 3.0, 4.0), (0.25, -0.25, 0.5, -0.5)
    module = layer_norm_module(shape, 1, 1e-5)
    inputs = (input_record("x", tensor_type(*shape), x), input_record("gamma", tensor_type(4), gamma),
              input_record("beta", tensor_type(4), beta))
    execution = execute_normalization_tensor_v1(bind_tensor_module_v1(module, ()), inputs)
    expected, _ = layer_norm_oracle(shape, 1, 1e-5, x, gamma, beta)
    assert execution.outputs[0].data_le_bytes == expected
    assert execution.outputs[0].data_le_bytes[:16] == f32_bytes(beta)


def test_slice7_layer_norm_exact_shapes_no_broadcast_rank_epsilon_and_stale_type():
    valid = layer_norm_module((2, 3, 4), 2, 1e-5)
    assert validate_tensor_ops_v1(valid) == ()
    op = valid.operations[0]
    assert diagnostic(replace(valid, operations=(replace(op, operands=(vid("x"), vid("gamma"))),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, attributes=NoAttributesV1()),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, result_type=tensor_type(3, 2, 4)),))) == "TIR009"
    assert diagnostic(layer_norm_module((2, 3, 4), 2, 1e-5, gamma_shape=(1, 4))) == "TIR009"
    assert diagnostic(layer_norm_module((2, 3, 4), 2, 1e-5, beta_shape=(12,))) == "TIR009"
    for rank in (0, 3, True):
        attrs = LayerNormAttributesV1(rank, epsilon_hex(1e-5))
        assert diagnostic(layer_norm_module((2, 3), 1, 1e-5, attrs=attrs)) == "TIR008"
    for text in ("", "00000000", "000080bf", "0000807f", "0000c07f", "AA000000", "0000000000"):
        attrs = LayerNormAttributesV1(1, text)
        assert diagnostic(layer_norm_module((2, 3), 1, 1e-5, attrs=attrs)) == "TIR008"


def test_slice7_layer_norm_symbolic_binding_and_empty_normalized_domain_reject_before_partial(monkeypatch):
    n = TensorDimensionSymbolV1(sid("n"), 0, 4)
    module = layer_norm_module((2, "n"), 1, 1e-5, symbols=(n,))
    assert validate_tensor_ops_v1(module) == ()
    empty = bind_tensor_module_v1(module, ((sid("n"), 0),))
    inputs = (input_record("x", tensor_type(2, 0), ()), input_record("gamma", tensor_type(0), ()),
              input_record("beta", tensor_type(0), ()))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poison:
        poison.setattr(candidate, "_layer_norm_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("partial")))
        assert execution_code(empty, inputs) == "TIR012"


def test_slice7_exact_immutable_execution_and_checkpoint_facts_bind_every_semantic_input():
    shape, values = (2, 3), (1000.0, 999.0, 998.0, -2.0, -2.0, -3.0)
    module = softmax_module(shape)
    supplied = input_record("x", tensor_type(*shape), values)
    execution = execute_normalization_tensor_v1(bind_tensor_module_v1(module, ()), (supplied,))
    expected, checkpoints, row_sums, max_error = softmax_oracle(shape, values)
    output = execution.outputs[0]
    expected_checkpoints = tuple(
        NormalizationCheckpointV1(name, len(data) // 4, hashlib.sha256(data).hexdigest(), True)
        for name, data in zip(("ROW_MAX", "SHIFTED", "EXP", "ROW_SUM"), checkpoints)
    )
    assert execution == NormalizationExecutionV1(
        (TensorOutputV1(vid("out"), tensor_type(*shape), expected, hashlib.sha256(expected).hexdigest()),),
        (NormalizationOperationFactsV1(
            vid("out"), TensorOpcodeV1.SOFTMAX_LAST, (shape,), shape,
            SoftmaxLastAttributesV1(), (supplied.data_sha256,), output.data_sha256,
            2, 3, ("ORDERED_MAX", "SUB_F32", "EXP_F32", "ORDERED_SUM_F32", "DIV_F32"),
            True, row_sums, max_error, expected_checkpoints,
        ),),
    )
    with pytest.raises(FrozenInstanceError):
        execution.operation_facts[0].all_finite = False
    with pytest.raises(FrozenInstanceError):
        execution.operation_facts[0].checkpoints[0].data_sha256 = "0" * 64


def test_slice7_preflight_budgets_are_tir014_before_any_traversal(monkeypatch):
    module = softmax_module((2, 3))
    program = bind_tensor_module_v1(module, ())
    supplied = input_record("x", tensor_type(2, 3), range(6))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    monkeypatch.setattr(candidate, "_softmax_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed")))
    assert execution_code(program, (supplied,), max_output_elements=5) == "TIR014"
    assert execution_code(program, (supplied,), max_primitive_steps=29) == "TIR014"
    assert execution_code(program, (supplied,), max_output_elements=True) == "TIR014"


def test_slice7_rejects_nonexact_mutable_alias_nonfinite_and_keeps_inputs_atomic_and_fresh():
    module = layer_norm_module((2,), 1, 1e-5)
    program = bind_tensor_module_v1(module, ())
    good = (input_record("x", tensor_type(2), (1, 2)), input_record("gamma", tensor_type(2), (1, 1)),
            input_record("beta", tensor_type(2), (0, 0)))
    class CustomInput(TensorInputV1):
        pass
    shared = f32_bytes((1.0, 2.0))
    aliased = (TensorInputV1(vid("x"), tensor_type(2), shared, hashlib.sha256(shared).hexdigest()),
               TensorInputV1(vid("gamma"), tensor_type(2), shared, hashlib.sha256(shared).hexdigest()), good[2])
    nan_data = f32_bytes((math.nan, 1.0))
    attacks = (list(good), (good[0], good[0], good[2]), aliased,
               (replace(good[0], data_le_bytes=bytearray(good[0].data_le_bytes)), good[1], good[2]),
               (CustomInput(good[0].value_id, good[0].tensor_type, good[0].data_le_bytes, good[0].data_sha256), good[1], good[2]),
               (replace(good[0], data_le_bytes=nan_data, data_sha256=hashlib.sha256(nan_data).hexdigest()), good[1], good[2]))
    assert all(execution_code(program, item) == "TIR012" for item in attacks)
    first = execute_normalization_tensor_v1(program, good)
    second = execute_normalization_tensor_v1(program, good)
    assert first == second
    assert first.outputs[0].data_le_bytes is not second.outputs[0].data_le_bytes
    assert tuple(item.data_le_bytes for item in good) == tuple(f32_bytes(x) for x in ((1, 2), (1, 1), (0, 0)))


def test_slice7_candidate_softmax_variance_gelu_rounding_and_oracles_are_mutually_poisonable(monkeypatch):
    soft_shape, soft_values = (2, 3), (1000.0, 999.0, 998.0, -2.0, 4.0, 1.0)
    soft_program = bind_tensor_module_v1(softmax_module(soft_shape), ())
    soft_input = input_record("x", tensor_type(*soft_shape), soft_values)
    soft_expected = softmax_oracle(soft_shape, soft_values)[0]
    ln_shape, x, gamma, beta = (2, 3), (1, 2, 8, -3, 4, 9), (1, .5, 2), (0, 1, -1)
    ln_program = bind_tensor_module_v1(layer_norm_module(ln_shape, 1, 1e-5), ())
    ln_inputs = (input_record("x", tensor_type(*ln_shape), x), input_record("gamma", tensor_type(3), gamma),
                 input_record("beta", tensor_type(3), beta))
    ln_expected = layer_norm_oracle(ln_shape, 1, 1e-5, x, gamma, beta)[0]
    gelu_program = bind_tensor_module_v1(unary_module(TensorOpcodeV1.GELU_TANH, (3,)), ())
    gelu_input = input_record("x", tensor_type(3), (-3.125, 0.25, 3.125))
    gelu_expected = unary_oracle(TensorOpcodeV1.GELU_TANH, (-3.125, 0.25, 3.125))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poison:
        poison.setattr(candidate, "_softmax_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unstable")))
        poison.setattr(candidate, "_layer_norm_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("variance")))
        poison.setattr(candidate, "_unary_normalization_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("gelu")))
        assert softmax_oracle(soft_shape, soft_values)[0] == soft_expected
        assert layer_norm_oracle(ln_shape, 1, 1e-5, x, gamma, beta)[0] == ln_expected
        assert unary_oracle(TensorOpcodeV1.GELU_TANH, (-3.125, .25, 3.125)) == gelu_expected
    with monkeypatch.context() as poison:
        poison.setattr(__import__(__name__), "softmax_oracle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oracle")))
        poison.setattr(__import__(__name__), "layer_norm_oracle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oracle")))
        poison.setattr(__import__(__name__), "unary_oracle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oracle")))
        assert execute_normalization_tensor_v1(soft_program, (soft_input,)).outputs[0].data_le_bytes == soft_expected
        assert execute_normalization_tensor_v1(ln_program, ln_inputs).outputs[0].data_le_bytes == ln_expected
        assert execute_normalization_tensor_v1(gelu_program, (gelu_input,)).outputs[0].data_le_bytes == gelu_expected


def test_slice7_execution_is_deterministic_concurrent_and_fresh():
    shape = (2, 2, 4)
    values = tuple(f32((i % 9 - 4) * 11.5) for i in range(math.prod(shape)))
    program = bind_tensor_module_v1(softmax_module(shape), ())
    supplied = input_record("x", tensor_type(*shape), values)
    first = execute_normalization_tensor_v1(program, (supplied,))
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: execute_normalization_tensor_v1(program, (supplied,)), range(64)))
    assert observed == (first,) * 64
    assert len({id(item.outputs[0].data_le_bytes) for item in observed}) == len(observed)


def test_slice7_source_never_imports_mlx():
    import inspect
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    source = inspect.getsource(candidate)
    assert "import mlx" not in source and "from mlx" not in source
