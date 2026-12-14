"""TensorIR-v1 Slice 5 strict MATMUL contract and scalar F32 oracle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    DTypeV1,
    MatmulAttributesV1,
    NoAttributesV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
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
)
from relativity_kernel_dsl.tensor_ops_v1 import (
    MatmulExecutionV1,
    MatmulOperationFactsV1,
    TensorInputV1,
    TensorOpsErrorV1,
    TensorOutputV1,
    execute_matmul_tensor_v1,
    infer_tensor_operation_type_v1,
    validate_bound_tensor_ops_v1,
    validate_tensor_ops_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1


def vid(name: str) -> TensorValueIdV1:
    return TensorValueIdV1(name)


def sid(name: str) -> TensorDimensionSymbolIdV1:
    return TensorDimensionSymbolIdV1(name)


def origin(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice5", line, 1)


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


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def shape_values(value: TensorTypeV1) -> tuple[int, ...]:
    return tuple(x.value for x in value.shape)


def parameter(name: str, value_type: TensorTypeV1) -> TensorParameterV1:
    return TensorParameterV1(vid(name), clone_type(value_type), origin(2), ())


def make_module(
    lhs_type: TensorTypeV1,
    rhs_type: TensorTypeV1,
    result_type: TensorTypeV1,
    transpose_lhs: bool = False,
    transpose_rhs: bool = False,
    symbols: tuple[TensorDimensionSymbolV1, ...] = (),
) -> TensorModuleV1:
    operation = TensorOperationV1(
        vid("out"), TensorOpcodeV1.MATMUL, (vid("lhs"), vid("rhs")),
        MatmulAttributesV1(transpose_lhs, transpose_rhs), clone_type(result_type), origin(3),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice5", symbols,
        (parameter("lhs", lhs_type), parameter("rhs", rhs_type)), (), (operation,),
        (TensorResultV1(vid("out")),), origin(1),
    )


def input_record(name: str, value_type: TensorTypeV1, values) -> TensorInputV1:
    data = f32_bytes(values)
    return TensorInputV1(vid(name), clone_type(value_type), data, hashlib.sha256(data).hexdigest())


def scalar_oracle(
    lhs_values, lhs_shape: tuple[int, ...], rhs_values, rhs_shape: tuple[int, ...],
    transpose_lhs: bool, transpose_rhs: bool,
) -> tuple[bytes, tuple[int, ...]]:
    """Independent stdlib authority: direct indexing and explicit F32 primitives."""
    lhs_rows, lhs_cols = lhs_shape[-2:]
    rhs_rows, rhs_cols = rhs_shape[-2:]
    m = lhs_cols if transpose_lhs else lhs_rows
    k = lhs_rows if transpose_lhs else lhs_cols
    n = rhs_rows if transpose_rhs else rhs_cols
    assert k == (rhs_cols if transpose_rhs else rhs_rows)
    batch_shape = lhs_shape[:-2]
    batch_count = math.prod(batch_shape)
    lhs_matrix_size = lhs_rows * lhs_cols
    rhs_matrix_size = rhs_rows * rhs_cols
    output = bytearray()
    for batch in range(batch_count):
        lhs_base = batch * lhs_matrix_size
        rhs_base = batch * rhs_matrix_size
        for i in range(m):
            for j in range(n):
                accumulator = f32(0.0)
                for inner in range(k):
                    lhs_row, lhs_col = ((inner, i) if transpose_lhs else (i, inner))
                    rhs_row, rhs_col = ((j, inner) if transpose_rhs else (inner, j))
                    left = lhs_values[lhs_base + lhs_row * lhs_cols + lhs_col]
                    right = rhs_values[rhs_base + rhs_row * rhs_cols + rhs_col]
                    product = f32(f32(left) * f32(right))
                    accumulator = f32(accumulator + product)
                output.extend(struct.pack("<f", accumulator))
    return bytes(output), batch_shape + (m, n)


def run_case(lhs_shape, rhs_shape, lhs_values, rhs_values, tl=False, tr=False):
    expected_bytes, output_shape = scalar_oracle(
        lhs_values, lhs_shape, rhs_values, rhs_shape, tl, tr)
    lhs_type, rhs_type, output_type = tensor_type(*lhs_shape), tensor_type(*rhs_shape), tensor_type(*output_shape)
    module = make_module(lhs_type, rhs_type, output_type, tl, tr)
    inputs = (input_record("lhs", lhs_type, lhs_values), input_record("rhs", rhs_type, rhs_values))
    execution = execute_matmul_tensor_v1(bind_tensor_module_v1(module, ()), inputs)
    return module, inputs, execution, expected_bytes


@pytest.mark.parametrize(("tl", "tr", "lhs_shape", "rhs_shape"), (
    (False, False, (2, 3), (3, 4)),
    (True, False, (3, 2), (3, 4)),
    (False, True, (2, 3), (4, 3)),
    (True, True, (3, 2), (4, 3)),
))
def test_slice5_all_transpose_combinations_are_logical_final_axis_transposes(tl, tr, lhs_shape, rhs_shape):
    lhs = tuple(float(x - 3) / 2 for x in range(6))
    rhs = tuple(float((x * 5) % 11 - 4) / 3 for x in range(12))
    module, inputs, execution, expected = run_case(lhs_shape, rhs_shape, lhs, rhs, tl, tr)
    assert validate_tensor_ops_v1(module) == ()
    assert execution.outputs[0].data_le_bytes == expected
    assert inputs[0].data_le_bytes == f32_bytes(lhs)
    assert inputs[1].data_le_bytes == f32_bytes(rhs)
    assert execution.outputs[0].data_le_bytes is not inputs[0].data_le_bytes


@pytest.mark.parametrize(("lhs_shape", "rhs_shape"), (
    ((2, 2, 3), (2, 3, 4)),
    ((2, 3, 2, 3), (2, 3, 3, 4)),
))
def test_slice5_rank3_and_rank4_batches_are_exact_row_major(lhs_shape, rhs_shape):
    lhs = tuple(f32((x % 9 - 4) * 0.25) for x in range(math.prod(lhs_shape)))
    rhs = tuple(f32((x % 7 - 2) * 0.5) for x in range(math.prod(rhs_shape)))
    _, _, execution, expected = run_case(lhs_shape, rhs_shape, lhs, rhs)
    assert execution.outputs[0].data_le_bytes == expected
    facts = execution.operation_facts[0]
    assert (facts.batch_count, facts.i_count, facts.j_count, facts.k_count) == (
        math.prod(lhs_shape[:-2]), 2, 4, 3)


def diagnostic(module: TensorModuleV1) -> str | None:
    result = validate_tensor_ops_v1(module)
    return None if not result else result[0].code


def test_slice5_exact_arity_attributes_shape_and_independently_recomputed_stored_type():
    valid = make_module(tensor_type(2, 3), tensor_type(3, 4), tensor_type(2, 4))
    assert validate_tensor_ops_v1(valid) == ()
    op = valid.operations[0]
    assert diagnostic(replace(valid, operations=(replace(op, operands=(vid("lhs"),)),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, attributes=NoAttributesV1()),))) == "TIR008"
    assert diagnostic(replace(valid, operations=(replace(op, result_type=tensor_type(4, 2)),))) == "TIR009"
    disguised_bool = replace(valid, operations=(replace(
        op, attributes=MatmulAttributesV1(1, False)),))
    assert diagnostic(disguised_bool) == "TIR008"
    with pytest.raises(TensorOpsErrorV1) as caught:
        infer_tensor_operation_type_v1(
            TensorOpcodeV1.MATMUL, (tensor_type(2, 3), tensor_type(3, 4)),
            MatmulAttributesV1(1, False))
    assert caught.value.code == "TIR008"


@pytest.mark.parametrize(("lhs", "rhs"), (
    ((), ()), ((3,), (3,)), ((1, 1, 1, 1, 2), (1, 1, 1, 2, 3)),
    ((2, 2, 3), (1, 3, 4)), ((2, 3), (2, 4)),
))
def test_slice5_rejects_rank0_rank1_rank5_batch_mismatch_and_k_mismatch(lhs, rhs):
    with pytest.raises(TensorOpsErrorV1) as caught:
        infer_tensor_operation_type_v1(
            TensorOpcodeV1.MATMUL, (tensor_type(*lhs), tensor_type(*rhs)),
            MatmulAttributesV1(False, False))
    assert caught.value.code == "TIR009"


def test_slice5_symbolic_equality_is_only_same_symbol_or_equal_static_and_bound_is_revalidated():
    symbols = tuple(TensorDimensionSymbolV1(sid(name), 0, 5) for name in ("b", "k", "q"))
    valid = make_module(
        tensor_type("b", 2, "k"), tensor_type("b", "k", 4), tensor_type("b", 2, 4),
        symbols=symbols)
    assert validate_tensor_ops_v1(valid) == ()
    program = bind_tensor_module_v1(valid, ((sid("b"), 2), (sid("k"), 3), (sid("q"), 3)))
    assert validate_bound_tensor_ops_v1(program) == ()
    speculative = make_module(
        tensor_type("b", 2, "k"), tensor_type("b", "q", 4), tensor_type("b", 2, 4),
        symbols=symbols)
    assert diagnostic(speculative) == "TIR009"
    tampered_rhs = replace(program.bound_module.parameters[1], type=tensor_type(2, 4, 4))
    tampered = replace(program, bound_module=replace(
        program.bound_module, parameters=(program.bound_module.parameters[0], tampered_rhs)))
    assert validate_bound_tensor_ops_v1(tampered)[0].code == "TIR009"


@pytest.mark.parametrize(("lhs_shape", "rhs_shape", "expected_shape", "word"), (
    ((0, 3), (3, 4), (0, 4), None),
    ((2, 3), (3, 0), (2, 0), None),
    ((2, 0), (0, 4), (2, 4), 0x00000000),
))
def test_slice5_zero_m_n_and_k_semantics(lhs_shape, rhs_shape, expected_shape, word):
    lhs = (1.0,) * math.prod(lhs_shape)
    rhs = (-2.0,) * math.prod(rhs_shape)
    _, _, execution, expected = run_case(lhs_shape, rhs_shape, lhs, rhs)
    output = execution.outputs[0]
    assert shape_values(output.tensor_type) == expected_shape
    assert output.data_le_bytes == expected
    if word is None:
        assert output.data_le_bytes == b""
    else:
        assert output.data_le_bytes == struct.pack("<I", word) * math.prod(expected_shape)


def test_slice5_rounding_and_cancellation_discriminator_rounds_multiply_then_add_in_k_order():
    lhs = (4097.0, 4097.0, -33570816.0)
    rhs = (4097.0, 4097.0, 1.0)
    _, _, execution, expected = run_case((1, 3), (3, 1), lhs, rhs)
    assert execution.outputs[0].data_le_bytes == expected
    assert expected == struct.pack("<f", 0.0)
    assert sum(a * b for a, b in zip(lhs, rhs)) == 2.0


def test_slice5_operation_facts_bind_counts_flags_shapes_and_all_payload_hashes():
    module, inputs, execution, expected = run_case(
        (2, 3), (4, 3), (1, 2, 3, 4, 5, 6), tuple(range(1, 13)), False, True)
    output = execution.outputs[0]
    assert execution == MatmulExecutionV1(
        (TensorOutputV1(vid("out"), tensor_type(2, 4), expected, hashlib.sha256(expected).hexdigest()),),
        (MatmulOperationFactsV1(
            vid("out"), 1, 2, 4, 3, False, True, (2, 3), (4, 3), (2, 4),
            inputs[0].data_sha256, inputs[1].data_sha256, output.data_sha256,
        ),),
    )
    with pytest.raises(FrozenInstanceError):
        execution.operation_facts[0].k_count = 99
    assert validate_tensor_ops_v1(module) == ()


def execution_code(program, inputs, **kwargs) -> str:
    with pytest.raises(TensorOpsErrorV1) as caught:
        execute_matmul_tensor_v1(program, inputs, **kwargs)
    return caught.value.code


def test_slice5_rejects_nonexact_mutable_aliased_custom_and_nonfinite_inputs_and_results():
    module = make_module(tensor_type(1, 1), tensor_type(1, 1), tensor_type(1, 1))
    program = bind_tensor_module_v1(module, ())
    good = (input_record("lhs", tensor_type(1, 1), (2.0,)), input_record("rhs", tensor_type(1, 1), (3.0,)))
    class CustomInput(TensorInputV1):
        pass
    bad_nan = f32_bytes((math.nan,))
    aliased_data = f32_bytes((2.0,))
    aliased_payloads = (
        TensorInputV1(vid("lhs"), tensor_type(1, 1), aliased_data,
                      hashlib.sha256(aliased_data).hexdigest()),
        TensorInputV1(vid("rhs"), tensor_type(1, 1), aliased_data,
                      hashlib.sha256(aliased_data).hexdigest()),
    )
    attacks = (
        list(good), (good[0], good[0]), aliased_payloads,
        (replace(good[0], data_le_bytes=bytearray(good[0].data_le_bytes)), good[1]),
        (CustomInput(good[0].value_id, good[0].tensor_type, good[0].data_le_bytes, good[0].data_sha256), good[1]),
        (replace(good[0], data_le_bytes=bad_nan, data_sha256=hashlib.sha256(bad_nan).hexdigest()), good[1]),
    )
    assert all(execution_code(program, item) == "TIR012" for item in attacks)
    huge = (input_record("lhs", tensor_type(1, 1), (3.4e38,)), input_record("rhs", tensor_type(1, 1), (2.0,)))
    assert execution_code(program, huge) == "TIR012"


def test_slice5_element_and_operation_budgets_are_checked_before_execution(monkeypatch):
    module = make_module(tensor_type(2, 3), tensor_type(3, 4), tensor_type(2, 4))
    program = bind_tensor_module_v1(module, ())
    inputs = (input_record("lhs", tensor_type(2, 3), range(6)), input_record("rhs", tensor_type(3, 4), range(12)))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    monkeypatch.setattr(candidate, "_matmul_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed")))
    assert execution_code(program, inputs, max_output_elements=7) == "TIR014"
    assert execution_code(program, inputs, max_multiply_adds=23) == "TIR014"
    assert execution_code(program, inputs, max_output_elements=True) == "TIR014"


def test_slice5_candidate_indexing_rounding_and_test_oracle_are_independently_poisonable(monkeypatch):
    lhs, rhs = (1.25, -2.5, 3.75, 4.5, -5.25, 6.0), tuple(x / 7 for x in range(1, 13))
    module = make_module(tensor_type(2, 3), tensor_type(3, 4), tensor_type(2, 4))
    program = bind_tensor_module_v1(module, ())
    inputs = (input_record("lhs", tensor_type(2, 3), lhs), input_record("rhs", tensor_type(3, 4), rhs))
    expected, _ = scalar_oracle(lhs, (2, 3), rhs, (3, 4), False, False)
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poisoned_candidate:
        poisoned_candidate.setattr(candidate, "_matmul_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index poison")))
        poisoned_candidate.setattr(candidate, "_round_f32", lambda value: 0.0)
        assert scalar_oracle(lhs, (2, 3), rhs, (3, 4), False, False)[0] == expected
    with monkeypatch.context() as poisoned_oracle:
        poisoned_oracle.setattr(__import__(__name__), "scalar_oracle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oracle poison")))
        assert execute_matmul_tensor_v1(program, inputs).outputs[0].data_le_bytes == expected


def test_slice5_execution_is_deterministic_concurrent_atomic_and_returns_fresh_bytes():
    lhs = tuple(float(x - 5) for x in range(12))
    rhs = tuple(float(x % 5 - 2) for x in range(20))
    module = make_module(tensor_type(3, 4), tensor_type(4, 5), tensor_type(3, 5))
    program = bind_tensor_module_v1(module, ())
    inputs = (input_record("lhs", tensor_type(3, 4), lhs), input_record("rhs", tensor_type(4, 5), rhs))
    first = execute_matmul_tensor_v1(program, inputs)
    second = execute_matmul_tensor_v1(program, inputs)
    assert first == second
    assert first.outputs[0].data_le_bytes is not second.outputs[0].data_le_bytes
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: execute_matmul_tensor_v1(program, inputs), range(64)))
    assert observed == (first,) * 64
    assert execution_code(program, inputs, max_multiply_adds=59) == "TIR014"
    assert inputs[0].data_le_bytes == f32_bytes(lhs)
    assert inputs[1].data_le_bytes == f32_bytes(rhs)
