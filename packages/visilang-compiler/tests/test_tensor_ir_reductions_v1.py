"""TensorIR-v1 Slice 6 strict reductions and empty-domain semantics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    DTypeV1, NoAttributesV1, ReductionAttributesV1, StaticDimensionV1,
    SymbolicDimensionV1, TensorDimensionSymbolIdV1, TensorDimensionSymbolV1,
    TensorModuleV1, TensorOpcodeV1, TensorOperationV1, TensorOriginKindV1,
    TensorOriginV1, TensorParameterV1, TensorResultV1, TensorTypeV1,
    TensorValueIdV1,
)
from relativity_kernel_dsl.tensor_ops_v1 import (
    ReductionExecutionV1, ReductionOperationFactsV1, TensorInputV1,
    TensorOpsErrorV1, TensorOutputV1, execute_reduction_tensor_v1,
    infer_tensor_operation_type_v1, validate_bound_tensor_ops_v1,
    validate_tensor_ops_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1

REDUCTIONS = (
    TensorOpcodeV1.REDUCE_SUM,
    TensorOpcodeV1.REDUCE_MEAN,
    TensorOpcodeV1.REDUCE_MAX,
)


def vid(value: str) -> TensorValueIdV1:
    return TensorValueIdV1(value)


def sid(value: str) -> TensorDimensionSymbolIdV1:
    return TensorDimensionSymbolIdV1(value)


def origin(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice6", line, 1)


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


def result_shape(shape: tuple[int | str, ...], axes: tuple[int, ...], keepdims: bool):
    return tuple(1 if i in axes else extent for i, extent in enumerate(shape) if keepdims or i not in axes)


def make_module(opcode, shape, axes, keepdims, *, symbols=(), stored_shape=None, attrs=None, operands=None):
    source_type = tensor_type(*shape)
    expected = result_shape(shape, axes, keepdims) if stored_shape is None else stored_shape
    operation = TensorOperationV1(
        vid("out"), opcode, (vid("x"),) if operands is None else operands,
        ReductionAttributesV1(tuple(axes), keepdims) if attrs is None else attrs,
        tensor_type(*expected), origin(3),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice6", symbols,
        (TensorParameterV1(vid("x"), clone_type(source_type), origin(2), ()),), (),
        (operation,), (TensorResultV1(vid("out")),), origin(1),
    )


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_bytes(values) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def input_record(shape, values) -> TensorInputV1:
    data = f32_bytes(values)
    return TensorInputV1(vid("x"), tensor_type(*shape), data, hashlib.sha256(data).hexdigest())


def unravel(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coordinate = [0] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        coordinate[axis] = flat % shape[axis]
        flat //= shape[axis]
    return tuple(coordinate)


def ravel(coordinate: tuple[int, ...], shape: tuple[int, ...]) -> int:
    flat = 0
    for value, extent in zip(coordinate, shape):
        flat = flat * extent + value
    return flat


def scalar_reduction_oracle(opcode, shape, axes, keepdims, values) -> tuple[bytes, int, int]:
    """Independent direct scalar loop; imports no candidate helpers."""
    reduced_shape = tuple(shape[axis] for axis in axes)
    output_shape = result_shape(shape, axes, keepdims)
    output_count = math.prod(output_shape)
    reduced_count = math.prod(reduced_shape)
    if reduced_count == 0 and opcode is not TensorOpcodeV1.REDUCE_SUM and output_count:
        raise ValueError("empty reduced domain")
    payload = bytearray()
    for output_flat in range(output_count):
        output_coordinate = unravel(output_flat, output_shape)
        base = [0] * len(shape)
        cursor = 0
        for axis in range(len(shape)):
            if axis in axes:
                continue
            base[axis] = output_coordinate[axis] if keepdims else output_coordinate[cursor]
            cursor += 1
        accumulator = f32(0.0)
        best = None
        for reduced_flat in range(reduced_count):
            reduced_coordinate = unravel(reduced_flat, reduced_shape)
            coordinate = list(base)
            for axis, value in zip(axes, reduced_coordinate):
                coordinate[axis] = value
            item = f32(values[ravel(tuple(coordinate), shape)])
            if opcode is TensorOpcodeV1.REDUCE_MAX:
                if best is None or item > best:
                    best = item
            else:
                accumulator = f32(accumulator + item)
        if opcode is TensorOpcodeV1.REDUCE_SUM:
            answer = accumulator
        elif opcode is TensorOpcodeV1.REDUCE_MEAN:
            answer = f32(accumulator / f32(reduced_count))
        else:
            assert best is not None
            answer = best
        payload.extend(struct.pack("<f", answer))
    return bytes(payload), output_count, reduced_count


def run_case(opcode, shape, axes, keepdims, values):
    module = make_module(opcode, shape, axes, keepdims)
    supplied = input_record(shape, values)
    expected, output_count, reduced_count = scalar_reduction_oracle(
        opcode, shape, axes, keepdims, values)
    execution = execute_reduction_tensor_v1(bind_tensor_module_v1(module, ()), (supplied,))
    return module, supplied, execution, expected, output_count, reduced_count


def diagnostic(module) -> str | None:
    result = validate_tensor_ops_v1(module)
    return result[0].code if result else None


def execution_code(program, inputs, **kwargs) -> str:
    with pytest.raises(TensorOpsErrorV1) as caught:
        execute_reduction_tensor_v1(program, inputs, **kwargs)
    return caught.value.code


@pytest.mark.parametrize(("shape", "axes", "keepdims"), (
    ((5,), (0,), False), ((2, 3), (1,), True), ((2, 3, 4), (0, 2), False),
    ((2, 2, 2, 3), (1, 3), True),
))
@pytest.mark.parametrize("opcode", REDUCTIONS)
def test_slice6_ranks_one_through_four_multi_axis_and_keepdims_match_independent_oracle(opcode, shape, axes, keepdims):
    values = tuple(f32(((i * 7) % 17 - 8) / 3) for i in range(math.prod(shape)))
    module, supplied, execution, expected, _, _ = run_case(opcode, shape, axes, keepdims, values)
    assert validate_tensor_ops_v1(module) == ()
    assert execution.outputs[0].data_le_bytes == expected
    assert supplied.data_le_bytes == f32_bytes(values)
    assert execution.outputs[0].data_le_bytes is not supplied.data_le_bytes


def test_slice6_shape_inference_preserves_unaffected_symbols_and_requires_exact_attributes():
    n = TensorDimensionSymbolV1(sid("n"), 0, 5)
    source = tensor_type("n", 3, 4)
    expected = tensor_type("n", 1, 1)
    assert infer_tensor_operation_type_v1(
        TensorOpcodeV1.REDUCE_SUM, (source,), ReductionAttributesV1((1, 2), True)) == expected
    module = make_module(TensorOpcodeV1.REDUCE_MEAN, ("n", 3, 4), (1, 2), True, symbols=(n,))
    assert validate_tensor_ops_v1(module) == ()
    assert validate_bound_tensor_ops_v1(bind_tensor_module_v1(module, ((sid("n"), 0),))) == ()
    op = module.operations[0]
    assert diagnostic(replace(module, operations=(replace(op, operands=()),))) == "TIR008"
    assert diagnostic(replace(module, operations=(replace(op, attributes=NoAttributesV1()),))) == "TIR008"
    assert diagnostic(replace(module, operations=(replace(op, result_type=tensor_type(1, "n")),))) == "TIR009"


@pytest.mark.parametrize("axes", ((), (1, 0), (0, 0), (-1,), (2,), (True,)))
def test_slice6_axes_are_nonempty_exact_sorted_unique_normalized_and_in_range(axes):
    attrs = ReductionAttributesV1(axes, False)
    module = make_module(TensorOpcodeV1.REDUCE_SUM, (2, 3), (0,), False, attrs=attrs)
    assert diagnostic(module) in {"TIR008", "TIR009"}


def test_slice6_scalar_has_no_valid_nonempty_reduction_axis_and_keepdims_is_exact_bool():
    with pytest.raises(TensorOpsErrorV1) as caught:
        infer_tensor_operation_type_v1(
            TensorOpcodeV1.REDUCE_SUM, (tensor_type(),), ReductionAttributesV1((0,), False))
    assert caught.value.code == "TIR009"
    module = make_module(TensorOpcodeV1.REDUCE_SUM, (2,), (0,), False,
                         attrs=ReductionAttributesV1((0,), 1))
    assert diagnostic(module) == "TIR008"


def test_slice6_empty_reduced_domain_sum_is_positive_zero_but_mean_and_max_reject_before_partial(monkeypatch):
    shape, axes = (2, 0, 3), (1,)
    _, _, execution, expected, output_count, reduced_count = run_case(
        TensorOpcodeV1.REDUCE_SUM, shape, axes, False, ())
    assert reduced_count == 0 and output_count == 6
    assert execution.outputs[0].data_le_bytes == expected == struct.pack("<I", 0) * 6
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    for opcode in (TensorOpcodeV1.REDUCE_MEAN, TensorOpcodeV1.REDUCE_MAX):
        module = make_module(opcode, shape, axes, False)
        program = bind_tensor_module_v1(module, ())
        with monkeypatch.context() as poison:
            poison.setattr(candidate, "_reduce_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("partial")))
            assert execution_code(program, (input_record(shape, ()),)) == "TIR012"


@pytest.mark.parametrize("opcode", REDUCTIONS)
def test_slice6_unreduced_zero_dimension_is_valid_empty_output(opcode):
    shape, axes = (0, 2, 3), (1, 2)
    module = make_module(opcode, shape, axes, False)
    execution = execute_reduction_tensor_v1(
        bind_tensor_module_v1(module, ()), (input_record(shape, ()),))
    facts = execution.operation_facts[0]
    assert execution.outputs[0].data_le_bytes == b""
    assert (facts.output_elements, facts.reduced_elements, facts.visited_elements) == (0, 6, 0)
    assert facts.empty_policy == ("POSITIVE_ZERO" if opcode is TensorOpcodeV1.REDUCE_SUM else "REQUIRE_NONEMPTY")


def test_slice6_ordered_f32_sum_mean_subnormal_cancellation_max_ties_and_signed_zero_bits():
    sum_values = (16777216.0, 1.0, -16777216.0, 1.401298464324817e-45)
    _, _, summed, expected_sum, _, _ = run_case(
        TensorOpcodeV1.REDUCE_SUM, (4,), (0,), False, sum_values)
    assert summed.outputs[0].data_le_bytes == expected_sum == struct.pack("<I", 1)
    _, _, mean, expected_mean, _, _ = run_case(
        TensorOpcodeV1.REDUCE_MEAN, (3,), (0,), False, (16777216.0, 1.0, -16777216.0))
    assert mean.outputs[0].data_le_bytes == expected_mean == struct.pack("<I", 0)
    for values, word in (((-0.0, 0.0), 0x80000000), ((0.0, -0.0), 0x00000000), ((3.0, 3.0), 0x40400000)):
        _, _, maximum, _, _, _ = run_case(TensorOpcodeV1.REDUCE_MAX, (2,), (0,), False, values)
        assert maximum.outputs[0].data_le_bytes == struct.pack("<I", word)


def test_slice6_symbolic_reduced_extent_empty_policy_is_decided_only_after_binding():
    n = TensorDimensionSymbolV1(sid("n"), 0, 4)
    module = make_module(TensorOpcodeV1.REDUCE_MAX, (2, "n"), (1,), False, symbols=(n,))
    assert validate_tensor_ops_v1(module) == ()
    empty = bind_tensor_module_v1(module, ((sid("n"), 0),))
    assert validate_bound_tensor_ops_v1(empty) == ()
    assert execution_code(empty, (input_record((2, 0), ()),)) == "TIR012"
    nonempty = bind_tensor_module_v1(module, ((sid("n"), 2),))
    execution = execute_reduction_tensor_v1(nonempty, (input_record((2, 2), (1, 4, 7, 3)),))
    assert execution.outputs[0].data_le_bytes == f32_bytes((4, 7))


def test_slice6_exact_immutable_execution_facts_bind_shapes_counts_hashes_and_policy():
    _, supplied, execution, expected, output_count, reduced_count = run_case(
        TensorOpcodeV1.REDUCE_MEAN, (2, 3, 4), (0, 2), True, range(24))
    output = execution.outputs[0]
    assert execution == ReductionExecutionV1(
        (TensorOutputV1(vid("out"), tensor_type(1, 3, 1), expected,
                        hashlib.sha256(expected).hexdigest()),),
        (ReductionOperationFactsV1(
            TensorOpcodeV1.REDUCE_MEAN, (2, 3, 4), (1, 3, 1), (0, 2), True,
            output_count, reduced_count, output_count * reduced_count,
            supplied.data_sha256, output.data_sha256, "REQUIRE_NONEMPTY",
        ),),
    )
    with pytest.raises(FrozenInstanceError):
        execution.operation_facts[0].visited_elements = 0


def test_slice6_inputs_and_results_reject_mutable_custom_alias_nonfinite_and_overflow():
    module = make_module(TensorOpcodeV1.REDUCE_SUM, (2,), (0,), False)
    program = bind_tensor_module_v1(module, ())
    good = input_record((2,), (1, 2))
    class CustomInput(TensorInputV1):
        pass
    nan_data = f32_bytes((math.nan, 1.0))
    inf_data = f32_bytes((math.inf, 1.0))
    attacks = (
        [good], (replace(good, data_le_bytes=bytearray(good.data_le_bytes)),),
        (CustomInput(good.value_id, good.tensor_type, good.data_le_bytes, good.data_sha256),),
        (replace(good, data_le_bytes=nan_data, data_sha256=hashlib.sha256(nan_data).hexdigest()),),
        (replace(good, data_le_bytes=inf_data, data_sha256=hashlib.sha256(inf_data).hexdigest()),),
    )
    assert all(execution_code(program, attack) == "TIR012" for attack in attacks)
    overflow = input_record((2,), (3.4e38, 3.4e38))
    assert execution_code(program, (overflow,)) == "TIR012"
    assert execute_reduction_tensor_v1(program, (good,)).outputs[0].data_le_bytes is not good.data_le_bytes

    second = TensorParameterV1(vid("y"), tensor_type(2), origin(4), ())
    alias_module = replace(module, parameters=(module.parameters[0], second))
    alias_program = bind_tensor_module_v1(alias_module, ())
    shared = f32_bytes((1.0, 2.0))
    aliased = (
        TensorInputV1(vid("x"), tensor_type(2), shared, hashlib.sha256(shared).hexdigest()),
        TensorInputV1(vid("y"), tensor_type(2), shared, hashlib.sha256(shared).hexdigest()),
    )
    assert execution_code(alias_program, aliased) == "TIR012"


def test_slice6_budgets_are_exact_and_preflight_before_traversal(monkeypatch):
    module = make_module(TensorOpcodeV1.REDUCE_SUM, (2, 3), (1,), False)
    program = bind_tensor_module_v1(module, ())
    supplied = input_record((2, 3), range(6))
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    monkeypatch.setattr(candidate, "_reduce_values", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed")))
    assert execution_code(program, (supplied,), max_output_elements=1) == "TIR014"
    assert execution_code(program, (supplied,), max_reduction_steps=5) == "TIR014"
    assert execution_code(program, (supplied,), max_output_elements=True) == "TIR014"


def test_slice6_candidate_traversal_rounding_empty_policy_and_oracle_are_independently_poisonable(monkeypatch):
    shape, axes, values = (2, 3), (1,), (1.0, 2.0, 3.0, -4.0, 5.0, 6.0)
    module = make_module(TensorOpcodeV1.REDUCE_SUM, shape, axes, False)
    program, supplied = bind_tensor_module_v1(module, ()), input_record(shape, values)
    expected = scalar_reduction_oracle(TensorOpcodeV1.REDUCE_SUM, shape, axes, False, values)[0]
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    with monkeypatch.context() as poison:
        poison.setattr(candidate, "_reduce_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("traversal")))
        poison.setattr(candidate, "_round_f32_reduction", lambda x: 99.0)
        poison.setattr(candidate, "_reduction_empty_policy", lambda opcode: "POISON")
        assert scalar_reduction_oracle(TensorOpcodeV1.REDUCE_SUM, shape, axes, False, values)[0] == expected
    with monkeypatch.context() as poison:
        poison.setattr(__import__(__name__), "scalar_reduction_oracle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oracle")))
        assert execute_reduction_tensor_v1(program, (supplied,)).outputs[0].data_le_bytes == expected


def test_slice6_execution_is_deterministic_concurrent_atomic_and_fresh():
    shape, values = (2, 3, 4), tuple(float(i - 10) for i in range(24))
    module = make_module(TensorOpcodeV1.REDUCE_MAX, shape, (0, 2), False)
    program, supplied = bind_tensor_module_v1(module, ()), input_record(shape, values)
    first = execute_reduction_tensor_v1(program, (supplied,))
    second = execute_reduction_tensor_v1(program, (supplied,))
    assert first == second
    assert first.outputs[0].data_le_bytes is not second.outputs[0].data_le_bytes
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: execute_reduction_tensor_v1(program, (supplied,)), range(64)))
    assert observed == (first,) * 64
