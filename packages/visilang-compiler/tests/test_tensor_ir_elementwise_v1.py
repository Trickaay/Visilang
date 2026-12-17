from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
import struct

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    BroadcastToAttributesV1,
    DTypeV1,
    NoAttributesV1,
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
)
from relativity_kernel_dsl.tensor_ops_v1 import (
    TensorInputV1,
    TensorOpsErrorV1,
    TensorOutputV1,
    execute_elementwise_tensor_v1,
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
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice4", line, 1)


def static_type(*shape: int) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(x) for x in shape))


def symbolic_type(*shape: int | str) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(
        SymbolicDimensionV1(sid(x)) if type(x) is str else StaticDimensionV1(x)
        for x in shape
    ))


def clone_type(tensor_type: TensorTypeV1) -> TensorTypeV1:
    return TensorTypeV1(tensor_type.dtype, tuple(
        StaticDimensionV1(item.value) if type(item) is StaticDimensionV1
        else SymbolicDimensionV1(sid(item.symbol_id.value))
        for item in tensor_type.shape
    ))


def f32_bytes(*values: float) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def constant(name: str, tensor_type: TensorTypeV1, *values: float) -> TensorConstantV1:
    data = f32_bytes(*values)
    return TensorConstantV1(
        vid(name), clone_type(tensor_type), data.hex(), hashlib.sha256(data).hexdigest(), origin(2), (),
    )


def operation(
    name: str,
    opcode: TensorOpcodeV1,
    operands: tuple[str, ...],
    result_type: TensorTypeV1,
    attributes: object | None = None,
    line: int = 3,
) -> TensorOperationV1:
    if attributes is None:
        owned_attributes = NoAttributesV1()
    elif type(attributes) is BroadcastToAttributesV1:
        owned_attributes = BroadcastToAttributesV1(clone_type(
            TensorTypeV1(DTypeV1.F32, attributes.shape)).shape)
    else:
        owned_attributes = attributes
    return TensorOperationV1(
        vid(name), opcode, tuple(vid(x) for x in operands), owned_attributes,
        clone_type(result_type), origin(line),
    )


def module_with(
    parameters: tuple[TensorParameterV1, ...],
    constants: tuple[TensorConstantV1, ...],
    operations: tuple[TensorOperationV1, ...],
    results: tuple[str, ...],
    symbols: tuple[TensorDimensionSymbolV1, ...] = (),
) -> TensorModuleV1:
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice4", symbols, parameters, constants,
        operations, tuple(TensorResultV1(vid(x)) for x in results), origin(1),
    )


def parameter(name: str, tensor_type: TensorTypeV1) -> TensorParameterV1:
    return TensorParameterV1(vid(name), clone_type(tensor_type), origin(2), ())


def diagnostic_code(module: TensorModuleV1) -> str | None:
    diagnostics = validate_tensor_ops_v1(module)
    return None if not diagnostics else diagnostics[0].code


def input_record(name: str, tensor_type: TensorTypeV1, *values: float) -> TensorInputV1:
    data = f32_bytes(*values)
    return TensorInputV1(vid(name), tensor_type, data, hashlib.sha256(data).hexdigest())


def direct_fixture_oracle() -> bytes:
    """Test-only scalar oracle with no candidate-module imports or shared helpers."""
    a = (0.5, 1.0, 2.0, 3.5, 3.0, -2.0)
    b = (1.0, -1.0, -2.0)
    result = bytearray()
    for flat, value in enumerate(a):
        added = struct.unpack("<f", struct.pack("<f", value + b[flat % 3]))[0]
        multiplied = struct.unpack("<f", struct.pack("<f", added * 2.0))[0]
        result.extend(struct.pack("<f", multiplied))
    return bytes(result)


def fixture_module() -> TensorModuleV1:
    t23 = static_type(2, 3)
    t3 = static_type(3)
    scalar = static_type()
    return module_with(
        (parameter("a", t23), parameter("b", t3)),
        (constant("scalar2", scalar, 2.0),),
        (
            operation("bb", TensorOpcodeV1.BROADCAST_TO, ("b",), t23,
                      BroadcastToAttributesV1(t23.shape), 3),
            operation("ss", TensorOpcodeV1.BROADCAST_TO, ("scalar2",), t23,
                      BroadcastToAttributesV1(t23.shape), 4),
            operation("sum", TensorOpcodeV1.ADD, ("a", "bb"), t23, line=5),
            operation("out", TensorOpcodeV1.MUL, ("sum", "ss"), t23, line=6),
        ),
        ("out",),
    )


def fixture_inputs() -> tuple[TensorInputV1, ...]:
    return (
        input_record("a", static_type(2, 3), 0.5, 1.0, 2.0, 3.5, 3.0, -2.0),
        input_record("b", static_type(3), 1.0, -1.0, -2.0),
    )


def test_slice4_exact_arity_attributes_and_stored_result_types():
    scalar = static_type()
    unary = module_with((parameter("x", scalar),), (), (
        operation("y", TensorOpcodeV1.NEG, ("x",), scalar),), ("y",))
    binary = module_with((parameter("x", scalar), parameter("z", scalar)), (), (
        operation("y", TensorOpcodeV1.ADD, ("x", "z"), scalar),), ("y",))
    broadcast = module_with((parameter("x", scalar),), (), (
        operation("y", TensorOpcodeV1.BROADCAST_TO, ("x",), static_type(2, 3),
                  BroadcastToAttributesV1(static_type(2, 3).shape)),), ("y",))
    assert validate_tensor_ops_v1(unary) == ()
    assert validate_tensor_ops_v1(binary) == ()
    assert validate_tensor_ops_v1(broadcast) == ()

    wrong_arity = replace(binary, operations=(replace(binary.operations[0], operands=(vid("x"),)),))
    wrong_attr = replace(binary, operations=(replace(
        binary.operations[0], attributes=BroadcastToAttributesV1(())),))
    stale_type = replace(binary, operations=(replace(binary.operations[0], result_type=static_type(1)),))
    wrong_broadcast_attr = replace(broadcast, operations=(replace(
        broadcast.operations[0], attributes=NoAttributesV1()),))
    assert diagnostic_code(wrong_arity) == "TIR008"
    assert diagnostic_code(wrong_attr) == "TIR008"
    assert diagnostic_code(wrong_broadcast_attr) == "TIR008"
    assert diagnostic_code(stale_type) == "TIR009"


@pytest.mark.parametrize("opcode", (
    TensorOpcodeV1.ADD, TensorOpcodeV1.SUB, TensorOpcodeV1.MUL, TensorOpcodeV1.DIV,
))
def test_slice4_binary_elementwise_requires_exact_identical_f32_type_without_broadcast(opcode):
    lhs = parameter("x", static_type(2, 3))
    rhs = parameter("z", static_type(3))
    module = module_with((lhs, rhs), (), (
        operation("y", opcode, ("x", "z"), static_type(2, 3)),), ("y",))
    assert diagnostic_code(module) == "TIR009"
    corrected = replace(module, parameters=(lhs, replace(rhs, type=static_type(2, 3))))
    assert validate_tensor_ops_v1(corrected) == ()


@pytest.mark.parametrize(("src", "dst", "accepted"), (
    ((), (2, 3), True),
    ((3,), (2, 3), True),
    ((1, 3), (2, 0, 3), True),
    ((1,), (0,), True),
    ((2, 3), (3,), False),
    ((2,), (2, 3), False),
    ((2, 3), (2, 4), False),
    ((1, 1, 1, 1), (1, 1, 1, 1, 1), False),
))
def test_slice4_broadcast_is_right_aligned_explicit_rank_bounded_and_empty_safe(src, dst, accepted):
    source = static_type(*src)
    target = static_type(*dst)
    module = module_with((parameter("x", source),), (), (
        operation("y", TensorOpcodeV1.BROADCAST_TO, ("x",), target,
                  BroadcastToAttributesV1(target.shape)),), ("y",))
    assert (validate_tensor_ops_v1(module) == ()) is accepted
    if not accepted:
        assert diagnostic_code(module) in {"TIR004", "TIR009"}


def test_slice4_symbol_equality_is_identity_only_and_static_one_is_the_only_expansion():
    symbols = (
        TensorDimensionSymbolV1(sid("n"), 1, 4),
        TensorDimensionSymbolV1(sid("m"), 1, 4),
        TensorDimensionSymbolV1(sid("one"), 1, 1),
    )
    same = module_with((parameter("x", symbolic_type("n")),), (), (
        operation("y", TensorOpcodeV1.BROADCAST_TO, ("x",), symbolic_type("n"),
                  BroadcastToAttributesV1(symbolic_type("n").shape)),), ("y",), symbols)
    different = replace(same, operations=(replace(
        same.operations[0], attributes=BroadcastToAttributesV1(symbolic_type("m").shape),
        result_type=symbolic_type("m")),))
    exact_one_symbol = replace(same, parameters=(parameter("x", symbolic_type("one")),),
                               operations=(replace(same.operations[0], attributes=BroadcastToAttributesV1(
                                   symbolic_type("m").shape), result_type=symbolic_type("m")),))
    static_one = replace(exact_one_symbol, parameters=(parameter("x", static_type(1)),))
    assert validate_tensor_ops_v1(same) == ()
    assert diagnostic_code(different) == "TIR009"
    assert diagnostic_code(exact_one_symbol) == "TIR009"
    assert validate_tensor_ops_v1(static_one) == ()


def test_slice4_bound_analysis_substitutes_exact_shapes_and_rejects_bound_staleness():
    n = TensorDimensionSymbolV1(sid("n"), 0, 4)
    symbolic = symbolic_type("n", 3)
    module = module_with((parameter("x", symbolic),), (), (
        operation("y", TensorOpcodeV1.NEG, ("x",), symbolic),), ("y",), (n,))
    program = bind_tensor_module_v1(module, ((sid("n"), 2),))
    assert validate_bound_tensor_ops_v1(program) == ()
    stale_op = replace(program.bound_module.operations[0], result_type=static_type(3, 2))
    stale = replace(program, bound_module=replace(program.bound_module, operations=(stale_op,)))
    assert validate_bound_tensor_ops_v1(stale)[0].code == "TIR005"


def test_slice4_inference_candidate_and_independent_validator_are_separate(monkeypatch):
    module = fixture_module()
    expected = static_type(2, 3)
    assert infer_tensor_operation_type_v1(
        TensorOpcodeV1.ADD, (expected, expected), NoAttributesV1()) == expected
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    monkeypatch.setattr(candidate, "infer_tensor_operation_type_v1", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
    assert validate_tensor_ops_v1(module) == ()
    assert validate_bound_tensor_ops_v1(bind_tensor_module_v1(module, ())) == ()


def test_slice4_focused_fixture_has_exact_row_major_f32_output():
    program = bind_tensor_module_v1(fixture_module(), ())
    outputs = execute_elementwise_tensor_v1(program, fixture_inputs())
    expected_data = direct_fixture_oracle()
    assert expected_data == f32_bytes(3.0, 0.0, 0.0, 9.0, 4.0, -8.0)
    assert outputs == (TensorOutputV1(
        vid("out"), static_type(2, 3), expected_data,
        hashlib.sha256(expected_data).hexdigest(),
    ),)
    assert outputs[0].data_le_bytes is not fixture_inputs()[0].data_le_bytes


def test_slice4_candidate_and_direct_oracle_survive_independent_poisoning(monkeypatch):
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    program = bind_tensor_module_v1(fixture_module(), ())
    expected = direct_fixture_oracle()
    with monkeypatch.context() as poisoned_candidate:
        poisoned_candidate.setattr(candidate, "_broadcast_values", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
        assert direct_fixture_oracle() == expected
    with monkeypatch.context() as poisoned_oracle:
        poisoned_oracle.setattr(__import__(__name__), "direct_fixture_oracle", lambda: (_ for _ in ()).throw(RuntimeError("poison")))
        assert execute_elementwise_tensor_v1(program, fixture_inputs())[0].data_le_bytes == expected


def test_slice4_scalar_neg_and_signed_zero_add_are_exact_binary32():
    scalar = static_type()
    module = module_with((parameter("x", scalar), parameter("z", scalar)), (), (
        operation("neg", TensorOpcodeV1.NEG, ("x",), scalar),
        operation("sum", TensorOpcodeV1.ADD, ("z", "z"), scalar, line=4),
    ), ("neg", "sum"))
    outputs = execute_elementwise_tensor_v1(bind_tensor_module_v1(module, ()), (
        input_record("x", scalar, 1.5), input_record("z", scalar, -0.0)))
    assert outputs[0].data_le_bytes == f32_bytes(-1.5)
    assert outputs[1].data_le_bytes == struct.pack("<I", 0x80000000)


def test_slice4_zero_extent_broadcast_and_elementwise_produce_owned_empty_results():
    empty = static_type(2, 0, 3)
    source = static_type(1, 0, 3)
    module = module_with((parameter("x", source),), (), (
        operation("b", TensorOpcodeV1.BROADCAST_TO, ("x",), empty,
                  BroadcastToAttributesV1(empty.shape)),
        operation("y", TensorOpcodeV1.ADD, ("b", "b"), empty, line=4),
    ), ("y",))
    output = execute_elementwise_tensor_v1(bind_tensor_module_v1(module, ()), (
        input_record("x", source),))[0]
    assert output.data_le_bytes == b""
    assert output.data_sha256 == hashlib.sha256(b"").hexdigest()


def execution_code(program, inputs) -> str:
    with pytest.raises(TensorOpsErrorV1) as caught:
        execute_elementwise_tensor_v1(program, inputs)
    return caught.value.code


def test_slice4_inputs_are_exact_complete_ordered_immutable_shape_hash_bytes_and_finite():
    module = fixture_module()
    program = bind_tensor_module_v1(module, ())
    good = fixture_inputs()
    a = good[0]
    attacks = (
        good[:-1], tuple(reversed(good)), list(good),
        (replace(a, value_id=vid("wrong")), good[1]),
        (replace(a, tensor_type=static_type(6)), good[1]),
        (replace(a, data_le_bytes=a.data_le_bytes[:-1]), good[1]),
        (replace(a, data_sha256="0" * 64), good[1]),
        (replace(a, data_le_bytes=f32_bytes(math.inf) + a.data_le_bytes[4:],
                 data_sha256=hashlib.sha256(f32_bytes(math.inf) + a.data_le_bytes[4:]).hexdigest()), good[1]),
    )
    assert all(execution_code(program, attack) == "TIR013" for attack in attacks)
    with pytest.raises(FrozenInstanceError):
        a.data_sha256 = "changed"


def test_slice4_divide_by_zero_and_nonfinite_are_rejected_before_any_result():
    scalar = static_type()
    module = module_with((parameter("x", scalar), parameter("z", scalar)), (), (
        operation("q", TensorOpcodeV1.DIV, ("x", "z"), scalar),), ("q",))
    program = bind_tensor_module_v1(module, ())
    assert execution_code(program, (
        input_record("x", scalar, 1.0), input_record("z", scalar, 0.0))) == "TIR013"
    overflow = module_with((parameter("x", scalar), parameter("z", scalar)), (), (
        operation("q", TensorOpcodeV1.MUL, ("x", "z"), scalar),), ("q",))
    assert execution_code(bind_tensor_module_v1(overflow, ()), (
        input_record("x", scalar, 3.4e38), input_record("z", scalar, 2.0))) == "TIR013"


def test_slice4_unsupported_opcode_and_tampered_budgets_fail_closed():
    module = fixture_module()
    program = bind_tensor_module_v1(module, ())
    unsupported_op = replace(program.bound_module.operations[0], opcode=TensorOpcodeV1.MATMUL)
    unsupported = replace(program, bound_module=replace(
        program.bound_module, operations=(unsupported_op,) + program.bound_module.operations[1:]))
    assert execution_code(unsupported, fixture_inputs()) == "TIR008"
    bad_budget = replace(program, budget_facts=replace(
        program.budget_facts, operation_count=program.budget_facts.operation_count + 1))
    assert execution_code(bad_budget, fixture_inputs()) == "TIR005"


def test_slice4_execution_is_deterministic_and_thread_safe():
    program = bind_tensor_module_v1(fixture_module(), ())
    inputs = fixture_inputs()
    expected = execute_elementwise_tensor_v1(program, inputs)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: execute_elementwise_tensor_v1(program, inputs), range(64)))
    assert observed == (expected,) * 64
    assert len({result[0].data_sha256 for result in observed}) == 1
