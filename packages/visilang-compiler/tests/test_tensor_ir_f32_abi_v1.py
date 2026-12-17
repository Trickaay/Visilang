from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import math
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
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
    dump_tensor_module_v1,
    validate_tensor_module_v1,
)
from relativity_kernel_dsl.tensor_abi_v1 import (
    CONSTANT_BYTE_BUDGET_V1,
    INT_MAX_V1,
    TensorABIErrorV1,
    TensorABIRowV1,
    TensorABIV1,
    EncodedF32TensorV1,
    encode_f32_tensor_v1,
    plan_tensor_abi_v1,
)
from relativity_kernel_dsl.tensor_abi_decoder_v1 import (
    TensorABIDecodeErrorV1,
    decode_tensor_abi_v1,
)


def o(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice2", line, 1)


def i(name: str) -> TensorValueIdV1:
    return TensorValueIdV1(name)


def t(*shape: int) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(x) for x in shape))


def constant(name: str, tensor_type: TensorTypeV1, values: tuple[float, ...]) -> TensorConstantV1:
    encoded = encode_f32_tensor_v1(tensor_type, values)
    return TensorConstantV1(i(name), tensor_type, encoded.data_le_hex,
                            encoded.data_sha256, o(2), ())


def module_with(const: TensorConstantV1, *, parameter_type: TensorTypeV1 | None = None) -> TensorModuleV1:
    parameters = () if parameter_type is None else (
        TensorParameterV1(i("p"), parameter_type, o(1), ()),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice2", (), parameters, (const,), (),
        (TensorResultV1(i(const.id.value)),), o(1),
    )


def error_code(call) -> str:
    with pytest.raises((TensorABIErrorV1, TensorABIDecodeErrorV1)) as caught:
        call()
    return caught.value.code


@pytest.mark.parametrize(("shape", "count", "nbytes", "strides"), (
    ((), 1, 4, ()),
    ((0,), 0, 0, (4,)),
    ((2, 3), 6, 24, (12, 4)),
    ((2, 0, 3), 0, 0, (0, 12, 4)),
    ((1, 2, 3, 4), 24, 96, (96, 48, 16, 4)),
))
def test_slice2_dense_row_major_abi_ranks_zero_through_four(shape, count, nbytes, strides):
    tensor_type = t(*shape)
    values = tuple(float(x) for x in range(count))
    abi = plan_tensor_abi_v1(module_with(constant("c", tensor_type, values)))
    row = abi.rows[0]
    assert (row.role, row.dtype, row.layout, row.shape, row.strides_bytes,
            row.element_count, row.nbytes, row.byte_order) == (
        "CONSTANT", "F32", "DENSE_ROW_MAJOR", shape, strides, count, nbytes, "little",
    )
    assert abi.constant_nbytes == nbytes


def test_slice2_parameter_and_operation_result_have_no_payload_bytes():
    parameter_type = t(2, 3)
    op = TensorOperationV1(i("neg"), TensorOpcodeV1.NEG, (i("p"),),
                           NoAttributesV1(), t(2, 3), o(3))
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice2", (),
        (TensorParameterV1(i("p"), parameter_type, o(1), ()),), (), (op,),
        (TensorResultV1(i("neg")),), o(1),
    )
    abi = plan_tensor_abi_v1(module)
    assert tuple(row.role for row in abi.rows) == ("PARAMETER", "RESULT")
    assert all(row.data_le_hex is None and row.data_sha256 is None for row in abi.rows)
    assert all((row.shape, row.strides_bytes, row.element_count, row.nbytes) ==
               ((2, 3), (12, 4), 6, 24) for row in abi.rows)


def test_slice2_zero_extent_strides_are_formula_derived_not_collapsed():
    row = plan_tensor_abi_v1(module_with(constant("z", t(2, 0, 3), ()))).rows[0]
    assert row.strides_bytes == (0, 12, 4)
    assert row.element_count == row.nbytes == 0


@pytest.mark.parametrize("bad_type", (
    TensorTypeV1(DTypeV1.F32, (StaticDimensionV1(-1),)),
    TensorTypeV1(DTypeV1.F32, (StaticDimensionV1(INT_MAX_V1 + 1),)),
    TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(1) for _ in range(5))),
))
def test_slice2_module_dump_rejects_invalid_static_shapes(bad_type):
    c = TensorConstantV1(i("bad"), bad_type, "", hashlib.sha256(b"").hexdigest(), o(2), ())
    module = module_with(c)
    diagnostics = validate_tensor_module_v1(module)
    assert diagnostics and diagnostics[0].code in {"TIR004", "TIR006"}
    with pytest.raises(ValueError, match=diagnostics[0].code):
        dump_tensor_module_v1(module)


def test_slice2_checked_arithmetic_rejects_u64_overflow_and_intmax_elements_without_allocation():
    overflow = t(INT_MAX_V1, INT_MAX_V1, INT_MAX_V1)
    zero_with_stride_overflow = t(0, INT_MAX_V1, INT_MAX_V1, INT_MAX_V1)
    too_many = t(INT_MAX_V1, 2)
    for tensor_type in (overflow, zero_with_stride_overflow, too_many):
        c = TensorConstantV1(i("bad"), tensor_type, "", hashlib.sha256(b"").hexdigest(), o(2), ())
        assert validate_tensor_module_v1(module_with(c))[0].code == "TIR006"


def test_slice2_symbolic_type_is_structurally_valid_but_abi_resolution_is_deferred():
    symbolic = TensorTypeV1(
        DTypeV1.F32, (SymbolicDimensionV1(TensorDimensionSymbolIdV1("n")),))
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice2",
        (TensorDimensionSymbolV1(TensorDimensionSymbolIdV1("n"), 0, 8),),
        (TensorParameterV1(i("p"), symbolic, o(1), ()),), (), (),
        (TensorResultV1(i("p")),), o(1),
    )
    assert validate_tensor_module_v1(module) == ()
    assert error_code(lambda: plan_tensor_abi_v1(module)) == "TIR004"


def test_slice2_encoder_is_exact_flat_tuple_finite_f32_and_preserves_bits():
    values = (0.0, -0.0, 2.0 ** -149, float.fromhex("0x1.fffffep+127"))
    encoded = encode_f32_tensor_v1(t(4), values)
    expected = struct.pack("<4f", *values)
    assert type(encoded) is EncodedF32TensorV1
    assert type(encoded.data) is bytes and encoded.data == expected
    assert encoded.data_le_hex == "000000000000008001000000ffff7f7f"
    assert encoded.data_sha256 == hashlib.sha256(expected).hexdigest()
    with pytest.raises(FrozenInstanceError):
        encoded.data = b""


@pytest.mark.parametrize("values", (
    [1.0], bytearray(b"x"), (True,), (1,), (float("nan"),), (float("inf"),),
    (1e39,), ((1.0,),), (object(),),
))
def test_slice2_encoder_rejects_mutable_coercive_nested_nonfinite_or_overflow_inputs(values):
    with pytest.raises((TypeError, ValueError, TensorABIErrorV1)):
        encode_f32_tensor_v1(t(1), values)


def test_slice2_encoder_rejects_subclasses_custom_types_and_wrong_length():
    class FloatSubclass(float):
        pass
    class TypeSubclass(TensorTypeV1):
        pass
    with pytest.raises(TypeError):
        encode_f32_tensor_v1(t(1), (FloatSubclass(1.0),))
    with pytest.raises(TypeError):
        encode_f32_tensor_v1(TypeSubclass(DTypeV1.F32, (StaticDimensionV1(1),)), (1.0,))
    with pytest.raises(ValueError):
        encode_f32_tensor_v1(t(2), (1.0,))


@pytest.mark.parametrize("attack", (
    "uppercase", "odd", "nonhex", "length", "hash", "hash_upper", "nan", "inf",
))
def test_slice2_semantic_constant_validation_rejects_noncanonical_or_nonfinite_payloads(attack):
    good = constant("c", t(1), (1.0,))
    if attack == "uppercase":
        bad = replace(good, data_le_hex="0000803F")
    elif attack == "odd":
        bad = replace(good, data_le_hex="0000803")
    elif attack == "nonhex":
        bad = replace(good, data_le_hex="0000803g")
    elif attack == "length":
        bad = replace(good, data_le_hex="")
    elif attack == "hash":
        bad = replace(good, data_sha256="0" * 64)
    elif attack == "hash_upper":
        bad = replace(good, data_sha256=good.data_sha256.upper())
    elif attack == "nan":
        payload = struct.pack("<I", 0x7fc00001)
        bad = replace(good, data_le_hex=payload.hex(), data_sha256=hashlib.sha256(payload).hexdigest())
    else:
        payload = struct.pack("<I", 0x7f800000)
        bad = replace(good, data_le_hex=payload.hex(), data_sha256=hashlib.sha256(payload).hexdigest())
    module = module_with(bad)
    assert validate_tensor_module_v1(module)[0].code == "TIR007"
    with pytest.raises(ValueError, match="TIR007"):
        dump_tensor_module_v1(module)


def test_slice2_constant_budget_is_checked_from_hex_length_before_decode(monkeypatch):
    # 16 rows stay individually within INT_MAX while their declared total exceeds 64 MiB.
    per = CONSTANT_BYTE_BUDGET_V1 // 16 + 4
    payload = "00" * per
    constants = tuple(
        TensorConstantV1(i(f"c{x}"), t(per // 4), payload, "0" * 64, o(2), ())
        for x in range(16)
    )
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice2", (), (), constants, (),
        (TensorResultV1(i("c0")),), o(1),
    )
    assert validate_tensor_module_v1(module)[0].code == "TIR014"


def test_slice2_decoder_reconstructs_values_shape_and_strides_from_public_records():
    values = (0.0, -0.0, 2.0 ** -149, 1.5, -2.25, 3.0)
    abi = plan_tensor_abi_v1(module_with(constant("c", t(2, 3), values)))
    decoded = decode_tensor_abi_v1(abi)
    row = decoded.rows[0]
    assert (row.value_id, row.role, row.shape, row.strides_bytes) == (
        "c", "CONSTANT", (2, 3), (12, 4),
    )
    assert struct.pack("<6f", *row.values) == struct.pack("<6f", *values)


@pytest.mark.parametrize("attack", (
    "schema", "role", "dtype", "layout", "shape", "strides", "count", "nbytes",
    "endian", "payload_none", "payload_length", "hash", "total", "mutable_rows",
))
def test_slice2_independent_decoder_rejects_stale_or_forged_abi(attack):
    abi = plan_tensor_abi_v1(module_with(constant("c", t(2, 3), tuple(float(x) for x in range(6)))))
    row = abi.rows[0]
    changes = {
        "role": {"role": "PARAMETER"}, "dtype": {"dtype": "F64"},
        "layout": {"layout": "COLUMN_MAJOR"}, "shape": {"shape": (3, 2)},
        "strides": {"strides_bytes": (4, 8)}, "count": {"element_count": 5},
        "nbytes": {"nbytes": 20}, "endian": {"byte_order": "big"},
        "payload_none": {"data_le_hex": None}, "payload_length": {"data_le_hex": ""},
        "hash": {"data_sha256": "0" * 64},
    }
    if attack == "schema":
        bad = replace(abi, schema="stale")
    elif attack == "total":
        bad = replace(abi, constant_nbytes=0)
    elif attack == "mutable_rows":
        bad = replace(abi, rows=list(abi.rows))
    else:
        bad = replace(abi, rows=(replace(row, **changes[attack]),))
    with pytest.raises((TypeError, TensorABIDecodeErrorV1)):
        decode_tensor_abi_v1(bad)


def test_slice2_decoder_rejects_nonfinite_payload_even_with_matching_hash():
    abi = plan_tensor_abi_v1(module_with(constant("c", t(1), (1.0,))))
    for bits in (0x7f800001, 0x7fc00001, 0x7f800000):
        payload = struct.pack("<I", bits)
        row = replace(abi.rows[0], data_le_hex=payload.hex(),
                      data_sha256=hashlib.sha256(payload).hexdigest())
        assert error_code(lambda row=row: decode_tensor_abi_v1(replace(abi, rows=(row,)))) == "TIR007"


def test_slice2_decoder_is_independent_of_encoder_and_planner_helpers(monkeypatch):
    import relativity_kernel_dsl.tensor_abi_v1 as candidate
    abi = plan_tensor_abi_v1(module_with(constant("c", t(1), (1.25,))))
    monkeypatch.setattr(candidate, "encode_f32_tensor_v1", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
    monkeypatch.setattr(candidate, "plan_tensor_abi_v1", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
    assert decode_tensor_abi_v1(abi).rows[0].values == (1.25,)
    source = (Path(__file__).resolve().parents[1] / "src" / "relativity_kernel_dsl" /
              "tensor_abi_decoder_v1.py").read_text(encoding="utf-8")
    assert "encode_f32_tensor_v1" not in source
    assert "plan_tensor_abi_v1" not in source


def test_slice2_encoding_planning_and_decoding_are_deterministic_under_concurrency():
    tensor_type = t(2, 3)
    values = tuple(float(x) / 3.0 for x in range(6))
    module = module_with(constant("c", tensor_type, values))
    expected_encoded = encode_f32_tensor_v1(tensor_type, values)
    expected_abi = plan_tensor_abi_v1(module)
    expected_decoded = decode_tensor_abi_v1(expected_abi)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: encode_f32_tensor_v1(tensor_type, values), range(64))) == {expected_encoded}
        assert set(pool.map(lambda _: plan_tensor_abi_v1(module), range(64))) == {expected_abi}
        assert set(pool.map(lambda _: decode_tensor_abi_v1(expected_abi), range(64))) == {expected_decoded}


def test_slice2_records_are_exact_frozen_slotted_and_payload_owned():
    encoded = encode_f32_tensor_v1(t(1), (1.0,))
    abi = plan_tensor_abi_v1(module_with(constant("c", t(1), (1.0,))))
    assert type(abi) is TensorABIV1 and type(abi.rows) is tuple
    assert type(abi.rows[0]) is TensorABIRowV1
    for record in (EncodedF32TensorV1, TensorABIRowV1, TensorABIV1):
        assert record.__dataclass_params__.frozen
        assert "__dict__" not in record.__slots__
    assert bytes(encoded.data) is encoded.data
