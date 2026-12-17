"""TensorIR-v1 Slice 2: checked dense F32 ABI and canonical constant packing.

This module plans immutable ABI metadata only.  It performs no operation shape
inference, tensor execution, NumPy/MLX work, allocation aliasing, or lowering.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct

from .tensor_ir_v1 import (
    DTypeV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorModuleV1,
    TensorTypeV1,
    validate_tensor_module_v1,
)

INT_MAX_V1 = (1 << 31) - 1
U64_MAX_V1 = (1 << 64) - 1
CONSTANT_BYTE_BUDGET_V1 = 64 * 1024 * 1024
_ABI_SCHEMA = "relativity.tensor-abi/v1"


@dataclass(frozen=True, slots=True)
class EncodedF32TensorV1:
    data: bytes
    data_le_hex: str
    data_sha256: str


@dataclass(frozen=True, slots=True)
class TensorABIRowV1:
    value_id: str
    role: str
    dtype: str
    layout: str
    shape: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    element_count: int
    nbytes: int
    byte_order: str
    data_le_hex: str | None
    data_sha256: str | None


@dataclass(frozen=True, slots=True)
class TensorABIV1:
    schema: str
    rows: tuple[TensorABIRowV1, ...]
    constant_nbytes: int


class TensorABIErrorV1(ValueError):
    """Fail-closed diagnostic raised by TensorABI-v1 packing and planning."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _fail(code: str, message: str) -> None:
    raise TensorABIErrorV1(code, message)


def _static_f32_layout(tensor_type: object) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    if type(tensor_type) is not TensorTypeV1:
        raise TypeError("tensor type must be exact TensorTypeV1")
    if type(tensor_type.dtype) is not DTypeV1 or tensor_type.dtype is not DTypeV1.F32:
        _fail("TIR004", "TensorABI-v1 requires exact F32 dtype")
    if type(tensor_type.shape) is not tuple or len(tensor_type.shape) > 4:
        _fail("TIR004", "TensorABI-v1 requires rank 0 through 4")
    if any(type(dimension) is SymbolicDimensionV1 for dimension in tensor_type.shape):
        _fail("TIR004", "symbolic TensorABI resolution is deferred")
    if any(type(dimension) is not StaticDimensionV1 for dimension in tensor_type.shape):
        raise TypeError("shape must contain exact dimension records")

    shape = []
    product = 1
    for dimension in tensor_type.shape:
        value = dimension.value
        if type(value) is not int:
            raise TypeError("static dimensions must contain exact non-bool ints")
        if value < 0 or value > INT_MAX_V1:
            _fail("TIR006", "static dimension is outside 0..INT_MAX")
        if value != 0 and product > U64_MAX_V1 // value:
            _fail("TIR006", "tensor element product overflows u64")
        product *= value
        shape.append(value)
    if product > INT_MAX_V1:
        _fail("TIR006", "tensor element count exceeds INT_MAX")
    if product > U64_MAX_V1 // 4:
        _fail("TIR006", "tensor byte size overflows u64")

    trailing = 4
    reversed_strides = []
    for reverse_index, extent in enumerate(reversed(shape)):
        if trailing > U64_MAX_V1:
            _fail("TIR006", "dense row-major stride overflows u64")
        reversed_strides.append(trailing)
        if reverse_index + 1 < len(shape):
            if extent and trailing > U64_MAX_V1 // extent:
                _fail("TIR006", "dense row-major stride overflows u64")
            trailing *= extent
    strides = tuple(reversed(reversed_strides))
    return tuple(shape), strides, product, product * 4


def encode_f32_tensor_v1(tensor_type: TensorTypeV1,
                         flat_values: tuple[float, ...]) -> EncodedF32TensorV1:
    """Pack an exact flat tuple as canonical finite little-endian binary32."""
    shape, _strides, element_count, nbytes = _static_f32_layout(tensor_type)
    del shape
    if nbytes > CONSTANT_BYTE_BUDGET_V1:
        _fail("TIR014", "constant exceeds the 64 MiB byte budget")
    if type(flat_values) is not tuple:
        raise TypeError("flat_values must be an exact immutable tuple")
    if len(flat_values) != element_count:
        raise ValueError("flat_values length must equal the static element count")

    for value in flat_values:
        if type(value) is not float:
            raise TypeError("every F32 input must be an exact float")
        if not math.isfinite(value):
            _fail("TIR007", "F32 inputs must be finite")

    packed = bytearray(nbytes)
    for index, value in enumerate(flat_values):
        try:
            struct.pack_into("<f", packed, index * 4, value)
        except (OverflowError, struct.error):
            _fail("TIR007", "F32 input overflows binary32")
        rounded = struct.unpack_from("<f", packed, index * 4)[0]
        if not math.isfinite(rounded):
            _fail("TIR007", "F32 rounding produced a nonfinite value")
    data = bytes(packed)
    if len(data) != nbytes:
        _fail("TIR007", "packed F32 byte length mismatch")
    return EncodedF32TensorV1(data, data.hex(), hashlib.sha256(data).hexdigest())


def _row(value_id: str, role: str, tensor_type: TensorTypeV1,
         data_le_hex: str | None, data_sha256: str | None) -> TensorABIRowV1:
    shape, strides, count, nbytes = _static_f32_layout(tensor_type)
    return TensorABIRowV1(
        value_id, role, "F32", "DENSE_ROW_MAJOR", shape, strides, count,
        nbytes, "little", data_le_hex, data_sha256,
    )


def plan_tensor_abi_v1(module: TensorModuleV1) -> TensorABIV1:
    """Purely derive dense row-major ABI rows from a valid static TensorIR module."""
    diagnostics = validate_tensor_module_v1(module)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    if type(module) is not TensorModuleV1:
        raise TypeError("module must be exact TensorModuleV1")

    rows = []
    for declaration in module.parameters:
        rows.append(_row(declaration.id.value, "PARAMETER", declaration.type, None, None))
    constant_nbytes = 0
    for declaration in module.constants:
        row = _row(declaration.id.value, "CONSTANT", declaration.type,
                   declaration.data_le_hex, declaration.data_sha256)
        constant_nbytes += row.nbytes
        rows.append(row)
    for operation in module.operations:
        rows.append(_row(operation.id.value, "RESULT", operation.result_type, None, None))
    if constant_nbytes > CONSTANT_BYTE_BUDGET_V1:
        _fail("TIR014", "constant total exceeds the 64 MiB byte budget")
    return TensorABIV1(_ABI_SCHEMA, tuple(rows), constant_nbytes)


__all__ = (
    "CONSTANT_BYTE_BUDGET_V1",
    "INT_MAX_V1",
    "U64_MAX_V1",
    "EncodedF32TensorV1",
    "TensorABIErrorV1",
    "TensorABIRowV1",
    "TensorABIV1",
    "encode_f32_tensor_v1",
    "plan_tensor_abi_v1",
)
