"""Independent byte decoder for public TensorABI-v1 records.

This module deliberately imports no encoder, planner, size, stride, or validation
helper.  It reconstructs every dense F32 fact directly from immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct

from .tensor_abi_v1 import TensorABIRowV1, TensorABIV1

_INT_MAX = (1 << 31) - 1
_U64_MAX = (1 << 64) - 1
_BUDGET = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DecodedTensorABIRowV1:
    value_id: str
    role: str
    shape: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    values: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class DecodedTensorABIV1:
    rows: tuple[DecodedTensorABIRowV1, ...]


class TensorABIDecodeErrorV1(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _fail(code: str, message: str) -> None:
    raise TensorABIDecodeErrorV1(code, message)


def _reconstruct(row: TensorABIRowV1) -> tuple[int, int, tuple[int, ...]]:
    if (type(row.value_id) is not str or not row.value_id or
            type(row.role) is not str or row.role not in {"PARAMETER", "CONSTANT", "RESULT"} or
            type(row.dtype) is not str or row.dtype != "F32" or
            type(row.layout) is not str or row.layout != "DENSE_ROW_MAJOR"):
        _fail("TIR004", "decoder found stale dtype, layout, role, or identity")
    if type(row.byte_order) is not str or row.byte_order != "little":
        _fail("TIR007", "decoder requires canonical little-endian payload metadata")
    if type(row.shape) is not tuple or len(row.shape) > 4:
        _fail("TIR004", "decoder requires exact rank 0 through 4 shape metadata")

    count = 1
    shape = []
    for extent in row.shape:
        if type(extent) is not int or extent < 0 or extent > _INT_MAX:
            _fail("TIR006", "decoder found an invalid static extent")
        if extent and count > _U64_MAX // extent:
            _fail("TIR006", "decoder element product overflows u64")
        count *= extent
        shape.append(extent)
    if count > _INT_MAX or count > _U64_MAX // 4:
        _fail("TIR006", "decoder reconstructed an out-of-bounds tensor size")
    nbytes = count * 4

    trailing = 4
    reverse = []
    for reverse_index, extent in enumerate(reversed(shape)):
        if trailing > _U64_MAX:
            _fail("TIR006", "decoder reconstructed a stride that overflows u64")
        reverse.append(trailing)
        if reverse_index + 1 < len(shape):
            if extent and trailing > _U64_MAX // extent:
                _fail("TIR006", "decoder reconstructed a stride that overflows u64")
            trailing *= extent
    strides = tuple(reversed(reverse))
    if (type(row.strides_bytes) is not tuple or
            any(type(value) is not int for value in row.strides_bytes) or
            row.strides_bytes != strides or
            type(row.element_count) is not int or row.element_count != count or
            type(row.nbytes) is not int or row.nbytes != nbytes):
        _fail("TIR006", "decoder reconstructed different size or stride metadata")
    return count, nbytes, strides


def decode_tensor_abi_v1(abi: TensorABIV1) -> DecodedTensorABIV1:
    """Revalidate and decode exact finite F32 values without candidate helpers."""
    if type(abi) is not TensorABIV1:
        raise TypeError("abi must be exact TensorABIV1")
    if (type(abi.schema) is not str or abi.schema != "relativity.tensor-abi/v1" or
            type(abi.rows) is not tuple or
            any(type(row) is not TensorABIRowV1 for row in abi.rows) or
            type(abi.constant_nbytes) is not int):
        raise TypeError("decoder requires exact immutable TensorABI-v1 metadata")

    reconstructed = []
    declared_constant_bytes = 0
    layouts = []
    for row in abi.rows:
        count, nbytes, strides = _reconstruct(row)
        layouts.append((row, count, nbytes, strides))
        if row.role == "CONSTANT":
            if type(row.data_le_hex) is not str or type(row.data_sha256) is not str:
                _fail("TIR007", "constant rows require exact payload and hash strings")
            declared_constant_bytes += nbytes
        elif row.data_le_hex is not None or row.data_sha256 is not None:
            _fail("TIR007", "parameter and result rows cannot carry payload bytes")
    if declared_constant_bytes > _BUDGET:
        _fail("TIR014", "constant total exceeds the 64 MiB byte budget")
    if abi.constant_nbytes != declared_constant_bytes:
        _fail("TIR014", "ABI constant total does not match reconstructed rows")

    for row, count, nbytes, strides in layouts:
        values = None
        if row.role == "CONSTANT":
            data_hex = row.data_le_hex
            digest = row.data_sha256
            assert type(data_hex) is str and type(digest) is str
            if (len(data_hex) != nbytes * 2 or len(data_hex) % 2 or
                    any(character not in "0123456789abcdef" for character in data_hex) or
                    len(digest) != 64 or
                    any(character not in "0123456789abcdef" for character in digest)):
                _fail("TIR007", "constant payload or hash is noncanonical")
            data = bytes.fromhex(data_hex)
            if hashlib.sha256(data).hexdigest() != digest:
                _fail("TIR007", "constant payload hash mismatch")
            decoded = []
            for offset in range(0, nbytes, 4):
                value = struct.unpack_from("<f", data, offset)[0]
                if not math.isfinite(value):
                    _fail("TIR007", "constant payload contains nonfinite binary32")
                decoded.append(value)
            if len(decoded) != count:
                _fail("TIR007", "decoded constant element count mismatch")
            values = tuple(decoded)
        reconstructed.append(DecodedTensorABIRowV1(
            row.value_id, row.role, row.shape, strides, values,
        ))
    return DecodedTensorABIV1(tuple(reconstructed))


__all__ = (
    "DecodedTensorABIRowV1",
    "DecodedTensorABIV1",
    "TensorABIDecodeErrorV1",
    "decode_tensor_abi_v1",
)
