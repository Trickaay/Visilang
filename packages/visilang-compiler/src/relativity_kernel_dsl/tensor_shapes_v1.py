"""TensorIR-v1 Slice 3: bounded symbolic shapes and immutable bound programs.

This module substitutes declared bindings into stored types and attributes.  It
performs no operation-result inference and allocates no tensor payload storage.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, replace
from enum import Enum

from .tensor_abi_v1 import TensorABIRowV1, TensorABIV1
from .tensor_ir_v1 import (
    BroadcastToAttributesV1,
    DTypeV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorDimensionSymbolIdV1,
    TensorIRDiagnosticV1,
    TensorModuleV1,
    TensorTypeV1,
    TensorValueIdV1,
    dump_tensor_module_v1,
    validate_tensor_module_v1,
)

INT_MAX_V1 = (1 << 31) - 1
U64_MAX_V1 = (1 << 64) - 1
MAX_DIMENSION_SYMBOLS_V1 = 32
MAX_TENSOR_VALUES_V1 = 4096
BOUND_TENSOR_PROGRAM_SCHEMA_V1 = "relativity.bound-tensor-program/v1"
_BINDINGS_SCHEMA = "relativity.tensor-bindings/v1"
_ABI_SCHEMA = "relativity.tensor-abi/v1"

TensorBindingV1 = tuple[TensorDimensionSymbolIdV1, int]
TensorBindingsV1 = tuple[TensorBindingV1, ...]


@dataclass(frozen=True, slots=True)
class BoundTensorValueV1:
    value_id: TensorValueIdV1
    bound_type: TensorTypeV1
    abi: TensorABIV1
    upper_bound_abi: TensorABIV1


@dataclass(frozen=True, slots=True)
class BoundTensorBudgetFactsV1:
    value_count: int
    operation_count: int
    aggregate_bound_nbytes: int
    aggregate_upper_bound_nbytes: int


@dataclass(frozen=True, slots=True)
class BoundTensorProgramV1:
    schema: str
    module_sha256: str
    original_module_canonical_bytes: bytes
    bindings: TensorBindingsV1
    bindings_canonical_bytes: bytes
    bindings_sha256: str
    bound_module: TensorModuleV1
    values: tuple[BoundTensorValueV1, ...]
    budget_facts: BoundTensorBudgetFactsV1


class TensorShapeErrorV1(ValueError):
    """Fail-closed bounded-shape diagnostic."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _diagnostic(code: str, message: str) -> TensorIRDiagnosticV1:
    return TensorIRDiagnosticV1(code, message)


def _fail(code: str, message: str) -> None:
    raise TensorShapeErrorV1(code, message)


def _validate_bindings(module: TensorModuleV1, bindings: object) -> TensorBindingsV1:
    if type(bindings) is not tuple or len(bindings) != len(module.dimension_symbols):
        _fail("TIR005", "bindings must be an exact complete tuple in symbol declaration order")
    checked: list[TensorBindingV1] = []
    for index, (symbol, item) in enumerate(zip(module.dimension_symbols, bindings)):
        if type(item) is not tuple or len(item) != 2:
            _fail("TIR005", "each binding must be an exact (symbol ID, int) tuple")
        identity, value = item
        if type(identity) is not TensorDimensionSymbolIdV1 or identity != symbol.id:
            _fail("TIR005", "binding IDs must exactly match symbol declaration order")
        if type(value) is not int:
            _fail("TIR005", "binding values must be exact non-bool ints")
        if value < symbol.lower_bound or value > symbol.upper_bound:
            _fail("TIR005", f"binding at declaration {index} is outside its closed bounds")
        checked.append((identity, value))
    return tuple(checked)


def dump_tensor_bindings_v1(bindings: object) -> bytes:
    """Canonicalize an already exact binding tuple without accepting mappings/coercion."""
    if type(bindings) is not tuple:
        _fail("TIR005", "bindings must be an exact tuple")
    rows = []
    seen: set[str] = set()
    for item in bindings:
        if type(item) is not tuple or len(item) != 2:
            _fail("TIR005", "each binding must be an exact pair")
        identity, value = item
        if type(identity) is not TensorDimensionSymbolIdV1 or type(value) is not int:
            _fail("TIR005", "binding pair fields must have exact types")
        if identity.value in seen:
            _fail("TIR005", "duplicate binding ID")
        seen.add(identity.value)
        rows.append({"symbol_id": identity.value, "value": value})
    plain = {"bindings": rows, "schema": _BINDINGS_SCHEMA}
    return json.dumps(plain, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def _shape_values(tensor_type: TensorTypeV1, values: dict[str, int]) -> tuple[int, ...]:
    return tuple(
        dimension.value if type(dimension) is StaticDimensionV1
        else values[dimension.symbol_id.value]
        for dimension in tensor_type.shape
    )


def _static_type(tensor_type: TensorTypeV1, values: dict[str, int]) -> TensorTypeV1:
    return TensorTypeV1(
        tensor_type.dtype,
        tuple(StaticDimensionV1(value) for value in _shape_values(tensor_type, values)),
    )


def _layout(shape: tuple[int, ...]) -> tuple[tuple[int, ...], int, int]:
    product = 1
    for extent in shape:
        if type(extent) is not int or extent < 0 or extent > INT_MAX_V1:
            _fail("TIR006", "bound extent is outside 0..INT_MAX")
        if extent and product > U64_MAX_V1 // extent:
            _fail("TIR006", "bound element product overflows u64")
        product *= extent
    if product > INT_MAX_V1:
        _fail("TIR006", "bound element count exceeds INT_MAX")
    if product > U64_MAX_V1 // 4:
        _fail("TIR006", "bound byte size overflows u64")
    trailing = 4
    reverse: list[int] = []
    for reverse_index, extent in enumerate(reversed(shape)):
        if trailing > U64_MAX_V1:
            _fail("TIR006", "bound dense stride overflows u64")
        reverse.append(trailing)
        if reverse_index + 1 < len(shape):
            if extent and trailing > U64_MAX_V1 // extent:
                _fail("TIR006", "bound dense stride overflows u64")
            trailing *= extent
    return tuple(reversed(reverse)), product, product * 4


def _abi(value_id: str, role: str, tensor_type: TensorTypeV1,
         data_le_hex: str | None, data_sha256: str | None) -> TensorABIV1:
    shape = tuple(item.value for item in tensor_type.shape)
    strides, count, nbytes = _layout(shape)
    row = TensorABIRowV1(
        value_id, role, "F32", "DENSE_ROW_MAJOR", shape, strides, count, nbytes,
        "little", data_le_hex, data_sha256,
    )
    return TensorABIV1(_ABI_SCHEMA, (row,), nbytes if role == "CONSTANT" else 0)


def _substitute_module(module: TensorModuleV1, values: dict[str, int]) -> TensorModuleV1:
    parameters = tuple(replace(item, type=_static_type(item.type, values))
                       for item in module.parameters)
    constants = tuple(replace(item, type=_static_type(item.type, values))
                      for item in module.constants)
    operations = []
    for item in module.operations:
        attributes = item.attributes
        if type(attributes) is BroadcastToAttributesV1:
            attributes = BroadcastToAttributesV1(tuple(
                StaticDimensionV1(
                    dimension.value if type(dimension) is StaticDimensionV1
                    else values[dimension.symbol_id.value]
                ) for dimension in attributes.shape
            ))
        operations.append(replace(
            item, attributes=attributes, result_type=_static_type(item.result_type, values)))
    return replace(module, parameters=parameters, constants=constants,
                   operations=tuple(operations))


def _declarations(module: TensorModuleV1):
    for item in module.parameters:
        yield item.id, "PARAMETER", item.type, None, None
    for item in module.constants:
        yield item.id, "CONSTANT", item.type, item.data_le_hex, item.data_sha256
    for item in module.operations:
        yield item.id, "RESULT", item.result_type, None, None


def bind_tensor_module_v1(module: object, bindings: object) -> BoundTensorProgramV1:
    """Validate and freeze a complete exact binding; do not infer operation shapes."""
    diagnostics = validate_tensor_module_v1(module)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    if type(module) is not TensorModuleV1:
        _fail("TIR005", "module must be exact TensorModuleV1")
    checked = _validate_bindings(module, bindings)
    bound_values = {identity.value: value for identity, value in checked}
    upper_values = {item.id.value: item.upper_bound for item in module.dimension_symbols}
    bound_module = _substitute_module(module, bound_values)

    upper_types: dict[str, TensorTypeV1] = {}
    for identity, _role, tensor_type, _hex, _hash in _declarations(module):
        upper_types[identity.value] = _static_type(tensor_type, upper_values)

    records = []
    aggregate_bound = 0
    aggregate_upper = 0
    for identity, role, tensor_type, data_hex, data_hash in _declarations(bound_module):
        exact_abi = _abi(identity.value, role, tensor_type, data_hex, data_hash)
        upper_abi = _abi(identity.value, role, upper_types[identity.value], data_hex, data_hash)
        aggregate_bound += exact_abi.rows[0].nbytes
        aggregate_upper += upper_abi.rows[0].nbytes
        if aggregate_bound > U64_MAX_V1 or aggregate_upper > U64_MAX_V1:
            _fail("TIR014", "aggregate live-byte facts overflow u64")
        records.append(BoundTensorValueV1(identity, tensor_type, exact_abi, upper_abi))

    original_bytes = dump_tensor_module_v1(module)
    binding_bytes = dump_tensor_bindings_v1(checked)
    facts = BoundTensorBudgetFactsV1(
        len(records), len(module.operations), aggregate_bound, aggregate_upper)
    return BoundTensorProgramV1(
        BOUND_TENSOR_PROGRAM_SCHEMA_V1,
        hashlib.sha256(original_bytes).hexdigest(), original_bytes, checked,
        binding_bytes, hashlib.sha256(binding_bytes).hexdigest(), bound_module,
        tuple(records), facts,
    )


def _plain(value: object) -> object:
    value_type = type(value)
    if value_type is bytes:
        return value.decode("ascii")
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        result = {"kind": value_type.__name__}
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if value_type is tuple:
        return [_plain(item) for item in value]
    if value_type in (str, int, bool) or value is None:
        return value
    raise TypeError(f"noncanonical bound-program value: {value_type.__name__}")


def _exact_static_type(tensor_type: object) -> bool:
    return (
        type(tensor_type) is TensorTypeV1
        and type(tensor_type.dtype) is DTypeV1
        and type(tensor_type.shape) is tuple
        and all(type(item) is StaticDimensionV1 and type(item.value) is int
                for item in tensor_type.shape)
    )


def _exact_abi(abi: object) -> bool:
    if (type(abi) is not TensorABIV1 or type(abi.schema) is not str
            or type(abi.rows) is not tuple or len(abi.rows) != 1
            or type(abi.constant_nbytes) is not int):
        return False
    row = abi.rows[0]
    if type(row) is not TensorABIRowV1:
        return False
    return (
        all(type(getattr(row, name)) is str for name in (
            "value_id", "role", "dtype", "layout", "byte_order"))
        and type(row.shape) is tuple
        and all(type(item) is int for item in row.shape)
        and type(row.strides_bytes) is tuple
        and all(type(item) is int for item in row.strides_bytes)
        and type(row.element_count) is int
        and type(row.nbytes) is int
        and (row.data_le_hex is None or type(row.data_le_hex) is str)
        and (row.data_sha256 is None or type(row.data_sha256) is str)
    )


def _exact_candidate_tree(program: object) -> bool:
    if type(program) is not BoundTensorProgramV1:
        return False
    if (type(program.schema) is not str or type(program.module_sha256) is not str
            or type(program.original_module_canonical_bytes) is not bytes
            or type(program.bindings) is not tuple
            or type(program.bindings_canonical_bytes) is not bytes
            or type(program.bindings_sha256) is not str
            or type(program.bound_module) is not TensorModuleV1
            or validate_tensor_module_v1(program.bound_module)
            or type(program.values) is not tuple
            or any(type(item) is not BoundTensorValueV1 for item in program.values)
            or type(program.budget_facts) is not BoundTensorBudgetFactsV1):
        return False
    for item in program.bindings:
        if (type(item) is not tuple or len(item) != 2
                or type(item[0]) is not TensorDimensionSymbolIdV1
                or type(item[1]) is not int):
            return False
    for item in program.values:
        if (type(item.value_id) is not TensorValueIdV1
                or not _exact_static_type(item.bound_type)
                or not _exact_abi(item.abi)
                or not _exact_abi(item.upper_bound_abi)):
            return False
    return all(type(getattr(program.budget_facts, field.name)) is int
               for field in dataclasses.fields(BoundTensorBudgetFactsV1))


def _independent_layout(shape: tuple[int, ...]) -> tuple[tuple[int, ...], int, int] | None:
    product = 1
    for extent in shape:
        if type(extent) is not int or not 0 <= extent <= INT_MAX_V1:
            return None
        if extent and product > U64_MAX_V1 // extent:
            return None
        product *= extent
    if product > INT_MAX_V1 or product > U64_MAX_V1 // 4:
        return None
    strides = []
    for axis in range(len(shape)):
        stride = 4
        for extent in shape[axis + 1:]:
            if extent and stride > U64_MAX_V1 // extent:
                return None
            stride *= extent
        strides.append(stride)
    return tuple(strides), product, product * 4


def _independent_static_type(tensor_type: TensorTypeV1,
                             values: dict[str, int]) -> TensorTypeV1:
    dimensions = []
    for dimension in tensor_type.shape:
        extent = (dimension.value if type(dimension) is StaticDimensionV1
                  else values[dimension.symbol_id.value])
        dimensions.append(StaticDimensionV1(extent))
    return TensorTypeV1(tensor_type.dtype, tuple(dimensions))


def _independent_expected(module: TensorModuleV1,
                          checked: TensorBindingsV1) -> BoundTensorProgramV1 | None:
    values = {identity.value: value for identity, value in checked}
    upper = {item.id.value: item.upper_bound for item in module.dimension_symbols}
    parameters = tuple(replace(item, type=_independent_static_type(item.type, values))
                       for item in module.parameters)
    constants = tuple(replace(item, type=_independent_static_type(item.type, values))
                      for item in module.constants)
    operations = []
    for item in module.operations:
        attributes = item.attributes
        if type(attributes) is BroadcastToAttributesV1:
            attributes = BroadcastToAttributesV1(tuple(StaticDimensionV1(
                dimension.value if type(dimension) is StaticDimensionV1
                else values[dimension.symbol_id.value]) for dimension in attributes.shape))
        operations.append(replace(item, attributes=attributes,
                                  result_type=_independent_static_type(item.result_type, values)))
    bound_module = replace(module, parameters=parameters, constants=constants,
                           operations=tuple(operations))

    records = []
    total = 0
    upper_total = 0
    for original, bound in zip(_declarations(module), _declarations(bound_module)):
        identity, role, bound_type, data_hex, data_hash = bound
        upper_type = _independent_static_type(original[2], upper)
        exact_layout = _independent_layout(tuple(x.value for x in bound_type.shape))
        upper_layout = _independent_layout(tuple(x.value for x in upper_type.shape))
        if exact_layout is None or upper_layout is None:
            return None
        strides, count, nbytes = exact_layout
        upper_strides, upper_count, upper_nbytes = upper_layout
        row = TensorABIRowV1(identity.value, role, "F32", "DENSE_ROW_MAJOR",
                            tuple(x.value for x in bound_type.shape), strides, count,
                            nbytes, "little", data_hex, data_hash)
        upper_row = TensorABIRowV1(identity.value, role, "F32", "DENSE_ROW_MAJOR",
                                  tuple(x.value for x in upper_type.shape), upper_strides,
                                  upper_count, upper_nbytes, "little", data_hex, data_hash)
        records.append(BoundTensorValueV1(
            identity, bound_type,
            TensorABIV1(_ABI_SCHEMA, (row,), nbytes if role == "CONSTANT" else 0),
            TensorABIV1(_ABI_SCHEMA, (upper_row,), upper_nbytes if role == "CONSTANT" else 0)))
        total += nbytes
        upper_total += upper_nbytes
        if total > U64_MAX_V1 or upper_total > U64_MAX_V1:
            return None
    original_bytes = dump_tensor_module_v1(module)
    binding_bytes = json.dumps(
        {"bindings": [{"symbol_id": identity.value, "value": value}
                      for identity, value in checked], "schema": _BINDINGS_SCHEMA},
        ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("ascii") + b"\n"
    return BoundTensorProgramV1(
        BOUND_TENSOR_PROGRAM_SCHEMA_V1, hashlib.sha256(original_bytes).hexdigest(),
        original_bytes, checked, binding_bytes, hashlib.sha256(binding_bytes).hexdigest(),
        bound_module, tuple(records),
        BoundTensorBudgetFactsV1(len(records), len(module.operations), total, upper_total))


def validate_bound_tensor_program_v1(
    module: object, bindings: object, program: object,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Independently reconstruct and compare every closed bound-program fact."""
    try:
        diagnostics = validate_tensor_module_v1(module)
        if diagnostics:
            return diagnostics
        if type(module) is not TensorModuleV1 or not _exact_candidate_tree(program):
            return (_diagnostic("TIR005", "bound program has nonexact or mutable records"),)
        try:
            checked = _validate_bindings(module, bindings)
        except TensorShapeErrorV1 as exc:
            return (_diagnostic(exc.code, exc.message),)
        expected = _independent_expected(module, checked)
        if expected is None or program != expected:
            return (_diagnostic("TIR005", "bound program contains stale binding, type, ABI, order, or hash facts"),)
        return ()
    except Exception as exc:
        return (_diagnostic("TIR005", f"bound program validation failed closed: {type(exc).__name__}"),)


def dump_bound_tensor_program_v1(program: object) -> bytes:
    """Return deterministic compact ASCII JSON with one trailing LF."""
    if not _exact_candidate_tree(program):
        _fail("TIR005", "bound program must be an exact immutable record tree")
    text = json.dumps(_plain(program), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    return text.encode("ascii") + b"\n"


__all__ = (
    "BOUND_TENSOR_PROGRAM_SCHEMA_V1",
    "MAX_DIMENSION_SYMBOLS_V1",
    "MAX_TENSOR_VALUES_V1",
    "BoundTensorBudgetFactsV1",
    "BoundTensorProgramV1",
    "BoundTensorValueV1",
    "TensorShapeErrorV1",
    "bind_tensor_module_v1",
    "dump_bound_tensor_program_v1",
    "dump_tensor_bindings_v1",
    "validate_bound_tensor_program_v1",
)
