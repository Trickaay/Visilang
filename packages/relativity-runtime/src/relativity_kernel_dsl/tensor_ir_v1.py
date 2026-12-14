"""Private immutable TensorIR-v1 records and canonical serialization.

Slice 1 owns the dialect's exact record tree, local identities, structural
single-result SSA closure, origins/provenance, and canonical bytes. Slice 2 adds
static rank/F32/size closure and semantic constant payload validation. Operation
shape inference/binding, lowering, and execution remain deliberately deferred.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from enum import Enum

_SCHEMA = "relativity.tensor-ir/v1"
_MAX_STABLE_TEXT = 256
_INT_MAX = (1 << 31) - 1
_U64_MAX = (1 << 64) - 1
_CONSTANT_BYTE_BUDGET = 64 * 1024 * 1024
_MAX_DIMENSION_SYMBOLS = 32
_MAX_TENSOR_VALUES = 4096


class DTypeV1(str, Enum):
    F32 = "F32"


class TensorOpcodeV1(str, Enum):
    NEG = "NEG"
    ADD = "ADD"
    SUB = "SUB"
    MUL = "MUL"
    DIV = "DIV"
    EXP = "EXP"
    TANH = "TANH"
    SQRT = "SQRT"
    GELU_TANH = "GELU_TANH"
    BROADCAST_TO = "BROADCAST_TO"
    MATMUL = "MATMUL"
    REDUCE_SUM = "REDUCE_SUM"
    REDUCE_MEAN = "REDUCE_MEAN"
    REDUCE_MAX = "REDUCE_MAX"
    SOFTMAX_LAST = "SOFTMAX_LAST"
    LAYER_NORM = "LAYER_NORM"


class TensorOriginKindV1(str, Enum):
    SOURCE = "SOURCE"


@dataclass(frozen=True, slots=True)
class TensorValueIdV1:
    value: str


@dataclass(frozen=True, slots=True)
class TensorDimensionSymbolIdV1:
    value: str


@dataclass(frozen=True, slots=True)
class TensorOriginV1:
    kind: TensorOriginKindV1
    source_id: str
    line: int
    column: int


@dataclass(frozen=True, slots=True)
class TensorDimensionSymbolV1:
    id: TensorDimensionSymbolIdV1
    lower_bound: int
    upper_bound: int


@dataclass(frozen=True, slots=True)
class StaticDimensionV1:
    value: int


@dataclass(frozen=True, slots=True)
class SymbolicDimensionV1:
    symbol_id: TensorDimensionSymbolIdV1


@dataclass(frozen=True, slots=True)
class TensorTypeV1:
    dtype: DTypeV1
    shape: tuple[StaticDimensionV1 | SymbolicDimensionV1, ...]


@dataclass(frozen=True, slots=True)
class TensorParameterV1:
    id: TensorValueIdV1
    type: TensorTypeV1
    origin: TensorOriginV1
    provenance: tuple[TensorOriginV1, ...]


@dataclass(frozen=True, slots=True)
class TensorConstantV1:
    id: TensorValueIdV1
    type: TensorTypeV1
    data_le_hex: str
    data_sha256: str
    origin: TensorOriginV1
    provenance: tuple[TensorOriginV1, ...]


@dataclass(frozen=True, slots=True)
class NoAttributesV1:
    pass


@dataclass(frozen=True, slots=True)
class BroadcastToAttributesV1:
    shape: tuple[StaticDimensionV1 | SymbolicDimensionV1, ...]


@dataclass(frozen=True, slots=True)
class MatmulAttributesV1:
    transpose_lhs: bool
    transpose_rhs: bool


@dataclass(frozen=True, slots=True)
class ReductionAttributesV1:
    axes: tuple[int, ...]
    keepdims: bool


@dataclass(frozen=True, slots=True)
class SoftmaxLastAttributesV1:
    pass


@dataclass(frozen=True, slots=True)
class LayerNormAttributesV1:
    normalized_rank: int
    epsilon_le_hex: str


TensorAttributesV1 = (
    NoAttributesV1
    | BroadcastToAttributesV1
    | MatmulAttributesV1
    | ReductionAttributesV1
    | SoftmaxLastAttributesV1
    | LayerNormAttributesV1
)


@dataclass(frozen=True, slots=True)
class TensorOperationV1:
    id: TensorValueIdV1
    opcode: TensorOpcodeV1
    operands: tuple[TensorValueIdV1, ...]
    attributes: TensorAttributesV1
    result_type: TensorTypeV1
    origin: TensorOriginV1


@dataclass(frozen=True, slots=True)
class TensorResultV1:
    value_id: TensorValueIdV1


@dataclass(frozen=True, slots=True)
class TensorModuleV1:
    schema: str
    source_id: str
    dimension_symbols: tuple[TensorDimensionSymbolV1, ...]
    parameters: tuple[TensorParameterV1, ...]
    constants: tuple[TensorConstantV1, ...]
    operations: tuple[TensorOperationV1, ...]
    results: tuple[TensorResultV1, ...]
    origin: TensorOriginV1


@dataclass(frozen=True, slots=True)
class TensorIRDiagnosticV1:
    code: str
    message: str


class TensorIRDumpErrorV1(ValueError):
    """Raised when canonical bytes are requested for invalid TensorIR."""


_ATTRIBUTE_RECORDS = (
    NoAttributesV1,
    BroadcastToAttributesV1,
    MatmulAttributesV1,
    ReductionAttributesV1,
    SoftmaxLastAttributesV1,
    LayerNormAttributesV1,
)
_RECORDS = (
    TensorModuleV1,
    TensorValueIdV1,
    TensorDimensionSymbolIdV1,
    TensorOriginV1,
    TensorDimensionSymbolV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorTypeV1,
    TensorParameterV1,
    TensorConstantV1,
    TensorOperationV1,
    TensorResultV1,
) + _ATTRIBUTE_RECORDS
_ENUMS = (DTypeV1, TensorOpcodeV1, TensorOriginKindV1)
_DIMENSIONS = (StaticDimensionV1, SymbolicDimensionV1)


def _diagnostic(code: str, message: str) -> TensorIRDiagnosticV1:
    return TensorIRDiagnosticV1(code, message)


def _stable_ascii(value: object) -> bool:
    return (
        type(value) is str
        and 1 <= len(value) <= _MAX_STABLE_TEXT
        and "\x00" not in value
        and value.isascii()
    )


def _check_exact_tree(root: object) -> tuple[TensorIRDiagnosticV1, ...]:
    """Reject non-exact, mutable, cyclic, aliased, or hostile record trees."""
    if type(root) is not TensorModuleV1:
        return (_diagnostic("TIR001", "root must be exact TensorModuleV1"),)

    active: set[int] = set()
    owned_records: set[int] = set()

    def walk(value: object, path: str) -> TensorIRDiagnosticV1 | None:
        value_type = type(value)
        if value_type in (str, int, bool):
            return None
        if value_type in _ENUMS:
            return None
        if value_type is tuple:
            for index, child in enumerate(value):
                failure = walk(child, f"{path}[{index}]")
                if failure is not None:
                    return failure
            return None
        if value_type not in _RECORDS:
            return _diagnostic(
                "TIR001", f"unsupported or mutable object at {path}: {value_type.__name__}")
        identity = id(value)
        if identity in active:
            return _diagnostic("TIR001", f"cyclic record at {path}")
        if identity in owned_records:
            return _diagnostic("TIR001", f"aliased record at {path}")
        params = getattr(value_type, "__dataclass_params__", None)
        if params is None or not params.frozen or not hasattr(value_type, "__slots__"):
            return _diagnostic("TIR001", f"mutable record at {path}")
        active.add(identity)
        owned_records.add(identity)
        for field in dataclasses.fields(value):
            failure = walk(getattr(value, field.name), f"{path}.{field.name}")
            if failure is not None:
                return failure
        active.remove(identity)
        return None

    try:
        failure = walk(root, "$")
    except Exception as exc:
        return (_diagnostic(
            "TIR001", f"record validation failed closed: {type(exc).__name__}"),)
    return () if failure is None else (failure,)


def _check_field_shapes(module: TensorModuleV1) -> tuple[TensorIRDiagnosticV1, ...]:
    """Check declared Python field domains without applying tensor semantics."""
    if type(module.schema) is not str or module.schema != _SCHEMA:
        return (_diagnostic("TIR001", "unsupported TensorIR schema"),)
    if type(module.source_id) is not str or not _stable_ascii(module.source_id):
        return (_diagnostic("TIR001", "source_id must be bounded nonempty NUL-free ASCII"),)
    collections = (
        (module.dimension_symbols, TensorDimensionSymbolV1, "dimension_symbols"),
        (module.parameters, TensorParameterV1, "parameters"),
        (module.constants, TensorConstantV1, "constants"),
        (module.operations, TensorOperationV1, "operations"),
        (module.results, TensorResultV1, "results"),
    )
    for collection, expected, name in collections:
        if type(collection) is not tuple or any(type(item) is not expected for item in collection):
            return (_diagnostic("TIR001", f"{name} must contain exact {expected.__name__} records"),)

    for symbol in module.dimension_symbols:
        if (type(symbol.id) is not TensorDimensionSymbolIdV1
                or type(symbol.lower_bound) is not int
                or type(symbol.upper_bound) is not int):
            return (_diagnostic("TIR001", "dimension symbol fields have nonexact types"),)

    def check_type(tensor_type: object) -> bool:
        return (
            type(tensor_type) is TensorTypeV1
            and type(tensor_type.dtype) is DTypeV1
            and type(tensor_type.shape) is tuple
            and all(type(item) in _DIMENSIONS for item in tensor_type.shape)
            and all(
                (type(item.value) is int if type(item) is StaticDimensionV1
                 else type(item.symbol_id) is TensorDimensionSymbolIdV1)
                for item in tensor_type.shape
            )
        )

    for declaration in module.parameters:
        if (type(declaration.id) is not TensorValueIdV1
                or not check_type(declaration.type)
                or type(declaration.origin) is not TensorOriginV1
                or type(declaration.provenance) is not tuple
                or any(type(item) is not TensorOriginV1 for item in declaration.provenance)):
            return (_diagnostic("TIR001", "parameter fields have nonexact types"),)
    for declaration in module.constants:
        if (type(declaration.id) is not TensorValueIdV1
                or not check_type(declaration.type)
                or type(declaration.data_le_hex) is not str
                or type(declaration.data_sha256) is not str
                or type(declaration.origin) is not TensorOriginV1
                or type(declaration.provenance) is not tuple
                or any(type(item) is not TensorOriginV1 for item in declaration.provenance)):
            return (_diagnostic("TIR001", "constant fields have nonexact types"),)
    for operation in module.operations:
        if (type(operation.id) is not TensorValueIdV1
                or type(operation.opcode) is not TensorOpcodeV1
                or type(operation.operands) is not tuple
                or any(type(item) is not TensorValueIdV1 for item in operation.operands)
                or type(operation.attributes) not in _ATTRIBUTE_RECORDS
                or not check_type(operation.result_type)
                or type(operation.origin) is not TensorOriginV1):
            return (_diagnostic("TIR001", "operation fields have nonexact types"),)
        attributes = operation.attributes
        if type(attributes) is BroadcastToAttributesV1:
            if (type(attributes.shape) is not tuple
                    or any(type(item) not in _DIMENSIONS for item in attributes.shape)):
                return (_diagnostic("TIR001", "broadcast attributes have nonexact types"),)
        elif type(attributes) is MatmulAttributesV1:
            if type(attributes.transpose_lhs) is not bool or type(attributes.transpose_rhs) is not bool:
                return (_diagnostic("TIR001", "matmul flags must be exact bools"),)
        elif type(attributes) is ReductionAttributesV1:
            if (type(attributes.axes) is not tuple
                    or any(type(axis) is not int for axis in attributes.axes)
                    or type(attributes.keepdims) is not bool):
                return (_diagnostic("TIR001", "reduction attributes have nonexact types"),)
        elif type(attributes) is LayerNormAttributesV1:
            if type(attributes.normalized_rank) is not int or type(attributes.epsilon_le_hex) is not str:
                return (_diagnostic("TIR001", "layer norm attributes have nonexact types"),)
        if operation.opcode is TensorOpcodeV1.NEG and type(attributes) is not NoAttributesV1:
            return (_diagnostic("TIR001", "NEG requires exact NoAttributesV1 in Slice 1"),)
    if any(type(item.value_id) is not TensorValueIdV1 for item in module.results):
        return (_diagnostic("TIR001", "result fields have nonexact types"),)
    if type(module.origin) is not TensorOriginV1:
        return (_diagnostic("TIR001", "module origin must be exact TensorOriginV1"),)
    return ()


def _all_origins(module: TensorModuleV1) -> tuple[TensorOriginV1, ...]:
    origins: list[TensorOriginV1] = [module.origin]
    for declaration in module.parameters:
        origins.append(declaration.origin)
        origins.extend(declaration.provenance)
    for declaration in module.constants:
        origins.append(declaration.origin)
        origins.extend(declaration.provenance)
    origins.extend(operation.origin for operation in module.operations)
    return tuple(origins)


def _check_origins(module: TensorModuleV1) -> tuple[TensorIRDiagnosticV1, ...]:
    for item in _all_origins(module):
        if (type(item.kind) is not TensorOriginKindV1
                or item.kind is not TensorOriginKindV1.SOURCE
                or type(item.source_id) is not str
                or item.source_id != module.source_id
                or not _stable_ascii(item.source_id)
                or type(item.line) is not int
                or item.line < 1
                or type(item.column) is not int
                or item.column < 1):
            return (_diagnostic(
                "TIR003", "origins and provenance must be exact positive module-local SOURCE locations"),)
    return ()


def _check_identities_and_ssa(module: TensorModuleV1) -> tuple[TensorIRDiagnosticV1, ...]:
    if len(module.dimension_symbols) > _MAX_DIMENSION_SYMBOLS:
        return (_diagnostic("TIR005", "TensorIR-v1 permits at most 32 dimension symbols"),)
    if len(module.parameters) + len(module.constants) + len(module.operations) > _MAX_TENSOR_VALUES:
        return (_diagnostic("TIR014", "TensorIR-v1 permits at most 4096 SSA values"),)
    symbol_names: set[str] = set()
    for symbol in module.dimension_symbols:
        name = symbol.id.value
        if not _stable_ascii(name) or name in symbol_names:
            return (_diagnostic("TIR002", "dimension symbol IDs must be unique bounded ASCII"),)
        symbol_names.add(name)

    symbolic_dimensions: list[SymbolicDimensionV1] = []
    for declaration in module.parameters + module.constants:
        symbolic_dimensions.extend(
            item for item in declaration.type.shape
            if type(item) is SymbolicDimensionV1
        )
    for operation in module.operations:
        symbolic_dimensions.extend(
            item for item in operation.result_type.shape
            if type(item) is SymbolicDimensionV1
        )
        if type(operation.attributes) is BroadcastToAttributesV1:
            symbolic_dimensions.extend(
                item for item in operation.attributes.shape
                if type(item) is SymbolicDimensionV1
            )
    if any(item.symbol_id.value not in symbol_names for item in symbolic_dimensions):
        return (_diagnostic(
            "TIR002", "symbolic dimensions must reference declared dimension symbol IDs"),)

    declared: set[str] = set()
    for declaration in module.parameters + module.constants:
        name = declaration.id.value
        if not _stable_ascii(name) or name in declared:
            return (_diagnostic("TIR002", "parameter and constant value IDs must be fresh bounded ASCII"),)
        declared.add(name)

    for operation in module.operations:
        name = operation.id.value
        if not _stable_ascii(name) or name in declared:
            return (_diagnostic("TIR002", "operation result ID must be a fresh bounded ASCII value"),)
        for operand in operation.operands:
            operand_name = operand.value
            if not _stable_ascii(operand_name) or operand_name not in declared:
                return (_diagnostic(
                    "TIR002", "operands must reference only prior declared values"),)
        declared.add(name)

    if not module.results:
        return (_diagnostic("TIR002", "results must be nonempty"),)
    result_names: set[str] = set()
    for result in module.results:
        name = result.value_id.value
        if not _stable_ascii(name) or name not in declared or name in result_names:
            return (_diagnostic(
                "TIR002", "results must be ordered duplicate-free references to known values"),)
        result_names.add(name)
    return ()


def _check_symbol_bounds_and_upper_sizes(
    module: TensorModuleV1,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Close bounded symbols and prove every stored tensor shape at its upper bound."""
    upper_bounds: dict[str, int] = {}
    for symbol in module.dimension_symbols:
        lower = symbol.lower_bound
        upper = symbol.upper_bound
        if lower < 0 or lower > upper or upper > _INT_MAX:
            return (_diagnostic(
                "TIR005", "dimension symbol bounds must satisfy 0 <= lower <= upper <= INT_MAX"),)
        upper_bounds[symbol.id.value] = upper

    tensor_types = list(item.type for item in module.parameters + module.constants)
    tensor_types.extend(item.result_type for item in module.operations)
    tensor_types.extend(
        TensorTypeV1(DTypeV1.F32, item.attributes.shape)
        for item in module.operations
        if type(item.attributes) is BroadcastToAttributesV1
    )
    for tensor_type in tensor_types:
        if tensor_type.dtype is not DTypeV1.F32 or len(tensor_type.shape) > 4:
            return (_diagnostic("TIR004", "TensorIR-v1 requires rank 0 through 4 F32 tensors"),)
        shape = tuple(
            dimension.value if type(dimension) is StaticDimensionV1
            else upper_bounds[dimension.symbol_id.value]
            for dimension in tensor_type.shape
        )
        product = 1
        for extent in shape:
            if extent < 0 or extent > _INT_MAX:
                return (_diagnostic("TIR006", "tensor dimensions must be in 0..INT_MAX"),)
            if extent and product > _U64_MAX // extent:
                return (_diagnostic("TIR006", "tensor upper-bound element product overflows u64"),)
            product *= extent
        if product > _INT_MAX:
            return (_diagnostic("TIR006", "tensor upper-bound element count exceeds INT_MAX"),)
        if product > _U64_MAX // 4:
            return (_diagnostic("TIR006", "tensor upper-bound byte size overflows u64"),)
        stride = 4
        for extent in reversed(shape[1:]):
            if extent and stride > _U64_MAX // extent:
                return (_diagnostic("TIR006", "dense row-major upper-bound stride overflows u64"),)
            stride *= extent
    return ()


def _checked_static_type_size(
    tensor_type: TensorTypeV1,
) -> tuple[int, int] | TensorIRDiagnosticV1 | None:
    """Return (elements, bytes), None for symbolic, or a closed diagnostic."""
    if tensor_type.dtype is not DTypeV1.F32 or len(tensor_type.shape) > 4:
        return _diagnostic("TIR004", "TensorIR-v1 requires rank 0 through 4 F32 tensors")
    if any(type(item) is SymbolicDimensionV1 for item in tensor_type.shape):
        return None
    product = 1
    for item in tensor_type.shape:
        assert type(item) is StaticDimensionV1
        value = item.value
        if value < 0 or value > _INT_MAX:
            return _diagnostic("TIR006", "static dimensions must be in 0..INT_MAX")
        if value and product > _U64_MAX // value:
            return _diagnostic("TIR006", "static tensor element product overflows u64")
        product *= value
    if product > _INT_MAX:
        return _diagnostic("TIR006", "static tensor element count exceeds INT_MAX")
    if product > _U64_MAX // 4:
        return _diagnostic("TIR006", "static tensor byte size overflows u64")
    shape = tuple(item.value for item in tensor_type.shape)
    for axis in range(len(shape)):
        stride = 4
        for extent in shape[axis + 1:]:
            if extent and stride > _U64_MAX // extent:
                return _diagnostic("TIR006", "dense row-major stride overflows u64")
            stride *= extent
    return product, product * 4


def _check_static_types_and_constants(
    module: TensorModuleV1,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Validate Slice-2 static F32 sizes and exact finite constant payloads."""
    typed = tuple(item.type for item in module.parameters + module.constants) + tuple(
        item.result_type for item in module.operations
    )
    sizes: dict[int, tuple[int, int] | None] = {}
    for tensor_type in typed:
        result = _checked_static_type_size(tensor_type)
        if type(result) is TensorIRDiagnosticV1:
            return (result,)
        sizes[id(tensor_type)] = result

    total = 0
    for declaration in module.constants:
        size = sizes[id(declaration.type)]
        if size is None:
            return (_diagnostic("TIR004", "symbolic constant payload resolution is deferred"),)
        total += size[1]
        if total > _CONSTANT_BYTE_BUDGET:
            return (_diagnostic("TIR014", "constant total exceeds the 64 MiB byte budget"),)

    for declaration in module.constants:
        size = sizes[id(declaration.type)]
        assert size is not None
        _elements, nbytes = size
        data_hex = declaration.data_le_hex
        digest = declaration.data_sha256
        if (len(data_hex) != nbytes * 2 or len(data_hex) % 2
                or any(character not in "0123456789abcdef" for character in data_hex)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            return (_diagnostic("TIR007", "constant payload or SHA-256 is noncanonical"),)
        data = bytes.fromhex(data_hex)
        if hashlib.sha256(data).hexdigest() != digest:
            return (_diagnostic("TIR007", "constant payload SHA-256 mismatch"),)
        for offset in range(0, nbytes, 4):
            value = struct.unpack_from("<f", data, offset)[0]
            if not math.isfinite(value):
                return (_diagnostic("TIR007", "constant payload contains nonfinite binary32"),)
    return ()


def validate_tensor_module_v1(module: object) -> tuple[TensorIRDiagnosticV1, ...]:
    """Validate structure, SSA closure, and Slice-2 static F32 constants."""
    try:
        diagnostics = _check_exact_tree(module)
        if diagnostics:
            return diagnostics
        assert type(module) is TensorModuleV1
        diagnostics = _check_field_shapes(module)
        if diagnostics:
            return diagnostics
        diagnostics = _check_origins(module)
        if diagnostics:
            return diagnostics
        diagnostics = _check_identities_and_ssa(module)
        if diagnostics:
            return diagnostics
        diagnostics = _check_symbol_bounds_and_upper_sizes(module)
        if diagnostics:
            return diagnostics
        return _check_static_types_and_constants(module)
    except Exception as exc:
        return (_diagnostic(
            "TIR001", f"TensorIR validation failed closed: {type(exc).__name__}"),)


def _plain(value: object) -> object:
    value_type = type(value)
    if value_type in _ENUMS:
        return value.value
    if value_type in _RECORDS:
        result: dict[str, object] = {}
        type_key = "record_kind" if any(
            field.name == "kind" for field in dataclasses.fields(value_type)
        ) else "kind"
        result[type_key] = value_type.__name__
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if value_type is tuple:
        return [_plain(item) for item in value]
    if value_type in (str, int, bool):
        return value
    raise TypeError(f"noncanonical TensorIR value: {value_type.__name__}")


def dump_tensor_module_v1(module: object) -> bytes:
    """Return compact sorted-key ASCII JSON with exactly one trailing LF."""
    diagnostics = validate_tensor_module_v1(module)
    if diagnostics:
        first = diagnostics[0]
        raise TensorIRDumpErrorV1(f"{first.code}: {first.message}")
    text = json.dumps(
        _plain(module), ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    )
    return text.encode("ascii") + b"\n"


def tensor_module_sha256_v1(module: object) -> str:
    """Return SHA-256 of the validated canonical TensorIR module bytes."""
    return hashlib.sha256(dump_tensor_module_v1(module)).hexdigest()


__all__ = (
    "BroadcastToAttributesV1",
    "DTypeV1",
    "LayerNormAttributesV1",
    "MatmulAttributesV1",
    "NoAttributesV1",
    "ReductionAttributesV1",
    "SoftmaxLastAttributesV1",
    "StaticDimensionV1",
    "SymbolicDimensionV1",
    "TensorConstantV1",
    "TensorDimensionSymbolIdV1",
    "TensorDimensionSymbolV1",
    "TensorIRDiagnosticV1",
    "TensorIRDumpErrorV1",
    "TensorModuleV1",
    "TensorOpcodeV1",
    "TensorOperationV1",
    "TensorOriginKindV1",
    "TensorOriginV1",
    "TensorParameterV1",
    "TensorResultV1",
    "TensorTypeV1",
    "TensorValueIdV1",
    "dump_tensor_module_v1",
    "tensor_module_sha256_v1",
    "validate_tensor_module_v1",
)
