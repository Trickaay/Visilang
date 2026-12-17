"""TensorIR-v1 Slices 4-7 operation semantics and bounded F32 execution.

This module deliberately owns operation inference independently from Slice 3's
stored-shape binder. Validation reconstructs every operation result from prior
SSA value types; focused executors cover Slice 4 elementwise and Slice 5 MATMUL.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

from .tensor_ir_v1 import (
    BroadcastToAttributesV1,
    DTypeV1,
    LayerNormAttributesV1,
    MatmulAttributesV1,
    NoAttributesV1,
    ReductionAttributesV1,
    SoftmaxLastAttributesV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorIRDiagnosticV1,
    TensorModuleV1,
    TensorOpcodeV1,
    TensorOperationV1,
    TensorTypeV1,
    TensorValueIdV1,
    validate_tensor_module_v1,
)
from .tensor_shapes_v1 import (
    BOUND_TENSOR_PROGRAM_SCHEMA_V1,
    BoundTensorProgramV1,
)

_SLICE4_UNARY = (TensorOpcodeV1.NEG,)
_SLICE4_BINARY = (
    TensorOpcodeV1.ADD,
    TensorOpcodeV1.SUB,
    TensorOpcodeV1.MUL,
    TensorOpcodeV1.DIV,
)
_SLICE4_OPS = _SLICE4_UNARY + _SLICE4_BINARY + (TensorOpcodeV1.BROADCAST_TO,)
_SLICE5_OPS = _SLICE4_OPS + (TensorOpcodeV1.MATMUL,)
_SLICE6_REDUCTIONS = (
    TensorOpcodeV1.REDUCE_SUM,
    TensorOpcodeV1.REDUCE_MEAN,
    TensorOpcodeV1.REDUCE_MAX,
)
_SLICE6_OPS = _SLICE5_OPS + _SLICE6_REDUCTIONS
_SLICE7_UNARY = (
    TensorOpcodeV1.EXP, TensorOpcodeV1.TANH, TensorOpcodeV1.SQRT,
    TensorOpcodeV1.GELU_TANH,
)
_SLICE7_NORMALIZATION = (TensorOpcodeV1.SOFTMAX_LAST, TensorOpcodeV1.LAYER_NORM)
_SLICE7_OPS = _SLICE6_OPS + _SLICE7_UNARY + _SLICE7_NORMALIZATION


@dataclass(frozen=True, slots=True)
class TensorInputV1:
    value_id: TensorValueIdV1
    tensor_type: TensorTypeV1
    data_le_bytes: bytes
    data_sha256: str


@dataclass(frozen=True, slots=True)
class TensorOutputV1:
    value_id: TensorValueIdV1
    tensor_type: TensorTypeV1
    data_le_bytes: bytes
    data_sha256: str


@dataclass(frozen=True, slots=True)
class MatmulOperationFactsV1:
    value_id: TensorValueIdV1
    batch_count: int
    i_count: int
    j_count: int
    k_count: int
    transpose_lhs: bool
    transpose_rhs: bool
    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    lhs_sha256: str
    rhs_sha256: str
    output_sha256: str


@dataclass(frozen=True, slots=True)
class MatmulExecutionV1:
    outputs: tuple[TensorOutputV1, ...]
    operation_facts: tuple[MatmulOperationFactsV1, ...]


@dataclass(frozen=True, slots=True)
class ReductionOperationFactsV1:
    opcode: TensorOpcodeV1
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    axes: tuple[int, ...]
    keepdims: bool
    output_elements: int
    reduced_elements: int
    visited_elements: int
    input_sha256: str
    output_sha256: str
    empty_policy: str


@dataclass(frozen=True, slots=True)
class ReductionExecutionV1:
    outputs: tuple[TensorOutputV1, ...]
    operation_facts: tuple[ReductionOperationFactsV1, ...]


@dataclass(frozen=True, slots=True)
class NormalizationCheckpointV1:
    name: str
    element_count: int
    data_sha256: str
    all_finite: bool


@dataclass(frozen=True, slots=True)
class NormalizationOperationFactsV1:
    value_id: TensorValueIdV1
    opcode: TensorOpcodeV1
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    attributes: NoAttributesV1 | SoftmaxLastAttributesV1 | LayerNormAttributesV1
    input_sha256: tuple[str, ...]
    output_sha256: str
    row_count: int
    normalized_count: int
    operations: tuple[str, ...]
    all_finite: bool
    row_sums_le_hex: tuple[str, ...]
    max_row_sum_error_le_hex: str
    checkpoints: tuple[NormalizationCheckpointV1, ...]


@dataclass(frozen=True, slots=True)
class NormalizationExecutionV1:
    outputs: tuple[TensorOutputV1, ...]
    operation_facts: tuple[NormalizationOperationFactsV1, ...]


class TensorOpsErrorV1(ValueError):
    """Fail-closed TensorIR-v1 operation or execution diagnostic."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _diagnostic(code: str, message: str) -> TensorIRDiagnosticV1:
    return TensorIRDiagnosticV1(code, message)


def _fail(code: str, message: str) -> None:
    raise TensorOpsErrorV1(code, message)


def _is_f32_type(tensor_type: object) -> bool:
    return type(tensor_type) is TensorTypeV1 and tensor_type.dtype is DTypeV1.F32


def _broadcast_result(
    source: TensorTypeV1, attributes: BroadcastToAttributesV1,
) -> TensorTypeV1:
    target = TensorTypeV1(DTypeV1.F32, attributes.shape)
    if len(target.shape) < len(source.shape) or len(target.shape) > 4:
        _fail("TIR009", "BROADCAST_TO destination rank must contain source rank and be at most four")
    offset = len(target.shape) - len(source.shape)
    for axis, source_dimension in enumerate(source.shape):
        target_dimension = target.shape[offset + axis]
        if source_dimension == target_dimension:
            continue
        if type(source_dimension) is StaticDimensionV1 and source_dimension.value == 1:
            continue
        _fail("TIR009", "BROADCAST_TO requires identical right-aligned dimensions or static source one")
    return target


def _matmul_result(
    lhs: TensorTypeV1, rhs: TensorTypeV1, attributes: MatmulAttributesV1,
) -> TensorTypeV1:
    if (type(attributes.transpose_lhs) is not bool
            or type(attributes.transpose_rhs) is not bool):
        _fail("TIR008", "MATMUL transpose flags must be exact bools")
    if not 2 <= len(lhs.shape) <= 4 or not 2 <= len(rhs.shape) <= 4:
        _fail("TIR009", "MATMUL operands must both have rank two through four")
    if len(lhs.shape) != len(rhs.shape) or lhs.shape[:-2] != rhs.shape[:-2]:
        _fail("TIR009", "MATMUL batch prefixes must be exactly identical")
    lhs_m = lhs.shape[-1] if attributes.transpose_lhs else lhs.shape[-2]
    lhs_k = lhs.shape[-2] if attributes.transpose_lhs else lhs.shape[-1]
    rhs_k = rhs.shape[-1] if attributes.transpose_rhs else rhs.shape[-2]
    rhs_n = rhs.shape[-2] if attributes.transpose_rhs else rhs.shape[-1]
    if lhs_k != rhs_k:
        _fail("TIR009", "MATMUL contracting dimensions must be exactly identical")
    return TensorTypeV1(DTypeV1.F32, lhs.shape[:-2] + (lhs_m, rhs_n))


def _reduction_result(
    source: TensorTypeV1, attributes: ReductionAttributesV1,
) -> TensorTypeV1:
    axes = attributes.axes
    if type(attributes.keepdims) is not bool or type(axes) is not tuple:
        _fail("TIR008", "reduction axes and keepdims must have exact types")
    if not axes or any(type(axis) is not int for axis in axes):
        _fail("TIR008", "reduction axes must be a nonempty exact-int tuple")
    rank = len(source.shape)
    if (any(axis < 0 or axis >= rank for axis in axes)
            or any(left >= right for left, right in zip(axes, axes[1:]))):
        _fail("TIR009", "reduction axes must be normalized, in range, strictly increasing, and duplicate-free")
    shape = tuple(
        StaticDimensionV1(1) if axis in axes else dimension
        for axis, dimension in enumerate(source.shape)
        if attributes.keepdims or axis not in axes
    )
    return TensorTypeV1(DTypeV1.F32, shape)


def _layer_norm_attributes(attributes: object) -> bool:
    if (type(attributes) is not LayerNormAttributesV1
            or type(attributes.normalized_rank) is not int
            or attributes.normalized_rank not in (1, 2)
            or type(attributes.epsilon_le_hex) is not str):
        return False
    text = attributes.epsilon_le_hex
    if len(text) != 8 or any(character not in "0123456789abcdef" for character in text):
        return False
    try:
        epsilon = struct.unpack("<f", bytes.fromhex(text))[0]
    except (ValueError, struct.error):
        return False
    return math.isfinite(epsilon) and epsilon > 0.0


def _layer_norm_result(
    operand_types: tuple[TensorTypeV1, ...], attributes: LayerNormAttributesV1,
) -> TensorTypeV1:
    source, gamma, beta = operand_types
    rank = attributes.normalized_rank
    if len(source.shape) < rank:
        _fail("TIR009", "LAYER_NORM source rank must contain normalized_rank")
    trailing = source.shape[-rank:]
    if gamma.shape != trailing or beta.shape != trailing:
        _fail("TIR009", "LAYER_NORM gamma and beta must exactly equal the trailing normalized shape")
    return source


def infer_tensor_operation_type_v1(
    opcode: object, operand_types: object, attributes: object,
) -> TensorTypeV1:
    """Infer one Slice 4-7 result type from exact operand types and attributes."""
    if type(opcode) is not TensorOpcodeV1 or opcode not in _SLICE7_OPS:
        _fail("TIR008", "opcode is outside the Slice 7 operation profile")
    if type(operand_types) is not tuple or any(not _is_f32_type(item) for item in operand_types):
        _fail("TIR008", "operand types must be an exact tuple of F32 TensorTypeV1 records")
    if opcode in _SLICE7_UNARY:
        if len(operand_types) != 1 or type(attributes) is not NoAttributesV1:
            _fail("TIR008", "transcendental unary operations require one operand and exact NoAttributesV1")
        return operand_types[0]
    if opcode is TensorOpcodeV1.SOFTMAX_LAST:
        if len(operand_types) != 1 or type(attributes) is not SoftmaxLastAttributesV1:
            _fail("TIR008", "SOFTMAX_LAST requires one operand and exact SoftmaxLastAttributesV1")
        if len(operand_types[0].shape) < 1:
            _fail("TIR009", "SOFTMAX_LAST requires rank at least one")
        return operand_types[0]
    if opcode is TensorOpcodeV1.LAYER_NORM:
        if len(operand_types) != 3 or not _layer_norm_attributes(attributes):
            _fail("TIR008", "LAYER_NORM requires three operands and exact canonical positive attributes")
        return _layer_norm_result(operand_types, attributes)
    if opcode in _SLICE6_REDUCTIONS:
        if len(operand_types) != 1 or type(attributes) is not ReductionAttributesV1:
            _fail("TIR008", "reductions require one operand and exact ReductionAttributesV1")
        return _reduction_result(operand_types[0], attributes)
    if opcode is TensorOpcodeV1.MATMUL:
        if len(operand_types) != 2 or type(attributes) is not MatmulAttributesV1:
            _fail("TIR008", "MATMUL requires two operands and exact MatmulAttributesV1")
        return _matmul_result(operand_types[0], operand_types[1], attributes)
    if opcode in _SLICE4_UNARY:
        if len(operand_types) != 1 or type(attributes) is not NoAttributesV1:
            _fail("TIR008", "NEG requires one operand and exact NoAttributesV1")
        return operand_types[0]
    if opcode in _SLICE4_BINARY:
        if len(operand_types) != 2 or type(attributes) is not NoAttributesV1:
            _fail("TIR008", "binary elementwise operations require two operands and exact NoAttributesV1")
        if operand_types[0] != operand_types[1]:
            _fail("TIR009", "binary elementwise operand types must be exactly identical")
        return operand_types[0]
    if len(operand_types) != 1 or type(attributes) is not BroadcastToAttributesV1:
        _fail("TIR008", "BROADCAST_TO requires one operand and exact BroadcastToAttributesV1")
    return _broadcast_result(operand_types[0], attributes)


def _independent_expected_type(opcode, operand_types, attributes):
    """Independent direct reconstruction; never calls the public inference candidate."""
    if type(opcode) is not TensorOpcodeV1 or opcode not in _SLICE7_OPS:
        return "TIR008", None
    if any(not _is_f32_type(item) for item in operand_types):
        return "TIR008", None
    if opcode in _SLICE7_UNARY:
        if len(operand_types) != 1 or type(attributes) is not NoAttributesV1:
            return "TIR008", None
        return None, operand_types[0]
    if opcode is TensorOpcodeV1.SOFTMAX_LAST:
        if len(operand_types) != 1 or type(attributes) is not SoftmaxLastAttributesV1:
            return "TIR008", None
        if len(operand_types[0].shape) < 1:
            return "TIR009", None
        return None, operand_types[0]
    if opcode is TensorOpcodeV1.LAYER_NORM:
        if len(operand_types) != 3 or not _layer_norm_attributes(attributes):
            return "TIR008", None
        source, gamma, beta = operand_types
        rank = attributes.normalized_rank
        if len(source.shape) < rank or gamma.shape != source.shape[-rank:] or beta.shape != source.shape[-rank:]:
            return "TIR009", None
        return None, source
    if opcode in _SLICE6_REDUCTIONS:
        if len(operand_types) != 1 or type(attributes) is not ReductionAttributesV1:
            return "TIR008", None
        axes = attributes.axes
        if (type(attributes.keepdims) is not bool or type(axes) is not tuple
                or not axes or any(type(axis) is not int for axis in axes)):
            return "TIR008", None
        rank = len(operand_types[0].shape)
        if (any(axis < 0 or axis >= rank for axis in axes)
                or any(left >= right for left, right in zip(axes, axes[1:]))):
            return "TIR009", None
        shape = tuple(
            StaticDimensionV1(1) if axis in axes else dimension
            for axis, dimension in enumerate(operand_types[0].shape)
            if attributes.keepdims or axis not in axes
        )
        return None, TensorTypeV1(DTypeV1.F32, shape)
    if opcode is TensorOpcodeV1.MATMUL:
        if (len(operand_types) != 2 or type(attributes) is not MatmulAttributesV1
                or type(attributes.transpose_lhs) is not bool
                or type(attributes.transpose_rhs) is not bool):
            return "TIR008", None
        lhs, rhs = operand_types
        if (not 2 <= len(lhs.shape) <= 4 or not 2 <= len(rhs.shape) <= 4
                or len(lhs.shape) != len(rhs.shape)
                or lhs.shape[:-2] != rhs.shape[:-2]):
            return "TIR009", None
        lhs_m = lhs.shape[-1] if attributes.transpose_lhs else lhs.shape[-2]
        lhs_k = lhs.shape[-2] if attributes.transpose_lhs else lhs.shape[-1]
        rhs_k = rhs.shape[-1] if attributes.transpose_rhs else rhs.shape[-2]
        rhs_n = rhs.shape[-2] if attributes.transpose_rhs else rhs.shape[-1]
        if lhs_k != rhs_k:
            return "TIR009", None
        return None, TensorTypeV1(DTypeV1.F32, lhs.shape[:-2] + (lhs_m, rhs_n))
    if opcode is TensorOpcodeV1.NEG:
        if len(operand_types) != 1 or type(attributes) is not NoAttributesV1:
            return "TIR008", None
        return None, operand_types[0]
    if opcode in _SLICE4_BINARY:
        if len(operand_types) != 2 or type(attributes) is not NoAttributesV1:
            return "TIR008", None
        if operand_types[0] != operand_types[1]:
            return "TIR009", None
        return None, operand_types[0]
    if len(operand_types) != 1 or type(attributes) is not BroadcastToAttributesV1:
        return "TIR008", None
    source = operand_types[0]
    target = TensorTypeV1(DTypeV1.F32, attributes.shape)
    if len(target.shape) < len(source.shape) or len(target.shape) > 4:
        return "TIR009", None
    offset = len(target.shape) - len(source.shape)
    for axis in range(len(source.shape)):
        left = source.shape[axis]
        right = target.shape[offset + axis]
        if left == right:
            continue
        if type(left) is StaticDimensionV1 and left.value == 1:
            continue
        return "TIR009", None
    return None, target


def _validate_operations(module: TensorModuleV1, bound: bool) -> tuple[TensorIRDiagnosticV1, ...]:
    value_types: dict[str, TensorTypeV1] = {}
    for item in module.parameters + module.constants:
        value_types[item.id.value] = item.type
    for operation in module.operations:
        operands = tuple(value_types[item.value] for item in operation.operands)
        code, expected = _independent_expected_type(
            operation.opcode, operands, operation.attributes)
        if code is not None:
            return (_diagnostic(code, "invalid Slice 4/5 opcode arity, attributes, or operand shapes"),)
        if operation.result_type != expected:
            return (_diagnostic(
                "TIR005" if bound else "TIR009",
                "stored operation result type is stale relative to independently inferred type",
            ),)
        value_types[operation.id.value] = expected
    return ()


def validate_tensor_ops_v1(module: object) -> tuple[TensorIRDiagnosticV1, ...]:
    """Validate unbound Slice 4/5 semantics without speculative symbol equality."""
    if type(module) is TensorModuleV1 and type(module.operations) is tuple:
        for operation in module.operations:
            if (type(operation) is TensorOperationV1
                    and operation.opcode is TensorOpcodeV1.LAYER_NORM
                    and not _layer_norm_attributes(operation.attributes)):
                return (_diagnostic("TIR008", "LAYER_NORM attributes must be exact and canonical"),)
            if (type(operation) is TensorOperationV1
                    and operation.opcode in _SLICE6_REDUCTIONS
                    and (type(operation.attributes) is not ReductionAttributesV1
                         or type(operation.attributes.axes) is not tuple
                         or not operation.attributes.axes
                         or any(type(axis) is not int for axis in operation.attributes.axes)
                         or type(operation.attributes.keepdims) is not bool)):
                return (_diagnostic("TIR008", "reduction attributes must have exact nonempty axes and bool keepdims"),)
            if (type(operation) is TensorOperationV1
                    and operation.opcode is TensorOpcodeV1.MATMUL
                    and type(operation.attributes) is MatmulAttributesV1
                    and (type(operation.attributes.transpose_lhs) is not bool
                         or type(operation.attributes.transpose_rhs) is not bool)):
                return (_diagnostic("TIR008", "MATMUL transpose flags must be exact bools"),)
    diagnostics = validate_tensor_module_v1(module)
    if diagnostics:
        return diagnostics
    assert type(module) is TensorModuleV1
    return _validate_operations(module, False)


def _static_f32_type(tensor_type: object) -> bool:
    return (
        _is_f32_type(tensor_type)
        and all(type(item) is StaticDimensionV1 and type(item.value) is int
                for item in tensor_type.shape)
    )


def validate_bound_tensor_ops_v1(program: object) -> tuple[TensorIRDiagnosticV1, ...]:
    """Independently re-run Slice 4/5 analysis over exact substituted bound shapes."""
    if (type(program) is not BoundTensorProgramV1
            or type(program.schema) is not str
            or program.schema != BOUND_TENSOR_PROGRAM_SCHEMA_V1
            or type(program.bound_module) is not TensorModuleV1):
        return (_diagnostic("TIR005", "bound program must be an exact Slice 3 record"),)
    diagnostics = validate_tensor_module_v1(program.bound_module)
    if diagnostics:
        return (_diagnostic("TIR005", "bound module failed structural validation"),)
    declarations = program.bound_module.parameters + program.bound_module.constants
    if any(not _static_f32_type(item.type) for item in declarations):
        return (_diagnostic("TIR005", "bound parameter and constant types must be exact static F32"),)
    if any(not _static_f32_type(item.result_type) for item in program.bound_module.operations):
        return (_diagnostic("TIR005", "bound operation result types must be exact static F32"),)
    diagnostics = _validate_operations(program.bound_module, True)
    return diagnostics


def _shape(tensor_type: TensorTypeV1) -> tuple[int, ...]:
    return tuple(item.value for item in tensor_type.shape)


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for extent in shape:
        count *= extent
    return count


def _decode_f32(data: bytes) -> tuple[float, ...]:
    return tuple(item[0] for item in struct.iter_unpack("<f", data))


def _encode_f32(values) -> bytes:
    result = bytearray()
    try:
        for value in values:
            rounded = struct.unpack("<f", struct.pack("<f", value))[0]
            if not math.isfinite(rounded):
                _fail("TIR013", "successful TensorIR-v1 outputs must contain only finite F32")
            result.extend(struct.pack("<f", rounded))
    except (OverflowError, struct.error):
        _fail("TIR013", "elementwise primitive overflowed finite binary32")
    return bytes(result)


def _validate_program_facts(program: BoundTensorProgramV1) -> None:
    if (type(program.original_module_canonical_bytes) is not bytes
            or hashlib.sha256(program.original_module_canonical_bytes).hexdigest() != program.module_sha256
            or type(program.bindings_canonical_bytes) is not bytes
            or hashlib.sha256(program.bindings_canonical_bytes).hexdigest() != program.bindings_sha256):
        _fail("TIR005", "bound program canonical bytes or hashes are stale")
    declarations = (
        program.bound_module.parameters + program.bound_module.constants
        + program.bound_module.operations
    )
    if type(program.values) is not tuple or len(program.values) != len(declarations):
        _fail("TIR005", "bound value facts are incomplete or reordered")
    total = 0
    upper_total = 0
    for declaration, value in zip(declarations, program.values):
        identity = declaration.id
        tensor_type = declaration.result_type if hasattr(declaration, "result_type") else declaration.type
        if (value.value_id != identity or value.bound_type != tensor_type
                or value.abi.rows[0].shape != _shape(tensor_type)
                or value.abi.rows[0].nbytes != _element_count(_shape(tensor_type)) * 4):
            _fail("TIR005", "bound value type or ABI fact is stale")
        total += value.abi.rows[0].nbytes
        upper_total += value.upper_bound_abi.rows[0].nbytes
    facts = program.budget_facts
    if (type(facts.value_count) is not int or type(facts.operation_count) is not int
            or type(facts.aggregate_bound_nbytes) is not int
            or type(facts.aggregate_upper_bound_nbytes) is not int
            or facts.value_count != len(declarations)
            or facts.operation_count != len(program.bound_module.operations)
            or facts.aggregate_bound_nbytes != total
            or facts.aggregate_upper_bound_nbytes != upper_total):
        _fail("TIR005", "bound program budget facts are stale")


def _validate_inputs(
    program: BoundTensorProgramV1, inputs: object, code: str = "TIR013",
) -> dict[str, bytes]:
    parameters = program.bound_module.parameters
    if type(inputs) is not tuple or len(inputs) != len(parameters):
        _fail(code, "inputs must be an exact complete declaration-ordered tuple")
    result: dict[str, bytes] = {}
    owned_records: set[int] = set()
    owned_payloads: set[int] = set()
    for declaration, supplied in zip(parameters, inputs):
        if (type(supplied) is not TensorInputV1
                or type(supplied.value_id) is not TensorValueIdV1
                or supplied.value_id != declaration.id
                or supplied.tensor_type != declaration.type
                or type(supplied.data_le_bytes) is not bytes
                or type(supplied.data_sha256) is not str):
            _fail(code, "input identity, type, bytes, or order is nonexact")
        data = supplied.data_le_bytes
        if code == "TIR012" and (
            id(supplied) in owned_records
            or (data and id(data) in owned_payloads)
        ):
            _fail(code, "MATMUL input records and nonempty payloads must not alias")
        owned_records.add(id(supplied))
        owned_payloads.add(id(data))
        expected = _element_count(_shape(declaration.type)) * 4
        if (len(data) != expected
                or len(supplied.data_sha256) != 64
                or any(c not in "0123456789abcdef" for c in supplied.data_sha256)
                or hashlib.sha256(data).hexdigest() != supplied.data_sha256):
            _fail(code, "input byte length or SHA-256 is noncanonical")
        if any(not math.isfinite(value) for value in _decode_f32(data)):
            _fail(code, "inputs must contain only finite binary32 values")
        result[declaration.id.value] = bytes(bytearray(data))
    return result


def _broadcast_values(values: tuple[float, ...], source: tuple[int, ...], target: tuple[int, ...]):
    target_count = _element_count(target)
    if target_count == 0:
        return ()
    source_strides = []
    for axis in range(len(source)):
        stride = 1
        for extent in source[axis + 1:]:
            stride *= extent
        source_strides.append(stride)
    target_strides = []
    for axis in range(len(target)):
        stride = 1
        for extent in target[axis + 1:]:
            stride *= extent
        target_strides.append(stride)
    offset = len(target) - len(source)
    result = []
    for flat in range(target_count):
        source_flat = 0
        for source_axis, extent in enumerate(source):
            target_axis = offset + source_axis
            coordinate = (flat // target_strides[target_axis]) % target[target_axis]
            source_flat += (0 if extent == 1 else coordinate) * source_strides[source_axis]
        result.append(values[source_flat])
    return tuple(result)


MAX_MATMUL_OUTPUT_ELEMENTS_V1 = 1_000_000
MAX_MATMUL_MULTIPLY_ADDS_V1 = 100_000_000


def _round_f32(value: float) -> float:
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        _fail("TIR012", "MATMUL primitive overflowed finite binary32")
    if not math.isfinite(rounded):
        _fail("TIR012", "MATMUL result must contain only finite binary32 values")
    return rounded


def _matmul_values(
    lhs: tuple[float, ...], lhs_shape: tuple[int, ...],
    rhs: tuple[float, ...], rhs_shape: tuple[int, ...],
    transpose_lhs: bool, transpose_rhs: bool,
) -> tuple[float, ...]:
    """Dense row-major MATMUL with logical transpose and strict F32 primitives."""
    lhs_rows, lhs_cols = lhs_shape[-2:]
    rhs_rows, rhs_cols = rhs_shape[-2:]
    m = lhs_cols if transpose_lhs else lhs_rows
    k_count = lhs_rows if transpose_lhs else lhs_cols
    n = rhs_rows if transpose_rhs else rhs_cols
    batch_count = _element_count(lhs_shape[:-2])
    lhs_matrix_elements = lhs_rows * lhs_cols
    rhs_matrix_elements = rhs_rows * rhs_cols
    output: list[float] = []
    for batch in range(batch_count):
        lhs_base = batch * lhs_matrix_elements
        rhs_base = batch * rhs_matrix_elements
        for i in range(m):
            for j in range(n):
                accumulator = _round_f32(0.0)
                for k in range(k_count):
                    lhs_row, lhs_col = ((k, i) if transpose_lhs else (i, k))
                    rhs_row, rhs_col = ((j, k) if transpose_rhs else (k, j))
                    left = lhs[lhs_base + lhs_row * lhs_cols + lhs_col]
                    right = rhs[rhs_base + rhs_row * rhs_cols + rhs_col]
                    product = _round_f32(left * right)
                    accumulator = _round_f32(accumulator + product)
                output.append(accumulator)
    return tuple(output)


def _matmul_dimensions(
    lhs_shape: tuple[int, ...], rhs_shape: tuple[int, ...],
    attributes: MatmulAttributesV1,
) -> tuple[int, int, int, int, tuple[int, ...]]:
    batch_count = _element_count(lhs_shape[:-2])
    m = lhs_shape[-1] if attributes.transpose_lhs else lhs_shape[-2]
    k_count = lhs_shape[-2] if attributes.transpose_lhs else lhs_shape[-1]
    n = rhs_shape[-2] if attributes.transpose_rhs else rhs_shape[-1]
    return batch_count, m, n, k_count, lhs_shape[:-2] + (m, n)


def _validate_matmul_budgets(
    program: BoundTensorProgramV1, max_output_elements: object,
    max_multiply_adds: object,
) -> None:
    if (type(max_output_elements) is not int or max_output_elements < 0
            or type(max_multiply_adds) is not int or max_multiply_adds < 0):
        _fail("TIR014", "MATMUL budgets must be exact nonnegative ints")
    types = {item.id.value: item.type for item in (
        program.bound_module.parameters + program.bound_module.constants)}
    total_elements = 0
    total_multiply_adds = 0
    for operation in program.bound_module.operations:
        if operation.opcode is not TensorOpcodeV1.MATMUL:
            _fail("TIR008", "focused MATMUL execution admits only MATMUL operations")
        lhs_shape = _shape(types[operation.operands[0].value])
        rhs_shape = _shape(types[operation.operands[1].value])
        batch_count, m, n, k_count, _ = _matmul_dimensions(
            lhs_shape, rhs_shape, operation.attributes)
        elements = batch_count * m * n
        multiply_adds = elements * k_count
        total_elements += elements
        total_multiply_adds += multiply_adds
        if (total_elements > max_output_elements
                or total_multiply_adds > max_multiply_adds):
            _fail("TIR014", "MATMUL execution budget exhausted before evaluation")
        types[operation.id.value] = operation.result_type


def execute_matmul_tensor_v1(
    bound_program: object, inputs: object, *,
    max_output_elements: object = MAX_MATMUL_OUTPUT_ELEMENTS_V1,
    max_multiply_adds: object = MAX_MATMUL_MULTIPLY_ADDS_V1,
) -> MatmulExecutionV1:
    """Execute focused Slice 5 MATMUL and return output-bound operation facts."""
    diagnostics = validate_bound_tensor_ops_v1(bound_program)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    assert type(bound_program) is BoundTensorProgramV1
    _validate_program_facts(bound_program)
    _validate_matmul_budgets(bound_program, max_output_elements, max_multiply_adds)
    storage = _validate_inputs(bound_program, inputs, "TIR012")
    types: dict[str, TensorTypeV1] = {
        item.id.value: item.type for item in bound_program.bound_module.parameters
    }
    for item in bound_program.bound_module.constants:
        data = bytes(bytearray.fromhex(item.data_le_hex))
        if any(not math.isfinite(value) for value in _decode_f32(data)):
            _fail("TIR012", "MATMUL constants must contain only finite binary32 values")
        storage[item.id.value] = data
        types[item.id.value] = item.type

    facts: list[MatmulOperationFactsV1] = []
    for operation in bound_program.bound_module.operations:
        lhs_id, rhs_id = operation.operands
        lhs_data, rhs_data = storage[lhs_id.value], storage[rhs_id.value]
        lhs_shape, rhs_shape = _shape(types[lhs_id.value]), _shape(types[rhs_id.value])
        attributes = operation.attributes
        values = _matmul_values(
            _decode_f32(lhs_data), lhs_shape, _decode_f32(rhs_data), rhs_shape,
            attributes.transpose_lhs, attributes.transpose_rhs)
        data = b"".join(struct.pack("<f", value) for value in values)
        output_hash = hashlib.sha256(data).hexdigest()
        batch_count, m, n, k_count, output_shape = _matmul_dimensions(
            lhs_shape, rhs_shape, attributes)
        storage[operation.id.value] = bytes(bytearray(data))
        types[operation.id.value] = operation.result_type
        facts.append(MatmulOperationFactsV1(
            operation.id, batch_count, m, n, k_count,
            attributes.transpose_lhs, attributes.transpose_rhs,
            lhs_shape, rhs_shape, output_shape,
            hashlib.sha256(lhs_data).hexdigest(), hashlib.sha256(rhs_data).hexdigest(),
            output_hash,
        ))

    outputs = []
    for result in bound_program.bound_module.results:
        data = bytes(bytearray(storage[result.value_id.value]))
        outputs.append(TensorOutputV1(
            result.value_id, types[result.value_id.value], data,
            hashlib.sha256(data).hexdigest(),
        ))
    return MatmulExecutionV1(tuple(outputs), tuple(facts))


MAX_REDUCTION_OUTPUT_ELEMENTS_V1 = 1_000_000
MAX_REDUCTION_STEPS_V1 = 100_000_000


def _reduction_empty_policy(opcode: TensorOpcodeV1) -> str:
    return "POSITIVE_ZERO" if opcode is TensorOpcodeV1.REDUCE_SUM else "REQUIRE_NONEMPTY"


def _round_f32_reduction(value: float) -> float:
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        _fail("TIR012", "reduction primitive overflowed finite binary32")
    if not math.isfinite(rounded):
        _fail("TIR012", "reduction result must contain only finite binary32 values")
    return rounded


def _unravel_reduction(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coordinate = [0] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        coordinate[axis] = flat % shape[axis]
        flat //= shape[axis]
    return tuple(coordinate)


def _ravel_reduction(coordinate: tuple[int, ...], shape: tuple[int, ...]) -> int:
    flat = 0
    for value, extent in zip(coordinate, shape):
        flat = flat * extent + value
    return flat


def _reduce_values(
    values: tuple[float, ...], input_shape: tuple[int, ...],
    output_shape: tuple[int, ...], axes: tuple[int, ...], keepdims: bool,
    opcode: TensorOpcodeV1,
) -> tuple[float, ...]:
    reduced_shape = tuple(input_shape[axis] for axis in axes)
    output_count = _element_count(output_shape)
    reduced_count = _element_count(reduced_shape)
    result: list[float] = []
    for output_flat in range(output_count):
        output_coordinate = _unravel_reduction(output_flat, output_shape)
        base = [0] * len(input_shape)
        cursor = 0
        for axis in range(len(input_shape)):
            if axis in axes:
                continue
            base[axis] = output_coordinate[axis] if keepdims else output_coordinate[cursor]
            cursor += 1
        accumulator = _round_f32_reduction(0.0)
        best: float | None = None
        for reduced_flat in range(reduced_count):
            reduced_coordinate = _unravel_reduction(reduced_flat, reduced_shape)
            coordinate = list(base)
            for axis, value in zip(axes, reduced_coordinate):
                coordinate[axis] = value
            item = values[_ravel_reduction(tuple(coordinate), input_shape)]
            if opcode is TensorOpcodeV1.REDUCE_MAX:
                if best is None or item > best:
                    best = item
            else:
                accumulator = _round_f32_reduction(accumulator + item)
        if opcode is TensorOpcodeV1.REDUCE_SUM:
            result.append(accumulator)
        elif opcode is TensorOpcodeV1.REDUCE_MEAN:
            result.append(_round_f32_reduction(
                accumulator / _round_f32_reduction(float(reduced_count))))
        else:
            assert best is not None
            result.append(best)
    return tuple(result)


def _validate_reduction_preflight(
    program: BoundTensorProgramV1, max_output_elements: object,
    max_reduction_steps: object,
) -> None:
    if (type(max_output_elements) is not int or max_output_elements < 0
            or type(max_reduction_steps) is not int or max_reduction_steps < 0):
        _fail("TIR014", "reduction budgets must be exact nonnegative ints")
    types = {item.id.value: item.type for item in (
        program.bound_module.parameters + program.bound_module.constants)}
    total_outputs = 0
    total_steps = 0
    for operation in program.bound_module.operations:
        if operation.opcode not in _SLICE6_REDUCTIONS:
            _fail("TIR008", "focused reduction execution admits only reduction operations")
        input_shape = _shape(types[operation.operands[0].value])
        output_shape = _shape(operation.result_type)
        output_count = _element_count(output_shape)
        reduced_count = _element_count(tuple(
            input_shape[axis] for axis in operation.attributes.axes))
        if (output_count and reduced_count == 0
                and _reduction_empty_policy(operation.opcode) == "REQUIRE_NONEMPTY"):
            _fail("TIR012", "MEAN and MAX require a nonempty reduced domain")
        total_outputs += output_count
        total_steps += output_count * reduced_count
        if total_outputs > max_output_elements or total_steps > max_reduction_steps:
            _fail("TIR014", "reduction execution budget exhausted before evaluation")
        types[operation.id.value] = operation.result_type


def execute_reduction_tensor_v1(
    bound_program: object, inputs: object, *,
    max_output_elements: object = MAX_REDUCTION_OUTPUT_ELEMENTS_V1,
    max_reduction_steps: object = MAX_REDUCTION_STEPS_V1,
) -> ReductionExecutionV1:
    """Execute Slice 6 reductions in exact dense row-major scalar order."""
    diagnostics = validate_bound_tensor_ops_v1(bound_program)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    assert type(bound_program) is BoundTensorProgramV1
    _validate_program_facts(bound_program)
    _validate_reduction_preflight(
        bound_program, max_output_elements, max_reduction_steps)
    storage = _validate_inputs(bound_program, inputs, "TIR012")
    types: dict[str, TensorTypeV1] = {
        item.id.value: item.type for item in bound_program.bound_module.parameters
    }
    for item in bound_program.bound_module.constants:
        data = bytes(bytearray.fromhex(item.data_le_hex))
        if any(not math.isfinite(value) for value in _decode_f32(data)):
            _fail("TIR012", "reduction constants must contain only finite binary32 values")
        storage[item.id.value] = data
        types[item.id.value] = item.type

    facts: list[ReductionOperationFactsV1] = []
    for operation in bound_program.bound_module.operations:
        operand_id = operation.operands[0]
        input_data = storage[operand_id.value]
        input_shape = _shape(types[operand_id.value])
        output_shape = _shape(operation.result_type)
        axes = operation.attributes.axes
        output_count = _element_count(output_shape)
        reduced_count = _element_count(tuple(input_shape[axis] for axis in axes))
        values = _reduce_values(
            _decode_f32(input_data), input_shape, output_shape, axes,
            operation.attributes.keepdims, operation.opcode)
        data = b"".join(struct.pack("<f", value) for value in values)
        output_hash = hashlib.sha256(data).hexdigest()
        storage[operation.id.value] = bytes(bytearray(data))
        types[operation.id.value] = operation.result_type
        facts.append(ReductionOperationFactsV1(
            operation.opcode, input_shape, output_shape, axes,
            operation.attributes.keepdims, output_count, reduced_count,
            output_count * reduced_count, hashlib.sha256(input_data).hexdigest(),
            output_hash, _reduction_empty_policy(operation.opcode),
        ))

    outputs = []
    for result in bound_program.bound_module.results:
        data = bytes(bytearray(storage[result.value_id.value]))
        outputs.append(TensorOutputV1(
            result.value_id, types[result.value_id.value], data,
            hashlib.sha256(data).hexdigest(),
        ))
    return ReductionExecutionV1(tuple(outputs), tuple(facts))


MAX_NORMALIZATION_OUTPUT_ELEMENTS_V1 = 1_000_000
MAX_NORMALIZATION_PRIMITIVE_STEPS_V1 = 100_000_000


def _round_f32_normalization(value: float) -> float:
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        _fail("TIR012", "normalization primitive overflowed finite binary32")
    if not math.isfinite(rounded):
        _fail("TIR012", "normalization result must contain only finite binary32 values")
    return rounded


def _normalization_bytes(values: tuple[float, ...]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def _checkpoint(name: str, values: tuple[float, ...]) -> NormalizationCheckpointV1:
    data = _normalization_bytes(values)
    return NormalizationCheckpointV1(
        name, len(values), hashlib.sha256(data).hexdigest(),
        all(math.isfinite(value) for value in values),
    )


def _unary_normalization_values(
    opcode: TensorOpcodeV1, values: tuple[float, ...],
) -> tuple[tuple[float, ...], tuple[NormalizationCheckpointV1, ...]]:
    output: list[float] = []
    intermediate: list[list[float]] = [[] for _ in range(8)]
    half = _round_f32_normalization(0.5)
    one = _round_f32_normalization(1.0)
    gelu_k = _round_f32_normalization(math.sqrt(2.0 / math.pi))
    gelu_c = _round_f32_normalization(0.044715)
    for value in values:
        if opcode is TensorOpcodeV1.SQRT and value < 0.0:
            _fail("TIR012", "SQRT requires every input value to be nonnegative")
        try:
            if opcode is TensorOpcodeV1.EXP:
                answer = _round_f32_normalization(math.exp(value))
            elif opcode is TensorOpcodeV1.TANH:
                answer = _round_f32_normalization(math.tanh(value))
            elif opcode is TensorOpcodeV1.SQRT:
                answer = _round_f32_normalization(math.sqrt(value))
            else:
                x2 = _round_f32_normalization(value * value)
                x3 = _round_f32_normalization(x2 * value)
                cubic = _round_f32_normalization(gelu_c * x3)
                inner = _round_f32_normalization(value + cubic)
                scaled = _round_f32_normalization(gelu_k * inner)
                activated = _round_f32_normalization(math.tanh(scaled))
                shifted = _round_f32_normalization(one + activated)
                half_x = _round_f32_normalization(half * value)
                answer = _round_f32_normalization(half_x * shifted)
                for target, item in zip(intermediate, (
                    x2, x3, cubic, inner, scaled, activated, shifted, half_x,
                )):
                    target.append(item)
        except OverflowError:
            _fail("TIR012", "normalization transcendental overflowed")
        output.append(answer)
    result = tuple(output)
    if opcode is TensorOpcodeV1.GELU_TANH:
        names = ("X2", "X3", "CUBIC", "INNER", "SCALED", "TANH", "SHIFTED", "HALF_X")
        checkpoints = tuple(_checkpoint(name, tuple(items)) for name, items in zip(names, intermediate))
    else:
        checkpoints = (_checkpoint("PRIMITIVE", result),)
    return result, checkpoints


def _softmax_values(
    values: tuple[float, ...], shape: tuple[int, ...],
) -> tuple[tuple[float, ...], tuple[NormalizationCheckpointV1, ...], tuple[str, ...], str]:
    width = shape[-1]
    rows = _element_count(shape[:-1])
    maxima: list[float] = []
    shifted_all: list[float] = []
    exponentials_all: list[float] = []
    sums: list[float] = []
    output: list[float] = []
    row_sums: list[str] = []
    max_error = _round_f32_normalization(0.0)
    for row in range(rows):
        items = values[row * width:(row + 1) * width]
        best = items[0]
        for item in items[1:]:
            if item > best:
                best = item
        maxima.append(best)
        shifted = tuple(_round_f32_normalization(item - best) for item in items)
        exponentials = tuple(_round_f32_normalization(math.exp(item)) for item in shifted)
        total = _round_f32_normalization(0.0)
        for item in exponentials:
            total = _round_f32_normalization(total + item)
        answers = tuple(_round_f32_normalization(item / total) for item in exponentials)
        observed = _round_f32_normalization(0.0)
        for item in answers:
            observed = _round_f32_normalization(observed + item)
        error = _round_f32_normalization(abs(_round_f32_normalization(
            observed - _round_f32_normalization(1.0))))
        if error > max_error:
            max_error = error
        shifted_all.extend(shifted)
        exponentials_all.extend(exponentials)
        sums.append(total)
        output.extend(answers)
        row_sums.append(struct.pack("<f", observed).hex())
    checkpoints = (
        _checkpoint("ROW_MAX", tuple(maxima)),
        _checkpoint("SHIFTED", tuple(shifted_all)),
        _checkpoint("EXP", tuple(exponentials_all)),
        _checkpoint("ROW_SUM", tuple(sums)),
    )
    return tuple(output), checkpoints, tuple(row_sums), struct.pack("<f", max_error).hex()


def _layer_norm_values(
    x_values: tuple[float, ...], gamma: tuple[float, ...], beta: tuple[float, ...],
    shape: tuple[int, ...], normalized_rank: int, epsilon: float,
) -> tuple[tuple[float, ...], tuple[NormalizationCheckpointV1, ...]]:
    normalized_count = _element_count(shape[-normalized_rank:])
    rows = _element_count(shape[:-normalized_rank])
    buckets: list[list[float]] = [[] for _ in range(8)]
    output: list[float] = []
    for row in range(rows):
        items = x_values[row * normalized_count:(row + 1) * normalized_count]
        total = _round_f32_normalization(0.0)
        for item in items:
            total = _round_f32_normalization(total + item)
        mean = _round_f32_normalization(
            total / _round_f32_normalization(float(normalized_count)))
        differences = tuple(_round_f32_normalization(item - mean) for item in items)
        squares = tuple(_round_f32_normalization(item * item) for item in differences)
        square_sum = _round_f32_normalization(0.0)
        for item in squares:
            square_sum = _round_f32_normalization(square_sum + item)
        variance = _round_f32_normalization(
            square_sum / _round_f32_normalization(float(normalized_count)))
        adjusted = _round_f32_normalization(variance + epsilon)
        root = _round_f32_normalization(math.sqrt(adjusted))
        normalized_row: list[float] = []
        scaled_row: list[float] = []
        for index, item in enumerate(differences):
            normalized = _round_f32_normalization(item / root)
            scaled = _round_f32_normalization(normalized * gamma[index])
            answer = _round_f32_normalization(scaled + beta[index])
            normalized_row.append(normalized)
            scaled_row.append(scaled)
            output.append(answer)
        for bucket, items_to_add in zip(buckets, (
            (mean,), differences, squares, (variance,), (adjusted,), (root,),
            tuple(normalized_row), tuple(scaled_row),
        )):
            bucket.extend(items_to_add)
    names = ("MEAN", "DIFFERENCES", "SQUARES", "VARIANCE", "VARIANCE_EPSILON",
             "SQRT", "NORMALIZED", "SCALED")
    return tuple(output), tuple(
        _checkpoint(name, tuple(items)) for name, items in zip(names, buckets))


def _validate_normalization_preflight(
    program: BoundTensorProgramV1, max_output_elements: object,
    max_primitive_steps: object,
) -> None:
    if (type(max_output_elements) is not int or max_output_elements < 0
            or type(max_primitive_steps) is not int or max_primitive_steps < 0):
        _fail("TIR014", "normalization budgets must be exact nonnegative ints")
    types = {item.id.value: item.type for item in (
        program.bound_module.parameters + program.bound_module.constants)}
    total_outputs = 0
    total_steps = 0
    for operation in program.bound_module.operations:
        if operation.opcode not in _SLICE7_UNARY + _SLICE7_NORMALIZATION:
            _fail("TIR008", "focused Slice 7 execution admits only transcendental and normalization operations")
        output_shape = _shape(operation.result_type)
        elements = _element_count(output_shape)
        if operation.opcode in _SLICE7_UNARY:
            normalized_count, rows = elements, 0
            cost = elements * (9 if operation.opcode is TensorOpcodeV1.GELU_TANH else 1)
        elif operation.opcode is TensorOpcodeV1.SOFTMAX_LAST:
            source_shape = _shape(types[operation.operands[0].value])
            normalized_count = source_shape[-1]
            if normalized_count == 0:
                _fail("TIR012", "SOFTMAX_LAST requires a nonempty final axis")
            rows = _element_count(source_shape[:-1])
            cost = rows * normalized_count * 5
        else:
            source_shape = _shape(types[operation.operands[0].value])
            rank = operation.attributes.normalized_rank
            normalized_count = _element_count(source_shape[-rank:])
            if normalized_count == 0:
                _fail("TIR012", "LAYER_NORM requires a nonempty normalized domain")
            rows = _element_count(source_shape[:-rank])
            cost = rows * (7 * normalized_count + 4)
        total_outputs += elements
        total_steps += cost
        if total_outputs > max_output_elements or total_steps > max_primitive_steps:
            _fail("TIR014", "normalization execution budget exhausted before evaluation")
        types[operation.id.value] = operation.result_type


def _normalization_attributes_copy(attributes):
    if type(attributes) is NoAttributesV1:
        return NoAttributesV1()
    if type(attributes) is SoftmaxLastAttributesV1:
        return SoftmaxLastAttributesV1()
    return LayerNormAttributesV1(attributes.normalized_rank, attributes.epsilon_le_hex)


def execute_normalization_tensor_v1(
    bound_program: object, inputs: object, *,
    max_output_elements: object = MAX_NORMALIZATION_OUTPUT_ELEMENTS_V1,
    max_primitive_steps: object = MAX_NORMALIZATION_PRIMITIVE_STEPS_V1,
) -> NormalizationExecutionV1:
    """Execute Slice 7 with frozen scalar F32 order and immutable checkpoints."""
    diagnostics = validate_bound_tensor_ops_v1(bound_program)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    assert type(bound_program) is BoundTensorProgramV1
    _validate_program_facts(bound_program)
    _validate_normalization_preflight(
        bound_program, max_output_elements, max_primitive_steps)
    storage = _validate_inputs(bound_program, inputs, "TIR012")
    types: dict[str, TensorTypeV1] = {
        item.id.value: item.type for item in bound_program.bound_module.parameters
    }
    for item in bound_program.bound_module.constants:
        data = bytes(bytearray.fromhex(item.data_le_hex))
        if any(not math.isfinite(value) for value in _decode_f32(data)):
            _fail("TIR012", "normalization constants must contain only finite binary32")
        storage[item.id.value] = data
        types[item.id.value] = item.type

    # Source SQRT negativity is rejected before any operation can publish a partial result.
    for operation in bound_program.bound_module.operations:
        if (operation.opcode is TensorOpcodeV1.SQRT
                and operation.operands[0].value in storage
                and any(value < 0.0 for value in _decode_f32(storage[operation.operands[0].value]))):
            _fail("TIR012", "SQRT requires every input value to be nonnegative")

    facts: list[NormalizationOperationFactsV1] = []
    for operation in bound_program.bound_module.operations:
        operand_data = tuple(storage[item.value] for item in operation.operands)
        operand_values = tuple(_decode_f32(item) for item in operand_data)
        input_shapes = tuple(_shape(types[item.value]) for item in operation.operands)
        row_sums: tuple[str, ...] = ()
        max_error = "00000000"
        if operation.opcode in _SLICE7_UNARY:
            values, checkpoints = _unary_normalization_values(operation.opcode, operand_values[0])
            rows, normalized_count = 0, len(values)
            operations = (("GELU_FROZEN_F32",) if operation.opcode is TensorOpcodeV1.GELU_TANH
                          else (f"{operation.opcode.value}_F32",))
        elif operation.opcode is TensorOpcodeV1.SOFTMAX_LAST:
            values, checkpoints, row_sums, max_error = _softmax_values(
                operand_values[0], input_shapes[0])
            normalized_count = input_shapes[0][-1]
            rows = _element_count(input_shapes[0][:-1])
            operations = ("ORDERED_MAX", "SUB_F32", "EXP_F32", "ORDERED_SUM_F32", "DIV_F32")
        else:
            attributes = operation.attributes
            epsilon = struct.unpack("<f", bytes.fromhex(attributes.epsilon_le_hex))[0]
            values, checkpoints = _layer_norm_values(
                operand_values[0], operand_values[1], operand_values[2], input_shapes[0],
                attributes.normalized_rank, epsilon)
            normalized_count = _element_count(input_shapes[0][-attributes.normalized_rank:])
            rows = _element_count(input_shapes[0][:-attributes.normalized_rank])
            operations = ("ORDERED_MEAN_F32", "SUB_F32", "SQUARE_F32", "ORDERED_VARIANCE_F32",
                          "EPSILON_ADD_F32", "SQRT_F32", "DIV_F32", "MUL_F32", "ADD_F32")
        data = _normalization_bytes(values)
        output_hash = hashlib.sha256(data).hexdigest()
        storage[operation.id.value] = bytes(bytearray(data))
        types[operation.id.value] = operation.result_type
        facts.append(NormalizationOperationFactsV1(
            operation.id, operation.opcode, input_shapes, _shape(operation.result_type),
            _normalization_attributes_copy(operation.attributes),
            tuple(hashlib.sha256(item).hexdigest() for item in operand_data), output_hash,
            rows, normalized_count, operations, True, row_sums, max_error, checkpoints,
        ))

    outputs = []
    for result in bound_program.bound_module.results:
        data = bytes(bytearray(storage[result.value_id.value]))
        outputs.append(TensorOutputV1(
            result.value_id, types[result.value_id.value], data,
            hashlib.sha256(data).hexdigest(),
        ))
    return NormalizationExecutionV1(tuple(outputs), tuple(facts))


def execute_elementwise_tensor_v1(
    bound_program: object, inputs: object,
) -> tuple[TensorOutputV1, ...]:
    """Execute only Slice 4 ops with row-major loops and per-primitive F32 rounding."""
    diagnostics = validate_bound_tensor_ops_v1(bound_program)
    if diagnostics:
        first = diagnostics[0]
        _fail(first.code, first.message)
    assert type(bound_program) is BoundTensorProgramV1
    _validate_program_facts(bound_program)
    storage = _validate_inputs(bound_program, inputs)
    types: dict[str, TensorTypeV1] = {
        item.id.value: item.type for item in bound_program.bound_module.parameters
    }
    for item in bound_program.bound_module.constants:
        data = bytes(bytearray.fromhex(item.data_le_hex))
        storage[item.id.value] = data
        types[item.id.value] = item.type

    for operation in bound_program.bound_module.operations:
        operand_data = tuple(storage[item.value] for item in operation.operands)
        operand_values = tuple(_decode_f32(item) for item in operand_data)
        if operation.opcode is TensorOpcodeV1.BROADCAST_TO:
            source_type = types[operation.operands[0].value]
            values = _broadcast_values(
                operand_values[0], _shape(source_type), _shape(operation.result_type))
        elif operation.opcode is TensorOpcodeV1.NEG:
            values = tuple(-value for value in operand_values[0])
        else:
            left, right = operand_values
            if operation.opcode is TensorOpcodeV1.DIV and any(value == 0.0 for value in right):
                _fail("TIR013", "division by positive or negative zero is not a successful v1 result")
            primitive = {
                TensorOpcodeV1.ADD: lambda a, b: a + b,
                TensorOpcodeV1.SUB: lambda a, b: a - b,
                TensorOpcodeV1.MUL: lambda a, b: a * b,
                TensorOpcodeV1.DIV: lambda a, b: a / b,
            }[operation.opcode]
            values = tuple(primitive(a, b) for a, b in zip(left, right))
        data = _encode_f32(values)
        storage[operation.id.value] = data
        types[operation.id.value] = operation.result_type

    outputs = []
    for result in bound_program.bound_module.results:
        data = bytes(bytearray(storage[result.value_id.value]))
        outputs.append(TensorOutputV1(
            result.value_id, types[result.value_id.value], data,
            hashlib.sha256(data).hexdigest(),
        ))
    return tuple(outputs)


__all__ = (
    "MAX_MATMUL_MULTIPLY_ADDS_V1",
    "MAX_MATMUL_OUTPUT_ELEMENTS_V1",
    "MAX_NORMALIZATION_OUTPUT_ELEMENTS_V1",
    "MAX_NORMALIZATION_PRIMITIVE_STEPS_V1",
    "MAX_REDUCTION_OUTPUT_ELEMENTS_V1",
    "MAX_REDUCTION_STEPS_V1",
    "MatmulExecutionV1",
    "MatmulOperationFactsV1",
    "NormalizationCheckpointV1",
    "NormalizationExecutionV1",
    "NormalizationOperationFactsV1",
    "ReductionExecutionV1",
    "ReductionOperationFactsV1",
    "TensorInputV1",
    "TensorOpsErrorV1",
    "TensorOutputV1",
    "execute_elementwise_tensor_v1",
    "execute_matmul_tensor_v1",
    "execute_normalization_tensor_v1",
    "execute_reduction_tensor_v1",
    "infer_tensor_operation_type_v1",
    "validate_bound_tensor_ops_v1",
    "validate_tensor_ops_v1",
)
