"""TensorIR-v1 Slice 8 independent standard-library whole-program oracle.

This module intentionally depends only on immutable TensorIR/binding record types
and Python's standard library.  It owns validation, inference, scalar execution,
canonical evidence, and budgets; no candidate operation helper is consulted.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from enum import Enum

from .tensor_ir_v1 import (
    BroadcastToAttributesV1, DTypeV1, LayerNormAttributesV1, MatmulAttributesV1,
    NoAttributesV1, ReductionAttributesV1, SoftmaxLastAttributesV1,
    StaticDimensionV1, TensorConstantV1, TensorDimensionSymbolIdV1,
    TensorIRDiagnosticV1, TensorModuleV1, TensorOpcodeV1, TensorOperationV1,
    TensorParameterV1, TensorResultV1, TensorTypeV1, TensorValueIdV1,
)
from .tensor_shapes_v1 import (
    BOUND_TENSOR_PROGRAM_SCHEMA_V1, BoundTensorBudgetFactsV1,
    BoundTensorProgramV1, BoundTensorValueV1,
)

ORACLE_SCHEMA_V1 = "relativity.tensor-oracle/v1"
ORACLE_INPUT_SCHEMA_V1 = "relativity.tensor-oracle-inputs/v1"
ORACLE_CHECKPOINT_SCHEMA_V1 = "relativity.tensor-oracle-checkpoints/v1"
MAX_ORACLE_VALUES_V1 = 4096
MAX_ORACLE_ELEMENTS_V1 = 16_000_000
MAX_ORACLE_OPERATIONS_V1 = 4096
MAX_ORACLE_EXECUTION_STEPS_V1 = 100_000_000
_SUPPORTED = tuple(TensorOpcodeV1)
_UNARY = (TensorOpcodeV1.NEG, TensorOpcodeV1.EXP, TensorOpcodeV1.TANH,
          TensorOpcodeV1.SQRT, TensorOpcodeV1.GELU_TANH)
_BINARY = (TensorOpcodeV1.ADD, TensorOpcodeV1.SUB, TensorOpcodeV1.MUL,
           TensorOpcodeV1.DIV)
_REDUCTIONS = (TensorOpcodeV1.REDUCE_SUM, TensorOpcodeV1.REDUCE_MEAN,
               TensorOpcodeV1.REDUCE_MAX)


@dataclass(frozen=True, slots=True)
class OracleTensorInputV1:
    value_id: TensorValueIdV1
    tensor_type: TensorTypeV1
    data_le_bytes: bytes
    data_sha256: str


@dataclass(frozen=True, slots=True)
class TensorOracleOutputV1:
    value_id: TensorValueIdV1
    tensor_type: TensorTypeV1
    shape: tuple[int, ...]
    data_le_bytes: bytes
    data_sha256: str
    all_finite: bool


@dataclass(frozen=True, slots=True)
class TensorOracleOperationFactsV1:
    value_id: TensorValueIdV1
    opcode: TensorOpcodeV1
    operand_ids: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    input_sha256: tuple[str, ...]
    output_sha256: str
    attributes_canonical_bytes: bytes
    primitive_steps: int


@dataclass(frozen=True, slots=True)
class TensorOracleCheckpointV1:
    value_id: TensorValueIdV1
    dtype: DTypeV1
    tensor_type: TensorTypeV1
    shape: tuple[int, ...]
    data_le_bytes: bytes
    data_sha256: str
    all_finite: bool
    operation_facts: TensorOracleOperationFactsV1 | None


@dataclass(frozen=True, slots=True)
class TensorOracleBudgetFactsV1:
    declared_value_count: int
    declared_element_count: int
    declared_operation_count: int
    executed_value_count: int
    executed_element_count: int
    executed_operation_count: int
    required_execution_steps: int
    max_values: int
    max_elements: int
    max_operations: int
    max_execution_steps: int


@dataclass(frozen=True, slots=True)
class TensorOracleClaimsV1:
    numpy_normative: bool
    mlx_executed: bool
    generated_source_executed: bool
    backend_executed: bool
    native_execution: bool
    performance: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class TensorOracleResultV1:
    schema: str
    outputs: tuple[TensorOracleOutputV1, ...]
    checkpoints: tuple[TensorOracleCheckpointV1, ...]
    executed_value_ids: tuple[str, ...]
    omitted_value_ids: tuple[str, ...]
    executed_operation_ids: tuple[str, ...]
    omitted_operation_ids: tuple[str, ...]
    program_canonical_bytes: bytes
    program_sha256: str
    input_canonical_bytes: bytes
    input_sha256: str
    checkpoint_canonical_bytes: bytes
    checkpoint_sha256: str
    budget_facts: TensorOracleBudgetFactsV1
    claims: TensorOracleClaimsV1
    result_sha256: str


class TensorOracleErrorV1(ValueError):
    """Atomic fail-closed whole-program oracle diagnostic."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _fail(code: str, message: str) -> None:
    raise TensorOracleErrorV1(code, message)


def _plain(value: object) -> object:
    kind = type(value)
    if kind is bytes:
        return {"bytes_le_hex": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if kind is tuple:
        return [_plain(item) for item in value]
    if kind in (str, int, bool) or value is None:
        return value
    _fail("TIR005", f"noncanonical oracle record value: {kind.__name__}")


def _json_bytes(value: object) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _shape(tensor_type: object) -> tuple[int, ...]:
    if (type(tensor_type) is not TensorTypeV1 or tensor_type.dtype is not DTypeV1.F32
            or type(tensor_type.shape) is not tuple or len(tensor_type.shape) > 4
            or any(type(item) is not StaticDimensionV1 or type(item.value) is not int
                   or item.value < 0 for item in tensor_type.shape)):
        _fail("TIR005", "oracle requires exact static rank-0-through-4 F32 types")
    return tuple(item.value for item in tensor_type.shape)


def _count(shape: tuple[int, ...]) -> int:
    answer = 1
    for extent in shape:
        answer *= extent
    return answer


def _decode(data: bytes) -> tuple[float, ...]:
    try:
        return tuple(item[0] for item in struct.iter_unpack("<f", data))
    except struct.error:
        _fail("TIR012", "payload is not complete little-endian F32 words")


def _round(value: float) -> float:
    try:
        answer = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        _fail("TIR012", "scalar primitive overflowed finite binary32")
    if not math.isfinite(answer):
        _fail("TIR012", "successful oracle values must be finite binary32")
    return answer


def _bytes(values: tuple[float, ...]) -> bytes:
    return b"".join(struct.pack("<f", _round(item)) for item in values)


def _infer(opcode: object, operands: tuple[TensorTypeV1, ...], attributes: object) -> TensorTypeV1:
    if type(opcode) is not TensorOpcodeV1 or opcode not in _SUPPORTED:
        _fail("TIR008", "opcode is outside the TensorIR-v1 oracle profile")
    for item in operands:
        _shape(item)
    if opcode in _UNARY:
        if len(operands) != 1 or type(attributes) is not NoAttributesV1:
            _fail("TIR008", "unary operation has invalid arity or attributes")
        return operands[0]
    if opcode in _BINARY:
        if len(operands) != 2 or type(attributes) is not NoAttributesV1:
            _fail("TIR008", "binary operation has invalid arity or attributes")
        if operands[0] != operands[1]:
            _fail("TIR009", "binary operands must have identical types")
        return operands[0]
    if opcode is TensorOpcodeV1.BROADCAST_TO:
        if len(operands) != 1 or type(attributes) is not BroadcastToAttributesV1:
            _fail("TIR008", "BROADCAST_TO has invalid arity or attributes")
        target = TensorTypeV1(DTypeV1.F32, attributes.shape)
        source_shape, target_shape = _shape(operands[0]), _shape(target)
        if len(target_shape) < len(source_shape):
            _fail("TIR009", "broadcast target rank cannot contract source rank")
        offset = len(target_shape) - len(source_shape)
        if any(left != target_shape[offset + axis] and left != 1
               for axis, left in enumerate(source_shape)):
            _fail("TIR009", "broadcast dimensions are not right-aligned compatible")
        return target
    if opcode is TensorOpcodeV1.MATMUL:
        if (len(operands) != 2 or type(attributes) is not MatmulAttributesV1
                or type(attributes.transpose_lhs) is not bool
                or type(attributes.transpose_rhs) is not bool):
            _fail("TIR008", "MATMUL has invalid arity or attributes")
        lhs, rhs = operands
        ls, rs = _shape(lhs), _shape(rhs)
        if not 2 <= len(ls) <= 4 or len(ls) != len(rs) or ls[:-2] != rs[:-2]:
            _fail("TIR009", "MATMUL ranks or batch prefixes are invalid")
        lm = ls[-1] if attributes.transpose_lhs else ls[-2]
        lk = ls[-2] if attributes.transpose_lhs else ls[-1]
        rk = rs[-1] if attributes.transpose_rhs else rs[-2]
        rn = rs[-2] if attributes.transpose_rhs else rs[-1]
        if lk != rk:
            _fail("TIR009", "MATMUL contracting dimensions differ")
        return TensorTypeV1(DTypeV1.F32,
                            tuple(StaticDimensionV1(x) for x in ls[:-2] + (lm, rn)))
    if opcode in _REDUCTIONS:
        if len(operands) != 1 or type(attributes) is not ReductionAttributesV1:
            _fail("TIR008", "reduction has invalid arity or attributes")
        axes = attributes.axes
        rank = len(_shape(operands[0]))
        if (type(axes) is not tuple or not axes or type(attributes.keepdims) is not bool
                or any(type(axis) is not int for axis in axes)):
            _fail("TIR008", "reduction attributes are nonexact")
        if (any(axis < 0 or axis >= rank for axis in axes)
                or any(a >= b for a, b in zip(axes, axes[1:]))):
            _fail("TIR009", "reduction axes must be normalized and unique")
        source = operands[0]
        shape = tuple(StaticDimensionV1(1) if axis in axes else dimension
                      for axis, dimension in enumerate(source.shape)
                      if attributes.keepdims or axis not in axes)
        return TensorTypeV1(DTypeV1.F32, shape)
    if opcode is TensorOpcodeV1.SOFTMAX_LAST:
        if len(operands) != 1 or type(attributes) is not SoftmaxLastAttributesV1:
            _fail("TIR008", "SOFTMAX_LAST has invalid arity or attributes")
        if len(_shape(operands[0])) < 1:
            _fail("TIR009", "SOFTMAX_LAST requires rank at least one")
        return operands[0]
    if (len(operands) != 3 or type(attributes) is not LayerNormAttributesV1
            or type(attributes.normalized_rank) is not int
            or attributes.normalized_rank not in (1, 2)
            or type(attributes.epsilon_le_hex) is not str
            or len(attributes.epsilon_le_hex) != 8
            or any(c not in "0123456789abcdef" for c in attributes.epsilon_le_hex)):
        _fail("TIR008", "LAYER_NORM has invalid arity or attributes")
    try:
        epsilon = struct.unpack("<f", bytes.fromhex(attributes.epsilon_le_hex))[0]
    except (ValueError, struct.error):
        _fail("TIR008", "LAYER_NORM epsilon is not canonical F32")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        _fail("TIR008", "LAYER_NORM epsilon must be positive finite F32")
    source, gamma, beta = operands
    rank = attributes.normalized_rank
    if len(source.shape) < rank or gamma.shape != source.shape[-rank:] or beta.shape != source.shape[-rank:]:
        _fail("TIR009", "LAYER_NORM affine shapes must equal normalized suffix")
    return source


def _validate_bound_program(program: object):
    if (type(program) is not BoundTensorProgramV1 or program.schema != BOUND_TENSOR_PROGRAM_SCHEMA_V1
            or type(program.bound_module) is not TensorModuleV1
            or type(program.original_module_canonical_bytes) is not bytes
            or not _valid_sha(program.module_sha256)
            or _sha(program.original_module_canonical_bytes) != program.module_sha256
            or type(program.bindings_canonical_bytes) is not bytes
            or not _valid_sha(program.bindings_sha256)
            or _sha(program.bindings_canonical_bytes) != program.bindings_sha256):
        _fail("TIR005", "bound program identity or canonical hashes are stale")
    module = program.bound_module
    if (module.schema != "relativity.tensor-ir/v1" or type(module.parameters) is not tuple
            or type(module.constants) is not tuple or type(module.operations) is not tuple
            or type(module.results) is not tuple or not module.results
            or any(type(item) is not TensorParameterV1 for item in module.parameters)
            or any(type(item) is not TensorConstantV1 for item in module.constants)
            or any(type(item) is not TensorOperationV1 for item in module.operations)
            or any(type(item) is not TensorResultV1 for item in module.results)):
        _fail("TIR005", "bound module record tree is incomplete")
    if (type(program.bindings) is not tuple
            or len(program.bindings) != len(module.dimension_symbols)):
        _fail("TIR005", "bound bindings are incomplete or nonexact")
    binding_rows = []
    for symbol, binding in zip(module.dimension_symbols, program.bindings):
        if (type(binding) is not tuple or len(binding) != 2
                or type(binding[0]) is not TensorDimensionSymbolIdV1
                or binding[0] != symbol.id or type(binding[1]) is not int
                or binding[1] < symbol.lower_bound or binding[1] > symbol.upper_bound):
            _fail("TIR005", "bound binding identity, order, or value is stale")
        binding_rows.append({"symbol_id": binding[0].value, "value": binding[1]})
    expected_binding_bytes = json.dumps(
        {"bindings": binding_rows, "schema": "relativity.tensor-bindings/v1"},
        ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("ascii") + b"\n"
    if program.bindings_canonical_bytes != expected_binding_bytes:
        _fail("TIR005", "bound binding canonical bytes are stale")
    declarations = module.parameters + module.constants + module.operations
    if (type(program.values) is not tuple or len(program.values) != len(declarations)
            or any(type(item) is not BoundTensorValueV1 for item in program.values)):
        _fail("TIR005", "bound value records are incomplete or nonexact")
    names: set[str] = set()
    types: dict[str, TensorTypeV1] = {}
    declared_elements = 0
    for declaration, record in zip(declarations, program.values):
        identity = declaration.id
        tensor_type = declaration.result_type if hasattr(declaration, "result_type") else declaration.type
        shape = _shape(tensor_type)
        if (type(identity) is not TensorValueIdV1 or type(identity.value) is not str
                or not identity.value or identity.value in names
                or type(record.value_id) is not TensorValueIdV1
                or record.value_id != identity or record.bound_type != tensor_type
                or type(record.abi.rows) is not tuple or len(record.abi.rows) != 1
                or record.abi.rows[0].value_id != identity.value
                or record.abi.rows[0].shape != shape
                or record.abi.rows[0].element_count != _count(shape)
                or record.abi.rows[0].nbytes != _count(shape) * 4):
            _fail("TIR005", "bound declaration/type/ABI facts are stale")
        names.add(identity.value)
        declared_elements += _count(shape)
        if hasattr(declaration, "operands"):
            if (type(declaration.operands) is not tuple
                    or any(type(item) is not TensorValueIdV1 or item.value not in types
                           for item in declaration.operands)):
                _fail("TIR005", "SSA operands must reference prior values")
            inferred = _infer(declaration.opcode,
                              tuple(types[item.value] for item in declaration.operands),
                              declaration.attributes)
            if inferred != declaration.result_type:
                _fail("TIR005", "stored result type differs from independent inference")
        types[identity.value] = tensor_type
    result_names: set[str] = set()
    for result in module.results:
        name = result.value_id.value
        if name not in names or name in result_names:
            _fail("TIR005", "outputs must be ordered duplicate-free known values")
        result_names.add(name)
    facts = program.budget_facts
    if (type(facts) is not BoundTensorBudgetFactsV1
            or facts.value_count != len(declarations)
            or facts.operation_count != len(module.operations)
            or facts.aggregate_bound_nbytes != sum(item.abi.rows[0].nbytes for item in program.values)
            or any(type(getattr(facts, field.name)) is not int or getattr(facts, field.name) < 0
                   for field in dataclasses.fields(facts))
            or facts.aggregate_upper_bound_nbytes < facts.aggregate_bound_nbytes):
        _fail("TIR005", "bound budget facts are stale")
    return module, types, declared_elements


def _validate_payload(data: object, digest: object, tensor_type: TensorTypeV1,
                      message: str) -> bytes:
    if (type(data) is not bytes or not _valid_sha(digest) or _sha(data) != digest
            or len(data) != _count(_shape(tensor_type)) * 4):
        _fail("TIR012", f"{message} bytes, length, or hash are noncanonical")
    values = _decode(data)
    if any(not math.isfinite(value) for value in values):
        _fail("TIR012", f"{message} must contain finite F32 values")
    return bytes(bytearray(data))


def _validate_inputs(module: TensorModuleV1, inputs: object):
    if type(inputs) is not tuple or len(inputs) != len(module.parameters):
        _fail("TIR012", "inputs must be complete and declaration ordered")
    storage: dict[str, bytes] = {}
    records: set[int] = set()
    payloads: set[int] = set()
    canonical_rows = []
    for declaration, supplied in zip(module.parameters, inputs):
        if (type(supplied) is not OracleTensorInputV1 or id(supplied) in records
                or type(supplied.value_id) is not TensorValueIdV1
                or supplied.value_id != declaration.id or supplied.tensor_type != declaration.type
                or (supplied.data_le_bytes and id(supplied.data_le_bytes) in payloads)):
            _fail("TIR012", "input record identity, type, order, or ownership is nonexact")
        records.add(id(supplied)); payloads.add(id(supplied.data_le_bytes))
        data = _validate_payload(supplied.data_le_bytes, supplied.data_sha256,
                                 declaration.type, "input")
        storage[declaration.id.value] = data
        canonical_rows.append({"data_le_hex": data.hex(), "data_sha256": _sha(data),
                               "dtype": "F32", "shape": list(_shape(declaration.type)),
                               "value_id": declaration.id.value})
    canonical = json.dumps({"inputs": canonical_rows, "schema": ORACLE_INPUT_SCHEMA_V1},
                           ensure_ascii=True, allow_nan=False, sort_keys=True,
                           separators=(",", ":")).encode("ascii") + b"\n"
    return storage, canonical


def _constants(module: TensorModuleV1, storage: dict[str, bytes]) -> None:
    payload_ids: set[int] = set()
    for declaration in module.constants:
        if (type(declaration.data_le_hex) is not str or len(declaration.data_le_hex) % 2
                or any(c not in "0123456789abcdef" for c in declaration.data_le_hex)):
            _fail("TIR012", "constant hex is noncanonical")
        try:
            data = bytes.fromhex(declaration.data_le_hex)
        except ValueError:
            _fail("TIR012", "constant hex cannot be decoded")
        data = _validate_payload(data, declaration.data_sha256, declaration.type, "constant")
        if data and id(data) in payload_ids:
            _fail("TIR012", "constant payload storage aliases")
        payload_ids.add(id(data)); storage[declaration.id.value] = data


def _reachable(module: TensorModuleV1) -> set[str]:
    operation_by_id = {item.id.value: item for item in module.operations}
    needed = {item.value_id.value for item in module.results}
    stack = list(needed)
    while stack:
        current = stack.pop()
        operation = operation_by_id.get(current)
        if operation is not None:
            for operand in operation.operands:
                if operand.value not in needed:
                    needed.add(operand.value); stack.append(operand.value)
    return needed


def _step_count(operation, types: dict[str, TensorTypeV1]) -> int:
    output_count = _count(_shape(operation.result_type))
    if operation.opcode is TensorOpcodeV1.MATMUL:
        lhs = _shape(types[operation.operands[0].value])
        k = lhs[-2] if operation.attributes.transpose_lhs else lhs[-1]
        return output_count * k * 2
    if operation.opcode in _REDUCTIONS:
        source = _shape(types[operation.operands[0].value])
        reduced = _count(tuple(source[axis] for axis in operation.attributes.axes))
        return output_count * reduced + (output_count if operation.opcode is TensorOpcodeV1.REDUCE_MEAN else 0)
    if operation.opcode is TensorOpcodeV1.GELU_TANH:
        return output_count * 9
    if operation.opcode is TensorOpcodeV1.SOFTMAX_LAST:
        return output_count * 5
    if operation.opcode is TensorOpcodeV1.LAYER_NORM:
        source = _shape(types[operation.operands[0].value])
        normalized = _count(source[-operation.attributes.normalized_rank:])
        rows = _count(source[:-operation.attributes.normalized_rank])
        return rows * (7 * normalized + 4)
    return output_count


def _preflight(module, types, declared_elements, needed, limits):
    max_values, max_elements, max_operations, max_steps = limits
    if any(type(item) is not int or item < 0 for item in limits):
        _fail("TIR014", "oracle budgets must be exact nonnegative ints")
    declarations = module.parameters + module.constants + module.operations
    operations = module.operations
    steps = sum(_step_count(item, types) for item in operations if item.id.value in needed)
    executed_elements = sum(_count(_shape(types[item.id.value])) for item in declarations
                            if item.id.value in needed)
    if (len(declarations) > max_values or declared_elements > max_elements
            or len(operations) > max_operations or steps > max_steps):
        _fail("TIR014", "oracle budget exhausted before scalar evaluation")
    for item in operations:  # Invalid empty domains are semantic preflight, including dead nodes.
        source_shape = _shape(types[item.operands[0].value]) if item.operands else ()
        if item.opcode is TensorOpcodeV1.SOFTMAX_LAST and source_shape[-1] == 0:
            _fail("TIR012", "SOFTMAX_LAST requires a nonempty final axis")
        if item.opcode is TensorOpcodeV1.LAYER_NORM:
            if _count(source_shape[-item.attributes.normalized_rank:]) == 0:
                _fail("TIR012", "LAYER_NORM requires a nonempty normalized domain")
        if item.opcode in (TensorOpcodeV1.REDUCE_MEAN, TensorOpcodeV1.REDUCE_MAX):
            reduced = _count(tuple(source_shape[axis] for axis in item.attributes.axes))
            if _count(_shape(item.result_type)) and reduced == 0:
                _fail("TIR012", "MEAN and MAX require a nonempty reduced domain")
    return TensorOracleBudgetFactsV1(
        len(declarations), declared_elements, len(operations), len(needed),
        executed_elements, sum(item.id.value in needed for item in operations), steps,
        max_values, max_elements, max_operations, max_steps)


def _broadcast(values, source, target):
    if _count(target) == 0:
        return ()
    source_strides = tuple(_count(source[axis + 1:]) for axis in range(len(source)))
    target_strides = tuple(_count(target[axis + 1:]) for axis in range(len(target)))
    offset = len(target) - len(source)
    answer = []
    for flat in range(_count(target)):
        source_flat = 0
        for axis, extent in enumerate(source):
            target_axis = axis + offset
            coordinate = (flat // target_strides[target_axis]) % target[target_axis]
            source_flat += (0 if extent == 1 else coordinate) * source_strides[axis]
        answer.append(values[source_flat])
    return tuple(answer)


def _matmul(lhs, ls, rhs, rs, attributes):
    lr, lc = ls[-2:]; rr, rc = rs[-2:]
    m = lc if attributes.transpose_lhs else lr
    k_count = lr if attributes.transpose_lhs else lc
    n = rr if attributes.transpose_rhs else rc
    batches = _count(ls[:-2]); lsize = lr * lc; rsize = rr * rc
    answer = []
    for batch in range(batches):
        for i in range(m):
            for j in range(n):
                total = _round(0.0)
                for k in range(k_count):
                    li, lj = ((k, i) if attributes.transpose_lhs else (i, k))
                    ri, rj = ((j, k) if attributes.transpose_rhs else (k, j))
                    product = _round(lhs[batch * lsize + li * lc + lj]
                                     * rhs[batch * rsize + ri * rc + rj])
                    total = _round(total + product)
                answer.append(total)
    return tuple(answer)


def _unravel(flat, shape):
    result = [0] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        result[axis] = flat % shape[axis]; flat //= shape[axis]
    return tuple(result)


def _ravel(coordinate, shape):
    flat = 0
    for value, extent in zip(coordinate, shape):
        flat = flat * extent + value
    return flat


def _reduce(values, source_shape, output_shape, attributes, opcode):
    axes = attributes.axes
    reduced_shape = tuple(source_shape[axis] for axis in axes)
    result = []
    for output_flat in range(_count(output_shape)):
        output_coordinate = _unravel(output_flat, output_shape)
        base = [0] * len(source_shape); cursor = 0
        for axis in range(len(source_shape)):
            if axis not in axes:
                base[axis] = output_coordinate[axis] if attributes.keepdims else output_coordinate[cursor]
                cursor += 1
        total = _round(0.0); best = None
        for reduced_flat in range(_count(reduced_shape)):
            coordinate = list(base)
            for axis, value in zip(axes, _unravel(reduced_flat, reduced_shape)):
                coordinate[axis] = value
            item = values[_ravel(tuple(coordinate), source_shape)]
            if opcode is TensorOpcodeV1.REDUCE_MAX:
                if best is None or item > best:
                    best = item
            else:
                total = _round(total + item)
        if opcode is TensorOpcodeV1.REDUCE_SUM:
            result.append(total)
        elif opcode is TensorOpcodeV1.REDUCE_MEAN:
            result.append(_round(total / _round(float(_count(reduced_shape)))))
        else:
            result.append(best)
    return tuple(result)


def _softmax(values, shape):
    width = shape[-1]; rows = _count(shape[:-1]); answer = []
    for row in range(rows):
        items = values[row * width:(row + 1) * width]
        best = items[0]
        for item in items[1:]:
            if item > best: best = item
        exponentials = tuple(_round(math.exp(_round(item - best))) for item in items)
        total = _round(0.0)
        for item in exponentials: total = _round(total + item)
        answer.extend(_round(item / total) for item in exponentials)
    return tuple(answer)


def _layer_norm(x, gamma, beta, shape, attributes):
    rank = attributes.normalized_rank
    width = _count(shape[-rank:]); rows = _count(shape[:-rank])
    epsilon = struct.unpack("<f", bytes.fromhex(attributes.epsilon_le_hex))[0]
    answer = []
    for row in range(rows):
        items = x[row * width:(row + 1) * width]
        total = _round(0.0)
        for item in items: total = _round(total + item)
        mean = _round(total / _round(float(width)))
        differences = tuple(_round(item - mean) for item in items)
        squares = tuple(_round(item * item) for item in differences)
        square_sum = _round(0.0)
        for item in squares: square_sum = _round(square_sum + item)
        variance = _round(square_sum / _round(float(width)))
        root = _round(math.sqrt(_round(variance + epsilon)))
        for index, item in enumerate(differences):
            normalized = _round(item / root)
            scaled = _round(normalized * gamma[index])
            answer.append(_round(scaled + beta[index]))
    return tuple(answer)


def _evaluate(operation, storage, types):
    input_data = tuple(storage[item.value] for item in operation.operands)
    values = tuple(_decode(item) for item in input_data)
    shapes = tuple(_shape(types[item.value]) for item in operation.operands)
    opcode = operation.opcode
    if opcode is TensorOpcodeV1.BROADCAST_TO:
        output = _broadcast(values[0], shapes[0], _shape(operation.result_type))
    elif opcode is TensorOpcodeV1.MATMUL:
        output = _matmul(values[0], shapes[0], values[1], shapes[1], operation.attributes)
    elif opcode in _REDUCTIONS:
        output = _reduce(values[0], shapes[0], _shape(operation.result_type), operation.attributes, opcode)
    elif opcode is TensorOpcodeV1.SOFTMAX_LAST:
        output = _softmax(values[0], shapes[0])
    elif opcode is TensorOpcodeV1.LAYER_NORM:
        output = _layer_norm(values[0], values[1], values[2], shapes[0], operation.attributes)
    elif opcode in _UNARY:
        answer = []
        half, one = _round(0.5), _round(1.0)
        gelu_k, gelu_c = _round(math.sqrt(2.0 / math.pi)), _round(0.044715)
        for value in values[0]:
            if opcode is TensorOpcodeV1.NEG: item = _round(-value)
            elif opcode is TensorOpcodeV1.EXP:
                try: item = _round(math.exp(value))
                except OverflowError: _fail("TIR012", "EXP overflowed")
            elif opcode is TensorOpcodeV1.TANH: item = _round(math.tanh(value))
            elif opcode is TensorOpcodeV1.SQRT:
                if value < 0.0: _fail("TIR012", "SQRT requires nonnegative values")
                item = _round(math.sqrt(value))
            else:
                x2 = _round(value * value); x3 = _round(x2 * value)
                cubic = _round(gelu_c * x3); inner = _round(value + cubic)
                scaled = _round(gelu_k * inner); activated = _round(math.tanh(scaled))
                shifted = _round(one + activated); half_x = _round(half * value)
                item = _round(half_x * shifted)
            answer.append(item)
        output = tuple(answer)
    else:
        left, right = values
        if opcode is TensorOpcodeV1.DIV and any(item == 0.0 for item in right):
            _fail("TIR012", "division by signed zero is invalid")
        output = tuple(_round({
            TensorOpcodeV1.ADD: lambda a, b: a + b,
            TensorOpcodeV1.SUB: lambda a, b: a - b,
            TensorOpcodeV1.MUL: lambda a, b: a * b,
            TensorOpcodeV1.DIV: lambda a, b: a / b,
        }[opcode](a, b)) for a, b in zip(left, right))
    data = _bytes(output)
    facts = TensorOracleOperationFactsV1(
        TensorValueIdV1(operation.id.value), opcode,
        tuple(item.value for item in operation.operands), shapes,
        _shape(operation.result_type), tuple(_sha(item) for item in input_data),
        _sha(data), _json_bytes(operation.attributes), _step_count(operation, types))
    return data, facts


def _checkpoint(identity, tensor_type, data, facts):
    owned = bytes(bytearray(data))
    return TensorOracleCheckpointV1(
        TensorValueIdV1(identity), DTypeV1.F32, tensor_type, _shape(tensor_type),
        owned, _sha(owned), all(math.isfinite(item) for item in _decode(owned)), facts)


def _execute(bound_program, inputs, limits):
    module, types, declared_elements = _validate_bound_program(bound_program)
    storage, input_canonical = _validate_inputs(module, inputs)
    _constants(module, storage)
    needed = _reachable(module)
    budgets = _preflight(module, types, declared_elements, needed, limits)
    checkpoints = []
    for declaration in module.parameters + module.constants:
        if declaration.id.value in needed:
            checkpoints.append(_checkpoint(declaration.id.value, declaration.type,
                                           storage[declaration.id.value], None))
    executed_operations = []
    omitted_operations = []
    for operation in module.operations:
        if operation.id.value not in needed:
            omitted_operations.append(operation.id.value); continue
        data, facts = _evaluate(operation, storage, types)
        storage[operation.id.value] = bytes(bytearray(data))
        checkpoints.append(_checkpoint(operation.id.value, operation.result_type,
                                       storage[operation.id.value], facts))
        executed_operations.append(operation.id.value)
    declaration_ids = tuple(item.id.value for item in
                            module.parameters + module.constants + module.operations)
    executed_values = tuple(item for item in declaration_ids if item in needed)
    omitted_values = tuple(item for item in declaration_ids if item not in needed)
    outputs = []
    for result in module.results:
        data = bytes(bytearray(storage[result.value_id.value]))
        tensor_type = types[result.value_id.value]
        outputs.append(TensorOracleOutputV1(
            TensorValueIdV1(result.value_id.value), tensor_type, _shape(tensor_type),
            data, _sha(data), all(math.isfinite(item) for item in _decode(data))))
    program_canonical = _json_bytes(bound_program)
    checkpoint_canonical = json.dumps(
        {"checkpoints": [_plain(item) for item in checkpoints],
         "schema": ORACLE_CHECKPOINT_SCHEMA_V1}, ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    claims = TensorOracleClaimsV1(False, False, False, False, False, False, False)
    result_manifest = _json_bytes((
        ORACLE_SCHEMA_V1, tuple(outputs), executed_values, omitted_values,
        tuple(executed_operations), tuple(omitted_operations), _sha(program_canonical),
        _sha(input_canonical), _sha(checkpoint_canonical), budgets, claims))
    return TensorOracleResultV1(
        ORACLE_SCHEMA_V1, tuple(outputs), tuple(checkpoints), executed_values,
        omitted_values, tuple(executed_operations), tuple(omitted_operations),
        program_canonical, _sha(program_canonical), input_canonical,
        _sha(input_canonical), checkpoint_canonical, _sha(checkpoint_canonical),
        budgets, claims, _sha(result_manifest))


def execute_tensor_oracle_v1(
    bound_program: object, inputs: object, *,
    max_values: object = MAX_ORACLE_VALUES_V1,
    max_elements: object = MAX_ORACLE_ELEMENTS_V1,
    max_operations: object = MAX_ORACLE_OPERATIONS_V1,
    max_execution_steps: object = MAX_ORACLE_EXECUTION_STEPS_V1,
) -> TensorOracleResultV1:
    """Execute one complete bound pure-SSA program after atomic preflight."""
    try:
        return _execute(bound_program, inputs,
                        (max_values, max_elements, max_operations, max_execution_steps))
    except TensorOracleErrorV1:
        raise
    except Exception as exc:
        _fail("TIR005", f"oracle validation failed closed: {type(exc).__name__}")


def validate_tensor_oracle_result_v1(
    bound_program: object, inputs: object, result: object,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Reconstruct default-budget evidence and compare the exact immutable result."""
    try:
        if type(result) is not TensorOracleResultV1:
            return (TensorIRDiagnosticV1("TIR005", "oracle result record is nonexact"),)
        expected = _execute(bound_program, inputs, (
            result.budget_facts.max_values, result.budget_facts.max_elements,
            result.budget_facts.max_operations, result.budget_facts.max_execution_steps))
        if result != expected:
            return (TensorIRDiagnosticV1("TIR005", "oracle evidence is stale, mutable, or forged"),)
        return ()
    except TensorOracleErrorV1 as exc:
        return (TensorIRDiagnosticV1(exc.code, exc.message),)
    except Exception as exc:
        return (TensorIRDiagnosticV1("TIR005", f"oracle validation failed closed: {type(exc).__name__}"),)


def dump_tensor_oracle_result_v1(result: object) -> bytes:
    """Canonical compact ASCII evidence bytes with one trailing LF."""
    if type(result) is not TensorOracleResultV1:
        _fail("TIR005", "oracle result must be an exact immutable record")
    return _json_bytes(result)


# Compatibility names keep the seam descriptive for downstream evidence readers.
TensorInputOracleV1 = OracleTensorInputV1
TensorOracleExecutionV1 = TensorOracleResultV1
execute_tensor_program_oracle_v1 = execute_tensor_oracle_v1

__all__ = (
    "MAX_ORACLE_ELEMENTS_V1", "MAX_ORACLE_EXECUTION_STEPS_V1",
    "MAX_ORACLE_OPERATIONS_V1", "MAX_ORACLE_VALUES_V1", "ORACLE_SCHEMA_V1",
    "OracleTensorInputV1", "TensorInputOracleV1", "TensorOracleBudgetFactsV1",
    "TensorOracleCheckpointV1", "TensorOracleClaimsV1", "TensorOracleErrorV1",
    "TensorOracleExecutionV1", "TensorOracleOperationFactsV1",
    "TensorOracleOutputV1", "TensorOracleResultV1", "dump_tensor_oracle_result_v1",
    "execute_tensor_oracle_v1", "execute_tensor_program_oracle_v1",
    "validate_tensor_oracle_result_v1",
)
